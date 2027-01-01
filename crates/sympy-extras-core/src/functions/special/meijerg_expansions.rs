//! Port of `sympy_extras/functions/special/_meijerg_expansions.py`: expansions
//! of the Meijer G-function at 0 and at infinity, and of the generalised
//! hypergeometric function at infinity: the series of `core/series.rs`
//! (`hyper_nseries`) where the argument tends to 0 or to an infinity, and
//! their leading terms.
//!
//! The G-function is the Mellin-Barnes integral ([DLMF] 16.17.1)
//!
//! ```text
//! G(z) = 1/(2*pi*I)*Integral(Phi(s)*z**s, (s, L)),
//! Phi(s) = prod(gamma(b_j - s), j <= m)*prod(gamma(1 - a_j + s), j <= n)
//!          /(prod(gamma(1 - b_j + s), j > m)*prod(gamma(a_j - s), j > n)),
//! ```
//!
//! and its expansions are sums of residues: at 0 those of the poles
//! `s0 = b_j + k` (`j <= m`) on the right of the contour, `G(z) = -sum(Res(Phi(s)*z**s,
//! s0))`, at infinity those of the poles `s0 = a_j - 1 - k` (`j <= n`) on its
//! left, `G(z) = sum(Res(Phi(s)*z**s, s0))` ([Luke] 5.2, 5.7, [DLMF] 16.17.2,
//! 16.17.3). A pole of the order `r` gives `z**s0` times a polynomial of the
//! degree `r - 1` in `log(z)`: the Laurent expansion of every gamma factor at
//! `s0` is `C*eps**e*exp(sum(l_j*eps**j))` with the values of the polygamma
//! functions ([DLMF] 5.7.4, 5.15.1; at a pole `gamma(-k + u) =
//! (-1)**k/(k!*u)*(pi*u/sin(pi*u))/gamma(k + 1 - u)*k!`, by the reflection
//! formula 5.5.3), and `z**(s0 + eps) = z**s0*exp(eps*log(z))`, so that the
//! residue is a coefficient of the exponential of a power series. Parameters
//! differing by integers (poles of higher orders, logarithms) are exact; the
//! zeros of the denominators cancel poles.
//!
//! The sums converge where the series of the G-function do: at 0 for `p <= q`
//! (and `|z| < 1` for `p = q`), at infinity for `p >= q`. For `p > q` at 0 and
//! `p < q` at infinity they are asymptotic, and complete (the rest is smaller
//! than every power) when `delta = m + n - (p + q)/2 > 0` and `|arg(z)| <
//! delta*pi`: the integral along a vertical line beyond the poles taken is then
//! absolutely convergent and of the order of `|z|**c`. Without residues the
//! function is smaller than every power there; for `G^{q,0}_{p,q}` it is
//! ([Luke] 5.7, Theorem 5 and (13))
//!
//! ```text
//! (2*pi)**((sigma - 1)/2)/sqrt(sigma)*exp(-sigma*z**(1/sigma))*z**theta*sum(M_k*z**(-k/sigma)),
//! ```
//!
//! `sigma = q - p`, `theta = ((1 - sigma)/2 + sum(b) - sum(a))/sigma`, `M_0 =
//! 1`, the other `M_k` being the coefficients of the formal solution of the
//! differential equation of the function ([DLMF] 16.21.1), found here by
//! substitution.
//!
//! The hypergeometric function is a G-function ([DLMF] 16.18.1), `hyper(a, b,
//! z) = prod(gamma(b))/prod(gamma(a))*G^{1,p}_{p,q+1}(-z | 1 - a; 0, 1 - b)`:
//! at infinity its algebraic expansion is the left one of this function
//! (convergent for `p = q + 1`, [DLMF] 16.8.8; with the principal powers of
//! `-z` the value on the cut beyond 1 is the limit from below, as mpmath's),
//! complete for `p = q` at `-oo`; for `p = q - 1` at `-oo` it is followed by the
//! waves of the order `t**(nu/2)` ([DLMF] 16.11.8, 16.11.9). At `+oo` and `p <=
//! q` the exponential expansion `E(z)` of [DLMF] 16.11.1-16.11.4 leads,
//! `prod(gamma(b))/prod(gamma(a))*(2*pi)**((p -
//! q)/2)/sqrt(kappa)*exp(kappa*z**(1/kappa))*z**(nu/kappa)*sum(e_k*kappa**(-k)*z**(-k/kappa))`,
//! `kappa = q - p + 1`, `nu = sum(a) - sum(b) + (q - p)/2`, the coefficients
//! again from the differential equation.
//!
//! Every expansion is made for constant parameters; the leading terms of the
//! symbolic ones are generic (a parameter difference which is not known to be
//! an integer is taken for none, as Slater's theorem does).
//!
//! References
//! ==========
//!
//! - [DLMF] NIST Digital Library of Mathematical Functions, 5.5, 5.7, 5.15,
//!   16.8, 16.11, 16.17, 16.18, 16.21.
//! - [Luke] Y. L. Luke, The Special Functions and Their Approximations, vol. 1,
//!   Academic Press, 1969, 5.2, 5.7, 5.10.

use std::collections::BTreeMap;

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{numeric_value, parts};
use crate::core::expr::{is_false, is_true};
use crate::core::function::expand_default;
use crate::core::mul::mul;
use crate::core::order::order;
use crate::core::series::{as_leading_term, caught, eval_nseries, leadterm};
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::complexes::re;
use crate::integrals::expression::ex;
use crate::numbers::{numer, rat, rat_ceil, Int, Rat};

type R = PolyResult<Basic>;
type O = PolyResult<Option<Basic>>;

/// The most poles of one class looked at before the order of the poles is
/// constant.
const MOST_SHIFTS: i64 = 64;
/// The most terms of an expansion.
const MOST_TERMS: i64 = 48;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn is_order(o: &Basic) -> bool {
    matches!(o.head(), Head::Order)
}

/// The value of an integer node.
fn integer_of(e: &Basic) -> Option<i64> {
    e.as_rational()
        .filter(|v| v.is_int())
        .and_then(|v| i64::try_from(&numer(v)).ok())
}

/// The four parameter lists of a G-function (`an`, `aother`, `bm`, `bother`).
pub struct GammaData {
    pub an: Vec<Basic>,
    pub aother: Vec<Basic>,
    pub bm: Vec<Basic>,
    pub bother: Vec<Basic>,
}

impl GammaData {
    pub fn new(an: &[Basic], aother: &[Basic], bm: &[Basic], bother: &[Basic]) -> GammaData {
        GammaData {
            an: an.to_vec(),
            aother: aother.to_vec(),
            bm: bm.to_vec(),
            bother: bother.to_vec(),
        }
    }

    pub fn p(&self) -> usize {
        self.an.len() + self.aother.len()
    }

    pub fn q(&self) -> usize {
        self.bm.len() + self.bother.len()
    }

    pub fn delta(&self) -> Rat {
        rat(
            2 * (self.bm.len() + self.an.len()) as i64 - self.p() as i64 - self.q() as i64,
            2,
        )
    }

    /// The parameters of `G(1/z)`: `G^{m,n}_{p,q}(z | a; b) = G^{n,m}_{q,p}(1/z
    /// | 1 - b; 1 - a)`.
    fn inverted(&self) -> PolyResult<GammaData> {
        Ok(GammaData {
            an: one_minus(&self.bm)?,
            aother: one_minus(&self.bother)?,
            bm: one_minus(&self.an)?,
            bother: one_minus(&self.aother)?,
        })
    }
}

fn one_minus(list: &[Basic]) -> PolyResult<Vec<Basic>> {
    list.iter().map(|b| sub(&Basic::one(), b)).collect()
}

/// `k` when `c` is the integer `-k <= 0`; `None` for others
/// (`_nonpositive_integer`).
fn nonpositive_integer(c: &Basic) -> Option<i64> {
    integer_of(c).filter(|n| *n <= 0).map(|n| -n)
}

/// Whether `c` may be a nonpositive integer without being known as one (a
/// symbolic integer of unknown sign) (`_maybe_pole`).
fn maybe_pole(c: &Basic) -> bool {
    is_true(c, Predicate::integer) && !c.is_integer_value() && !is_true(c, Predicate::positive)
}

/// `polygamma(j, c)`, `gamma(c)`, evaluated.
fn polygamma(j: i64, c: &Basic) -> R {
    super::gamma_functions::gamma_function(Function::PolyGamma, &[int(j), c.clone()])
}

fn gamma(c: &Basic) -> R {
    super::gamma_functions::gamma(c)
}

fn factorial(n: i64) -> R {
    crate::functions::combinatorial::factorials::factorial(&int(n))
}

fn log(z: &Basic) -> R {
    crate::functions::elementary::exponential::log(z)
}

fn alternating(k: i64) -> i64 {
    if k % 2 == 0 {
        1
    } else {
        -1
    }
}

/// `(e, C, [l_1, ..., l_length])` with `gamma(c + sigma*eps)**(+-1) =
/// C*eps**e*exp(sum(l_j*eps**j)) + ...` (`sigma` is 1 or -1, the power -1 for
/// `reciprocal`); `None` when it is not known whether `c` is a pole.
///
/// At a pole `c = -k`, with `u = sigma*eps`: `gamma(-k + u) =
/// (-1)**k/(k!*u)*exp(sum(zeta(2*i)*u**(2*i)/i) - sum(polygamma(j - 1, k +
/// 1)*(-u)**j/j!))` (reflection, [DLMF] 5.5.3); elsewhere
/// `gamma(c)*exp(sum(polygamma(j - 1, c)*u**j/j!))` (Taylor's series of
/// `loggamma`) (`_gamma_laurent`).
fn gamma_laurent(c: &Basic, sigma: i64, reciprocal: bool, length: i64) -> PolyResult<Option<(i64, Basic, Vec<Basic>)>> {
    if maybe_pole(c) {
        return Ok(None);
    }
    let mut logs: Vec<Basic> = Vec::new();
    let turned = |j: i64| -> i64 {
        // sigma**j
        if sigma < 0 {
            alternating(j)
        } else {
            1
        }
    };
    let negated = |logs: Vec<Basic>| -> PolyResult<Vec<Basic>> { logs.iter().map(|l| (-ex(l)).get()).collect() };
    if let Some(k) = nonpositive_integer(c) {
        for j in 1..=length {
            let mut term: Basic =
                (ex(alternating(j + 1)) * polygamma(j - 1, &int(k + 1)) * (ex(1) / factorial(j))).get()?;
            if j % 2 == 0 {
                let zeta: Basic = super::zeta_functions::zeta(&int(j), None)?;
                term = (ex(term) + ex(2) * zeta / j).get()?;
            }
            logs.push((ex(turned(j)) * term).get()?);
        }
        let constant: Basic = (ex(alternating(k) * sigma) / factorial(k)).get()?;
        if reciprocal {
            return Ok(Some((1, (ex(1) / constant).get()?, negated(logs)?)));
        }
        return Ok(Some((-1, constant, logs)));
    }
    for j in 1..=length {
        logs.push((ex(turned(j)) * polygamma(j - 1, c) * (ex(1) / factorial(j))).get()?);
    }
    if reciprocal {
        return Ok(Some((0, (ex(1) / gamma(c)).get()?, negated(logs)?)));
    }
    Ok(Some((0, gamma(c)?, logs)))
}

/// The coefficients of `eps**0, ..., eps**(length - 1)` of `exp(sum(m[j -
/// 1]*eps**j))` (`E' = M'*E`) (`_exp_coefficients`).
fn exp_coefficients(m: &[Basic], length: usize) -> PolyResult<Vec<Basic>> {
    let mut coefficients: Vec<Basic> = vec![Basic::one()];
    for k in 1..length {
        crate::timeout::check()?;
        let mut terms: Vec<Basic> = Vec::new();
        for j in 1..=k.min(m.len()) {
            terms.push(mul(&[int(j as i64), m[j - 1].clone(), coefficients[k - j].clone()])?);
        }
        coefficients.push(expand_default(&(ex(add(&terms)) / k as i64).get()?)?);
    }
    Ok(coefficients)
}

/// A gamma factor `gamma(c + sigma*eps)**(+-1)` of `Phi(s0 + eps)`; `right`
/// for the factors whose poles are on the right of the contour.
struct Factor {
    c: Basic,
    sigma: i64,
    reciprocal: bool,
    right: bool,
}

/// The gamma factors of `Phi(s0 + eps)` (`_factors`).
fn factors(g: &GammaData, s0: &Basic) -> PolyResult<Vec<Factor>> {
    let mut found: Vec<Factor> = Vec::new();
    let mut put = |c: R, sigma: i64, reciprocal: bool, right: bool| -> PolyResult<()> {
        found.push(Factor {
            c: c?,
            sigma,
            reciprocal,
            right,
        });
        Ok(())
    };
    for b in &g.bm {
        put(sub(b, s0), -1, false, true)?;
    }
    for a in &g.an {
        put((ex(1) - a + s0).get(), 1, false, false)?;
    }
    for b in &g.bother {
        put((ex(1) - b + s0).get(), 1, true, false)?;
    }
    for a in &g.aother {
        put(sub(a, s0), -1, true, false)?;
    }
    Ok(found)
}

/// `(r, T)`: the order `r` of the pole `s0` of `Phi` and its term `T` of the
/// expansion of `G(z)` (`-Res(Phi(s)*z**s, s0)` for a pole on the right, `Res`
/// for one on the left; `T = 0` and `r <= 0` when there is no pole); `None`
/// when a factor is not known to be regular or singular, or when poles of both
/// sides meet (the function is not defined). With `base`, the term divided by
/// `z**base`.
pub fn residue_term(
    g: &GammaData,
    s0: &Basic,
    z: &Basic,
    right: bool,
    base: Option<&Basic>,
) -> PolyResult<Option<(i64, Basic)>> {
    let factors: Vec<Factor> = factors(g, s0)?;
    let mut order: i64 = 0;
    for f in &factors {
        if maybe_pole(&f.c) {
            return Ok(None);
        }
        if nonpositive_integer(&f.c).is_some() {
            if !f.reciprocal && f.right != right {
                // a pole of the other side
                return Ok(None);
            }
            order += if f.reciprocal { -1 } else { 1 };
        }
    }
    if order <= 0 {
        return Ok(Some((order, Basic::zero())));
    }
    let mut constant: Basic = Basic::one();
    let mut logs: Vec<Basic> = vec![Basic::zero(); order as usize - 1];
    for f in &factors {
        let Some((_, value, own)) = gamma_laurent(&f.c, f.sigma, f.reciprocal, order - 1)? else {
            return Ok(None);
        };
        constant = mul(&[constant, value])?;
        for (l, m) in logs.iter_mut().zip(own) {
            *l = add(&[l.clone(), m])?;
        }
    }
    if order > 1 {
        logs[0] = add(&[logs[0].clone(), log(z)?])?;
    }
    let coefficient: Basic = exp_coefficients(&logs, order as usize)?[order as usize - 1].clone();
    let exponent: Basic = match base {
        Some(base) => sub(s0, base)?,
        None => s0.clone(),
    };
    let term: Basic = mul(&[constant, ex(z).pow(exponent).get()?, coefficient])?;
    Ok(Some((order, if right { (-ex(term)).get()? } else { term })))
}

/// The poles of one side whose points differ by integers: `s0 = base + sign*d`
/// for `d = 0, 1, ...`; from `d = end` on they have the order `limit_order`;
/// `size` is the number of gamma factors of the side in the class (the highest
/// order a pole can have).
pub struct PoleClass {
    base: Basic,
    sign: i64,
    end: i64,
    limit_order: i64,
    size: i64,
}

impl PoleClass {
    fn point(&self, d: i64) -> R {
        add(&[self.base.clone(), int(self.sign * d)])
    }
}

fn integer_offset(e: &Basic, base: &Basic) -> PolyResult<Option<i64>> {
    Ok(integer_of(&sub(e, base)?))
}

/// The classes of the poles on the right of the contour (`s0 = b_j + k`, `j <=
/// m`), or on its left (`s0 = a_j - 1 - k`, `j <= n`); `None` when the order of
/// two parameters differing by an integer is not known.
pub fn pole_classes(g: &GammaData, right: bool) -> PolyResult<Option<Vec<PoleClass>>> {
    let sign: i64 = if right { 1 } else { -1 };
    let one: Basic = Basic::one();
    let lowered = |list: &[Basic]| -> PolyResult<Vec<Basic>> { list.iter().map(|a| sub(a, &one)).collect() };
    let starts: Vec<Basic> = if right { g.bm.clone() } else { lowered(&g.an)? };
    let mut groups: Vec<Vec<Basic>> = Vec::new();
    'starts: for start in starts {
        for group in groups.iter_mut() {
            if integer_offset(&start, &group[0])?.is_some() {
                group.push(start);
                continue 'starts;
            }
        }
        groups.push(vec![start]);
    }
    let mut classes: Vec<PoleClass> = Vec::new();
    for group in groups {
        let mut base: Basic = group[0].clone();
        for start in &group[1..] {
            if integer_offset(start, &base)?.is_some_and(|offset| sign * offset < 0) {
                base = start.clone();
            }
        }
        // the points where the order of the poles changes: the starts of the poles of the side, the zeros of the
        // denominators, the poles of the other side (where the function is not defined)
        let mut marks: Vec<i64> = Vec::new();
        for start in &group {
            marks.push(sign * integer_offset(start, &base)?.unwrap_or(0));
        }
        let (cancelling, finite): (Vec<Basic>, Vec<Basic>) = if right {
            let mut finite: Vec<Basic> = lowered(&g.bother)?;
            finite.extend(lowered(&g.an)?);
            (g.aother.clone(), finite)
        } else {
            (lowered(&g.bother)?, g.aother.iter().chain(&g.bm).cloned().collect())
        };
        let mut count: i64 = 0;
        for e in &cancelling {
            if let Some(offset) = integer_offset(e, &base)? {
                marks.push(sign * offset);
                count += 1;
            }
        }
        for e in &finite {
            if let Some(offset) = integer_offset(e, &base)? {
                marks.push(sign * offset);
            }
        }
        let end: i64 = marks.iter().map(|mark| mark.saturating_add(1)).fold(0, i64::max);
        if end > MOST_SHIFTS {
            return Ok(None);
        }
        let size: i64 = group.len() as i64;
        classes.push(PoleClass {
            base,
            sign,
            end,
            limit_order: size - count,
            size,
        });
    }
    Ok(Some(classes))
}

/// The real part of a number `e` as a float, `None` for a symbolic one
/// (`_real_part`).
fn real_part(e: &Basic) -> Option<f64> {
    if !e.free_symbols().is_empty() {
        return None;
    }
    if let Some(v) = e.as_rational() {
        return Some(v.to_f64().value());
    }
    Some(parts(&numeric_value(e, 53)?).0.to_f64().value())
}

/// The sign of `re(u - v)` when it is decided, `None` otherwise
/// (`_exact_level_difference`).
fn exact_level_difference(u: &Basic, v: &Basic) -> PolyResult<Option<i64>> {
    let d: Basic = re(&sub(u, v)?)?;
    Ok(if is_true(&d, Predicate::zero) {
        Some(0)
    } else if is_true(&d, Predicate::positive) {
        Some(1)
    } else if is_true(&d, Predicate::negative) {
        Some(-1)
    } else {
        None
    })
}

/// A leading pole: the point, its order and its term.
pub type Pole = (Basic, i64, Basic);

/// The leading terms of the expansion (at 0 on the right, at infinity on the
/// left): `(s0, r, T)` for the poles of the least level `sign*re(s0)` whose
/// residue is not zero, all of them when several have that level; `[]` when
/// there is no pole; `None` when the levels cannot be compared.
pub fn first_poles(g: &GammaData, right: bool, z: &Basic) -> PolyResult<Option<Vec<Pole>>> {
    let Some(classes) = pole_classes(g, right)? else {
        return Ok(None);
    };
    let mut firsts: Vec<Pole> = Vec::new();
    for c in &classes {
        for d in 0..=c.end {
            if d == c.end && c.limit_order <= 0 {
                break;
            }
            let point: Basic = c.point(d)?;
            let Some((order, term)) = residue_term(g, &point, z, right, None)? else {
                return Ok(None);
            };
            if order > 0 {
                firsts.push((point, order, term));
                break;
            }
        }
    }
    let sign: i64 = if right { 1 } else { -1 };
    let mut least: Vec<Pole> = Vec::new();
    for candidate in firsts {
        let Some(first) = least.first() else {
            least.push(candidate);
            continue;
        };
        let comparison: Option<i64> =
            exact_level_difference(&(ex(sign) * &candidate.0).get()?, &(ex(sign) * &first.0).get()?)?;
        match comparison {
            None => return Ok(None),
            Some(-1) => least = vec![candidate],
            Some(0) => least.push(candidate),
            Some(_) => {}
        }
    }
    Ok(Some(least))
}

/// A class of poles with a symbolic point `s0`: `(z**s0, T, R)`, its terms
/// `z**s0*T` and its rest `z**s0*R`.
pub struct Relative {
    pub power: Basic,
    pub terms: Basic,
    pub rest: Basic,
}

/// The terms of an expansion and the bounds of its rest: `terms` the sum of
/// the terms of the classes of poles with a number for the real part of their
/// points, `rest` the powers `z**s` (times `log(z)**j`) of the order of the
/// first terms left out; `relative` the classes with a symbolic point (the
/// symbolic power a factor of the order term: `O(x**(a + 3))` cannot be
/// compared with the order asked for).
pub struct Expansion {
    pub terms: Basic,
    pub rest: Vec<Basic>,
    pub relative: Vec<Relative>,
}

impl Expansion {
    /// Whether there is no term.
    pub fn is_empty(&self) -> bool {
        self.terms == Basic::zero() && self.relative.is_empty()
    }

    /// The terms in `x` with their rests: the numerical classes expanded to
    /// `O(x**n)`, the symbolic ones as their power times their terms and rest
    /// (`Expansion.series`).
    pub fn series(&self, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
        let zero: Basic = Basic::zero();
        let mut parts: Vec<Basic> = Vec::new();
        if self.terms != zero {
            parts.push(eval_nseries(&self.terms, x, n, logx, cdir)?);
        }
        for r in &self.rest {
            parts.push(order_of(r, x)?);
        }
        for class in &self.relative {
            let inner: Basic = if class.rest == zero {
                class.terms.clone()
            } else {
                add(&[class.terms.clone(), order_of(&class.rest, x)?])?
            };
            parts.push(mul(&[class.power.clone(), inner])?);
        }
        add(&parts)
    }

    /// [`Expansion::series`], `None` for the errors which the Python catches
    /// (`TypeError`: the core's orders of the powers with complex exponents).
    fn series_if_known(&self, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> O {
        match self.series(x, n, logx, cdir) {
            Ok(series) => Ok(Some(series)),
            Err(e) if caught(&e, true, true, true, false) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// The terms of the poles of the level `sign*re(s0) < bound` (for a class with
/// a symbolic point, of `d < bound` from its first point), and the rest; `None`
/// when a pole is not known or there are too many terms.
pub fn residue_expansion(g: &GammaData, right: bool, z: &Basic, bound: &Rat) -> PolyResult<Option<Expansion>> {
    let Some(classes) = pole_classes(g, right)? else {
        return Ok(None);
    };
    let mut terms: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    let mut relative: Vec<Relative> = Vec::new();
    let sign: i64 = if right { 1 } else { -1 };
    let mut absolute_logs: Option<i64> = None;
    let limit: f64 = bound.to_f64().value();
    let whole = |r: &Rat| -> i64 { i64::try_from(&rat_ceil(r)).unwrap_or(i64::MAX) };
    for c in &classes {
        let exact: Basic = re(&(ex(sign) * &c.base).get()?)?;
        let level: Option<f64> = real_part(&exact);
        let count: i64 = match (exact.as_rational(), level) {
            // the d with level + d < bound
            (Some(own), _) => whole(&(bound.clone() - own.clone())).max(0),
            // in d, from the first point of the class
            (None, None) => whole(bound),
            (None, Some(level)) => ((limit - level).ceil() as i64).max(0),
        };
        if count > MOST_TERMS {
            return Ok(None);
        }
        let base: Option<&Basic> = if level.is_none() { Some(&c.base) } else { None };
        let mut own: Vec<Basic> = Vec::new();
        for d in 0..count {
            if d >= c.end && c.limit_order <= 0 {
                break;
            }
            let Some((order, term)) = residue_term(g, &c.point(d)?, z, right, base)? else {
                return Ok(None);
            };
            if order > 0 {
                own.push(term);
            }
        }
        let ended: bool = count >= c.end && c.limit_order <= 0;
        let logs: i64 = c.size - 1;
        if level.is_none() {
            if !own.is_empty() || !ended {
                relative.push(Relative {
                    power: ex(z).pow(&c.base).get()?,
                    terms: add(&own)?,
                    rest: if ended {
                        Basic::zero()
                    } else {
                        (ex(z).pow(sign * count) * ex(log(z)).pow(logs)).get()?
                    },
                });
            }
            continue;
        }
        terms.extend(own);
        if ended {
            continue;
        }
        absolute_logs = Some(absolute_logs.unwrap_or(0).max(logs));
    }
    if let Some(logs) = absolute_logs {
        let exponent: Basic = (ex(sign) * Basic::from_rational(bound.clone())).get()?;
        rest.push((ex(z).pow(exponent) * ex(log(z)).pow(logs)).get()?);
    }
    Ok(Some(Expansion {
        terms: add(&terms)?,
        rest,
        relative,
    }))
}

// --- the formal exponential solutions of the differential equations -------------------------------------------

/// The coefficients of a series by their index.
type Series = BTreeMap<i64, Basic>;

fn put(series: &mut Series, j: i64, term: Basic) -> PolyResult<()> {
    let sum: Basic = match series.get(&j) {
        Some(known) => add(&[known.clone(), term])?,
        None => term,
    };
    series.insert(j, sum);
    Ok(())
}

/// `(D - shift)` on `sum(c_j*t**(mu - j))` (`j` the keys) with `D = t/sigma*d/dt
/// + scale*t` (the operator `z*d/dz` on `exp(lam*t)*f(t)`, `t = z**(1/sigma)`,
/// `scale = lam/sigma`) (`_apply_factor`).
fn apply_factor(series: &Series, mu: &Basic, shift: &Basic, sigma: i64, scale: &Basic) -> PolyResult<Series> {
    let mut result: Series = Series::new();
    for (j, c) in series {
        let own: Basic = ((ex(mu) - *j) / sigma - shift).get()?;
        put(&mut result, *j, (ex(own) * c).get()?)?;
        put(&mut result, *j - 1, (ex(scale) * c).get()?)?;
    }
    Ok(result)
}

/// `(mu, [M_0 = 1, M_1, ...])` of the formal solution
/// `exp(lam*t)*t**mu*sum(M_k*t**(-k))`, `t = z**(1/sigma)`, of
/// `zeta*z*prod(theta - alpha)*w = prod(theta - beta)*w` (`theta = z*d/dz`,
/// `sigma = len(betas) - len(alphas) > 0`, `(lam/sigma)**sigma = zeta`); `None`
/// when these do not hold. `mu = sum(beta) - sum(alpha) - (q + p - 1)/2` and
/// `M_k` from the equation of the power `t**(mu + q - k - 1)`, whose coefficient
/// of `M_k` is `(lam/sigma)**(q - 1)*k`.
pub fn exponential_coefficients(
    alphas: &[Basic],
    betas: &[Basic],
    zeta: i64,
    lam: &Basic,
    count: i64,
) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let (p, q): (i64, i64) = (alphas.len() as i64, betas.len() as i64);
    let sigma: i64 = q - p;
    if sigma <= 0 {
        return Ok(None);
    }
    let zero = |e: &Basic| is_true(e, Predicate::zero);
    let scale: Basic = (ex(lam) / sigma).get()?;
    if !zero(&expand_default(&(ex(&scale).pow(sigma) - zeta).get()?)?) {
        return Ok(None);
    }
    let mu: Basic = (ex(add(betas)) - add(alphas) - Basic::from_rational(rat(q + p - 1, 2))).get()?;
    // `L(t**(mu - k))` as the coefficients of `t**(mu + q - j)`
    let image = |k: i64| -> PolyResult<Series> {
        crate::timeout::check()?;
        let mut upper: Series = Series::from([(k, Basic::one())]);
        for alpha in alphas {
            upper = apply_factor(&upper, &mu, alpha, sigma, &scale)?;
        }
        let mut lower: Series = Series::from([(k, Basic::one())]);
        for beta in betas {
            lower = apply_factor(&lower, &mu, beta, sigma, &scale)?;
        }
        let mut total: Series = Series::new();
        // (t**sigma*t**(mu - j) is t**(mu + q - (j + p)))
        for (j, c) in &upper {
            put(&mut total, j + p, (ex(zeta) * c).get()?)?;
        }
        for (j, c) in &lower {
            put(&mut total, j + q, (-ex(c)).get()?)?;
        }
        Ok(total)
    };
    let coefficient = |series: &Series, j: i64| -> Basic { series.get(&j).cloned().unwrap_or_else(Basic::zero) };
    let mut coefficients: Vec<Basic> = vec![Basic::one()];
    let mut images: Vec<Series> = vec![image(0)?];
    // (the equations of the powers t**(mu + q) and t**(mu + q - 1) hold by the choice of lam and mu)
    for j in [0, 1] {
        if !zero(&expand_default(&coefficient(&images[0], j))?) {
            return Ok(None);
        }
    }
    for k in 1..count {
        images.push(image(k)?);
        let own: Basic = expand_default(&coefficient(&images[k as usize], k + 1))?;
        if !is_false(&own, Predicate::zero) {
            return Ok(None);
        }
        let mut known: Vec<Basic> = Vec::new();
        for i in 0..k as usize {
            known.push(mul(&[coefficients[i].clone(), coefficient(&images[i], k + 1)])?);
        }
        coefficients.push(expand_default(&(-ex(add(&known)) / own).get()?)?);
    }
    Ok(Some((mu, coefficients)))
}

// --- the variable ---------------------------------------------------------------------------------------------

/// How the argument `z` of a function tends to 0 or to an infinity as `x`
/// tends to 0: `z ~ c*x**rho` and the argument `theta` of `z` there (`None`
/// when not known).
pub struct Approach {
    pub rho: Rat,
    pub theta: Option<f64>,
}

/// The [`Approach`] of `z`; `None` when the leading term is not a power of `x`
/// with a nonzero rational exponent.
pub fn approach(z: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Approach>> {
    let (c, rho): (Basic, Basic) = match leadterm(z, x, logx, cdir) {
        Ok(found) => found,
        Err(PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) if caught(&e, true, true, false, false) => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some(exponent) = rho.as_rational().filter(|r| **r != Rat::ZERO) else {
        return Ok(None);
    };
    if c.free_symbols().contains(x) {
        return Ok(None);
    }
    let direction: Basic = if is_false(cdir, Predicate::zero) {
        cdir.clone()
    } else {
        Basic::one()
    };
    let mut theta: Option<f64> = None;
    if c.free_symbols().is_empty() && direction.free_symbols().is_empty() {
        let number: Basic = (ex(&c) * ex(&direction).pow(&rho)).get()?;
        let argument = |w: &crate::core::evalf::Complex| -> Option<f64> {
            if w.is_zero() {
                return None;
            }
            Some(parts(&w.ln()).1.to_f64().value())
        };
        theta = match crate::functions::elementary::polar::polar_sheet(&number, 53) {
            Some((w, n)) => argument(&w).map(|a| a + 2.0 * std::f64::consts::PI * n as f64),
            None => numeric_value(&number, 53).as_ref().and_then(argument),
        };
    }
    Ok(Some(Approach {
        rho: exponent.clone(),
        theta,
    }))
}

/// Whether `|theta| < width*pi` with a margin for the rounding
/// (`_inside_sector`).
fn inside_sector(theta: Option<f64>, width: &Rat) -> bool {
    theta.is_some_and(|t| t.abs() < width.to_f64().value() * std::f64::consts::PI - 1e-9)
}

// --- the G-function -------------------------------------------------------------------------------------------

/// `(E, P, S, t)`: an exponential, a power, a sum in `1/t` and `t`.
type Parts = (Basic, Basic, Basic, Basic);

/// `sum(M_k*t**(-k))`.
fn sum_of_powers(coefficients: &[Basic], t: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in coefficients.iter().enumerate() {
        terms.push((ex(c) * ex(t).pow(-(k as i64))).get()?);
    }
    add(&terms)
}

/// `(E, P, S, t)` with `G^{q,0}_{p,q}(z) ~ E*P*S`, `E` the exponential, `P` the
/// power and `S = sum(M_k*t**(-k))` to `count` terms (`t = z**(1/sigma)`) at
/// infinity; `None` for another function (`_exponentially_small_g`).
fn exponentially_small_g(g: &GammaData, z: &Basic, count: i64) -> PolyResult<Option<Parts>> {
    if !g.an.is_empty() || !g.bother.is_empty() || g.p() >= g.q() {
        return Ok(None);
    }
    let sigma: i64 = (g.q() - g.p()) as i64;
    let one: Basic = Basic::one();
    let alphas: Vec<Basic> = g.aother.iter().map(|a| sub(a, &one)).collect::<PolyResult<_>>()?;
    // (DLMF 16.21.1: (-1)**(p - m - n)*z*prod(theta - a + 1)*w = prod(theta - b)*w, here m = q, n = 0)
    let Some((mu, coefficients)) = exponential_coefficients(&alphas, &g.bm, alternating(sigma), &int(-sigma), count)?
    else {
        return Ok(None);
    };
    let t: Basic = ex(z).pow(Basic::from_rational(rat(1, sigma))).get()?;
    let power: Basic = mul(&[
        (ex(2) * Basic::pi())
            .pow(Basic::from_rational(rat(sigma - 1, 2)))
            .get()?,
        (ex(1) / ex(sigma).pow(Basic::half())).get()?,
        ex(z).pow(ex(mu) / sigma).get()?,
    ])?;
    let exponential: Basic = crate::functions::elementary::exponential::exp(&(ex(-sigma) * &t).get()?)?;
    let terms: Basic = sum_of_powers(&coefficients, &t)?;
    Ok(Some((exponential, power, terms, t)))
}

/// `Rational(n*rho.q, abs(rho.p))`.
fn asked_level(n: i64, rho: &Rat) -> Rat {
    let magnitude: Rat = if *rho < Rat::ZERO { -rho.clone() } else { rho.clone() };
    Rat::from(Int::from(n)) / magnitude
}

/// The number of terms in `1/t`, `t = z**(1/sigma)`, to `O(x**n)`.
fn exponential_count(n: i64, sigma: i64, rho: &Rat) -> i64 {
    let count: Rat = asked_level(n, rho) * Rat::from(Int::from(sigma));
    i64::try_from(&rat_ceil(&count))
        .unwrap_or(i64::MAX)
        .clamp(1, MOST_TERMS)
}

fn order_of(e: &Basic, x: &Basic) -> R {
    order(e, &[(x.clone(), Basic::zero())])
}

/// The series to `O(x**n)` of `meijerg(an, aother, bm, bother, z)` (`lists`)
/// when `z` tends to 0 or to an infinity as `x` tends to 0 from the side
/// `cdir`, the parameters being free of `x`; `None` where it is not known.
pub fn g_expansion(g: &GammaData, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> O {
    let Some(way) = approach(z, x, logx, cdir)? else {
        return Ok(None);
    };
    let right: bool = way.rho > Rat::ZERO;
    if !expansion_holds(g, right, way.theta) {
        if no_poles_on_the_side(g, right) {
            // no residue on the side: the exponential expansion alone, on the lines |arg(z)| = delta*pi too
            return small_g_expansion(g, right, z, x, n, &way);
        }
        return Ok(None);
    }
    let bound: Rat = asked_level(n, &way.rho);
    let Some(expansion) = residue_expansion(g, right, z, &bound)? else {
        return Ok(None);
    };
    if expansion.is_empty() && !convergent(g, right) {
        // smaller than every power: the exponential expansion
        return small_g_expansion(g, right, z, x, n, &way);
    }
    expansion.series_if_known(x, n, logx, cdir)
}

/// Whether the integrand has no gamma factor with poles on the side
/// (`not (g.bm if right else g.an)`).
fn no_poles_on_the_side(g: &GammaData, right: bool) -> bool {
    if right {
        g.bm.is_empty()
    } else {
        g.an.is_empty()
    }
}

/// Whether the expansion of the side is the convergent series of the function
/// (`p <= q` at 0, `p >= q` at infinity) (`_convergent`).
fn convergent(g: &GammaData, right: bool) -> bool {
    if right {
        g.p() <= g.q()
    } else {
        g.p() >= g.q()
    }
}

/// Whether the expansion by the residues of the side holds where `z` goes (see
/// the module) (`_expansion_holds`).
fn expansion_holds(g: &GammaData, right: bool, theta: Option<f64>) -> bool {
    let delta: Rat = g.delta();
    convergent(g, right) || (delta > Rat::ZERO && inside_sector(theta, &delta))
}

/// `(E, P, S, t)`: `G ~ E*P*S` with the exponential `E`, the power `P` and the
/// sum `S` of the exponential expansion of `G^{q,0}_{p,q}` at infinity (or of
/// `G^{0,p}_{p,q}` at 0, by `z -> 1/z`) in its sector, to `count` terms in
/// `1/t`; `None` for another function or outside the sector (`_small_g_parts`).
fn small_g_parts(g: &GammaData, right: bool, z: &Basic, way: &Approach, count: i64) -> PolyResult<Option<Parts>> {
    // (Luke's sector is |arg(z)| < (sigma + 1)*pi; the principal powers of the formula hold on (-pi, pi))
    if !inside_sector(way.theta, &Rat::ONE) {
        return Ok(None);
    }
    if right {
        return exponentially_small_g(&g.inverted()?, &(ex(1) / z).get()?, count);
    }
    exponentially_small_g(g, z, count)
}

/// The exponential expansion of [`small_g_parts`] to `O(x**n)` relative to its
/// first term (`_small_g_expansion`).
fn small_g_expansion(g: &GammaData, right: bool, z: &Basic, x: &Basic, n: i64, way: &Approach) -> O {
    let (p, q): (i64, i64) = (g.p() as i64, g.q() as i64);
    let sigma: i64 = if right { p - q } else { q - p };
    if sigma <= 0 {
        return Ok(None);
    }
    let count: i64 = exponential_count(n, sigma, &way.rho);
    let Some(found) = small_g_parts(g, right, z, way, count)? else {
        return Ok(None);
    };
    exponential_series(found, count, x).map(Some)
}

/// `E*P*(S + O(t**(-count)))`.
fn exponential_series(found: Parts, count: i64, x: &Basic) -> R {
    let (exponential, power, terms, t) = found;
    let rest: Basic = order_of(&ex(t).pow(-count).get()?, x)?;
    mul(&[exponential, power, add(&[terms, rest])?])
}

fn leading(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    as_leading_term(e, std::slice::from_ref(x), logx, cdir)
}

/// The leading term in `x` of `meijerg(an, aother, bm, bother, z)` when `z`
/// tends to 0 or to an infinity; `None` where it is not known (`0` where the
/// function vanishes near the point).
pub fn g_leading_term(g: &GammaData, z: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> O {
    let Some(way) = approach(z, x, logx, cdir)? else {
        return Ok(None);
    };
    let right: bool = way.rho > Rat::ZERO;
    if !expansion_holds(g, right, way.theta) {
        if no_poles_on_the_side(g, right) {
            if let Some((exponential, power, _, _)) = small_g_parts(g, right, z, &way, 1)? {
                return mul(&[exponential, leading(&power, x, logx, cdir)?]).map(Some);
            }
        }
        return Ok(None);
    }
    let Some(poles) = first_poles(g, right, z)? else {
        return Ok(None);
    };
    if poles.is_empty() {
        if convergent(g, right) {
            // the series of the function has no term: it is 0 there
            return Ok(Some(Basic::zero()));
        }
        let Some((exponential, power, _, _)) = small_g_parts(g, right, z, &way, 1)? else {
            return Ok(None);
        };
        // (the exponential stays as it is: its leading term is not the exponential of the leading term of its
        // argument)
        return mul(&[exponential, leading(&power, x, logx, cdir)?]).map(Some);
    }
    // (each term on its own: of the same order, z**(1/7) and z**(1/7 + I), the core's leading term of the sum keeps
    // one of them)
    let terms: Vec<Basic> = poles
        .iter()
        .map(|(_, _, term)| leading(term, x, logx, cdir))
        .collect::<PolyResult<_>>()?;
    add(&terms).map(Some)
}

// --- the hypergeometric function at infinity ------------------------------------------------------------------

/// `prod(gamma(b))/prod(gamma(a))`.
fn gamma_quotient(ap: &[Basic], bq: &[Basic]) -> R {
    let product = |list: &[Basic]| -> R { mul(&list.iter().map(gamma).collect::<PolyResult<Vec<Basic>>>()?) };
    (ex(product(bq)) / product(ap)).get()
}

/// `(K, g)` with `hyper(ap, bq, z) = K*G_g(-z)` ([DLMF] 16.18.1) (`_as_g`).
fn as_g(ap: &[Basic], bq: &[Basic]) -> PolyResult<(Basic, GammaData)> {
    let g: GammaData = GammaData {
        an: one_minus(ap)?,
        aother: vec![],
        bm: vec![Basic::zero()],
        bother: one_minus(bq)?,
    };
    Ok((gamma_quotient(ap, bq)?, g))
}

/// Whether no parameter is or may be a nonpositive integer (the function would
/// be a polynomial, or not defined) (`_no_pole_parameters`).
fn no_pole_parameters(ap: &[Basic], bq: &[Basic]) -> bool {
    !ap.iter()
        .chain(bq)
        .any(|c| nonpositive_integer(c).is_some() || maybe_pole(c))
}

/// The distance of an argument to a line of the plane below which it is on the
/// line (`_ON_LINE`).
const ON_LINE: f64 = 1e-9;

/// The argument in `(-pi, pi]` of `z` from the approach of `-z`
/// (`_argument_of_z`).
fn argument_of_z(way: &Approach) -> Option<f64> {
    use std::f64::consts::PI;
    let theta: f64 = way.theta?;
    if theta.abs() < ON_LINE {
        return Some(PI);
    }
    Some(if theta > 0.0 { theta - PI } else { theta + PI })
}

/// The series to `O(x**n)` of `hyper(ap, bq, z)` where `z` tends to an infinity
/// as `x` tends to 0, for constant parameters; `None` where it is not known
/// (see the module).
pub fn hyper_expansion_at_infinity(
    ap: &[Basic],
    bq: &[Basic],
    z: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> O {
    if !no_pole_parameters(ap, bq) {
        return Ok(None);
    }
    let (p, q) = (ap.len(), bq.len());
    let w: Basic = (-ex(z)).get()?;
    let Some(way) = approach(&w, x, logx, cdir)?.filter(|way| way.rho < Rat::ZERO) else {
        return Ok(None);
    };
    let (constant, g) = as_g(ap, bq)?;
    if p == q + 1 || (p == q && inside_sector(way.theta, &rat(1, 2))) {
        return match g_expansion(&g, &w, x, n, logx, cdir)? {
            Some(series) => times(&constant, &series).map(Some),
            None => Ok(None),
        };
    }
    let Some(theta) = argument_of_z(&way).filter(|_| p <= q + 1) else {
        return Ok(None);
    };
    let kappa: i64 = q as i64 - p as i64 + 1;
    let half: f64 = std::f64::consts::FRAC_PI_2;
    if kappa == 1 {
        // (pi/2 < |arg(z)| <= pi: the algebraic expansion above)
        if theta.abs() < half - ON_LINE {
            return hyper_exponential(ap, bq, z, x, n, &way);
        }
        if (theta.abs() - half).abs() < ON_LINE {
            return waves_and_algebraic(ap, bq, z, x, n, logx, cdir, &way, &[0], true);
        }
        return Ok(None);
    }
    if (theta.abs() - 2.0 * half).abs() >= ON_LINE {
        return hyper_exponential(ap, bq, z, x, n, &way);
    }
    let Some(side) = super::bessel_asymptotics::ray(z, x, logx)?.and_then(|located| located.side) else {
        return Ok(None);
    };
    // (DLMF 16.11.8, 16.11.9 on the negative axis, from the side of z: E(z) + E(z*exp(-2*pi*I*side)), and
    // H(z*exp(-pi*I*side)) = H(-z) for kappa = 2; for kappa >= 3 the waves grow and H is negligible)
    waves_and_algebraic(ap, bq, z, x, n, logx, cdir, &way, &[0, -side], kappa == 2)
}

/// `sum(E(z*exp(2*pi*I*turn)))` (each to the relative order `x**n`) plus, for
/// `algebraic`, `H(-z)` to the order of their rests: the expansion of `hyper(ap,
/// bq, z)` on the lines where several of them have the same size ([DLMF]
/// 16.11.7-16.11.9) (`_waves_and_algebraic`).
#[allow(clippy::too_many_arguments)]
fn waves_and_algebraic(
    ap: &[Basic],
    bq: &[Basic],
    z: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
    way: &Approach,
    turns: &[i64],
    algebraic: bool,
) -> O {
    let kappa: i64 = bq.len() as i64 - ap.len() as i64 + 1;
    let count: i64 = exponential_count(n, kappa, &way.rho);
    let mut pieces: Vec<Basic> = Vec::new();
    let mut mu: Basic = Basic::zero();
    for turn in turns {
        let Some((found, nu)) = hyper_exponential_parts(ap, bq, z, count, *turn)? else {
            return Ok(None);
        };
        mu = nu;
        pieces.push(exponential_series(found, count, x)?);
    }
    if algebraic {
        let exact: Basic = re(&((ex(count) - &mu) / kappa).get()?)?;
        let Some(level) = exact.as_rational() else {
            return Ok(None);
        };
        let w: Basic = (-ex(z)).get()?;
        let (constant, g) = as_g(ap, bq)?;
        let Some(expansion) = residue_expansion(&g, false, &w, level)? else {
            return Ok(None);
        };
        if !expansion.is_empty() {
            // (the order in x of the last level, so that no term of the expansion is cut)
            let size: Rat = if way.rho < Rat::ZERO {
                -way.rho.clone()
            } else {
                way.rho.clone()
            };
            let reach: i64 = i64::try_from(&rat_ceil(&(level.clone() * size)))
                .unwrap_or(i64::MAX - 1)
                .saturating_add(1);
            let Some(series) = expansion.series_if_known(x, n.max(reach), logx, cdir)? else {
                return Ok(None);
            };
            pieces.push(times(&constant, &series)?);
        }
    }
    add(&pieces).map(Some)
}

/// The first algebraic term of `hyper(ap, bq, z)`, `p = q - 1`, at `-oo` when it
/// is larger than the waves of the order `t**(nu/2)`; `None` otherwise
/// (`_algebraic_above_envelope`).
fn algebraic_above_envelope(
    ap: &[Basic],
    bq: &[Basic],
    z: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> O {
    let nu: Basic = add(&[add(ap)?, (-ex(add(bq))).get()?, Basic::half()])?;
    let envelope: Basic = re(&(ex(nu) / 2).get()?)?;
    let Some(size) = envelope.as_rational() else {
        return Ok(None);
    };
    let w: Basic = (-ex(z)).get()?;
    let (constant, g) = as_g(ap, bq)?;
    let Some(poles) = first_poles(&g, false, &w)?.filter(|poles| !poles.is_empty()) else {
        return Ok(None);
    };
    // (the terms z**s0 larger than the waves: -re(s0) below -envelope)
    let level: Basic = Basic::from_rational(-size.clone());
    for (s0, _, _) in &poles {
        if exact_level_difference(&(-ex(s0)).get()?, &level)? != Some(-1) {
            return Ok(None);
        }
    }
    let terms: Vec<Basic> = poles.into_iter().map(|(_, _, term)| term).collect();
    leading(&mul(&[constant, add(&terms)?])?, x, logx, cdir).map(Some)
}

/// `constant*series` with the constant in the terms (the order terms absorb
/// it) (`_times`).
fn times(constant: &Basic, series: &Basic) -> R {
    let terms: Vec<Basic> = if series.is_add() {
        series.args().to_vec()
    } else {
        vec![series.clone()]
    };
    let (orders, terms): (Vec<Basic>, Vec<Basic>) = terms.into_iter().partition(is_order);
    let mut result: Vec<Basic> = Vec::new();
    for t in &terms {
        result.push(mul(&[constant.clone(), t.clone()])?);
    }
    result.extend(orders);
    add(&result)
}

/// `(E, P, S, t)` with `hyper(ap, bq, z) ~ E*P*S` for `p <= q` as `z` tends to
/// `+oo`: the expansion `E(z)` of [DLMF] 16.11.4, `E` its exponential, `P` its
/// power and `S` its sum to `count` terms in `1/t`, `t = z**(1/kappa)`, with the
/// exponent `nu` of `t` in `P`. With `turn`, those of `E(z*exp(2*pi*I*turn))`:
/// `t` and `P` turned with the principal powers of `z`
/// (`_hyper_exponential_parts`).
fn hyper_exponential_parts(
    ap: &[Basic],
    bq: &[Basic],
    z: &Basic,
    count: i64,
    turn: i64,
) -> PolyResult<Option<(Parts, Basic)>> {
    use crate::functions::elementary::exponential::exp;
    let (p, q) = (ap.len() as i64, bq.len() as i64);
    let kappa: i64 = q - p + 1;
    let alphas: Vec<Basic> = ap.iter().map(|a| (-ex(a)).get()).collect::<PolyResult<_>>()?;
    let mut betas: Vec<Basic> = vec![Basic::zero()];
    betas.extend(one_minus(bq)?);
    let Some((nu, coefficients)) = exponential_coefficients(&alphas, &betas, 1, &int(kappa), count)? else {
        return Ok(None);
    };
    let mut t: Basic = ex(z).pow(Basic::from_rational(rat(1, kappa))).get()?;
    let mut power: Basic = mul(&[
        gamma_quotient(ap, bq)?,
        (ex(2) * Basic::pi()).pow(Basic::from_rational(rat(p - q, 2))).get()?,
        (ex(1) / ex(kappa).pow(Basic::half())).get()?,
        ex(z).pow(ex(nu) / kappa).get()?,
    ])?;
    if turn != 0 {
        let angle: [Basic; 3] = [
            Basic::from_rational(rat(2 * turn, kappa)),
            Basic::pi(),
            Basic::imaginary_unit(),
        ];
        t = mul(&[t, exp(&mul(&angle)?)?])?;
        let [turns, pi, i] = angle;
        power = mul(&[power, exp(&mul(&[turns, pi, i, nu.clone()])?)?])?;
    }
    let terms: Basic = sum_of_powers(&coefficients, &t)?;
    let exponential: Basic = exp(&(ex(kappa) * &t).get()?)?;
    Ok(Some(((exponential, power, terms, t), nu)))
}

/// [`hyper_exponential_parts`] to `O(x**n)` relative to the first term
/// (`_hyper_exponential`).
fn hyper_exponential(ap: &[Basic], bq: &[Basic], z: &Basic, x: &Basic, n: i64, way: &Approach) -> O {
    let kappa: i64 = bq.len() as i64 - ap.len() as i64 + 1;
    let count: i64 = exponential_count(n, kappa, &way.rho);
    match hyper_exponential_parts(ap, bq, z, count, 0)? {
        Some((found, _)) => exponential_series(found, count, x).map(Some),
        None => Ok(None),
    }
}

/// The leading term in `x` of `hyper(ap, bq, z)` where `z` tends to an
/// infinity, for constant parameters; `None` where it is not known.
pub fn hyper_leading_term_at_infinity(
    ap: &[Basic],
    bq: &[Basic],
    z: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> O {
    if !no_pole_parameters(ap, bq) {
        return Ok(None);
    }
    let (p, q) = (ap.len(), bq.len());
    let w: Basic = (-ex(z)).get()?;
    let Some(way) = approach(&w, x, logx, cdir)?.filter(|way| way.rho < Rat::ZERO) else {
        return Ok(None);
    };
    let zero: Basic = Basic::zero();
    let (constant, g) = as_g(ap, bq)?;
    if p == q + 1 || (p == q && inside_sector(way.theta, &rat(1, 2))) {
        return match g_leading_term(&g, &w, x, logx, cdir)? {
            Some(lead) if lead != zero => leading(&mul(&[constant, lead])?, x, logx, cdir).map(Some),
            _ => Ok(None),
        };
    }
    let Some(theta) = argument_of_z(&way).filter(|_| p <= q) else {
        return Ok(None);
    };
    let pi: f64 = std::f64::consts::PI;
    let width: f64 = if p < q { pi } else { pi * 0.5 };
    if theta.abs() < width - ON_LINE {
        // one exponential leads (the exponential stays as it is)
        let Some(((exponential, power, _, _), _)) = hyper_exponential_parts(ap, bq, z, 1, 0)? else {
            return Ok(None);
        };
        return mul(&[exponential, leading(&power, x, logx, cdir)?]).map(Some);
    }
    if p + 1 == q && (theta.abs() - pi).abs() < ON_LINE {
        return algebraic_above_envelope(ap, bq, z, x, logx, cdir);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::denom;

    fn q(p: i64, d: i64) -> Basic {
        Basic::from_rational(rat(p, d))
    }

    #[test]
    fn the_denominator_of_an_exponent() {
        assert_eq!(asked_level(3, &rat(-2, 5)), rat(15, 2));
        assert_eq!(exponential_count(2, 3, &rat(-1, 1)), 6);
        assert_eq!(denom(&asked_level(1, &rat(1, 1))), Int::ONE);
    }

    /// The example of the docstring of `MeijerG._eval_as_leading_term`.
    #[test]
    fn the_exponentially_small_g_function() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[(Predicate::positive, true)]).0;
        let g: GammaData = GammaData::new(&[], &[], &[q(1, 7), q(2, 9)], &[]);
        let z: Basic = (ex(1) / &x).get().unwrap();
        let lead: Option<Basic> = g_leading_term(&g, &z, &x, None, &Basic::zero()).unwrap();
        assert_eq!(lead.unwrap().to_string(), "sqrt(pi)*x**(17/252)*exp(-2/sqrt(x))");
    }

    /// `G(z | -; 0, 0) = 2*besselk(0, 2*sqrt(z))`: a double pole.
    #[test]
    fn a_double_pole_has_a_logarithm() {
        let z: Basic = crate::core::symbol::Symbol::new("z", &[]).0;
        let g: GammaData = GammaData::new(&[], &[], &[int(0), int(0)], &[]);
        let (order, term) = residue_term(&g, &int(0), &z, true, None).unwrap().unwrap();
        assert_eq!(order, 2);
        assert_eq!(term.to_string(), "-log(z) - 2*EulerGamma");
    }
}
