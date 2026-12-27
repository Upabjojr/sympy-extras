//! Port of `sympy_extras/integrals/foxh.py`: integrals over `(0, oo)` through
//! Fox H-functions: the Mellin transform of an H-function and the integral of
//! the product of two.
//!
//! A function `H(eta*x**sigma)` of the Fox H-function `H`
//! ([`crate::functions::special::foxh`]; a G-function is one with unit scales)
//! has the Mellin transform ([KS] chapter 2; [MSH] chapter 2)
//!
//! ```text
//! int_0^oo x**(rho - 1) H(eta x**sigma) dx = 1/sigma eta**(-rho/sigma) Theta(rho/sigma),
//! ```
//!
//! `Theta` the integrand of its Mellin–Barnes integral, and the integral of
//! the product of two of them is an H-function of `eta1*eta2**(-sigma1/sigma2)`
//! ([MSH] theorem 2.9):
//!
//! ```text
//! int_0^oo x**(rho - 1) H1(eta1 x**sigma1) H2(eta2 x**sigma2) dx
//!     = 1/sigma2 eta2**(-rho/sigma2) 1/(2 pi i) int Theta1(s) Theta2((rho - sigma1 s)/sigma2)
//!       (eta1 eta2**(-sigma1/sigma2))**(-s) ds,
//! ```
//!
//! the gamma functions of `Theta2` at `(rho - sigma1*s)/sigma2` being those of
//! an H-function in `s` with the scales of `H2` times `sigma1/sigma2` and the
//! parameters `1 - b - B*rho/sigma2`, the roles of its `a` and `b` lists
//! exchanged. Unlike the theorems on two G-functions, the exponents need not be
//! commensurable: the integral of `exp(-x)*besselj(0, x**sqrt(2))` is an
//! H-function with the scale `1/(2*sqrt(2))`, which no G-function is.
//!
//! The conditions are sufficient, not necessary; they are those of the proof by
//! Fubini's theorem (the theorem of [MSH] is stated under similar ones): the
//! Mellin–Barnes integral of `H1` converges absolutely on a vertical line
//! `Re(s) = gamma` (`a1* > 0` and `|arg eta1| < a1* pi/2`, [KS] chapter 1) and
//! `x**(rho - sigma1*gamma - 1)*H2(eta2*x**sigma2)` is absolutely integrable, by
//! the orders of `H2` at 0 and at infinity ([KS] chapter 1, Braaksma's for `n =
//! 0`; for `a2* = 0`, only with unit scales, the oscillating order `(Re(mu) +
//! 1/2)/Delta` of [L] chapter 5). The line exists when every lower bound of
//! `gamma` is below every upper bound; the roles of the two functions are then
//! exchanged, and the integral holds where either set of conditions does. The
//! integrand is written as such a product by the table of
//! [`crate::integrals::meijerint::rewrite_single`] (the exponents of `x` in the
//! arguments may be irrational: the exponentials of a sum are split first), or
//! by the Wright, Mittag-Leffler and Fox H-functions themselves.
//!
//! References
//! ==========
//!
//! - [MSH] A. M. Mathai, R. K. Saxena, H. J. Haubold, *The H-Function: Theory
//!   and Applications*, Springer, 2010.
//! - [KS] A. A. Kilbas, M. Saigo, *H-Transforms: Theory and Applications*,
//!   Chapman & Hall/CRC, 2004.
//! - [L] Y. L. Luke, *The special functions and their approximations*, volume
//!   1, Academic Press, 1969.

use super::expression::{ex, E};
use super::meijerint::*;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::core::function::Hints;
use crate::error::PolyResult;
use crate::functions::special::foxh::{
    as_meijerg, as_wright, foxh, foxh_lists, mittag_leffler_as_foxh, wright_phi_as_foxh, HLists, HPair,
};

type R = PolyResult<Basic>;

fn is_foxh(e: &Basic) -> bool {
    matches!(e.head(), Head::FoxH)
}

/// An H-function of `eta*x**sigma`: its four lists of pairs `(parameter,
/// scale)`, `eta` and `sigma` (a number) (`ScaledH`).
#[derive(Debug, Clone)]
pub struct ScaledH {
    pub an: Vec<HPair>,
    pub aother: Vec<HPair>,
    pub bm: Vec<HPair>,
    pub bother: Vec<HPair>,
    pub eta: Basic,
    pub sigma: Basic,
}

/// `get_coeff_exp`, `None` when the expression is not a monomial.
pub(super) fn monomial_of(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    match get_coeff_exp(e, x) {
        Ok(found) => Ok(Some(found)),
        Err(e) if is_coeff_exp_error(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

impl ScaledH {
    fn new(lists: HLists, eta: Basic, sigma: Basic) -> ScaledH {
        let [an, aother, bm, bother] = lists;
        ScaledH {
            an,
            aother,
            bm,
            bother,
            eta,
            sigma,
        }
    }

    /// The H-function of a `FoxH` or `MeijerG` node (or a Wright or
    /// Mittag-Leffler function) of an argument `eta*x**sigma`, with `sigma` a
    /// nonzero real number; `None` otherwise (`ScaledH.from_node`).
    pub fn from_node(given: &Basic, x: &Basic) -> PolyResult<Option<ScaledH>> {
        let mut node: Basic = given.clone();
        let converted: Option<Option<Basic>> = match func(given) {
            Some(Function::WrightPhi) => Some(wright_phi_as_foxh(given)?),
            Some(Function::MittagLeffler) => Some(mittag_leffler_as_foxh(given)?),
            _ => None,
        };
        if let Some(h) = converted {
            let Some(h) = h.filter(is_foxh) else { return Ok(None) };
            node = h;
        }
        let (all, argument): (HLists, Basic) = if is_meijerg(&node) {
            let unit = |v: Vec<Basic>| -> Vec<HPair> { v.into_iter().map(|p| (p, one())).collect() };
            (lists(&node).map(unit), g_argument(&node))
        } else if is_foxh(&node) {
            (foxh_lists(&node), node.args()[2].clone())
        } else {
            return Ok(None);
        };
        if all.iter().flatten().any(|(p, a)| !free_of(p, x) || !free_of(a, x)) {
            return Ok(None);
        }
        let Some((eta, sigma)) = monomial_of(&argument, x)? else {
            return Ok(None);
        };
        if !crate::core::assumptions::is_number(&sigma)
            || !yes(&sigma, Predicate::extended_real)
            || is(&sigma, Predicate::zero) != Some(false)
            || is(&eta, Predicate::zero) != Some(false)
        {
            return Ok(None);
        }
        Ok(Some(ScaledH::new(all, eta, sigma)))
    }

    /// The same function as an H-function of `x**(-sigma)`: `H^{m,n}_{p,q}[z |
    /// (a, A); (b, B)] = H^{n,m}_{q,p}[1/z | (1 - b, B); (1 - a, A)]` ([KS]
    /// chapter 1) (`flipped`).
    pub fn flipped(&self) -> PolyResult<ScaledH> {
        let tr = |pairs: &[HPair]| -> PolyResult<Vec<HPair>> {
            pairs.iter().map(|(p, a)| Ok((s2(&one(), p)?, a.clone()))).collect()
        };
        Ok(ScaledH::new(
            [tr(&self.bm)?, tr(&self.bother)?, tr(&self.an)?, tr(&self.aother)?],
            d2(&one(), &self.eta)?,
            m2(&int(-1), &self.sigma)?,
        ))
    }

    fn upper(&self) -> impl Iterator<Item = &HPair> {
        self.an.iter().chain(&self.aother)
    }

    fn lower(&self) -> impl Iterator<Item = &HPair> {
        self.bm.iter().chain(&self.bother)
    }

    /// Whether every scale is 1 (`unit_scales`).
    pub fn unit_scales(&self) -> bool {
        self.upper().chain(self.lower()).all(|(_, a)| *a == one())
    }

    /// `a*` ([KS] chapter 1) (`a_star`).
    pub fn a_star(&self) -> R {
        let mut total: E = ex(0);
        for (_, a) in &self.an {
            total = total + a;
        }
        for (_, a) in &self.aother {
            total = total - a;
        }
        for (_, b) in &self.bm {
            total = total + b;
        }
        for (_, b) in &self.bother {
            total = total - b;
        }
        total.get()
    }

    /// `Delta` ([KS] chapter 1) (`delta`).
    pub fn delta(&self) -> R {
        let mut total: E = ex(0);
        for (_, b) in self.lower() {
            total = total + b;
        }
        for (_, a) in self.upper() {
            total = total - a;
        }
        total.get()
    }

    /// `mu` ([KS] chapter 1) (`mu`).
    pub fn mu(&self) -> R {
        let excess: i64 = self.upper().count() as i64 - self.lower().count() as i64;
        let mut total: E = ex(rational(excess, 2));
        for (b, _) in self.lower() {
            total = total + b;
        }
        for (a, _) in self.upper() {
            total = total - a;
        }
        total.get()
    }

    /// The integrand of the Mellin–Barnes integral at `s`, without `z**(-s)`
    /// (`theta`).
    pub fn theta(&self, s: &Basic) -> R {
        let rising = |p: &Basic, a: &Basic| -> R { gamma(&a2(p, &m2(a, s)?)?) };
        let falling = |p: &Basic, a: &Basic| -> R { gamma(&s2(&s2(&one(), p)?, &m2(a, s)?)?) };
        let mut result: Basic = one();
        for (b, scale) in &self.bm {
            result = m2(&result, &rising(b, scale)?)?;
        }
        for (a, scale) in &self.an {
            result = m2(&result, &falling(a, scale)?)?;
        }
        for (b, scale) in &self.bother {
            result = d2(&result, &falling(b, scale)?)?;
        }
        for (a, scale) in &self.aother {
            result = d2(&result, &rising(a, scale)?)?;
        }
        Ok(result)
    }

    /// The function at `z` (`node`).
    pub fn node(&self, z: &Basic) -> R {
        foxh(
            &[
                self.an.clone(),
                self.aother.clone(),
                self.bm.clone(),
                self.bother.clone(),
            ],
            z,
        )
    }
}

/// `_positive_sigma`.
fn positive_sigma(h: &ScaledH) -> PolyResult<Option<ScaledH>> {
    if yes(&h.sigma, Predicate::positive) {
        return Ok(Some(h.clone()));
    }
    if yes(&h.sigma, Predicate::negative) {
        return h.flipped().map(Some);
    }
    Ok(None)
}

/// Whether every `lower` is below every `upper` (a number between)
/// (`_all_less`).
fn all_less(lower: &[Basic], upper: &[Basic]) -> R {
    let mut conditions: Vec<Basic> = Vec::new();
    for l in lower {
        for u in upper {
            conditions.push(lt(l, u)?);
        }
    }
    Ok(and_(&conditions))
}

/// The condition on `eta` under which the orders of `h` at 0 and at infinity
/// hold on the positive axis: `|arg eta| < a* pi/2` for `a* > 0`; for `a* = 0`
/// (unit scales and `Delta > 0` only) `eta > 0`; `None` for the other
/// functions. The argument is that of `eta` on the Riemann surface of the
/// logarithm (the table writes `exp(x)` with `eta = exp_polar(I*pi)`, of
/// argument `pi`: an `arg` which did not evaluate let `exp(-x)*exp(x**sqrt(2))`
/// have a value) (`_sector`).
fn sector(h: &ScaledH) -> PolyResult<Option<Basic>> {
    let astar: Basic = h.a_star()?;
    if yes(&astar, Predicate::positive) {
        let bound: Basic = mul_n(&[astar, pi(), half()])?;
        return lt(&abs_(&unbranched_argument(&h.eta)?)?, &bound).map(Some);
    }
    if yes(&astar, Predicate::zero) && h.unit_scales() && yes(&h.delta()?, Predicate::positive) {
        return gt(&h.eta, &zero()).map(Some);
    }
    Ok(None)
}

/// The exponents `d` with `|h(y)| = O(y**d)` (up to logarithms) as `y -> oo` on
/// the positive axis, under [`sector`]: those of the right poles, `-(1 -
/// Re(a))/A`, and for `a* = 0` the oscillating one `(Re(mu) + 1/2)/Delta` ([L]
/// chapter 5); none for `n = 0` and `a* > 0` (exponential decay) (`_growth`).
fn growth(h: &ScaledH) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for (a, scale) in &h.an {
        found.push(((ex(re(a)) - 1) / scale).get()?);
    }
    if yes(&h.a_star()?, Predicate::zero) {
        found.push(((ex(re(&h.mu()?)) + half()) / h.delta()).get()?);
    }
    Ok(found)
}

/// The exponents `c` with `h(y) = O(y**c)` as `y -> 0` (up to logarithms;
/// `|h(y)|` is at most the smallest power): `Re(b)/B` of the left poles
/// (`_order_at_zero`).
fn order_at_zero(h: &ScaledH) -> PolyResult<Vec<Basic>> {
    h.bm.iter().map(|(b, scale)| d2(&re(b)?, scale)).collect()
}

fn opposite(v: Vec<Basic>) -> PolyResult<Vec<Basic>> {
    v.iter().map(|c| m2(&int(-1), c)).collect()
}

/// The integral of `x**(rho - 1)*h(x)` over `(0, oo)`, the Mellin transform of
/// `h` at `rho`: `(1/sigma)*eta**(-rho/sigma)*Theta(rho/sigma)` with the
/// condition of its absolute convergence (sufficient); `None` when the function
/// is not of the kinds handled ([`sector`]) (`integrate_single`).
pub fn integrate_single(rho: &Basic, h: &ScaledH) -> PolyResult<Option<ConditionalExpr>> {
    let Some(h) = positive_sigma(h)? else { return Ok(None) };
    let Some(on_eta) = sector(&h)? else { return Ok(None) };
    let u: Basic = d2(&re(rho)?, &h.sigma)?;
    let lower: Vec<Basic> = opposite(order_at_zero(&h)?)?;
    let upper: Vec<Basic> = opposite(growth(&h)?)?;
    let at: [Basic; 1] = [u];
    let cond: Basic = and_(&[on_eta, all_less(&lower, &at)?, all_less(&at, &upper)?]);
    if is_false(&cond) {
        return Ok(None);
    }
    let s: Basic = d2(rho, &h.sigma)?;
    let value: Basic = mul_n(&[d2(&one(), &h.sigma)?, p2(&h.eta, &m2(&int(-1), &s)?)?, h.theta(&s)?])?;
    Ok(Some((tidy(&value)?, cond)))
}

/// The condition under which the integral of `x**(rho - 1)*e*o` is the
/// H-function of [`product_h`], by the Mellin–Barnes integral of `e` on a
/// vertical line `Re(s) = gamma` and the absolute integrability of `x**(rho -
/// sigma_e*gamma - 1)*o`; `None` when the functions are not of the kinds
/// handled (`_mode`).
fn mode(rho: &Basic, e: &ScaledH, o: &ScaledH) -> PolyResult<Option<Basic>> {
    if !yes(&e.a_star()?, Predicate::positive) {
        return Ok(None);
    }
    let (Some(sector_e), Some(sector_o)) = (sector(e)?, sector(o)?) else {
        return Ok(None);
    };
    let (se, so) = (&e.sigma, &o.sigma);
    let moved = |c: &Basic| -> R { ((ex(re(rho)) + ex(so) * c) / se).get() };
    let mut lower: Vec<Basic> = Vec::new();
    for (b, scale) in &e.bm {
        lower.push((ex(-1) * re(b) / scale).get()?);
    }
    for d in growth(o)? {
        lower.push(moved(&d)?);
    }
    let mut upper: Vec<Basic> = Vec::new();
    for (a, scale) in &e.an {
        upper.push(((ex(1) - re(a)) / scale).get()?);
    }
    for c in order_at_zero(o)? {
        upper.push(moved(&c)?);
    }
    // the argument of the result on the principal sheet
    let turn: Basic = (ex(unbranched_argument(&e.eta)) - ex(d2(se, so)) * unbranched_argument(&o.eta)).get()?;
    let branch: Basic = lt(&abs_(&turn)?, &pi())?;
    Ok(Some(and_(&[sector_e, sector_o, branch, all_less(&lower, &upper)?])))
}

/// `eta**(-c)` on the principal branch, written `(1/eta)**c` for a positive
/// `eta` (`4**(sqrt(2)/4)` rather than `(1/4)**(-sqrt(2)/4)`)
/// (`_inverse_power`).
fn inverse_power(eta: &Basic, c: &Basic) -> R {
    if yes(eta, Predicate::positive) {
        return p2(&d2(&one(), eta)?, c);
    }
    p2(eta, &m2(&int(-1), c)?)
}

/// `(1/sigma_o)*eta_o**(-rho/sigma_o)*H_A(eta_e*eta_o**(-sigma_e/sigma_o))`,
/// `H_A` with the integrand `Theta_e(s)*Theta_o((rho - sigma_e*s)/sigma_o)`
/// (`_product_h`).
fn product_h(rho: &Basic, e: &ScaledH, o: &ScaledH) -> R {
    let (se, so) = (&e.sigma, &o.sigma);
    let ratio: Basic = d2(se, so)?;
    let shift: Basic = d2(rho, so)?;
    let joined = |own: &[HPair], other: &[HPair]| -> PolyResult<Vec<HPair>> {
        let mut all: Vec<HPair> = own.to_vec();
        for (p, a) in other {
            all.push(((ex(1) - p - ex(a) * &shift).get()?, m2(a, &ratio)?));
        }
        Ok(all)
    };
    let all: HLists = [
        joined(&e.an, &o.bm)?,
        joined(&e.aother, &o.bother)?,
        joined(&e.bm, &o.an)?,
        joined(&e.bother, &o.aother)?,
    ];
    let z: Basic = m2(&e.eta, &inverse_power(&o.eta, &ratio)?)?;
    let prefactor: Basic = m2(&d2(&one(), so)?, &inverse_power(&o.eta, &shift)?)?;
    m2(&prefactor, &foxh(&all, &z)?)
}

/// The integral of `x**(rho - 1)*h1(x)*h2(x)` over `(0, oo)` ([MSH] theorem
/// 2.9) with sufficient conditions (see the module); `None` when the conditions
/// fail or the functions are not of the kinds handled (`integrate_product`).
pub fn integrate_product(rho: &Basic, h1: &ScaledH, h2: &ScaledH) -> PolyResult<Option<ConditionalExpr>> {
    let (Some(p1), Some(p2_)) = (positive_sigma(h1)?, positive_sigma(h2)?) else {
        return Ok(None);
    };
    let first: Option<Basic> = mode(rho, &p1, &p2_)?;
    let second: Option<Basic> = mode(rho, &p2_, &p1)?;
    let by_first: bool = first.is_some();
    let conds: Vec<Basic> = first.into_iter().chain(second).collect();
    if conds.is_empty() {
        return Ok(None);
    }
    let cond: Basic = or_(&conds);
    if is_false(&cond) {
        return Ok(None);
    }
    let value: Basic = if by_first {
        product_h(rho, &p1, &p2_)?
    } else {
        product_h(rho, &p2_, &p1)?
    };
    Ok(Some((tidy(&value)?, cond)))
}

/// The H-functions of `value` as G-functions when their scales are
/// commensurable, expanded (`hyperexpand`), or as Wright or Mittag-Leffler
/// functions; the gamma functions simplified (`_tidy`).
fn tidy(value: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(value, &is_foxh) {
        if let Some(g) = as_meijerg(&node)? {
            rule.push((node, g));
        } else if let Some(w) = as_wright(&node)? {
            rule.push((node, w));
        }
    }
    let mut replaced: Basic = if rule.is_empty() {
        value.clone()
    } else {
        xreplace(value, &rule)?
    };
    if has_any(&replaced, &is_meijerg) {
        replaced = hyperexpand(&replaced)?;
    }
    gammasimp(&replaced)
}

/// `f` with the exponentials of sums written as products (`exp(-x**sqrt(2) -
/// x)` is `exp(-x**sqrt(2))*exp(-x)`) (`_split_exponentials`).
fn split_exponentials(f: &Basic) -> R {
    let only_exponents: Hints = Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: true,
        log: false,
        ..Hints::DEFAULT
    };
    crate::core::function::expand_with(f, true, only_exponents)
}

/// The terms `C*x**s*H` of a factor, and the condition under which they hold
/// (`HTerms`).
type HTerms = (Vec<(Basic, Basic, ScaledH)>, Basic);

/// `f` as a sum of terms `C*x**s*H(eta*x**sigma)`: an H-function itself, else by
/// the table of [`rewrite_single`] (`_as_h_terms`).
fn as_h_terms(f: &Basic, x: &Basic) -> PolyResult<Option<HTerms>> {
    let (fac, po, rest) = split_mul(f, x)?;
    let Some((_, s)) = monomial_of(&po, x)? else {
        return Ok(None);
    };
    if let Some(direct) = ScaledH::from_node(&rest, x)? {
        return Ok(Some((vec![(fac, s, direct)], true_())));
    }
    let mut found: Option<Rewriting> = rewrite_single(&rest, x, false)?;
    if found.is_none() {
        found = rewrite_single(&rest, x, true)?;
    }
    let Some((rewritten, cond)) = found else {
        return Ok(None);
    };
    let mut terms: Vec<(Basic, Basic, ScaledH)> = Vec::new();
    for (c, t, g) in &rewritten {
        let Some(h) = ScaledH::from_node(g, x)? else {
            return Ok(None);
        };
        terms.push((m2(&fac, c)?, a2(&s, t)?, h));
    }
    Ok(Some((terms, cond)))
}

/// The integral of `f` over `(0, oo)` by the Mellin transform of one H-function
/// or the theorem on the product of two (exponents of `x` which need not be
/// commensurable): `(value, condition)`, the condition sufficient; `None` when
/// `f` is not such a product or the conditions fail. A value which is a
/// G-function is expanded; an H-function whose scales are incommensurable is
/// the answer (`foxh_integrate`).
pub fn foxh_integrate(f: &Basic, x: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let e: Basic = split_exponentials(f)?;
    let (fac, po, g) = split_mul(&e, x)?;
    let Some((_, s0)) = monomial_of(&po, x)? else {
        return Ok(None);
    };
    if g == one() {
        return Ok(None);
    }
    if mul_args_repeated(&g)?.len() == 1 {
        let Some((terms, mut cond)) = as_h_terms(&g, x)? else {
            return Ok(None);
        };
        let mut total: Basic = zero();
        for (c, s, h) in &terms {
            let Some((value, more)) = integrate_single(&(ex(&s0) + s + 1).get()?, h)? else {
                return Ok(None);
            };
            total = a2(&total, &m2(c, &value)?)?;
            cond = and_(&[cond, more]);
        }
        if is_false(&cond) {
            return Ok(None);
        }
        return Ok(Some((m2(&fac, &total)?, cond)));
    }
    for (p1, p2_) in mul_as_two_parts(&g)?.unwrap_or_default() {
        let first: Option<HTerms> = as_h_terms(&p1, x)?;
        let second: Option<HTerms> = as_h_terms(&p2_, x)?;
        let (Some(first), Some(second)) = (first, second) else {
            continue;
        };
        let mut cond: Basic = and_(&[first.1, second.1]);
        let mut total: Basic = zero();
        let mut failed: bool = false;
        'terms: for (c1, s1, h1) in &first.0 {
            for (c2, s2_, h2) in &second.0 {
                let rho: Basic = (ex(&s0) + s1 + s2_ + 1).get()?;
                let Some((value, more)) = integrate_product(&rho, h1, h2)? else {
                    failed = true;
                    break 'terms;
                };
                total = a2(&total, &mul_n(&[c1.clone(), c2.clone(), value])?)?;
                cond = and_(&[cond, more]);
            }
        }
        if failed || is_false(&cond) {
            continue;
        }
        return Ok(Some((m2(&fac, &total)?, cond)));
    }
    Ok(None)
}

/// The Mellin transform `integral(x**(s - 1)*f(x), (x, 0, oo))` of a sum of
/// terms `C*x**c*H(eta*x**sigma)`, with the condition (on `Re(s)`) of its
/// absolute convergence (`mellin_transform_foxh`).
pub fn mellin_transform_foxh(f: &Basic, x: &Basic, s: &Basic) -> PolyResult<Option<ConditionalExpr>> {
    let Some((terms, mut cond)) = as_h_terms(f, x)? else {
        return Ok(None);
    };
    let mut total: Basic = zero();
    for (coefficient, c, h) in &terms {
        let Some((value, more)) = integrate_single(&a2(s, c)?, h)? else {
            return Ok(None);
        };
        total = a2(&total, &m2(coefficient, &value)?)?;
        cond = and_(&[cond, more]);
    }
    if is_false(&cond) {
        return Ok(None);
    }
    Ok(Some((total, cond)))
}
