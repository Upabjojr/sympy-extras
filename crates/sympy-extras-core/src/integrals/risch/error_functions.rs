//! Port of `sympy_extras/integrals/risch/error_functions.py`.
//!
//! Integration in finite terms with error functions: the antiderivatives
//! `elementary + Sum(c_i*erf(u_i))` of the integrands of the Risch algorithm,
//! or a proof that there is none (Cherry's algorithm over the towers of
//! `DifferentialExtension`).
//!
//! # The theorem
//!
//! A differential field `E` is an *erf-elementary* extension of `F` when it
//! is built from `F` by a tower of algebraic, exponential, logarithmic and
//! error-function extensions (`theta` with `D(theta) == D(u)*exp(-u**2)`,
//! `u` and `exp(-u**2)` in the field below).  The extension of Liouville's
//! theorem by Singer, Saunders and Caviness [SSC] (in the form of Cherry
//! [Cherry], Section 2): if `f` in `F` (constants algebraically closed) has
//! an antiderivative in an erf-elementary extension of `F` with the same
//! constants, then:
//!
//! ```text
//! f == D(v0) + Sum(c_i*D(v_i)/v_i) + Sum(d_j*D(u_j)*w_j)
//! ```
//!
//! with constants `c_i`, `d_j`, elements `v_i`, `u_j`, `w_j` of `F`
//! and `D(w_j)/w_j == -D(u_j**2)`: `w_j` is `exp(-u_j**2)` up to a
//! constant, and `D(u_j)*w_j` is the derivative of `sqrt(pi)*erf(u_j)/2`
//! times that constant.  So `f` has such an antiderivative exactly when
//! `f - Sum(d_j*g_j)` has an elementary integral over `F` for some
//! constants `d_j`, the `g_j == D(u_j)*w_j` running over the *candidates*
//! of `F`: a parametric elementary integration problem
//! (`elementary_space`).
//!
//! # The candidates
//!
//! Let `F = C(x)(t_1, ..., t_n)` be a transcendental tower whose
//! exponentials `t_j == exp(a_j)` have arguments `a_j` free of the
//! exponentials and whose logarithms and arc-tangents have derivatives free of
//! them (the trigonometric functions are rewritten through complex
//! exponentials first).  Then:
//!
//! 1. *the exponentials of the candidates are monomials*: an element `w` of
//!    `F` with `D(w)/w` the derivative of an element is, up to a constant,
//!    `Prod(t_j**n_j)` times an element free of the exponentials (Risch's
//!    structure theorem), and `exp(-u**2) == Prod(t_j**n_j)*const` with
//!    `u**2 + Sum(n_j*a_j)` a constant `c` and no logarithm (a square has an
//!    even degree in each primitive monomial; `F` is purely transcendental
//!    over `C(x)`, which is algebraically closed in it): for each *weight*
//!    `n` the `(c, k, w)` with `c - B_n == k*w**2`, `B_n ==
//!    Sum(n_j*a_j)`, `w` in `C(x)` and `k` a constant, give the candidate
//!    `g == D(w)*Prod(t_j**n_j)` with integral
//!    `exp(c)*sqrt(pi)*erf(sqrt(k)*w)/(2*sqrt(k))`;
//! 2. *finitely many `c`*: `c*Q + P` (`-B_n == P/Q` in lowest terms) is a
//!    constant times a square of positive degree only if every root of it is
//!    double, at a root `x0` of `W == P'*Q - P*Q'`: `c == -P(x0)/Q(x0)`,
//!    a root of the resultant `res_x(c*Q + P, W)`, and `Q` must be a square
//!    itself (`W != 0` for a nonconstant `P/Q`);
//! 3. *finitely many weights*: the derivation preserves the decomposition of
//!    `F` into Laurent polynomials in an exponential `t` and fractions with
//!    normal denominators, and each power of `t` (its coefficient is twisted
//!    by `j*D(a)`, free of the exponentials).  Projecting the identity of
//!    the theorem on the weight `n` (the powers of the exponentials, level by
//!    level), the candidates of a weight outside the Laurent support of `f`
//!    add up to an elementary integral and may be dropped.  The support is
//!    computed level by level (`_support`); an error function `erf(u)`
//!    of the integrand is a primitive monomial `tau` on top of the tower with
//!    `D(tau) == 2*D(u)*exp(-u**2)/sqrt(pi)` (`erfi(u)` with `exp(u**2)`),
//!    whose polynomial reduction shifts the weights of its coefficients by the
//!    weight `m` of `exp(-u**2)` (`b*D(tau)`): the support is closed under
//!    these shifts.
//!
//! When every step is complete (the conditions above, at most one error
//! function in the integrand and its coefficients free of normal denominators
//! in the exponentials, the values `c` in the constant field, at most one
//! transcendental constant such as `pi` besides the parameters), the
//! absence of constants `d_j` is a proof that `f` has no antiderivative in
//! terms of elementary functions and error functions (in particular no
//! `erf`, `erfi`, `erfc`, Fresnel `S` and `C` with elementary
//! coefficients).  Otherwise the answer is *undecided*.  The parameters are
//! generic (transcendental) constants.
//!
//! # Beyond the proofs
//!
//! Answers are also searched where the candidates are not proved complete
//! (each is checked by differentiation): square completions `c - B ==
//! k*w**2` with `w` in the whole tower (`erf(x + exp(x))`,
//! `erf(log(x))`), and, with a logarithm `log(p)` in the exponent
//! (Knowles' case: the candidates `D(w)*p**s*exp(B)` with `c - B - s*log(p)
//! == k*w**2` for every integer `s`), a window of shifts `s`
//! (`_log_shifts`): `exp(-log(x)**2)`, the lognormal distribution and
//! its moments.
//!
//! Rational powers of a single linear function `a*x + b` are integrated in
//! `u == (a*x + b)**(1/q)` (`_radical_substitution`): `f` has an
//! antiderivative in terms of elementary functions and error functions
//! exactly when the integrand in `u` has one, so the verdicts carry over
//! (`exp(-x)/sqrt(x)`, `cos(x)/sqrt(x)`; `exp(-x)/x**(1/3)` has none).
//!
//! # The answers
//!
//! `k > 0` gives `erf`, `k < 0` gives `erfi`, `k == -I*kappa` with a
//! real `kappa` (`exp(I*kappa*w**2)`) gives the Fresnel integrals: the
//! integral of `D(w)*exp(I*kappa*w**2)` is `sqrt(pi/(2*kappa))*(C(z) +
//! I*S(z))` with `z == w*sqrt(2*kappa/pi)`.  A real integrand with a complex
//! answer (sines and cosines through complex exponentials) is given the real
//! part of the answer when its imaginary part is constant.  Every answer is
//! checked by differentiation before it is returned.
//!
//! This module is original code (no part of it is ported from SymPy).
//!
//! # References
//!
//! - [SSC] M. F. Singer, B. D. Saunders, B. F. Caviness, "An extension of
//!   Liouville's theorem on integration in finite terms", SIAM J. Comput. 14
//!   (1985) 966-990.
//! - [Cherry] G. W. Cherry, "Integration in finite terms with special
//!   functions: the error function", J. Symbolic Comput. 1 (1985) 283-302.
//! - [Knowles] P. H. Knowles, "Integration of a class of transcendental
//!   Liouvillian functions with error-functions, Part I", J. Symbolic
//!   Comput. 13 (1992) 525-543; Part II, J. Symbolic Comput. 16 (1993)
//!   227-241 (the logarithms in the arguments of the exponentials, not
//!   decided here).
//! - [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
//!   Functions*, 2nd edition, Springer, 2005 (Chapters 5 and 9, the
//!   structure theorems).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::super::manualintegrate::{f1, sqrt, subs, subs_list, subs_map};
use super::logderivative::{field_factors, is_algebraic};
use super::parametric::{elementary_space, integrate_unlabeled, CAffine};
use super::risch::{
    add, atoms, derivation_element, exp, frac_in, int, is_fn, mul, pw, small_rational, unique_dummy, Case,
    DifferentialExtension, Extension, TFunc,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::is;
use crate::core::function::expand_default as expand;
use crate::core::sorting::sort_key;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::trigonometric::{cos, sin};
use crate::functions::special::error_functions::{erf, erfi};
use crate::numbers::{denom, numer, Int};

type R = PolyResult<Basic>;

/// The powers of the exponentials of the tower, in the order of the tower.
type Weight = Vec<i64>;

/// The `(c, k, w)` with `c - B == k*w**2`.
type Square = (RationalFunction, RationalFunction, RationalFunction);

fn zero() -> RationalFunction {
    RationalFunction::zero()
}

fn one() -> RationalFunction {
    RationalFunction::one()
}

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

fn neg(e: &Basic) -> R {
    mul(&[int(-1), e.clone()])
}

fn inverse(e: &Basic) -> R {
    pw(e, &int(-1))
}

/// `NotImplementedError` or a `BasePolynomialError` of the Python; a gap of the port is
/// none.
fn not_implemented_or_polynomial(e: &PolyError) -> bool {
    match e {
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_) => true,
        _ => false,
    }
}

/// Whether the Python catches the error by `except (NotImplementedError,
/// BasePolynomialError, ValueError)`.
fn refused(e: &PolyError) -> bool {
    matches!(e, PolyError::Value(_)) || not_implemented_or_polynomial(e)
}

/// The result of [`erf_integral`] (`ErfIntegral`).
///
/// `antiderivative` is an antiderivative in terms of elementary functions and error
/// functions (`erf`, `erfi`, Fresnel integrals), or `None`; `verdict` is `true` when one
/// was found, `false` when none exists (a proof: see the module documentation), `None` when
/// the question is undecided; `reason` says why.
#[derive(Clone, Debug, PartialEq)]
pub struct ErfIntegral {
    pub antiderivative: Option<Basic>,
    pub verdict: Option<bool>,
    pub reason: String,
}

impl ErfIntegral {
    fn found(antiderivative: Basic, reason: String) -> ErfIntegral {
        ErfIntegral {
            antiderivative: Some(antiderivative),
            verdict: Some(true),
            reason,
        }
    }

    fn without(verdict: Option<bool>, reason: String) -> ErfIntegral {
        ErfIntegral {
            antiderivative: None,
            verdict,
            reason,
        }
    }
}

/// An error function of the integrand, a monomial `tau` on top of the tower: `erf(u)`
/// (`sign == -1`, `D(tau) == 2*D(u)*exp(-u**2)/sqrt(pi)`) or `erfi(u)` (`sign == 1`, with
/// `exp(u**2)`) (`_ErrorFunction`).
#[derive(Clone, Debug)]
struct ErrorFunction {
    node: Basic,
    symbol: Basic,
    argument: Basic,
    sign: i64,
}

/// A candidate `g == D(w)*Prod(t_j**n_j)`, `n` the weight, with `c - B_n == k*w**2`: its
/// integral is `exp(c)` times the one of `D(w)*exp(-k*w**2)` (`_Completion`, without the
/// weight, which nothing reads).
struct Completion {
    c: RationalFunction,
    k: RationalFunction,
    w: RationalFunction,
    g: RationalFunction,
}

/// What the weights need of the tower: the positions of the exponentials, their
/// arguments, the weights of the derivatives of the error functions on top, and whether
/// the decision is complete (`_Tower`).
struct Tower {
    positions: BTreeMap<usize, usize>,
    arguments: Vec<RationalFunction>,
    shifts: BTreeMap<usize, Weight>,
    reasons: Vec<String>,
    exponentials: Vec<Basic>,
}

impl Tower {
    fn new(
        de: &DifferentialExtension,
        functions: &[ErrorFunction],
        elements: &[RationalFunction],
    ) -> PolyResult<Tower> {
        let first_function: usize = de.T.len() - functions.len();
        let mut positions: BTreeMap<usize, usize> = BTreeMap::new();
        let mut exponentials: Vec<Basic> = Vec::new();
        let extension = |i: usize| -> Option<Extension> { de.exts.get(i - 1).copied().flatten() };
        for i in 1..first_function {
            if extension(i) == Some(Extension::Exp) {
                positions.insert(i, exponentials.len());
                exponentials.push(de.T[i].clone());
            }
        }
        let mut arguments: Vec<RationalFunction> = Vec::new();
        let mut reasons: Vec<String> = Vec::new();
        for i in 1..first_function {
            let case: Case = de.cases[i];
            match extension(i) {
                Some(Extension::Exp) => {
                    let Some(argument) = &de.extargs[i - 1] else {
                        reasons.push("an exponential without its argument".to_string());
                        arguments.push(zero());
                        continue;
                    };
                    let a: RationalFunction = RationalFunction::from_expr(argument)?;
                    if a.has(&exponentials) {
                        reasons.push(format!(
                            "the argument {} of an exponential has an exponential",
                            argument
                        ));
                    }
                    arguments.push(a);
                }
                Some(ext @ (Extension::Log | Extension::Atan)) => {
                    if de.derivation_of(i)?.has(&exponentials) {
                        reasons.push(format!(
                            "the derivative of the {} {} has an exponential",
                            ext.name(),
                            de.T[i]
                        ));
                    }
                }
                ext => {
                    if ext == Some(Extension::Tan) || case == Case::Tan {
                        reasons.push("a tangent monomial (exponentials hidden in it)".to_string());
                    } else {
                        reasons.push(format!("a monomial of the kind {}", case.name()));
                    }
                }
            }
        }
        if functions.len() > 1 {
            reasons.push("more than one error function in the integrand".to_string());
        }
        let mut tower: Tower = Tower {
            positions,
            arguments,
            shifts: BTreeMap::new(),
            reasons,
            exponentials,
        };
        for (j, element) in elements.iter().enumerate() {
            let weight: Weight = match tower.weight_of(element)? {
                Some(weight) => weight,
                None => {
                    tower
                        .reasons
                        .push(format!("the exponential of {} is not a monomial", functions[j].node));
                    tower.zero()
                }
            };
            tower.shifts.insert(first_function + j, weight);
        }
        Ok(tower)
    }

    fn zero(&self) -> Weight {
        vec![0; self.exponentials.len()]
    }

    fn unit(&self, position: usize, j: i64) -> Weight {
        let mut out: Weight = self.zero();
        out[position] = j;
        out
    }

    /// `n` with `v == Prod(t_j**n_j)*h`, `h` free of the exponentials; `None` when `v` is
    /// not such a monomial (`_Tower.weight_of`).
    fn weight_of(&self, v: &RationalFunction) -> PolyResult<Option<Weight>> {
        let mut out: Weight = Vec::new();
        for t in &self.exponentials {
            let (a, d) = frac_in(v, t, false)?;
            if !a.is_monomial() || !d.is_monomial() {
                return Ok(None);
            }
            out.push(a.degree(None) - d.degree(None));
        }
        Ok(Some(out))
    }
}

/// `_plus`.
fn plus(a: &Weight, b: &Weight) -> Weight {
    a.iter().zip(b).map(|(i, j)| i + j).collect()
}

/// `_times`.
fn times(a: &Weight, k: i64) -> Weight {
    a.iter().map(|i| k * i).collect()
}

/// The weights of the candidates which may matter for `h` in the field `K_index` of the
/// levels up to `index` (module documentation, step 3): the powers of the Laurent parts at
/// the exponentials, through the polynomial parts at the primitive levels, with the shifts
/// of the error functions on top (`_support`).
fn support(
    h: &RationalFunction,
    index: usize,
    de: &DifferentialExtension,
    tower: &Tower,
) -> PolyResult<BTreeSet<Weight>> {
    crate::timeout::check()?;
    let mut out: BTreeSet<Weight> = BTreeSet::from([tower.zero()]);
    if index == 0 || h.is_zero() {
        return Ok(out);
    }
    let t: &Basic = &de.T[index];
    if !h.has(std::slice::from_ref(t)) {
        return support(h, index - 1, de, tower);
    }
    let (num, den) = frac_in(h, t, true)?;
    if let Some(position) = tower.positions.get(&index) {
        // the Laurent part: num/(t**e*den1) == (q + A)/t**e + B/den1
        let e: usize = den.rep.iter().rev().take_while(|c| c.is_zero()).count();
        let te: TowerPoly = TowerPoly::monomial(t, e, &one());
        let den1: TowerPoly = if e > 0 { den.exquo(&te)? } else { den };
        let (mut q, r) = num.div(&den1)?;
        if e > 0 && !r.is_zero() {
            q = q.add(&r.mul(&den1.invert(&te)?)?.rem(&te)?)?;
        }
        for (j, coefficient) in q.terms() {
            for w in support(&coefficient, index - 1, de, tower)? {
                out.insert(plus(&w, &tower.unit(*position, j as i64 - e as i64)));
            }
        }
        return Ok(out);
    }
    let q: TowerPoly = num.quo(&den)?;
    let Some(shift) = tower.shifts.get(&index) else {
        for (_, coefficient) in q.terms() {
            out.extend(support(&coefficient, index - 1, de, tower)?);
        }
        return Ok(out);
    };
    // an error function: b*D(tau) in the reduction of the polynomial part
    for kk in 0..q.degree(None) + 2 {
        out.insert(times(shift, kk));
    }
    for (j, coefficient) in q.terms() {
        for w in support(&coefficient, index - 1, de, tower)? {
            for kk in 0..=j as i64 {
                out.insert(plus(&w, &times(shift, kk)));
            }
        }
    }
    Ok(out)
}

/// Whether the denominator of `h` is a monomial in each exponential (no normal
/// denominator, whose products with the monomials `t**m` of the derivatives of the error
/// functions would leak into the Laurent parts) (`_junk_free`).
fn junk_free(h: &RationalFunction, tower: &Tower) -> PolyResult<bool> {
    let den: RationalFunction = h.denominator()?;
    for t in &tower.exponentials {
        if !frac_in(&den, t, false)?.0.is_monomial() {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------
// the candidates of a weight

/// `I` or a square root of an integer (the algebraic generators of [`RationalFunction`])
/// (`_algebraic_constant`).
fn algebraic_constant(g: &Basic) -> bool {
    is_algebraic(g)
}

/// The generators of `e` which are neither symbols nor algebraic numbers (`pi`, `E`,
/// `log(2)`) (`_kernels`).
fn kernels(e: &RationalFunction, x: &Basic) -> Vec<Basic> {
    e.gens
        .iter()
        .filter(|g| *g != x && !g.is_symbol() && !algebraic_constant(g))
        .cloned()
        .collect()
}

/// The constants `c0` with `p == 0` at `c == c0` (`p` a polynomial in `c` over the field of
/// `variables`, which must vanish identically): the factors of degree one in `c` and free
/// of the variables, over the field of the algebraic numbers of `p` (an irreducible factor
/// with a variable does not vanish at a constant); and whether there are no others (factors
/// of a higher degree in `c` alone, whose roots are not in the field) (`_constant_roots`).
fn constant_roots(p: &RationalFunction, c: &Basic, variables: &[Basic]) -> PolyResult<(Vec<RationalFunction>, bool)> {
    let numerator: RationalFunction = p.numerator()?;
    if numerator.is_zero() {
        return Ok((Vec::new(), false));
    }
    if !numerator.has(std::slice::from_ref(c)) {
        return Ok((Vec::new(), true));
    }
    if let Some(poly) = TowerPoly::from_element(&numerator, c)? {
        if poly.degree(None) == 1 && !poly.has(variables) {
            return Ok((vec![poly.nth(0).neg().div(&poly.nth(1))?], true));
        }
    }
    // the transcendental constants as symbols: the factorization goes through expressions
    let mut found: Vec<Basic> = numerator
        .gens
        .iter()
        .filter(|g| *g != c && !variables.contains(g) && !g.is_symbol() && !algebraic_constant(g))
        .cloned()
        .collect();
    found.sort_by_cached_key(sort_key);
    let mut forward: Vec<(Basic, RationalFunction)> = Vec::new();
    let mut back: Vec<(Basic, RationalFunction)> = Vec::new();
    for g in found {
        let d: Basic = unique_dummy("kernel");
        forward.push((g.clone(), RationalFunction::generator(&d)));
        back.push((d, RationalFunction::generator(&g)));
    }
    let expr: Basic = if forward.is_empty() {
        numerator.as_expr()?
    } else {
        numerator.xreplace(&forward)?.as_expr()?
    };
    let factors: Vec<(Basic, Basic)> = match expand(&expr).and_then(|e| field_factors(&e)) {
        Ok((_, factors)) => factors,
        Err(error) if not_implemented_or_polynomial(&error) => return Ok((Vec::new(), false)),
        Err(error) => return Err(error),
    };
    let mut roots: Vec<RationalFunction> = Vec::new();
    let mut complete: bool = true;
    for (g, _) in factors {
        let mut factor: TowerPoly = TowerPoly::from_expr(&g, c)?;
        if !back.is_empty() {
            let rep: Vec<RationalFunction> = factor
                .rep
                .iter()
                .map(|a| a.xreplace(&back))
                .collect::<PolyResult<_>>()?;
            factor = TowerPoly::new(rep, &factor.gen);
        }
        if factor.degree(None) <= 0 || factor.has(variables) {
            // a factor without c (zero at special values of the parameters only), or with a
            // variable (no constant root)
            continue;
        }
        if factor.degree(None) == 1 {
            roots.push(factor.nth(0).neg().div(&factor.nth(1))?);
        } else {
            complete = false;
        }
    }
    Ok((roots, complete))
}

/// `(k, w)` with `e == k*w**2`, `k` a constant and `w` in the field of `variables` (a
/// rational function field over the constants), or `None`: the square-free decompositions
/// in the last variable of `e`, the leading coefficient in the others
/// (`_constant_times_square`).
fn constant_times_square(
    e: &RationalFunction,
    variables: &[Basic],
) -> PolyResult<Option<(RationalFunction, RationalFunction)>> {
    let mut present: Vec<Basic> = variables
        .iter()
        .filter(|v| e.has(std::slice::from_ref(*v)))
        .cloned()
        .collect();
    let Some(v) = present.pop() else {
        return Ok(Some((e.clone(), one())));
    };
    let (num, den) = frac_in(e, &v, true)?;
    let mut w: RationalFunction = one();
    let mut content: RationalFunction = one();
    for (poly, sign) in [(&den, -1), (&num, 1)] {
        let (lc, factors) = poly.sqf_list();
        content = content.mul(&lc.pow(sign)?)?;
        for (g, m) in factors {
            if m % 2 == 1 {
                return Ok(None);
            }
            w = w.mul(&g.as_element()?.pow(sign * (m as i64 / 2))?)?;
        }
    }
    let Some((k, a)) = constant_times_square(&content, &present)? else {
        return Ok(None);
    };
    Ok(Some((k, a.mul(&w)?)))
}

/// The `(c, k, w)` with `c - B == k*w**2`, `w` not constant in the field of `variables` (`x`
/// and the generators of the tower, the constants of the others) and `k` a constant (module
/// documentation, step 2), and whether they are all found. In the last variable `v` of `-B
/// == P/Q`: `Q` a square, and `c*Q + P` a constant times a square, with double roots at the
/// roots of `W == P'*Q - P*Q'` (the derivatives in `v`) or of degree zero in `v`. For `-x**2
/// + x`: `(1/4, 1, x - 1/2)` (`_square_completions`).
pub fn square_completions(b: &RationalFunction, variables: &[Basic]) -> PolyResult<(Vec<Square>, bool)> {
    let Some(v) = variables.iter().rev().find(|v| b.has(std::slice::from_ref(*v))) else {
        return Ok((Vec::new(), true));
    };
    let (p, q) = frac_in(&b.neg(), v, true)?;
    let (q_content, q_factors) = q.sqf_list();
    if q_factors.iter().any(|(_, m)| m % 2 == 1) {
        return Ok((Vec::new(), true));
    }
    // Q == q_content*B0**2
    let mut b0: RationalFunction = one();
    for (g, m) in &q_factors {
        b0 = b0.mul(&g.as_element()?.pow(*m as i64 / 2)?)?;
    }
    let mut roots: Vec<RationalFunction> = Vec::new();
    let mut complete: bool = true;
    if q.degree(None) > 0 {
        // w with a numerator free of v: c*Q + P of degree zero, P == alpha*Q + beta, c ==
        // -alpha a constant (exp(-1/x**2), w == 1/x)
        let (alpha, beta) = p.div(&q)?;
        if alpha.degree(None) <= 0 && beta.degree(None) <= 0 && !beta.is_zero() && !alpha.has(variables) {
            roots.push(alpha.nth(0).neg());
        }
    }
    let wronskian: TowerPoly = p.diff(None)?.mul(&q)?.sub(&p.mul(&q.diff(None)?)?)?;
    if wronskian.degree(None) > 0 {
        // a numerator with roots in v: they are double roots of c*Q + P, roots of W
        let c: Basic = unique_dummy("c");
        let f: TowerPoly = q.mul_ground(&RationalFunction::generator(&c)).add(&p)?;
        let (found, all) = constant_roots(&f.resultant(&wronskian)?, &c, variables)?;
        complete = all;
        let new: Vec<RationalFunction> = found.into_iter().filter(|c0| !roots.contains(c0)).collect();
        roots.extend(new);
    }
    let mut out: Vec<Square> = Vec::new();
    for c0 in roots {
        let f0: TowerPoly = q.mul_ground(&c0).add(&p)?;
        if f0.is_zero() {
            continue;
        }
        let Some((k, a)) = constant_times_square(&f0.as_element()?, variables)? else {
            continue;
        };
        let k: RationalFunction = k.div(&q_content)?;
        let w: RationalFunction = a.div(&b0)?;
        if !w.has(variables) || k.is_zero() {
            continue;
        }
        if c0.sub(b)? != k.mul(&w)?.mul(&w)? {
            // (not expected: the decomposition above is exact)
            complete = false;
            continue;
        }
        out.push((c0, k, w));
    }
    Ok((out, complete))
}

/// The candidates of the weights of [`support`], without those of the error functions of
/// the integrand (their monomials are in the tower), and the reasons why the list may be
/// incomplete (`_candidates`).
fn candidates(prepared: &Prepared, tower: &Tower) -> PolyResult<(Vec<Completion>, Vec<String>)> {
    let de: &DifferentialExtension = &prepared.de;
    let f: &RationalFunction = &prepared.integrand;
    let x: &Basic = &de.x;
    let mut reasons: Vec<String> = Vec::new();
    let weights: BTreeSet<Weight> = support(f, de.T.len() - 1, de, tower)?;
    let top: usize = de.T.len() - prepared.functions.len();
    let variables: &[Basic] = &de.T[..top];
    let mut everything: Vec<Basic> = vec![x.clone()];
    everything.extend(de.T.iter().cloned());
    let mut out: Vec<Completion> = Vec::new();
    for n in weights {
        crate::timeout::check()?;
        if n.iter().all(|e| *e == 0) {
            continue;
        }
        let mut b: RationalFunction = zero();
        let mut monomial: RationalFunction = one();
        for ((index, position), a) in tower.positions.iter().zip(&tower.arguments) {
            let power: i64 = n[*position];
            if power != 0 {
                b = b.add(&a.mul(&rf_int(power))?)?;
                monomial = monomial.mul(&RationalFunction::generator(&de.T[*index]).pow(power)?)?;
            }
        }
        if b.gens.iter().any(|g| g != x && de.T.contains(g)) {
            // exp(-log(x)**2): the shifts x**s of Knowles' theorems are not searched (the
            // arguments of the exponentials with an exponential are refused by Tower)
            reasons.push(format!(
                "the exponent {} is not a rational function of x",
                in_x(&b.as_expr()?, de)?
            ));
        }
        if kernels(&b, x).len() > 1 {
            reasons.push(format!("several transcendental constants in {}", b.as_expr()?));
        }
        let (completions, complete) = square_completions(&b, variables)?;
        if !complete {
            reasons.push(format!(
                "irrational values of c in the square completion of {}",
                b.as_expr()?
            ));
        }
        let mut shifted: Vec<(Square, RationalFunction)> = completions
            .into_iter()
            .map(|square| (square, monomial.clone()))
            .collect();
        // a logarithm log(p) in the exponent: the candidates with the factor p**s, u**2 == c
        // - B - s*log(p) (Knowles), for a window of shifts s (answers only: the window is not
        // proved to be enough)
        for log_index in 1..top {
            let is_log: bool = de.exts.get(log_index - 1) == Some(&Some(Extension::Log));
            if !is_log || !b.has(std::slice::from_ref(&de.T[log_index])) {
                continue;
            }
            let Some(argument) = &de.extargs[log_index - 1] else {
                continue;
            };
            let p: RationalFunction = RationalFunction::from_expr(argument)?;
            for shift in log_shifts(f, &p, x)? {
                let b_s: RationalFunction =
                    b.add(&RationalFunction::generator(&de.T[log_index]).mul(&rf_int(shift))?)?;
                for square in square_completions(&b_s, variables)?.0 {
                    shifted.push((square, monomial.mul(&p.pow(shift)?)?));
                }
            }
        }
        for ((c, k, w), factor) in shifted {
            let g: RationalFunction = derivation_element(&w, de, false)?.mul(&factor)?;
            let mut known: bool = false;
            for (i, d) in prepared.derivatives.iter().enumerate() {
                if tower.shifts.get(&(top + i)) == Some(&n) && !g.div(d)?.has(&everything) {
                    known = true;
                    break;
                }
            }
            if !known {
                out.push(Completion { c, k, w, g });
            }
        }
    }
    Ok((out, reasons))
}

/// The shifts `s != 0` tried for the factor `p**s` of a candidate: `-2..2`, and with `p ==
/// x` one more than the powers of `x` in `f` when its denominator is a monomial in `x`
/// (`x**3*exp(-log(x)**2)` is `D(log(x) - 2)*x**4*exp(-log(x)**2)`), up to 12 in size
/// (`_log_shifts`).
fn log_shifts(f: &RationalFunction, p: &RationalFunction, x: &Basic) -> PolyResult<Vec<i64>> {
    let mut shifts: BTreeSet<i64> = BTreeSet::from([-2, -1, 1, 2]);
    if *p == RationalFunction::generator(x) {
        let (num, den) = frac_in(f, x, true)?;
        if den.is_monomial() {
            let low: i64 = den.degree(None);
            shifts.extend(num.terms().iter().map(|(e, _)| *e as i64 - low + 1));
        }
    }
    Ok(shifts.into_iter().filter(|s| *s != 0 && s.abs() <= 12).collect())
}

// ---------------------------------------------------------------------
// the integrals of the candidates

/// The integral of `D(w)*exp(-k*w**2)`: `erf` for `k > 0`, `erfi` for `k < 0`, the Fresnel
/// integrals for `k == -I*kappa` with `kappa` real, `sqrt(pi)*erf(sqrt(k)*w)/(2*sqrt(k))`
/// otherwise (an entire function of `k`) (`_erf_term`).
fn erf_term(k: &Basic, w: &Basic) -> R {
    let holds = |e: &Basic, p: Predicate| is(e, p) == Some(true);
    let pi: Basic = Basic::pi();
    // sqrt(pi)/(2*root)*function
    let scaled =
        |root: &Basic, function: Basic| -> R { mul(&[sqrt(&pi)?, inverse(&mul(&[int(2), root.clone()])?)?, function]) };
    if !holds(k, Predicate::positive) {
        if holds(k, Predicate::negative) {
            let root: Basic = sqrt(&neg(k)?)?;
            return scaled(&root, erfi(&mul(&[root.clone(), w.clone()])?)?);
        }
        let kappa: Basic = expand(&mul(&[Basic::imaginary_unit(), k.clone()])?)?;
        if holds(&kappa, Predicate::extended_real) && is(&kappa, Predicate::zero) == Some(false) {
            // exp(-k*w**2) == exp(I*kappa*w**2): C(z) + I*S(z), z == w*sqrt(2*|kappa|/pi)
            let (size, sign): (Basic, Basic) = if holds(&kappa, Predicate::positive) {
                (kappa, int(1))
            } else {
                (neg(&kappa)?, int(-1))
            };
            let z: Basic = mul(&[w.clone(), sqrt(&mul(&[int(2), size.clone(), inverse(&pi)?])?)?])?;
            let factor: Basic = sqrt(&mul(&[pi.clone(), inverse(&mul(&[int(2), size])?)?])?)?;
            let sine: Basic = mul(&[sign, Basic::imaginary_unit(), f1(Function::FresnelS, &z)?])?;
            return mul(&[factor, add(&[f1(Function::FresnelC, &z)?, sine])?]);
        }
    }
    let root: Basic = sqrt(k)?;
    scaled(&root, erf(&mul(&[root.clone(), w.clone()])?)?)
}

/// `e.xreplace(rule).doit()`.
fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::doit(&e.xreplace(&map))
}

/// `e` with `I` replaced by `-I`: the complex conjugate for a real `x` and real parameters
/// (`_conjugate`).
fn conjugate(e: &Basic) -> R {
    let i: Basic = Basic::imaginary_unit();
    let minus: Basic = neg(&i)?;
    replaced(e, &[(i, minus)])
}

/// `((e + conjugate)/2, (e - conjugate)/(2*I))`, expanded.
fn real_and_imaginary(e: &Basic) -> PolyResult<(Basic, Basic)> {
    let conjugated: Basic = conjugate(e)?;
    let half: Basic = Basic::half();
    let real: Basic = expand(&mul(&[half.clone(), add(&[e.clone(), conjugated.clone()])?])?)?;
    let difference: Basic = add(&[e.clone(), neg(&conjugated)?])?;
    let imaginary: Basic = expand(&mul(&[half, inverse(&Basic::imaginary_unit())?, difference])?)?;
    Ok((real, imaginary))
}

/// The real part of `F` (a real `x`, real parameters), when its imaginary part is a
/// constant; `None` otherwise (`_real_part`).
fn real_part(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let i: Basic = Basic::imaginary_unit();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for e in atoms(f, &|n| is_fn(n, &[Function::Exp])) {
        let a: Basic = e.args()[0].clone();
        if !a.has(&i) {
            continue;
        }
        let (re, im) = real_and_imaginary(&a)?;
        let turn: Basic = add(&[cos(&im)?, mul(&[i.clone(), sin(&im)?])?])?;
        rule.push((e, mul(&[exp(&re)?, turn])?));
    }
    let e: Basic = if rule.is_empty() {
        expand(f)?
    } else {
        expand(&replaced(f, &rule)?)?
    };
    let (real, imaginary) = real_and_imaginary(&e)?;
    if imaginary.has(x) {
        let derivative: Basic = crate::core::function::diff(&imaginary, &[(x.clone(), 1)])?;
        if crate::polys::polytools::cancel(&derivative, &[])? != Basic::zero() {
            return Ok(None);
        }
    }
    Ok(Some(real))
}

// ---------------------------------------------------------------------
// the integrand on the tower

/// The integrand on its tower: `integrand` in the field of `de` (the error functions
/// `functions` on top), the symbol standing for `1/sqrt(pi)` when there are error functions
/// (`_Prepared`).
struct Prepared {
    de: DifferentialExtension,
    integrand: RationalFunction,
    functions: Vec<ErrorFunction>,
    derivatives: Vec<RationalFunction>,
    elements: Vec<RationalFunction>,
    rpi: Option<Basic>,
}

const TRIGONOMETRIC: [Function; 6] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
];

/// The tower given by its parts (`DifferentialExtension.manual` with `Tfuncs`,
/// `backsubs`), with the arguments of the sines and the hyperbolic functions of `from`.
#[allow(non_snake_case)]
fn tower_like(
    from: &DifferentialExtension,
    D: Vec<TowerPoly>,
    exts: Vec<Option<Extension>>,
    extargs: Vec<Option<Basic>>,
    Tfuncs: Vec<TFunc>,
    integrand: &RationalFunction,
) -> PolyResult<DifferentialExtension> {
    let top: Basic = D[D.len() - 1].gen.clone();
    let (fa, fd) = frac_in(integrand, &top, true)?;
    let mut out: DifferentialExtension =
        DifferentialExtension::manual(D, exts, extargs, Some(from.x.clone()), Some(fa), Some(fd));
    out.Tfuncs = Tfuncs;
    out.backsubs = from.backsubs.clone();
    out.sincos_args = from.sincos_args.clone();
    out.hyperbolic_args = from.hyperbolic_args.clone();
    Ok(out)
}

/// The tower of `f` (module documentation), or the reason why there is none (`_prepare`).
fn prepare(f: &Basic, x: &Basic) -> PolyResult<Result<Prepared, String>> {
    let nodes_of = |e: &Basic, fs: &[Function]| -> Vec<Basic> {
        atoms(e, &|n| is_fn(n, fs)).into_iter().filter(|n| n.has(x)).collect()
    };
    let mut f: Basic = f.clone();
    let mut complementary: Vec<(Basic, Basic)> = Vec::new();
    for e in nodes_of(&f, &[Function::Erfc]) {
        let value: Basic = add(&[int(1), neg(&erf(&e.args()[0])?)?])?;
        complementary.push((e, value));
    }
    if !complementary.is_empty() {
        f = subs_map(&f, &complementary)?;
    }
    let mut nodes: Vec<Basic> = nodes_of(&f, &[Function::Erf, Function::Erfi]);
    nodes.sort_by_cached_key(sort_key);
    let mut rpi: Option<Basic> = None;
    let mut functions: Vec<ErrorFunction> = Vec::new();
    let mut g: Basic = f.clone();
    if !nodes.is_empty() {
        // pi through 1/sqrt(pi), the constant of the derivatives of erf: one transcendental
        // constant
        let symbol: Basic = Dummy::new("rpi", &[(Predicate::positive, true)]).0;
        let to_rpi: [(Basic, Basic); 1] = [(Basic::pi(), pw(&symbol, &int(-2))?)];
        rpi = Some(symbol);
        let mut replacements: Vec<(Basic, Basic)> = Vec::new();
        for node in nodes {
            let symbol: Basic = unique_dummy("erf");
            let argument: Basic = subs_map(&node.args()[0], &to_rpi)?;
            let sign: i64 = if is_fn(&node, &[Function::Erf]) { -1 } else { 1 };
            replacements.push((node.clone(), symbol.clone()));
            functions.push(ErrorFunction {
                node,
                symbol,
                argument,
                sign,
            });
        }
        g = subs_map(&subs_map(&f, &replacements)?, &to_rpi)?;
    }
    // the exponentials exp(-+u**2) and the arguments u of the error functions in the tower,
    // by fresh parameters s and r
    let mut markers: Vec<(Basic, Basic)> = Vec::new();
    let mut builder: Basic = g;
    for function in &functions {
        let (s, r) = (unique_dummy("s"), unique_dummy("r"));
        let exponent: Basic = mul(&[int(function.sign), pw(&function.argument, &int(2))?])?;
        builder = add(&[
            builder,
            mul(&[s.clone(), exp(&exponent)?])?,
            mul(&[r.clone(), function.argument.clone()])?,
        ])?;
        markers.push((s, r));
    }
    let trigonometric: bool = !nodes_of(&builder, &TRIGONOMETRIC).is_empty();
    let de: DifferentialExtension =
        match DifferentialExtension::new(&builder, x, "log", true, trigonometric.then_some(true)) {
            Ok(de) => de,
            Err(error) if refused(&error) => return Ok(Err(format!("no transcendental tower: {}", error))),
            Err(error) => return Err(error),
        };
    let mut element: RationalFunction = de.fa.as_element()?.div(&de.fd.as_element()?)?;
    let mut exponentials: Vec<RationalFunction> = Vec::new();
    let mut arguments: Vec<RationalFunction> = Vec::new();
    let mut marks: Vec<Basic> = Vec::new();
    for (s, r) in markers {
        exponentials.push(element.diff(&s)?);
        arguments.push(element.diff(&r)?);
        element = element.subs(&s, &zero())?.subs(&r, &zero())?;
        marks.push(s);
        marks.push(r);
    }
    let taus: Vec<Basic> = functions.iter().map(|function| function.symbol.clone()).collect();
    if element.has(&marks)
        || exponentials
            .iter()
            .chain(&arguments)
            .any(|e| e.has(&marks) || e.has(&taus))
    {
        return Ok(Err("the error functions are not separated from the tower".to_string()));
    }
    let Some(symbol) = &rpi else {
        return Ok(Ok(Prepared {
            de,
            integrand: element,
            functions,
            derivatives: Vec::new(),
            elements: Vec::new(),
            rpi: None,
        }));
    };
    let two_rpi: RationalFunction = RationalFunction::generator(symbol).mul(&rf_int(2))?;
    let mut derivatives: Vec<RationalFunction> = Vec::new();
    for (u, v) in arguments.iter().zip(&exponentials) {
        derivatives.push(two_rpi.mul(&derivation_element(u, &de, false)?)?.mul(v)?);
    }
    let mut derivations: Vec<TowerPoly> = de.D.clone();
    let mut exts: Vec<Option<Extension>> = de.exts.clone();
    let mut extargs: Vec<Option<Basic>> = de.extargs.clone();
    let mut constants: Vec<TFunc> = de.Tfuncs.clone();
    for (d, tau) in derivatives.iter().zip(&taus) {
        derivations.push(TowerPoly::ground(d, tau)?);
        exts.push(None);
        extargs.push(None);
        // (_constant_function)
        constants.push(TFunc {
            var: x.clone(),
            body: tau.clone(),
        });
    }
    let top: DifferentialExtension = tower_like(&de, derivations, exts, extargs, constants, &element)?;
    Ok(Ok(Prepared {
        de: top,
        integrand: element,
        functions,
        derivatives,
        elements: exponentials,
        rpi,
    }))
}

/// `e` with the generators of the tower replaced by their functions of `x`, and the
/// back-substitutions of the tower made (`_in_x`).
fn in_x(e: &Basic, de: &DifferentialExtension) -> R {
    let mut pairs: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    pairs.retain(|(t, value)| t != value);
    pairs.extend(de.backsubs.iter().cloned());
    if pairs.is_empty() {
        return Ok(e.clone());
    }
    subs_list(e, &pairs)
}

/// A copy of the tower `DE` with the integrand `h` (`_with_integrand`).
fn with_integrand(de: &DifferentialExtension, h: &RationalFunction) -> PolyResult<DifferentialExtension> {
    tower_like(
        de,
        de.D.clone(),
        de.exts.clone(),
        de.extargs.clone(),
        de.Tfuncs.clone(),
        h,
    )
}

/// `F` with the arguments of its error functions expanded when that is shorter (`erf(x -
/// pi/2)`, not `erf(pi*(2*x/pi - 1)/2)`) (`_expanded_arguments`).
fn expanded_arguments(f: &Basic) -> R {
    let length = |e: &Basic| e.to_string().chars().count();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for e in atoms(f, &|n| is_fn(n, &[Function::Erf, Function::Erfi])) {
        let a: &Basic = &e.args()[0];
        let b: Basic = expand(a)?;
        if b != *a && length(&b) < length(a) {
            let shorter: Basic = if is_fn(&e, &[Function::Erf]) {
                erf(&b)?
            } else {
                erfi(&b)?
            };
            rule.push((e, shorter));
        }
    }
    if rule.is_empty() {
        return Ok(f.clone());
    }
    subs_map(f, &rule)
}

// ---------------------------------------------------------------------
// radicals of a linear function

/// `(g, u, root)` when the radicals of `f` are rational powers of a single linear `a*x + b`:
/// `g` is the integrand in `u == root == (a*x + b)**(1/q)` (`x == (u**q - b)/a`, `dx ==
/// q*u**(q - 1)*du/a`), `q` the common denominator of the exponents; `None` otherwise.
///
/// The powers are principal: `(a*x + b)**(p/q) == u**p` holds on every branch. `f` has an
/// antiderivative in terms of elementary functions and error functions exactly when `g` has
/// one (`u` is algebraic over `C(x)` and `x` rational in `u`), so the verdicts carry over
/// (`_radical_substitution`).
fn radical_substitution(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let fractional = |n: &Basic| n.args()[1].as_rational().filter(|r| denom(r) != Int::ONE).cloned();
    let powers: Vec<Basic> = atoms(f, &|n| n.is_pow() && n.args()[0].has(x) && fractional(n).is_some());
    let Some(first) = powers.first() else {
        return Ok(None);
    };
    let base: Basic = first.args()[0].clone();
    if powers.iter().any(|node| node.args()[0] != base) {
        return Ok(None);
    }
    let slope: Basic = crate::core::function::diff(&base, &[(x.clone(), 1)])?;
    if slope.has(x) || is(&slope, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let mut q: Int = Int::ONE;
    for exponent in powers.iter().filter_map(fractional) {
        q = super::risch::integer_lcm(&q, &denom(&exponent));
    }
    let intercept: Basic = expand(&add(&[base.clone(), mul(&[int(-1), slope.clone(), x.clone()])?])?)?;
    let u: Basic = unique_dummy("u");
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in &powers {
        if let Some(exponent) = fractional(node) {
            let power: Int = numer(&exponent) * (&q / denom(&exponent));
            rule.push((node.clone(), pw(&u, &Basic::integer(power))?));
        }
    }
    let degree: Basic = Basic::integer(q.clone());
    let mut g: Basic = subs_map(f, &rule)?;
    let value: Basic = mul(&[add(&[pw(&u, &degree)?, neg(&intercept)?])?, inverse(&slope)?])?;
    g = subs(&g, x, &value)?;
    g = mul(&[
        g,
        degree.clone(),
        pw(&u, &Basic::integer(&q - Int::ONE))?,
        inverse(&slope)?,
    ])?;
    if g.has(x) {
        return Ok(None);
    }
    let radical = |n: &Basic| n.is_pow() && n.args()[0].has(&u) && !n.args()[1].is_integer_value();
    if g.preorder().iter().any(radical) {
        return Ok(None);
    }
    let root: Basic = pw(&base, &inverse(&degree)?)?;
    Ok(Some((g, u, root)))
}

// ---------------------------------------------------------------------
// the decision

/// The integral of `f` in terms of elementary functions and error functions, decided (module
/// documentation): [`ErfIntegral`] with the antiderivative, or the verdict that there is
/// none, or that the question is undecided, and the reason (`erf_integral`).
///
/// `f` is a function of `x` built from rational functions, exponentials, logarithms,
/// trigonometric and hyperbolic functions (the integrands of
/// [`super::risch::risch_integrate`]), and `erf`, `erfc` and `erfi` of elements of that
/// field. The verdict is `true` with the antiderivative, `false` when no antiderivative in
/// terms of elementary functions and error functions exists (proved by the extension of
/// Liouville's theorem of Singer, Saunders and Caviness, with the candidates of Cherry's
/// algorithm complete), `None` when undecided (a tower outside the conditions of the module
/// documentation, irrational values in the square completions, or a step of the Risch
/// algorithm which is not implemented). `exp(-x**2)/x**2` has the antiderivative
/// `-sqrt(pi)*erf(x) - exp(-x**2)/x`, `exp(-x**2)/(exp(x) + 1)` has none.
pub fn erf_integral(f: &Basic, x: &Basic) -> PolyResult<ErfIntegral> {
    let _evaluating = crate::core::parameters::evaluating();
    if !f.has(x) {
        return Ok(ErfIntegral::found(
            mul(&[f.clone(), x.clone()])?,
            "a constant".to_string(),
        ));
    }
    let Some((g, u, root)) = radical_substitution(f, x)? else {
        return erf_integral_without_radicals(f, x);
    };
    let found: ErfIntegral = erf_integral_without_radicals(&g, &u)?;
    let Some(antiderivative) = found.antiderivative else {
        let reason: String = format!("{} (in {} == {})", found.reason, u, root);
        return Ok(ErfIntegral::without(found.verdict, reason));
    };
    checked(subs(&antiderivative, &u, &root)?, f, x, found.reason)
}

/// The antiderivative `total` of `f` once it is verified.
fn checked(total: Basic, f: &Basic, x: &Basic, reason: String) -> PolyResult<ErfIntegral> {
    if crate::integrals::indefinite::is_antiderivative(&total, f, x, &[])? != Some(true) {
        let reason: String = format!("the antiderivative found does not check: {}", total);
        return Ok(ErfIntegral::without(None, reason));
    }
    Ok(ErfIntegral::found(total, reason))
}

/// [`erf_integral`] of an integrand without radicals (`_erf_integral`).
fn erf_integral_without_radicals(f: &Basic, x: &Basic) -> PolyResult<ErfIntegral> {
    let undecided = |reason: String| Ok(ErfIntegral::without(None, reason));
    let mut prepared: Prepared = match prepare(f, x)? {
        Ok(prepared) => prepared,
        Err(why) => return undecided(why),
    };
    let tower: Tower = Tower::new(&prepared.de, &prepared.functions, &prepared.elements)?;
    let mut reasons: Vec<String> = tower.reasons.clone();
    if prepared.rpi.is_some() {
        // pi became the parameter rpi: the tower took it for independent of the other
        // transcendental constants (E, log(2)), which no theorem proves
        let de: &DifferentialExtension = &prepared.de;
        let mut elements: Vec<RationalFunction> = vec![prepared.integrand.clone()];
        elements.extend(prepared.elements.iter().cloned());
        for i in 1..de.T.len() {
            elements.push(de.derivation_of(i)?);
        }
        let constants: BTreeSet<Basic> = elements
            .iter()
            .flat_map(|e| kernels(e, x))
            .filter(|g| !de.T.contains(g))
            .collect();
        if !constants.is_empty() {
            let mut names: Vec<String> = constants.iter().map(Basic::to_string).collect();
            names.sort();
            reasons.push(format!("pi with the constants {}", names.join(", ")));
        }
    }
    if let Some(function) = prepared.functions.last() {
        let (fa, fd) = frac_in(&prepared.integrand, &function.symbol, true)?;
        for (j, coefficient) in fa.quo(&fd)?.terms() {
            if j > 0 && !junk_free(&coefficient, &tower)? {
                reasons.push("a normal denominator in the exponentials next to the error function".to_string());
                break;
            }
        }
    }
    let decided: PolyResult<(Vec<Completion>, Option<CAffine>)> =
        candidates(&prepared, &tower).and_then(|(found, more)| {
            reasons.extend(more);
            let gs: Vec<RationalFunction> = found.iter().map(|c| c.g.clone()).collect();
            let space: Option<CAffine> = elementary_space(&prepared.integrand, &gs, &mut prepared.de)?;
            Ok((found, space))
        });
    let (found, space) = match decided {
        Ok(decided) => decided,
        Err(error) if refused(&error) => return undecided(format!("the parametric integration failed: {}", error)),
        Err(error) => return Err(error),
    };
    let Some(space) = space else {
        if !reasons.is_empty() {
            return undecided(format!("no answer found, undecided: {}", reasons.join("; ")));
        }
        // the extension of Liouville's theorem (Singer, Saunders, Caviness; Cherry): the
        // candidates are complete, and no combination of them leaves an elementary integral
        let reason: String = format!(
            "no constants d_j with f - Sum(d_j*g_j) elementary for the {} candidates",
            found.len()
        );
        return Ok(ErfIntegral::without(Some(false), reason));
    };
    let mut h: RationalFunction = prepared.integrand.clone();
    let mut terms: Vec<Basic> = Vec::new();
    for (d, candidate) in space.point.iter().zip(&found) {
        if d.is_zero() {
            continue;
        }
        h = h.sub(&d.mul(&candidate.g)?)?;
        let w: Basic = in_x(&candidate.w.as_expr()?, &prepared.de)?;
        terms.push(mul(&[
            d.as_expr()?,
            exp(&candidate.c.as_expr()?)?,
            erf_term(&candidate.k.as_expr()?, &w)?,
        ])?);
    }
    let elementary: PolyResult<(Basic, Basic)> = h.as_expr().and_then(|e| {
        let mut de: DifferentialExtension = with_integrand(&prepared.de, &h)?;
        integrate_unlabeled(&e, &mut de, "piecewise")
    });
    let (ans, rest) = match elementary {
        Ok(pair) => pair,
        Err(error) if refused(&error) => {
            return undecided(format!("the elementary part was not integrated: {}", error))
        }
        Err(error) => return Err(error),
    };
    if rest != Basic::zero() {
        return undecided("the elementary part was not integrated".to_string());
    }
    terms.insert(0, ans);
    let mut total: Basic = add(&terms)?;
    let mut back: Vec<(Basic, Basic)> = prepared
        .functions
        .iter()
        .map(|function| (function.symbol.clone(), function.node.clone()))
        .collect();
    if let Some(rpi) = &prepared.rpi {
        back.push((rpi.clone(), pw(&Basic::pi(), &small_rational(-1, 2))?));
    }
    if !back.is_empty() {
        total = subs_map(&total, &back)?;
    }
    total = expanded_arguments(&total)?;
    let i: Basic = Basic::imaginary_unit();
    if total.has(&i) && !f.has(&i) {
        if let Some(real) = real_part(&total, x)? {
            total = real;
        }
    }
    checked(total, f, x, "elementary and error functions".to_string())
}

/// An antiderivative of `f` in terms of elementary functions and error functions (`erf`,
/// `erfi`, the Fresnel integrals) by [`erf_integral`]; `None` when there is none or the
/// question is undecided: `sqrt(pi)*erfi(x)/2` for `exp(x**2)` (`erf_antiderivative`).
pub fn erf_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    Ok(erf_integral(f, x)?.antiderivative)
}

/// Whether `f` has an antiderivative in terms of elementary functions and error functions:
/// `true` (one was found), `false` (proved: there is none), `None` (undecided); see
/// [`erf_integral`] (`is_erf_elementary`).
pub fn is_erf_elementary(f: &Basic, x: &Basic) -> PolyResult<Option<bool>> {
    Ok(erf_integral(f, x)?.verdict)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    #[test]
    fn completions_of_squares() {
        let completed = |b: &str| {
            let (found, complete) =
                square_completions(&RationalFunction::from_expr(&parse(b)).unwrap(), &[parse("x")]).unwrap();
            let shown: Vec<String> = found.iter().map(|(c, k, w)| format!("({}, {}, {})", c, k, w)).collect();
            (shown.join(" "), complete)
        };
        assert_eq!(completed("-x**2 + x").0, "(1/4, 1, x - 1/2)");
        assert_eq!(completed("-x**3"), (String::new(), true));
        assert_eq!(completed("-x**2 + 1/x"), (String::new(), true));
    }

    #[test]
    fn error_functions() {
        let x: Basic = parse("x");
        for (f, answer) in [
            ("x**2*exp(-x**2)", "-x*exp(-x**2)/2 + sqrt(pi)*erf(x)/4"),
            ("exp(-x**2)*erf(x)", "sqrt(pi)*erf(x)**2/4"),
            ("exp(-x)/sqrt(x)", "sqrt(pi)*erf(sqrt(x))"),
        ] {
            assert_eq!(erf_antiderivative(&parse(f), &x).unwrap(), Some(parse(answer)), "{}", f);
        }
        assert_eq!(is_erf_elementary(&parse("exp(-x**2)/x"), &x).unwrap(), Some(false));
    }
}
