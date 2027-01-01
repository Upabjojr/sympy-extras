//! Port of `sympy_extras/solvers/special.py`: the solutions of second
//! order linear equations with rational coefficients in Bessel, Whittaker
//! (Hermite) and Gauss hypergeometric functions, from the normal form
//! `z'' = r z`.
//!
//! The second solution of Whittaker's equation at an integer `2 mu` is
//! `W_{kappa, mu}`, a Meijer G-function, replaced by `W_{-kappa, mu}(-t)`
//! where `kappa - mu - 1/2` is a nonnegative integer (where `W_{kappa, mu}`
//! is a multiple of `M_{kappa, mu}`); that of Riemann's equation at a
//! logarithmic point is the one at another singular point, with the other
//! exponent where its `2F1` is not defined. An invariant symmetric about a
//! point with more than three singular points is reduced by `t = (x -
//! c)**2`. The `2F1` are written with the classical polynomials (of any
//! degree) and the complete elliptic integrals where they are such. The
//! choices are those of the docstring of the Python module.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::core::sorting::{ArgsItems, SortKey};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::solvers::kovacic::{failure, normal_form, replaced};
use crate::solvers::linear_ode::{normal, root_multiplicities, LinearOperator, UPoly};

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
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pow(b, &int(-1))?])
}
fn sqrt(e: &Basic) -> R {
    pow(e, &Basic::half())
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
/// `hyper(ap, bq, z)`, `1` when an upper parameter is zero (the series is its
/// first term for every lower parameter: the node `hyper((0,), (3/2 - k/2,),
/// z)` became `hyper((), (), z) = exp(z)` at `k = 3`, where the equal
/// parameters cancel, and the Riccati solution made of it did not solve its
/// equation there) (`_hyper`).
fn hyper(ap: &[Basic], bq: &[Basic], z: &Basic) -> R {
    if ap.contains(&Basic::zero()) {
        return Ok(Basic::one());
    }
    crate::functions::special::hyper::hyper(ap, bq, z)
}
fn quarter() -> Basic {
    Basic::rational(Int::ONE, Int::from(4)).expect("1/4")
}
fn rat(r: Rat) -> Basic {
    Basic::from_rational(r)
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn upoly(e: &Basic, x: &Basic) -> PolyResult<Option<UPoly>> {
    match UPoly::of(e, x) {
        Ok(p) => Ok(Some(p)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

/// `a*b*c*...` multiplied from the left, as the Python operators do (a number
/// is distributed over a sum in a product of two).
fn times(factors: &[Basic]) -> R {
    let mut result: Basic = Basic::one();
    for f in factors {
        result = mul(&[result, f.clone()])?;
    }
    Ok(result)
}
fn half_of(e: &Basic) -> R {
    div(e, &int(2))
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
/// `Contains(e, Naturals0)`, evaluated.
fn in_naturals0(e: &Basic) -> R {
    crate::sets::sets::contains(&Basic::atom(Head::Naturals0), e)
}
fn piecewise(pairs: &[(Basic, Basic)]) -> R {
    crate::functions::elementary::piecewise::piecewise(pairs)
}
fn otherwise() -> Basic {
    crate::core::logic::true_()
}
fn length(e: &Basic) -> usize {
    e.to_string().chars().count()
}

/// Whittaker's function `M_{kappa, mu}(t) = exp(-t/2) t**(mu + 1/2)
/// 1F1(mu - kappa + 1/2; 1 + 2 mu; t)` (`whittaker_m`).
pub fn whittaker_m(kappa: &Basic, mu: &Basic, t: &Basic) -> R {
    let half: Basic = Basic::half();
    times(&[
        exp(&half_of(&neg(t)?)?)?,
        pow(t, &add(&[mu.clone(), half.clone()])?)?,
        hyper(
            &[add(&[sub(mu, kappa)?, half])?],
            &[add(&[int(1), mul(&[int(2), mu.clone()])?])?],
            t,
        )?,
    ])
}

/// Whittaker's function `W_{kappa, mu}(t) = exp(t/2) G^{2,0}_{1,2}(t | 1 -
/// kappa; mu + 1/2, 1/2 - mu)` (the Mellin–Barnes integral of DLMF §13.16):
/// defined for all the parameters, unlike Kummer's `U` written with `1F1`
/// (`whittaker_w`).
pub fn whittaker_w(kappa: &Basic, mu: &Basic, t: &Basic) -> R {
    let half: Basic = Basic::half();
    let g: Basic = crate::functions::special::hyper::meijerg(
        &[],
        &[sub(&int(1), kappa)?],
        &[add(&[mu.clone(), half.clone()])?, sub(&half, mu)?],
        &[],
        t,
    )?;
    mul(&[exp(&half_of(t)?)?, g])
}

// ---------------------------------------------------------------------------
// solutions as products of powers of linear factors, an exponential and a
// function

/// The powers of the linear factors, keyed by the point, in the order of
/// their insertion.
type Powers = Vec<(Basic, Basic)>;

fn power_at(powers: &Powers, c: &Basic) -> Basic {
    powers
        .iter()
        .find(|(d, _)| d == c)
        .map(|(_, e)| e.clone())
        .unwrap_or_else(Basic::zero)
}

fn add_power(powers: &mut Powers, c: &Basic, e: &Basic) -> PolyResult<()> {
    match powers.iter_mut().find(|(d, _)| d == c) {
        Some((_, present)) => *present = add(&[present.clone(), e.clone()])?,
        None => powers.push((c.clone(), e.clone())),
    }
    Ok(())
}

/// `prod (x - c)**e * exp(exponent) * function` (the powers keyed by the
/// point `c`) (`_Solution`).
#[derive(Clone, Debug)]
struct Solution {
    powers: Powers,
    exponent: Basic,
    function: Basic,
    /// another form of the same solution (Euler's transformation)
    alternative: Option<Box<Solution>>,
}

impl Solution {
    fn new(powers: Powers, exponent: Basic, function: Basic) -> Solution {
        Solution {
            powers,
            exponent,
            function,
            alternative: None,
        }
    }

    fn times(&self, powers: &Powers, exponent: &Basic) -> PolyResult<Solution> {
        let mut merged: Powers = self.powers.clone();
        for (c, e) in powers {
            add_power(&mut merged, c, e)?;
        }
        let mut result: Solution = Solution::new(
            merged,
            add(&[self.exponent.clone(), exponent.clone()])?,
            self.function.clone(),
        );
        if let Some(alternative) = &self.alternative {
            result.alternative = Some(Box::new(alternative.times(powers, exponent)?));
        }
        Ok(result)
    }
}

fn quoted(name: &str) -> String {
    if name.contains('\'') && !name.contains('"') {
        format!("\"{}\"", name)
    } else {
        format!("'{}'", name.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

/// The text of a sort key as Python writes the tuple
/// (`str(default_sort_key(c))`).
fn sort_key_text(k: &SortKey) -> String {
    let args: String = match &k.args.1 {
        ArgsItems::Keys(keys) if keys.len() == 1 => format!("({},)", sort_key_text(&keys[0])),
        ArgsItems::Keys(keys) => format!("({})", keys.iter().map(sort_key_text).collect::<Vec<_>>().join(", ")),
        ArgsItems::Name(name) => format!("({},)", quoted(name)),
        ArgsItems::Dummy(name, index) => format!("({}, {})", quoted(name), index),
    };
    format!(
        "(({}, {}, {}), ({}, {}), {}, Fraction({}, {}))",
        k.class.0,
        k.class.1,
        quoted(&k.class.2),
        k.args.0,
        args,
        k.exp.as_ref().map_or_else(|| "()".to_string(), |e| sort_key_text(e)),
        crate::numbers::numer(&k.coefficient),
        crate::numbers::denom(&k.coefficient),
    )
}

fn is_positive(c: &Basic) -> bool {
    is(c, Predicate::positive) == Some(true)
}

/// The order of the singular points: `0`, the positive ones, the others
/// (`_point_key`).
fn point_key(c: &Basic) -> (u8, u8, String) {
    (
        u8::from(*c != Basic::zero()),
        u8::from(!is_positive(c)),
        sort_key_text(&crate::core::sorting::sort_key(c)),
    )
}

/// The base of the powers at the singular point `c` (`_linear_factor`).
fn linear_factor(c: &Basic, x: &Basic) -> R {
    if is_positive(c) {
        sub(c, x)
    } else {
        sub(x, c)
    }
}

/// One solution, `special` where `condition` holds and `generic` elsewhere:
/// the powers and exponential of `generic` outside, those of `special`
/// relative to them inside a `Piecewise` (`_cases`).
fn cases(special: &Solution, generic: &Solution, condition: &Basic, x: &Basic) -> PolyResult<Solution> {
    let mut relative: Basic = special.function.clone();
    let mut points: Vec<Basic> = special.powers.iter().map(|(c, _)| c.clone()).collect();
    for (c, _) in &generic.powers {
        if !points.contains(c) {
            points.push(c.clone());
        }
    }
    points.sort_by_cached_key(point_key);
    for c in &points {
        let e: Basic = normal(&sub(&power_at(&special.powers, c), &power_at(&generic.powers, c))?)?;
        if e != Basic::zero() {
            relative = mul(&[relative, pow(&linear_factor(c, x)?, &e)?])?;
        }
    }
    let exponent: Basic = normal(&expand(&sub(&special.exponent, &generic.exponent)?)?)?;
    if exponent != Basic::zero() {
        relative = mul(&[relative, exp(&exponent)?])?;
    }
    let mut found: Solution = Solution::new(
        generic.powers.clone(),
        generic.exponent.clone(),
        piecewise(&[(relative, condition.clone()), (generic.function.clone(), otherwise())])?,
    );
    if let (Some(first), Some(second)) = (&special.alternative, &generic.alternative) {
        found.alternative = Some(Box::new(cases(first, second, condition, x)?));
    }
    Ok(found)
}

/// The expression of a solution: the bases `c - x` at the positive points,
/// `x - c` at the others (positive between the largest point below `0` and
/// the smallest above, so real there for real data), constants dropped; a
/// `Piecewise` function folded (`_assembled`).
fn assembled(s: &Solution, x: &Basic) -> R {
    let mut powers: Powers = Vec::new();
    for (c, e) in &s.powers {
        let e: Basic = normal(e)?;
        if e != Basic::zero() {
            powers.push((c.clone(), e));
        }
    }
    powers.sort_by_cached_key(|(c, _)| point_key(c));
    let mut value: Basic = s.function.clone();
    for (c, e) in &powers {
        value = mul(&[value, pow(&linear_factor(c, x)?, e)?])?;
    }
    let exponent: Basic = normal(&expand(&s.exponent)?)?;
    if exponent != Basic::zero() {
        value = mul(&[value, exp(&exponent)?])?;
    }
    match crate::functions::elementary::piecewise::piecewise_fold(&value, Some(true)) {
        Ok(folded) => value = folded,
        Err(e) if failure(&e) => {}
        Err(e) => return Err(e),
    }
    if matches!(value.head(), Head::Piecewise) {
        // each branch on its own: powsimp does not enter a Piecewise
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        for pair in value.args() {
            pairs.push((without_constant(&tidy(&pair.args()[0])?, x)?, pair.args()[1].clone()));
        }
        return piecewise(&pairs);
    }
    without_constant(&tidy(&value)?, x)
}

/// `exp(-Integral(p)/2)` up to a constant as `(powers, exponent)`: `prod (x
/// - c)**(-res_c/2) exp(exponent)`, the residues `res_c` of `p` at its poles
/// and the rest integrated (a rational function, or what the native
/// integration gives); `None` when it fails (`_prefactor`).
fn prefactor(p: &Basic, x: &Basic) -> PolyResult<Option<(Powers, Basic)>> {
    let (num, den) = numer_denom(&normal(p)?)?;
    let mut powers: Powers = Vec::new();
    let mut rest: Basic = p.clone();
    let den_poly: Option<UPoly> = match upoly(&den, x)? {
        Some(den_poly) if upoly(&num, x)?.is_some() => Some(den_poly),
        _ => None,
    };
    if let Some(den_poly) = den_poly.filter(|d| d.degree() > 0) {
        let found = root_multiplicities(&den_poly)?;
        if found.iter().map(|(_, m)| *m as i64).sum::<i64>() == den_poly.degree() {
            let mut logarithmic: Vec<Basic> = Vec::new();
            for (c, m) in &found {
                let Some(at) = residue(p, c, *m, x)? else {
                    logarithmic = Vec::new();
                    powers = Vec::new();
                    break;
                };
                if at != Basic::zero() {
                    powers.push((c.clone(), half_of(&neg(&at)?)?));
                    logarithmic.push(div(&at, &sub(x, c)?)?);
                }
            }
            if !logarithmic.is_empty() {
                rest = normal(&sub(p, &add(&logarithmic)?)?)?;
            }
        }
    }
    if rest == Basic::zero() {
        return Ok(Some((powers, Basic::zero())));
    }
    let Some(integral) = crate::integrals::indefinite::closed_antiderivative(&rest, x, false, false, None)? else {
        return Ok(None);
    };
    Ok(Some((powers, half_of(&neg(&integral)?)?)))
}

/// The residue of the rational function `p` at its pole `c` of order `m`
/// (`_residue`).
fn residue(p: &Basic, c: &Basic, m: usize, x: &Basic) -> PolyResult<Option<Basic>> {
    let value = (|| -> R {
        let mut g: Basic = normal(&mul(&[p.clone(), pow(&sub(x, c)?, &int(m as i64))?])?)?;
        for _ in 1..m {
            g = normal(&diff(&g, x)?)?;
        }
        normal(&replaced(&g, &[(x.clone(), c.clone())])?)
    })();
    let value: Basic = match value {
        Ok(v) => v,
        Err(e) if failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if value.has(x) {
        return Ok(None);
    }
    let factorial: Int = (1..m as i64).fold(Int::ONE, |f, i| f * Int::from(i));
    Ok(Some(div(&value, &Basic::integer(factorial))?))
}

/// The coefficients of `(x - c)**e` in `r` when `r` is a Laurent
/// polynomial in `x - c` (`_shifted_terms`).
fn shifted_terms(r: &Basic, c: &Basic, x: &Basic) -> PolyResult<Option<BTreeMap<i64, Basic>>> {
    let s: Basic = dummy("s");
    let shifted: Basic = normal(&replaced(r, &[(x.clone(), add(&[c.clone(), s.clone()])?)])?)?;
    let (num, den) = numer_denom(&shifted)?;
    let (Some(den_poly), Some(num_poly)) = (upoly(&den, &s)?, upoly(&num, &s)?) else {
        return Ok(None);
    };
    if den_poly.terms.len() != 1 {
        return Ok(None);
    }
    let j: i64 = den_poly.degree();
    let lead: Basic = den_poly.lc();
    let mut result: BTreeMap<i64, Basic> = BTreeMap::new();
    for (e, coefficient) in num_poly.terms.iter().rev() {
        result.insert(e - j, div(coefficient, &lead)?);
    }
    Ok(Some(result))
}

/// Shifts `c` around which `r` may be a Laurent polynomial
/// (`_candidates`).
fn candidates(r: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let (num, den) = numer_denom(&normal(r)?)?;
    let (Some(den_poly), Some(num_poly)) = (upoly(&den, x)?, upoly(&num, x)?) else {
        return Ok(Vec::new());
    };
    if den_poly.degree() > 0 {
        let found = root_multiplicities(&den_poly)?;
        if found.iter().map(|(_, m)| *m as i64).sum::<i64>() != den_poly.degree() || found.len() != 1 {
            return Ok(Vec::new());
        }
        return Ok(found.into_iter().map(|(r, _)| r).collect());
    }
    if num_poly.is_zero() {
        // r = 0: no singular point to centre a form on (sympy-extras#42)
        return Ok(Vec::new());
    }
    let m: i64 = num_poly.degree();
    if m == 0 {
        return Ok(vec![Basic::zero()]);
    }
    let coefficients: Vec<Basic> = num_poly.all_coeffs();
    let centre: Basic = div(&neg(&coefficients[1])?, &mul(&[int(m), coefficients[0].clone()])?)?;
    Ok(if m > 1 {
        vec![centre]
    } else {
        vec![centre, Basic::zero()]
    })
}

/// A normal-form equation matched to a family (`_Family`).
struct Family {
    c: Basic,
    k: Rat,
    a: Basic,
    parameters: Vec<(&'static str, Basic)>,
}

impl Family {
    fn parameter(&self, name: &str) -> Basic {
        self.parameters
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.clone())
            .expect("a parameter")
    }
}

fn match_bessel(terms: &BTreeMap<i64, Basic>, centre: &Basic) -> PolyResult<Option<Family>> {
    let others: Vec<(i64, Basic)> = terms
        .iter()
        .filter(|(e, _)| **e != -2)
        .map(|(e, v)| (*e, v.clone()))
        .collect();
    if others.len() != 1 {
        return Ok(None);
    }
    let (m, b) = others[0].clone();
    let k: Rat = Rat::from(m + 2) / Rat::from(2);
    if k == Rat::ZERO {
        return Ok(None);
    }
    let a_term: Basic = terms.get(&-2).cloned().unwrap_or_else(Basic::zero);
    // the equation depends on a**2 only: a perfect square is taken out
    let a: Basic = div(&sqrt_parameter(&neg(&b)?)?, &rat(k.clone()))?;
    let nu2: Basic = div(&add(&[a_term, quarter()])?, &pow(&rat(k.clone()), &int(2))?)?;
    Ok(Some(Family {
        c: centre.clone(),
        k,
        a,
        parameters: vec![("nu2", nu2), ("B", b)],
    }))
}

fn match_whittaker(terms: &BTreeMap<i64, Basic>, centre: &Basic) -> PolyResult<Option<Family>> {
    let others: Vec<i64> = terms.keys().filter(|e| **e != -2).copied().collect();
    if others.len() != 2 {
        return Ok(None);
    }
    let (e1, e2) = (others[0], others[1]);
    if e2 != 2 * e1 + 2 {
        return Ok(None);
    }
    let k: Rat = Rat::from(e1 + 2);
    if k == Rat::ZERO {
        return Ok(None);
    }
    let (c, d, e) = (
        terms[&e2].clone(),
        terms[&e1].clone(),
        terms.get(&-2).cloned().unwrap_or_else(Basic::zero),
    );
    let k_expr: Basic = rat(k.clone());
    // (the sign of a is that of kappa: either is a solution)
    let a: Basic = div(&mul(&[int(2), sqrt_parameter(&c)?])?, &k_expr)?;
    let kappa: Basic = div(&neg(&d)?, &mul(&[a.clone(), pow(&k_expr, &int(2))?])?)?;
    let mu2: Basic = div(&add(&[e, quarter()])?, &pow(&k_expr, &int(2))?)?;
    Ok(Some(Family {
        c: centre.clone(),
        k,
        a,
        parameters: vec![("kappa", kappa), ("mu2", mu2)],
    }))
}

/// `sqrt(value2)` with perfect squares recognised: the parameters are
/// exponent differences, which may be taken with either sign
/// (`_sqrt_parameter`).
pub(crate) fn sqrt_parameter(value2: &Basic) -> R {
    let factored: Basic = match crate::polys::polytools::factor(value2, &[], false, true) {
        Ok(f) => f,
        Err(e) if failure(&e) => value2.clone(),
        Err(e) => return Err(e),
    };
    if crate::core::assumptions::is_number(&factored) {
        return sqrt(&factored);
    }
    let mut symbols: Vec<Basic> = factored.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    symbols.sort_by_key(crate::core::symbol::name_key);
    if crate::core::expr::polynomial_like(&factored, &symbols, crate::core::expr::PolynomialKind::Polynomial)
        == Some(true)
    {
        let (constant, factors) = match crate::polys::polytools::sqf_list(&factored, &symbols) {
            Ok(found) => found,
            Err(e) if failure(&e) => return sqrt(&factored),
            Err(e) => return Err(e),
        };
        let even = |m: &Basic| {
            m.as_rational()
                .filter(|r| r.is_int())
                .is_some_and(|r| crate::numbers::numer(r) % Int::from(2) == Int::ZERO)
        };
        if factors.iter().all(|(_, m)| even(m)) {
            let mut root: Basic = sqrt(&constant)?;
            for (f, m) in &factors {
                if let Some(r) = m.as_rational().filter(|r| r.is_int()) {
                    root = mul(&[root, pow(f, &rat(r.clone() / Rat::from(2)))?])?;
                }
            }
            if crate::core::printing::could_extract_minus_sign(&root) {
                root = neg(&root)?;
            }
            return Ok(root);
        }
    }
    sqrt(&factored)
}

/// `e` without its constant factor (and the rational content of a sum)
/// (`_without_constant`).
pub(crate) fn without_constant(e: &Basic, x: &Basic) -> R {
    let (constant, rest) = crate::core::expr::as_independent(e, x, false)?;
    let e: Basic = if constant != Basic::zero() && rest != Basic::zero() {
        rest
    } else {
        e.clone()
    };
    if e.is_add() {
        let (content, primitive) = crate::core::expr::primitive(&e)?;
        if content != Basic::zero() {
            return Ok(primitive);
        }
    }
    Ok(e)
}

/// A light simplification (`_tidy`).
pub(crate) fn tidy(e: &Basic) -> R {
    let measure = |b: &Basic| crate::core::function::count_ops(b);
    match crate::simplify::powsimp::powsimp(e, false, crate::simplify::powsimp::Combine::Exp, false, &measure) {
        Ok(v) => Ok(v),
        Err(err) if failure(&err) => Ok(e.clone()),
        Err(err) => Err(err),
    }
}

fn is_integer(e: &Basic) -> bool {
    is(e, Predicate::integer) == Some(true)
}

fn all_assembled(found: Option<Vec<Solution>>, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    match found {
        None => Ok(None),
        Some(found) => Ok(Some(found.iter().map(|s| assembled(s, x)).collect::<PolyResult<_>>()?)),
    }
}

// ---------------------------------------------------------------------------
// Bessel

/// (`_bessel`).
fn bessel(r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Solution>>> {
    use crate::functions::special::bessel::{besseli, besselj, besselk, bessely};
    for c in candidates(r, x)? {
        let Some(terms) = shifted_terms(r, &c, x)? else {
            continue;
        };
        let Some(family) = match_bessel(&terms, &c)? else {
            continue;
        };
        let (k, a) = (rat(family.k.clone()), family.a.clone());
        let nu: Basic = sqrt_parameter(&family.parameter("nu2"))?;
        let u: Basic = sub(x, &c)?;
        let b: Basic = family.parameter("B");
        let (first, second) = if is_positive(&b) {
            // a is imaginary: modified Bessel functions of sqrt(B)/k u**k
            let t: Basic = mul(&[div(&sqrt(&b)?, &k)?, pow(&u, &k)?])?;
            (besseli(&nu, &t)?, besselk(&nu, &t)?)
        } else {
            let t: Basic = mul(&[a, pow(&u, &k)?])?;
            let first: Basic = besselj(&nu, &t)?;
            let second: Basic = if is(&nu, Predicate::integer) == Some(false) {
                besselj(&neg(&nu)?, &t)?
            } else {
                bessely(&nu, &t)?
            };
            (first, second)
        };
        let powers: Powers = vec![(c.clone(), Basic::half())];
        return Ok(Some(vec![
            Solution::new(powers.clone(), Basic::zero(), first),
            Solution::new(powers, Basic::zero(), second),
        ]));
    }
    Ok(None)
}

/// Solutions of `z'' = r z` in Bessel functions, or `None`
/// (`bessel_solutions`).
pub fn bessel_solutions(r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    all_assembled(bessel(r, x)?, x)
}

// ---------------------------------------------------------------------------
// Whittaker, Kummer, parabolic cylinder

/// `W_{kappa, mu}(t)`, and `W_{-kappa, mu}(-t)` where `kappa - mu - 1/2` is a
/// nonnegative integer (where `W_{kappa, mu}` is a multiple of `M_{kappa,
/// mu}`) (`_whittaker_second`).
pub(crate) fn whittaker_second(kappa: &Basic, mu: &Basic, t: &Basic) -> R {
    let polynomial: Basic = in_naturals0(&normal(&sub(&sub(kappa, mu)?, &Basic::half())?)?)?;
    piecewise(&[
        (whittaker_w(&neg(kappa)?, mu, &neg(t)?)?, polynomial),
        (whittaker_w(kappa, mu, t)?, otherwise()),
    ])
}

/// The parabolic cylinder equation `z'' = (a**2 u**2 - 4 a kappa) z`, `u = x -
/// c`: `exp(-s**2/2) hermite(nu, s)` with `s = sqrt(a) u`, `nu = 2 kappa -
/// 1/2`, and the even (or, for an even nonnegative integer `nu`, odd) `1F1`
/// times `exp(-s**2/2)` (`_hermite`).
fn hermite(family: &Family, x: &Basic) -> PolyResult<Vec<Solution>> {
    let half: Basic = Basic::half();
    let nu: Basic = normal(&sub(&mul(&[int(2), family.parameter("kappa")])?, &half)?)?;
    let s: Basic = mul(&[sqrt(&family.a)?, sub(x, &family.c)?])?;
    let s2: Basic = normal(&expand(&pow(&s, &int(2))?)?)?;
    let even: Basic = hyper(&[half_of(&neg(&nu)?)?], std::slice::from_ref(&half), &s2)?;
    let odd: Basic = mul(&[
        s.clone(),
        hyper(
            &[half_of(&sub(&int(1), &nu)?)?],
            &[rat(Rat::from(3) / Rat::from(2))],
            &s2,
        )?,
    ])?;
    let second: Basic = piecewise(&[(odd, in_naturals0(&normal(&half_of(&nu)?)?)?), (even, otherwise())])?;
    let exponent: Basic = half_of(&neg(&s2)?)?;
    let first: Basic = crate::functions::special::polynomials::hermite(&nu, &s)?;
    Ok(vec![
        Solution::new(Vec::new(), exponent.clone(), first),
        Solution::new(Vec::new(), exponent, second),
    ])
}

/// (`_whittaker`).
fn whittaker(r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Solution>>> {
    let half: Basic = Basic::half();
    for c in candidates(r, x)? {
        let Some(terms) = shifted_terms(r, &c, x)? else {
            continue;
        };
        let Some(family) = match_whittaker(&terms, &c)? else {
            continue;
        };
        let (k, a) = (rat(family.k.clone()), family.a.clone());
        let kappa: Basic = family.parameter("kappa");
        let mu2: Basic = family.parameter("mu2");
        if k == int(2) && normal(&sub(&mu2, &rat(Rat::from(1) / Rat::from(16)))?)? == Basic::zero() {
            return Ok(Some(hermite(&family, x)?));
        }
        let mu: Basic = sqrt_parameter(&mu2)?;
        let u: Basic = sub(x, &c)?;
        let t: Basic = mul(&[a, pow(&u, &k)?])?;
        // w = z(t) phi'**(-1/2), phi' = a k u**(k-1): the constant is dropped;
        // M_{kappa, mu}(t) = exp(-t/2) t**(mu + 1/2) 1F1(mu - kappa + 1/2; 2 mu + 1; t)
        let base: Basic = half_of(&sub(&int(1), &k)?)?;
        let exponent: Basic = half_of(&neg(&t)?)?;
        let two_mu: Basic = mul(&[int(2), mu.clone()])?;
        let first: Solution = Solution::new(
            vec![(
                c.clone(),
                add(&[base.clone(), mul(&[k.clone(), add(&[mu.clone(), half.clone()])?])?])?,
            )],
            exponent.clone(),
            hyper(
                &[add(&[sub(&mu, &kappa)?, half.clone()])?],
                &[add(&[int(1), two_mu.clone()])?],
                &t,
            )?,
        );
        let second: Solution = if !is_integer(&two_mu) {
            // generic in mu, as the solutions of Riemann's equation: at
            // the integers 2*mu the 1F1 is not defined
            Solution::new(
                vec![(c.clone(), add(&[base, mul(&[k, sub(&half, &mu)?])?])?)],
                exponent,
                hyper(&[sub(&sub(&half, &mu)?, &kappa)?], &[sub(&int(1), &two_mu)?], &t)?,
            )
        } else {
            Solution::new(
                vec![(c.clone(), base)],
                Basic::zero(),
                whittaker_second(&kappa, &mu, &t)?,
            )
        };
        return Ok(Some(vec![first, second]));
    }
    Ok(None)
}

/// Solutions of `z'' = r z` in Whittaker functions (`M` through `1F1`, `W`
/// through `meijerg`), or Hermite functions for the parabolic cylinder
/// equation, or `None` (`whittaker_solutions`).
pub fn whittaker_solutions(r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    all_assembled(whittaker(r, x)?, x)
}

// ---------------------------------------------------------------------------
// Riemann's equation: three regular singular points

/// A singular point (`None` for infinity) and the square of its exponent
/// difference.
type SingularPoint = (Option<Basic>, Basic);

/// The singular points of `z'' = r z` with the squares of their exponent
/// differences (`1 + 4 A`, `A` the coefficient of `1/(x - c)**2`, or of
/// `1/x**2` at infinity), `None` unless `r` is Fuchsian with its poles found
/// (`_fuchsian_points`).
fn fuchsian_points(r: &Basic, x: &Basic) -> PolyResult<Option<Vec<SingularPoint>>> {
    let (num, den) = numer_denom(&normal(r)?)?;
    let (Some(den_poly), Some(num_poly)) = (upoly(&den, x)?, upoly(&num, x)?) else {
        return Ok(None);
    };
    if num_poly.is_zero() {
        return Ok(None);
    }
    let found = root_multiplicities(&den_poly)?;
    if found.iter().map(|(_, m)| *m as i64).sum::<i64>() != den_poly.degree() || found.iter().any(|(_, m)| *m > 2) {
        return Ok(None);
    }
    let order_at_infinity: i64 = den_poly.degree() - num_poly.degree();
    if order_at_infinity < 2 {
        return Ok(None);
    }
    let square = |a: Basic| add(&[int(1), mul(&[int(4), a])?]);
    let mut points: Vec<SingularPoint> = Vec::new();
    for (c, m) in found {
        let a: Basic = if m == 2 {
            let g: Basic = normal(&mul(&[r.clone(), pow(&sub(x, &c)?, &int(2))?])?)?;
            normal(&replaced(&g, &[(x.clone(), c.clone())])?)?
        } else {
            Basic::zero()
        };
        points.push((Some(c), square(a)?));
    }
    if order_at_infinity < 4 {
        let a: Basic = if order_at_infinity == 2 {
            normal(&div(&num_poly.lc(), &den_poly.lc())?)?
        } else {
            Basic::zero()
        };
        points.push((None, square(a)?));
    }
    Ok(Some(points))
}

/// `phi` sending `c1, c2, c3` to `0, 1, oo` (`None` is infinity)
/// (`_moebius`).
fn moebius(c1: Option<&Basic>, c2: Option<&Basic>, c3: Option<&Basic>, x: &Basic) -> R {
    match (c1, c2, c3) {
        (None, Some(c2), Some(c3)) => div(&sub(c2, c3)?, &sub(x, c3)?),
        (Some(c1), None, Some(c3)) => div(&sub(x, c1)?, &sub(x, c3)?),
        (Some(c1), Some(c2), None) => div(&sub(x, c1)?, &sub(c2, c1)?),
        (Some(c1), Some(c2), Some(c3)) => div(&mul(&[sub(x, c1)?, sub(c2, c3)?])?, &mul(&[sub(x, c3)?, sub(c2, c1)?])?),
        _ => Err(PolyError::Value("two points at infinity".to_string())),
    }
}

/// The solution of exponent `(1 + lam)/2` at the point `i` (sent to 0), the
/// points `j`, `l` sent to `1`, `oo`: `phi**alpha (1 - phi)**beta 2F1(a, b;
/// 1 + lam; phi) / sqrt(phi')`, written as powers of linear factors
/// (`1/sqrt(phi')` is `x - c3` up to a constant). The exponent `beta = (1 +-
/// mu)/2` at `j` is the one which the powers `outer` of the factor
/// `exp(-Integral(p)/2)` cancel, when there is one (the `2F1` is then the
/// one of the polynomial families, not its Euler transform)
/// (`_riemann_local`).
fn riemann_local(
    points: &[SingularPoint],
    i: usize,
    j: usize,
    l: usize,
    lam: &Basic,
    x: &Basic,
    outer: &Powers,
) -> PolyResult<Solution> {
    let (c1, c2, c3) = (points[i].0.as_ref(), points[j].0.as_ref(), points[l].0.as_ref());
    let mut mu: Basic = sqrt_parameter(&points[j].1)?;
    if let Some(c2) = c2 {
        let e: Basic = power_at(outer, c2);
        let plus: Basic = add(&[e.clone(), half_of(&add(&[int(1), mu.clone()])?)?])?;
        let minus: Basic = add(&[e, half_of(&sub(&int(1), &mu)?)?])?;
        if normal(&plus)? != Basic::zero() && normal(&minus)? == Basic::zero() {
            mu = neg(&mu)?;
        }
    }
    let nu: Basic = sqrt_parameter(&points[l].1)?;
    let mut phi: Basic = normal(&moebius(c1, c2, c3, x)?)?;
    let (numerator, denominator) = numer_denom(&phi)?;
    if crate::core::printing::could_extract_minus_sign(&numerator) {
        // 1/(1 - x), not -1/(x - 1)
        phi = div(&neg(&numerator)?, &expand(&neg(&denominator)?)?)?;
    }
    let local = |mu: &Basic| -> PolyResult<Solution> {
        let one_lam: Basic = add(&[int(1), lam.clone()])?;
        let alpha: Basic = half_of(&one_lam)?;
        let beta: Basic = half_of(&add(&[int(1), mu.clone()])?)?;
        let total: Basic = add(&[one_lam.clone(), mu.clone()])?;
        let a1: Basic = half_of(&add(&[total.clone(), nu.clone()])?)?;
        let b1: Basic = half_of(&sub(&total, &nu)?)?;
        let mut powers: Powers = points
            .iter()
            .filter_map(|(c, _)| c.clone().map(|c| (c, Basic::zero())))
            .collect();
        // phi = (x - c1)/(x - c3), 1 - phi = (x - c2)/(x - c3) up to constants
        let rest: Basic = sub(&sub(&int(1), &alpha)?, &beta)?;
        for (c, e) in [(c1, alpha), (c2, beta), (c3, rest)] {
            if let Some(c) = c {
                add_power(&mut powers, c, &e)?;
            }
        }
        Ok(Solution::new(
            powers,
            Basic::zero(),
            hyper(&[a1, b1], &[one_lam], &phi)?,
        ))
    };
    let mut found: Solution = local(&mu)?;
    if [lam, &mu, &nu].iter().any(|e| !e.free_symbols().is_empty()) && mu != Basic::zero() {
        // Euler's transformation: the same solution with the other exponent
        // at j, which may be the named function when this one is not
        found.alternative = Some(Box::new(local(&neg(&mu)?)?));
    }
    Ok(found)
}

/// Two independent solutions of Riemann's equation with these three singular
/// points (see the docstring of the Python module for the choice); one only
/// when the three exponent differences are integers of odd sum (a reducible
/// equation, whose solutions of the larger exponents may coincide). `outer`
/// are the powers of `exp(-Integral(p)/2)`: the solution of exponent 0 in `y`
/// at the first point comes first (`_riemann`).
fn riemann(points: &[SingularPoint], x: &Basic, outer: &Powers) -> PolyResult<Option<Vec<Solution>>> {
    if points.len() != 3 {
        return Ok(None);
    }
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by_cached_key(|i| match &points[*i].0 {
        None => (1, (0, 0, String::new())),
        Some(c) => (0, point_key(c)),
    });
    let mut lams: Vec<Basic> = points
        .iter()
        .map(|(_, square)| sqrt_parameter(square))
        .collect::<PolyResult<_>>()?;
    let local = |i: usize, lam: &Basic| -> PolyResult<Solution> {
        let others: Vec<usize> = order.iter().copied().filter(|j| *j != i).collect();
        riemann_local(points, i, others[0], others[1], lam, x, outer)
    };
    let first: usize = order[0];
    if !is_integer(&lams[first]) {
        let plus: Basic = lams[first].clone();
        let minus: Basic = neg(&plus)?;
        if let Some(c1) = &points[first].0 {
            let at: Basic = add(&[power_at(outer, c1), half_of(&sub(&int(1), &plus)?)?])?;
            if normal(&at)? == Basic::zero() {
                return Ok(Some(vec![local(first, &minus)?, local(first, &plus)?]));
            }
        }
        return Ok(Some(vec![local(first, &plus)?, local(first, &minus)?]));
    }
    // a logarithmic point: its solution of the larger exponent, and one at
    // another point (one whose exponent difference is not an integer when
    // there is one)
    for lam in lams.iter_mut() {
        if is_integer(lam) && is(lam, Predicate::negative) == Some(true) {
            *lam = neg(lam)?;
        }
    }
    if lams.iter().all(is_integer) {
        let total: Basic = normal(&add(&lams)?)?;
        let odd: bool = crate::core::expr::is_integer_class(&total)
            && total
                .as_rational()
                .is_some_and(|r| crate::numbers::numer(r) % Int::from(2) != Int::ZERO);
        if odd {
            return Ok(Some(vec![local(first, &lams[first])?]));
        }
    }
    let j: usize = order[1..]
        .iter()
        .copied()
        .find(|i| !is_integer(&lams[*i]))
        .unwrap_or(order[1]);
    let lam: Basic = lams[j].clone();
    let mut second: Solution = local(j, &lam)?;
    if !lam.free_symbols().is_empty() && !principal_root(&lam) {
        // where 1 + lam is a nonpositive integer the 2F1 of exponent
        // (1 + lam)/2 is not defined, and where it is the limit, it is the
        // first solution (Legendre's equation at n = -1, -2, ...: the
        // solution at infinity of exponent n + 1 is the polynomial
        // legendre(-n - 1, x)); there it is the one of exponent (1 - lam)/2
        let lower: Basic = in_naturals0(&normal(&sub(&int(-1), &lam)?)?)?;
        if lower != crate::core::logic::false_() {
            second = cases(&local(j, &neg(&lam)?)?, &second, &lower, x)?;
        }
    }
    Ok(Some(vec![local(first, &lams[first])?, second]))
}

/// Whether `e` is a square root (never a negative number)
/// (`_principal_root`).
fn principal_root(e: &Basic) -> bool {
    e.is_pow() && e.args()[1] == Basic::half()
}

/// (`_hypergeometric`).
fn hypergeometric(r: &Basic, x: &Basic, outer: &Powers) -> PolyResult<Option<Vec<Solution>>> {
    let Some(points) = fuchsian_points(r, x)? else {
        return Ok(None);
    };
    match points.len() {
        3 => riemann(&points, x, outer),
        n if n > 3 => quadratic(r, &points, x),
        _ => Ok(None),
    }
}

/// `rho(t)` with `r(c + u) = rho(u**2)`, `None` unless `r` is symmetric about
/// `c` (`_even_part`).
fn even_part(r: &Basic, c: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (u, t) = (dummy("u"), dummy("t"));
    let shifted: Basic = normal(&replaced(r, &[(x.clone(), add(&[c.clone(), u.clone()])?)])?)?;
    let mirrored: Basic = replaced(&shifted, &[(u.clone(), neg(&u)?)])?;
    if normal(&sub(&shifted, &mirrored)?)? != Basic::zero() {
        return Ok(None);
    }
    let (num, den) = numer_denom(&shifted)?;
    let (Some(num_poly), Some(den_poly)) = (upoly(&num, &u)?, upoly(&den, &u)?) else {
        return Ok(None);
    };
    if num_poly.terms.keys().chain(den_poly.terms.keys()).any(|k| k % 2 != 0) {
        return Ok(None);
    }
    let halved = |p: &UPoly| UPoly::new(p.terms.iter().map(|(k, v)| (k / 2, v.clone())).collect(), &t).as_expr();
    Ok(Some(replaced(
        &div(&halved(&num_poly)?, &halved(&den_poly)?)?,
        &[(t.clone(), x.clone())],
    )?))
}

/// Riemann's equation after `t = (x - c)**2` for an invariant symmetric about
/// `c`: `R(t) = (rho(t) - 3/(4 t))/(4 t)` (the Schwarzian of `u**2` is `-3/(2
/// u**2)`) and `z(x) = Z((x - c)**2)/sqrt(x - c)` (`_quadratic`).
fn quadratic(r: &Basic, points: &[SingularPoint], x: &Basic) -> PolyResult<Option<Vec<Solution>>> {
    let finite: Vec<Basic> = points.iter().filter_map(|(c, _)| c.clone()).collect();
    if finite.is_empty() {
        return Ok(None);
    }
    let centre: Basic = normal(&div(&add(&finite)?, &int(finite.len() as i64))?)?;
    let Some(rho) = even_part(r, &centre, x)? else {
        return Ok(None);
    };
    let schwarzian: Basic = div(&rat(Rat::from(3) / Rat::from(4)), x)?;
    let big_r: Basic = normal(&div(&sub(&rho, &schwarzian)?, &mul(&[int(4), x.clone()])?)?)?;
    let Some(inner_points) = fuchsian_points(&big_r, x)?.filter(|p| p.len() == 3) else {
        return Ok(None);
    };
    let Some(inner) = riemann(&inner_points, x, &Vec::new())? else {
        return Ok(None);
    };
    let t: Basic = dummy("t");
    let square: Basic = pow(&sub(x, &centre)?, &int(2))?;
    let moved = |e: &Basic| replaced(&replaced(e, &[(x.clone(), t.clone())])?, &[(t.clone(), square.clone())]);
    let mut found: Vec<Solution> = Vec::new();
    for s in &inner {
        let mut powers: Powers = vec![(centre.clone(), neg(&Basic::half())?)];
        for (d, e) in &s.powers {
            // t - d = (x - c - sqrt(d)) (x - c + sqrt(d))
            if *d == Basic::zero() {
                add_power(&mut powers, &centre, &mul(&[int(2), e.clone()])?)?;
                continue;
            }
            let root: Basic = sqrt(d)?;
            for point in [add(&[centre.clone(), root.clone()])?, sub(&centre, &root)?] {
                add_power(&mut powers, &point, e)?;
            }
        }
        found.push(Solution::new(powers, moved(&s.exponent)?, moved(&s.function)?));
    }
    Ok(Some(found))
}

/// Solutions of `z'' = r z` through Gauss's hypergeometric function when `r`
/// has three regular singular points (counting infinity), or is symmetric
/// about a point and has three after `t = (x - c)**2`, or `None`
/// (`hypergeometric_solutions`).
pub fn hypergeometric_solutions(r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    all_assembled(hypergeometric(r, x, &Vec::new())?, x)
}

// ---------------------------------------------------------------------------
// the named functions

/// A `2F1` which the native `hyperexpand` writes with the complete elliptic
/// integrals, or one of argument `(1 - u)/2` (`u` simpler than the argument)
/// as a Legendre, Chebyshev, Gegenbauer or Jacobi function of `u` (up to a
/// constant factor) (`_named_hyper`).
fn named_hyper(h: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::special::hyper::{hyper_ap, hyper_bq};
    use crate::functions::special::polynomials as named;
    use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
    let (ap, bq, w) = (hyper_ap(h), hyper_bq(h), &h.args()[2]);
    if ap.len() != 2 || bq.len() != 1 {
        return Ok(None);
    }
    let symbolic: bool = ap.iter().chain(bq).any(|p| !p.free_symbols().is_empty());
    if !symbolic {
        let expanded: Option<Basic> =
            crate::timeout::attempt_within(Some(2.0), || hyperexpand(h, false, Rewrite::Default, None))?;
        if let Some(expanded) = expanded {
            let nodes: Vec<Basic> = expanded.preorder();
            let elliptic = |n: &Basic| n.is_function(Function::EllipticK) || n.is_function(Function::EllipticE);
            if nodes.iter().any(elliptic) && !nodes.iter().any(|n| matches!(n.head(), Head::Hyper)) {
                return Ok(Some(expanded));
            }
        }
    }
    let u: Basic = normal(&expand(&sub(&int(1), &mul(&[int(2), w.clone()])?)?)?)?;
    let linear: bool = upoly(&u, x)?.is_some_and(|p| p.degree() == 1);
    if !linear || length(&u) >= length(w) {
        return Ok(None);
    }
    let minus = |e: &Basic| crate::core::printing::could_extract_minus_sign(e);
    let (mut a, mut b) = (&ap[0], &ap[1]);
    if !minus(a) && minus(b) {
        (a, b) = (b, a);
    }
    let c: &Basic = &bq[0];
    let half: Basic = Basic::half();
    let n: Basic = normal(&neg(a)?)?;
    let alpha: Basic = normal(&sub(c, &int(1))?)?;
    let beta: Basic = normal(&sub(&add(&[a.clone(), b.clone()])?, c)?)?;
    if alpha == Basic::zero() && beta == Basic::zero() {
        return Ok(Some(named::legendre(&n, &u)?));
    }
    if alpha == beta && beta == neg(&half)? {
        return Ok(Some(named::chebyshevt(&n, &u)?));
    }
    if alpha == beta && beta == half {
        return Ok(Some(named::chebyshevu(&n, &u)?));
    }
    if symbolic && normal(&sub(&alpha, &beta)?)? == Basic::zero() {
        return Ok(Some(named::gegenbauer(&n, &add(&[alpha, half])?, &u)?));
    }
    if symbolic {
        return Ok(Some(named::jacobi(&n, &alpha, &beta, &u)?));
    }
    Ok(None)
}

/// `e` with its `2F1` written with named functions where they are such
/// ([`named_hyper`]), the rational factors cancelled (`_named`).
pub(crate) fn named(e: &Basic, x: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in e.preorder() {
        if matches!(node.head(), Head::Hyper) && !rule.iter().any(|(n, _)| *n == node) {
            if let Some(value) = named_hyper(&node, x)? {
                rule.push((node, value));
            }
        }
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let found: Basic = without_constant(&tidy(&replaced(e, &rule)?)?, x)?;
    let cancelled: Basic = without_constant(&normal(&found)?, x)?;
    Ok(if length(&cancelled) <= length(&found) {
        cancelled
    } else {
        found
    })
}

/// Solutions of a second order linear equation with rational coefficients
/// in Bessel, Whittaker, Hermite or hypergeometric functions, or `None` when
/// the equation is not recognised (`special_solutions`).
pub fn special_solutions(equation: &Basic, f: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let l: LinearOperator = LinearOperator::from_equation(equation, f)?;
    let x: Basic = match f.args().first() {
        Some(x) if x.is_symbol() && l.order() == 2 => x.clone(),
        _ => return Ok(None),
    };
    let (a2, a1, a0) = (&l.coefficients[2], &l.coefficients[1], &l.coefficients[0]);
    let p: Basic = normal(&div(a1, a2)?)?;
    let q: Basic = normal(&div(a0, a2)?)?;
    let r: Basic = normal_form(&p, &q, &x)?;
    let Some((powers, exponent)) = prefactor(&p, &x)? else {
        return Ok(None);
    };
    let mut found: Vec<Solution> = bessel(&r, &x)?.unwrap_or_default();
    if found.is_empty() {
        found = whittaker(&r, &x)?.unwrap_or_default();
    }
    if found.is_empty() {
        found = hypergeometric(&r, &x, &powers)?.unwrap_or_default();
    }
    if found.is_empty() {
        // Bessel and Whittaker functions of a rational argument or of its
        // square root, then Gauss's function of a rational function of
        // degree at most 6 (integration round 31, tasks D1 and D2)
        if let Some(pulled) = crate::solvers::special_pullbacks::pullback_solutions(a2, a1, a0, &x)? {
            return Ok(Some(pulled));
        }
        return crate::solvers::hypergeometric_pullbacks::hypergeometric_pullback_solutions(
            a2,
            a1,
            a0,
            &x,
            6,
            Some(10.0),
        );
    }
    let mut solutions: Vec<Basic> = Vec::new();
    for z in &found {
        let moved: Solution = z.times(&powers, &exponent)?;
        // the shorter form: a named function rather than a 2F1
        let mut solution: Basic = named(&assembled(&moved, &x)?, &x)?;
        if let Some(alternative) = &moved.alternative {
            let other: Basic = named(&assembled(alternative, &x)?, &x)?;
            if length(&other) < length(&solution) {
                solution = other;
            }
        }
        let mut coincides: bool = false;
        for s in &solutions {
            if !normal(&div(&solution, s)?)?.has(&x) {
                coincides = true;
                break;
            }
        }
        if coincides {
            // (two solutions of the larger exponents at two logarithmic points coincide)
            continue;
        }
        solutions.push(solution);
    }
    Ok(Some(solutions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_of_the_sort_keys() {
        // str(default_sort_key(Symbol('c'))) and str(default_sort_key(Rational(1, 2))) in Python
        let c: Basic = crate::core::symbol::Symbol::new("c", &[]).0;
        assert_eq!(
            sort_key_text(&crate::core::sorting::sort_key(&c)),
            "((2, 0, 'Symbol'), (1, ('c',)), ((1, 0, 'Number'), (0, ()), (), Fraction(1, 1)), Fraction(1, 1))"
        );
        assert_eq!(
            sort_key_text(&crate::core::sorting::sort_key(&Basic::half())),
            "((1, 0, 'Number'), (0, ()), (), Fraction(1, 2))"
        );
    }

    #[test]
    fn hyper_of_a_zero_upper_parameter() {
        let z: Basic = crate::core::symbol::Symbol::new("z", &[]).0;
        assert_eq!(hyper(&[Basic::zero()], &[Basic::half()], &z), Ok(Basic::one()));
    }

    fn legendre_equation(x: &Basic, n: &Basic, y: &Basic) -> Basic {
        let d = |k: u64| crate::core::function::diff(y, &[(x.clone(), k)]).unwrap();
        let one_minus: Basic = sub(&int(1), &pow(x, &int(2)).unwrap()).unwrap();
        add(&[
            times(&[one_minus, d(2)]).unwrap(),
            times(&[int(-2), x.clone(), d(1)]).unwrap(),
            times(&[n.clone(), add(&[n.clone(), int(1)]).unwrap(), y.clone()]).unwrap(),
        ])
        .unwrap()
    }

    /// Legendre's equation of a symbolic degree: the named function first, the
    /// second solution with its case; both proved by their equations.
    #[test]
    fn legendre_of_general_degree() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let n: Basic = crate::core::symbol::Symbol::new("n", &[]).0;
        let y: Basic = std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("y", None, &[]))
            .apply(vec![x.clone()])
            .unwrap();
        let equation: Basic = legendre_equation(&x, &n, &y);
        let found: Vec<Basic> = special_solutions(&equation, &y).unwrap().unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].to_string(), "legendre(n, x)");
        assert!(matches!(found[1].head(), Head::Piecewise));
        let proved =
            |value: &Basic| crate::solvers::special_check::solves_by_special_odes(&equation, &y, value, 4.0).unwrap();
        assert!(proved(&found[0]));
        let next: Basic = crate::functions::special::polynomials::legendre(&add(&[n, int(1)]).unwrap(), &x).unwrap();
        assert!(!proved(&next));
    }

    /// `x (1 - x**2) y'' + (1 - 3 x**2) y' - x y = 0`: the complete elliptic
    /// integrals.
    #[test]
    fn complete_elliptic_integrals() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let y: Basic = std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("y", None, &[]))
            .apply(vec![x.clone()])
            .unwrap();
        let d = |k: u64| crate::core::function::diff(&y, &[(x.clone(), k)]).unwrap();
        let x2: Basic = pow(&x, &int(2)).unwrap();
        let equation: Basic = add(&[
            times(&[x.clone(), sub(&int(1), &x2).unwrap(), d(2)]).unwrap(),
            times(&[sub(&int(1), &times(&[int(3), x2]).unwrap()).unwrap(), d(1)]).unwrap(),
            times(&[int(-1), x.clone(), y.clone()]).unwrap(),
        ])
        .unwrap();
        let found: Vec<Basic> = special_solutions(&equation, &y).unwrap().unwrap();
        let texts: Vec<String> = found.iter().map(|s| s.to_string()).collect();
        assert_eq!(texts, ["elliptic_k(x**2)", "elliptic_k(1 - x**2)"]);
    }

    /// `sum_i sum_k rows[i][k] x**k y^(i) / d`.
    fn equation_of(rows: &[&[i64]], d: i64, x: &Basic, y: &Basic) -> Basic {
        let mut terms: Vec<Basic> = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let derivative: Basic = if i == 0 {
                y.clone()
            } else {
                crate::core::function::diff(y, &[(x.clone(), i as u64)]).unwrap()
            };
            for (k, c) in row.iter().enumerate() {
                let c: Basic = Basic::from_rational(crate::numbers::Rat::from(*c) / crate::numbers::Rat::from(d));
                let power: Basic = crate::core::power::pow(x, &Basic::int(k as i64)).unwrap();
                let term: Basic = crate::core::mul::mul(&[c, power]).unwrap();
                terms.push(crate::core::mul::mul(&[term, derivative.clone()]).unwrap());
            }
        }
        crate::core::add::add(&terms).unwrap()
    }

    /// The values of the Python function: elliptic integrals, Kummer's and
    /// Gauss's equations with integer differences, Airy's equation, the symmetric
    /// four-point equation, none for the equation without a symmetry.
    #[test]
    fn solutions_of_the_reference() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let y: Basic = std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("y", None, &[]))
            .apply(vec![x.clone()])
            .unwrap();
        let cases: [(&[&[i64]], i64, &str); 9] = [
            (&[&[0, 1], &[1, 0, -1], &[0, 1, 0, -1]], 1, "[elliptic_e(x**2), -elliptic_e(1 - x**2) + elliptic_k(1 - x**2)]"),
            (&[&[-1], &[4, -8], &[0, 4, -4]], 4, "[elliptic_k(x), elliptic_k(1 - x)]"),
            (&[&[-1], &[3, -3], &[0, 3]], 3, "[hyper((1/3,), (1,), x), exp(x)*meijerg(((), (5/6,)), ((1/2, 1/2), ()), x)/sqrt(x)]"),
            (&[&[-1], &[6, -3], &[0, 3]], 3, "[hyper((1/3,), (2,), x), exp(x)*meijerg(((), (1/3,)), ((0, 1), ()), x)/x]"),
            (&[&[-1], &[12, -19], &[0, 12, -12]], 12, "[hyper((1/4, 1/3), (1,), x), (1 - x)**(5/12)*hyper((2/3, 3/4), (17/12,), 1 - x)]"),
            (&[&[0, 1], &[], &[1]], 1, "[sqrt(x)*besselj(1/3, 2*x**(3/2)/3), sqrt(x)*besselj(-1/3, 2*x**(3/2)/3)]"),
            (&[&[0, -2], &[3, 0, -15], &[0, 6, 0, -6]], 6, "[sqrt(x)*hyper((5/8 - sqrt(33)/24, sqrt(33)/24 + 5/8), (5/4,), x**2), hyper((3/8 - sqrt(33)/24, sqrt(33)/24 + 3/8), (3/4,), x**2)]"),
            (&[&[1], &[], &[0, 3, -4, 1]], 1, "None"),
            (&[&[1], &[0, 1], &[1]], 1, "[exp(-x**2/2), x*exp(-x**2/2)*hyper((1/2,), (3/2,), x**2/2)]"),
        ];
        for (rows, d, expected) in cases {
            let found: Option<Vec<Basic>> = special_solutions(&equation_of(rows, d, &x, &y), &y).unwrap();
            let shown: String = found.map_or("None".to_string(), |v| {
                let texts: Vec<String> = v.iter().map(|s| s.to_string()).collect();
                format!("[{}]", texts.join(", "))
            });
            assert_eq!(shown, expected);
        }
    }
}
