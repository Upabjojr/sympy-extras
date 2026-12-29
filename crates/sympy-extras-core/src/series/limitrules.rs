//! Port of `sympy_extras/series/limitrules.py`: rewritings with which the
//! limits of the core are found, or get cases.
//!
//! - [`with_cases_at_poles`]: the limit of an expression with a gamma
//!   function whose argument tends to `v`, a number which depends on a
//!   parameter. The generic formula takes `gamma(v)` for a number; where `v`
//!   is an integer `-j <= 0` the function is written without its pole,
//!   `gamma(d - j) = (-1)**j*gamma(1 + d)*gamma(1 - d)/(d*gamma(1 + j - d))`
//!   (the reflection formula, <https://dlmf.nist.gov/5.5.E3>; the polygamma
//!   functions by <https://dlmf.nist.gov/5.15.E6>), and the limit is taken
//!   again. The limit of `x*gamma(x - b)` at 0 is `(-1)**b/b!` for the
//!   integers `b >= 0`, not 0.
//! - [`equivalent_limit`]: functions without a series at the point
//!   (`LambertW` at `oo`, <https://dlmf.nist.gov/4.13.E10>, `factorial2`
//!   between its values at the even and at the odd numbers, `Ei` along a
//!   parallel to the imaginary axis, <https://dlmf.nist.gov/6.12.E1>) are
//!   replaced by asymptotic forms with a positive factor `K` in the term
//!   which is not exact: a limit which does not depend on `K` is that of the
//!   expression.
//! - [`modulus_limit`]: a product with `exp(w)`, `w` with an imaginary part
//!   which is not bounded, tends to 0 or to the complex infinity with its
//!   modulus.
//! - [`airy_ray_limit`]: `airyai` and `airyaiprime` along a ray off the real
//!   axis tend to 0 or to the complex infinity with their modulus.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, is, terms_of};
use crate::core::function::{derivative, expand_method, xreplace_evaluated};
use crate::core::limits::{limit, limit_node};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::subs::subs;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::exponential::{exp, log};
use crate::functions::special::gamma_functions::{gamma, polygamma};

use super::branchcuts::soft;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// How many classes of poles are told apart in one limit (`_MAX_POLES`).
const MAX_POLES: usize = 3;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

fn has(e: &Basic, wanted: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(wanted)
}

fn is_limit(e: &Basic) -> bool {
    matches!(e.head(), Head::Limit)
}

/// `e.has(NaN, ComplexInfinity, Infinity, NegativeInfinity)`.
fn no_number(e: &Basic) -> bool {
    has(e, &|n| {
        matches!(
            n.head(),
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    })
}

fn is_function(n: &Basic, wanted: &[Function]) -> bool {
    matches!(n.head(), Head::Function(f) if wanted.contains(f))
}

/// The nodes of the functions, sorted by how they are printed.
fn nodes_of(e: &Basic, wanted: &[Function]) -> Vec<Basic> {
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| is_function(n, wanted)));
    nodes.sort_by_cached_key(|n| n.to_string());
    nodes
}

fn replaced(e: &Basic, rules: &HashMap<Basic, Basic>) -> R {
    if rules.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, rules)
}

/// The limit, `None` when it is not found (`_found`).
fn found(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let Some(value) = soft(limit(e, z, z0, dir))? else {
        return Ok(None);
    };
    let nothing: bool = matches!(value.head(), Head::NaN) || value.has(z) || has(&value, &is_limit);
    Ok(if nothing { None } else { Some(value) })
}

/// `4**n*gamma(n + 1/2)/(sqrt(pi)*gamma(n + 2))` (`_catalan_by_gammas`).
fn catalan_by_gammas(n: &Basic) -> R {
    div(
        &mul(&[pow(&int(4), n)?, gamma(&add(&[n.clone(), Basic::half()])?)?])?,
        &mul(&[pow(&Basic::pi(), &Basic::half())?, gamma(&add(&[n.clone(), int(2)])?)?])?,
    )
}

/// `e` with the Catalan numbers whose index tends to infinity or to a number
/// below 0 written with gamma functions: the series of `catalan(x - 2)` at 0
/// asked for this limit again (`without_catalan`).
pub fn without_catalan(e: &Basic, z: &Basic, z0: &Basic) -> R {
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_function(Function::Catalan))) {
        let n: &Basic = &node.args()[0];
        if !n.has(z) {
            continue;
        }
        let at: Basic = subs(n, z, z0)?;
        if yes(&at, Predicate::finite) && (!at.free_symbols().is_empty() || yes(&at, Predicate::nonnegative)) {
            continue;
        }
        rules.insert(node.clone(), catalan_by_gammas(n)?);
    }
    replaced(e, &rules)
}

/// `e` with the factorials, binomial coefficients, beta functions, Catalan
/// and harmonic numbers of `z` written with gamma functions (a binomial
/// coefficient with an integer below is a polynomial) (`_with_gammas`).
fn with_gammas(e: &Basic, z: &Basic) -> R {
    let one: Basic = Basic::one();
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    let wanted: [Function; 5] = [
        Function::Factorial,
        Function::Binomial,
        Function::Beta,
        Function::Catalan,
        Function::Harmonic,
    ];
    for node in e.atoms(Some(&|n: &Basic| is_function(n, &wanted))) {
        if !node.has(z) {
            continue;
        }
        let a: &[Basic] = node.args();
        let value: Basic = if node.is_function(Function::Factorial) {
            gamma(&add(&[a[0].clone(), one.clone()])?)?
        } else if node.is_function(Function::Catalan) {
            catalan_by_gammas(&a[0])?
        } else if node.is_function(Function::Harmonic) && a.len() == 1 {
            add(&[
                polygamma(&int(0), &add(&[a[0].clone(), one.clone()])?)?,
                Basic::euler_gamma(),
            ])?
        } else if node.is_function(Function::Binomial) && !a[1].is_integer_value() {
            let (n, k) = (&a[0], &a[1]);
            div(
                &gamma(&add(&[n.clone(), one.clone()])?)?,
                &mul(&[
                    gamma(&add(&[k.clone(), one.clone()])?)?,
                    gamma(&add(&[n.clone(), neg(k)?, one.clone()])?)?,
                ])?,
            )?
        } else if node.is_function(Function::Beta) && a.len() == 2 {
            let (p, q) = (&a[0], &a[1]);
            div(&mul(&[gamma(p)?, gamma(q)?])?, &gamma(&add(&[p.clone(), q.clone()])?)?)?
        } else {
            continue;
        };
        rules.insert(node.clone(), value);
    }
    replaced(e, &rules)
}

/// The limit of `e` with its factorials, binomial coefficients, beta
/// functions, ... written with gamma functions; `None` when there are none,
/// or no limit is found (`x*beta(x - 1, 5/2)` at 0) (`limit_by_gammas`).
pub fn limit_by_gammas(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let written: Basic = with_gammas(e, z)?;
    if written == *e {
        return Ok(None);
    }
    found(&written, z, z0, dir)
}

/// The limit of the argument `u` when it is finite and has a parameter
/// (`_end`).
fn end_of(u: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let mut end: Option<Basic> = if yes(z0, Predicate::finite) {
        Some(subs(u, z, z0)?)
    } else {
        None
    };
    if end.as_ref().map_or(true, no_number) {
        end = found(u, z, z0, dir)?;
    }
    match end {
        Some(end) if !end.free_symbols().is_empty() && !no_number(&end) => Ok(Some(expand_method(&end)?)),
        _ => Ok(None),
    }
}

/// The gamma or polygamma function `node` at `v + d`, `v` a nonpositive
/// integer, by the reflection formula (`_regular`).
fn regular(node: &Basic, v: &Basic, d: &Basic) -> OptR {
    use crate::functions::elementary::trigonometric::cot;
    let one: Basic = Basic::one();
    let mirrored: Basic = expand_method(&add(&[one.clone(), neg(v)?, neg(d)?])?)?;
    if node.is_function(Function::Gamma) {
        let above: Basic = mul(&[
            pow(&int(-1), &expand_method(&neg(v)?)?)?,
            gamma(&add(&[one.clone(), d.clone()])?)?,
            gamma(&sub(&one, d)?)?,
        ])?;
        return Ok(Some(div(&above, &mul(&[d.clone(), gamma(&mirrored)?])?)?));
    }
    let order: Option<i64> = node.args()[0]
        .as_rational()
        .filter(|_| node.is_function(Function::PolyGamma) && node.args()[0].is_integer_value())
        .and_then(|q| i64::try_from(&crate::numbers::numer(q)).ok())
        .filter(|m| *m >= 0);
    let Some(order) = order else { return Ok(None) };
    let t: Basic = Dummy::new("t", &[]).0;
    let mut cotangent: Basic = cot(&mul(&[Basic::pi(), t.clone()])?)?;
    for _ in 0..order {
        cotangent = derivative(&cotangent, &t)?;
    }
    let sign: Basic = int(if order % 2 == 0 { 1 } else { -1 });
    Ok(Some(sub(
        &mul(&[sign, polygamma(&int(order), &mirrored)?])?,
        &mul(&[Basic::pi(), subs(&cotangent, &t, d)?])?,
    )?))
}

/// `e` with the gamma functions of a symbolic nonpositive integer written
/// `zoo` (`_poles_written`).
fn poles_written(e: &Basic) -> R {
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| {
        is_function(n, &[Function::Gamma, Function::PolyGamma])
    })) {
        let argument: &Basic = &node.args()[node.args().len() - 1];
        if yes(argument, Predicate::integer) && yes(argument, Predicate::nonpositive) {
            rules.insert(node.clone(), Basic::zoo());
        }
    }
    replaced(e, &rules)
}

fn name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

/// A symbol in which `v` is linear with a rational slope, and what it is
/// where `v = value` (`_solved`).
fn solved(v: &Basic, value: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let mut symbols: Vec<Basic> = v
        .free_symbols()
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_) | Head::Dummy(..)))
        .collect();
    symbols.sort_by_cached_key(name);
    for s in symbols {
        let slope: Basic = derivative(v, &s)?;
        if slope.as_rational().is_some() && slope != Basic::zero() {
            let at: Basic = div(&sub(value, &subs(v, &s, &Basic::zero())?)?, &slope)?;
            return Ok(Some((s, expand_method(&at)?)));
        }
    }
    Ok(None)
}

/// Whether the two limits are one (`_same`).
fn same(first: &Basic, second: &Basic) -> PolyResult<bool> {
    if first == second {
        return Ok(true);
    }
    let infinite = |e: &Basic| has(e, &|n| matches!(n.head(), Head::Infinity | Head::ComplexInfinity));
    if !yes(first, Predicate::finite) && !yes(second, Predicate::finite) && (infinite(first) || infinite(second)) {
        return Ok(false);
    }
    Ok(expand_method(&crate::simplify::gammasimp::gammasimp(&sub(first, second)?)?)? == Basic::zero())
}

/// The limit of `e` when the argument of a gamma or polygamma function of it
/// (or of a zeta function, with its pole at 1) tends to a parameter: with the
/// case of the poles where the generic limit hides them, or the limit at the
/// poles when the parameter is known to be at one; `None` when there is no
/// such function, or no limit (`with_cases_at_poles`).
pub fn with_cases_at_poles(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    with_cases_left(e, z, z0, dir, MAX_POLES)
}

fn with_cases_left(e: &Basic, z: &Basic, z0: &Basic, dir: &str, left: usize) -> OptR {
    use crate::concrete::sum_checks::integer_in_range;
    if e.free_symbols().iter().all(|s| s == z) {
        return Ok(None);
    }
    let written: Basic = with_gammas(e, z)?;
    let nodes: Vec<Basic> = nodes_of(&written, &[Function::Gamma, Function::PolyGamma, Function::Zeta])
        .into_iter()
        .filter(|node| node.has(z))
        .collect();
    if nodes.is_empty() {
        return Ok(None);
    }
    // the functions known to be at a pole first
    let mut known: HashMap<Basic, Basic> = HashMap::new();
    let mut open: Vec<(bool, Basic)> = Vec::new();
    for node in &nodes {
        let zeta: bool = node.is_function(Function::Zeta);
        let u: &Basic = &node.args()[node.args().len() - 1];
        if (zeta && node.args().len() != 1) || !u.has(z) {
            continue;
        }
        let Some(v) = end_of(u, z, z0, dir)? else { continue };
        if is(&v, Predicate::integer) == Some(false) || is(&v, Predicate::real) == Some(false) {
            continue;
        }
        if zeta {
            open.push((true, sub(&v, &Basic::one())?));
            continue;
        }
        if yes(&v, Predicate::positive) {
            continue;
        }
        if yes(&v, Predicate::integer) && yes(&v, Predicate::nonpositive) {
            if let Some(value) = regular(node, &v, &expand_method(&sub(u, &v)?)?)? {
                known.insert(node.clone(), value);
            }
            continue;
        }
        open.push((false, v));
    }
    if !known.is_empty() {
        let at_poles: Basic = replaced(&written, &known)?;
        return match with_cases_left(&at_poles, z, z0, dir, left)? {
            Some(deeper) => Ok(Some(deeper)),
            None => found(&at_poles, z, z0, dir),
        };
    }
    let mut generic: Option<Basic> = None;
    for (single, v) in open {
        let j: Basic = Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
        let wanted: Basic = if single { Basic::zero() } else { neg(&j)? };
        let Some((parameter, at)) = solved(&v, &wanted)? else {
            continue;
        };
        let condition: Basic = if single {
            crate::core::relational::eq(&parameter, &at)?
        } else {
            let first: Basic = neg(&v)?;
            integer_in_range(&first, &first, &Basic::zero(), &Basic::oo())?
        };
        if matches!(condition.head(), Head::BooleanFalse) {
            continue;
        }
        let whole: Basic = match &generic {
            Some(g) => g.clone(),
            None => match found(e, z, z0, dir)? {
                Some(g) => g,
                None => return Ok(None),
            },
        };
        generic = Some(whole.clone());
        let there: Basic = poles_written(&subs(&whole, &parameter, &at)?)?;
        if has(&there, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity)) {
            continue; // (gamma(b), the limit of gamma(x + b), shows its poles)
        }
        if left == 0 {
            return Err(PolyError::NotImplemented(
                "too many classes of poles in the parameters".to_string(),
            ));
        }
        let instance: Basic = subs(&written, &parameter, &at)?;
        // (a budget of its own: with functions without a series there the search took 25 s)
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 4.0);
        let value: Option<Basic> = crate::timeout::attempt_within(budget, || {
            if !single {
                if let Some(value) = with_cases_left(&instance, z, z0, dir, left - 1)? {
                    return Ok(Some(value));
                }
            }
            found(&instance, z, z0, dir)
        })?
        .flatten();
        let value: Basic = match value {
            Some(value) if same(&value, &there)? => continue,
            Some(value) if !single => subs(&value, &j, &neg(&v)?)?,
            Some(value) => value,
            None => limit_node(e, z, z0, dir)?,
        };
        if matches!(condition.head(), Head::BooleanTrue) {
            return Ok(Some(value));
        }
        generic = Some(crate::functions::elementary::piecewise::piecewise(&[
            (value, condition),
            (whole, crate::core::logic::true_()),
        ])?);
    }
    Ok(generic)
}

/// `e` in a positive variable `t`, `t` and the point it tends to
/// (`_on_the_way`).
fn on_the_way(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<(Basic, Basic, Basic)> {
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let (moved, point): (Basic, Basic) = match z0.head() {
        Head::Infinity => (t.clone(), Basic::oo()),
        Head::NegativeInfinity => (neg(&t)?, Basic::oo()),
        _ if dir == "-" => (sub(z0, &t)?, Basic::zero()),
        _ => (add(&[z0.clone(), t.clone()])?, Basic::zero()),
    };
    Ok((subs(e, z, &moved)?, t, point))
}

/// The real and the imaginary part of `e`; `None` when they are written with
/// `re` and `im`.
fn explicit_parts(e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some((real, imaginary)) = crate::functions::elementary::complexes::as_real_imag(e, true, None)? else {
        return Ok(None);
    };
    let open = |part: &Basic| has(part, &|n| is_function(n, &[Function::Re, Function::Im]));
    Ok(if open(&real) || open(&imaginary) {
        None
    } else {
        Some((real, imaginary))
    })
}

/// The modulus of the product `term`, and whether it has a factor `exp(w)`
/// with `w` not real, or such a power; `None` when it is not found
/// (`_modulus`).
fn modulus(term: &Basic, t: &Basic) -> PolyResult<Option<(Basic, bool)>> {
    let mut factors: Vec<Basic> = Vec::new();
    let mut turns: bool = false;
    for factor in factors_of(term) {
        if factor.is_function(Function::Exp) {
            let Some((real, imaginary)) = explicit_parts(&factor.args()[0])? else {
                return Ok(None);
            };
            turns = turns || imaginary != Basic::zero();
            factors.push(exp(&real)?);
        } else if yes(&factor, Predicate::extended_real) {
            factors.push(crate::functions::elementary::complexes::abs_(&factor)?);
        } else {
            let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
            if !yes(&exponent, Predicate::real) {
                return Ok(None);
            }
            let Some((real, imaginary)) = explicit_parts(&base)? else {
                return Ok(None);
            };
            // (a power of a negative base with a moving exponent, (-t)**(-1/t), turns as exp(-I*pi/t) does)
            turns = turns || exponent.has(t);
            let square: Basic = add(&[pow(&real, &int(2))?, pow(&imaginary, &int(2))?])?;
            factors.push(pow(&square, &div(&exponent, &int(2))?)?);
        }
    }
    Ok(Some((mul(&factors)?, turns)))
}

/// How far from the boundaries of the sectors of the Airy function the
/// direction must be (`_AIRY_MARGIN`).
const AIRY_MARGIN: f64 = 1e-12;

/// The limit of `A*airyai(c*v)` or `A*airyaiprime(c*v)`, `A` and `c` nonzero
/// numbers, `c` not real, `v` real tending to `oo` or `-oo`: along the ray
/// `|arg(c*v)| = theta < pi`, `airyai(w) ~ exp(-zeta)/(2*sqrt(pi)*w**(1/4))`
/// and `airyaiprime(w) ~ -w**(1/4)*exp(-zeta)/(2*sqrt(pi))`, `zeta =
/// 2*w**(3/2)/3` (DLMF 9.7.5, 9.7.6), whose modulus tends to 0 for `theta <
/// pi/3` and to infinity for `pi/3 < theta < pi`, where the phase turns too
/// (`theta != 2*pi/3`): the limit is `zoo`, as that of `exp(I*x)*exp(x)` at
/// `oo` (known bugs, batch 31: `airyai(I*x)` at `oo` stayed unevaluated).
/// `None` for another expression, and on the boundaries `pi/3` and `2*pi/3`
/// (`airy_ray_limit`).
pub fn airy_ray_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    use crate::core::assumptions::is_number;
    let (moved, t, point) = on_the_way(e, z, z0, dir)?;
    let (constant, node) = crate::core::expr::as_independent(&moved, &t, false)?;
    if !is_function(&node, &[Function::AiryAi, Function::AiryAiPrime])
        || !is_number(&constant)
        || is(&constant, Predicate::zero) != Some(false)
    {
        return Ok(None);
    }
    let (mut c, v) = crate::core::expr::as_independent(&node.args()[0], &t, false)?;
    if !is_number(&c) || !yes(&v, Predicate::extended_real) {
        return Ok(None);
    }
    let Some(end) = soft(limit(&v, &t, &point, "+"))? else {
        return Ok(None);
    };
    match end.head() {
        Head::NegativeInfinity => c = neg(&c)?,
        Head::Infinity => {}
        _ => return Ok(None),
    }
    let Some((real, imaginary)) = crate::numeric::reliable_complex(&c, 30, &[]) else {
        return Ok(None);
    };
    if real == 0.0 && imaginary == 0.0 {
        return Ok(None);
    }
    let theta: f64 = imaginary.atan2(real).abs();
    if !(AIRY_MARGIN..=std::f64::consts::PI - AIRY_MARGIN).contains(&theta) {
        return Ok(None); // (on the real axis: the other rules)
    }
    let (grows, turns): (f64, f64) = (-(1.5 * theta).cos(), (1.5 * theta).sin());
    if grows.abs() < AIRY_MARGIN || turns.abs() < AIRY_MARGIN {
        return Ok(None);
    }
    Ok(Some(if grows < 0.0 { Basic::zero() } else { Basic::zoo() }))
}

/// The limit of a sum whose terms with `exp(w)`, `w` not real, tend to 0 with
/// their modulus and whose other terms have finite limits, or `zoo` when the
/// modulus of one term tends to infinity and the others stay finite; `None`
/// otherwise (`x*exp(1/sqrt(-x))` at 0 is 0) (`modulus_limit`).
pub fn modulus_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let (moved, t, point) = on_the_way(e, z, z0, dir)?;
    let turning: bool = moved
        .atoms(Some(&|n: &Basic| n.is_function(Function::Exp)))
        .iter()
        .any(|node| node.has(&t) && !yes(&node.args()[0], Predicate::extended_real))
        || moved
            .atoms(Some(&|n: &Basic| n.is_pow()))
            .iter()
            .any(|node| node.args()[1].has(&t) && !yes(node, Predicate::extended_real));
    if !turning {
        return Ok(None);
    }
    if let Some(value) = modulus_limit_of(&terms_of(&moved), &t, &point)? {
        return Ok(Some(value));
    }
    let expanded: Basic = expand_method(&moved)?;
    if expanded == moved {
        return Ok(None);
    }
    modulus_limit_of(&terms_of(&expanded), &t, &point)
}

/// [`modulus_limit`] of the sum of `terms` (`_modulus_limit`).
fn modulus_limit_of(terms: &[Basic], t: &Basic, point: &Basic) -> OptR {
    let mut moduli: Vec<(&Basic, Basic, bool)> = Vec::new();
    let mut total: Vec<Basic> = Vec::new();
    for term in terms {
        if !term.has(t) {
            total.push(term.clone());
            continue;
        }
        let Some((size, turns)) = modulus(term, t)? else {
            return Ok(None);
        };
        moduli.push((term, size, turns));
    }
    if !moduli.iter().any(|(_, _, turns)| *turns) {
        return Ok(None);
    }
    let mut infinite: usize = 0;
    for (term, size, turns) in moduli {
        if !turns {
            match found(term, t, point, "+")? {
                Some(value) if yes(&value, Predicate::finite) => total.push(value),
                _ => return Ok(None),
            }
            continue;
        }
        match found(&size, t, point, "+")? {
            Some(end) if matches!(end.head(), Head::Infinity) => infinite += 1,
            Some(end) if end == Basic::zero() => {}
            _ => return Ok(None),
        }
    }
    match infinite {
        0 => Ok(Some(add(&total)?)),
        1 => Ok(Some(Basic::zoo())),
        _ => Ok(None),
    }
}

/// The limit of a product of powers of moduli `Abs(F)` and of other factors,
/// each sum in `F` replaced by the modulus of its dominant term: `|T + R| =
/// |T|*|1 + R/T|` and the second factor tends to 1 when the modulus of every
/// other term is `o(|T|)`. Gruntz's algorithm needs the signs of the exponents
/// of its exponentials, which complex powers such as `(3*I)**x` have not
/// (sympy/sympy#31871); `None` when no sum has one dominant term
/// (`dominant_modulus_limit`).
pub fn dominant_modulus_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let is_abs = |n: &Basic| n.is_function(Function::Abs);
    if !has(e, &is_abs) {
        return Ok(None);
    }
    let (moved, t, point) = on_the_way(e, z, z0, dir)?;
    let mut factors: Vec<Basic> = Vec::new();
    let mut any_replaced: bool = false;
    for factor in factors_of(&moved) {
        let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
        if is_abs(&base) && base.has(&t) && !exponent.has(&t) && yes(&exponent, Predicate::real) {
            let Some(inner) = dominant_modulus(&base.args()[0], &t, &point)? else {
                return Ok(None);
            };
            factors.push(pow(&inner, &exponent)?);
            any_replaced = true;
        } else if has(&factor, &is_abs) && factor.has(&t) {
            return Ok(None);
        } else {
            factors.push(factor);
        }
    }
    if !any_replaced {
        return Ok(None);
    }
    found(&mul(&factors)?, &t, &point, "+")
}

/// An expression whose ratio to `Abs(e)` tends to 1, `e` a product of powers
/// of sums; `None` when a sum has no dominant term (`_dominant_modulus`).
fn dominant_modulus(e: &Basic, t: &Basic, point: &Basic) -> OptR {
    let mut moduli: Vec<Basic> = Vec::new();
    for factor in factors_of(e) {
        let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
        if !base.has(t) {
            moduli.push(crate::functions::elementary::complexes::abs_(&factor)?);
            continue;
        }
        if exponent.has(t) || !yes(&exponent, Predicate::real) {
            return Ok(None);
        }
        if !base.is_add() {
            let Some((size, _)) = modulus(&base, t)? else {
                return Ok(None);
            };
            moduli.push(pow(&size, &exponent)?);
            continue;
        }
        let mut sizes: Vec<Basic> = Vec::new();
        for term in base.args() {
            let Some((size, _)) = modulus(term, t)? else {
                return Ok(None);
            };
            sizes.push(size);
        }
        let mut dominant: Option<&Basic> = None;
        for (i, size) in sizes.iter().enumerate() {
            let mut larger: bool = true;
            for (j, other) in sizes.iter().enumerate() {
                if j != i && found(&div(other, size)?, t, point, "+")? != Some(Basic::zero()) {
                    larger = false;
                    break;
                }
            }
            if larger {
                dominant = Some(size);
                break;
            }
        }
        let Some(dominant) = dominant else {
            return Ok(None);
        };
        moduli.push(pow(dominant, &exponent)?);
    }
    Ok(Some(mul(&moduli)?))
}

/// Two asymptotic forms of `LambertW(u)`, `u -> oo`, and of `LambertW(u,
/// -1)`, `u -> 0` from below: `L1 - K*L2` and `L1 - L2 + K*L2/L1` with `L1 =
/// log(u)`, `L2 = log(L1)` (`log(-u)` and `log(-L1)`) (`_lambertw_forms`).
fn lambertw_forms(
    node: &Basic,
    z: &Basic,
    z0: &Basic,
    dir: &str,
    factor: &Basic,
) -> PolyResult<Option<(Basic, Basic)>> {
    let u: &Basic = &node.args()[0];
    let end: Option<Basic> = found(u, z, z0, dir)?;
    let is_end = |wanted: &dyn Fn(&Basic) -> bool| end.as_ref().is_some_and(wanted);
    let below = || -> PolyResult<bool> {
        Ok(found(&div(&Basic::one(), u)?, z, z0, dir)?.is_some_and(|v| matches!(v.head(), Head::NegativeInfinity)))
    };
    let (first, second): (Basic, Basic) = if node.args().len() == 1 && is_end(&|v| matches!(v.head(), Head::Infinity)) {
        let first: Basic = log(u)?;
        let second: Basic = log(&first)?;
        (first, second)
    } else if node.args().len() == 2 && node.args()[1] == int(-1) && is_end(&|v| *v == Basic::zero()) && below()? {
        let first: Basic = log(&neg(u)?)?;
        let second: Basic = log(&neg(&first)?)?;
        (first, second)
    } else {
        return Ok(None);
    };
    let scaled: Basic = mul(&[factor.clone(), second.clone()])?;
    Ok(Some((
        sub(&first, &scaled)?,
        add(&[first.clone(), neg(&second)?, div(&scaled, &first)?])?,
    )))
}

/// The limit of `e` with its functions `LambertW`, `factorial2` and `Ei`
/// replaced by asymptotic forms, when it does not depend on the factors which
/// are not exact; `None` otherwise (`equivalent_limit`).
pub fn equivalent_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let wanted: [Function; 3] = [Function::LambertW, Function::Factorial2, Function::Ei];
    if !nodes_of(e, &wanted).iter().any(|node| node.has(z)) {
        return Ok(None);
    }
    let (moved, t, point) = on_the_way(e, z, z0, dir)?;
    let mut rough: HashMap<Basic, Basic> = HashMap::new();
    let mut fine: HashMap<Basic, Basic> = HashMap::new();
    let mut factors: BTreeSet<Basic> = BTreeSet::from([t.clone()]);
    for node in nodes_of(&moved, &wanted) {
        if !node.has(&t) {
            continue;
        }
        let factor: Basic = Dummy::new("K", &[(Predicate::positive, true)]).0;
        let u: &Basic = &node.args()[0];
        if node.is_function(Function::LambertW) {
            let Some((first, second)) = lambertw_forms(&node, &t, &point, "+", &factor)? else {
                continue;
            };
            rough.insert(node.clone(), first);
            fine.insert(node.clone(), second);
        } else {
            let form: Basic = if node.is_function(Function::Factorial2) {
                if !found(u, &t, &point, "+")?.is_some_and(|v| matches!(v.head(), Head::Infinity)) {
                    return Ok(None);
                }
                // K = 1 at the even numbers, sqrt(2/pi) at the odd ones
                let half: Basic = div(u, &int(2))?;
                mul(&[
                    factor.clone(),
                    pow(&int(2), &half)?,
                    gamma(&add(&[half.clone(), Basic::one()])?)?,
                ])?
            } else {
                let Some((real, imaginary)) = explicit_parts(u)? else {
                    continue;
                };
                if imaginary == Basic::zero() {
                    continue;
                }
                let (height, abscissa) = (found(&imaginary, &t, &point, "+")?, found(&real, &t, &point, "+")?);
                let sign: i64 = match height.as_ref().map(|h| h.head()) {
                    Some(Head::Infinity) => 1,
                    Some(Head::NegativeInfinity) => -1,
                    _ => continue,
                };
                if abscissa.map_or(true, |a| matches!(a.head(), Head::Infinity)) {
                    continue;
                }
                add(&[
                    mul(&[int(sign), Basic::imaginary_unit(), Basic::pi()])?,
                    div(&mul(&[factor.clone(), exp(u)?])?, u)?,
                ])?
            };
            rough.insert(node.clone(), form.clone());
            fine.insert(node.clone(), form);
        }
        factors.insert(factor);
    }
    if rough.is_empty() {
        return Ok(None);
    }
    let forms: Vec<&HashMap<Basic, Basic>> = if rough == fine {
        vec![&rough]
    } else {
        vec![&rough, &fine]
    };
    for rules in forms {
        let written: Basic = replaced(&moved, rules)?;
        let mut value: Option<Basic> = found(&written, &t, &point, "+")?;
        if value.is_none() {
            value = modulus_limit(&written, &t, &point, "+")?;
        }
        if let Some(value) = value {
            if value.free_symbols().is_disjoint(&factors) {
                return Ok(Some(value));
            }
        }
    }
    Ok(None)
}
