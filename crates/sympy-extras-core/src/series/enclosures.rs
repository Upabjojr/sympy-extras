//! Port of `sympy_extras/series/enclosures.py`: limits at infinity by
//! elementary enclosures of the gamma functions.
//!
//! Gruntz's algorithm expands `loggamma(u)` by Stirling's series in the most
//! rapidly varying subexpression; when `u` is itself a gamma function of the
//! variable (`digamma(log(gamma(log(gamma(x)))))`) the nested series took
//! minutes, or did not finish. Here every gamma function, logarithm of a gamma
//! function, digamma function and harmonic number of an argument `u` which
//! tends to `+oo` is replaced by elementary bounds which hold for every real
//! `u > 0`:
//!
//! ```text
//! S(u) < log(gamma(u)) < S(u) + 1/(12*u),     S(u) = (u - 1/2)*log(u) - u + log(2*pi)/2,
//! log(u) - 1/(2*u) - 1/(12*u**2) < psi(u) < log(u) - 1/(2*u)
//! ```
//!
//! (DLMF 5.6.1, and 5.9.13 with `0 < 1/(e**t - 1) - 1/t + 1/2 < t/12` for
//! `t > 0`; `harmonic(u) = psi(u + 1) + EulerGamma`), and, from these and `1 + y <=
//! exp(y) <= 1 + y + y**2` for `|y| <= 1`,
//! `u - 1/2 - 1/(12*u) < exp(psi(u)) < u - 1/2 + 1/(4*u)` for `u >= 1` (`exp(psi(u))` within `u*exp(-1/(2*u))` and
//! `u*exp(-1/(2*u) - 1/(12*u**2))` would leave the quotient below to Gruntz's
//! algorithm, which takes minutes on the exponential of it). The bounds go up
//! through the expression by monotony: sums, products and powers of terms of
//! known signs, `exp`, `log`, `atan` and the functions above (increasing for
//! `u > 3/2`), each subexpression enclosed as `lo(x) <= f(x) <= hi(x)` for `x`
//! large enough with elementary `lo` and `hi` (equal for a subexpression without
//! such a function). When the limits of `lo` and `hi` are the same, the
//! expression has that limit (squeezed between them); otherwise nothing is
//! concluded. The limits of the bounds have no gamma functions left: they are
//! found part by part where the parts have limits which add or multiply
//! ([`limit_by_parts`]), and by Gruntz's algorithm otherwise. `core/limits`
//! tries this after 10 seconds of the usual route (docs/conventions.md, "Limits
//! of gamma functions of gamma functions").
//!
//! References: NIST Digital Library of Mathematical Functions, 5.6.1 and
//! 5.9.13, <https://dlmf.nist.gov/5.6>, <https://dlmf.nist.gov/5.9>.

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is_expr, is_integer_class, is_true};
use crate::core::mul::{div, mul, neg};
use crate::core::power::{pow, pow_node};
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::functions::elementary::exponential::{exp, log, log_node};
use crate::functions::elementary::inverse::atan;
use crate::numbers::{numer, rat, Int};

type R = PolyResult<Basic>;
type Found = PolyResult<Option<Basic>>;

/// An enclosure `(lo, hi)`: `lo(x) <= f(x) <= hi(x)` for `x` large enough
/// (`Enclosure`).
type Enclosure = (Basic, Basic);

fn rational(p: i64, q: i64) -> Basic {
    Basic::from_rational(rat(p, q))
}

/// `1/(k*u**n)`.
fn reciprocal(k: i64, u: &Basic, n: i64) -> R {
    div(&Basic::one(), &mul(&[Basic::int(k), pow(u, &Basic::int(n))?])?)
}

/// `s*e` for a sign `s`.
fn signed(s: i32, e: &Basic) -> R {
    mul(&[Basic::int(i64::from(s)), e.clone()])
}

fn free_of(e: &Basic, x: &Basic) -> bool {
    !e.free_symbols().contains(x)
}

/// `isinstance(e, Log) and len(e.args) == 1`.
fn is_log(e: &Basic) -> bool {
    e.is_function(Function::Log) && e.args().len() == 1
}

/// Whether an integer is even (`e.p % 2 == 0`).
fn is_even(e: &Basic) -> bool {
    e.as_rational()
        .is_some_and(|value| (numer(value) % Int::from(2)) == Int::ZERO)
}

/// The value, `None` for the errors which say that it is not found (`except
/// (NotImplementedError, ValueError, TypeError, PoleError)`); a part of the port
/// which is missing is none of them.
fn found_or_none(result: R) -> Found {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(NOT_PORTED_PREFIX) => Ok(None),
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `(u - 1/2)*log(u) - u + log(2*pi)/2` for a `u` which goes to `+oo`
/// (`_stirling`).
fn stirling(u: &Basic, x: &Basic) -> R {
    add(&[
        mul(&[sub(u, &Basic::half())?, log_of(u, x)?])?,
        neg(u)?,
        mul(&[log(&mul(&[Basic::int(2), Basic::pi()])?)?, Basic::half()])?,
    ])
}

/// `log(u)` of a `u` positive for `x` large enough, split where the signs of the
/// parts are known ([`logarithm`]): `log(sqrt(2*pi)*exp(S))` is `log(2*pi)/2 +
/// S`, on which Gruntz's algorithm is much faster (`_log_of`).
fn log_of(u: &Basic, x: &Basic) -> R {
    match logarithm(u, x)? {
        Some(split) => Ok(split),
        None => log(u),
    }
}

/// The argument `u` of `gamma(u)`, `loggamma(u)`, `polygamma(0, u)`,
/// `digamma(u)` or `harmonic(u)`; `None` for another expression
/// (`_family_argument`).
fn family_argument(e: &Basic) -> Option<Basic> {
    let args: &[Basic] = e.args();
    let u: &Basic = match e.head() {
        Head::Function(Function::Gamma | Function::LogGamma | Function::DiGamma) => &args[0],
        Head::Function(Function::Harmonic) if args.len() == 1 => &args[0],
        Head::Function(Function::PolyGamma) if args[0] == Basic::zero() => &args[1],
        _ => return None,
    };
    is_expr(u).then(|| u.clone())
}

/// Whether `e` has a gamma function (of the kinds above) of an argument which has
/// another one of the variable `x` (`nested_gamma_functions`).
pub fn nested_gamma_functions(e: &Basic, x: &Basic) -> bool {
    fn depth(node: &Basic, x: &Basic) -> usize {
        if free_of(node, x) {
            return 0;
        }
        let inner: usize = node
            .args()
            .iter()
            .filter(|a| is_expr(a))
            .map(|a| depth(a, x))
            .max()
            .unwrap_or(0);
        inner + usize::from(family_argument(node).is_some())
    }
    depth(e, x) >= 2
}

/// The limit of `e` at `oo` by [`crate::core::limits::limit`], `None` when it is
/// not found (`_full_limit`).
fn full_limit(e: &Basic, x: &Basic) -> Found {
    let found: Option<Basic> = found_or_none(crate::core::limits::limit(e, x, &Basic::oo(), "+"))?;
    Ok(found.filter(|found| !found.has(x) && !found.preorder().iter().any(|n| matches!(n.head(), Head::Limit))))
}

/// 1 for `oo`, -1 for `-oo`, 0 for another value (`_infinite_sign`).
fn infinite_sign(v: &Basic) -> i32 {
    match v.head() {
        Head::Infinity => 1,
        Head::NegativeInfinity => -1,
        _ => 0,
    }
}

/// The sign of a real limit value (`oo` and `-oo` too); `None` when it is not
/// known or the value is not real (`_sign_of_value`).
fn sign_of_value(v: &Basic) -> Option<i32> {
    if is_true(v, Predicate::extended_positive) {
        return Some(1);
    }
    if is_true(v, Predicate::extended_negative) {
        return Some(-1);
    }
    is_true(v, Predicate::zero).then_some(0)
}

/// How many quotients (for `oo - oo`) and sums of logarithms (for `0*oo`)
/// [`limit_by_parts`] takes inside one another before it asks
/// [`crate::core::limits::limit`] (with more, the iterated logarithms of the
/// quotients of the quotients took minutes) (`_TRICKS`).
const TRICKS: usize = 2;

thread_local! {
    /// The limits found by [`limit_by_parts`] in the enclosure being examined
    /// (cleared by [`enclosed_limit`]) (`_FOUND`).
    static FOUND: RefCell<HashMap<(Basic, Basic), Option<Basic>>> = RefCell::new(HashMap::new());
}

/// Clears [`FOUND`] now and when dropped, by an error or an unwinding time limit
/// too (the `try ... finally` of `enclosed_limit`).
struct Cleared;

impl Cleared {
    fn enter() -> Cleared {
        FOUND.with(|found| found.borrow_mut().clear());
        Cleared
    }
}

impl Drop for Cleared {
    fn drop(&mut self) {
        FOUND.with(|found| found.borrow_mut().clear());
    }
}

/// The most calls of [`limit_by_parts`] and [`logarithm`] inside one another: the sign of a part is
/// asked for by its limit again, without end for some expressions in a variable not
/// known to be real (`x*exp(-x)`, where the Python's stack ends with a
/// `RecursionError`); here the stack would overflow.
const MAX_NESTED: usize = 60;

thread_local! {
    static NESTED: Cell<usize> = const { Cell::new(0) };
}

/// One more call of [`limit_by_parts`], until it is dropped.
struct Nested;

impl Nested {
    fn enter() -> PolyResult<Nested> {
        if NESTED.with(Cell::get) >= MAX_NESTED {
            return Err(PolyError::Recursion("maximum recursion depth exceeded".to_string()));
        }
        NESTED.with(|n| n.set(n.get() + 1));
        Ok(Nested)
    }
}

impl Drop for Nested {
    fn drop(&mut self) {
        NESTED.with(|n| n.set(n.get() - 1));
    }
}

/// The limit of `e` at `oo` from the limits of its parts where they combine
/// without an indeterminate form (sums without `oo - oo`, products without
/// `0*oo`, `exp`, `log` and `atan` of a limit, powers with a constant exponent),
/// by [`crate::core::limits::limit`] for the other nodes; `None` when it is not
/// found. `oo - oo` is decided by the limit of the quotient of the two infinite
/// parts (`P + N` is `-oo` where `-N/P` tends to `oo`), `0*oo` of factors of
/// known signs by the limit of the sum of their logarithms; `limit` takes what is
/// left. The bounds of the enclosures are nested logarithms of sums, on which
/// Gruntz's algorithm took minutes: `log(L) - 1/(2*L)` with `L` Stirling's form of
/// Stirling's form of `x`, whose limit is that of `log(L)` (`limit_by_parts`).
pub fn limit_by_parts(e: &Basic, x: &Basic, depth: usize) -> Found {
    if free_of(e, x) {
        let known: bool = sign_of_value(e).is_some() || is_true(e, Predicate::extended_real);
        return Ok(known.then(|| e.clone()));
    }
    let key: (Basic, Basic) = (e.clone(), x.clone());
    if let Some(found) = FOUND.with(|found| found.borrow().get(&key).cloned()) {
        return Ok(found);
    }
    let _nested: Nested = Nested::enter()?;
    let mut found: Option<Basic> = by_parts(e, x, depth)?;
    if found.is_none() {
        found = full_limit(e, x)?;
    }
    FOUND.with(|kept| kept.borrow_mut().insert(key, found.clone()));
    Ok(found)
}

/// [`limit_by_parts`] at the top of `e`: `None` for a node it does not decide
/// (`_by_parts`).
fn by_parts(e: &Basic, x: &Basic, depth: usize) -> Found {
    if e.is_add() {
        return sum_by_parts(e.args(), x, depth);
    }
    if e.is_mul() {
        return product_by_parts(e.args(), x, depth);
    }
    if e.is_function(Function::Exp) {
        let Some(v) = limit_by_parts(&e.args()[0], x, depth)? else {
            return Ok(None);
        };
        return match infinite_sign(&v) {
            1 => Ok(Some(Basic::oo())),
            -1 => Ok(Some(Basic::zero())),
            _ if is_true(&v, Predicate::extended_real) => exp(&v).map(Some),
            _ => Ok(None),
        };
    }
    if e.is_function(Function::Atan) {
        let Some(v) = limit_by_parts(&e.args()[0], x, depth)? else {
            return Ok(None);
        };
        if is_true(&v, Predicate::extended_real) || infinite_sign(&v) != 0 {
            return atan(&v).map(Some);
        }
        return Ok(None);
    }
    if is_log(e) {
        let Some(v) = limit_by_parts(&e.args()[0], x, depth)? else {
            return Ok(None);
        };
        if infinite_sign(&v) == 1 {
            return Ok(Some(Basic::oo()));
        }
        if is_true(&v, Predicate::zero) && eventual_sign(&e.args()[0], x)? == Some(1) {
            return Ok(Some(Basic::negative_oo()));
        }
        if is_true(&v, Predicate::extended_positive) && is_true(&v, Predicate::finite) {
            return log(&v).map(Some);
        }
        return Ok(None);
    }
    if e.is_pow() {
        let (base, exponent): (&Basic, &Basic) = (&e.args()[0], &e.args()[1]);
        if !free_of(exponent, x) || !is_true(exponent, Predicate::extended_real) {
            return Ok(None);
        }
        let Some(v) = limit_by_parts(base, x, depth)? else {
            return Ok(None);
        };
        if infinite_sign(&v) == 1 {
            return Ok(if is_true(exponent, Predicate::extended_positive) {
                Some(Basic::oo())
            } else if is_true(exponent, Predicate::extended_negative) {
                Some(Basic::zero())
            } else {
                None
            });
        }
        if is_true(&v, Predicate::finite)
            && (is_true(&v, Predicate::extended_positive)
                || (is_integer_class(exponent) && is_true(&v, Predicate::extended_nonzero)))
        {
            return Ok(Some(pow_node(v, exponent.clone())));
        }
    }
    Ok(None)
}

/// The limits of `parts`, `None` when one of them is not found.
fn limits_of(parts: &[Basic], x: &Basic, depth: usize) -> PolyResult<Option<Vec<Basic>>> {
    // (each is asked for, as in the Python: the limits found are kept)
    let values: Vec<Option<Basic>> = parts
        .iter()
        .map(|a| limit_by_parts(a, x, depth))
        .collect::<PolyResult<_>>()?;
    Ok(values.into_iter().collect())
}

/// The limit of a sum of `terms` (`_sum_by_parts`).
fn sum_by_parts(terms: &[Basic], x: &Basic, depth: usize) -> Found {
    let Some(known) = limits_of(terms, x, depth)? else {
        return Ok(None);
    };
    if known
        .iter()
        .any(|v| !is_true(v, Predicate::extended_real) && infinite_sign(v) == 0)
    {
        return Ok(None);
    }
    let above: bool = known.iter().any(|v| infinite_sign(v) == 1);
    let below: bool = known.iter().any(|v| infinite_sign(v) == -1);
    if above && below {
        // oo - oo: P + N by the limit of -N/P, plus the finite terms
        let part = |side: i32| -> R {
            let of_side: Vec<Basic> = terms
                .iter()
                .zip(&known)
                .filter(|(_, v)| infinite_sign(v) == side)
                .map(|(a, _)| a.clone())
                .collect();
            add(&of_side)
        };
        let (positive, negative): (Basic, Basic) = (part(1)?, part(-1)?);
        let ratio: Option<Basic> = if depth < TRICKS {
            product_by_parts(
                &[neg(&negative)?, pow_node(positive.clone(), Basic::negative_one())],
                x,
                depth + 1,
            )?
        } else {
            None
        };
        let decided: Option<Basic> =
            ratio.filter(|ratio| *ratio != Basic::one() && is_true(ratio, Predicate::extended_nonnegative));
        let Some(ratio) = decided else {
            let Some(found) = full_limit(&add(&[positive, negative])?, x)? else {
                return Ok(None);
            };
            let mut all: Vec<Basic> = vec![found];
            all.extend(known.into_iter().filter(|v| infinite_sign(v) == 0));
            return add(&all).map(Some);
        };
        let positive_wins: bool = is_true(&ratio, Predicate::zero)
            || (is_true(&ratio, Predicate::finite)
                && is_true(&sub(&ratio, &Basic::one())?, Predicate::extended_negative));
        return Ok(Some(if positive_wins {
            Basic::oo()
        } else {
            Basic::negative_oo()
        }));
    }
    if above {
        return Ok(Some(Basic::oo()));
    }
    if below {
        return Ok(Some(Basic::negative_oo()));
    }
    add(&known).map(Some)
}

/// The limit of a product of `factors` (`_product_by_parts`).
fn product_by_parts(factors: &[Basic], x: &Basic, depth: usize) -> Found {
    let Some(known) = limits_of(factors, x, depth)? else {
        return Ok(None);
    };
    if known.iter().all(|v| infinite_sign(v) == 0) {
        if known.iter().all(|v| is_true(v, Predicate::extended_real)) {
            return mul(&known).map(Some);
        }
        return Ok(None);
    }
    let signs: Option<Vec<i32>> = known.iter().map(sign_of_value).collect();
    let Some(signs) = signs else { return Ok(None) };
    if !signs.contains(&0) {
        return Ok(Some(if signs.iter().product::<i32>() == 1 {
            Basic::oo()
        } else {
            Basic::negative_oo()
        }));
    }
    // 0*oo: the factors which go to 0 or an infinity, of known signs, by the sum of the logarithms of their
    // moduli; the others are constants in the limit
    let moves = |v: &Basic| infinite_sign(v) != 0 || is_true(v, Predicate::zero);
    let moving: Vec<(&Basic, &Basic)> = factors.iter().zip(&known).filter(|(_, v)| moves(v)).collect();
    let rest: Vec<Basic> = known.iter().filter(|v| !moves(v)).cloned().collect();
    let with_rest = |value: Basic| -> Found {
        let mut all: Vec<Basic> = vec![value];
        all.extend(rest.iter().cloned());
        limit_by_parts(&mul(&all)?, x, 0)
    };
    let (sums, others): (Vec<&Basic>, Vec<&Basic>) = moving.iter().map(|(a, _)| *a).partition(|a| a.is_add());
    if let [sum] = sums.as_slice() {
        // a sum times the others, distributed: (2*x - exp(F))/x is 2 - exp(F)/x, where the quotient of the
        // logarithm of the sum by log(x) took half a minute
        let terms: Vec<Basic> = sum
            .args()
            .iter()
            .map(|term| {
                let mut product: Vec<Basic> = vec![term.clone()];
                product.extend(others.iter().map(|a| (*a).clone()));
                mul(&product)
            })
            .collect::<PolyResult<_>>()?;
        if let Some(distributed) = sum_by_parts(&terms, x, depth)? {
            return with_rest(distributed);
        }
    }
    let mut sign: i32 = 1;
    let mut logarithms: Vec<Basic> = Vec::new();
    for (a, v) in &moving {
        let s: i32 = match infinite_sign(v) {
            0 => match eventual_sign(a, x)? {
                Some(s) if s != 0 => s,
                _ => return Ok(None),
            },
            s => s,
        };
        sign *= s;
        let Some(found) = logarithm(&signed(s, a)?, x)? else {
            return Ok(None);
        };
        logarithms.push(found);
    }
    let total: Option<Basic> = if depth < TRICKS {
        sum_by_parts(&logarithms, x, depth + 1)?
    } else {
        None
    };
    let Some(total) = total else {
        let product: Vec<Basic> = moving.iter().map(|(a, _)| (*a).clone()).collect();
        return match full_limit(&mul(&product)?, x)? {
            None => Ok(None),
            Some(found) => with_rest(found),
        };
    };
    with_rest(match infinite_sign(&total) {
        1 => signed(sign, &Basic::oo())?,
        -1 => Basic::zero(),
        _ => signed(sign, &exp(&total)?)?,
    })
}

/// `log(a)` of an `a` positive for `x` large enough, written as a sum where the
/// signs of the parts are known: `log(1/P)` is `-log(P)` for `P > 0` (its limit by
/// parts was not found: `log` of a limit 0), `log(exp(u))` is `u`; `None` for a
/// part whose sign is not found (`_logarithm`).
fn logarithm(a: &Basic, x: &Basic) -> Found {
    // (the product of -1 and a factor found negative is asked for again, without end, as in the Python)
    let _nested: Nested = Nested::enter()?;
    if a.is_function(Function::Exp) && real_for_large(&a.args()[0], x)? {
        return Ok(Some(a.args()[0].clone()));
    }
    if a.is_pow() {
        let (base, exponent): (&Basic, &Basic) = (&a.args()[0], &a.args()[1]);
        if is_true(exponent, Predicate::extended_real) && free_of(exponent, x) {
            if eventual_sign(base, x)? == Some(1) {
                return match logarithm(base, x)? {
                    None => Ok(None),
                    Some(inner) => mul(&[exponent.clone(), inner]).map(Some),
                };
            }
            return log(a).map(Some);
        }
    }
    if a.is_mul() {
        let mut parts: Vec<Basic> = Vec::new();
        let mut sign: i32 = 1;
        for f in a.args() {
            let Some(s) = eventual_sign(f, x)? else {
                return log(a).map(Some);
            };
            sign *= s;
            let positive: Basic = signed(s, f)?;
            let inner: Option<Basic> = if free_of(f, x) {
                Some(log(&positive)?)
            } else {
                logarithm(&positive, x)?
            };
            let Some(inner) = inner else { return Ok(None) };
            parts.push(inner);
        }
        return if sign == 1 { add(&parts).map(Some) } else { Ok(None) };
    }
    log(a).map(Some)
}

/// 1 or -1 when `e` is positive or negative for `x` large enough (by its limit, or
/// by the sign of Gruntz's algorithm when that is 0); `None` when this is not
/// found (`_eventual_sign`).
fn eventual_sign(e: &Basic, x: &Basic) -> PolyResult<Option<i32>> {
    let known = |v: &Basic| -> Option<i32> {
        if is_true(v, Predicate::extended_positive) {
            return Some(1);
        }
        is_true(v, Predicate::extended_negative).then_some(-1)
    };
    if free_of(e, x) {
        return Ok(known(e));
    }
    // by the form first: the sign of Gruntz's algorithm for an exponential of an exponent whose facts do not say
    // that it is real took a minute
    if e.is_function(Function::Exp) && real_for_large(&e.args()[0], x)? {
        return Ok(Some(1));
    }
    if e.is_mul() {
        let mut product: Option<i32> = Some(1);
        for factor in e.args() {
            let s: Option<i32> = eventual_sign(factor, x)?;
            product = product.zip(s).map(|(p, s)| p * s);
            if product.is_none() {
                break;
            }
        }
        if product.is_some() {
            return Ok(product);
        }
    }
    if e.is_pow() {
        let (base, exponent): (&Basic, &Basic) = (&e.args()[0], &e.args()[1]);
        if free_of(exponent, x) && is_true(exponent, Predicate::extended_real) {
            let s: Option<i32> = eventual_sign(base, x)?;
            if s == Some(1) {
                return Ok(Some(1));
            }
            if s == Some(-1) && is_integer_class(exponent) {
                return Ok(Some(if is_even(exponent) { 1 } else { -1 }));
            }
        }
    }
    let Some(found) = limit_by_parts(e, x, 0)? else {
        return Ok(None);
    };
    if let Some(sign) = known(&found) {
        return Ok(Some(sign));
    }
    if is_true(&found, Predicate::zero) {
        let Some(direction) = found_or_none(crate::core::limits::gsign(e, x))? else {
            return Ok(None);
        };
        if direction == Basic::one() {
            return Ok(Some(1));
        }
        if direction == Basic::negative_one() {
            return Ok(Some(-1));
        }
    }
    Ok(None)
}

/// Whether `e` tends to `+oo` (`_tends_to_infinity`).
fn tends_to_infinity(e: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(limit_by_parts(e, x, 0)?.is_some_and(|found| matches!(found.head(), Head::Infinity)))
}

/// Whether `e` has a gamma function of the kinds above with `x`
/// (`_has_family`).
fn has_family(e: &Basic, x: &Basic) -> bool {
    !free_of(e, x) && (family_argument(e).is_some() || e.args().iter().filter(|a| is_expr(a)).any(|a| has_family(a, x)))
}

/// Whether `e` is known to be real for `x` large enough (`1/log(x)**2`, whose facts
/// leave it open for `x = 1`) (`_real_for_large`).
fn real_for_large(e: &Basic, x: &Basic) -> PolyResult<bool> {
    if is_true(e, Predicate::extended_real) {
        return Ok(true);
    }
    if e.is_add() || e.is_mul() {
        for a in e.args() {
            if !real_for_large(a, x)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_function(Function::Exp) {
        return real_for_large(&e.args()[0], x);
    }
    if is_log(e) {
        let argument: &Basic = &e.args()[0];
        return Ok(real_for_large(argument, x)? && eventual_sign(argument, x)? == Some(1));
    }
    if e.is_pow() {
        let (base, exponent): (&Basic, &Basic) = (&e.args()[0], &e.args()[1]);
        if !real_for_large(base, x)? || !real_for_large(exponent, x)? {
            return Ok(false);
        }
        return Ok(is_integer_class(exponent) || eventual_sign(base, x)? == Some(1));
    }
    Ok(false)
}

/// The enclosure of `u` when its lower bound goes to `+oo`, `None` otherwise.
fn enclosure_to_infinity(u: &Basic, x: &Basic) -> PolyResult<Option<Enclosure>> {
    let Some((lo, hi)) = enclosure(u, x)? else {
        return Ok(None);
    };
    Ok(tends_to_infinity(&lo, x)?.then_some((lo, hi)))
}

/// Both bounds of an enclosure by an increasing function.
fn mapped(inner: Option<Enclosure>, f: impl Fn(&Basic) -> R) -> PolyResult<Option<Enclosure>> {
    match inner {
        None => Ok(None),
        Some((lo, hi)) => Ok(Some((f(&lo)?, f(&hi)?))),
    }
}

/// Elementary bounds of `e` for `x` large enough; `None` where they are not found
/// (`_enclosure`).
fn enclosure(e: &Basic, x: &Basic) -> PolyResult<Option<Enclosure>> {
    if !has_family(e, x) {
        // (a real subexpression without them is its own bound: sin(x) too)
        return Ok(real_for_large(e, x)?.then(|| (e.clone(), e.clone())));
    }
    if let Some(u) = family_argument(e) {
        let Some((lo, hi)) = enclosure_to_infinity(&u, x)? else {
            return Ok(None);
        };
        let above = |hi: &Basic| -> R { add(&[stirling(hi, x)?, reciprocal(12, hi, 1)?]) };
        if e.is_function(Function::Gamma) {
            return Ok(Some((exp(&stirling(&lo, x)?)?, exp(&above(&hi)?)?)));
        }
        if e.is_function(Function::LogGamma) {
            return Ok(Some((stirling(&lo, x)?, above(&hi)?)));
        }
        let harmonic: bool = e.is_function(Function::Harmonic);
        let (lo, hi): (Basic, Basic) = if harmonic {
            (add(&[lo, Basic::one()])?, add(&[hi, Basic::one()])?)
        } else {
            (lo, hi)
        };
        let lower: Basic = add(&[
            log_of(&lo, x)?,
            neg(&reciprocal(2, &lo, 1)?)?,
            neg(&reciprocal(12, &lo, 2)?)?,
        ])?;
        let upper: Basic = sub(&log_of(&hi, x)?, &reciprocal(2, &hi, 1)?)?;
        if harmonic {
            return Ok(Some((
                add(&[lower, Basic::euler_gamma()])?,
                add(&[upper, Basic::euler_gamma()])?,
            )));
        }
        return Ok(Some((lower, upper)));
    }
    if e.is_add() {
        let parts: Vec<Option<Enclosure>> = e.args().iter().map(|a| enclosure(a, x)).collect::<PolyResult<_>>()?;
        let Some(parts) = parts.into_iter().collect::<Option<Vec<Enclosure>>>() else {
            return Ok(None);
        };
        let (lows, highs): (Vec<Basic>, Vec<Basic>) = parts.into_iter().unzip();
        return Ok(Some((add(&lows)?, add(&highs)?)));
    }
    if e.is_mul() {
        return product_enclosure(e.args(), x);
    }
    if e.is_function(Function::Exp) {
        let argument: &Basic = &e.args()[0];
        if argument.is_function(Function::DiGamma) || argument.is_function(Function::PolyGamma) {
            if let Some(u) = family_argument(argument) {
                // exp(psi(u)) between u - 1/2 - 1/(12*u) and u - 1/2 + 1/(4*u), by 1 + y <= exp(y) <= 1 + y + y**2
                // for |y| <= 1 (y = -1/(2*u) - 1/(12*u**2) and -1/(2*u)), rather than u*exp(-1/(2*u)), whose
                // exponential of a small term took minutes in the limits of the bounds above it
                let Some((lo, hi)) = enclosure_to_infinity(&u, x)? else {
                    return Ok(None);
                };
                let half_below: Basic = rational(-1, 2);
                let below: Basic = neg(&reciprocal(12, &lo, 1)?)?;
                let above: Basic = reciprocal(4, &hi, 1)?;
                return Ok(Some((
                    add(&[lo, half_below.clone(), below])?,
                    add(&[hi, half_below, above])?,
                )));
            }
        }
        return mapped(enclosure(argument, x)?, exp);
    }
    if e.is_function(Function::Atan) {
        return mapped(enclosure(&e.args()[0], x)?, atan);
    }
    if is_log(e) {
        let argument: &Basic = &e.args()[0];
        if argument.is_function(Function::Gamma) {
            // (log(gamma(u)) is loggamma(u) for u > 0)
            let same: Basic = Basic::new(Head::Function(Function::LogGamma), vec![argument.args()[0].clone()]);
            return enclosure(&same, x);
        }
        let Some((lo, hi)) = enclosure(argument, x)? else {
            return Ok(None);
        };
        if eventual_sign(&lo, x)? != Some(1) {
            return Ok(None);
        }
        return Ok(Some((log_of(&lo, x)?, log_of(&hi, x)?)));
    }
    if e.is_pow() {
        let (base, exponent): (&Basic, &Basic) = (&e.args()[0], &e.args()[1]);
        if free_of(exponent, x) {
            return power_enclosure(base, exponent, x);
        }
        // exp(exponent*log(base)), the nodes unevaluated (exp(y*log(b)) is b**y again)
        let Some((lo, _)) = enclosure(base, x)? else {
            return Ok(None);
        };
        if eventual_sign(&lo, x)? != Some(1) {
            return Ok(None);
        }
        return mapped(product_enclosure(&[exponent.clone(), log_node(base.clone())], x)?, exp);
    }
    Ok(None)
}

/// Bounds of `base**exponent` for a real constant exponent
/// (`_power_enclosure`).
fn power_enclosure(base: &Basic, exponent: &Basic, x: &Basic) -> PolyResult<Option<Enclosure>> {
    let Some((lo, hi)) = enclosure(base, x)? else {
        return Ok(None);
    };
    if !is_true(exponent, Predicate::extended_real) {
        return Ok(None);
    }
    if eventual_sign(&lo, x)? == Some(1) {
        let low: Basic = pow_node(lo, exponent.clone());
        let high: Basic = pow_node(hi, exponent.clone());
        return Ok(if is_true(exponent, Predicate::extended_positive) {
            Some((low, high))
        } else if is_true(exponent, Predicate::extended_negative) {
            Some((high, low))
        } else {
            None
        });
    }
    if is_integer_class(exponent) && eventual_sign(&hi, x)? == Some(-1) {
        // a negative base: (-1)**k times the power of its opposite
        let Some((low, high)) = power_enclosure(&neg(base)?, exponent, x)? else {
            return Ok(None);
        };
        return Ok(Some(if is_even(exponent) {
            (low, high)
        } else {
            (neg(&high)?, neg(&low)?)
        }));
    }
    Ok(None)
}

/// Bounds of a product: each factor of one sign for `x` large enough
/// (`_product_enclosure`).
fn product_enclosure(factors: &[Basic], x: &Basic) -> PolyResult<Option<Enclosure>> {
    let mut sign: i32 = 1;
    let mut lows: Vec<Basic> = Vec::new();
    let mut highs: Vec<Basic> = Vec::new();
    for factor in factors {
        let Some((lo, hi)) = enclosure(factor, x)? else {
            return Ok(None);
        };
        if lo == hi {
            let Some(s) = eventual_sign(&lo, x)? else {
                return Ok(None);
            };
            sign *= s;
            let positive: Basic = signed(s, &lo)?;
            lows.push(positive.clone());
            highs.push(positive);
            continue;
        }
        if eventual_sign(&lo, x)? == Some(1) {
            lows.push(lo);
            highs.push(hi);
        } else if eventual_sign(&hi, x)? == Some(-1) {
            sign = -sign;
            lows.push(neg(&hi)?);
            highs.push(neg(&lo)?);
        } else {
            return Ok(None);
        }
    }
    let (low, high): (Basic, Basic) = (mul(&lows)?, mul(&highs)?);
    Ok(Some(if sign == 1 {
        (low, high)
    } else {
        (neg(&high)?, neg(&low)?)
    }))
}

/// The limit of `e` as the real variable `x` goes to `x0 = oo` or `-oo`, by the
/// enclosure of its gamma functions, logarithms of gamma functions, digamma
/// functions and harmonic numbers of arguments which go to `+oo` between
/// elementary bounds (module documentation); `None` when there is none, when the
/// bounds are not found or when their limits differ (`enclosed_limit`).
pub fn enclosed_limit(e: &Basic, x: &Basic, x0: &Basic) -> Found {
    if infinite_sign(x0) == 0 || !has_family(e, x) {
        return Ok(None);
    }
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
    let moved: Basic = crate::core::subs::subs(e, x, &signed(infinite_sign(x0), &t)?)?;
    let _cleared: Cleared = Cleared::enter();
    squeezed(&moved, &t)
}

/// [`enclosed_limit`] of `moved` at `t = oo` (`_squeezed`).
fn squeezed(moved: &Basic, t: &Basic) -> Found {
    let Some((lo, hi)) = enclosure(moved, t)? else {
        return Ok(None);
    };
    let Some(upper) = limit_by_parts(&hi, t, 0)? else {
        return Ok(None);
    };
    if infinite_sign(&upper) == -1 {
        return Ok(Some(upper)); // (below a bound which goes to -oo)
    }
    let Some(lower) = limit_by_parts(&lo, t, 0)? else {
        return Ok(None);
    };
    if infinite_sign(&lower) == 1
        || lower == upper
        || crate::core::function::expand_default(&sub(&lower, &upper)?)? == Basic::zero()
    {
        return Ok(Some(lower));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functions::special::gamma_functions::gamma;

    #[test]
    fn nested_families() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let inner: Basic = log(&gamma(&x).unwrap()).unwrap();
        assert!(nested_gamma_functions(&gamma(&inner).unwrap(), &x));
        assert!(!nested_gamma_functions(&inner, &x));
    }

    #[test]
    fn signs_and_parity() {
        assert_eq!(infinite_sign(&Basic::negative_oo()), -1);
        assert_eq!(sign_of_value(&Basic::zero()), Some(0));
        assert!(is_even(&Basic::int(-4)) && !is_even(&Basic::int(-3)));
    }
}
