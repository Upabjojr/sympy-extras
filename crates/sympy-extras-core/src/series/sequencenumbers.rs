//! Port of `sympy_extras/series/sequencenumbers.py`: combinatorial numbers in
//! limits of sequences, exact forms in the functions whose limits the
//! algorithm of Gruntz finds, and asymptotic equivalents, for
//! [`limit_seq`](crate::series::limitseq::limit_seq).
//!
//! Exact forms ([`exact_number_forms`]), valid wherever the number stands:
//!
//! * `lucas(m) = GoldenRatio**m + (-GoldenRatio)**(-m)` (Binet's formula);
//! * `genocchi(m) = 2*(1 - 2**m)*bernoulli(m)`;
//! * `bernoulli(m) = (-1)**(m/2 + 1)*2*m!*zeta(m)/(2*pi)**m` for an even `m`
//!   (Euler's formula for `zeta(m)`, \[DLMF\] 24.7.1 and 25.6.2; `zeta(m)`
//!   tends to 1). An odd index above 1 gives 0, and an index of either parity
//!   is split into its classes modulo 2 ([`crate::series::sequenceclasses`]).
//!
//! Asymptotic equivalents ([`number_equivalents`]), `a_m/A_m -> 1`, which
//! replace a number only where it is a factor of a product, or the base of a
//! power whose exponent has a finite limit (then the quotient of the two
//! expressions tends to 1; in a sum the equivalents are not enough):
//!
//! * `euler(m) ~ (-1)**(m/2)*2**(m + 2)*m!/pi**(m + 1)` for an even `m` (`E_m
//!   = (-1)**(m/2)*2**(m + 2)*m!*beta(m + 1)/pi**(m + 1)` with Dirichlet's
//!   beta function, which tends to 1, \[DLMF\] 24.7.3 and 25.15.3);
//! * `andre(m) ~ 2*(2/pi)**(m + 1)*m!` (the up/down numbers, the coefficients
//!   of `sec + tan` \[FS\] IV.6.1);
//! * `bell(m) ~ m!*exp(m/W(m) - 1)/(W(m)**m*sqrt(2*pi*m*(1 + W(m))))` with
//!   Lambert's function `W` (the saddle point of `exp(exp(z) - 1)/z**(m + 1)`
//!   at `z*exp(z) = m`, \[MW\], \[FS\] VIII.3);
//! * `tribonacci(m) ~ alpha**(m + 2)/(alpha**2 + 2*alpha + 3)` with the
//!   tribonacci constant `alpha` (the pole of `x/(1 - x - x**2 - x**3)`
//!   nearest to 0 is `1/alpha`, simple, and the other two are farther);
//! * `partition(m) ~ exp(pi*sqrt(2*m/3))/(4*sqrt(3)*m)` (Hardy and Ramanujan,
//!   \[DLMF\] 27.14.6).
//!
//! Bell numbers whose indices differ by integers are written with one of them
//! first, `bell(m + j) ~ bell(m)*(m/W(m))**j`: with `A(m)` the equivalent
//! above, the derivative of `log(A(m)) - log(m!)` is `-log(W(m)) + O(1/m)`, so
//! that `A(m + 1)/A(m) ~ (m + 1)/W(m) ~ exp(W(m))`. The quotient `bell(n +
//! 1)/bell(n)` is then `n/W(n)`, whose limit is found at once, where the
//! quotient of the two equivalents took the algorithm of Gruntz 50 s to give
//! up (known bugs, batch 31).
//!
//! References:
//!
//! - \[DLMF\] NIST Digital Library of Mathematical Functions, 24.7, 25.6,
//!   25.15, 27.14.
//! - \[FS\] P. Flajolet, R. Sedgewick, Analytic Combinatorics, Cambridge
//!   University Press, 2009.
//! - \[MW\] L. Moser, M. Wyman, An asymptotic formula for the Bell numbers,
//!   Trans. Roy. Soc. Canada 49 (1955), 49-54.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::functions::combinatorial::factorials::factorial;
use crate::functions::elementary::exponential::{exp, lambertw};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(k: i64) -> Basic {
    Basic::int(k)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sqrt(a: &Basic) -> R {
    pow(a, &Basic::half())
}

/// The nodes of a function in `e` (`e.atoms(...)`).
fn nodes_of(e: &Basic, f: Function) -> Vec<Basic> {
    e.atoms(Some(&|node: &Basic| node.is_function(f)))
}

fn replaced(e: &Basic, rules: &HashMap<Basic, Basic>) -> R {
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, rules)
}

/// The index of a number node of one argument which depends on `n`
/// (`_index`).
fn index(node: &Basic, n: &Basic) -> Option<Basic> {
    if node.args().len() != 1 || !node.args()[0].has(n) {
        return None;
    }
    Some(node.args()[0].clone())
}

/// `_even`.
fn even(m: &Basic) -> PolyResult<bool> {
    Ok(is(&div(m, &int(2))?, Predicate::integer) == Some(true))
}

/// `e` with the Lucas, Genocchi and Bernoulli numbers of `n` in their exact
/// forms (see the module); `e` itself without them (`exact_number_forms`):
/// `bernoulli(2*n)` is `2*(-1)**(n + 1)*factorial(2*n)*zeta(2*n)/(2*pi)**(2*n)`.
pub fn exact_number_forms(e: &Basic, n: &Basic) -> R {
    use crate::functions::combinatorial::numbers::bernoulli;
    use crate::functions::special::zeta_functions::zeta;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in nodes_of(e, Function::Lucas) {
        if let Some(m) = index(&node, n) {
            let golden: Basic = Basic::golden_ratio();
            let conjugate: Basic = pow(&crate::core::mul::neg(&golden)?, &m)?;
            rules.insert(node, add(&[pow(&golden, &m)?, div(&Basic::one(), &conjugate)?])?);
        }
    }
    for node in nodes_of(e, Function::Genocchi) {
        if let Some(m) = index(&node, n) {
            let factor: Basic = sub(&Basic::one(), &pow(&int(2), &m)?)?;
            rules.insert(node, mul(&[mul(&[int(2), factor])?, bernoulli(&m, None)?])?);
        }
    }
    let e: Basic = replaced(e, &rules)?;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in nodes_of(&e, Function::Bernoulli) {
        let Some(m) = index(&node, n) else {
            continue;
        };
        if even(&m)? {
            let exponent: Basic = add(&[div(&m, &int(2))?, Basic::one()])?;
            let numerator: Basic = mul(&[
                pow(&Basic::negative_one(), &exponent)?,
                int(2),
                factorial(&m)?,
                zeta(&m, None)?,
            ])?;
            let power: Basic = pow(&mul(&[int(2), Basic::pi()])?, &m)?;
            rules.insert(node, div(&numerator, &power)?);
        }
    }
    replaced(&e, &rules)
}

/// An asymptotic equivalent of a number node of `n`; `None` for another node
/// (`_equivalent`).
fn equivalent(node: &Basic, n: &Basic) -> OptR {
    let Some(m) = index(node, n) else {
        return Ok(None);
    };
    let Head::Function(f) = node.head() else {
        return Ok(None);
    };
    let pi: Basic = Basic::pi();
    let one: Basic = Basic::one();
    let next: Basic = add(&[m.clone(), one.clone()])?;
    let after: Basic = add(&[m.clone(), int(2)])?;
    Ok(match f {
        Function::Euler => {
            if !even(&m)? {
                return Ok(None);
            }
            let numerator: Basic = mul(&[
                pow(&Basic::negative_one(), &div(&m, &int(2))?)?,
                pow(&int(2), &after)?,
                factorial(&m)?,
            ])?;
            Some(div(&numerator, &pow(&pi, &next)?)?)
        }
        Function::Andre => Some(mul(&[int(2), pow(&div(&int(2), &pi)?, &next)?, factorial(&m)?])?),
        Function::Bell => {
            let w: Basic = lambertw(&m, None)?;
            let numerator: Basic = mul(&[factorial(&m)?, exp(&sub(&div(&m, &w)?, &one)?)?])?;
            let radicand: Basic = mul(&[int(2), pi, m.clone(), add(&[one, w.clone()])?])?;
            Some(div(&numerator, &mul(&[pow(&w, &m)?, sqrt(&radicand)?])?)?)
        }
        Function::Tribonacci => {
            let alpha: Basic = Basic::tribonacci_constant();
            let denominator: Basic = add(&[pow(&alpha, &int(2))?, mul(&[int(2), alpha.clone()])?, int(3)])?;
            Some(div(&pow(&alpha, &after)?, &denominator)?)
        }
        Function::Partition => {
            let root: Basic = sqrt(&div(&mul(&[int(2), m.clone()])?, &int(3))?)?;
            let denominator: Basic = mul(&[int(4), sqrt(&int(3))?, m])?;
            Some(div(&exp(&mul(&[pi, root])?)?, &denominator)?)
        }
        _ => None,
    })
}

/// `e` with the Bell numbers of `n` whose indices differ from the index of
/// another one by a nonzero integer written with that one, `bell(m + j) ->
/// bell(m)*(m/W(m))**j` (an asymptotic equivalent, see the module); `e` itself
/// without such pairs (`_bell_shifts`).
pub fn bell_shifts(e: &Basic, n: &Basic) -> R {
    use crate::functions::combinatorial::numbers::bell;
    let mut first: Vec<Basic> = Vec::new();
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    let mut nodes: Vec<Basic> = nodes_of(e, Function::Bell);
    nodes.sort_by_cached_key(crate::core::sorting::sort_key);
    for node in nodes {
        let Some(m) = index(&node, n) else {
            continue;
        };
        let mut shifted: bool = false;
        for m0 in &first {
            let j: Basic = sub(&m, m0)?;
            if j.is_integer_value() {
                let quotient: Basic = div(m0, &lambertw(m0, None)?)?;
                rules.insert(node.clone(), mul(&[bell(m0, None)?, pow(&quotient, &j)?])?);
                shifted = true;
                break;
            }
        }
        if !shifted {
            first.push(m);
        }
    }
    replaced(e, &rules)
}

/// `_number_kinds`.
fn is_number_kind(node: &Basic) -> bool {
    use Function as F;
    matches!(
        node.head(),
        Head::Function(F::Euler | F::Andre | F::Bell | F::Tribonacci | F::Partition)
    )
}

/// Whether one of the numbers of [`is_number_kind`] in `e` depends on `n`.
fn has_numbers(e: &Basic, n: &Basic) -> bool {
    e.preorder().iter().any(|node| is_number_kind(node) && node.has(n))
}

/// The limit of `e` at infinity, `None` where Python catches an error
/// (`NotImplementedError`, `ValueError`, `TypeError`).
fn limit_or_none(e: &Basic, n: &Basic) -> OptR {
    match crate::core::limits::limit(e, n, &Basic::oo(), "+") {
        Ok(found) => Ok(Some(found)),
        Err(PolyError::Value(_) | PolyError::Type(_)) => Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => Ok(None),
        Err(err) => Err(err),
    }
}

/// `_tends_to_infinity`.
fn tends_to_infinity(m: &Basic, n: &Basic) -> PolyResult<bool> {
    Ok(limit_or_none(m, n)?.is_some_and(|found| matches!(found.head(), Head::Infinity)))
}

/// `_bounded_exponent`.
fn bounded_exponent(x: &Basic, n: &Basic) -> PolyResult<bool> {
    if !x.has(n) {
        return Ok(true);
    }
    Ok(limit_or_none(x, n)?.is_some_and(|found| {
        !found.preorder().iter().any(|p| matches!(p.head(), Head::Limit))
            && crate::core::assumptions::is_number(&found)
            && is(&found, Predicate::finite) == Some(true)
    }))
}

/// `e` with the Euler, Andre, Bell, tribonacci and partition numbers of `n`
/// (an index which tends to infinity) replaced by their asymptotic
/// equivalents (see the module): `e` must be a product of such numbers and
/// their powers with bounded exponents and of other factors without them.
/// `None` when a number stands elsewhere; `e` itself without them
/// (`number_equivalents`): `euler(2*n)/factorial(2*n)` is `(-1)**n*2**(2*n +
/// 2)*pi**(-2*n - 1)`, `tribonacci(n) + 1` has none.
pub fn number_equivalents(e: &Basic, n: &Basic) -> OptR {
    if !has_numbers(e, n) {
        return Ok(Some(e.clone()));
    }
    let shifted: Basic = bell_shifts(e, n)?;
    if shifted == *e {
        return equivalents(e, n);
    }
    // (the shifts only where the numbers are factors: a sum of equivalents is no equivalent of the sum)
    if equivalents(e, n)?.is_none() {
        return Ok(None);
    }
    equivalents(&shifted, n)
}

/// [`number_equivalents`] without the shifts of the Bell numbers
/// (`_equivalents`).
fn equivalents(e: &Basic, n: &Basic) -> OptR {
    if !has_numbers(e, n) {
        return Ok(Some(e.clone()));
    }
    if is_number_kind(e) {
        let Some(m) = index(e, n) else {
            return Ok(None);
        };
        if !tends_to_infinity(&m, n)? {
            return Ok(None);
        }
        return equivalent(e, n);
    }
    if e.is_mul() {
        let mut factors: Vec<Basic> = Vec::new();
        for factor in e.args() {
            let Some(found) = equivalents(factor, n)? else {
                return Ok(None);
            };
            factors.push(found);
        }
        return Ok(Some(mul(&factors)?));
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if has_numbers(exponent, n) || !bounded_exponent(exponent, n)? {
            return Ok(None);
        }
        return Ok(match equivalents(base, n)? {
            None => None,
            Some(base) => Some(pow(&base, exponent)?),
        });
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functions::combinatorial::numbers::{bell, bernoulli, euler};

    fn index_symbol() -> Basic {
        crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0
    }

    #[test]
    fn shifts_of_bell_numbers() {
        let n: Basic = index_symbol();
        let later: Basic = bell(&add(&[n.clone(), int(2)]).unwrap(), None).unwrap();
        let e: Basic = div(&later, &bell(&n, None).unwrap()).unwrap();
        assert_eq!(bell_shifts(&e, &n).unwrap().to_string(), "n**2/LambertW(n)**2");
        // in a sum the equivalents are not enough
        assert_eq!(number_equivalents(&add(&[e, int(1)]).unwrap(), &n).unwrap(), None);
    }

    #[test]
    fn exact_and_asymptotic_forms() {
        let n: Basic = index_symbol();
        let twice: Basic = mul(&[int(2), n.clone()]).unwrap();
        let exact: Basic = exact_number_forms(&bernoulli(&twice, None).unwrap(), &n).unwrap();
        assert_eq!(
            exact.to_string(),
            "2*(-1)**(n + 1)*factorial(2*n)*zeta(2*n)/(2*pi)**(2*n)"
        );
        let quotient: Basic = div(&euler(&twice, None).unwrap(), &factorial(&twice).unwrap()).unwrap();
        assert_eq!(
            number_equivalents(&quotient, &n).unwrap().unwrap().to_string(),
            "(-1)**n*2**(2*n + 2)*pi**(-2*n - 1)"
        );
    }
}
