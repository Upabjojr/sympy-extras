//! Port of `sympy_extras/polys/polyroots.py`: [`roots`], the roots of a
//! univariate polynomial in radicals with their multiplicities. The power
//! of the variable and the content come out, a common scale of the
//! coefficients and an integer basis are removed ([`preprocess_roots`]);
//! the polynomial is factored and each factor solved by the formulas:
//! linear, quadratic, binomial, cyclotomic, Cardano's and Ferrari's (with
//! Euler's resolvent), or after a functional decomposition. The quartic
//! whose resolvent sign is undecided (a `Piecewise` in the Python) is
//! `NotImplemented`. Gaussian coefficients (SymPy's `ZZ_I`) are factored
//! over `QQ(I)` and the factors of degree one to four and the binomials
//! solved (the cubics and quartics by the formulas computed in the number
//! field); other coefficients (SymPy's `EX`: `sqrt(2)`, `pi`, with the
//! generator given) by the formulas of [`ex_roots`], the factorisation over
//! the number field of algebraic coefficients when they fail; when some
//! roots are still missing, `CoercionFailed`.
//!
//! With parameters, Cardano's and Ferrari's formulas are `0/0` on the zeros
//! of the coefficient of degree one of the depressed cubic or quartic (for
//! one branch of their square roots), where the polynomial itself is like
//! any other: [`roots`] keeps SymPy's generic formulas, and [`roots_cases`]
//! gives the roots by cases, with the form of the formulas on those zeros
//! ([`formula_degeneracies`] gives the polynomials of the cases).

// PORTED FROM SYMPY: sympy/polys/polyroots.py (roots, roots_linear, roots_quadratic,
// roots_binomial, roots_cubic, roots_quartic, _roots_quartic_euler, roots_cyclotomic,
// _inv_totient_estimate, preprocess_roots, _integer_basis), sympy/polys/densetools.py
// (dup_decompose), sympy/polys/factortools.py (dup_cyclotomic_p), sympy/core/mul.py
// (expand_2arg), sympy/core/add.py (_unevaluated_Add) (SymPy 1.14), through
// sympy_extras; BSD 3-clause license, see sympy_extras/LICENSE-SymPy.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::core::add::add;
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::expr::{as_coeff_mul, as_independent, is_false, is_true};
use crate::core::function::{expand_with, rebuild_evaluated, xreplace_evaluated, Hints};
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::sorting::ordered;
use crate::core::Dummy;
use crate::error::{arithmetic_error, polys_error, value_error, PolyError, PolyResult, PolysErrorKind};
use crate::numbers::*;
use crate::orderedmap::OrderedMap;

use super::densearith::{dup_div, dup_mul, dup_neg, dup_sub};
use super::densebasic::dup_strip;
use super::densetools::dup_mirror;
use super::domains::algebraicfield::AlgebraicElement;
use super::domains::{IntegerRing, RationalField, SparsePolynomialRing, QQ, ZZ};
use super::factortools::{dup_zz_cyclotomic_poly, dup_zz_factor};
use super::numberfieldpolys::{algebraic_atoms, outside_number_field, NumberField};
use super::polytools::{cancel, decompose_with_gens, factor, Poly, PolyOrExpr};
use super::sqfreetools::dup_sqf_part;

/// The roots with their multiplicities, in insertion order (a dict).
pub type RootsResult = OrderedMap<Basic, usize>;

/// The filter of the roots: `'Z'`, `'Q'`, `'R'`, `'I'` or `'C'`.
pub type RootFilter<'a> = Option<&'a str>;

/// The predicate of the roots: only those for which it holds are kept.
pub type RootPredicate<'a> = Option<&'a dyn Fn(&Basic) -> PolyResult<bool>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn q(n: i64, d: i64) -> Basic {
    if d == 1 {
        return int(n);
    }
    Basic::from_rational(rat(n, d))
}

fn neg(e: &Basic) -> PolyResult<Basic> {
    mul(&[int(-1), e.clone()])
}

fn inverse(e: &Basic) -> PolyResult<Basic> {
    pow(e, &int(-1))
}

fn sqrt(e: &Basic) -> PolyResult<Basic> {
    pow(e, &Basic::half())
}

/// `root(e, n)`: the principal `n`-th root.
fn root(e: &Basic, n: i64) -> PolyResult<Basic> {
    pow(e, &q(1, n))
}

fn is_zero_number(e: &Basic) -> bool {
    matches!(e.head(), Head::Rational { integer_class: true, value } if value.is_zero())
}

/// A coefficient written 0, or a number which is zero without being written
/// so (`r**3 - r - 1` for a root `r` of `y**3 - y - 1`, decided exactly by
/// `EX`): not a leading coefficient for the formulas
/// (`_is_zero_coefficient`).
fn is_zero_coefficient(e: &Basic) -> PolyResult<bool> {
    Ok(is_zero_number(e) || (e.free_symbols().is_empty() && ex_zero(e)?))
}

fn is_integer_one(e: &Basic) -> bool {
    matches!(e.head(), Head::Rational { integer_class: true, value } if *value == Rat::ONE)
}

fn rational(c: &Basic) -> PolyResult<Rat> {
    match c.as_rational() {
        Some(v) => Ok(v.clone()),
        None => Err(polys_error(
            PolysErrorKind::CoercionFailed,
            format!("{} is not rational", c),
        )),
    }
}

/// `expand(e, **hints)` with the defaults of the function `expand`.
fn expand_hints(e: &Basic, hints: Hints) -> PolyResult<Basic> {
    expand_with(e, true, hints)
}

fn expand_complex(e: &Basic) -> PolyResult<Basic> {
    expand_hints(
        e,
        Hints {
            complex: true,
            ..Hints::DEFAULT
        },
    )
}

fn divisors(n: &Int) -> Vec<Int> {
    let mut result: Vec<Int> = vec![Int::ONE];
    for (p, e) in crate::ntheory::factor_::factorint(n, None) {
        let mut next: Vec<Int> = Vec::new();
        for d in &result {
            let mut power: Int = Int::ONE;
            for _ in 0..=e {
                next.push(d * &power);
                power *= &p;
            }
        }
        result = next;
    }
    result.sort();
    result
}

/// SymPy's `dom.is_Numerical`: `ZZ` or `QQ` (a polynomial domain is
/// `Composite`, `EX` is not numerical).
fn numerical(f: &Poly) -> bool {
    f.domain.is_numerical()
}

/// `_unevaluated_Add`: the sums flattened, the numbers summed first, the
/// other terms in the compare order, unevaluated.
fn unevaluated_add(args: &[Basic]) -> PolyResult<Basic> {
    let mut pending: Vec<Basic> = args.to_vec();
    let mut rest: Vec<Basic> = Vec::new();
    let mut number: Basic = Basic::zero();
    while let Some(a) = pending.pop() {
        if a.is_add() {
            pending.extend(a.args().iter().cloned());
        } else if a.is_number_class() {
            number = add(&[number, a])?;
        } else {
            rest.push(a);
        }
    }
    rest.sort_by(|a, b| a.compare_key().cmp(b.compare_key()));
    if !(number.is_number_class() && number.as_rational().is_some_and(|v| v.is_zero())) {
        rest.insert(0, number);
    }
    if rest.len() == 1 {
        return Ok(rest.remove(0));
    }
    Ok(Basic::new(Head::Add, rest))
}

/// `expand_2arg`: a number times a sum distributed, bottom up, the sum
/// unevaluated.
pub(crate) fn expand_2arg(e: &Basic) -> PolyResult<Basic> {
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in e.args() {
        args.push(expand_2arg(a)?);
    }
    let rebuilt: Basic = rebuild_evaluated(e, args)?;
    if rebuilt.is_mul() {
        let (c, r) = as_coeff_mul(&rebuilt);
        if r.is_add() && !is_integer_one(&c) {
            let mut terms: Vec<Basic> = Vec::new();
            for t in r.args() {
                terms.push(mul(&[c.clone(), t.clone()])?);
            }
            return unevaluated_add(&terms);
        }
    }
    Ok(rebuilt)
}

/// The root of a linear polynomial (`roots_linear`).
pub fn roots_linear(f: &Poly) -> PolyResult<Vec<Basic>> {
    let mut r: Basic = mul(&[int(-1), f.nth(&[0])?, inverse(&f.nth(&[1])?)?])?;
    if !numerical(f) {
        r = factor(&r, &[], false, true)?;
    }
    Ok(vec![r])
}

/// `sqrt(d)` with the even powers of the factors taken out (`_sqrt`).
pub(crate) fn sqrt_taken(d: &Basic) -> PolyResult<Basic> {
    let factors: Vec<Basic> = if d.is_mul() { d.args().to_vec() } else { vec![d.clone()] };
    let mut taken: Vec<Basic> = Vec::new();
    let mut other: Vec<Basic> = Vec::new();
    for di in factors {
        if di.is_pow() {
            if let Head::Rational {
                integer_class: true,
                value,
            } = di.args()[1].head()
            {
                let p: Int = numer(value);
                if (&p % Int::from(2u8)).is_zero() {
                    taken.push(pow(&di.args()[0], &Basic::integer(&p / Int::from(2u8)))?);
                    continue;
                }
            }
        }
        other.push(di);
    }
    if !taken.is_empty() {
        return mul(&[mul(&taken)?, sqrt(&mul(&other)?)?]);
    }
    sqrt(d)
}

/// The roots of a quadratic polynomial (`roots_quadratic`).
pub fn roots_quadratic(f: &Poly) -> PolyResult<Vec<Basic>> {
    let coefficients: Vec<Basic> = f.all_coeffs()?;
    quadratic(&coefficients[0], &coefficients[1], &coefficients[2], numerical(f))
}

/// [`roots_quadratic`] of `a x**2 + b x + c` from its coefficients
/// (`numerical`: their domain is `ZZ` or `QQ`), for the coefficients of
/// SymPy's domain `EX`, which `Poly` does not take (`_quadratic`).
fn quadratic(a: &Basic, b: &Basic, c: &Basic, numerical: bool) -> PolyResult<Vec<Basic>> {
    let simplified = |e: Basic| -> PolyResult<Basic> {
        if numerical {
            Ok(e)
        } else {
            factor(&e, &[], false, true)
        }
    };
    let (mut r0, mut r1): (Basic, Basic);
    if is_zero_number(c) {
        r0 = Basic::zero();
        r1 = mul(&[int(-1), b.clone(), inverse(a)?])?;
        if !numerical {
            r1 = simplified(r1)?;
        } else if is_true(&r1, Predicate::negative) {
            std::mem::swap(&mut r0, &mut r1);
        }
    } else if is_zero_number(b) {
        let r: Basic = simplified(mul(&[int(-1), c.clone(), inverse(a)?])?)?;
        let big_r: Basic = sqrt_taken(&r)?;
        r0 = neg(&big_r)?;
        r1 = big_r;
    } else {
        let mut d: Basic = add(&[pow(b, &int(2))?, mul(&[int(-4), a.clone(), c.clone()])?])?;
        let big_a: Basic = mul(&[int(2), a.clone()])?;
        let mut big_b: Basic = mul(&[int(-1), b.clone(), inverse(&big_a)?])?;
        if !numerical {
            d = simplified(d)?;
            big_b = simplified(big_b)?;
        }
        let big_d: Basic = crate::core::exprtools::factor_terms(
            &mul(&[sqrt_taken(&d)?, inverse(&big_a)?])?,
            false,
            false,
            false,
            true,
        )?;
        r0 = add(&[big_b.clone(), neg(&big_d)?])?;
        r1 = add(&[big_b, big_d])?;
        if is_true(a, Predicate::negative) {
            std::mem::swap(&mut r0, &mut r1);
        } else if !numerical {
            r0 = expand_2arg(&r0)?;
            r1 = expand_2arg(&r1)?;
        }
    }
    Ok(vec![r0, r1])
}

/// The roots of `a*x**n + b` (`roots_binomial`).
pub fn roots_binomial(f: &Poly) -> PolyResult<Vec<Basic>> {
    let n: i64 = f.degree(0)?;
    binomial(n, &f.nth(&[n as u32])?, &f.nth(&[0])?)
}

fn binomial(n: i64, a: &Basic, b: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::functions::elementary::exponential::exp;
    let base: Basic = neg(&cancel(&mul(&[b.clone(), inverse(a)?])?, &[])?)?;
    let mut alpha: Basic = root(&base, n)?;
    if is_number(&alpha) {
        alpha = expand_complex(&alpha)?;
    }
    let negative_base: bool = is_true(&base, Predicate::negative);
    let even: bool = n % 2 == 0;
    let mut ks: Vec<i64> = Vec::new();
    let mut imax: i64 = n / 2;
    if even {
        ks.push(imax);
        imax -= 1;
    }
    if !negative_base {
        ks.push(0);
    }
    for i in (1..=imax).rev() {
        if negative_base {
            ks.extend([i, -i]);
        } else {
            ks.extend([-i, i]);
        }
    }
    if negative_base {
        ks.push(0);
    }
    let d: Basic = mul(&[
        int(2),
        Basic::imaginary_unit(),
        Basic::pi(),
        if n != 1 { q(1, n) } else { int(1) },
    ])?;
    let mut result: Vec<Basic> = Vec::new();
    for k in ks {
        let zeta: Basic = expand_complex(&exp(&mul(&[int(k), d.clone()])?)?)?;
        result.push(expand_hints(
            &mul(&[alpha.clone(), zeta])?,
            Hints {
                power_base: false,
                ..Hints::DEFAULT
            },
        )?);
    }
    Ok(result)
}

/// `_inv_totient_estimate`: bounds on `n` with `phi(n) = m` (floats as in
/// the Python).
fn inv_totient_estimate(m: i64) -> (i64, i64) {
    let primes: Vec<Int> = divisors(&Int::from(m))
        .into_iter()
        .map(|d| d + Int::ONE)
        .filter(crate::ntheory::primetest::isprime)
        .collect();
    let (mut a, mut b): (Int, Int) = (Int::ONE, Int::ONE);
    for p in &primes {
        a *= p;
        b *= p - Int::ONE;
    }
    let to_f64 = |x: &Int| -> f64 { x.to_string().parse::<f64>().unwrap_or(f64::INFINITY) };
    let lower: i64 = m;
    let upper: i64 = (m as f64 * (to_f64(&a) / to_f64(&b))).ceil() as i64;
    let (mut big_p, mut p): (Int, Int) = (Int::from(2u8), Int::from(2u8));
    let mut found: Vec<Int> = Vec::new();
    while big_p <= Int::from(upper) {
        p = crate::ntheory::generate::nextprime(&p);
        found.push(p.clone());
        big_p *= &p;
    }
    big_p = &big_p / &p;
    let mut b: Int = Int::ONE;
    for p in &found[..found.len().saturating_sub(1)] {
        b *= p - Int::ONE;
    }
    let upper: i64 = (m as f64 * (to_f64(&big_p) / to_f64(&b))).ceil() as i64;
    (lower, upper)
}

/// The roots of a cyclotomic polynomial (`roots_cyclotomic`).
pub fn roots_cyclotomic(f: &Poly) -> PolyResult<Vec<Basic>> {
    use crate::functions::elementary::exponential::exp;
    let (lower, upper) = inv_totient_estimate(f.degree(0)?);
    let mut coefficients: Vec<Int> = Vec::new();
    for c in f.all_coeffs()? {
        coefficients.push(numer(&rational(&c)?));
    }
    let mut index: Option<i64> = None;
    for n in lower..=upper {
        if dup_zz_cyclotomic_poly(n)? == coefficients {
            index = Some(n);
            break;
        }
    }
    let Some(n) = index else {
        return Err(arithmetic_error(
            "failed to find index of a cyclotomic polynomial".to_string(),
        ));
    };
    let h: i64 = n / 2;
    let mut ks: Vec<i64> = (1..=n)
        .filter(|i| gcd(&Int::from(*i), &Int::from(n)) == Int::ONE)
        .collect();
    ks.sort_by_key(|&k| if k <= h { (k, -1) } else { ((k - n).abs(), 1) });
    let d: Basic = mul(&[
        int(2),
        Basic::imaginary_unit(),
        Basic::pi(),
        if n != 1 { q(1, n) } else { int(1) },
    ])?;
    let mut result: Vec<Basic> = Vec::new();
    for k in ks.into_iter().rev() {
        result.push(expand_complex(&exp(&mul(&[int(k), d.clone()])?)?)?);
    }
    Ok(result)
}

fn is_cyclotomic(f: &Poly) -> PolyResult<bool> {
    if !numerical(f) || f.gens.len() != 1 {
        return Ok(false);
    }
    let mut ints: Vec<Int> = Vec::new();
    for c in f.all_coeffs()? {
        let v: Rat = rational(&c)?;
        if !v.is_int() {
            return Ok(false);
        }
        ints.push(numer(&v));
    }
    dup_cyclotomic_p(&ints)
}

/// `dup_cyclotomic_p`.
fn dup_cyclotomic_p(f: &[Int]) -> PolyResult<bool> {
    let last: &Int = f.last().expect("a polynomial");
    if f[0] != Int::ONE || (*last != Int::ONE && *last != -Int::ONE) {
        return Ok(false);
    }
    let (coeff, factors) = dup_zz_factor(f, &ZZ)?;
    if coeff != Int::ONE || factors.len() != 1 || factors[0].0 != f || factors[0].1 != 1 {
        return Ok(false);
    }
    dup_cyclotomic_p_irreducible(f)
}

fn dup_cyclotomic_p_irreducible(f: &[Int]) -> PolyResult<bool> {
    let k: &IntegerRing = &ZZ;
    let n: usize = f.len() - 1;
    let g: Vec<Int> = (n % 2..=n).step_by(2).map(|i| f[i].clone()).collect();
    let h: Vec<Int> = if n >= 1 {
        ((n - 1) % 2..n).step_by(2).map(|i| f[i].clone()).collect()
    } else {
        Vec::new()
    };
    let g: Vec<Int> = dup_strip(&g, k);
    let g2: Vec<Int> = dup_mul(&g, &g, k);
    let mut h2: Vec<Int> = dup_mul(&h, &h, k);
    h2.push(Int::ZERO);
    let mut big_f: Vec<Int> = dup_sub(&g2, &h2, k);
    if big_f.first().is_some_and(is_negative) {
        big_f = dup_neg(&big_f, k);
    }
    if big_f == f {
        return Ok(true);
    }
    let mut m: Vec<Int> = dup_mirror(f, k);
    if m.first().is_some_and(is_negative) {
        m = dup_neg(&m, k);
    }
    if big_f == m && dup_cyclotomic_p(&m)? {
        return Ok(true);
    }
    let big_g: Vec<Int> = dup_sqf_part(&big_f, k);
    if dup_mul(&big_g, &big_g, k) == big_f && dup_cyclotomic_p(&big_g)? {
        return Ok(true);
    }
    Ok(false)
}

/// `_integer_basis`: the integer `b` with `f(x) = b**n g(x/b)` for an
/// integer `g`.
fn integer_basis(f: &Poly) -> PolyResult<Option<Int>> {
    let terms = f.terms()?;
    if terms.is_empty() {
        // the Python's IndexError on the zero polynomial
        return Err(value_error(
            "list index out of range (the roots of the zero polynomial)".to_string(),
        ));
    }
    let mut monoms: Vec<i64> = terms.iter().map(|(m, _)| i64::from(m[0])).collect();
    let mut coeffs: Vec<Int> = Vec::new();
    for (_, c) in &terms {
        coeffs.push(abs(&numer(&rational(c)?)));
    }
    if coeffs[0] < coeffs[coeffs.len() - 1] {
        coeffs.reverse();
        let n: i64 = monoms[0];
        monoms = monoms.iter().rev().map(|i| n - i).collect();
    } else {
        return Ok(None);
    }
    monoms.pop();
    coeffs.pop();
    if monoms.len() == 1 {
        let (r, exact) = integer_nthroot(&coeffs[0], monoms[0] as u32);
        return Ok(if exact { Some(r) } else { None });
    }
    let mut g: Int = Int::ZERO;
    for c in &coeffs {
        g = gcd(&g, c);
    }
    for div in divisors(&g).into_iter().skip(1).rev() {
        if monoms
            .iter()
            .zip(&coeffs)
            .all(|(m, c)| (c % div.pow(*m as usize)).is_zero())
        {
            return Ok(Some(div));
        }
    }
    Ok(None)
}

/// `integer_nthroot(y, n)`: the integer part of the `n`-th root and
/// whether it is exact.
fn integer_nthroot(y: &Int, n: u32) -> (Int, bool) {
    if *y == Int::ZERO || *y == Int::ONE || n == 1 {
        return (y.clone(), true);
    }
    if n == 2 {
        let r: Int = isqrt(y);
        let exact: bool = &r * &r == *y;
        return (r, exact);
    }
    let shift: usize = (bits(y) as usize).div_ceil(n as usize);
    let mut r: Int = Int::ONE << shift;
    loop {
        let s: Int = (Int::from(n - 1) * &r + y / r.pow(n as usize - 1)) / Int::from(n);
        if s >= r {
            break;
        }
        r = s;
    }
    while r.pow(n as usize) > *y {
        r -= Int::ONE;
    }
    while (&r + Int::ONE).pow(n as usize) <= *y {
        r += Int::ONE;
    }
    let exact: bool = r.pow(n as usize) == *y;
    (r, exact)
}

/// `(coeff, g)`: the roots of `f` are `coeff` times those of `g`
/// (`preprocess_roots`).
pub fn preprocess_roots(f: &Poly) -> PolyResult<(Basic, Poly)> {
    let mut coeff: Basic = Basic::one();
    if f.is_ex() {
        // (no content nor integer basis over EX: the polynomial itself)
        return Ok((coeff, f.clone()));
    }
    let x: Basic = f.gens[0].clone();
    let expr: Basic = cleared_primitive(f)?;
    let mut poly: Poly = Poly::new(&expr, std::slice::from_ref(&x))?;
    let params: Vec<Basic> = poly.domain.params.clone();
    if !params.is_empty() && poly.coeffs()?.iter().all(|c| !c.is_add()) {
        let mut gens: Vec<Basic> = vec![x.clone()];
        gens.extend(params.iter().cloned());
        let mut injected: Poly = Poly::new(&poly.as_expr()?, &gens)?;
        let monoms = injected.monoms()?;
        let base: Vec<u32> = monoms.iter().map(|m| m[0]).collect();
        for (index, gen) in params.iter().enumerate() {
            let mut strip: Vec<u32> = monoms.iter().map(|m| m[index + 1]).collect();
            let mut reverse: bool = false;
            if strip[0] < strip[strip.len() - 1] {
                strip.reverse();
                reverse = true;
            }
            let mut ratio: Option<i64> = None;
            let mut ok: bool = true;
            for (a, b) in base.iter().zip(&strip) {
                if *a == 0 && *b == 0 {
                    continue;
                }
                if *a == 0 || *b == 0 || b % a != 0 {
                    ok = false;
                    break;
                }
                let current: i64 = i64::from(b / a);
                match ratio {
                    None => ratio = Some(current),
                    Some(r) if r != current => {
                        ok = false;
                        break;
                    }
                    _ => {}
                }
            }
            if let (true, Some(mut r)) = (ok, ratio) {
                if reverse {
                    r = -r;
                }
                let position: usize = injected.gens.iter().position(|g| g == gen).expect("a generator");
                injected = match injected.eval(position, &Basic::one())? {
                    PolyOrExpr::Poly(p) => p,
                    PolyOrExpr::Expr(e) => Poly::new(&e, std::slice::from_ref(&x))?,
                };
                coeff = mul(&[coeff, pow(gen, &int(-r))?])?;
            }
        }
        poly = Poly::new(&injected.as_expr()?, std::slice::from_ref(&x))?;
    }
    if numerical(&poly) && poly.gens.len() == 1 && poly.domain.integral {
        if let Some(basis) = integer_basis(&poly)? {
            let n: i64 = poly.degree(0)?;
            let mut terms: Vec<Basic> = Vec::new();
            for (m, c) in poly.terms()? {
                let divisor: Int = basis.pow((n - i64::from(m[0])) as usize);
                terms.push(mul(&[
                    Basic::integer(div_floor(&numer(&rational(&c)?), &divisor)),
                    pow(&x, &int(i64::from(m[0])))?,
                ])?);
            }
            poly = Poly::new(&add(&terms)?, std::slice::from_ref(&x))?;
            coeff = mul(&[coeff, Basic::integer(basis)])?;
        }
    }
    Ok((coeff, poly))
}

/// `f` with the denominators cleared and the content divided out
/// (`_cleared_primitive`).
fn cleared_primitive(f: &Poly) -> PolyResult<Basic> {
    let element = f.rep()?;
    let mut d: Int = Int::ONE;
    for c in element.terms.values() {
        let den: Int = denom(c);
        d = &d * &den / gcd(&d, &den);
    }
    let scale: Rat = rat_from_int(&d);
    let scaled: Vec<(Vec<u32>, Rat)> = element.terms.iter().map(|(m, c)| (m.clone(), c * &scale)).collect();
    let mut g: Int = Int::ZERO;
    for (_, c) in &scaled {
        g = gcd(&g, &numer(c));
    }
    if g.is_zero() {
        g = Int::ONE;
    }
    let divisor: Rat = rat_from_int(&g);
    let rep = element
        .ring
        .from_dict(scaled.into_iter().map(|(m, c)| (m, c / &divisor)).collect());
    // (without the common denominator in the parameters: with it a*x**4 + x**2 + 1 kept 1/a in its monic form, no
    // polynomial in x and a)
    let p: Poly = Poly::new_rep(rep, f.gens.clone(), f.domain.clone(), None);
    let mut content: Basic = Basic::one();
    if !f.domain.params.is_empty() {
        content = parameter_content(&p)?;
    }
    let mut expr: Basic = p.as_expr()?;
    if !is_integer_one(&content) {
        expr = cancel(&mul(&[expr, inverse(&content)?])?, &[])?;
    }
    Ok(expr)
}

fn parameter_content(p: &Poly) -> PolyResult<Basic> {
    use super::domains::sparsepolynomialring::IteratedPolynomialRing;
    let n: usize = p.gens.len();
    let rep = p.rep()?;
    let names: Vec<String> = rep.ring.names.clone();
    let ring = IteratedPolynomialRing::new(
        SparsePolynomialRing::sympy(ZZ, names[n..].to_vec()),
        names[..n].to_vec(),
    );
    let element = ring
        .ring()
        .from_dict(rep.terms.iter().map(|(m, c)| (m.clone(), numer(c))).collect());
    let content = ring.ground_content(&element);
    let terms: BTreeMap<Vec<u32>, Rat> = content
        .terms
        .iter()
        .map(|(m, c)| (m.clone(), rat_from_int(c)))
        .collect();
    p.coefficient_expr(&terms)
}

/// `[g1, ..., gn]` with `f = g1(g2(...gn))` over `QQ` (`dup_decompose`; a
/// polynomial domain and `EX` are not decomposed).
fn decompose(f: &Poly) -> PolyResult<Vec<Poly>> {
    if !numerical(f) {
        return Ok(vec![f.clone()]);
    }
    let x: Basic = f.gens[0].clone();
    let mut dense: Vec<Rat> = Vec::new();
    for c in f.all_coeffs()? {
        dense.push(rational(&c)?);
    }
    let mut parts: Vec<Vec<Rat>> = Vec::new();
    while let Some((g, h)) = decompose_once(&dense)? {
        dense = g;
        parts.insert(0, h);
    }
    let mut result: Vec<Poly> = Vec::new();
    for p in std::iter::once(&dense).chain(parts.iter()) {
        result.push(Poly::new(&from_dense(p, &x)?, std::slice::from_ref(&x))?);
    }
    Ok(result)
}

fn from_dense(f: &[Rat], x: &Basic) -> PolyResult<Basic> {
    let n: usize = f.len() - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in f.iter().enumerate() {
        if !c.is_zero() {
            terms.push(mul(&[Basic::from_rational(c.clone()), pow(x, &int((n - i) as i64))?])?);
        }
    }
    add(&terms)
}

fn decompose_once(f: &[Rat]) -> PolyResult<Option<(Vec<Rat>, Vec<Rat>)>> {
    let df: usize = f.len() - 1;
    for s in 2..df {
        if df % s != 0 {
            continue;
        }
        let h: Vec<Rat> = right_decompose(f, s);
        if let Some(g) = left_decompose(f, &h)? {
            return Ok(Some((g, h)));
        }
    }
    Ok(None)
}

fn right_decompose(f: &[Rat], s: usize) -> Vec<Rat> {
    let n: usize = f.len() - 1;
    let lc: &Rat = &f[0];
    let raw: HashMap<usize, Rat> = f
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, c)| (n - i, c.clone()))
        .collect();
    let mut g: HashMap<usize, Rat> = HashMap::new();
    g.insert(s, Rat::ONE);
    let r: usize = n / s;
    for i in 1..s {
        let mut coeff: Rat = Rat::ZERO;
        for j in 0..i {
            let (Some(a), Some(b)) = (raw.get(&(n + j - i)), g.get(&(s - j))) else {
                continue;
            };
            coeff += rat_from_int(&(Int::from(i as i64) - Int::from((r * j) as i64))) * a * b;
        }
        let value: Rat = coeff / (rat_from_int(&Int::from((i * r) as i64)) * lc);
        g.insert(s - i, value);
    }
    let dense: Vec<Rat> = (0..=s).rev().map(|k| g.get(&k).cloned().unwrap_or(Rat::ZERO)).collect();
    dup_strip(&dense, &QQ)
}

fn left_decompose(f: &[Rat], h: &[Rat]) -> PolyResult<Option<Vec<Rat>>> {
    let k: &RationalField = &QQ;
    let mut g: BTreeMap<usize, Rat> = BTreeMap::new();
    let mut i: usize = 0;
    let mut f: Vec<Rat> = f.to_vec();
    while !f.is_empty() {
        let (quotient, remainder) = dup_div(&f, h, k)?;
        if remainder.len() > 1 {
            return Ok(None);
        }
        g.insert(i, remainder.first().cloned().unwrap_or(Rat::ZERO));
        f = quotient;
        i += 1;
    }
    let top: usize = g.keys().max().copied().unwrap_or(0);
    let dense: Vec<Rat> = (0..=top)
        .rev()
        .map(|k| g.get(&k).cloned().unwrap_or(Rat::ZERO))
        .collect();
    Ok(Some(dup_strip(&dense, k)))
}

fn listed(result: &RootsResult) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    for zero in ordered(result.keys().cloned().collect()) {
        let m: usize = *result.get(&zero).expect("a root");
        out.extend(std::iter::repeat(zero).take(m));
    }
    out
}

/// `roots([c_n, ..., c_0], multiple=True)` in a dummy variable
/// (`_roots_of_coefficients`).
fn roots_of_coefficients(coefficients: &[Basic], cubics: bool) -> PolyResult<Vec<Basic>> {
    let x: Basic = Dummy::new("x", &[]).0;
    let n: usize = coefficients.len() - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in coefficients.iter().enumerate() {
        terms.push(mul(&[c.clone(), pow(&x, &int((n - i) as i64))?])?);
    }
    let f: Poly = Poly::new(&add(&terms)?, std::slice::from_ref(&x))?;
    let result: RootsResult = roots_impl(&f, cubics, true, None, None, true)?;
    Ok(listed(&result))
}

/// `_mexpand`: `expand_mul(expand_multinomial(e))`.
fn mexpand(e: &Basic) -> PolyResult<Basic> {
    crate::core::function::expand_mul(&crate::core::function::expand_multinomial(e, true)?, true)
}

/// The formula which gave some roots (`'cubic'` or `'quartic'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormulaKind {
    Cubic,
    Quartic,
}

impl FormulaKind {
    pub fn name(self) -> &'static str {
        match self {
            FormulaKind::Cubic => "cubic",
            FormulaKind::Quartic => "quartic",
        }
    }
}

/// What the formulas of Cardano and Ferrari met during one computation of
/// [`roots_cases`]: the expressions in the parameters whose zeros make the
/// generic formula fail (`met`), and those on whose zeros the formulas are
/// asked for their degenerate form (`forced`) (`_FormulaRecord`).
struct FormulaRecord {
    forced: Vec<Basic>,
    met: Vec<(Basic, FormulaKind)>,
    /// The generic roots given by the cubic formula for each expression met.
    generic: HashMap<Basic, Vec<Basic>>,
    /// Inside the resolvent of Euler's method, whose roots are not roots of
    /// the polynomial.
    paused: usize,
}

/// The most nodes of the generic formulas which are remembered.
const MAX_DEGENERATE_NODES: usize = 4096;

/// The nodes of the generic formulas which vanish on their degenerate values,
/// with the coefficient whose zeros those values are and the formula.
type DegenerateNodes = OrderedMap<Basic, (Basic, FormulaKind)>;

thread_local! {
    /// The records of the computations of [`roots_cases`] under way, the
    /// innermost last (`_formula_records`).
    static FORMULA_RECORDS: RefCell<Vec<FormulaRecord>> = const { RefCell::new(Vec::new()) };

    /// The nodes of the generic formulas which vanish on their degenerate
    /// values (Cardano's cube root, Ferrari's square root `sqrt(e + 2*y)`)
    /// in the roots computed so far; the oldest are forgotten past
    /// [`MAX_DEGENERATE_NODES`] (`_degenerate_nodes`).
    static DEGENERATE_NODES: RefCell<DegenerateNodes> = RefCell::new(DegenerateNodes::new());
}

/// Applies `change` to the innermost record, if any.
fn on_record<T>(change: impl FnOnce(&mut FormulaRecord) -> T) -> Option<T> {
    FORMULA_RECORDS.with(|records| records.borrow_mut().last_mut().map(change))
}

/// The pause of the innermost record while it lives.
struct Paused;

impl Paused {
    fn new() -> Paused {
        on_record(|record| record.paused += 1);
        Paused
    }
}

impl Drop for Paused {
    fn drop(&mut self) {
        on_record(|record| record.paused -= 1);
    }
}

fn register_degenerate(node: &Basic, delta: &Basic, kind: FormulaKind) {
    if delta.free_symbols().is_empty() {
        return;
    }
    DEGENERATE_NODES.with(|nodes| {
        let mut nodes = nodes.borrow_mut();
        if nodes.contains_key(node) {
            return;
        }
        if nodes.len() >= MAX_DEGENERATE_NODES {
            let oldest: Option<Basic> = nodes.keys().next().cloned();
            if let Some(oldest) = oldest {
                nodes.remove(&oldest);
            }
        }
        nodes.insert(node.clone(), (delta.clone(), kind));
    });
}

/// Whether a formula is asked for its form on the zeros of `delta` (a
/// coefficient in the parameters at whose zeros its generic form may be
/// `0/0`); `delta` is recorded otherwise. Outside [`roots_cases`] the generic
/// form is always taken (`_degenerate`).
fn degenerate(delta: &Basic, kind: FormulaKind) -> PolyResult<bool> {
    let forced: Option<bool> =
        on_record(|record| (record.paused == 0).then(|| record.forced.contains(delta))).flatten();
    let Some(forced) = forced.filter(|_| !delta.free_symbols().is_empty()) else {
        return Ok(false);
    };
    if forced {
        return Ok(true);
    }
    if cancel(delta, &[])? == Basic::zero() {
        // zero, but not written 0 (SymPy's formula is nan wherever the square root cancels D1: the roots
        // of (x - a - 1)**3 - 2 were nan for every real a, the coefficient of x**2 being -3*a - 3 and that of
        // x 3*a**2 + 6*a + 3, whose p = 3*a**2 + 6*a + 3 - (-3*a - 3)**2/3 is not expanded)
        return Ok(true);
    }
    on_record(|record| {
        if record.met.iter().all(|(d, _)| d != delta) {
            record.met.push((delta.clone(), kind));
        }
    });
    Ok(false)
}

/// The roots of a cubic by Cardano's formula (`roots_cubic`, `trig=False`).
pub fn roots_cubic(f: &Poly) -> PolyResult<Vec<Basic>> {
    let coefficients: Vec<Basic> = f.monic()?.all_coeffs()?;
    let (a, b, c) = (&coefficients[1], &coefficients[2], &coefficients[3]);
    if is_zero_number(c) {
        let found: Vec<Basic> = roots_of_coefficients(&[int(1), a.clone(), b.clone()], true)?;
        return Ok(vec![found[0].clone(), Basic::zero(), found[1].clone()]);
    }
    let p: Basic = add(&[b.clone(), mul(&[int(-1), pow(a, &int(2))?, q(1, 3)])?])?;
    let qq: Basic = add(&[
        c.clone(),
        mul(&[int(-1), a.clone(), b.clone(), q(1, 3)])?,
        mul(&[q(2, 27), pow(a, &int(3))?])?,
    ])?;
    let pon3: Basic = mul(&[p.clone(), q(1, 3)])?;
    let aon3: Basic = mul(&[a.clone(), q(1, 3)])?;
    let mut u1: Option<Basic> = None;
    if is_zero_number(&p) {
        if is_zero_number(&qq) {
            let r: Basic = neg(&aon3)?;
            return Ok(vec![r.clone(), r.clone(), r]);
        }
        u1 = Some(if is_true(&qq, Predicate::positive) {
            neg(&root(&qq, 3)?)?
        } else {
            root(&neg(&qq)?, 3)?
        });
    } else if is_zero_number(&qq) {
        let found: Vec<Basic> = roots_of_coefficients(&[int(1), int(0), p.clone()], true)?;
        let minus: Basic = neg(&aon3)?;
        let mut out: Vec<Basic> = Vec::new();
        for t in [found[0].clone(), Basic::zero(), found[1].clone()] {
            out.push(add(&[t, minus.clone()])?);
        }
        return Ok(out);
    } else if is_true(&qq, Predicate::real) && is_true(&qq, Predicate::negative) {
        let inner: Basic = add(&[
            mul(&[int(-1), qq.clone(), q(1, 2)])?,
            sqrt(&add(&[mul(&[pow(&qq, &int(2))?, q(1, 4)])?, pow(&pon3, &int(3))?])?)?,
        ])?;
        u1 = Some(neg(&root(&inner, 3)?)?);
    }
    let coeff: Basic = mul(&[Basic::imaginary_unit(), sqrt(&int(3))?, q(1, 2)])?;
    let Some(u1) = u1 else {
        let units: Vec<Basic> = vec![
            int(1),
            add(&[q(-1, 2), coeff.clone()])?,
            add(&[q(-1, 2), neg(&coeff)?])?,
        ];
        if degenerate(&p, FormulaKind::Cubic)? {
            // p = 0: the depressed cubic is t**3 + q, whose roots are the three cube roots of -q (Cardano's
            // form is 0/0 where its cube root C vanishes, at p = 0 for one branch of its square root: the
            // roots of x**3 + (2 - a - b)*x + 5 - 3*a + 2*b were nan at a = 4, b = -2, where they are those
            // of x**3 - 11)
            let t: Basic = root(&neg(&qq)?, 3)?;
            let minus_aon3: Basic = neg(&aon3)?;
            return units
                .iter()
                .map(|uk| add(&[mul(&[uk.clone(), t.clone()])?, minus_aon3.clone()]))
                .collect();
        }
        let (bb, cc, dd) = (a, b, c);
        let d0: Basic = add(&[pow(bb, &int(2))?, mul(&[int(-3), cc.clone()])?])?;
        let d1: Basic = add(&[
            mul(&[int(2), pow(bb, &int(3))?])?,
            mul(&[int(-9), bb.clone(), cc.clone()])?,
            mul(&[int(27), dd.clone()])?,
        ])?;
        let discriminant: Basic = sqrt(&add(&[pow(&d1, &int(2))?, mul(&[int(-4), pow(&d0, &int(3))?])?])?)?;
        let big_c: Basic = root(&mul(&[add(&[d1.clone(), discriminant])?, q(1, 2)])?, 3)?;
        register_degenerate(&big_c, &p, FormulaKind::Cubic);
        let mut out: Vec<Basic> = Vec::new();
        for uk in units {
            let sum: Basic = add(&[
                bb.clone(),
                mul(&[uk.clone(), big_c.clone()])?,
                mul(&[d0.clone(), inverse(&big_c)?, inverse(&uk)?])?,
            ])?;
            out.push(mul(&[int(-1), sum, q(1, 3)])?);
        }
        if !p.free_symbols().is_empty() {
            on_record(|record| record.generic.entry(p.clone()).or_default().extend(out.iter().cloned()));
        }
        return Ok(out);
    };
    let u2: Basic = mul(&[u1.clone(), add(&[q(-1, 2), coeff.clone()])?])?;
    let u3: Basic = mul(&[u1.clone(), add(&[q(-1, 2), neg(&coeff)?])?])?;
    let minus_aon3: Basic = neg(&aon3)?;
    let mut out: Vec<Basic> = Vec::new();
    for u in [u1, u2, u3] {
        if is_zero_number(&p) {
            out.push(add(&[u, minus_aon3.clone()])?);
        } else {
            out.push(add(&[
                neg(&u)?,
                mul(&[pon3.clone(), inverse(&u)?])?,
                minus_aon3.clone(),
            ])?);
        }
    }
    Ok(out)
}

/// Euler's resolvent with a rational root (`_roots_quartic_euler`).
fn roots_quartic_euler(p: &Basic, qq: &Basic, r: &Basic, a: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let x: Basic = Dummy::new("x", &[]).0;
    let eq: Basic = add(&[
        mul(&[int(64), pow(&x, &int(3))?])?,
        mul(&[int(32), p.clone(), pow(&x, &int(2))?])?,
        mul(&[
            add(&[mul(&[int(4), pow(p, &int(2))?])?, mul(&[int(-16), r.clone()])?])?,
            x.clone(),
        ])?,
        mul(&[int(-1), pow(qq, &int(2))?])?,
    ])?;
    let found: RootsResult = roots_impl(
        &Poly::new(&eq, std::slice::from_ref(&x))?,
        false,
        true,
        None,
        None,
        false,
    )?;
    let candidates: Vec<Basic> = found
        .keys()
        .filter(|s| is_true(s, Predicate::rational) && is_true(s, Predicate::nonzero))
        .cloned()
        .collect();
    if candidates.is_empty() {
        return Ok(None);
    }
    let mut big_r: Basic = candidates[0].clone();
    for s in &candidates[1..] {
        if rational(s)? > rational(&big_r)? {
            big_r = s.clone();
        }
    }
    let c1: Basic = sqrt(&big_r)?;
    let big_b: Basic = mul(&[
        int(-1),
        qq.clone(),
        c1.clone(),
        inverse(&mul(&[int(4), big_r.clone()])?)?,
    ])?;
    let big_a: Basic = add(&[neg(&big_r)?, mul(&[int(-1), p.clone(), q(1, 2)])?])?;
    let c2: Basic = sqrt(&add(&[big_a.clone(), big_b.clone()])?)?;
    let c3: Basic = sqrt(&add(&[big_a, neg(&big_b)?])?)?;
    let minus_a: Basic = neg(a)?;
    Ok(Some(vec![
        add(&[c1.clone(), neg(&c2)?, minus_a.clone()])?,
        add(&[neg(&c1)?, neg(&c3)?, minus_a.clone()])?,
        add(&[neg(&c1)?, c3, minus_a.clone()])?,
        add(&[c1, c2, minus_a])?,
    ]))
}

/// The roots of a quartic by Ferrari's method (`roots_quartic`).
pub fn roots_quartic(f: &Poly) -> PolyResult<Vec<Basic>> {
    let coefficients: Vec<Basic> = f.monic()?.all_coeffs()?;
    let (a, b, c, d) = (&coefficients[1], &coefficients[2], &coefficients[3], &coefficients[4]);
    if is_zero_number(d) {
        let mut out: Vec<Basic> = vec![Basic::zero()];
        out.extend(roots_of_coefficients(&[int(1), a.clone(), b.clone(), c.clone()], true)?);
        return Ok(out);
    }
    if !is_zero_number(a) && pow(&mul(&[c.clone(), inverse(a)?])?, &int(2))? == *d {
        let x: Basic = f.gens[0].clone();
        let m: Basic = mul(&[c.clone(), inverse(a)?])?;
        let gens = std::slice::from_ref(&x);
        let gq: Poly = Poly::new(
            &add(&[
                pow(&x, &int(2))?,
                mul(&[a.clone(), x.clone()])?,
                b.clone(),
                mul(&[int(-2), m.clone()])?,
            ])?,
            gens,
        )?;
        let found: Vec<Basic> = roots_quadratic(&gq)?;
        // SymPy's Poly(x**2 - z1*x + m) is over EX when z1 is irrational, which Poly does not take
        // (CoercionFailed on -5*x**4 + 5*x**3 - 2*x**2 + 5*x - 5): the formula on the coefficients, with
        // EX's non-numerical simplification
        let numerical: bool = found.iter().all(|z| z.is_rational_class()) && m.is_rational_class();
        let mut out: Vec<Basic> = quadratic(&int(1), &mul(&[int(-1), found[0].clone()])?, &m, numerical)?;
        out.extend(quadratic(&int(1), &mul(&[int(-1), found[1].clone()])?, &m, numerical)?);
        return Ok(out);
    }
    let a2: Basic = pow(a, &int(2))?;
    let e: Basic = add(&[b.clone(), mul(&[int(-3), a2.clone(), q(1, 8)])?])?;
    let ff: Basic = mexpand(&add(&[
        c.clone(),
        mul(&[
            a.clone(),
            add(&[mul(&[a2.clone(), q(1, 8)])?, mul(&[int(-1), b.clone(), q(1, 2)])?])?,
        ])?,
    ])?)?;
    let aon4: Basic = mul(&[a.clone(), q(1, 4)])?;
    let inner: Basic = add(&[
        mul(&[
            a.clone(),
            add(&[
                mul(&[int(3), a2.clone(), q(1, 64)])?,
                mul(&[int(-1), b.clone(), q(1, 4)])?,
            ])?,
        ])?,
        c.clone(),
    ])?;
    let g: Basic = mexpand(&add(&[d.clone(), mul(&[int(-1), aon4.clone(), inner])?])?)?;
    let minus_aon4: Basic = neg(&aon4)?;
    let shifted = |ys: Vec<Basic>| -> PolyResult<Vec<Basic>> {
        let mut out: Vec<Basic> = Vec::new();
        for t in ys {
            out.push(add(&[t, minus_aon4.clone()])?);
        }
        Ok(out)
    };
    if is_true(&ff, Predicate::zero) {
        let found: Vec<Basic> = roots_of_coefficients(&[int(1), e.clone(), g.clone()], true)?;
        let (y1, y2) = (sqrt(&found[0])?, sqrt(&found[1])?);
        return shifted(vec![neg(&y1)?, neg(&y2)?, y1, y2]);
    }
    if is_true(&g, Predicate::zero) {
        let mut ys: Vec<Basic> = vec![Basic::zero()];
        ys.extend(roots_of_coefficients(&[int(1), int(0), e.clone(), ff.clone()], true)?);
        return shifted(ys);
    }
    let euler: Option<Vec<Basic>> = {
        let _paused = Paused::new();
        roots_quartic_euler(&e, &ff, &g, &aon4)?
    };
    if let Some(solutions) = euler.filter(|s| !s.is_empty()) {
        return Ok(solutions);
    }
    if degenerate(&ff, FormulaKind::Quartic)? {
        // ff = 0: the depressed quartic is biquadratic (Ferrari's form divides 0 by the square root
        // sqrt(e + 2*y), which vanishes there for one root y of the resolvent: the roots of x**4 + 2*a*x - 3
        // were nan at a = 0)
        let found: Vec<Basic> = roots_of_coefficients(&[int(1), e.clone(), g.clone()], true)?;
        let (y1, y2) = (sqrt(&found[0])?, sqrt(&found[1])?);
        return shifted(vec![neg(&y1)?, neg(&y2)?, y1, y2]);
    }
    let p: Basic = add(&[mul(&[int(-1), pow(&e, &int(2))?, q(1, 12)])?, neg(&g)?])?;
    let qq: Basic = add(&[
        mul(&[int(-1), pow(&e, &int(3))?, q(1, 108)])?,
        mul(&[e.clone(), g.clone(), q(1, 3)])?,
        mul(&[int(-1), pow(&ff, &int(2))?, q(1, 8)])?,
    ])?;
    let third: Basic = q(1, 3);
    let answers = |y: &Basic| -> PolyResult<Vec<Basic>> {
        let w: Basic = sqrt(&add(&[e.clone(), mul(&[int(2), y.clone()])?])?)?;
        register_degenerate(&w, &ff, FormulaKind::Quartic);
        let arg1: Basic = add(&[mul(&[int(3), e.clone()])?, mul(&[int(2), y.clone()])?])?;
        let arg2: Basic = mul(&[int(2), ff.clone(), inverse(&w)?])?;
        let mut result: Vec<Basic> = Vec::new();
        for s in [-1, 1] {
            let r0: Basic = sqrt(&mul(&[int(-1), add(&[arg1.clone(), mul(&[int(s), arg2.clone()])?])?])?)?;
            for t in [-1, 1] {
                let half: Basic = mul(&[
                    add(&[mul(&[int(s), w.clone()])?, mul(&[int(-t), r0.clone()])?])?,
                    q(1, 2),
                ])?;
                result.push(add(&[half, minus_aon4.clone()])?);
            }
        }
        Ok(result)
    };
    let p: Basic = mexpand(&p)?;
    let y1: Basic = add(&[mul(&[e.clone(), q(-5, 6)])?, neg(&pow(&qq, &third)?)?])?;
    if is_true(&p, Predicate::zero) {
        return answers(&y1);
    }
    let r_root: Basic = sqrt(&add(&[
        mul(&[pow(&qq, &int(2))?, q(1, 4)])?,
        mul(&[pow(&p, &int(3))?, q(1, 27)])?,
    ])?)?;
    let r: Basic = add(&[mul(&[int(-1), qq.clone(), q(1, 2)])?, r_root])?;
    let u: Basic = pow(&r, &third)?;
    let y2: Basic = add(&[
        mul(&[e.clone(), q(-5, 6)])?,
        u.clone(),
        mul(&[int(-1), p.clone(), inverse(&u)?, q(1, 3)])?,
    ])?;
    if is_false(&p, Predicate::zero) {
        return answers(&y2);
    }
    use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
    let vanishing: Basic = Basic::new(
        Head::Relational(crate::core::basic::RelOp::Eq),
        vec![p.clone(), Basic::zero()],
    );
    Ok(answers(&y1)?
        .iter()
        .zip(&answers(&y2)?)
        .map(|(a1, b2)| {
            piecewise_node(vec![
                expr_cond_pair(a1, &vanishing),
                expr_cond_pair(b2, &crate::core::logic::true_()),
            ])
        })
        .collect())
}

/// The roots of `f` in its generators `gens` with their multiplicities
/// (`roots`; `multiple` lists each root as many times, see [`roots_list`]).
///
/// Coefficients over `EX` (`sqrt(2)`, `CRootOf`) or over a domain with
/// generators such as `pi` or `exp(3)` (`ZZ[pi]`, `ZZ[E]`) are solved over
/// the number field of the algebraic ones and by the formulas over `EX`
/// first, whose roots are simplified, and over the composite domain when
/// those do not find all of them; SymPy factors the roots over `ZZ[E]`
/// (docs/conventions.md): the root of `2*x + 1 - exp(3)` is `-1/2 +
/// exp(3)/2`.
pub fn roots(f: &Basic, gens: &[Basic], cubics: bool, quartics: bool, filter: RootFilter) -> PolyResult<RootsResult> {
    let _evaluating = crate::core::parameters::evaluating();
    roots_with(f, gens, cubics, quartics, filter, None)
}

/// [`roots`] with a `predicate`: only the roots for which it holds, after the
/// `filter`.
pub fn roots_with(
    f: &Basic,
    gens: &[Basic],
    cubics: bool,
    quartics: bool,
    filter: RootFilter,
    predicate: RootPredicate,
) -> PolyResult<RootsResult> {
    let _evaluating = crate::core::parameters::evaluating();
    let p: Poly = match Poly::new(f, gens) {
        Ok(p) => p,
        Err(PolyError::Polys(PolysErrorKind::GeneratorsNeeded, _)) => return Ok(RootsResult::new()),
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed, m)) => {
            return match algebraic_roots(f, gens)? {
                Some(found) => filtered(found, filter, predicate, &HashSet::new()),
                None => Err(polys_error(PolysErrorKind::CoercionFailed, m)),
            }
        }
        Err(e) => return Err(e),
    };
    if let Some(found) = formulas_first(&p, f, gens)? {
        return filtered(found, filter, predicate, &HashSet::new());
    }
    if !p.gens[0].is_symbol() {
        return Err(polys_error(
            PolysErrorKind::PolynomialError,
            "generator must be a Symbol".to_string(),
        ));
    }
    roots_over_domain(&p, cubics, quartics, filter, predicate, false)
}

/// The roots of `f`, the polynomial of `e` in `gens`, by [`algebraic_roots`]
/// when its domain is `EX` or has generators which are no symbols; `None`
/// for the other domains and, over a composite domain, when some roots are
/// missing; `CoercionFailed` when some are over `EX` (the head of `_roots`).
fn formulas_first(f: &Poly, e: &Basic, gens: &[Basic]) -> PolyResult<Option<RootsResult>> {
    if f.is_ex() {
        // algebraic coefficients (sqrt(2), CRootOf): their number field
        return match algebraic_roots(e, gens)? {
            Some(found) => Ok(Some(found)),
            None => Err(polys_error(
                PolysErrorKind::CoercionFailed,
                format!("the coefficients of {} are in EX", f.to_str()?),
            )),
        };
    }
    if f.domain.params.iter().any(|p| !p.is_symbol()) {
        // coefficients with pi, E, sin(1) (ZZ[pi], ...): the formulas over EX first, as before those domains were
        // ported (their roots are simplified, not factored: -1/2 + exp(3)/2, not (-1 + E)*(1 + E + exp(2))/2); the
        // composite domain when they do not find them all (a cubic)
        return algebraic_roots(e, gens);
    }
    Ok(None)
}

/// A case of [`roots_cases`]: the roots, with their multiplicities, for the
/// values of the parameters where `condition` holds, and the value it fixes
/// (`(a, 0)` for `Eq(a, 0)`; `None` for a condition which fixes none,
/// `Eq(a**2 - 3*b, 0)`, and for the generic case) (`RootsCase`).
#[derive(Debug, Clone, PartialEq)]
pub struct RootsCase {
    pub condition: Basic,
    pub roots: RootsResult,
    pub point: Option<(Basic, Basic)>,
}

/// The record of one computation while it lives, popped on every exit.
struct Recording;

impl Recording {
    fn new(forced: Vec<Basic>) -> Recording {
        FORMULA_RECORDS.with(|records| {
            records.borrow_mut().push(FormulaRecord {
                forced,
                met: Vec::new(),
                generic: HashMap::new(),
                paused: 0,
            })
        });
        Recording
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        FORMULA_RECORDS.with(|records| records.borrow_mut().pop());
    }
}

type MetFormulas = (Vec<(Basic, FormulaKind)>, HashMap<Basic, Vec<Basic>>);

/// The roots of `f`, the formulas taking their degenerate form on the zeros
/// of `forced`, the expressions which they met and the generic roots of the
/// cubics (`_recorded`).
fn recorded(
    f: &Basic,
    gens: &[Basic],
    cubics: bool,
    quartics: bool,
    forced: Vec<Basic>,
) -> PolyResult<(RootsResult, MetFormulas)> {
    let recording = Recording::new(forced);
    let result: RootsResult = roots(f, gens, cubics, quartics, None)?;
    let met: MetFormulas = on_record(|record| (std::mem::take(&mut record.met), std::mem::take(&mut record.generic)))
        .expect("the record of this computation");
    drop(recording);
    Ok((result, met))
}

/// The irreducible factors in the parameters of the numerator of `delta`
/// (`_degeneracy_factors`).
fn degeneracy_factors(delta: &Basic) -> PolyResult<Vec<Basic>> {
    let numerator: Basic = crate::core::expr::as_numer_denom(&cancel(delta, &[])?)?.0;
    let mut found: Vec<Basic> = Vec::new();
    for mut g in crate::core::expr::factors_of(&factor(&numerator, &[], false, true)?) {
        while g.is_pow()
            && crate::core::expr::is_integer_class(&g.args()[1])
            && g.args()[1].as_rational().is_some_and(|v| *v > Rat::ZERO)
        {
            g = g.args()[0].clone();
        }
        if crate::core::printing::could_extract_minus_sign(&g) {
            g = neg(&g)?;
        }
        if !g.free_symbols().is_empty() && !found.contains(&g) {
            found.push(g);
        }
    }
    Ok(found)
}

/// The roots of `f` as [`roots`] gives them, but for a cubic or a quartic
/// factor whose coefficient of degree one, once depressed, is zero without
/// being written `0`, which takes the form of the formulas for a zero
/// coefficient: SymPy's `roots` takes the generic form there, `0/0` for every
/// value of the parameters (the roots of `(x - a - 1)**3 - 2`). The generic
/// case of [`roots_cases`] (`generic_roots`).
pub fn generic_roots(f: &Basic, gens: &[Basic], cubics: bool, quartics: bool) -> PolyResult<RootsResult> {
    Ok(recorded(f, gens, cubics, quartics, Vec::new())?.0)
}

/// The polynomials in the parameters on whose zeros the formulas of Cardano
/// and Ferrari which [`roots`] uses for `f` take the form `0/0` (for one
/// branch of their square roots), where `f` itself is a polynomial like any
/// other: the coefficient `p` of the depressed cubic `t**3 + p*t + q`, the
/// coefficient of degree one of the depressed quartic. Their irreducible
/// factors, none when the roots need no such formula
/// (`formula_degeneracies`).
pub fn formula_degeneracies(f: &Basic, gens: &[Basic], cubics: bool, quartics: bool) -> PolyResult<Vec<Basic>> {
    let (_, (met, _)) = recorded(f, gens, cubics, quartics, Vec::new())?;
    let mut found: Vec<Basic> = Vec::new();
    for (delta, _) in &met {
        for g in degeneracy_factors(delta)? {
            if !found.contains(&g) {
                found.push(g);
            }
        }
    }
    Ok(found)
}

/// The polynomials in the parameters on whose zeros the roots by the formulas
/// of Cardano and Ferrari which occur in `e` (computed by [`roots`] in this
/// thread: their cube or square root which may vanish is recognised) may be
/// `0/0`, as [`formula_degeneracies`] gives them, each with its formula: on
/// the zeros of a cubic's the formula is `nan` wherever it fails at a value
/// of all the parameters, on those of a quartic's it may give finite wrong
/// values (its `0/0` hidden in radicals which are not simplified). The
/// callers which give the isolated values of the parameters their cases
/// (`special_values`) take them as candidates (`formula_degeneracies_in`).
pub fn formula_degeneracies_in(e: &Basic) -> PolyResult<Vec<(Basic, FormulaKind)>> {
    let mut found: Vec<(Basic, FormulaKind)> = Vec::new();
    if DEGENERATE_NODES.with(|nodes| nodes.borrow().is_empty()) {
        return Ok(found);
    }
    for node in e.preorder() {
        if !node.is_pow() {
            continue;
        }
        let entry: Option<(Basic, FormulaKind)> = DEGENERATE_NODES.with(|nodes| nodes.borrow().get(&node).cloned());
        let Some((delta, kind)) = entry else {
            continue;
        };
        for g in degeneracy_factors(&delta)? {
            let item: (Basic, FormulaKind) = (g, kind);
            if !found.contains(&item) {
                found.push(item);
            }
        }
    }
    Ok(found)
}

/// One irreducible factor of a degenerate coefficient `delta`: the condition
/// that it vanishes, its negation, and the value of the parameter which the
/// condition fixes (`_Locus`).
struct Locus {
    delta: Basic,
    kind: FormulaKind,
    condition: Basic,
    excluded: Basic,
    point: Option<(Basic, Basic)>,
}

/// The zeros of `delta` factor by factor: `p = v` for a factor linear in a
/// parameter `p` with a numerical coefficient, the roots of a factor of
/// degree two in its only parameter, `Eq(g, 0)` for another factor `g`
/// (`_loci`).
fn loci(delta: &Basic, kind: FormulaKind) -> PolyResult<Vec<Locus>> {
    use crate::core::relational::{eq, ne};
    let mut found: Vec<Locus> = Vec::new();
    for g in degeneracy_factors(delta)? {
        let mut parameters: Vec<Basic> = g.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
        parameters.sort_by_key(crate::concrete::common_zeros::symbol_name);
        let mut points: Vec<(Basic, Basic)> = Vec::new();
        for p in &parameters {
            let polynomial: Poly = match Poly::new(&g, std::slice::from_ref(p)) {
                Ok(polynomial) => polynomial,
                Err(PolyError::Polys(PolysErrorKind::PolynomialError | PolysErrorKind::CoercionFailed, _)) => continue,
                Err(error) => return Err(error),
            };
            let coefficients: Vec<Basic> = polynomial.all_coeffs()?;
            let degree: i64 = polynomial.degree(0)?;
            if degree == 1 && coefficients[0].free_symbols().is_empty() {
                let value: Basic = mul(&[int(-1), coefficients[1].clone(), inverse(&coefficients[0])?])?;
                points = vec![(p.clone(), cancel(&value, &[])?)];
                break;
            }
            if degree == 2 && parameters.len() == 1 {
                let listed: RootsResult = roots_impl(&polynomial, true, true, None, None, false)?;
                if listed.values().sum::<usize>() == 2 {
                    points = listed.keys().map(|r| (p.clone(), r.clone())).collect();
                }
            }
        }
        if points.is_empty() {
            found.push(Locus {
                delta: delta.clone(),
                kind,
                condition: eq(&g, &Basic::zero())?,
                excluded: ne(&g, &Basic::zero())?,
                point: None,
            });
            continue;
        }
        for (p, v) in points {
            let condition: Basic = eq(&p, &v)?;
            if !matches!(condition.head(), Head::BooleanFalse) {
                found.push(Locus {
                    delta: delta.clone(),
                    kind,
                    condition,
                    excluded: ne(&p, &v)?,
                    point: Some((p, v)),
                });
            }
        }
    }
    Ok(found)
}

fn at_value(r: &Basic, point: &(Basic, Basic)) -> PolyResult<Basic> {
    let rule: HashMap<Basic, Basic> = [point.clone()].into_iter().collect();
    xreplace_evaluated(r, &rule)
}

/// `_at_point`.
fn at_point(result: &RootsResult, point: &(Basic, Basic)) -> PolyResult<RootsResult> {
    let mut at: RootsResult = RootsResult::new();
    for (r, m) in result.iter() {
        let v: Basic = at_value(r, point)?;
        let total: usize = at.get(&v).copied().unwrap_or(0) + *m;
        at.insert(v, total);
    }
    Ok(at)
}

/// Whether the generic roots `result` of a cubic are `nan` or infinite at a
/// rational point which fixes all their parameters; `true` when this is not
/// sure (a point which leaves parameters, an irrational value: the nan of
/// Cardano's `0/0` shows only where its square root is evaluated)
/// (`_fails_at`).
fn fails_at(result: &[Basic], point: &(Basic, Basic)) -> PolyResult<bool> {
    if result.is_empty() || !point.1.is_rational_class() {
        return Ok(true);
    }
    let at: Vec<Basic> = result.iter().map(|r| at_value(r, point)).collect::<PolyResult<_>>()?;
    if at.iter().any(|r| !r.free_symbols().is_empty()) {
        return Ok(true);
    }
    Ok(at.iter().any(|r| {
        r.preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
    }))
}

/// The most combinations of degenerate loci of several factors which get a
/// case.
const MAX_COMBINED: usize = 15;

/// The roots of `f` (as [`roots`]) by cases of the parameters, where the
/// formulas of Cardano and Ferrari fail at values of the parameters at which
/// `f` is a polynomial like any other ([`formula_degeneracies`]): on the
/// zeros of the coefficient `p` of the depressed cubic `t**3 + p*t + q`
/// Cardano's cube root may vanish (`0/0`), and the roots are the cube roots of
/// `-q`; on those of the coefficient of degree one of the depressed quartic,
/// Ferrari's square root may vanish, and the quartic is biquadratic. Each case
/// ([`RootsCase`]) holds on the whole of its condition, `Eq(a, v)` for a
/// factor linear in a parameter, `Eq(g, 0)` for another factor `g`; the cases
/// with more equations come first, and the generic one, which is [`roots`]
/// under the inequations of all the others, last. A value of all the
/// parameters at which the generic form is not `0/0` (a cubic whose cube root
/// is not zero there) gets no case. One case, the generic one with the
/// condition `True`, when no formula can fail (`roots_cases`).
pub fn roots_cases(f: &Basic, gens: &[Basic], cubics: bool, quartics: bool) -> PolyResult<Vec<RootsCase>> {
    let _evaluating = crate::core::parameters::evaluating();
    use crate::core::logic::{and_, true_};
    let (generic, (met, formulas)) = recorded(f, gens, cubics, quartics, Vec::new())?;
    if met.is_empty() {
        return Ok(vec![RootsCase {
            condition: true_(),
            roots: generic,
            point: None,
        }]);
    }
    let mut groups: Vec<Vec<Locus>> = Vec::new();
    for (delta, kind) in &met {
        let formula: &[Basic] = formulas.get(delta).map_or(&[], Vec::as_slice);
        let mut kept: Vec<Locus> = Vec::new();
        for locus in loci(delta, *kind)? {
            if let (FormulaKind::Cubic, Some(point)) = (locus.kind, &locus.point) {
                if !fails_at(formula, point)? {
                    continue;
                }
            }
            kept.push(locus);
        }
        if !kept.is_empty() {
            groups.push(kept);
        }
    }
    let mut combinations: Vec<Vec<&Locus>> = vec![Vec::new()];
    for group in &groups {
        let mut extended: Vec<Vec<&Locus>> = Vec::new();
        for c in &combinations {
            for locus in group {
                let mut longer: Vec<&Locus> = c.clone();
                longer.push(locus);
                extended.push(longer);
            }
        }
        combinations.extend(extended);
    }
    let mut chosen: Vec<Vec<&Locus>> = combinations.into_iter().filter(|c| !c.is_empty()).collect();
    if chosen.len() > MAX_COMBINED {
        chosen = groups.iter().flatten().map(|locus| vec![locus]).collect();
    }
    chosen.sort_by_key(|c| std::cmp::Reverse(c.len()));
    let mut cases: Vec<RootsCase> = Vec::new();
    for combination in &chosen {
        let forced: Vec<Basic> = combination.iter().map(|locus| locus.delta.clone()).collect();
        let (mut found, _) = recorded(f, gens, cubics, quartics, forced)?;
        let point: Option<(Basic, Basic)> = match combination.as_slice() {
            [locus] => locus.point.clone(),
            _ => None,
        };
        if let Some(point) = &point {
            found = at_point(&found, point)?;
        }
        let conditions: Vec<Basic> = combination.iter().map(|locus| locus.condition.clone()).collect();
        cases.push(RootsCase {
            condition: and_(&conditions),
            roots: found,
            point,
        });
    }
    let excluded: Vec<Basic> = groups.iter().flatten().map(|locus| locus.excluded.clone()).collect();
    cases.push(RootsCase {
        condition: and_(&excluded),
        roots: generic,
        point: None,
    });
    Ok(cases)
}

/// `roots(..., multiple=True)`: each root repeated by its multiplicity, in
/// SymPy's `ordered` order.
pub fn roots_list(
    f: &Basic,
    gens: &[Basic],
    cubics: bool,
    quartics: bool,
    filter: RootFilter,
) -> PolyResult<Vec<Basic>> {
    Ok(listed(&roots(f, gens, cubics, quartics, filter)?))
}

/// The roots of a polynomial (`_roots` of a `Poly` without generators).
fn roots_impl(
    f: &Poly,
    cubics: bool,
    quartics: bool,
    filter: RootFilter,
    predicate: RootPredicate,
    from_list: bool,
) -> PolyResult<RootsResult> {
    if !f.domain.is_numerical() {
        if let Some(found) = formulas_first(f, &f.as_expr()?, &[])? {
            return filtered(found, filter, predicate, &HashSet::new());
        }
    }
    roots_over_domain(f, cubics, quartics, filter, predicate, from_list)
}

/// `_roots` after the domains solved by [`formulas_first`].
fn roots_over_domain(
    f: &Poly,
    cubics: bool,
    quartics: bool,
    filter: RootFilter,
    predicate: RootPredicate,
    from_list: bool,
) -> PolyResult<RootsResult> {
    let n: i64 = f.degree(0)?;
    if !from_list && f.length() == 2 && n > 2 {
        if let Some(rescaled) = rescaled_binomial(f, cubics, quartics, filter, predicate)? {
            return Ok(rescaled);
        }
    }
    if f.gens.len() > 1 {
        return Err(polys_error(
            PolysErrorKind::PolynomialError,
            "multivariate polynomials are not supported".to_string(),
        ));
    }
    // SymPy renames the generator to Dummy('x0')
    let x: Basic = Dummy::new("x0", &[]).0;
    let gens = std::slice::from_ref(&x);
    let mut renamed: HashMap<Basic, Basic> = HashMap::new();
    renamed.insert(f.gens[0].clone(), x.clone());
    let mut f: Poly = Poly::new(&xreplace_evaluated(&f.as_expr()?, &renamed)?, gens)?;
    if f.is_zero() {
        // as SymPy (for 0 and for coefficients which cancel when they are
        // evaluated)
        return Ok(RootsResult::new());
    }
    let k: u32 = f.monoms()?.iter().map(|m| m[0]).min().unwrap_or(0);
    if k > 0 {
        f = Poly::new(
            &cancel(&mul(&[f.as_expr()?, pow(&x, &int(-i64::from(k)))?])?, &[])?,
            gens,
        )?;
    }
    let mut zeros: RootsResult = RootsResult::new();
    if k > 0 {
        zeros.insert(Basic::zero(), k as usize);
    }
    let (coeff, f) = preprocess_roots(&f)?;
    let mut result: RootsResult = RootsResult::new();
    let mut update = |r: Basic, multiplicity: usize, zeros: &mut RootsResult| {
        if is_zero_number(&r) {
            let total: usize = zeros.get(&Basic::zero()).copied().unwrap_or(0) + multiplicity;
            zeros.insert(Basic::zero(), total);
        }
        let total: usize = result.get(&r).copied().unwrap_or(0) + multiplicity;
        result.insert(r, total);
    };
    if !f.is_ground() {
        if f.degree(0)? == 1 {
            update(roots_linear(&f)?.remove(0), 1, &mut zeros);
        } else if f.length() == 2 {
            let found: Vec<Basic> = if f.degree(0)? == 2 {
                roots_quadratic(&f)?
            } else {
                roots_binomial(&f)?
            };
            for r in found {
                update(r, 1, &mut zeros);
            }
        } else {
            let (_, factors) = Poly::new(&f.as_expr()?, &[])?.factor_list()?;
            if factors.len() == 1 && f.degree(0)? == 2 {
                for r in roots_quadratic(&f)? {
                    update(r, 1, &mut zeros);
                }
            } else if factors.len() == 1 && factors[0].1 == 1 {
                for r in try_decompose(&f, cubics, quartics)? {
                    update(r, 1, &mut zeros);
                }
            } else {
                for (g, m) in factors {
                    // a factor of degree five or more is decomposed, as a single one is (the bug:
                    // roots(expand((x**6 + 6*x**4 + 9*x**2 + 1)*(x**2 - 2))) had only the roots of x**2 - 2)
                    let gx: Poly = Poly::new(&g.as_expr()?, gens)?;
                    let decomposed: bool = gx.degree(0)? > 4 && gx.length() > 2 && !is_cyclotomic(&gx)?;
                    let factor_roots: Vec<Basic> = if decomposed {
                        try_decompose(&gx, cubics, quartics)?
                    } else {
                        try_heuristics(&gx, cubics, quartics)?
                    };
                    for r in factor_roots {
                        update(r, m, &mut zeros);
                    }
                }
            }
        }
    }
    let mut proved: HashSet<Basic> = match filter {
        Some(name @ ("R" | "I")) => counted_on_axis(&result, &f, name == "I")?,
        _ => HashSet::new(),
    };
    if !is_integer_one(&coeff) {
        let mut moved: HashSet<Basic> = HashSet::new();
        for r in &proved {
            moved.insert(mul(&[coeff.clone(), r.clone()])?);
        }
        proved = moved;
        let mut scaled: RootsResult = RootsResult::new();
        for (r, m) in result.iter() {
            scaled.insert(mul(&[coeff.clone(), r.clone()])?, *m);
        }
        result = scaled;
    }
    result = filtered(result, filter, predicate, &proved)?;
    // the zero roots are filtered too (SymPy adds them after the filter:
    // roots(x**3 + x, filter='I') had the root 0, which is not imaginary)
    let zeros: RootsResult = filtered(zeros, filter, predicate, &HashSet::new())?;
    for (r, m) in zeros.iter() {
        result.insert(r.clone(), *m);
    }
    Ok(result)
}

fn is_real_root(r: &Basic) -> PolyResult<bool> {
    let (nn, dd) = crate::core::expr::as_numer_denom(r)?;
    Ok(is_true(&nn, Predicate::real) && is_true(&dd, Predicate::real))
}

/// The number of roots, with multiplicities, of the polynomial with the
/// rational coefficients `dense` (highest degree first, no root 0) on the
/// real axis, or with `imaginary` on the imaginary axis: the real roots of
/// `gcd(A, B)` for `f(i y) = A(y) + i B(y)` (`_on_axis_count`).
fn on_axis_count(dense: &[Rat], imaginary: bool) -> usize {
    let mut g: Vec<Rat> = dense.to_vec();
    if imaginary {
        let n: usize = dense.len() - 1;
        let mut real_part: Vec<Rat> = Vec::new();
        let mut imaginary_part: Vec<Rat> = Vec::new();
        for (i, c) in dense.iter().enumerate() {
            let k: usize = n - i;
            // the coefficient times i**k: 1, i, -1, -i
            let unit: Rat = if k % 4 < 2 { c.clone() } else { -c.clone() };
            if k % 2 == 0 {
                real_part.push(unit);
                imaginary_part.push(Rat::ZERO);
            } else {
                real_part.push(Rat::ZERO);
                imaginary_part.push(unit);
            }
        }
        g = super::euclidtools::dup_qq_gcd(&dup_strip(&real_part, &QQ), &dup_strip(&imaginary_part, &QQ));
    }
    if g.len() < 2 {
        return 0;
    }
    super::rootisolation::dup_isolate_real_roots(&g, None)
        .iter()
        .map(|(_, k)| *k)
        .sum()
}

/// The roots of `result` which the assumptions do not know to be real
/// (with `imaginary`: imaginary), as the cubic formula in the casus
/// irreducibilis gives them (radicals of complex numbers), proved so by
/// counting: when `result` holds all the roots of `f`, which has rational
/// coefficients, and the roots known to be on the axis with those
/// numerically on it are as many as the roots of `f` on the axis (Sturm),
/// the latter are on it, the others being clearly away from it. Empty when
/// this is not so (SymPy keeps only the roots known to be on the axis:
/// `roots(x**3 - 3*x + 1, filter='R')` was empty) (`_counted_on_axis`).
fn counted_on_axis(result: &RootsResult, f: &Poly, imaginary: bool) -> PolyResult<HashSet<Basic>> {
    use crate::core::evalf::{numeric_value, parts, real_int, real_rat, Real};
    let mut open_roots: Vec<(Basic, usize)> = Vec::new();
    let mut known: usize = 0;
    let mut total: usize = 0;
    for (r, m) in result.iter() {
        total += *m;
        let known_on_axis: bool = if imaginary {
            is_true(r, Predicate::imaginary)
        } else {
            is_real_root(r)?
        };
        if known_on_axis {
            known += *m;
        } else {
            open_roots.push((r.clone(), *m));
        }
    }
    if open_roots.is_empty() || total as i64 != f.degree(0)? {
        return Ok(HashSet::new());
    }
    let mut dense: Vec<Rat> = Vec::new();
    for c in f.all_coeffs()? {
        match c.as_rational() {
            Some(v) if c.is_rational_class() => dense.push(v.clone()),
            _ => return Ok(HashSet::new()),
        }
    }
    if !dense.last().is_some_and(|c| !c.is_zero()) {
        return Ok(HashSet::new());
    }
    let on_axis: usize = on_axis_count(&dense, imaginary);
    const PREC: usize = 128;
    let small: Real = real_rat(&rat_from_parts(Int::ONE, Int::from(2).pow(100)), PREC);
    let large: Real = real_rat(&rat_from_parts(Int::ONE, Int::from(2).pow(40)), PREC);
    let absolute = |x: &Real| -> Real { (x * x).sqrt() };
    let mut found: HashSet<Basic> = HashSet::new();
    let mut count: usize = 0;
    for (r, m) in open_roots {
        let Some(value) = numeric_value(&r, PREC) else {
            return Ok(HashSet::new());
        };
        let (a, b) = parts(&value);
        let distance: Real = absolute(if imaginary { &a } else { &b });
        let size: Real = (&a * &a + &b * &b).sqrt();
        let one: Real = real_int(&Int::ONE, PREC);
        let scale: Real = if size > one { size } else { one };
        if distance <= &small * &scale {
            found.insert(r);
            count += m;
        } else if distance < &large * &scale {
            return Ok(HashSet::new());
        }
    }
    Ok(if known + count == on_axis {
        found
    } else {
        HashSet::new()
    })
}

/// The roots kept by `filter` and `predicate` (`proved`: roots proved real,
/// or imaginary, otherwise, kept by the filter `'R'`, or `'I'`)
/// (`_filtered`).
fn filtered(
    result: RootsResult,
    filter: RootFilter,
    predicate: RootPredicate,
    proved: &HashSet<Basic>,
) -> PolyResult<RootsResult> {
    let kept: RootsResult = kept_by_filter(result, filter, proved)?;
    let Some(holds) = predicate else {
        return Ok(kept);
    };
    let mut chosen: RootsResult = RootsResult::new();
    for (r, m) in kept.iter() {
        if holds(r)? {
            chosen.insert(r.clone(), *m);
        }
    }
    Ok(chosen)
}

fn kept_by_filter(result: RootsResult, filter: RootFilter, proved: &HashSet<Basic>) -> PolyResult<RootsResult> {
    let Some(name) = filter.filter(|name| *name != "C") else {
        return Ok(result);
    };
    let mut kept: RootsResult = RootsResult::new();
    for (r, m) in result.iter() {
        let keep: bool = match name {
            "Z" => matches!(
                r.head(),
                Head::Rational {
                    integer_class: true,
                    ..
                }
            ),
            "Q" => r.as_rational().is_some(),
            "R" => proved.contains(r) || is_real_root(r)?,
            "I" => proved.contains(r) || is_true(r, Predicate::imaginary),
            _ => return Err(value_error(format!("Invalid filter: {}", name))),
        };
        if keep {
            kept.insert(r.clone(), *m);
        }
    }
    Ok(kept)
}

/// The roots of a polynomial in one symbol whose coefficients are not in
/// `ZZ`, `QQ` or a polynomial ring over them, when all of them are found:
/// with Gaussian coefficients (SymPy's `ZZ_I`) from the factorisation over
/// `QQ(I)` ([`number_field_roots`]), with other coefficients (SymPy's `EX`)
/// by the formulas of [`ex_roots`], each followed by the other when it
/// fails. `None` when there is no single symbol or some roots are missing
/// (the caller keeps its `CoercionFailed`) (`_algebraic_roots`).
fn algebraic_roots(e: &Basic, gens: &[Basic]) -> PolyResult<Option<RootsResult>> {
    if gens.len() > 1 {
        return Ok(None);
    }
    let x: Basic = match gens.first() {
        Some(x) => x.clone(),
        None => {
            let symbols: Vec<Basic> = e.free_symbols().into_iter().collect();
            if symbols.len() != 1 {
                return Ok(None);
            }
            symbols[0].clone()
        }
    };
    if !x.is_symbol() {
        return Ok(None);
    }
    let terms = match decompose_with_gens(e, std::slice::from_ref(&x)) {
        Ok(terms) => terms,
        Err(PolyError::Polys(PolysErrorKind::PolynomialError, _)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut n: Option<u32> = None;
    for (m, cs) in &terms {
        if !is_zero_coefficient(&add(cs)?)? {
            n = n.max(Some(m[0]));
        }
    }
    let Some(n) = n else { return Ok(None) };
    type Method = fn(&Basic, &Basic) -> PolyResult<Option<RootsResult>>;
    let mut methods: [Method; 2] = [number_field_roots, ex_roots_counted];
    if algebraic_atoms(e) != [Basic::imaginary_unit()] {
        methods.reverse();
    }
    for method in methods {
        if let Some(found) = method(e, &x)? {
            if found.values().sum::<usize>() == n as usize {
                return Ok(Some(found));
            }
        }
    }
    Ok(None)
}

/// [`ex_roots`] with multiplicities; `None` without a formula
/// (`_ex_roots_counted`).
fn ex_roots_counted(e: &Basic, x: &Basic) -> PolyResult<Option<RootsResult>> {
    let listed: Vec<Basic> = match ex_roots(e, x) {
        Ok(listed) => listed,
        Err(PolyError::NotImplemented(_) | PolyError::Value(_)) => return Ok(None),
        Err(error) if outside_number_field(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut result: RootsResult = RootsResult::new();
    for r in listed {
        let total: usize = result.get(&r).copied().unwrap_or(0) + 1;
        result.insert(r, total);
    }
    Ok(Some(result))
}

/// The roots from the factorisation over the number field of the algebraic
/// coefficients: the factors of degree one to four by the formulas, the
/// binomials by [`binomial`], none from the other factors; `None` when a
/// coefficient is not an algebraic number (`_number_field_roots`).
fn number_field_roots(e: &Basic, x: &Basic) -> PolyResult<Option<RootsResult>> {
    use super::domains::domain::Domain;
    let (field, factors) = match super::numberfieldpolys::ext_univariate_factors(e, x, &[]) {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(error) if outside_number_field(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    let k = &field.field;
    let mut result: RootsResult = RootsResult::new();
    for (g, multiplicity) in &factors {
        let n: usize = g.len() - 1;
        let found: Vec<Basic> = if n == 1 {
            vec![field.expr(&k.neg(&g[1]))?]
        } else if g[1..n].iter().all(|c| c.is_empty()) {
            binomial(n as i64, &int(1), &field.expr(&g[n])?)?
        } else if n == 2 {
            let (b, c) = (&g[1], &g[2]);
            let d = k.sub(&k.mul(b, b), &k.mul(&k.from_int(4), c));
            let minus_half_b: Basic = mul(&[q(-1, 2), field.expr(b)?])?;
            let root: Basic = mul(&[Basic::half(), sqrt_taken(&field.expr(&d)?)?])?;
            vec![add(&[minus_half_b.clone(), neg(&root)?])?, add(&[minus_half_b, root])?]
        } else if n == 3 {
            field_cubic(&field, g)?
        } else if n == 4 {
            field_quartic(&field, g)?
        } else {
            Vec::new()
        };
        for r in found {
            let total: usize = result.get(&r).copied().unwrap_or(0) + multiplicity;
            result.insert(r, total);
        }
    }
    Ok(Some(result))
}

/// The roots of the monic cubic `g = x**3 + b x**2 + c x + d` over the
/// number field (an irreducible factor with `I` or radicals in its
/// coefficients, which [`roots_cubic`] does not take: its `Poly` has no such
/// domain) by Cardano's formula `-(b + u C + D0/(u C))/3`, `D0 = b**2 - 3 c`,
/// `D1 = 2 b**3 - 9 b c + 27 d`, `C` a cube root of
/// `(D1 + sqrt(D1**2 - 4 D0**3))/2` and `u` the cube roots of 1. `D0` and
/// `D1` are computed in the field, so that their zero tests are exact; the
/// formula holds for every choice of the square root and of the cube root as
/// long as `C` is not 0, which it is only for `D0 = 0` (`C` is then a cube
/// root of `D1`) (`_field_cubic`).
fn field_cubic(field: &NumberField, g: &[AlgebraicElement]) -> PolyResult<Vec<Basic>> {
    use super::domains::domain::Domain;
    let k = &field.field;
    let (b, c, d) = (&g[1], &g[2], &g[3]);
    let bb = k.mul(b, b);
    let d0 = k.sub(&bb, &k.mul(&k.from_int(3), c));
    let d1 = k.add(
        &k.sub(
            &k.mul(&k.from_int(2), &k.mul(&bb, b)),
            &k.mul(&k.from_int(9), &k.mul(b, c)),
        ),
        &k.mul(&k.from_int(27), d),
    );
    let b_expr: Basic = field.expr(b)?;
    let minus_third: Basic = q(-1, 3);
    let big_c: Basic = if k.is_zero(&d0) {
        if k.is_zero(&d1) {
            return Ok(vec![mul(&[minus_third, b_expr])?; 3]);
        }
        root(&field.expr(&d1)?, 3)?
    } else {
        let discriminant = k.sub(&k.mul(&d1, &d1), &k.mul(&k.from_int(4), &k.mul(&d0, &k.mul(&d0, &d0))));
        let sum: Basic = add(&[field.expr(&d1)?, sqrt(&field.expr(&discriminant)?)?])?;
        root(&mul(&[Basic::half(), sum])?, 3)?
    };
    let d0_expr: Basic = field.expr(&d0)?;
    let turn: Basic = mul(&[Basic::half(), sqrt(&int(3))?, Basic::imaginary_unit()])?;
    let units: [Basic; 3] = [int(1), add(&[q(-1, 2), turn.clone()])?, add(&[q(-1, 2), neg(&turn)?])?];
    let mut found: Vec<Basic> = Vec::new();
    for u in &units {
        let uc: Basic = mul(&[u.clone(), big_c.clone()])?;
        let last: Basic = mul(&[d0_expr.clone(), inverse(&uc)?])?;
        found.push(mul(&[minus_third.clone(), add(&[b_expr.clone(), uc, last])?])?);
    }
    Ok(found)
}

/// The roots of the monic quartic `g = x**4 + b x**3 + c x**2 + d x + e` over
/// the number field (see [`field_cubic`]) by Ferrari's method: with
/// `x = y - b/4` it is `y**4 + p y**2 + q y + r`; for `q = 0` a quadratic in
/// `y**2`, otherwise, for a root `m` of the resolvent
/// `m**3 + p m**2 + (p**2/4 - r) m - q**2/8` (not 0: their product is
/// `q**2/8`) and `s = sqrt(2 m)`, the product of
/// `y**2 - s y + p/2 + m + q/(2 s)` and `y**2 + s y + p/2 + m - q/(2 s)`.
/// Every choice of `m` and of the square roots gives the four roots; `m` is
/// the first whose roots have reliable numerical values among the positive
/// roots of the resolvent written with real radicals when the field is real
/// ([`real_resolvent_roots`]), then its roots by [`roots`], the simplest
/// first (one in the field when it has one), or by Cardano's formula when
/// that fails (`_field_quartic`).
fn field_quartic(field: &NumberField, g: &[AlgebraicElement]) -> PolyResult<Vec<Basic>> {
    use super::domains::domain::Domain;
    let k = &field.field;
    let (b, c, d, e) = (&g[1], &g[2], &g[3], &g[4]);
    let scaled = |n: i64, m: i64, a: &AlgebraicElement| k.mul(&k.from_rational(&rat(n, m)), a);
    let bb = k.mul(b, b);
    let p = k.sub(c, &scaled(3, 8, &bb));
    let qq = k.add(&k.sub(d, &scaled(1, 2, &k.mul(b, c))), &scaled(1, 8, &k.mul(&bb, b)));
    let r = k.sub(
        &k.add(&k.sub(e, &scaled(1, 4, &k.mul(b, d))), &scaled(1, 16, &k.mul(&bb, c))),
        &scaled(3, 256, &k.mul(&bb, &bb)),
    );
    let shift: Basic = mul(&[q(-1, 4), field.expr(b)?])?;
    let p_expr: Basic = field.expr(&p)?;
    if k.is_zero(&qq) {
        let inner: Basic = sqrt(&field.expr(&k.sub(&k.mul(&p, &p), &k.mul(&k.from_int(4), &r)))?)?;
        let minus_p: Basic = neg(&p_expr)?;
        let mut found: Vec<Basic> = Vec::new();
        for z in [add(&[minus_p.clone(), inner.clone()])?, add(&[minus_p, neg(&inner)?])?] {
            let y: Basic = sqrt(&mul(&[Basic::half(), z])?)?;
            found.push(add(&[y.clone(), shift.clone()])?);
            found.push(add(&[neg(&y)?, shift.clone()])?);
        }
        return Ok(found);
    }
    let resolvent: Vec<AlgebraicElement> = vec![
        k.one(),
        p.clone(),
        k.sub(&scaled(1, 4, &k.mul(&p, &p)), &r),
        k.neg(&scaled(1, 8, &k.mul(&qq, &qq))),
    ];
    let z: Basic = Dummy::new("z", &[]).0;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, coefficient) in resolvent.iter().enumerate() {
        terms.push(mul(&[field.expr(coefficient)?, pow(&z, &int(3 - i as i64))?])?);
    }
    let mut candidates: Vec<Basic> = Vec::new();
    match roots(&add(&terms)?, std::slice::from_ref(&z), true, true, None) {
        Ok(found) => {
            if found.values().sum::<usize>() == 3 {
                let mut simplest: Vec<(usize, Basic)> = found
                    .iter()
                    .map(|(u, _)| (u.to_string().chars().count(), u.clone()))
                    .collect();
                simplest.sort();
                candidates = simplest.into_iter().map(|(_, u)| u).collect();
            }
        }
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {}
        Err(error) if outside_number_field(&error) => {}
        Err(error) => return Err(error),
    }
    if candidates.is_empty() {
        candidates = field_cubic(field, &resolvent)?;
    }
    let mut all: Vec<Basic> = real_resolvent_roots(field, &resolvent)?;
    all.append(&mut candidates);
    let q_expr: Basic = field.expr(&qq)?;
    let half: Basic = Basic::half();
    let ferrari = |m: &Basic| -> PolyResult<Vec<Basic>> {
        let s: Basic = sqrt(&mul(&[int(2), m.clone()])?)?;
        let base: Basic = add(&[mul(&[int(-2), m.clone()])?, mul(&[int(-2), p_expr.clone()])?])?;
        let twisted: Basic = mul(&[int(2), q_expr.clone(), inverse(&s)?])?;
        let plus: Basic = sqrt(&add(&[base.clone(), neg(&twisted)?])?)?;
        let minus: Basic = sqrt(&add(&[base, twisted])?)?;
        let minus_s: Basic = neg(&s)?;
        let mut found: Vec<Basic> = Vec::new();
        for pair in [
            [s.clone(), plus.clone()],
            [s, neg(&plus)?],
            [minus_s.clone(), minus.clone()],
            [minus_s, neg(&minus)?],
        ] {
            found.push(add(&[mul(&[half.clone(), add(&pair)?])?, shift.clone()])?);
        }
        Ok(found)
    };
    // every root m gives the roots exactly; the first whose roots have a
    // reliable numerical value (a root m with a rounding error in the
    // imaginary part of a real value puts the square roots of the formula
    // on their cut when the coefficients are real: x**4 + (3 - sqrt(2))*x**3
    // + (3 - 2*sqrt(2))*x - sqrt(3) + 3)
    for m in &all {
        let found: Vec<Basic> = ferrari(m)?;
        if evaluable_roots(field, g, &found)? {
            return Ok(found);
        }
    }
    ferrari(&all[0])
}

/// The positive roots of a monic cubic over a real number field (the
/// resolvent of [`field_quartic`], which has one) written with real radicals,
/// without the rounding errors in the imaginary part that Cardano's formula
/// leaves in a real root: with `m = t - a/3` the cubic is `t**3 + P t + Q`;
/// for `Q**2/4 + P**3/27 < 0` (three real roots)
/// `t = 2 sqrt(-P/3) cos(acos(3 Q/(2 P) sqrt(-3/P))/3 - 2 pi k/3)`, otherwise
/// `t = u + v` with the real cube roots `u, v` of
/// `-Q/2 +- sqrt(Q**2/4 + P**3/27)`. Nothing for a field which is not real
/// (`_real_resolvent_roots`).
fn real_resolvent_roots(field: &NumberField, cubic: &[AlgebraicElement]) -> PolyResult<Vec<Basic>> {
    use super::domains::domain::Domain;
    use crate::functions::elementary::inverse::acos;
    use crate::functions::elementary::trigonometric::cos;
    use crate::numeric::reliable_complex;
    if field.atoms.iter().any(|atom| !is_true(atom, Predicate::extended_real)) {
        return Ok(Vec::new());
    }
    let k = &field.field;
    let (a, b, c) = (&cubic[1], &cubic[2], &cubic[3]);
    let aa = k.mul(a, a);
    let third = k.from_rational(&rat(1, 3));
    let p = k.sub(b, &k.mul(&third, &aa));
    let qq = k.add(
        &k.sub(
            &k.mul(&k.from_rational(&rat(2, 27)), &k.mul(&aa, a)),
            &k.mul(&third, &k.mul(a, b)),
        ),
        c,
    );
    let delta = k.add(
        &k.mul(&k.from_rational(&rat(1, 4)), &k.mul(&qq, &qq)),
        &k.mul(&k.from_rational(&rat(1, 27)), &k.mul(&p, &k.mul(&p, &p))),
    );
    let Some((sign, _)) = reliable_complex(&field.expr(&delta)?, 30, &[]) else {
        return Ok(Vec::new());
    };
    let (p_expr, q_expr) = (field.expr(&p)?, field.expr(&qq)?);
    let mut ts: Vec<Basic> = Vec::new();
    if !k.is_zero(&delta) && sign < 0.0 {
        // (P < 0 then)
        let rho: Basic = mul(&[int(2), sqrt(&mul(&[q(-1, 3), p_expr.clone()])?)?])?;
        let angle: Basic = acos(&mul(&[
            q(3, 2),
            q_expr,
            inverse(&p_expr)?,
            sqrt(&mul(&[int(-3), inverse(&p_expr)?])?)?,
        ])?)?;
        for j in 0..3i64 {
            let turned: Basic = add(&[mul(&[q(1, 3), angle.clone()])?, mul(&[q(-2 * j, 3), Basic::pi()])?])?;
            ts.push(mul(&[rho.clone(), cos(&turned)?])?);
        }
    } else {
        let root_delta: Basic = sqrt(&field.expr(&delta)?)?;
        let half_q: Basic = mul(&[q(-1, 2), q_expr])?;
        let mut t: Basic = int(0);
        for v in [
            add(&[half_q.clone(), root_delta.clone()])?,
            add(&[half_q, neg(&root_delta)?])?,
        ] {
            let Some((value, _)) = reliable_complex(&v, 30, &[]) else {
                return Ok(Vec::new());
            };
            if value > 0.0 {
                t = add(&[t, root(&v, 3)?])?;
            } else if value < 0.0 {
                t = add(&[t, neg(&root(&neg(&v)?, 3)?)?])?;
            }
        }
        ts.push(t);
    }
    let shift: Basic = mul(&[q(-1, 3), field.expr(a)?])?;
    let mut found: Vec<Basic> = Vec::new();
    for t in ts {
        let m: Basic = add(&[t, shift.clone()])?;
        if reliable_complex(&m, 30, &[]).is_some_and(|(re, _)| re > 0.0) {
            found.push(m);
        }
    }
    Ok(found)
}

/// Whether the roots `found` of `g` (over the number field) have reliable
/// numerical values (30 digits) which are roots of `g` and are different from
/// each other (`_evaluable_roots`).
fn evaluable_roots(field: &NumberField, g: &[AlgebraicElement], found: &[Basic]) -> PolyResult<bool> {
    use crate::numeric::reliable_complex;
    let size_of = |z: &(f64, f64)| z.0.hypot(z.1);
    let mut coefficients: Vec<(f64, f64)> = Vec::new();
    for element in g {
        let Some(number) = reliable_complex(&field.expr(element)?, 30, &[]) else {
            return Ok(false);
        };
        coefficients.push(number);
    }
    let scale: f64 = coefficients.iter().map(size_of).fold(1.0, f64::max);
    let mut values: Vec<(f64, f64)> = Vec::new();
    for r in found {
        let Some(value) = reliable_complex(r, 30, &[]) else {
            return Ok(false);
        };
        let mut residual: (f64, f64) = (0.0, 0.0);
        for c in &coefficients {
            residual = (
                residual.0 * value.0 - residual.1 * value.1 + c.0,
                residual.0 * value.1 + residual.1 * value.0 + c.1,
            );
        }
        let bound: f64 = 1e-9 * scale * size_of(&value).max(1.0).powi(coefficients.len() as i32 - 1);
        if size_of(&residual) > bound {
            return Ok(false);
        }
        values.push(value);
    }
    let size: f64 = values.iter().map(size_of).fold(1.0, f64::max);
    Ok(values.iter().enumerate().all(|(i, u)| {
        values[i + 1..]
            .iter()
            .all(|v| size_of(&(u.0 - v.0, u.1 - v.1)) > 1e-9 * size)
    }))
}

/// SymPy's check for `c*gen**m - foo**n`: the integer powers of sums in
/// the constant replaced by positive dummies (`_rescaled_binomial`).
fn rescaled_binomial(
    f: &Poly,
    cubics: bool,
    quartics: bool,
    filter: RootFilter,
    predicate: RootPredicate,
) -> PolyResult<Option<RootsResult>> {
    if f.gens.len() != 1 {
        // (the caller, or the call for the replaced polynomial, refuses several generators)
        return Ok(None);
    }
    let (con, dep) = as_independent(&f.as_expr()?, &f.gens[0], true)?;
    let fcon: Basic = neg(&factor(&neg(&con)?, &[], false, true)?)?;
    if fcon == con {
        return Ok(None);
    }
    let factors: Vec<Basic> = if fcon.is_mul() {
        fcon.args().to_vec()
    } else {
        vec![fcon.clone()]
    };
    let mut bases: Vec<(Basic, Basic)> = Vec::new();
    for i in factors {
        if i.is_pow() {
            let (b, e) = crate::core::expr::as_base_exp(&i)?;
            if matches!(
                e.head(),
                Head::Rational {
                    integer_class: true,
                    ..
                }
            ) && b.is_add()
            {
                bases.push((b, Dummy::new("Dummy", &[(Predicate::positive, true)]).0));
            }
        }
    }
    if bases.is_empty() {
        return Ok(None);
    }
    let rule: HashMap<Basic, Basic> = bases.iter().cloned().collect();
    let replaced: Basic = xreplace_evaluated(&add(&[dep, fcon])?, &rule)?;
    let inner: RootsResult = roots_impl(
        &Poly::new(&replaced, &f.gens)?,
        cubics,
        quartics,
        filter,
        predicate,
        false,
    )?;
    let back: HashMap<Basic, Basic> = bases.into_iter().map(|(b, d)| (d, b)).collect();
    let mut out: RootsResult = RootsResult::new();
    for (r, m) in inner.iter() {
        let restored: Basic = xreplace_evaluated(r, &back)?;
        out.insert(
            crate::core::exprtools::factor_terms(&restored, false, false, false, true)?,
            *m,
        );
    }
    Ok(Some(out))
}

fn try_decompose(f: &Poly, cubics: bool, quartics: bool) -> PolyResult<Vec<Basic>> {
    let parts: Vec<Poly> = decompose(f)?;
    let trigonometric: Option<Vec<Basic>> = if parts.len() > 1 && cubics {
        trigonometric_cubic(&parts[0])?
    } else {
        None
    };
    let mut found: Vec<Basic> = match trigonometric {
        Some(found) => found,
        None => try_heuristics(&parts[0], cubics, quartics)?,
    };
    let outer_degree: i64 = parts[0].degree(0)?;
    for g in &parts[1..] {
        let previous: Vec<Basic> = std::mem::take(&mut found);
        for r in previous {
            let shifted: Basic = add(&[g.as_expr()?, neg(&r)?])?;
            match Poly::new(&shifted, std::slice::from_ref(&f.gens[0])) {
                Ok(h) if !h.is_ex() => found.extend(try_heuristics(&h, cubics, quartics)?),
                // (over EX: an algebraic root r, its number field below)
                Ok(_) | Err(PolyError::Polys(PolysErrorKind::CoercionFailed, _)) => {
                    // a root of a cubic with I (Cardano's complex roots) or a cosine (the casus irreducibilis)
                    // under a binomial: its n-th roots directly (the roots of a quadratic keep the path
                    // below, which denests sqrt(1/2 + sqrt(3)*I/2) for x**4 - x**2 + 1)
                    let cubic_root: bool = outer_degree >= 3
                        && r.preorder().iter().any(|n| {
                            matches!(n.head(), Head::ImaginaryUnit) || n.is_function(crate::core::basic::Function::Cos)
                        });
                    if cubic_root {
                        if let Some(direct) = binomial_shifted(g, &r)? {
                            found.extend(direct);
                            continue;
                        }
                    }
                    // an irrational or complex root r of the outer part: the
                    // roots of h - r over the number field of r (the bug: a
                    // NotImplementedError for a cubic h, x**6 + 2*x**4 + 2*x**3 +
                    // x**2 + 2*x - 1 = (x**3 + x + 1)**2 - 2), the formulas over
                    // EX when r is not an algebraic number
                    let algebraic: Option<RootsResult> = if f.gens[0].is_symbol() {
                        algebraic_roots(&shifted, std::slice::from_ref(&f.gens[0]))?
                    } else {
                        None
                    };
                    match algebraic {
                        Some(algebraic) => {
                            for (r2, k) in algebraic.iter() {
                                found.extend(std::iter::repeat(r2.clone()).take(*k));
                            }
                        }
                        None => found.extend(ex_heuristics(&shifted, &f.gens[0])?),
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }
    Ok(found)
}

/// The roots of a cubic with rational coefficients and three distinct real
/// roots (the casus irreducibilis) as cosines,
/// `2*sqrt(-P/3)*cos(acos(3*Q/(2*P)*sqrt(-3/P))/3 - 2*pi*k/3) - b/(3*a)` for
/// the depressed cubic `t**3 + P*t + Q`: real expressions, whose radicals keep
/// reliable values (Cardano's complex cube roots, real only up to a rounding
/// error, put the square root of a negative root on its cut); `None` for
/// another cubic (`_trigonometric_cubic`).
fn trigonometric_cubic(f: &Poly) -> PolyResult<Option<Vec<Basic>>> {
    use crate::functions::elementary::inverse::acos;
    use crate::functions::elementary::trigonometric::cos;
    if f.degree(0)? != 3 || !numerical(f) {
        return Ok(None);
    }
    let listed: Vec<Basic> = f.all_coeffs()?;
    let Some(values) = listed
        .iter()
        .map(|c| c.as_rational().cloned())
        .collect::<Option<Vec<Rat>>>()
    else {
        return Ok(None);
    };
    let n = |k: i64| rat(k, 1);
    let (a, b, c, d) = (&values[0], &values[1], &values[2], &values[3]);
    let big_p: Rat = (n(3) * a * c - b * b) / (n(3) * a * a);
    let big_q: Rat = (n(2) * b * b * b - n(9) * a * b * c + n(27) * a * a * d) / (n(27) * a * a * a);
    if n(4) * &big_p * &big_p * &big_p + n(27) * &big_q * &big_q >= Rat::ZERO {
        return Ok(None);
    }
    let rho: Basic = mul(&[int(2), sqrt(&Basic::from_rational(&big_p / n(-3)))?])?;
    let angle: Basic = acos(&mul(&[
        Basic::from_rational(n(3) * &big_q / (n(2) * &big_p)),
        sqrt(&Basic::from_rational(n(-3) / &big_p))?,
    ])?)?;
    let shift: Basic = Basic::from_rational(b / (n(-3) * a));
    let mut out: Vec<Basic> = Vec::new();
    for k in 0..3i64 {
        let turned: Basic = add(&[
            mul(&[q(1, 3), angle.clone()])?,
            mul(&[Basic::from_rational(rat(-2 * k, 3)), Basic::pi()])?,
        ])?;
        out.push(add(&[mul(&[rho.clone(), cos(&turned)?])?, shift.clone()])?);
    }
    Ok(Some(out))
}

/// The roots of `g - r` for a binomial `g = a x**n + c` and a root `r` of the
/// outer part of a decomposition which is not rational: the principal `n`-th
/// root of `(r - c)/a` times the `n`-th roots of unity, without the expansion
/// of that root in real and imaginary parts of [`binomial`]
/// (`roots(x**6 + 6*x**4 + 9*x**2 + 1)` took 25 s for the real and imaginary
/// parts of the square roots of the roots of its cubic in `x**2`); `None` for
/// another `g` or a rational `r` (`_binomial_shifted`).
fn binomial_shifted(g: &Poly, r: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::functions::elementary::exponential::exp;
    let n: i64 = g.degree(0)?;
    if r.is_rational_class() || n < 2 || g.monoms()?.iter().any(|m| m[0] != 0 && i64::from(m[0]) != n) {
        return Ok(None);
    }
    let radicand: Basic = mul(&[add(&[r.clone(), neg(&g.nth(&[0])?)?])?, inverse(&g.nth(&[n as u32])?)?])?;
    // a negative real radicand (the trigonometric roots of a cubic) is not put on the cut of the root:
    // |radicand|**(1/n) times the n-th roots of -1
    let negative: bool = is_true(&radicand, Predicate::extended_real)
        && crate::numeric::reliable_complex(&radicand, 30, &[]).is_some_and(|(re, _)| re < 0.0);
    let alpha: Basic = root(&if negative { neg(&radicand)? } else { radicand }, n)?;
    let mut result: Vec<Basic> = Vec::new();
    for k in 0..n {
        let turns: i64 = if negative { 2 * k + 1 } else { 2 * k };
        let zeta: Basic = expand_complex(&exp(&mul(&[
            int(turns),
            Basic::imaginary_unit(),
            Basic::pi(),
            q(1, n),
        ])?)?)?;
        // the radicand is not expanded: an expanded copy of a real radicand written with complex cube roots
        // evaluated with an imaginary part of the other sign, and its square root on the other branch
        result.push(mul(&[alpha.clone(), zeta])?);
    }
    Ok(Some(result))
}

/// `_try_heuristics` over `EX` for monomials and binomials (`_ex_heuristics`).
fn ex_heuristics(e: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let mut coefficients: BTreeMap<u32, Basic> = BTreeMap::new();
    for (m, cs) in decompose_with_gens(e, std::slice::from_ref(x))? {
        let c: Basic = add(&cs)?;
        if !is_zero_coefficient(&c)? {
            coefficients.insert(m[0], c);
        }
    }
    let n: u32 = coefficients.keys().max().copied().unwrap_or(0);
    if n == 0 {
        return Ok(Vec::new());
    }
    if coefficients.len() == 1 {
        return Ok(vec![Basic::zero(); n as usize]);
    }
    if coefficients.len() == 2 && coefficients.contains_key(&0) && n >= 2 {
        return binomial(i64::from(n), &coefficients[&n], &coefficients[&0]);
    }
    let all: Vec<Basic> = (0..=n)
        .rev()
        .map(|k| coefficients.get(&k).cloned().unwrap_or_else(Basic::zero))
        .collect();
    ex_formulas(all)
}

/// The roots, with repetitions, of a polynomial in `x` whose coefficients
/// are expressions of any kind (SymPy's `roots` over `EX`): a monomial, a
/// binomial, and the formulas of [`ex_formulas`] (`ex_roots`).
pub fn ex_roots(e: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    ex_heuristics(e, x)
}

fn ex_zero(e: &Basic) -> PolyResult<bool> {
    use crate::polys::domains::Domain;
    let k = crate::polys::domains::EX;
    Ok(k.is_zero(&k.normal(e)?))
}

fn simplified(e: &Basic) -> PolyResult<Basic> {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}

// PORTED FROM SYMPY: sympy/polys/polyroots.py:roots._try_heuristics, roots_linear, roots_quadratic (over EX)
/// The roots by the formulas of `_try_heuristics` over `EX`: a root `-1`
/// or `1` divided out, then a linear or a quadratic factor; nothing from a
/// degree five or more; `NotImplemented` for a cubic or a quartic
/// (`_ex_formulas`).
fn ex_formulas(mut c: Vec<Basic>) -> PolyResult<Vec<Basic>> {
    let k = crate::polys::domains::EX;
    let mut result: Vec<Basic> = Vec::new();
    for i in [-1i64, 1] {
        let len: usize = c.len();
        let terms: Vec<Basic> = c
            .iter()
            .enumerate()
            .map(|(kk, ci)| mul(&[ci.clone(), pow(&int(i), &int((len - 1 - kk) as i64))?]))
            .collect::<PolyResult<_>>()?;
        if ex_zero(&add(&terms)?)? {
            let mut quotient: Vec<Basic> = Vec::new();
            let mut carry: Basic = Basic::zero();
            for ci in &c[..len - 1] {
                carry = k.normal(&add(&[ci.clone(), mul(&[int(i), carry])?])?)?;
                quotient.push(carry.clone());
            }
            c = quotient;
            result.push(int(i));
            break;
        }
    }
    let n: usize = c.len().saturating_sub(1);
    if n == 1 {
        result.push(cancel(&mul(&[int(-1), c[1].clone(), pow(&c[0], &int(-1))?])?, &[])?);
        return Ok(result);
    }
    if n >= 5 || n == 0 {
        return Ok(result);
    }
    if n != 2 {
        return Err(PolyError::NotImplemented(format!(
            "the formulas of degree {} over EX are not ported",
            n
        )));
    }
    let (a, b, cc) = (c[0].clone(), c[1].clone(), c[2].clone());
    let (mut r0, mut r1): (Basic, Basic);
    if ex_zero(&cc)? {
        r0 = Basic::zero();
        r1 = simplified(&mul(&[int(-1), b, pow(&a, &int(-1))?])?)?;
    } else if ex_zero(&b)? {
        let big_r: Basic = sqrt_taken(&simplified(&mul(&[int(-1), cc, pow(&a, &int(-1))?])?)?)?;
        r0 = mul(&[int(-1), big_r.clone()])?;
        r1 = big_r;
    } else {
        let d: Basic = simplified(&add(&[pow(&b, &int(2))?, mul(&[int(-4), a.clone(), cc])?])?)?;
        let big_a: Basic = mul(&[int(2), a.clone()])?;
        let big_b: Basic = simplified(&mul(&[int(-1), b, pow(&big_a, &int(-1))?])?)?;
        let big_d: Basic = crate::core::exprtools::factor_terms(
            &mul(&[sqrt_taken(&d)?, pow(&big_a, &int(-1))?])?,
            false,
            false,
            false,
            true,
        )?;
        r0 = add(&[big_b.clone(), mul(&[int(-1), big_d.clone()])?])?;
        r1 = add(&[big_b, big_d])?;
        if crate::core::expr::is_true(&a, crate::core::assumptions::Predicate::negative) {
            std::mem::swap(&mut r0, &mut r1);
        } else {
            r0 = expand_2arg(&r0)?;
            r1 = expand_2arg(&r1)?;
        }
    }
    result.push(cancel(&r0, &[])?);
    result.push(cancel(&r1, &[])?);
    Ok(result)
}

fn try_heuristics(f: &Poly, cubics: bool, quartics: bool) -> PolyResult<Vec<Basic>> {
    if f.is_ground() {
        return Ok(Vec::new());
    }
    if f.length() == 1 {
        return Ok(vec![Basic::zero(); f.degree(0)? as usize]);
    }
    let cancelled = |rs: Vec<Basic>| -> PolyResult<Vec<Basic>> {
        let mut out: Vec<Basic> = Vec::new();
        for r in rs {
            out.push(cancel(&r, &[])?);
        }
        Ok(out)
    };
    if f.length() == 2 {
        if f.degree(0)? == 1 {
            return cancelled(roots_linear(f)?);
        }
        return roots_binomial(f);
    }
    let mut result: Vec<Basic> = Vec::new();
    let x: Basic = f.gens[0].clone();
    let mut f: Poly = f.clone();
    for i in [-1, 1] {
        if let PolyOrExpr::Expr(value) = f.eval(0, &int(i))? {
            if is_zero_number(&value) {
                f = f.exquo(&Poly::new(&add(&[x.clone(), int(-i)])?, std::slice::from_ref(&x))?)?;
                result.push(int(i));
                break;
            }
        }
    }
    let n: i64 = f.degree(0)?;
    if n == 1 {
        result.extend(cancelled(roots_linear(&f)?)?);
    } else if n == 2 {
        result.extend(cancelled(roots_quadratic(&f)?)?);
    } else if is_cyclotomic(&f)? {
        result.extend(roots_cyclotomic(&f)?);
    } else if n == 3 && cubics {
        result.extend(roots_cubic(&f)?);
    } else if n == 4 && quartics {
        result.extend(roots_quartic(&f)?);
    }
    Ok(result)
}

/// The components of the functional decomposition (`_decompose`).
pub(crate) fn decompose_parts(f: &Poly) -> PolyResult<Vec<Poly>> {
    decompose(f)
}

/// Whether `f` is cyclotomic (`_is_cyclotomic`).
pub(crate) fn is_cyclotomic_poly(f: &Poly) -> PolyResult<bool> {
    is_cyclotomic(f)
}
