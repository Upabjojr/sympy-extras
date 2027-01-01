//! Port of `sympy_extras/solvers/isolation.py`: the real roots of
//! transcendental functions of one variable isolated exactly, each
//! enclosed in an interval with rational ends containing no other root
//! (`TranscendentalRoot`, `Head::TranscendentalRoot` with the arguments
//! `(f, x, a, b)`); the roots of the derivative first (Rolle's theorem),
//! the signs certified by interval arithmetic or exact evaluation. On a
//! bounded interval, a rational function of the sines and cosines of
//! multiples of one linear argument has its roots exact, through the
//! half-angle substitution: the real roots of a polynomial over a field of
//! square roots, from those of its norm over the rationals (`4*atan(r)` for
//! `cos(x/2)*cos(x + pi/4)*cot(x/2) = 2`).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::assumptions::analysis::{
    between, certified_compare, certified_sign, continuous_on, endpoint_value, finite_zeros, has_discrete_zeros,
    pieces, sign_on, sorted_constants,
};
use crate::assumptions::intervals::{evaluate, interval_sign, PrecisionGuard};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::evalf::to_float;
use crate::core::expr::is;
use crate::core::function::{expand_default, xreplace_evaluated};
use crate::error::{value_error, PolyError, PolyResult};
use crate::numbers::*;
use crate::polys::polytools::Poly;
use crate::sets::sets::{interval, interval_parts};
use crate::solvers::transcendental::{polynomialize, rewrite, Family};

type R = PolyResult<Basic>;

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn number(r: &Rat) -> Basic {
    Basic::from_rational(r.clone())
}
fn is_root(e: &Basic) -> bool {
    matches!(e.head(), Head::TranscendentalRoot)
}
fn rat_of(e: &Basic) -> Rat {
    e.as_rational().cloned().expect("a rational end")
}
fn pow2(k: usize) -> Rat {
    Rat::from(Int::ONE << k)
}

// -- the root objects

/// The parts `(f, x, lower, upper)` of a root object.
pub fn parts(e: &Basic) -> (Basic, Basic, Rat, Rat) {
    (
        e.args()[0].clone(),
        e.args()[1].clone(),
        rat_of(&e.args()[2]),
        rat_of(&e.args()[3]),
    )
}

/// A real root of `f` isolated in `(a, b)`: the signs at the ends are
/// checked opposite (`TranscendentalRoot`).
pub fn root(f: &Basic, x: &Basic, a: &Rat, b: &Rat) -> R {
    if !x.is_symbol() {
        return Err(PolyError::Type(format!("the variable must be a symbol, got {}", x)));
    }
    if f.free_symbols().iter().any(|s| s != x) {
        return Err(value_error(format!("{} has parameters besides {}", f, x)));
    }
    if a >= b {
        return Err(value_error(format!(
            "an interval with a < b is expected, got ({}, {})",
            a, b
        )));
    }
    let (left, right) = (sign_at(f, x, a)?, sign_at(f, x, b)?);
    match (left, right) {
        (Some(l), Some(r)) if l * r < 0 => {}
        _ => {
            return Err(value_error(format!(
                "{} does not change sign between {} and {}",
                f, a, b
            )))
        }
    }
    Ok(Basic::new(
        Head::TranscendentalRoot,
        vec![f.clone(), x.clone(), number(a), number(b)],
    ))
}

/// The node rebuilt from new arguments (`_evaluated`).
pub fn evaluated(args: &[Basic]) -> R {
    if !(args[1].is_symbol() && args[2].is_rational_class() && args[3].is_rational_class()) {
        return Err(PolyError::Type(format!(
            "invalid arguments of a TranscendentalRoot: {:?}",
            args
        )));
    }
    root(&args[0], &args[1], &rat_of(&args[2]), &rat_of(&args[3]))
}

/// The root under a rule: the variable is bound, a rule renames it to
/// another symbol at most (the stand-ins of the solvers mapped back), and a
/// value for it leaves the root alone (the solutions of `exp(m) < n +
/// exp(n)/5`, `n > TranscendentalRoot(n + exp(n)/5, n, -1/4, -1/8)`, raised
/// `TypeError` at `n = 2`) (`_bound_replaced`).
pub fn bound_replaced(e: &Basic, rule: &HashMap<Basic, Basic>) -> PolyResult<Basic> {
    if let Some(value) = rule.get(e) {
        return Ok(value.clone());
    }
    let args: &[Basic] = e.args();
    match rule.get(&args[1]) {
        Some(renamed) if renamed.is_symbol() && *renamed != args[1] => {
            let only: HashMap<Basic, Basic> = [(args[1].clone(), renamed.clone())].into_iter().collect();
            Ok(e.rebuild(vec![
                crate::core::function::xreplace_evaluated(&args[0], &only)?,
                renamed.clone(),
                args[2].clone(),
                args[3].clone(),
            ]))
        }
        _ => Ok(e.clone()),
    }
}

/// The facts of a root object (`_eval_facts`).
pub fn root_facts(e: &Basic) -> crate::core::assumptions::FactList {
    use Predicate as P;
    let (_, _, lo, hi) = parts(e);
    let mut facts = crate::core::assumptions::FactList::new();
    facts.set(P::commutative, true);
    facts.set(P::real, true);
    facts.set(P::finite, true);
    facts.set(P::zero, false);
    if !rat_is_negative(&lo) {
        facts.set(P::positive, true);
    } else if hi <= Rat::ZERO {
        facts.set(P::positive, false);
    }
    if hi <= Rat::ZERO {
        facts.set(P::negative, true);
    } else if !rat_is_negative(&lo) {
        facts.set(P::negative, false);
    }
    facts
}

/// `TranscendentalRoot(f, x, a, b)` as Python prints it.
pub fn print(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let a: Vec<String> = e.args().iter().map(doprint).collect();
    format!("TranscendentalRoot({}, {}, {}, {})", a[0], a[1], a[2], a[3])
}

/// The sign of `f` at a rational point (`_sign_at`).
fn sign_at(f: &Basic, x: &Basic, point: &Rat) -> PolyResult<Option<i32>> {
    let value: Basic = number(point);
    let enclosure = evaluate(f, &[(x.clone(), (value.clone(), value.clone()))]);
    if let Some(s) = enclosure.as_ref().and_then(interval_sign) {
        return Ok(Some(s));
    }
    let at: Basic = crate::core::subs::subs(f, x, &value)?;
    let s: Option<i32> = certified_sign(&at)?;
    if s.is_some() || enclosure.is_some() || !crate::settings::settings().numerical_checks {
        return Ok(s);
    }
    // a function without interval arithmetic next to its root, narrower than
    // the digits of certified_sign tell from zero (the evalf of a root of
    // LambertW(x) + x**2 - 2 raised ValueError): digits for the denominator
    let size: usize = bits(&Int::from(denom(point))) as usize;
    for digits in [size / 2 + 30, size + 60] {
        let Some(approximation) = crate::core::evalf::value_to(&at, crate::numeric::dps_to_prec(digits)) else {
            return Ok(None);
        };
        let (re, im) = crate::core::evalf::parts(&approximation);
        // (a value too large to be written exactly is no Float in the Python)
        let (Ok(exact), Ok(imaginary)) = (
            crate::core::evalf::real_to_fraction(&re),
            crate::core::evalf::real_to_fraction(&im),
        ) else {
            return Ok(None);
        };
        if !imaginary.is_zero() {
            return Ok(None);
        }
        let threshold: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(10u8).pow(digits - 15));
        let negative: bool = rat_is_negative(&exact);
        if (if negative { -exact } else { exact }) > threshold {
            return Ok(Some(if negative { -1 } else { 1 }));
        }
    }
    Ok(None)
}

/// Halve a bracketing interval; `(m, m)` when the midpoint is a root
/// (`_bisect_once`).
fn bisect_once(f: &Basic, x: &Basic, lo: &Rat, hi: &Rat) -> PolyResult<(Rat, Rat)> {
    let Some(left) = sign_at(f, x, lo)? else {
        return Err(value_error(format!("the sign of {} at {} cannot be certified", f, lo)));
    };
    for (p, q) in [(1, 2), (7, 16), (9, 16), (3, 8), (5, 8)] {
        let shift: Rat = Rat::from_parts(Int::from(p), dashu_int::UBig::from(q as u32));
        let m: Rat = lo + &shift * (hi - lo);
        let Some(s) = sign_at(f, x, &m)? else { continue };
        if s == 0 {
            return Ok((m.clone(), m));
        }
        if s == left {
            return Ok((m, hi.clone()));
        }
        return Ok((lo.clone(), m));
    }
    Err(value_error(format!(
        "the sign of {} near the middle of ({}, {}) cannot be certified",
        f, lo, hi
    )))
}

/// The root with its interval bisected `steps` times (`refined`).
pub fn refined(e: &Basic, steps: usize) -> R {
    let (f, x, mut lo, mut hi) = parts(e);
    for _ in 0..steps {
        (lo, hi) = bisect_once(&f, &x, &lo, &hi)?;
        if lo == hi {
            break;
        }
    }
    if lo == hi {
        let tiny: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::ONE << 64usize);
        return root(&f, &x, &(&lo - &tiny), &(&hi + &tiny));
    }
    root(&f, &x, &lo, &hi)
}

/// A rational within `2**-(prec + 4)` of the root (`approximation`).
pub fn approximation(e: &Basic, prec: usize) -> PolyResult<Rat> {
    let (f, x, mut lo, mut hi) = parts(e);
    let width: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::ONE << (prec + 4));
    let _guard = PrecisionGuard::raise_to(prec + 30);
    while &hi - &lo > width {
        (lo, hi) = bisect_once(&f, &x, &lo, &hi)?;
        if lo == hi {
            break;
        }
    }
    Ok((lo + hi) / Rat::from(2))
}

/// The numerical value at `prec` bits (`_numeric_node`).
pub fn numeric_value(e: &Basic, prec: usize) -> Option<crate::core::evalf::Complex> {
    let middle: Rat = approximation(e, prec).ok()?;
    Some(crate::core::evalf::complex_real(
        crate::core::evalf::real_rat(&middle, prec),
        prec,
    ))
}

// -- the comparison of points

fn bounds(p: &Basic) -> (Basic, Basic) {
    if is_root(p) {
        return (p.args()[2].clone(), p.args()[3].clone());
    }
    (p.clone(), p.clone())
}

/// The sign of `u - v` for exact constants, infinities and root objects
/// (`_compare`).
fn compare(u: &Basic, v: &Basic) -> PolyResult<Option<i32>> {
    if is_root(u) || is_root(v) {
        let (mut u, mut v) = (u.clone(), v.clone());
        for _ in 0..80 {
            let (lo_u, hi_u) = bounds(&u);
            let (lo_v, hi_v) = bounds(&v);
            if certified_compare(&lo_u, &hi_v)? == Some(1) {
                return Ok(Some(1));
            }
            if certified_compare(&lo_v, &hi_u)? == Some(1) {
                return Ok(Some(-1));
            }
            if is_root(&u) {
                u = refined(&u, 1)?;
            }
            if is_root(&v) {
                v = refined(&v, 1)?;
            }
        }
        return Ok(None);
    }
    certified_compare(u, v)
}

/// The sign of `u - v` for exact real constants, infinities and root
/// objects (`compare_points`).
pub fn compare_points(u: &Basic, v: &Basic) -> PolyResult<Option<i32>> {
    compare(u, v)
}

/// A rational number strictly between `p < q` (`point_between`).
pub fn point_between(p: &Basic, q: &Basic) -> PolyResult<Option<Basic>> {
    let (mut p, mut q) = (p.clone(), q.clone());
    let mut separated: Option<(Basic, Basic)> = None;
    for _ in 0..80 {
        let (lo, hi) = (bounds(&p).1, bounds(&q).0);
        if certified_compare(&lo, &hi)? == Some(-1) {
            separated = Some((lo, hi));
            break;
        }
        if is_root(&p) {
            p = refined(&p, 1)?;
        }
        if is_root(&q) {
            q = refined(&q, 1)?;
        }
    }
    let Some((lo, hi)) = separated else { return Ok(None) };
    if is_root(&p) && is_root(&q) {
        return Ok(Some(number(&((rat_of(&lo) + rat_of(&hi)) / Rat::from(2)))));
    }
    Ok(between(&lo, &hi)?.filter(|m| m.is_rational_class()))
}

fn strictly_inside(r: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    Ok(compare(r, a)? == Some(1) && compare(b, r)? == Some(1))
}

// -- the isolation

fn floor_of(v: &Rat) -> Int {
    let r: Rat = crate::assumptions::analysis::round_nearest(v, 53);
    let (n, d) = (numer(&r), Int::from(denom(&r)));
    let q: Int = &n / &d;
    if rat_is_negative(&r) && Rat::from(q.clone()) != r {
        q - Int::ONE
    } else {
        q
    }
}

fn ceiling_of(v: &Rat) -> Int {
    let r: Rat = crate::assumptions::analysis::round_nearest(v, 53);
    let f: Int = floor_of(&r);
    if Rat::from(f.clone()) == r {
        f
    } else {
        f + Int::ONE
    }
}

fn infinite(p: &Basic) -> bool {
    matches!(p.head(), Head::Infinity | Head::NegativeInfinity)
}

fn sign_near(f: &Basic, x: &Basic, point: &Basic, direction: &str) -> PolyResult<(Option<i32>, Basic)> {
    if infinite(point) {
        let value: Option<Basic> = endpoint_value(f, x, point, direction)?;
        return Ok((
            match value {
                Some(v) => certified_sign(&v)?,
                None => None,
            },
            point.clone(),
        ));
    }
    if is_root(point) {
        let mut current: Basic = point.clone();
        for step in 0..80 {
            let (_, _, lo, hi) = parts(&current);
            let Some(enclosure) = evaluate(f, &[(x.clone(), (number(&lo), number(&hi)))]) else {
                return Ok((None, current));
            };
            if let Some(s) = interval_sign(&enclosure) {
                return Ok((Some(s), current));
            }
            if matches!(step, 6 | 16 | 40) {
                if let Some(exact) = exact_zero_inside(f, x, &lo, &hi)? {
                    return Ok((Some(0), number(&exact)));
                }
            }
            current = refined(&current, 1)?;
        }
        return Ok((None, current));
    }
    let value: Basic = crate::core::subs::subs(f, x, point)?;
    if is(&value, Predicate::finite) != Some(false) {
        if let Some(s) = certified_sign(&value)? {
            return Ok((Some(s), point.clone()));
        }
    }
    let limit_value: Option<Basic> = endpoint_value(f, x, point, direction)?;
    Ok((
        match limit_value {
            Some(v) => certified_sign(&v)?,
            None => None,
        },
        point.clone(),
    ))
}

fn exact_zero_inside(f: &Basic, x: &Basic, lo: &Rat, hi: &Rat) -> PolyResult<Option<Rat>> {
    for k in 0..10usize {
        let scale: Rat = pow2(k);
        let (first, last) = (ceiling_of(&(lo * &scale)), floor_of(&(hi * &scale)));
        if &last - &first > Int::from(8u8) {
            return Ok(None);
        }
        let mut j: Int = first;
        while j <= last {
            let point: Rat = Rat::from(j.clone()) / &scale;
            if sign_at(f, x, &point)? == Some(0) {
                return Ok(Some(point));
            }
            j += Int::ONE;
        }
    }
    Ok(None)
}

fn approach(
    f: &Basic,
    x: &Basic,
    point: &Basic,
    other: &Basic,
    wanted: i32,
    from_right: bool,
) -> PolyResult<Option<Rat>> {
    for k in 0..60usize {
        let Some(candidate) = candidate(point, other, k, from_right)? else {
            return Ok(None);
        };
        if sign_at(f, x, &candidate)? == Some(wanted) {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

fn rational_near(value: &Basic, above: bool) -> PolyResult<Rat> {
    let digits: usize = crate::settings::settings().precision;
    let exact: Rat = match value.as_rational() {
        Some(r) => r.clone(),
        None => crate::assumptions::analysis::evalf_rational(value, digits)
            .ok_or_else(|| PolyError::Type(format!("{} is not a real number", value)))?,
    };
    let tolerance: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(10u8).pow(digits - 2));
    Ok(if above { exact + tolerance } else { exact - tolerance })
}

fn candidate(point: &Basic, other: &Basic, k: usize, from_right: bool) -> PolyResult<Option<Rat>> {
    if infinite(point) {
        let start: Rat = if infinite(other) {
            Rat::ZERO
        } else if is_root(other) {
            let (_, _, lo, hi) = parts(other);
            if from_right {
                lo
            } else {
                hi
            }
        } else {
            rational_near(other, !from_right)?
        };
        let step: Rat = pow2(k);
        return Ok(Some(if matches!(point.head(), Head::NegativeInfinity) {
            start - step
        } else {
            start + step
        }));
    }
    if is_root(point) {
        let r: Basic = refined(point, k)?;
        let (_, _, lo, hi) = parts(&r);
        return Ok(Some(if from_right { hi } else { lo }));
    }
    let base: Rat = match point.as_rational() {
        Some(r) => r.clone(),
        None => rational_near(point, from_right)?,
    };
    let gap: Rat = if infinite(other) {
        Rat::ONE
    } else {
        let distance: Rat = if is_root(other) {
            let (_, _, lo, hi) = parts(other);
            let v: Rat = if from_right { lo } else { hi };
            v - &base
        } else {
            rational_near(&crate::core::add::sub(other, point)?, false)?
        };
        let d: Rat = if rat_is_negative(&distance) {
            -distance
        } else {
            distance
        };
        if d < Rat::ONE {
            d
        } else {
            Rat::ONE
        }
    };
    let offset: Rat = gap / pow2(k + 1);
    let c: Rat = if from_right { &base + &offset } else { &base - &offset };
    let inside: bool = certified_compare(&number(&c), point)? == Some(if from_right { 1 } else { -1 });
    Ok(if inside { Some(c) } else { None })
}

fn isolate_between(f: &Basic, x: &Basic, p: &Basic, q: &Basic, sp: i32, sq: i32) -> PolyResult<Option<Basic>> {
    let (Some(lo), Some(hi)) = (approach(f, x, p, q, sp, true)?, approach(f, x, q, p, sq, false)?) else {
        return Ok(None);
    };
    if lo >= hi {
        return Ok(None);
    }
    let (mut lo, mut hi) = dyadic_bracket(f, x, &lo, &hi, p, q, sp, sq)?;
    let eighth: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(8u8));
    for _ in 0..64 {
        if &hi - &lo <= eighth {
            break;
        }
        (lo, hi) = bisect_once(f, x, &lo, &hi)?;
        if lo == hi {
            return Ok(Some(number(&lo)));
        }
    }
    // an exact rational root inside the bracket comes back exactly (the
    // root 0 of 4*x**2 + exp(x) - 1)
    if let Some(exact) = rational_zero_inside(f, x, &lo, &hi)? {
        return Ok(Some(number(&exact)));
    }
    Ok(Some(root(f, x, &lo, &hi)?))
}

/// The largest denominator of the rational points of an isolating interval
/// at which an exact root is looked for.
const EXACT_DENOMINATOR: i64 = 16;

/// A rational point of `(lo, hi)` with a denominator up to
/// `EXACT_DENOMINATOR` at which `f` vanishes exactly, if any (the interval
/// is narrow: a few points per denominator) (`_rational_zero_inside`).
fn rational_zero_inside(f: &Basic, x: &Basic, lo: &Rat, hi: &Rat) -> PolyResult<Option<Rat>> {
    if hi - lo > Rat::ONE {
        return Ok(None);
    }
    for q in 1..=EXACT_DENOMINATOR {
        let scale: Rat = Rat::from(q);
        let mut p: Int = floor_of(&(lo * &scale));
        let last: Int = ceiling_of(&(hi * &scale));
        while p <= last {
            let point: Rat = rat_from_parts(p.clone(), Int::from(q));
            if denom(&point) == Int::from(q) && *lo < point && point < *hi && sign_at(f, x, &point)? == Some(0) {
                return Ok(Some(point));
            }
            p += Int::ONE;
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn dyadic_bracket(
    f: &Basic,
    x: &Basic,
    lo: &Rat,
    hi: &Rat,
    p: &Basic,
    q: &Basic,
    sp: i32,
    sq: i32,
) -> PolyResult<(Rat, Rat)> {
    for k in 0..400usize {
        let scale: Rat = pow2(k);
        let l: Rat = Rat::from(floor_of(&(lo * &scale))) / &scale;
        let h: Rat = Rat::from(ceiling_of(&(hi * &scale))) / &scale;
        if l >= h {
            continue;
        }
        if !(strictly_inside(&number(&l), p, q)? && strictly_inside(&number(&h), p, q)?) {
            continue;
        }
        if sign_at(f, x, &l)? == Some(sp) && sign_at(f, x, &h)? == Some(sq) {
            return Ok((l, h));
        }
    }
    Ok((lo.clone(), hi.clone()))
}

/// The real roots of a polynomial over the rationals with their
/// multiplicities, in increasing order (`_real_roots`).
fn real_roots(poly: &Poly, name: &str) -> PolyResult<Vec<Basic>> {
    let (coefficient, reduced) = crate::polys::polyroots::preprocess_roots(poly)?;
    let (_, factors) = reduced.factor_list()?;
    let mut found: Vec<(crate::polys::cad::samplepoints::Real, Basic, usize)> = Vec::new();
    for (factor, multiplicity) in factors {
        if factor.degree(0)? < 1 {
            continue;
        }
        let trivial: Option<Vec<Basic>> = crate::polys::roots::trivial_roots(&factor)?;
        for (index, (a, _)) in crate::polys::cad::samplepoints::rational_real_roots(&factor)?
            .into_iter()
            .enumerate()
        {
            let r: Basic = match &trivial {
                None => crate::polys::cad::indexedroot::real_root(&a, name)?,
                Some(t) => t[index].clone(),
            };
            found.push((a, r, multiplicity));
        }
    }
    // the order of the real algebraic numbers (a stable insertion sort)
    let mut ordered: Vec<(crate::polys::cad::samplepoints::Real, Basic, usize)> = Vec::new();
    for entry in found {
        let mut position: usize = ordered.len();
        for (i, other) in ordered.iter().enumerate() {
            if crate::polys::cad::samplepoints::compare_real(&entry.0, &other.0)? < 0 {
                position = i;
                break;
            }
        }
        ordered.insert(position, entry);
    }
    let mut result: Vec<Basic> = Vec::new();
    for (_, r, m) in ordered {
        for _ in 0..m {
            result.push(crate::core::mul::mul(&[coefficient.clone(), r.clone()])?);
        }
    }
    Ok(result)
}

fn polynomial_roots(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(poly) = polynomial_in(f, std::slice::from_ref(x))? else {
        return Ok(None);
    };
    if !poly.coeffs()?.iter().all(|c| c.is_rational_class()) {
        return Ok(None);
    }
    if poly.degree(0)? <= 0 {
        return Ok(if poly.is_zero() { None } else { Some(vec![]) });
    }
    let mut inside: Vec<Basic> = Vec::new();
    for r in real_roots(&poly, &name_of(x))? {
        if strictly_inside(&r, a, b)? {
            inside.push(r);
        }
    }
    Ok(Some(inside))
}

/// The name of a symbol, without the underscore of a dummy (`x.name`).
fn name_of(x: &Basic) -> String {
    match x.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => x.to_string(),
    }
}

/// The polynomial of `e` in `gens`, `None` when it is not one
/// (`BasePolynomialError`).
fn polynomial_in(e: &Basic, gens: &[Basic]) -> PolyResult<Option<Poly>> {
    match Poly::new(e, gens) {
        Ok(p) => Ok(Some(p)),
        Err(PolyError::Polys(..)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The roots in the bounded `(a, b)` of a rational function of the sines and
/// cosines of multiples of `u = p*x + q` (`p` rational, and shifts by rational
/// multiples of `pi`), exact: the half-angle substitution `w = tan(u/2)` of
/// [`polynomialize`] gives a polynomial in `w` whose real roots
/// ([`algebraic_real_roots`]) are mapped back to `x = (2*atan(w) + 2*pi*k -
/// q)/p`, with the points `u = pi (mod 2*pi)` which the substitution misses.
/// The recursion on the derivatives was slow to give up on them
/// (`cos(x/2)*cos(x + pi/4)*cot(x/2) < 2`, sympy/sympy#32063 IT15). `None` for
/// another function or an unbounded interval, or when a root is not decided
/// (`_trigonometric_roots`).
fn trigonometric_roots(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::add::{add, sub};
    use crate::core::mul::{div, mul};
    let trigonometric = |n: &Basic| {
        matches!(
            n.head(),
            Head::Function(
                Function::Sin | Function::Cos | Function::Tan | Function::Cot | Function::Sec | Function::Csc
            )
        )
    };
    if is_root(a)
        || is_root(b)
        || !yes(a, Predicate::finite)
        || !yes(b, Predicate::finite)
        || !f.preorder().iter().any(trigonometric)
    {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    // the numerator in sines and cosines: its value at the points u = pi (mod 2*pi), where the denominator
    // of the derivative of cot(x/2) vanishes, is decided (the roots at the zeros of the denominator are
    // left out below)
    let (numerator, denominator) =
        crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(&rewrite(f, x)?, false, true)?)?;
    let equation: Basic = crate::core::relational::rel(RelOp::Eq, &numerator, &zero);
    let Some(reduction) = polynomialize(&equation, x)? else {
        return Ok(None);
    };
    let at_pi: bool = match reduction.special.head() {
        Head::BooleanTrue => true,
        Head::BooleanFalse => false,
        _ => return Ok(None),
    };
    if reduction.family != Family::Trig {
        return Ok(None);
    }
    let u: &Basic = &reduction.argument;
    let p: Basic = crate::core::function::derivative(u, x)?;
    let q: Basic = expand_default(&sub(u, &mul(&[p.clone(), x.clone()])?)?)?;
    if !p.is_rational_class() || p == zero || q.has(x) || !yes(&q, Predicate::real) {
        return Ok(None);
    }
    let w: &Basic = &reduction.variable;
    let mut equations: Vec<Basic> = Vec::new();
    let mut avoided: Vec<Basic> = Vec::new();
    let formula: &Basic = &reduction.formula;
    if !matches!(formula.head(), Head::BooleanFalse) {
        let conjuncts: Vec<Basic> = if matches!(formula.head(), Head::And) {
            formula.args().to_vec()
        } else {
            vec![formula.clone()]
        };
        for c in conjuncts {
            match c.head() {
                Head::Relational(RelOp::Eq) => equations.push(sub(&c.args()[0], &c.args()[1])?),
                Head::Relational(RelOp::Ne) => avoided.push(sub(&c.args()[0], &c.args()[1])?),
                _ => return Ok(None),
            }
        }
        if equations.len() != 1 {
            return Ok(None);
        }
    }
    let found: Vec<Basic> = match equations.first() {
        Some(polynomial) => match algebraic_real_roots(polynomial, w, &avoided)? {
            Some(found) => found,
            None => return Ok(None),
        },
        None => vec![],
    };
    let mut angles: Vec<Basic> = Vec::new();
    for r in &found {
        angles.push(mul(&[Basic::int(2), crate::functions::elementary::inverse::atan(r)?])?);
    }
    if at_pi {
        angles.push(Basic::pi());
    }
    let step: Basic = div(&mul(&[Basic::int(2), Basic::pi()])?, &p)?;
    let (low, high): (f64, f64) = (to_float(a)?, to_float(b)?);
    let period: f64 = to_float(&step)?.abs();
    let sign: f64 = if rat_is_negative(&rat_of(&p)) { -1.0 } else { 1.0 };
    let mut roots: Vec<Basic> = Vec::new();
    for angle in angles {
        let first: Basic = div(&sub(&angle, &q)?, &p)?;
        let start: f64 = to_float(&first)?;
        // (the ks whose point is near the interval; the exact test decides)
        let from: i64 = (sign * (low - start) / period).floor() as i64 - 1;
        let to: i64 = (sign * (high - start) / period).ceil() as i64 + 1;
        for k in from..=to {
            let candidate: Basic = expand_default(&add(&[first.clone(), mul(&[Basic::int(k), step.clone()])?])?)?;
            if !strictly_inside(&candidate, a, b)? || roots.contains(&candidate) {
                continue;
            }
            if denominator.has(x) {
                match certified_sign(&crate::core::subs::subs(&denominator, x, &candidate)?)? {
                    None => return Ok(None),
                    Some(0) => continue,
                    Some(_) => {}
                }
            }
            roots.push(candidate);
        }
    }
    sorted_constants(&roots)
}

/// The sign changes of `n` square roots, `1` before `-1`, the last one
/// fastest (`product((1, -1), repeat=n)`).
fn sign_choices(n: usize) -> Vec<Vec<i64>> {
    let mut choices: Vec<Vec<i64>> = vec![vec![]];
    for _ in 0..n {
        choices = choices
            .iter()
            .flat_map(|c| {
                [1, -1].map(|s| {
                    let mut longer: Vec<i64> = c.clone();
                    longer.push(s);
                    longer
                })
            })
            .collect();
    }
    choices
}

/// The distinct real roots of the polynomial `P` in `w` with coefficients in a
/// field of square roots of rationals (`sqrt(2)`), at which none of the
/// polynomials `avoided` vanishes: the real roots of the norm (the product of
/// the conjugates of `P`, by the signs of the square roots), exact over the
/// rationals, each kept when `P` does not have a certified nonzero sign there
/// and the other conjugates do (their product vanishes at the root, so `P`
/// does). `None` for other coefficients, or when a root is not decided
/// (`_algebraic_real_roots`).
fn algebraic_real_roots(p: &Basic, w: &Basic, avoided: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::mul::mul;
    use crate::core::subs::subs;
    let half: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(2u8));
    let mut radicals: Vec<Basic> = Vec::new();
    for node in p.atoms(Some(&|n: &Basic| n.is_pow())) {
        if node.has(w) {
            continue;
        }
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        let positive: bool = base.is_rational_class() && rat_of(base) > Rat::ZERO;
        if !(positive && exponent.is_rational_class() && rat_of(exponent) == half) {
            return Ok(None);
        }
        if !radicals.contains(&node) {
            radicals.push(node);
        }
    }
    let mut conjugates: Vec<Basic> = Vec::new();
    for signs in sign_choices(radicals.len()) {
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for (r, s) in radicals.iter().zip(signs) {
            rule.insert(r.clone(), mul(&[Basic::int(s), r.clone()])?);
        }
        conjugates.push(expand_default(&xreplace_evaluated(p, &rule)?)?);
    }
    let Some(norm) = polynomial_in(&expand_default(&mul(&conjugates)?)?, std::slice::from_ref(w))? else {
        return Ok(None);
    };
    if !norm.coeffs()?.iter().all(|c| c.is_rational_class()) {
        return Ok(None);
    }
    if norm.is_zero() {
        return Ok(None);
    }
    if norm.degree(0)? <= 0 {
        return Ok(Some(vec![]));
    }
    let Some(common) = common_roots(p, &radicals, w)? else {
        return Ok(None);
    };
    let mut roots: Vec<Basic> = Vec::new();
    for r in real_roots(&norm, &name_of(w))? {
        if roots.contains(&r) {
            continue;
        }
        if !common.contains(&r) {
            match certified_sign(&subs(p, w, &r)?)? {
                Some(0) => {}
                Some(_) => continue,
                None => {
                    for c in &conjugates[1..] {
                        if !matches!(certified_sign(&subs(c, w, &r)?)?, Some(1 | -1)) {
                            return Ok(None);
                        }
                    }
                }
            }
        }
        let mut at_avoided: Vec<Option<i32>> = Vec::new();
        for g in avoided {
            at_avoided.push(certified_sign(&subs(g, w, &r)?)?);
        }
        if at_avoided.iter().any(|s| s.is_none()) {
            return Ok(None);
        }
        if !at_avoided.contains(&Some(0)) {
            roots.push(r);
        }
    }
    Ok(Some(roots))
}

/// The real roots of all the conjugates of `P` at once (roots of `P`, which no
/// sign decides): `P = sum_m m*A_m(w)` over the products `m` of distinct
/// square roots, `A_m` with rational coefficients, and the real roots of the
/// gcd of the `A_m` (`sqrt(2)*Q(w)` has all the roots of `Q`)
/// (`_common_roots`).
fn common_roots(p: &Basic, radicals: &[Basic], w: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::add::add;
    use crate::core::mul::mul;
    use crate::core::power::pow;
    let stand_ins: Vec<Basic> = radicals
        .iter()
        .map(|_| crate::core::symbol::Dummy::new("r", &[]).0)
        .collect();
    let rule: HashMap<Basic, Basic> = radicals.iter().cloned().zip(stand_ins.iter().cloned()).collect();
    let mut gens: Vec<Basic> = vec![w.clone()];
    gens.extend(stand_ins);
    let Some(generic) = polynomial_in(&expand_default(&xreplace_evaluated(p, &rule)?)?, &gens)? else {
        return Ok(None);
    };
    let mut parts: Vec<(Vec<i64>, Basic)> = Vec::new();
    for (monomial, coefficient) in generic.terms()? {
        let degrees: Vec<i64> = monomial.iter().map(|e| i64::from(*e)).collect();
        let mut factors: Vec<Basic> = vec![coefficient, pow(w, &Basic::int(degrees[0]))?];
        for (radical, e) in radicals.iter().zip(&degrees[1..]) {
            factors.push(pow(radical, &Basic::int(2 * (e / 2)))?);
        }
        let factor: Basic = mul(&factors)?;
        let key: Vec<i64> = degrees[1..].iter().map(|e| e % 2).collect();
        match parts.iter().position(|(k, _)| *k == key) {
            Some(i) => parts[i].1 = add(&[parts[i].1.clone(), factor])?,
            None => parts.push((key, factor)),
        }
    }
    let mut common: Option<Poly> = None;
    for (_, part) in parts {
        let Some(poly) = polynomial_in(&expand_default(&part)?, std::slice::from_ref(w))? else {
            return Ok(None);
        };
        if !poly.coeffs()?.iter().all(|c| c.is_rational_class()) {
            return Ok(None);
        }
        common = Some(match common {
            None => poly,
            Some(c) => c.gcd(&poly)?,
        });
    }
    match common {
        Some(c) if !c.is_zero() && c.degree(0)? > 0 => Ok(Some(real_roots(&c, &name_of(w))?)),
        _ => Ok(Some(vec![])),
    }
}

fn exact_zeros(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let outer: Basic = interval(&bounds(a).0, &bounds(b).1, true, true)?;
    let Some(zeros) = finite_zeros(f, x, &outer)? else {
        return Ok(None);
    };
    if !zeros.iter().all(|z| yes(z, Predicate::real)) || zeros.iter().any(|z| !z.free_symbols().is_empty()) {
        return Ok(None);
    }
    let mut inside: Vec<Basic> = Vec::new();
    for z in zeros {
        if strictly_inside(&z, a, b)? {
            inside.push(z);
        }
    }
    sorted_constants(&inside)
}

fn monotone_on(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<bool>> {
    if is_root(a) || is_root(b) {
        return Ok(None);
    }
    let piece: Basic = interval(a, b, true, true)?;
    if !matches!(piece.head(), Head::Interval | Head::Reals) {
        return Ok(None);
    }
    let derivative: Basic = crate::core::function::derivative(f, x)?;
    let Some(signs) = sign_on(&derivative, x, &piece, 0)? else {
        return Ok(None);
    };
    if (signs.contains(&1) && signs.contains(&-1)) || signs == [0].into_iter().collect() {
        return Ok(None);
    }
    if signs.contains(&0) && !has_discrete_zeros(&derivative, x, &piece)? {
        return Ok(None);
    }
    Ok(Some(true))
}

/// The real number `s` with `term = c*exp(s*x)` for a `c` free of `x`
/// (`exp(2*x)`, `3**x`), `None` for another term (`_exponential_slope`).
fn exponential_slope(term: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (_, dependent) = crate::core::expr::as_independent(term, x, false)?;
    let exponent: Basic = if dependent.is_function(Function::Exp) {
        dependent.args()[0].clone()
    } else if dependent.is_pow() && !dependent.args()[0].has(x) && yes(&dependent.args()[0], Predicate::positive) {
        let logarithm: Basic = crate::functions::elementary::exponential::log(&dependent.args()[0])?;
        crate::core::mul::mul(&[dependent.args()[1].clone(), logarithm])?
    } else {
        return Ok(None);
    };
    let slope: Basic = crate::core::function::derivative(&exponent, x)?;
    if slope.has(x)
        || !crate::core::assumptions::is_number(&slope)
        || !yes(&slope, Predicate::real)
        || crate::core::expr::is(&slope, Predicate::zero) != Some(false)
    {
        return Ok(None);
    }
    Ok(Some(slope))
}

/// A function whose zeros bound those of `f` by Rolle's theorem: `f' - s*f`,
/// the derivative of `f*exp(-s*x)` times `exp(s*x)`, for the slope `s` of an
/// exponential term `c*exp(s*x)` of a sum `f` without a constant term
/// (`f*exp(-s*x)` has the zeros and the signs of `f`, and between two
/// consecutive zeros of its derivative it is monotone), the derivative `f'`
/// otherwise. Each step removes a term of an exponential polynomial: the
/// derivatives of `2**x - 3**x - 1` keep two exponential terms each, and the
/// isolation gave up at its depth (`_rolle_derivative`).
fn rolle_derivative(f: &Basic, x: &Basic) -> PolyResult<Basic> {
    let derivative: Basic = crate::core::function::derivative(f, x)?;
    if !f.is_add() || f.args().iter().any(|t| !t.has(x)) {
        return Ok(derivative);
    }
    for t in f.args() {
        if let Some(slope) = exponential_slope(t, x)? {
            let shifted: Basic = crate::core::mul::mul(&[slope, f.clone()])?;
            return crate::core::function::expand_default(&crate::core::add::sub(&derivative, &shifted)?);
        }
    }
    Ok(derivative)
}

/// The roots of `f` in the open interval `(a, b)`, in increasing order, or
/// `None` (`_roots_between`).
fn roots_between(f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> PolyResult<Option<Vec<Basic>>> {
    if !f.has(x) {
        let s: Option<i32> = certified_sign(f)?;
        return Ok(if s.is_some_and(|v| v != 0) { Some(vec![]) } else { None });
    }
    if let Some(p) = polynomial_roots(f, x, a, b)? {
        return Ok(Some(p));
    }
    if let Some(t) = trigonometric_roots(f, x, a, b)? {
        return Ok(Some(t));
    }
    if let Some(e) = exact_zeros(f, x, a, b)? {
        return Ok(Some(e));
    }
    if depth == 0 {
        return Ok(None);
    }
    let critical: Vec<Basic> = match roots_between(&rolle_derivative(f, x)?, x, a, b, depth - 1)? {
        Some(c) => c,
        None => {
            if monotone_on(f, x, a, b)? != Some(true) {
                return Ok(None);
            }
            vec![]
        }
    };
    let mut points: Vec<Basic> = vec![a.clone()];
    points.extend(critical);
    points.push(b.clone());
    let mut result: Vec<Basic> = Vec::new();
    for i in 0..points.len() - 1 {
        let (sp, refined_p) = sign_near(f, x, &points[i], "+")?;
        points[i] = refined_p;
        let (sq, refined_q) = sign_near(f, x, &points[i + 1], "-")?;
        points[i + 1] = refined_q;
        let (Some(sp), Some(sq)) = (sp, sq) else {
            return Ok(None);
        };
        if i > 0 && sp == 0 {
            result.push(points[i].clone());
        }
        if sp * sq < 0 {
            let Some(r) = isolate_between(f, x, &points[i], &points[i + 1], sp, sq)? else {
                return Ok(None);
            };
            result.push(r);
        }
    }
    Ok(Some(result))
}

/// The real roots of `f` on `domain`, each exact or a root object, in
/// increasing order; `None` when they cannot be isolated
/// (`isolate_real_roots`).
pub fn isolate_real_roots(f: &Basic, x: &Basic, domain: &Basic, depth: usize) -> PolyResult<Option<Vec<Basic>>> {
    if f.free_symbols().iter().any(|s| s != x) {
        return Err(value_error(format!("{} has parameters besides {}", f, x)));
    }
    let Some(ps) = pieces(domain) else { return Ok(None) };
    let mut result: Vec<Basic> = Vec::new();
    for piece in ps {
        if !continuous_on(f, x, &piece)? {
            return Ok(None);
        }
        let (a, b, left_open, right_open) = interval_parts(&piece);
        if !left_open && yes(&a, Predicate::finite) && certified_sign(&crate::core::subs::subs(f, x, &a)?)? == Some(0) {
            result.push(a.clone());
        }
        let mut inside: Option<Vec<Basic>> = roots_between(f, x, &a, &b, depth)?;
        if inside.is_none() && !(yes(&a, Predicate::finite) && yes(&b, Predicate::finite)) {
            inside = roots_with_bounded_tails(f, x, &a, &b, depth)?;
        }
        let Some(inside) = inside else { return Ok(None) };
        result.extend(inside);
        if !right_open && yes(&b, Predicate::finite) && certified_sign(&crate::core::subs::subs(f, x, &b)?)? == Some(0)
        {
            result.push(b.clone());
        }
    }
    Ok(Some(result))
}

fn tail_sign(f: &Basic, x: &Basic, tail: &Basic) -> PolyResult<Option<i32>> {
    let Some(signs) = sign_on(f, x, tail, 0)? else {
        return Ok(None);
    };
    if signs.len() != 1 || signs.contains(&0) {
        return Ok(None);
    }
    Ok(signs.into_iter().next())
}

fn roots_with_bounded_tails(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    depth: usize,
) -> PolyResult<Option<Vec<Basic>>> {
    let (mut lo, mut hi) = (a.clone(), b.clone());
    for exponent in 0..8u32 {
        let r: Basic = Basic::int(1i64 << exponent);
        let nr: Basic = crate::core::mul::neg(&r)?;
        if matches!(lo.head(), Head::NegativeInfinity)
            && tail_sign(f, x, &interval(&Basic::negative_oo(), &nr, true, true)?)?.is_some()
        {
            lo = nr.clone();
        }
        if matches!(hi.head(), Head::Infinity) && tail_sign(f, x, &interval(&r, &Basic::oo(), true, true)?)?.is_some() {
            hi = r.clone();
        }
        if !matches!(lo.head(), Head::NegativeInfinity) && !matches!(hi.head(), Head::Infinity) {
            break;
        }
    }
    if infinite(&lo) || infinite(&hi) {
        return Ok(None);
    }
    if compare(&lo, &hi)? != Some(-1) {
        return Ok(None);
    }
    let Some(inside) = roots_between(f, x, &lo, &hi, depth)? else {
        return Ok(None);
    };
    // a bound which cut a tail is in neither the open tail nor the open
    // interval searched: a root there was lost ([] for sqrt(x) + sqrt(3*x
    // - 2) - 2 on [2/3, oo), whose root 1 is the bound of the tail (1, oo))
    let mut found: Vec<Basic> = Vec::new();
    if matches!(a.head(), Head::NegativeInfinity) {
        match certified_sign(&crate::core::subs::subs(f, x, &lo)?)? {
            None => return Ok(None),
            Some(0) => found.push(lo.clone()),
            Some(_) => {}
        }
    }
    found.extend(inside);
    if matches!(b.head(), Head::Infinity) {
        match certified_sign(&crate::core::subs::subs(f, x, &hi)?)? {
            None => return Ok(None),
            Some(0) => found.push(hi.clone()),
            Some(_) => {}
        }
    }
    Ok(Some(found))
}

/// The roots of [`isolate_real_roots`] as a set (`real_roots_of`).
pub fn real_roots_of(f: &Basic, x: &Basic, domain: &Basic, depth: usize) -> PolyResult<Option<Basic>> {
    Ok(isolate_real_roots(f, x, domain, depth)?.map(|r| crate::sets::sets::finite_set(&r)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::add::{add, sub};
    use crate::core::mul::{div, mul};
    use crate::functions::elementary::trigonometric::{cos, cot, sin};

    fn real_symbol() -> Basic {
        crate::core::symbol::Symbol::new("x", &[(Predicate::real, true)]).0
    }

    fn shown(found: Option<Vec<Basic>>) -> Option<Vec<String>> {
        found.map(|roots| roots.iter().map(|r| r.to_string()).collect())
    }

    #[test]
    fn signs_in_the_order_of_product() {
        assert_eq!(sign_choices(0), [vec![0i64; 0]]);
        assert_eq!(sign_choices(2), [[1, 1], [1, -1], [-1, 1], [-1, -1]]);
    }

    #[test]
    fn exact_trigonometric_roots() {
        let x: Basic = real_symbol();
        let two: Basic = Basic::int(2);
        let third: Basic = Basic::rational(Int::ONE, Int::from(3u8)).unwrap();
        let angle: Basic = sub(&Basic::one(), &mul(&[two, x.clone()]).unwrap()).unwrap();
        let f: Basic = sub(&sin(&angle).unwrap(), &third).unwrap();
        assert_eq!(
            shown(trigonometric_roots(&f, &x, &Basic::zero(), &Basic::int(4)).unwrap()).unwrap(),
            [
                "1/2 - atan(3 - 2*sqrt(2))",
                "-atan(2*sqrt(2) + 3) + 1/2 + pi",
                "-atan(3 - 2*sqrt(2)) + 1/2 + pi"
            ]
        );
        // (the points u = pi which the substitution misses)
        let g: Basic = add(&[cos(&x).unwrap(), Basic::one()]).unwrap();
        assert_eq!(
            shown(trigonometric_roots(&g, &x, &Basic::int(-10), &Basic::int(10)).unwrap()).unwrap(),
            ["-3*pi", "-pi", "pi", "3*pi"]
        );
    }

    #[test]
    fn roots_with_a_shifted_angle() {
        // cos(x/2)*cos(x + pi/4)*cot(x/2) = 2 (sympy/sympy#32063 IT15)
        let x: Basic = real_symbol();
        let half: Basic = div(&x, &Basic::int(2)).unwrap();
        let shifted: Basic = add(&[x.clone(), div(&Basic::pi(), &Basic::int(4)).unwrap()]).unwrap();
        let product: Basic = mul(&[cos(&half).unwrap(), cos(&shifted).unwrap(), cot(&half).unwrap()]).unwrap();
        let f: Basic = sub(&product, &Basic::int(2)).unwrap();
        let end: Basic = mul(&[Basic::int(4), Basic::pi()]).unwrap();
        let norm: &str = "w**16 + 8*w**15 - 32*w**14 - 88*w**13 - 196*w**12 + 328*w**11 - 480*w**10 - 600*w**9 \
             - 634*w**8 + 600*w**7 - 480*w**6 - 328*w**5 - 196*w**4 + 88*w**3 - 32*w**2 - 8*w + 1";
        assert_eq!(
            shown(trigonometric_roots(&f, &x, &Basic::zero(), &end).unwrap()).unwrap(),
            [2, 3].map(|k| format!("4*atan(IndexedRoot({}, w, {}))", norm, k))
        );
    }

    #[test]
    fn roots_shared_by_the_conjugates() {
        // sqrt(2)*(x**2 - 3) without the root sqrt(3)
        let x: Basic = real_symbol();
        let root = |n: i64| crate::core::power::pow(&Basic::int(n), &Basic::half()).unwrap();
        let square: Basic = crate::core::power::pow(&x, &Basic::int(2)).unwrap();
        let p: Basic = mul(&[root(2), sub(&square, &Basic::int(3)).unwrap()]).unwrap();
        let avoided: Basic = sub(&x, &root(3)).unwrap();
        assert_eq!(
            shown(algebraic_real_roots(&p, &x, &[avoided]).unwrap()).unwrap(),
            ["-sqrt(3)"]
        );
    }
}
