//! Port of `sympy_extras/solvers/diophantine_curves.py`: curves in two unknowns.
//!
//! Integer points on plane curves of positive genus: Mordell's equation
//! `y**2 = x**3 + k` (and the cubics which reduce to it), the equations to
//! which Runge's method applies, curves whose real points are bounded, and
//! binary forms in disguise.
//!
//! Every answer is complete, with the reason written below; an equation which
//! none of the methods covers raises `NotImplementedError`.
//!
//! **Mordell's equation** `y**2 = x**3 + k`, `k != 0` (`mordell`).
//! For a solution `(x, y)` the binary cubic form
//! `F_{x,y} = X**3 - 3*x*X*Y**2 + 2*y*Y**3` has discriminant `-108*k`,
//! middle coefficients divisible by 3 (a *classical* form) and
//! `F_{x,y}(1, 0) = 1`; `x` is the value at `(1, 0)` of its Hessian
//! divided by 9. Conversely, if `F` is a classical form of discriminant
//! `-108*k` and `F(u, v) = 1`, a matrix of `SL_2(Z)` with first column
//! `(u, v)`, followed by the translation `X -> X + s*Y` which removes the
//! term in `X**2*Y`, turns `F` into some `F_{x,y}`, and `x = H(u,
//! v)/9` for the Hessian `H` of `F` (a covariant). Hence the solutions
//! are the `(H(u, v)/9, +-sqrt(x**3 + k))` for `F` in a set of
//! representatives of the `SL_2(Z)`-classes of classical forms of
//! discriminant `-108*k` and `(u, v)` the solutions of the Thue equation
//! `F(u, v) = 1` (`thue` when
//! `F` is irreducible; a linear factor `L` gives the lines `L = +-1`),
//! Mordell's reduction [Mordell]. The representatives
//! (`reduced_cubic_forms`) are found from the reduction theory of
//! binary cubic forms (Hermite, Mathews, Berwick; see [Cremona]), with
//! bounds derived here:
//!
//! * discriminant `D > 0` (three real roots): the Hessian `H = (P, Q, R)`
//!   is positive definite of discriminant `-3*D`, so every form is
//!   equivalent to one whose Hessian is reduced, `|Q| <= P <= R`; then
//!   `3*P**2 <= 4*P*R - Q**2 = 3*D`; from `H` and `A` the other
//!   coefficients follow, `C = (B**2 - P)/(3*A)`, `D' = (B*C - Q)/(9*A)`,
//!   and `B` is a root of `P*B**2 - 3*A*Q*B + 9*A**2*R - P**2`, whose
//!   discriminant `4*P**3 - 27*A**2*D` bounds `A`; `A = 0` gives
//!   `B**2 = P`;
//! * `D < 0` (one real root `theta`, complex roots `phi`,
//!   `conjugate(phi)`): every form is equivalent to one whose root `phi`
//!   in the upper half plane lies in the fundamental domain `|Re phi| <=
//!   1/2`, `|phi| >= 1`; from `|D| = 4*A**4*Im(phi)**2*|theta -
//!   phi|**4`: `27*A**4 <= 16*|D|`, `|theta - Re phi| <= (|D|/(3*A**4))**(1/4)`,
//!   `Im(phi)**2 <= (|D|/(4*A**4))**(1/3)`, which bound `B = -A*(theta +
//!   2*Re phi)` and `C = A*(2*theta*Re phi + |phi|**2)`; `D'` is a root of
//!   the discriminant, quadratic in it. The forms found are kept when their
//!   root `phi` is in the fundamental domain, which is decided exactly
//!   from the signs of the cubic at rational points. `A = 0` gives
//!   `Y*(B*X**2 + C*X*Y + D'*Y**2)` with a reduced definite quadratic.
//!
//! The Thue solver works in the order `Z[a0*theta]` (`a0` the leading
//! coefficient), whose units it looks for up to a logarithm of 64: each form is
//! first replaced by an equivalent one with a small leading coefficient
//! `F(u, v)`. When that fails and the form has one real root, the
//! fundamental unit and the elements of the norm are found by a walk along the
//! units (`_walk_along_units`, Voronoi's chain of relative minima done
//! with LLL), up to a logarithm of 236, beyond which the floating point
//! constants of the solver's reduction step overflow; then
//! `NotImplementedError` (for instance `k = 264`, `278`, and about half
//! of the `k` near 1000 which the first search does not solve).
//!
//! **Cubics.** `alpha*u**2 + beta(v)*u + gamma(v) = 0` with `alpha` a
//! nonzero integer becomes `W**2 = g(v)` with `W = 2*alpha*u + beta(v)`
//! and `g = beta**2 - 4*alpha*gamma`. For a cubic `g = a*v**3 + b*v**2 +
//! c*v + d` with `b**2 = 3*a*c`, `g = a*(v + e)**3 + k0`; the
//! substitutions `X = nu*(s*v + r)`, `Y = mu*s**2*W` (`e = r/s`,
//! `a*s*mu**2 = nu**3`) give Mordell's equation, and the solutions are
//! mapped back with their congruence conditions. `W**2 = a*(v + e)**3`
//! (`k0 = 0`, a cusp) has the families `X = n**2`, `Y = n**3` restricted
//! to the residues of `n` where the values are integers. The other cubics
//! (`y**2 = x**3 + p*x + q` with `p != 0`) need elliptic logarithms or the
//! class groups of cubic fields and raise `NotImplementedError`.
//!
//! **Runge's method** for `Z**m = F(x)` (`superelliptic`), when some
//! `m1 >= 2` divides `m` and `deg F` and the leading coefficient of
//! `F` is an `m1`-th power: `F = P**m1 + R` with `P` the polynomial
//! part of `F**(1/m1)` at infinity and `deg R < deg F - deg P`. With
//! `delta` the common denominator of `P`, `Pt = delta*P` and `Rt =
//! delta**m1*R`, a solution gives `Y = Z**(m/m1)` and `(delta*Y)**m1 -
//! Pt(x)**m1 = Rt(x)`. Either `Rt(x) = 0` or `delta*Y != +-Pt(x)`,
//! and then `|Pt(x)|**(m1 - 1) <= K*|Rt(x)|` (`K = 1` for an even
//! `m1`, since `|a**m1 - b**m1| >= max(a, b)**(m1 - 1)` for distinct
//! `a, b >= 0`; `K = 2**(m1 - 1)` for an odd `m1`, since
//! `(t**m1 - 1)/(t - 1) >= 2**(1 - m1)` for every real `t`). So `x`
//! is a root of `Rt` or `Pt(x)**(2*m1 - 2) <= K**2*Rt(x)**2`, which,
//! the degree of the left side being the larger, holds only between the
//! extreme real roots of the difference (isolated exactly). For an even
//! `m` and a negative leading coefficient of even degree, `F(x) >= 0`
//! holds only between the extreme real roots of `F`. The equations
//! `c*(y + e)**m = f(x)` (separated variables) are brought to this form.
//!
//! **Bounded curves.** When the form of highest degree has no real zero, the
//! real points of the curve are bounded; the extreme abscissae of a compact
//! real curve are roots of the discriminant of the polynomial in `y`
//! (the curve has a vertical tangent there), so `x` is bounded by the real
//! roots of the discriminant, and each `x` is solved for `y`.
//!
//! **Shifted forms.** `P(x, y) = g(F(x - a, y - b))` with `F` a binary
//! form and `g` a polynomial (`a, b` rational, found from the terms of
//! the two highest degrees): no integer solutions when `g` has no rational
//! root; for a root `r` and `deg F >= 3`, `F(q*x - q*a, q*y - q*b) =
//! r*q**deg F` (`q` the denominator of `a` and `b`) is a Thue
//! equation, solved by the binary form solver of
//! `diophantine`.
//!
//! Every finite list of solutions is checked by substitution before it is
//! returned. `diop_curve` is the entry point for an equation in two
//! unknowns; `diophantine` calls it
//! for the equations of two unknowns which are not a binary form plus a
//! constant.
//!
//! Behaviour decisions (also in `docs/conventions.md`): the families of
//! the cusp `y**2 = x**3` and of the cubics reducing to it are written in
//! the parameter `t` (or the `param` given); a curve of positive genus
//! which none of the methods covers raises `NotImplementedError` instead of
//! returning the solutions of a search in a box; a bound which asks to
//! examine more than `ENUMERATION_LIMIT` values of `x` raises
//! `NotImplementedError` too.
//!
//! References
//! ==========
//!
//! * \[Mordell\] L. J. Mordell, *Diophantine Equations*, Academic Press, 1969,
//!   chapter 26 (the equation `y**2 = x**3 + k` and binary cubic forms).
//! * \[Cremona\] J. E. Cremona, *Reduction of binary cubic and quartic forms*,
//!   LMS Journal of Computation and Mathematics 2 (1999), 62-92.
//! * \[Runge\] C. Runge, *Ueber ganzzahlige Lösungen von Gleichungen zwischen
//!   zwei Veränderlichen*, J. reine angew. Math. 100 (1887), 425-435; P. G.
//!   Walsh, *A quantitative version of Runge's theorem on Diophantine
//!   equations*, Acta Arithmetica 62 (1992), 157-172.
//! * \[GPZ\] J. Gebel, A. Pethő, H. G. Zimmer, *On Mordell's equation*,
//!   Compositio Mathematica 110 (1998), 335-367 (the tables of solutions
//!   used by the tests).

#![allow(non_snake_case)]
#![allow(clippy::mutable_key_type)]
#![allow(clippy::type_complexity)]
#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet};

use crate::core::basic::Basic;
use crate::core::evalf::{Complex, Real};
use crate::core::intfunc::{igcdex, integer_nthroot};
use crate::error::{arithmetic_error, is_overflow, value_error, PolyError, PolyResult};
use crate::ntheory::factor_::factorint;
use crate::numbers::*;
use crate::polys::densearith::{dup_add, dup_div, dup_mul, dup_mul_ground, dup_pow, dup_sub};
use crate::polys::densebasic::dup_strip;
use crate::polys::densetools::{dup_compose, dup_eval};
use crate::polys::domains::{QQ, ZZ};
use crate::polys::factortools::dup_zz_factor;
use crate::polys::polytools::{Poly, PolyOrExpr};
use crate::polys::rootisolation::{dup_count_real_roots, dup_isolate_real_roots};
use crate::solvers::diophantine::{
    at_point, integer_of, name_of, not_implemented, parameter, parameter_or_t, printed, sign, solve,
    DiophantineEquation, Solutions,
};
use crate::solvers::thue_equation::{
    bits as precision_bits, cabs, im, lll, nint, normalized, polynomial_roots, re, short_vectors, AtPrecision, Mp,
    Order, OrderElement, ThueEquation, PRECISION,
};

type R = PolyResult<Basic>;

/// The coefficients `(A, B, C, D)` of `A*X**3 + B*X**2*Y + C*X*Y**2 +
/// D*Y**3`.
pub type CubicForm = [Int; 4];
/// An integer point.
pub type Point = (Int, Int);
/// A polynomial in two unknowns: the coefficients by the exponents of the
/// first and of the second.
type Terms = BTreeMap<(u32, u32), Int>;
/// The same with rational coefficients.
type RationalTerms = BTreeMap<(u32, u32), Rat>;
/// Solutions as pairs of expressions.
type Pairs = BTreeSet<(Basic, Basic)>;

/// The largest number of values of `x` which a bound may ask to examine.
pub const ENUMERATION_LIMIT: i64 = 2_000_000;
/// The largest period of the integrality conditions of a family.
const PERIOD_LIMIT: i64 = 10_000;

// ---------------------------------------------------------------------------
// small helpers

fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn power(b: &Basic, e: usize) -> R {
    crate::core::power::pow(b, &Basic::int(e as i64))
}
fn integer(n: &Int) -> Basic {
    Basic::integer(n.clone())
}
fn divides(d: &Int, n: &Int) -> bool {
    mod_floor(n, d).is_zero()
}
fn rats(f: &[Int]) -> Vec<Rat> {
    f.iter().map(rat_from_int).collect()
}
/// `f64(p/q)`, correctly rounded as Python's `p/q` of integers.
fn ratio(p: &Int, q: &Int) -> f64 {
    rat_from_parts(p.clone(), q.clone()).to_f64().value()
}
fn small(n: &Int) -> i64 {
    i64::try_from(n).expect("a machine integer")
}
/// The binomial coefficient (`math.comb`).
fn comb(n: u32, k: u32) -> Int {
    let mut result: Int = Int::ONE;
    for i in 0..k {
        result = result * int(i64::from(n - i)) / int(i64::from(i) + 1);
    }
    result
}
/// The least common multiple of the denominators.
fn common_denominator<'a>(values: impl Iterator<Item = &'a Rat>) -> Int {
    values.fold(Int::ONE, |l, c| lcm(&l, &denom(c)))
}

/// The integer `b` with `b**m == n` (the nonnegative one for an even `m`),
/// `None` when there is none.
fn nth_root(n: &Int, m: usize) -> PolyResult<Option<Int>> {
    if !is_negative(n) {
        let (r, exact) = integer_nthroot(n, &Int::from(m))?;
        return Ok(if exact { Some(r) } else { None });
    }
    if m % 2 == 0 {
        return Ok(None);
    }
    let (r, exact) = integer_nthroot(&-n, &Int::from(m))?;
    Ok(if exact { Some(-r) } else { None })
}

/// Every integer `z` with `z**m == n`.
fn all_nth_roots(n: &Int, m: usize) -> PolyResult<Vec<Int>> {
    Ok(match nth_root(n, m)? {
        None => Vec::new(),
        Some(r) if m % 2 == 0 && !r.is_zero() => vec![-&r, r],
        Some(r) => vec![r],
    })
}

/// The integer roots of a nonzero polynomial with integer coefficients
/// (dense, highest degree first).
fn integer_roots(f: &[Int]) -> PolyResult<Vec<Int>> {
    let g: Vec<Int> = dup_strip(f, &ZZ);
    if g.is_empty() {
        return Err(value_error(
            "the zero polynomial has every integer as a root".to_string(),
        ));
    }
    if g.len() == 1 {
        return Ok(Vec::new());
    }
    // the factors are primitive with a positive leading coefficient
    let mut roots: Vec<Int> = dup_zz_factor(&g, &ZZ)?
        .1
        .iter()
        .filter(|(h, _)| h.len() == 2 && h[0] == Int::ONE)
        .map(|(h, _)| -&h[1])
        .collect();
    roots.sort();
    Ok(roots)
}

/// The rational roots of a nonzero polynomial with rational coefficients.
fn rational_roots(f: &[Rat]) -> PolyResult<Vec<Rat>> {
    let g: Vec<Rat> = dup_strip(f, &QQ);
    if g.len() < 2 {
        return Ok(Vec::new());
    }
    let common: Rat = rat_from_int(&common_denominator(g.iter()));
    let cleared: Vec<Int> = g.iter().map(|c| numer(&(c * &common))).collect();
    let mut roots: Vec<Rat> = dup_zz_factor(&cleared, &ZZ)?
        .1
        .iter()
        .filter(|(h, _)| h.len() == 2)
        .map(|(h, _)| rat_from_parts(-&h[1], h[0].clone()))
        .collect();
    roots.sort();
    Ok(roots)
}

/// Integers `lo <= hi` with every real root of `f` in `[lo, hi]`; `None`
/// when `f` has no real root.
fn real_root_range(f: &[Int]) -> Option<(Int, Int)> {
    let intervals = dup_isolate_real_roots(&rats(&dup_strip(f, &ZZ)), None);
    let lo: &Rat = intervals.iter().map(|((a, _), _)| a).min()?;
    let hi: &Rat = intervals.iter().map(|((_, b), _)| b).max()?;
    Some((rat_floor(lo), rat_ceil(hi)))
}

fn check_size(lo: &Int, hi: &Int, what: &str) -> PolyResult<()> {
    let count: Int = hi - lo + Int::ONE;
    if count > int(ENUMERATION_LIMIT) {
        return Err(not_implemented(format!(
            "{} asks to examine the {} integers of [{}, {}], more than ENUMERATION_LIMIT",
            what, count, lo, hi
        )));
    }
    Ok(())
}

/// The integers of `[lo, hi]`.
fn span(lo: &Int, hi: &Int) -> impl Iterator<Item = Int> {
    let hi: Int = hi.clone();
    std::iter::successors(Some(lo.clone()), |v| Some(v + Int::ONE)).take_while(move |v| *v <= hi)
}

fn evaluate(terms: &Terms, x: &Int, y: &Int) -> Int {
    let mut total: Int = Int::ZERO;
    for ((i, j), c) in terms {
        total += c * x.pow(*i as usize) * y.pow(*j as usize);
    }
    total
}

fn term(terms: &Terms, i: u32, j: u32) -> Int {
    terms.get(&(i, j)).cloned().unwrap_or(Int::ZERO)
}

/// The coefficient of `u**j` (`u` the second unknown) as a dense polynomial
/// in the first.
fn column(terms: &Terms, j: u32) -> Vec<Int> {
    match terms.keys().filter(|(_, k)| *k == j).map(|(i, _)| *i).max() {
        None => Vec::new(),
        Some(top) => dup_strip(&(0..=top).rev().map(|i| term(terms, i, j)).collect::<Vec<Int>>(), &ZZ),
    }
}

fn swapped(terms: &Terms) -> Terms {
    terms.iter().map(|((i, j), c)| ((*j, *i), c.clone())).collect()
}

fn content<'a>(values: impl Iterator<Item = &'a Int>) -> Int {
    values.fold(Int::ZERO, |g, v| gcd(&g, v))
}

/// The largest `s > 0` with `s**2` dividing `n != 0`.
fn square_part(n: &Int) -> Int {
    let mut s: Int = Int::ONE;
    for (p, e) in factorint(&abs(n), None) {
        if p > Int::ZERO {
            s *= p.pow((e / 2) as usize);
        }
    }
    s
}

/// The highest total degree of the terms.
fn total_degree(terms: &Terms) -> u32 {
    terms.keys().map(|(i, j)| i + j).max().unwrap_or(0)
}

/// The coefficients of `x**(d - k)*y**k`, `k = 0, ..., d`.
fn top_form(terms: &Terms, d: u32) -> Vec<Int> {
    (0..=d).map(|k| term(terms, d - k, k)).collect()
}

// ---------------------------------------------------------------------------
// binary cubic forms

/// The discriminant `B**2*C**2 - 4*A*C**3 - 4*B**3*D - 27*A**2*D**2 +
/// 18*A*B*C*D` of `A*X**3 + B*X**2*Y + C*X*Y**2 + D*Y**3`.
pub fn cubic_discriminant(form: &CubicForm) -> Int {
    let [a, b, c, d] = form;
    b * b * c * c - int(4) * a * c.pow(3) - int(4) * b.pow(3) * d - int(27) * a * a * d * d + int(18) * a * b * c * d
}

/// The Hessian `(B**2 - 3*A*C, B*C - 9*A*D, C**2 - 3*B*D)` of the form, the
/// coefficients of a quadratic form covariant under `SL_2(Z)`, of
/// discriminant `-3` times that of the cubic.
pub fn cubic_hessian(form: &CubicForm) -> [Int; 3] {
    let [a, b, c, d] = form;
    [b * b - int(3) * a * c, b * c - int(9) * a * d, c * c - int(3) * b * d]
}

/// The square root of a perfect square.
fn exact_sqrt(n: &Int) -> Option<Int> {
    if is_negative(n) {
        return None;
    }
    let s: Int = isqrt(n);
    if &s * &s == *n {
        Some(s)
    } else {
        None
    }
}

/// The forms of discriminant `D > 0` whose Hessian is `(P, Q, R)`, `P > 0`.
fn forms_with_hessian(P: &Int, Q: &Int, R: &Int, D: &Int) -> PolyResult<Vec<CubicForm>> {
    let mut found: Vec<CubicForm> = Vec::new();
    if let Some(root) = exact_sqrt(P) {
        // A = 0: P = B**2, Q = B*C, R = C**2 - 3*B*D
        for B in [root.clone(), -root] {
            if divides(&B, Q) {
                let C: Int = div_floor(Q, &B);
                let numerator: Int = &C * &C - R;
                let three: Int = int(3) * &B;
                if divides(&three, &numerator) {
                    found.push([Int::ZERO, B, C, div_floor(&numerator, &three)]);
                }
            }
        }
    }
    let mut size: Int = Int::ONE;
    let largest: Int = isqrt(&div_floor(&(int(4) * P.pow(3)), &(int(27) * D)));
    while size <= largest {
        crate::timeout::check()?;
        for A in [size.clone(), -&size] {
            // P*B**2 - 3*A*Q*B + 9*A**2*R - P**2 = 0
            let square: Int = int(9) * &A * &A;
            let disc: Int = &square * Q * Q - int(4) * P * (&square * R - P * P);
            let Some(s) = exact_sqrt(&disc) else { continue };
            let middle: Int = int(3) * &A * Q;
            let numerators: BTreeSet<Int> = [&middle + &s, &middle - &s].into_iter().collect();
            let double: Int = int(2) * P;
            for numerator in numerators {
                if !divides(&double, &numerator) {
                    continue;
                }
                let B: Int = div_floor(&numerator, &double);
                let (top, below) = (&B * &B - P, int(3) * &A);
                if !divides(&below, &top) {
                    continue;
                }
                let C: Int = div_floor(&top, &below);
                let (top, below) = (&B * &C - Q, int(9) * &A);
                if !divides(&below, &top) {
                    continue;
                }
                found.push([A.clone(), B, C, div_floor(&top, &below)]);
            }
        }
        size += Int::ONE;
    }
    found.retain(|f| {
        let [p, q, r] = cubic_hessian(f);
        p == *P && q == *Q && r == *R && cubic_discriminant(f) == *D
    });
    Ok(found)
}

/// Forms of discriminant `D > 0` with a reduced Hessian.
fn positive_forms(D: &Int, classical: bool) -> PolyResult<Vec<CubicForm>> {
    let step: Int = int(if classical { 9 } else { 1 });
    let three: Int = int(3);
    let mut forms: Vec<CubicForm> = Vec::new();
    let largest: Int = isqrt(D);
    let mut P: Int = step.clone();
    while P <= largest {
        crate::timeout::check()?;
        let mut Q: Int = -&P;
        while Q <= P {
            let numerator: Int = &three * D + &Q * &Q;
            let below: Int = int(4) * &P;
            if divides(&below, &numerator) {
                let R: Int = div_floor(&numerator, &below);
                if R >= P && divides(&step, &R) {
                    for form in forms_with_hessian(&P, &Q, &R, D)? {
                        if !classical || (divides(&three, &form[1]) && divides(&three, &form[2])) {
                            forms.push(form);
                        }
                    }
                }
            }
            Q += &step;
        }
        P += &step;
    }
    Ok(forms)
}

fn rat_sign(v: &Rat) -> i64 {
    sign(&numer(v))
}

/// The sign of `t - theta` for the only real root `theta` of `A*X**3 +
/// B*X**2 + C*X + D` (`A != 0`, negative discriminant).
fn below(form: &CubicForm, t: &Rat) -> i64 {
    let value: Rat = dup_eval(&rats(form), t, &QQ);
    sign(&form[0]) * rat_sign(&value)
}

/// Whether the complex root `phi` of a form of negative discriminant with
/// `A != 0` lies in `|Re phi| <= 1/2`, `|phi| >= 1`.
fn is_reduced_negative(form: &CubicForm) -> bool {
    let [a, b, c, d] = form;
    // 2*Re(phi) = -B/A - theta
    let middle: Rat = rat_from_parts(-b, a.clone());
    if below(form, &(&middle - Rat::ONE)) > 0 || below(form, &(&middle + Rat::ONE)) < 0 {
        return false;
    }
    if d.is_zero() {
        // theta = 0 and |phi|**2 = C/A
        return rat_from_parts(c.clone(), a.clone()) >= Rat::ONE;
    }
    // theta*|phi|**2 = -D/A, of the sign of theta
    let product: Rat = rat_from_parts(-d, a.clone());
    if product > Rat::ZERO {
        return below(form, &product) >= 0;
    }
    below(form, &product) <= 0
}

/// The multiples of `step` in `[-bound, bound]`.
fn multiples(bound: i64, step: i64) -> impl Iterator<Item = i64> {
    let largest: i64 = bound / step;
    (-largest..=largest).map(move |k| k * step)
}

/// Forms of discriminant `-N < 0` whose complex root is in the fundamental
/// domain.
fn negative_forms(N: &Int, classical: bool) -> PolyResult<Vec<CubicForm>> {
    let step: i64 = if classical { 3 } else { 1 };
    let mut forms: Vec<CubicForm> = Vec::new();
    // A = 0: Y*(B*X**2 + C*X*Y + D*Y**2) with |C| <= |B| <= |D|, N = B**2*(4*B*D - C**2)
    let mut size: i64 = step;
    while int(3) * int(size).pow(4) <= *N {
        let square: Int = int(size).pow(2);
        if divides(&square, N) {
            let M: Int = div_floor(N, &square);
            for B in [int(size), int(-size)] {
                let four: Int = int(4) * &B;
                for C in multiples(size, step) {
                    let numerator: Int = &M + int(C).pow(2);
                    if divides(&four, &numerator) {
                        let D: Int = div_floor(&numerator, &four);
                        if abs(&D) >= int(size) {
                            forms.push([Int::ZERO, B.clone(), int(C), D]);
                        }
                    }
                }
            }
        }
        size += step;
    }
    let mut size: i64 = 1;
    while int(27) * int(size).pow(4) <= int(16) * N {
        let fourth: Int = int(size).pow(4);
        let T: f64 = ratio(N, &(int(3) * &fourth)).powf(0.25);
        let E: f64 = ratio(N, &(int(4) * &fourth)).powf(1.0 / 3.0);
        let bmax: i64 = (size as f64 * (T + 1.5)) as i64 + 2;
        let cmax: i64 = (size as f64 * (0.75 + T + E)) as i64 + 2;
        for A in [int(size), int(-size)] {
            let qa: Int = int(-27) * &A * &A;
            let (four_qa, double) = (int(4) * &qa, int(2) * &qa);
            for b in multiples(bmax, step) {
                crate::timeout::check()?;
                let B: Int = int(b);
                let (cube, square) = (int(4) * B.pow(3), B.pow(2));
                for c in multiples(cmax, step) {
                    let C: Int = int(c);
                    // the discriminant, quadratic in D, equals -N
                    let qb: Int = int(18) * &A * &B * &C - &cube;
                    let qc: Int = &square * &C * &C - int(4) * &A * C.pow(3) + N;
                    let disc: Int = &qb * &qb - &four_qa * qc;
                    let Some(s) = exact_sqrt(&disc) else { continue };
                    let numerators: BTreeSet<Int> = [&s - &qb, -&qb - &s].into_iter().collect();
                    for numerator in numerators {
                        if divides(&double, &numerator) {
                            let form: CubicForm = [A.clone(), B.clone(), C.clone(), div_floor(&numerator, &double)];
                            if is_reduced_negative(&form) {
                                forms.push(form);
                            }
                        }
                    }
                }
            }
        }
        size += 1;
    }
    forms.retain(|f| cubic_discriminant(f) == -N);
    Ok(forms)
}

/// Binary cubic forms `(A, B, C, D)` with integer coefficients and the given
/// nonzero discriminant, one at least in each class under `SL_2(Z)` (a class
/// may have several on the boundary of the reduction domain; of those
/// related by a matrix with entries -1, 0, 1 the first is kept): for a
/// positive discriminant those with a reduced Hessian, for a negative one
/// those whose complex root `phi` in the upper half plane has `|Re phi| <=
/// 1/2` and `|phi| >= 1` (see the module documentation for the bounds). With
/// `classical`, only the forms with `B` and `C` divisible by 3 (a set of
/// forms stable under `SL_2(Z)`).
pub fn reduced_cubic_forms(discriminant: &Int, classical: bool) -> PolyResult<Vec<CubicForm>> {
    if discriminant.is_zero() {
        return Err(value_error(
            "the forms of discriminant 0 have a repeated factor".to_string(),
        ));
    }
    let mut found: Vec<CubicForm> = if *discriminant > Int::ZERO {
        positive_forms(discriminant, classical)?
    } else {
        negative_forms(&-discriminant, classical)?
    };
    // the forms with a small positive leading coefficient are kept first
    found.sort_by_key(|f| (f[0] <= Int::ZERO, abs(&f[0]), f.clone()));
    found.dedup();
    Ok(distinct_classes(&found, &[1]))
}

/// `F(p + q*t, r + s*t)` as a dense polynomial in `t`.
fn form_on_line(form: &[Int], p: &Int, q: &Int, r: &Int, s: &Int) -> Vec<Int> {
    let n: usize = form.len() - 1;
    let first: Vec<Int> = dup_strip(&[q.clone(), p.clone()], &ZZ);
    let second: Vec<Int> = dup_strip(&[s.clone(), r.clone()], &ZZ);
    let mut total: Vec<Int> = Vec::new();
    for (i, coefficient) in form.iter().enumerate() {
        let product: Vec<Int> = dup_mul(&dup_pow(&first, n - i, &ZZ), &dup_pow(&second, i, &ZZ), &ZZ);
        total = dup_add(&total, &dup_mul_ground(&product, coefficient, &ZZ), &ZZ);
    }
    total
}

/// The matrices of `GL_2(Z)` with entries -1, 0, 1: they relate the forms
/// found twice on the boundary.
fn small_matrices() -> Vec<[i64; 4]> {
    let mut matrices: Vec<[i64; 4]> = Vec::new();
    for p in -1..=1i64 {
        for q in -1..=1 {
            for r in -1..=1 {
                for s in -1..=1 {
                    if (p * s - q * r).abs() == 1 {
                        matrices.push([p, q, r, s]);
                    }
                }
            }
        }
    }
    matrices
}

/// `F(p*X + q*Y, r*X + s*Y)`.
fn transformed(form: &CubicForm, p: &Int, q: &Int, r: &Int, s: &Int) -> CubicForm {
    let values: Vec<Int> = form_on_line(form, q, p, s, r);
    let mut result: CubicForm = [Int::ZERO, Int::ZERO, Int::ZERO, Int::ZERO];
    let missing: usize = 4 - values.len();
    for (k, v) in values.into_iter().enumerate() {
        result[missing + k] = v;
    }
    result
}

/// The forms less those equal to `F(p*X + q*Y, r*X + s*Y)` for a form `F`
/// kept before and a matrix with entries -1, 0, 1 of determinant in
/// `determinants` (each class keeps at least one form).
fn distinct_classes(forms: &[CubicForm], determinants: &[i64]) -> Vec<CubicForm> {
    let matrices: Vec<[i64; 4]> = small_matrices();
    let mut kept: Vec<CubicForm> = Vec::new();
    let mut seen: BTreeSet<CubicForm> = BTreeSet::new();
    for form in forms {
        if seen.contains(form) {
            continue;
        }
        kept.push(form.clone());
        for [p, q, r, s] in &matrices {
            if determinants.contains(&(p * s - q * r)) {
                seen.insert(transformed(form, &int(*p), &int(*q), &int(*r), &int(*s)));
            }
        }
    }
    kept
}

/// Whether `F(u, v) = 1` has no solution modulo 16, 81, 25, 49 or a prime `p
/// < 50` dividing the discriminant (then it has no integer solution).
fn locally_unsolvable(form: &CubicForm) -> bool {
    let D: Int = cubic_discriminant(form);
    let mut moduli: Vec<i64> = vec![16, 81];
    for p in [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47] {
        if divides(&int(p), &D) {
            moduli.push(if p < 8 { p * p } else { p });
        }
    }
    moduli.into_iter().any(|m| {
        let c: Vec<i64> = form.iter().map(|v| small(&mod_floor(v, &int(m)))).collect();
        !(0..m).any(|u| {
            (0..m).any(|v| (c[0] * u * u * u + c[1] * u * u * v + c[2] * u * v * v + c[3] * v * v * v) % m == 1)
        })
    })
}

// ---------------------------------------------------------------------------
// Thue equations of complex cubic orders with large units

/// The exponent of ten of the scale of the rounded Minkowski coordinates in
/// the walk along the units (`_WALK_SCALE = 10**20`).
const WALK_SCALE_DIGITS: usize = 20;
/// The largest logarithm of a fundamental unit looked for by the walk: the
/// Thue solver keeps `exp(3*(log|eta| + c))` as a float in its reduction
/// step, which overflows beyond about 236.
const WALK_LIMIT: i64 = 240;

fn combine(coefficients: &[Int], elements: &[OrderElement]) -> OrderElement {
    let mut total: OrderElement = vec![Int::ZERO; elements[0].len()];
    for (c, element) in coefficients.iter().zip(elements) {
        if !c.is_zero() {
            for (t, v) in total.iter_mut().zip(element) {
                *t += c * v;
            }
        }
    }
    total
}

/// `b/a` when it lies in `Z[alpha]`, exactly (the multiplication by `a`
/// solved in the coordinates).
fn quotient(order: &Order, a: &[Int], b: &[Int]) -> Option<OrderElement> {
    let n: usize = order.n;
    let mut columns: Vec<OrderElement> = Vec::new();
    let mut current: OrderElement = order.one();
    let mut alpha: OrderElement = vec![Int::ZERO; n];
    alpha[1] = Int::ONE;
    for _ in 0..n {
        columns.push(order.multiply(a, &current));
        current = order.multiply(&current, &alpha);
    }
    let rows: Vec<Vec<Rat>> = (0..n)
        .map(|i| columns.iter().map(|c| rat_from_int(&c[i])).collect())
        .collect();
    let solution: Vec<Rat> = crate::solvers::thue_equation::solve_rational(&rows, &rats(b))?;
    if solution.iter().any(|v| !rat_is_integer(v)) {
        return None;
    }
    Some(solution.iter().map(numer).collect())
}

/// The value of an element at a real root.
fn at_real(element: &[Int], root: &Real, mp: Mp) -> Real {
    let mut total: Real = mp.zero();
    for c in element.iter().rev() {
        total = &total * root + mp.int(c);
    }
    total
}

/// The value of an element at a complex root.
fn at_complex(element: &[Int], root: &Complex, mp: Mp) -> Complex {
    let mut total: Complex = mp.cint(&Int::ZERO);
    for c in element.iter().rev() {
        total = &total * root + mp.cint(c);
    }
    total
}

/// The fundamental unit `eta` (with `|sigma_1(eta)| > 1`) of `Z[alpha]`,
/// `alpha` a root of a monic cubic `g` with one real root (`sigma_1` the real
/// embedding, `sigma_2` a complex one), the elements of norm `+-norm` modulo
/// the units, and `log|sigma_1(eta)|`.
///
/// An element `beta` with `|sigma_1(beta)| = s e**l` and `|sigma_2(beta)| =
/// s e**(-l/2)`, `s = |N(beta)|**(1/3)`, is a vector of length at most
/// `sqrt(3) e**1.5 s` of the Minkowski lattice scaled by `e**-k` on the real
/// place and `e**(k/2)` on the complex one, for the integer `k` with `k <= l
/// < k + 1` (a scaling of determinant one). For `k = 0, 1, 2, ...` the
/// vectors of that length are enumerated completely (Fincke–Pohst) on a basis
/// reduced by LLL and carried to the next `k`, so that the rounded scaled
/// coordinates keep the same number of digits however large the elements (the
/// conjugates are computed at a precision growing with `k`, enough for the
/// cancellation in `sigma_2`). The units therefore come in the order of their
/// logarithms `l >= 0` and the first one is the fundamental unit; the walk
/// goes on to `k = l + 3`, beyond one period, so that it meets a member of
/// every class of elements of the norm (each class has one with `0 <= l <
/// log|sigma_1(eta)|`). The elements are checked by their exact norms.
/// `NotImplemented` when no unit has a logarithm up to [`WALK_LIMIT`].
///
/// This is the classical search for the fundamental unit of a complex cubic
/// field by the chain of its relative minima (Voronoi's algorithm, see H.
/// Cohen, *A Course in Computational Algebraic Number Theory*, 1993, section
/// 6.4), done here with LLL and an enumeration.
fn walk_along_units(g: &[Int], norm: &Int) -> PolyResult<(OrderElement, Vec<OrderElement>, f64)> {
    let order: Order = Order::new(g, PRECISION)?;
    let abs_norm: Int = abs(norm);
    let norm_f: f64 = abs_norm.to_f64().value();
    let size: f64 = norm_f.powf(1.0 / 3.0);
    let radius: f64 = 1.01 * 3f64.sqrt() * 1.5f64.exp() * size.max(1.0) * 1e20;
    let mut basis: Vec<OrderElement> = (0..3)
        .map(|i| (0..3).map(|j| int(i64::from(i == j))).collect())
        .collect();
    let mut units: Vec<(f64, OrderElement)> = Vec::new();
    let mut found: BTreeSet<OrderElement> = BTreeSet::new();
    let mut candidates: Vec<(f64, OrderElement)> = Vec::new();
    let mut period: Option<f64> = None;
    let mut digits: usize = 0;
    let largest: Int = g.iter().map(abs).max().expect("coefficients");
    let margin: usize = 60 + 3 * largest.to_string().len();
    let mut mp: Mp = Mp {
        prec: precision_bits(PRECISION),
    };
    let mut real: Real = mp.zero();
    let mut imaginary: Complex = mp.cint(&Int::ZERO);
    let mut k: i64 = 0;
    while !matches!(period, Some(p) if k as f64 > p + 3.0) {
        crate::timeout::check()?;
        if k > WALK_LIMIT {
            return Err(not_implemented(format!(
                "no unit of Z[alpha] with a logarithm up to {}",
                WALK_LIMIT
            )));
        }
        // sigma_2 of an element with coordinates of size e**k*|alpha|**2 is about e**(-k/2): 0.65*k digits
        // cancel, then the 20 of the scale and a margin for the size of the roots
        let wanted: usize = (0.7 * k as f64) as usize + margin;
        if wanted > digits {
            digits = wanted + 100;
            mp = Mp {
                prec: precision_bits(digits),
            };
            let roots: Vec<Complex> = polynomial_roots(g, mp)?.0;
            real = re(roots
                .iter()
                .min_by(|a, b| cabs(&mp.c(im(a))).partial_cmp(&cabs(&mp.c(im(b)))).unwrap())
                .expect("a root"));
            imaginary = roots
                .iter()
                .max_by(|a, b| im(a).partial_cmp(&im(b)).unwrap())
                .expect("a root")
                .clone();
        }
        let scale: Real = mp.int(&int(10).pow(WALK_SCALE_DIGITS));
        let down: Real = mp.small(-k).expp() * &scale;
        let up: Real = (mp.small(k) / mp.small(2)).expp() * &scale;
        let mut rows: Vec<Vec<Int>> = Vec::new();
        for (i, element) in basis.iter().enumerate() {
            let first: Real = at_real(element, &real, mp);
            let second: Complex = at_complex(element, &imaginary, mp);
            let mut row: Vec<Int> = vec![
                nint(&(first * &down)),
                nint(&(re(&second) * &up)),
                nint(&(im(&second) * &up)),
            ];
            row.extend((0..3).map(|j| int(i64::from(i == j))));
            rows.push(row);
        }
        let reduced: Vec<Vec<Int>> = lll(&rows)?;
        basis = reduced.iter().map(|row| combine(&row[3..], &basis)).collect();
        let lattice: Vec<Vec<Int>> = reduced.iter().map(|row| row[..3].to_vec()).collect();
        for combination in short_vectors(&lattice, radius, 200000)? {
            let combination: Vec<Int> = combination.iter().map(|c| int(*c)).collect();
            let element: OrderElement = combine(&combination, &basis);
            if element.iter().all(|c| c.is_zero()) || found.contains(&element) {
                continue;
            }
            found.insert(element.clone());
            let value: Int = abs(&order.norm(&element));
            if value != Int::ONE && value != abs_norm {
                continue;
            }
            let logarithm: f64 = cabs(&mp.c(at_real(&element, &real, mp))).lnp().to_f64().value();
            if value == Int::ONE && logarithm > 1e-6 {
                units.push((logarithm, element.clone()));
                period = Some(match period {
                    Some(p) => p.min(logarithm),
                    None => logarithm,
                });
            }
            if value == abs_norm {
                candidates.push((logarithm - norm_f.ln() / 3.0, element));
            }
        }
        k += 1;
    }
    let period: f64 = period.ok_or_else(|| not_implemented("no unit found".to_string()))?;
    let by_size = |a: &(f64, OrderElement), b: &(f64, OrderElement)| a.partial_cmp(b).unwrap();
    let eta: OrderElement = units.into_iter().min_by(by_size).expect("a unit").1;
    let inverse: OrderElement = order.inverse_unit(&eta)?;
    // the member of each class with the logarithm in [-period/2, period/2]
    // (smaller heights, smaller constants in the bounds of the Thue solver)
    let mut centred: Vec<(f64, OrderElement)> = Vec::new();
    for (logarithm, element) in candidates {
        let shift: i64 = round_ties_even(logarithm / period);
        let moved: OrderElement = match shift.cmp(&0) {
            std::cmp::Ordering::Greater => order.multiply(&element, &order.power(&inverse, shift)?),
            std::cmp::Ordering::Less => order.multiply(&element, &order.power(&eta, -shift)?),
            std::cmp::Ordering::Equal => element,
        };
        centred.push(((logarithm - shift as f64 * period).abs(), moved));
    }
    centred.sort_by(by_size);
    let mut representatives: Vec<OrderElement> = Vec::new();
    for (_, element) in centred {
        let known: bool = representatives
            .iter()
            .any(|other| quotient(&order, other, &element).is_some() && quotient(&order, &element, other).is_some());
        if !known {
            representatives.push(normalized(&element));
        }
    }
    Ok((eta, representatives, period))
}

/// Python's `round` of a float: ties to even.
fn round_ties_even(x: f64) -> i64 {
    let floor: f64 = x.floor();
    let rest: f64 = x - floor;
    let below: i64 = floor as i64;
    if rest > 0.5 || (rest == 0.5 && below % 2 != 0) {
        below + 1
    } else {
        below
    }
}

/// A Thue equation of a cubic form with one real root whose units and
/// elements of the norm are found by [`walk_along_units`] (the solver's own
/// search stops at units of logarithm 64), at a precision fitted to the size
/// of the unit (`_WalkedThueEquation`).
fn walked_thue_equation(coefficients: &CubicForm, m: &Int) -> PolyResult<ThueEquation> {
    let n: usize = 3;
    let a0: Int = coefficients[0].clone();
    if a0.is_zero() {
        return Err(value_error(
            "a cubic form with a nonzero leading coefficient is expected".to_string(),
        ));
    }
    let mut g: Vec<Int> = vec![Int::ONE];
    for i in 1..=n {
        g.push(&coefficients[i] * a0.pow(i - 1));
    }
    let norm: Int = a0.pow(n - 1) * m;
    let (eta, representatives, logarithm) = walk_along_units(&g, &norm)?;
    let precision: usize = logarithm as usize + 80;
    let order: Order = Order::new(&g, precision)?;
    if order.r1 != 1 {
        return Err(value_error("a cubic form with one real root is expected".to_string()));
    }
    Ok(ThueEquation {
        coefficients: coefficients.to_vec(),
        m: m.clone(),
        n,
        a0,
        g,
        order,
        norm,
        units: vec![normalized(&eta)],
        torsion: vec![
            vec![int(-1), Int::ZERO, Int::ZERO],
            vec![Int::ONE, Int::ZERO, Int::ZERO],
        ],
        representatives,
    })
}

/// The solutions of `F(x, y) = m` for a cubic form with one real root by
/// the walk along the units (`_WalkedThueEquation(F, m).solve()`).
pub fn walked_thue(form: &CubicForm, m: &Int) -> PolyResult<Vec<Point>> {
    walked_thue_equation(form, m)?.solve()
}

/// A form printed as a Python tuple.
fn form_text(form: &CubicForm) -> String {
    format!("({}, {}, {}, {})", form[0], form[1], form[2], form[3])
}

/// The solutions of `F(u, v) = 1` for an irreducible form, by the Thue solver
/// on equivalent forms `G = F(u*X + q*Y, v*X + s*Y)` with the smallest
/// leading coefficients `F(u, v)` (the order `Z[F(u, v)*theta]` of the solver
/// has smaller units), tried in turn while the solver finds no units.
fn thue_one(form: &CubicForm) -> PolyResult<Vec<Point>> {
    let mut values: Vec<(Int, i64, i64)> = Vec::new();
    for u in 0..5i64 {
        for v in -4..5i64 {
            if gcd(&int(u), &int(v)) == Int::ONE && (u > 0 || v == 1) {
                let mut value: Int = Int::ZERO;
                for (i, c) in form.iter().enumerate() {
                    value += c * int(u).pow(3 - i) * int(v).pow(i);
                }
                values.push((abs(&value), u, v));
            }
        }
    }
    values.sort();
    if locally_unsolvable(form) {
        return Ok(Vec::new());
    }
    let mut failure: String = "None".to_string();
    for (attempt, (_, u, v)) in values[..5].iter().enumerate() {
        if attempt == 4 && cubic_discriminant(form) >= Int::ZERO {
            break;
        }
        // for the last attempt the smallest leading coefficient again, with the walk along the units
        let (u, v) = if attempt < 4 {
            (int(*u), int(*v))
        } else {
            (int(values[0].1), int(values[0].2))
        };
        let (s, minus_q, _) = igcdex(&u, &v);
        let q: Int = -minus_q;
        // u*s - q*v = 1
        let G: CubicForm = transformed(form, &u, &q, &v, &s);
        let result: PolyResult<Vec<Point>> = if attempt < 4 {
            ThueEquation::new(&G, &Int::ONE, 64).and_then(|mut e| e.solve())
        } else {
            match walked_thue(&G, &Int::ONE) {
                // the floating point constants of the reduction step, for a large unit
                Err(error) if is_overflow(&error) => Err(not_implemented(format!(
                    "the fundamental unit is too large for the reduction step ({})",
                    error
                ))),
                other => other,
            }
        };
        match result {
            Ok(solutions) => {
                return Ok(solutions
                    .iter()
                    .map(|(X, Y)| (&u * X + &q * Y, &v * X + &s * Y))
                    .collect())
            }
            Err(PolyError::NotImplemented(message)) => {
                failure = crate::error::without_marker(&message).to_string();
            }
            Err(error) => return Err(error),
        }
    }
    Err(not_implemented(format!(
        "the Thue equation {} = 1 is out of reach of the Thue solver: {}",
        form_text(form),
        failure
    )))
}

/// All `(u, v)` with `F(u, v) = 1` for a cubic form of nonzero discriminant.
fn values_one(form: &CubicForm) -> PolyResult<Vec<Point>> {
    if content(form.iter()) != Int::ONE {
        return Ok(Vec::new());
    }
    let (alpha, beta): (Int, Int) = if !form[0].is_zero() {
        let (_, factors) = dup_zz_factor(form, &ZZ)?;
        match factors.iter().find(|(f, _)| f.len() == 2) {
            Some((f, _)) => (f[0].clone(), f[1].clone()),
            None => return thue_one(form),
        }
    } else {
        (Int::ZERO, Int::ONE)
    };
    // F = (alpha*X + beta*Y)*G: alpha*u + beta*v = e, e = 1 or -1
    let (s, r, _) = igcdex(&alpha, &beta);
    let minus_alpha: Int = -&alpha;
    let mut points: Vec<Point> = Vec::new();
    for e in [1i64, -1] {
        let (u0, v0) = (int(e) * &s, int(e) * &r);
        let values: Vec<Int> = form_on_line(form, &u0, &beta, &v0, &minus_alpha);
        for t in integer_roots(&dup_sub(&values, &[Int::ONE], &ZZ))? {
            points.push((&u0 + &beta * &t, &v0 - &alpha * &t));
        }
    }
    Ok(points)
}

// ---------------------------------------------------------------------------
// Mordell's equation

/// All the integer solutions `(x, y)` of `y**2 = x**3 + k`, `k != 0`, sorted,
/// by Mordell's reduction to the Thue equations `F(u, v) = 1` for the
/// classical binary cubic forms of discriminant `-108*k` (see the module
/// documentation for the proof of completeness).
///
/// `NotImplemented` when the Thue solver cannot treat one of the forms (a
/// cubic field with a very large fundamental unit); `Value` for `k = 0` (the
/// solutions `(t**2, t**3)`).
pub fn mordell(k: &Int) -> PolyResult<Vec<Point>> {
    if k.is_zero() {
        return Err(value_error(
            "y**2 = x**3 has the infinitely many solutions (t**2, t**3)".to_string(),
        ));
    }
    let mut points: BTreeSet<Point> = BTreeSet::new();
    // x = H(u, v)/9 is the same for F and F(p*X + q*Y, r*X + s*Y) at the transformed point, also for a
    // determinant -1 (the Hessian has weight 2), and y is taken with both signs
    for form in distinct_classes(&reduced_cubic_forms(&(int(-108) * k), true)?, &[1, -1]) {
        let [P, Q, R] = cubic_hessian(&form);
        for (u, v) in values_one(&form)? {
            let h: Int = &P * &u * &u + &Q * &u * &v + &R * &v * &v;
            let x: Int = div_floor(&h, &int(9));
            match exact_sqrt(&(x.pow(3) + k)) {
                Some(y) if divides(&int(9), &h) => {
                    points.insert((x.clone(), y.clone()));
                    points.insert((x, -y));
                }
                _ => {
                    return Err(arithmetic_error(format!(
                        "the form {} at ({}, {}) gives no solution of Mordell's equation",
                        form_text(&form),
                        u,
                        v
                    )))
                }
            }
        }
    }
    Ok(points.into_iter().collect())
}

// ---------------------------------------------------------------------------
// y**2 = cubic

/// `(mu, nu)`, `mu > 0` least, with `a*mu**2 == nu**3`.
fn cube_multiplier(a: &Int) -> (Int, Int) {
    let (mut mu, mut nu) = (Int::ONE, int(sign(a)));
    for (p, e) in factorint(&abs(a), None) {
        if p < int(2) {
            continue;
        }
        let f: u64 = e % 3;
        mu *= p.pow(f as usize);
        nu *= p.pow(((e + 2 * f) / 3) as usize);
    }
    (mu, nu)
}

/// The points of `W**2 = g(v)` for a cubic `g`.
enum CubicPoints {
    Points(Vec<Point>),
    /// `g` with a triple root (`_Cusp`): every integer solution is `(v(n),
    /// W(n))` for an integer `n`, rational polynomials, at the `n` where both
    /// values are integers.
    Cusp {
        v: Vec<Rat>,
        w: Vec<Rat>,
    },
}

/// All `(v, W)` with `W**2 = g(v)` for a cubic `g` with `b**2 = 3*a*c` (by
/// Mordell's equation), or the parametrisation of a cusp; `None` for the
/// other cubics.
fn cubic_points(g: &[Int]) -> PolyResult<Option<CubicPoints>> {
    let s: Int = square_part(&content(g.iter()));
    let square: Int = &s * &s;
    let reduced: Vec<Int> = g.iter().map(|c| div_floor(c, &square)).collect();
    let (a, b, c, d) = (&reduced[0], &reduced[1], &reduced[2], &reduced[3]);
    if b * b != int(3) * a * c {
        return Ok(None);
    }
    // g/s**2 = a*(v + e)**3 + k0, e = r/q
    let e: Rat = rat_from_parts(b.clone(), int(3) * a);
    let (r, q) = (numer(&e), denom(&e));
    // (q**2*W/s)**2 = a*q*(q*v + r)**3 + K1
    let a1: Int = a * &q;
    let K1: Int = q.pow(4) * d - a * &q * r.pow(3);
    let (mu, nu) = cube_multiplier(&a1);
    let k: Int = &mu * &mu * K1;
    let scale: Int = &mu * &q * &q;
    if k.is_zero() {
        // Y**2 = X**3: X = n**2, Y = n**3; v = (n**2/nu - r)/q, W = s*n**3/scale
        return Ok(Some(CubicPoints::Cusp {
            v: vec![rat_from_parts(Int::ONE, &nu * &q), Rat::ZERO, rat_from_parts(-r, q)],
            w: vec![rat_from_parts(s, scale), Rat::ZERO, Rat::ZERO, Rat::ZERO],
        }));
    }
    let mut points: Vec<Point> = Vec::new();
    for (X, Y) in mordell(&k)? {
        if !divides(&nu, &X) || !divides(&scale, &Y) {
            continue;
        }
        let rest: Int = div_floor(&X, &nu) - &r;
        if !divides(&q, &rest) {
            continue;
        }
        points.push((div_floor(&rest, &q), &s * div_floor(&Y, &scale)));
    }
    Ok(Some(CubicPoints::Points(points)))
}

/// The integer values of two rational polynomials `p_i(n)` at the same
/// integer `n`: families `(p_i(n0 + L*t))` over the residues `n0` modulo the
/// period `L` of the integrality conditions; `None` when the period is too
/// large.
fn families(polynomials: [&[Rat]; 2], t: &Basic) -> PolyResult<Option<Pairs>> {
    let period: Int = common_denominator(polynomials.iter().flat_map(|p| p.iter()));
    if period > int(PERIOD_LIMIT) {
        return Ok(None);
    }
    let mut result: Pairs = Pairs::new();
    for n0 in 0..small(&period) {
        let start: Rat = rat(n0, 1);
        if polynomials.iter().all(|p| rat_is_integer(&dup_eval(p, &start, &QQ))) {
            let member = |p: &[Rat]| -> R {
                let shifted: Vec<Rat> = dup_compose(p, &[rat_from_int(&period), start.clone()], &QQ);
                let mut parts: Vec<Basic> = Vec::new();
                for (i, c) in shifted.iter().enumerate() {
                    if !c.is_zero() {
                        parts.push(mul(&[
                            Basic::rational(numer(c), denom(c))?,
                            power(t, shifted.len() - 1 - i)?,
                        ])?);
                    }
                }
                add(&parts)
            };
            result.insert((member(polynomials[0])?, member(polynomials[1])?));
        }
    }
    Ok(Some(result))
}

// ---------------------------------------------------------------------------
// Runge's method: Z**m = F(x)

/// `(P, R)`: `P` of degree `deg F/m` with leading coefficient `b` (`b**m` the
/// leading coefficient of `F`) and `R = F - P**m` of degree less than `deg F
/// - deg P`.
fn power_part(F: &[Int], m: usize, b: &Int) -> (Vec<Rat>, Vec<Rat>) {
    let e: usize = (F.len() - 1) / m;
    let mut P: Vec<Rat> = vec![Rat::ZERO; e + 1];
    P[0] = rat_from_int(b);
    let target: Vec<Rat> = rats(F);
    let lead: Rat = rat_from_int(&(Int::from(m) * b.pow(m - 1)));
    for j in 1..=e {
        let current: Vec<Rat> = dup_pow(&P, m, &QQ);
        P[j] = (&target[j] - &current[j]) / &lead;
    }
    let R: Vec<Rat> = dup_strip(&dup_sub(&target, &dup_pow(&P, m, &QQ), &QQ), &QQ);
    (P, R)
}

/// A range of `x`, and isolated values of it.
type Range = (Option<(Int, Int)>, Vec<Int>);

/// The range of `x` outside which `Y**m1 = F(x)` has no solution but at the
/// integer roots of `R` (also returned), or `None` when `F` is the `m1`-th
/// power of a polynomial.
fn runge_range(F: &[Int], m1: usize, b: &Int) -> PolyResult<Option<Range>> {
    let (P, R) = power_part(F, m1, b);
    if R.is_empty() {
        return Ok(None);
    }
    let delta: Int = common_denominator(P.iter());
    let (first, second) = (rat_from_int(&delta), rat_from_int(&delta.pow(m1)));
    let Pt: Vec<Int> = P.iter().map(|c| numer(&(c * &first))).collect();
    // R is integral after the multiplication by delta**m1: F and Pt are
    let Rt: Vec<Int> = R.iter().map(|c| numer(&(c * &second))).collect();
    let K: Int = if m1 % 2 == 0 { Int::ONE } else { int(2).pow(m1 - 1) };
    let T: Vec<Int> = dup_sub(
        &dup_pow(&Pt, 2 * (m1 - 1), &ZZ),
        &dup_mul_ground(&dup_mul(&Rt, &Rt, &ZZ), &(&K * &K), &ZZ),
        &ZZ,
    );
    Ok(Some((real_root_range(&T), integer_roots(&Rt)?)))
}

/// All `(x, Z)` with `Z**m = F(x)`, when Runge's method or the sign of `F`
/// bounds `x`; `None` otherwise.
fn power_points(F: &[Int], m: usize) -> PolyResult<Option<Vec<Point>>> {
    let G: Vec<Int> = dup_strip(F, &ZZ);
    if G.len() < 2 || m < 2 {
        return Ok(None);
    }
    let n: usize = G.len() - 1;
    let lc: &Int = &G[0];
    let (xs, extra): Range = if m % 2 == 0 && n % 2 == 0 && is_negative(lc) {
        // F(x) >= 0 only between its extreme real roots
        (real_root_range(&G), Vec::new())
    } else {
        let mut found: Option<Range> = None;
        for m1 in (2..=m).rev().filter(|d| m % d == 0 && n % d == 0) {
            let Some(b) = nth_root(lc, m1)? else { continue };
            found = runge_range(&G, m1, &b)?;
            if found.is_none() {
                // F is a power: the curve is reducible
                return Ok(None);
            }
            break;
        }
        match found {
            Some(range) => range,
            None => return Ok(None),
        }
    };
    let mut candidates: BTreeSet<Int> = extra.into_iter().collect();
    if let Some((lo, hi)) = &xs {
        check_size(lo, hi, "Runge's bound")?;
        candidates.extend(span(lo, hi));
    }
    let mut points: Vec<Point> = Vec::new();
    for x in candidates {
        crate::timeout::check()?;
        for z in all_nth_roots(&dup_eval(&G, &x, &ZZ), m)? {
            points.push((x.clone(), z));
        }
    }
    Ok(Some(points))
}

/// All the integer solutions `(x, z)` of `z**m = f(x)`, for a polynomial `f`
/// with integer coefficients, by Runge's method (some `m1 >= 2` divides `m`
/// and `deg f` and the leading coefficient of `f` is an `m1`-th power) or,
/// for an even `m`, because `f` is negative for large `|x|`. `NotImplemented`
/// when neither applies, `Value` when `f` is an `m`-th power (infinitely many
/// solutions).
pub fn superelliptic(f: &Basic, x: &Basic, m: usize) -> PolyResult<Vec<Point>> {
    let mut coefficients: Vec<Int> = Vec::new();
    for c in Poly::new(f, std::slice::from_ref(x))?.all_coeffs()? {
        match integer_of(&c) {
            Some(p) => coefficients.push(p),
            None => {
                return Err(PolyError::Type(format!(
                    "a polynomial with integer coefficients is expected, not {}",
                    printed(f)
                )))
            }
        }
    }
    let G: Vec<Int> = dup_strip(&coefficients, &ZZ);
    if m == 0 && G.len() > 1 {
        // (len(G) - 1) % m
        return Err(crate::error::zero_division("integer modulo by zero"));
    }
    if G.len() > 1 && (G.len() - 1) % m == 0 {
        if let Some(b) = nth_root(&G[0], m)? {
            if power_part(&G, m, &b).1.is_empty() {
                return Err(value_error(format!(
                    "{} is the {}-th power of a polynomial",
                    printed(f),
                    m
                )));
            }
        }
    }
    power_points(&G, m)?
        .ok_or_else(|| not_implemented(format!("Runge's condition does not hold for z**{} = {}", m, printed(f))))
}

// ---------------------------------------------------------------------------
// the curves

/// `alpha*u**2 + beta(v)*u + gamma(v) = 0` (`u` the second unknown, `alpha` an
/// integer): `W**2 = g(v)` for `W = 2*alpha*u + beta(v)`.
fn quadratic_route(terms: &Terms, t: &Basic) -> PolyResult<Option<Pairs>> {
    if terms.keys().map(|(_, j)| *j).max() != Some(2) || terms.keys().any(|(i, j)| *j == 2 && *i > 0) {
        return Ok(None);
    }
    let terms: Terms = if is_negative(&terms[&(0, 2)]) {
        terms.iter().map(|(key, c)| (*key, -c)).collect()
    } else {
        terms.clone()
    };
    let alpha: Int = terms[&(0, 2)].clone();
    let double: Int = int(2) * &alpha;
    let beta: Vec<Int> = column(&terms, 1);
    let gamma: Vec<Int> = column(&terms, 0);
    let g: Vec<Int> = dup_strip(
        &dup_sub(
            &dup_mul(&beta, &beta, &ZZ),
            &dup_mul_ground(&gamma, &(int(4) * &alpha), &ZZ),
            &ZZ,
        ),
        &ZZ,
    );
    let beta_q: Vec<Rat> = rats(&beta);
    // u = (W - beta(v))/(2*alpha)
    let second = |v: &[Rat], w: &[Rat]| -> Vec<Rat> {
        let double: Rat = rat_from_int(&double);
        let u: Vec<Rat> = dup_sub(w, &dup_compose(&beta_q, v, &QQ), &QQ);
        dup_strip(&u.iter().map(|c| c / &double).collect::<Vec<Rat>>(), &QQ)
    };
    let points: Option<Vec<Point>> = match g.len() {
        4 => match cubic_points(&g)? {
            Some(CubicPoints::Cusp { v, w }) => {
                let u: Vec<Rat> = second(&v, &w);
                return families([&v, &u], t);
            }
            Some(CubicPoints::Points(points)) => Some(points),
            None => None,
        },
        2 => {
            // W**2 = c1*v + c0: W = w0 + |c1|*n for the square roots w0 of c0 modulo c1, v = (W**2 - c0)/c1
            let (c1, c0) = (&g[0], &g[1]);
            let size: Int = abs(c1);
            let mut found: Pairs = Pairs::new();
            let mut w0: Int = Int::ZERO;
            while w0 < size {
                crate::timeout::check()?;
                if divides(c1, &(&w0 * &w0 - c0)) {
                    let w: Vec<Rat> = vec![rat_from_int(&size), rat_from_int(&w0)];
                    let lead: Rat = rat_from_int(c1);
                    let v: Vec<Rat> = dup_sub(&dup_mul(&w, &w, &QQ), &[rat_from_int(c0)], &QQ)
                        .iter()
                        .map(|c| c / &lead)
                        .collect();
                    let u: Vec<Rat> = second(&v, &w);
                    match families([&v, &u], t)? {
                        Some(more) => found.extend(more),
                        None => return Ok(None),
                    }
                }
                w0 += Int::ONE;
            }
            return Ok(Some(found));
        }
        // W**2 is a constant which is no square
        1 if nth_root(&g[0], 2)?.is_none() => return Ok(Some(Pairs::new())),
        0 | 1 | 3 => None,
        _ => power_points(&g, 2)?,
    };
    let Some(points) = points else { return Ok(None) };
    let mut result: Pairs = Pairs::new();
    for (v, W) in points {
        let numerator: Int = W - dup_eval(&beta, &v, &ZZ);
        if divides(&double, &numerator) {
            result.insert((integer(&v), integer(&div_floor(&numerator, &double))));
        }
    }
    Ok(Some(result))
}

/// `A(u) + B(v) = 0` with `A(u) = c*(u + e)**m + A(-e)`, `m >= 3`: `Z**m =
/// F(v)` for `Z = c*(q*u + r)`, `e = r/q`.
fn separated_route(terms: &Terms) -> PolyResult<Option<Pairs>> {
    if terms.keys().any(|(i, j)| *i > 0 && *j > 0) {
        return Ok(None);
    }
    let m: u32 = terms.keys().map(|(_, j)| *j).max().unwrap_or(0);
    if m < 3 || terms.keys().map(|(i, _)| *i).max().unwrap_or(0) < 1 {
        return Ok(None);
    }
    let c: Int = term(terms, 0, m);
    let e: Rat = rat_from_parts(term(terms, 0, m - 1), int(i64::from(m)) * &c);
    for j in 1..m - 1 {
        if rat_from_int(&term(terms, 0, j)) != rat_from_int(&(&c * comb(m, j))) * e.pow((m - j) as isize) {
            return Ok(None);
        }
    }
    let (r, q) = (numer(&e), denom(&e));
    let exponent: usize = m as usize;
    let B: Vec<Int> = column(terms, 0);
    // c*(q*u + r)**m = q**m*(-B(v)) + c*r**m
    let G: Vec<Int> = dup_add(
        &dup_mul_ground(&B, &-q.pow(exponent), &ZZ),
        &dup_strip(&[&c * r.pow(exponent)], &ZZ),
        &ZZ,
    );
    let F: Vec<Int> = dup_mul_ground(&G, &c.pow(exponent - 1), &ZZ);
    let Some(points) = power_points(&F, exponent)? else {
        return Ok(None);
    };
    let mut result: Pairs = Pairs::new();
    for (v, Z) in points {
        if divides(&c, &Z) {
            let rest: Int = div_floor(&Z, &c) - &r;
            if divides(&q, &rest) {
                result.insert((integer(&v), integer(&div_floor(&rest, &q))));
            }
        }
    }
    Ok(Some(result))
}

/// The curves whose form of highest degree has no real zero: their real
/// points are bounded.
fn bounded_route(terms: &Terms, x: &Basic, y: &Basic) -> PolyResult<Option<Pairs>> {
    let d: u32 = total_degree(terms);
    let top: Vec<Int> = top_form(terms, d);
    if d < 3 || top[0].is_zero() || top[top.len() - 1].is_zero() {
        return Ok(None);
    }
    if !dup_isolate_real_roots(&rats(&top), None).is_empty() {
        return Ok(None);
    }
    let mut parts: Vec<Basic> = Vec::new();
    for ((i, j), c) in terms {
        parts.push(mul(&[integer(c), power(x, *i as usize)?, power(y, *j as usize)?])?);
    }
    let discriminant: Basic = match Poly::new(&add(&parts)?, std::slice::from_ref(y))?.discriminant()? {
        PolyOrExpr::Poly(p) => p.as_expr()?,
        PolyOrExpr::Expr(e) => e,
    };
    let mut coefficients: Vec<Int> = Vec::new();
    for c in Poly::new(&discriminant, std::slice::from_ref(x))?.all_coeffs()? {
        match integer_of(&c) {
            Some(p) => coefficients.push(p),
            None => return Ok(None),
        }
    }
    if dup_strip(&coefficients, &ZZ).is_empty() {
        return Ok(None);
    }
    let mut result: Pairs = Pairs::new();
    let Some((lo, hi)) = real_root_range(&coefficients) else {
        // as many real points over every x as over a large one: none
        return Ok(Some(result));
    };
    check_size(&lo, &hi, "the projection of the bounded curve")?;
    for v in span(&lo, &hi) {
        crate::timeout::check()?;
        let values: Vec<Int> = (0..=d).rev().map(|k| dup_eval(&column(terms, k), &v, &ZZ)).collect();
        for w in integer_roots(&values)? {
            result.insert((integer(&v), integer(&w)));
        }
    }
    Ok(Some(result))
}

/// The linear factors `alpha*x + beta*y` over the rationals of the form
/// `sum(top[k]*x**(d - k)*y**k)`, when they are simple and its other
/// irreducible factors have no real zero; `None` otherwise.
fn top_lines(top: &[Int]) -> PolyResult<Option<Vec<(Int, Int)>>> {
    let stripped: Vec<Int> = dup_strip(top, &ZZ);
    // F(t, 1) loses a degree for each factor y
    let multiplicity: usize = top.len() - stripped.len();
    if multiplicity > 1 {
        return Ok(None);
    }
    let mut lines: Vec<(Int, Int)> = Vec::new();
    if multiplicity == 1 {
        lines.push((Int::ZERO, Int::ONE));
    }
    for (f, e) in dup_zz_factor(&stripped, &ZZ)?.1 {
        if f.len() == 2 {
            if e > 1 {
                return Ok(None);
            }
            lines.push((f[0].clone(), f[1].clone()));
        } else if !dup_isolate_real_roots(&rats(&f), None).is_empty() {
            return Ok(None);
        }
    }
    Ok(Some(lines))
}

/// A rational `eps > 0` with `sum((f/l)**2 for l in lines) > eps` on `[-1, 1]`
/// (exactly, by Sturm sequences); `None` when the sum vanishes there.
fn side_margin(f: &[Rat], lines: &[Vec<Rat>]) -> PolyResult<Option<Rat>> {
    let f: Vec<Rat> = dup_strip(f, &QQ);
    let mut h: Vec<Rat> = Vec::new();
    for line in lines {
        let (quotient, remainder) = dup_div(&f, line, &QQ)?;
        if !remainder.is_empty() {
            return Ok(None);
        }
        h = dup_add(&h, &dup_mul(&quotient, &quotient, &QQ), &QQ);
    }
    let h: Vec<Rat> = dup_strip(&h, &QQ);
    let (one, minus): (Rat, Rat) = (Rat::ONE, -Rat::ONE);
    if h.is_empty() || dup_count_real_roots(&h, Some(&minus), Some(&one)) > 0 || dup_eval(&h, &minus, &QQ) <= Rat::ZERO
    {
        return Ok(None);
    }
    let mut eps: Rat = [-1, 0, 1]
        .iter()
        .map(|v| dup_eval(&h, &rat(*v, 1), &QQ))
        .min()
        .expect("three values")
        / rat(2, 1);
    while dup_count_real_roots(&dup_sub(&h, &[eps.clone()], &QQ), Some(&minus), Some(&one)) > 0 {
        eps /= rat(4, 1);
    }
    Ok(Some(eps))
}

/// The integer points of `P = 0` on `alpha*x + beta*y = j` (`alpha`, `beta`
/// coprime); `None` when the line is a component.
fn points_on_line(terms: &Terms, alpha: &Int, beta: &Int, j: &Int) -> PolyResult<Option<Vec<Point>>> {
    let (s, r, _) = igcdex(alpha, beta);
    let (x0, y0) = (j * s, j * r);
    // (x, y) = (x0 + beta*t, y0 - alpha*t)
    let X: Vec<Int> = dup_strip(&[beta.clone(), x0.clone()], &ZZ);
    let Y: Vec<Int> = dup_strip(&[-alpha, y0.clone()], &ZZ);
    let mut values: Vec<Int> = Vec::new();
    for ((i, k), c) in terms {
        let product: Vec<Int> = dup_mul(&dup_pow(&X, *i as usize, &ZZ), &dup_pow(&Y, *k as usize, &ZZ), &ZZ);
        values = dup_add(&values, &dup_mul_ground(&product, c, &ZZ), &ZZ);
    }
    if dup_strip(&values, &ZZ).is_empty() {
        return Ok(None);
    }
    Ok(Some(
        integer_roots(&values)?
            .iter()
            .map(|t| (&x0 + beta * t, &y0 - alpha * t))
            .collect(),
    ))
}

/// Runge's method when the real zeros of the form `P_d` of highest degree are
/// rational and simple: the integer points lie on finitely many lines `L = j`
/// for the linear factors `L` of `P_d`.
fn lines_route(terms: &Terms) -> PolyResult<Option<Pairs>> {
    let d: u32 = total_degree(terms);
    let top: Vec<Int> = top_form(terms, d);
    let lines: Vec<(Int, Int)> = match top_lines(&top)? {
        Some(lines) if !lines.is_empty() => lines,
        _ => return Ok(None),
    };
    // |P_d(w)| >= c*min|L(w)| on max(|w_1|, |w_2|) = 1, with c**2 = eps/len(lines): on the sides x = 1 and y = 1
    // (the others by symmetry) P_d = L*G_L and max |G_L| >= c
    let line = |first: &Int, second: &Int| dup_strip(&[rat_from_int(first), rat_from_int(second)], &QQ);
    let reversed: Vec<Int> = top.iter().rev().cloned().collect();
    let on_x: Option<Rat> = side_margin(
        &rats(&reversed),
        &lines
            .iter()
            .map(|(alpha, beta)| line(beta, alpha))
            .collect::<Vec<Vec<Rat>>>(),
    )?;
    let on_y: Option<Rat> = side_margin(
        &rats(&top),
        &lines
            .iter()
            .map(|(alpha, beta)| line(alpha, beta))
            .collect::<Vec<Vec<Rat>>>(),
    )?;
    let (Some(on_x), Some(on_y)) = (on_x, on_y) else {
        return Ok(None);
    };
    let eps: Rat = on_x.min(on_y);
    // on the curve, with r = max(|x|, |y|) >= 1: c*r**(d - 1)*min|L(x, y)| <= |P_d(x, y)| = |P_<d(x, y)| <= S*r**(d - 1)
    let mut S: Int = Int::ZERO;
    for ((i, j), c) in terms {
        if i + j < d {
            S += abs(c);
        }
    }
    let count: Int = Int::from(lines.len());
    let J: Int = isqrt(&rat_floor(&(rat_from_int(&(&S * &S * &count)) / eps)));
    let total: Int = &J * &count;
    check_size(&-&total, &total, "the lines of Runge's method")?;
    let mut result: Pairs = Pairs::new();
    for (alpha, beta) in &lines {
        for j in span(&-&J, &J) {
            crate::timeout::check()?;
            match points_on_line(terms, alpha, beta, &j)? {
                None => return Ok(None),
                Some(points) => result.extend(points.iter().map(|(u, v)| (integer(u), integer(v)))),
            }
        }
    }
    Ok(Some(result))
}

fn add_term(terms: &mut RationalTerms, key: (u32, u32), c: Rat) {
    *terms.entry(key).or_insert(Rat::ZERO) += c;
}

fn without_zeros(mut terms: RationalTerms) -> RationalTerms {
    terms.retain(|_, c| !c.is_zero());
    terms
}

/// `P(X + a, Y + b)`.
fn shift_terms(terms: &Terms, a: &Rat, b: &Rat) -> RationalTerms {
    let mut shifted: RationalTerms = RationalTerms::new();
    for ((i, j), c) in terms {
        for k in 0..=*i {
            for l in 0..=*j {
                let value: Rat =
                    rat_from_int(&(c * comb(*i, k) * comb(*j, l))) * a.pow((i - k) as isize) * b.pow((j - l) as isize);
                add_term(&mut shifted, (k, l), value);
            }
        }
    }
    without_zeros(shifted)
}

fn multiply_terms(f: &RationalTerms, g: &RationalTerms) -> RationalTerms {
    let mut product: RationalTerms = RationalTerms::new();
    for ((i, j), c) in f {
        for ((k, l), e) in g {
            add_term(&mut product, (i + k, j + l), c * e);
        }
    }
    without_zeros(product)
}

/// `(a, b)` with `P_{d-1} = -(a*dF/dx + b*dF/dy)` for the form `F = P_d` of
/// highest degree; `None` when there is none or it is not unique.
fn shift_of(terms: &Terms, d: u32) -> Option<(Rat, Rat)> {
    let value = |c: Int| rat_from_int(&c);
    let gx: Vec<Rat> = (0..d)
        .map(|k| value(int(i64::from(d - k)) * term(terms, d - k, k)))
        .collect();
    let gy: Vec<Rat> = (0..d)
        .map(|k| value(int(i64::from(k + 1)) * term(terms, d - 1 - k, k + 1)))
        .collect();
    let rhs: Vec<Rat> = (0..d).map(|k| value(-term(terms, d - 1 - k, k))).collect();
    let n: usize = d as usize;
    for k in 0..n {
        for l in k + 1..n {
            let det: Rat = &gx[k] * &gy[l] - &gx[l] * &gy[k];
            if !det.is_zero() {
                let a: Rat = (&rhs[k] * &gy[l] - &rhs[l] * &gy[k]) / &det;
                let b: Rat = (&gx[k] * &rhs[l] - &gx[l] * &rhs[k]) / &det;
                if (0..n).all(|i| &a * &gx[i] + &b * &gy[i] == rhs[i]) {
                    return Some((a, b));
                }
                return None;
            }
        }
    }
    None
}

/// `P(x, y) = g(F(x - a, y - b))` for a binary form `F`.
fn shifted_form_route(terms: &Terms, x: &Basic, y: &Basic, t: &Basic) -> PolyResult<Option<Pairs>> {
    let d: u32 = total_degree(terms);
    if d < 3 {
        return Ok(None);
    }
    let Some((a, b)) = shift_of(terms, d) else {
        return Ok(None);
    };
    let shifted: RationalTerms = shift_terms(terms, &a, &b);
    let degrees: BTreeSet<u32> = shifted.keys().map(|(i, j)| i + j).filter(|s| *s > 0).collect();
    let (Some(d0), Some(largest)) = (degrees.iter().next().copied(), degrees.iter().next_back().copied()) else {
        return Ok(None);
    };
    if degrees.iter().any(|s| s % d0 != 0) {
        return Ok(None);
    }
    let part = |degree: u32| -> RationalTerms {
        shifted
            .iter()
            .filter(|((i, j), _)| i + j == degree)
            .map(|(key, c)| (*key, c.clone()))
            .collect()
    };
    let F: RationalTerms = part(d0);
    // g(t) = sum(lambda_s*t**(s/d0)): Q_s = lambda_s*F**(s/d0)
    let steps: u32 = largest / d0;
    let mut g: Vec<Rat> = vec![Rat::ZERO; steps as usize + 1];
    g[steps as usize] = shifted.get(&(0, 0)).cloned().unwrap_or(Rat::ZERO);
    let mut power_of_F: RationalTerms = [((0, 0), Rat::ONE)].into_iter().collect();
    for exponent in 1..=steps {
        power_of_F = multiply_terms(&power_of_F, &F);
        let Q: RationalTerms = part(exponent * d0);
        let (main, lead) = power_of_F.iter().next().expect("a power of a nonzero form");
        let at = |key: &(u32, u32)| Q.get(key).cloned().unwrap_or(Rat::ZERO);
        let factor: Rat = at(main) / lead;
        if Q.keys().any(|key| !power_of_F.contains_key(key)) || power_of_F.iter().any(|(key, c)| at(key) != &factor * c)
        {
            return Ok(None);
        }
        g[(steps - exponent) as usize] = factor;
    }
    let roots: Vec<Rat> = rational_roots(&g)?;
    if roots.is_empty() {
        return Ok(Some(Pairs::new()));
    }
    if d0 < 3 {
        // a quadratic or linear form: left to the factorisation and the quadratic solvers
        return Ok(None);
    }
    let q: Int = lcm(&denom(&a), &denom(&b));
    let q_r: Rat = rat_from_int(&q);
    let (a1, b1) = (numer(&(&a * &q_r)), numer(&(&b * &q_r)));
    let den: Rat = rat_from_int(&common_denominator(F.values()));
    let mut parts: Vec<Basic> = Vec::new();
    for ((i, j), c) in &F {
        parts.push(mul(&[
            integer(&numer(&(c * &den))),
            power(x, *i as usize)?,
            power(y, *j as usize)?,
        ])?);
    }
    let form: Basic = add(&parts)?;
    let mut result: Pairs = Pairs::new();
    for root in roots {
        // F(U/q, V/q) = root for U = q*x - a1, V = q*y - b1
        let value: Rat = root * &den * rat_from_int(&q.pow(d0 as usize));
        if !rat_is_integer(&value) {
            continue;
        }
        let equation = DiophantineEquation::new(
            &add(&[form.clone(), integer(&-numer(&value))])?,
            Some(&[x.clone(), y.clone()]),
        )?;
        for solution in solve(&equation, t)? {
            let (U, V) = (&solution[0], &solution[1]);
            if let (Some(u), Some(v)) = (integer_of(U), integer_of(V)) {
                let (u, v) = (u + &a1, v + &b1);
                if divides(&q, &u) && divides(&q, &v) {
                    result.insert((integer(&div_floor(&u, &q)), integer(&div_floor(&v, &q))));
                }
            } else if q == Int::ONE {
                result.insert((add(&[U.clone(), integer(&a1)])?, add(&[V.clone(), integer(&b1)])?));
            } else {
                return Ok(None);
            }
        }
    }
    Ok(Some(result))
}

/// The integer solutions of `P(x, y) = 0` by the first method which applies;
/// `None` when none does.
fn solve_terms(terms: &Terms, x: &Basic, y: &Basic, t: &Basic) -> PolyResult<Option<Pairs>> {
    if let Some(found) = shifted_form_route(terms, x, y, t)? {
        return Ok(Some(found));
    }
    if let Some(found) = bounded_route(terms, x, y)? {
        return Ok(Some(found));
    }
    if let Some(found) = lines_route(terms)? {
        return Ok(Some(found));
    }
    for swap in [false, true] {
        let oriented: Terms = if swap { swapped(terms) } else { terms.clone() };
        let result: Option<Pairs> = match quadratic_route(&oriented, t)? {
            Some(found) => Some(found),
            None => separated_route(&oriented)?,
        };
        if let Some(found) = result {
            return Ok(Some(if swap {
                found.into_iter().map(|(a, b)| (b, a)).collect()
            } else {
                found
            }));
        }
    }
    Ok(None)
}

/// The integer solutions of an equation in two unknowns analysed by
/// [`DiophantineEquation`], in the order of its unknowns (the entry point of
/// `diophantine`). `NotImplemented` when no method of this module applies.
pub fn solve_curve(equation: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    if equation.dimension != 2 {
        return Err(value_error("an equation in two unknowns is expected".to_string()));
    }
    let (x, y) = (&equation.symbols[0], &equation.symbols[1]);
    let t: Basic = parameter(&name_of(param), &equation.symbols);
    let common: Int = content(equation.coefficients.iter().map(|(_, c)| c));
    let terms: Terms = equation
        .coefficients
        .iter()
        .map(|(m, c)| ((m[0], m[1]), div_floor(c, &common)))
        .collect();
    let Some(found) = solve_terms(&terms, x, y, &t)? else {
        return Err(not_implemented(format!(
            "No method of diophantine_curves applies to {} = 0 (an equation of positive genus which is neither of \
             Mordell's type nor of Runge's).",
            printed(&equation.equation)
        )));
    };
    let mut result: Solutions = Solutions::new();
    for (u, v) in found {
        let wrong: bool = match (integer_of(&u), integer_of(&v)) {
            (Some(p), Some(q)) => !evaluate(&terms, &p, &q).is_zero(),
            _ => {
                let value: Basic = at_point(&equation.equation, &equation.symbols, (&u, &v))?;
                crate::core::function::expand_default(&value)? != Basic::zero()
            }
        };
        if wrong {
            return Err(arithmetic_error(format!(
                "({}, {}) is no solution of {} = 0",
                printed(&u),
                printed(&v),
                printed(&equation.equation)
            )));
        }
        result.insert(vec![u, v]);
    }
    Ok(result)
}

/// The integer solutions of the polynomial equation `eq = 0` in two unknowns
/// (sorted, or `syms`) by the methods of this module: Mordell's equation and
/// the cubics which reduce to it, Runge's method, bounded curves and shifted
/// binary forms. `NotImplemented` when none applies.
pub fn diop_curve(eq: &Basic, syms: Option<&[Basic]>, param: Option<&Basic>) -> PolyResult<Solutions> {
    solve_curve(&DiophantineEquation::new(eq, syms)?, &parameter_or_t(param))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(v: [i64; 4]) -> CubicForm {
        [int(v[0]), int(v[1]), int(v[2]), int(v[3])]
    }

    fn points(v: &[(i64, i64)]) -> Vec<Point> {
        v.iter().map(|(a, b)| (int(*a), int(*b))).collect()
    }

    #[test]
    fn cubic_forms() {
        assert_eq!(cubic_discriminant(&form([1, 0, -3, 2])), int(0));
        assert_eq!(cubic_discriminant(&form([1, 0, 0, 2])), int(-108));
        assert_eq!(cubic_hessian(&form([1, 0, -6, 6])), [int(18), int(-54), int(36)]);
        assert_eq!(
            reduced_cubic_forms(&int(-23), false).unwrap(),
            vec![form([1, -1, 2, -1]), form([1, 1, 2, 1]), form([0, -1, -1, -6])]
        );
        assert_eq!(
            reduced_cubic_forms(&int(-108), true).unwrap(),
            vec![form([1, -3, 3, -3]), form([1, 0, 3, 0]), form([1, 3, 3, 3])]
        );
    }

    #[test]
    fn mordell_equations() {
        assert_eq!(mordell(&int(-2)).unwrap(), points(&[(3, -5), (3, 5)]));
        assert_eq!(
            mordell(&int(1)).unwrap(),
            points(&[(-1, 0), (0, -1), (0, 1), (2, -3), (2, 3)])
        );
        let xs: Vec<Int> = mordell(&int(17))
            .unwrap()
            .into_iter()
            .filter(|(_, y)| *y > Int::ZERO)
            .map(|(x, _)| x)
            .collect();
        assert_eq!(xs, [-2, -1, 2, 4, 8, 43, 52, 5234].map(int).to_vec());
    }

    #[test]
    fn walk_agrees_with_the_solver() {
        // x**3 - 2 y**3 = 1: (1, 0), (-1, -1); the fundamental unit 1 + a + a**2 has the logarithm 1.347
        let (_, _, period) = walk_along_units(&[int(1), int(0), int(0), int(-2)], &int(1)).unwrap();
        assert!((period - 1.347377348329384).abs() < 1e-9, "{}", period);
        let mut found = walked_thue(&form([1, 0, 0, -2]), &int(1)).unwrap();
        found.sort();
        assert_eq!(found, points(&[(-1, -1), (1, 0)]));
    }

    #[test]
    fn cube_multipliers() {
        for a in [1i64, 2, 4, 12, -18, 54, 100] {
            let (mu, nu) = cube_multiplier(&int(a));
            assert_eq!(int(a) * &mu * &mu, nu.pow(3));
        }
    }

    #[test]
    fn powers_by_runge() {
        // z**2 = x**4 + x + 1 and z**3 = x**3 + x + 1
        assert_eq!(
            power_points(&[1, 0, 0, 1, 1].map(int), 2).unwrap().unwrap(),
            points(&[(-1, -1), (-1, 1), (0, -1), (0, 1)])
        );
        assert_eq!(
            power_points(&[1, 0, 1, 1].map(int), 3).unwrap().unwrap(),
            points(&[(-1, -1), (0, 1)])
        );
        // a square
        assert!(power_points(&[1, 2, 1].map(int), 2).unwrap().is_none());
    }
}
