//! Integer points of the cones `Q(x, y, z) = 0` of ternary quadratic forms
//! with integer coefficients, ported from `sympy_extras.solvers.conics`.
//!
//! The solutions of `Q = 0` over the integers are the multiples of the
//! primitive ones, which are the rational points of a conic. A form of
//! nonzero determinant has the zero solution only, or infinitely many
//! solutions: the lines through one point `P` meet the conic in one other
//! point each, so the points are the values of three quadratic forms
//! `F(p, q)` with integer coefficients at the coprime pairs `(p, q)`,
//! divided by the greatest common divisor of the three values.
//!
//! That divisor is not constant (it is 1 or 2 for `x**2 + y**2 = z**2`), and
//! `k*F(p, q)` alone would miss solutions. It divides the largest elementary
//! divisor of the matrix of the coefficients of `F`, and it depends on the
//! class of `(p : q)` modulo that number only. The pairs of one class modulo
//! a value `c` of the divisor are a lattice of index `c`; on a basis of it
//! `F/c` has integer coefficients again. The solutions are so a finite union
//! of families `k*F_i(p, q)`, each valid for *every* integers `k, p, q`.
//!
//! The first point is found by Legendre's normal form `a*x**2 + b*y**2 +
//! c*z**2` (`a, b, c` squarefree and coprime in pairs) and Holzer's bounds
//! `x**2 <= |b*c|, y**2 <= |a*c|, z**2 <= |a*b|`: the search is finite and
//! also proves that there is none. When the search is too long, the Hilbert
//! symbols decide whether there is a zero (Hasse-Minkowski,
//! `ntheory::quadratic_forms::is_isotropic`) and Lagrange's descent with
//! Gaussian lattice reduction finds one (J. E. Cremona, D. Rusin, *Efficient
//! solution of rational conics*, Mathematics of Computation 72 (2003), pp.
//! 1417-1441), ported from SymPy's `descent`.

// PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py (descent, gaussian_reduce) (SymPy 1.14.0)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use std::collections::BTreeSet;

use crate::core::intfunc::igcdex;
use crate::error::{value_error, PolyResult};
use crate::ntheory::factor_::factorint;
use crate::ntheory::quadratic_forms::is_isotropic;
use crate::ntheory::residue_ntheory::sqrt_mod;
use crate::numbers::{abs, denom, div_floor, div_mod_floor, gcd, is_negative, isqrt, lcm, mod_floor, numer};
use crate::numbers::{rat_from_int, rat_from_parts, Int, Rat};

/// The coefficients of `x**2, y**2, z**2, x*y, x*z, y*z`.
pub type TernaryForm = [Int; 6];
pub type Vector = [Int; 3];
/// The coefficients of `p**2, p*q, q**2`.
pub type BinaryForm = [Int; 3];
/// The coordinates `x, y, z` as forms in `p, q`.
pub type Family = [BinaryForm; 3];
type Fractions = [Rat; 3];
/// A class `(p : q)` modulo the first entry, as `(modulus, p, q)`.
type Class = (Int, Int, Int);

/// The largest number of pairs tried in the search of a point (`_SEARCH`).
const SEARCH: i64 = 1_000_000;
/// The largest coefficient which is factored (`_FACTORED`).
const FACTORED: i128 = 10i128.pow(24);
/// The largest elementary divisor whose classes are listed (`_CLASSES`).
const CLASSES: i64 = 5000;
/// The largest number of families before the equal ones are joined.
const CHOICES: usize = 64;

fn gcd_of<'a>(values: impl IntoIterator<Item = &'a Int>) -> Int {
    values.into_iter().fold(Int::ZERO, |g, v| gcd(&g, v))
}

fn value(form: &TernaryForm, v: &Vector) -> Int {
    let [a, b, c, d, e, f] = form;
    let [x, y, z] = v;
    a * x * x + b * y * y + c * z * z + d * x * y + e * x * z + f * y * z
}

/// Four times the determinant of the symmetric matrix of the form.
fn determinant(form: &TernaryForm) -> Int {
    let [a, b, c, d, e, f] = form;
    Int::from(4) * a * b * c + d * e * f - a * f * f - b * e * e - c * d * d
}

fn primitive(v: &Fractions) -> Vector {
    let scale: Int = v.iter().fold(Int::ONE, |s, x| lcm(&s, &denom(x)));
    let scaled: Vector = std::array::from_fn(|i| numer(&v[i]) * (&scale / denom(&v[i])));
    let content: Int = gcd_of(&scaled);
    scaled.map(|c| c / &content)
}

/// `column target += factor*column source` of the symmetric matrix `m`, with
/// the same operation on its rows, and on the columns of `t`.
fn add_column(m: &mut [Fractions; 3], t: &mut [Fractions; 3], source: usize, target: usize, factor: &Rat) {
    for row in m.iter_mut() {
        let term: Rat = factor * &row[source];
        row[target] += term;
    }
    let added: Fractions = m[source].clone();
    for (entry, term) in m[target].iter_mut().zip(&added) {
        *entry += factor * term;
    }
    for row in t.iter_mut() {
        let term: Rat = factor * &row[source];
        row[target] += term;
    }
}

/// The diagonal form `d` and the rows of a matrix `T` with `Q(T*w) =
/// d1*w1**2 + d2*w2**2 + d3*w3**2` (congruences on the symmetric matrix).
fn diagonal(form: &TernaryForm) -> (Fractions, [Fractions; 3]) {
    let half = |n: &Int| -> Rat { rat_from_parts(n.clone(), Int::from(2)) };
    let [a, b, c, d, e, f] = form;
    let mut m: [Fractions; 3] = [
        [rat_from_int(a), half(d), half(e)],
        [half(d), rat_from_int(b), half(f)],
        [half(e), half(f), rat_from_int(c)],
    ];
    let mut t: [Fractions; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { Rat::ONE } else { Rat::ZERO }));
    for i in 0..3 {
        if m[i][i].is_zero() {
            if let Some(j) = (i + 1..3).find(|&j| !m[i][j].is_zero()) {
                // Q(e_i + t*e_j) = t*(2*M[i][j] + t*M[j][j]) is not 0 for one of t = 1, -1
                let sum: Rat = &m[i][j] + &m[i][j] + &m[j][j];
                let factor: Rat = if sum.is_zero() { -Rat::ONE } else { Rat::ONE };
                add_column(&mut m, &mut t, j, i, &factor);
            }
        }
        if m[i][i].is_zero() {
            continue;
        }
        for j in i + 1..3 {
            let factor: Rat = -(&m[i][j] / &m[i][i]);
            add_column(&mut m, &mut t, i, j, &factor);
        }
    }
    (std::array::from_fn(|i| m[i][i].clone()), t)
}

/// `(m, s)` with `n = m*s**2` and `m` squarefree.
fn squarefree(n: &Int) -> (Int, Int) {
    let mut s: Int = Int::ONE;
    for (prime, exponent) in factorint(&abs(n), None) {
        s *= prime.pow((exponent / 2) as usize);
    }
    (n / (&s * &s), s)
}

/// The deepest recursion of the descent (`_DESCENT_DEPTH`).
const DESCENT_DEPTH: usize = 400;

/// A short solution `(x, z)` of `x**2 = a*z**2` modulo `b` (`w**2 = a` modulo
/// `b`): the shortest vector of the lattice of the solutions for the norm
/// `x**2 + |a|*z**2` (Gauss' reduction) (`_gaussian_reduce`).
fn gaussian_reduce(w: &Int, a: &Int, b: &Int) -> (Int, Int) {
    type Pair = (Int, Int);
    let a: Int = abs(a);
    let dot = |u: &Pair, v: &Pair| -> Int { &u.0 * &v.0 + &a * &u.1 * &v.1 };
    let mut u: Pair = (b.clone(), Int::ZERO);
    let mut v: Pair = if is_negative(&(b * w)) {
        (-w.clone(), -Int::ONE)
    } else {
        (w.clone(), Int::ONE)
    };
    if b * b < w * w + &a {
        std::mem::swap(&mut u, &mut v);
    }
    loop {
        let dv: Int = dot(&v, &v);
        if dot(&u, &u) <= dv {
            break;
        }
        let k: Int = div_floor(&dot(&u, &v), &dv);
        let next: Pair = (&u.0 - &k * &v.0, &u.1 - &k * &v.1);
        u = std::mem::replace(&mut v, next);
    }
    let c: Pair = (&v.0 - &u.0, &v.1 - &u.1);
    let du: Int = dot(&u, &u);
    if dot(&c, &c) <= du && du <= Int::from(2) * dot(&u, &v) {
        return c;
    }
    u
}

/// A nonzero `(x, y, z)` with `x**2 = a*y**2 + b*z**2` for squarefree `a`, `b`
/// for which one exists (Lagrange's descent); `None` when a step fails
/// (`_descent`).
fn descent(a: &Int, b: &Int, depth: usize) -> PolyResult<Option<Vector>> {
    if depth > DESCENT_DEPTH {
        return Ok(None);
    }
    if abs(a) > abs(b) {
        return Ok(descent(b, a, depth + 1)?.map(|[x, y, z]| [x, z, y]));
    }
    if b.is_one() {
        return Ok(Some([Int::ONE, Int::ZERO, Int::ONE]));
    }
    if a.is_one() {
        return Ok(Some([Int::ONE, Int::ONE, Int::ZERO]));
    }
    if *b == -a.clone() {
        return Ok(Some([Int::ZERO, Int::ONE, Int::ONE]));
    }
    if b == a {
        return Ok(descent(&-Int::ONE, a, depth + 1)?.map(|[x, z, y]| [a * y, z, x]));
    }
    let Some(w) = sqrt_mod(a, &abs(b))? else {
        return Ok(None);
    };
    let (x0, z0) = gaussian_reduce(&w, a, b);
    let t: Int = div_floor(&(&x0 * &x0 - a * &z0 * &z0), b);
    if t.is_zero() {
        return Ok(None);
    }
    let (t1, t2) = squarefree(&t);
    let Some([x1, z1, y1]) = descent(a, &t1, depth + 1)? else {
        return Ok(None);
    };
    let found: Vector = [&x0 * &x1 + a * &z0 * &z1, &z0 * &x1 + &x0 * &z1, t1 * t2 * y1];
    let content: Int = gcd_of(&found);
    if content.is_zero() {
        return Ok(None);
    }
    Ok(Some(found.map(|c| c / &content)))
}

/// The zeros of `a[0]*x**2 + a[1]*y**2 + a[2]*z**2` (squarefree, coprime in
/// pairs, not all of one sign) decided by the Hilbert symbols, and one found
/// by the descent on `(a[2]*z)**2 = -a[0]*a[2]*x**2 - a[1]*a[2]*y**2`;
/// multiplied by `factor` (`_descended`).
fn descended(a: &[Int; 3], factor: &Fractions) -> PolyResult<(bool, Option<Fractions>)> {
    if !is_isotropic(a)? {
        return Ok((true, None));
    }
    let Some([x, y, z]) = descent(&-(&a[0] * &a[2]), &-(&a[1] * &a[2]), 0)? else {
        return Ok((false, None));
    };
    let v: Vector = [&a[2] * y, &a[2] * z, x];
    let zero: Int = v.iter().zip(a).fold(Int::ZERO, |s, (c, k)| s + k * c * c);
    if v.iter().all(|c| c.is_zero()) || !zero.is_zero() {
        return Ok((false, None));
    }
    Ok((true, Some(std::array::from_fn(|i| &factor[i] * rat_from_int(&v[i])))))
}

/// Whether the zeros of the diagonal form are decided, and a nonzero one, if
/// any.
fn diagonal_point(form: &Fractions) -> PolyResult<(bool, Option<Fractions>)> {
    let scale: Int = form.iter().fold(Int::ONE, |s, d| lcm(&s, &denom(d)));
    let mut a: [Int; 3] = std::array::from_fn(|i| numer(&form[i]) * (&scale / denom(&form[i])));
    let largest: Int = Int::from(FACTORED);
    if a.iter().any(|c| abs(c) > largest) {
        return Ok((false, None));
    }
    // a zero v of the form with the coefficients a gives the zero factor*v of the first one
    let mut factor: Fractions = [Rat::ONE, Rat::ONE, Rat::ONE];
    loop {
        let content: Int = gcd_of(&a);
        a = a.map(|c| c / &content);
        for i in 0..3 {
            let (m, s) = squarefree(&a[i]);
            a[i] = m;
            factor[i] = &factor[i] / rat_from_int(&s);
        }
        let mut coprime: bool = true;
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let common: Int = gcd(&a[i], &a[j]);
            if common > Int::ONE {
                a[i] = &a[i] / &common;
                a[j] = &a[j] / &common;
                a[k] = &a[k] * &common;
                factor[k] = &factor[k] * rat_from_int(&common);
                coprime = false;
                break;
            }
        }
        if coprime {
            break;
        }
    }
    if a.iter().all(|c| !is_negative(c)) || a.iter().all(is_negative) {
        // (no coefficient is 0: the determinant is not)
        return Ok((true, None));
    }
    let bounds: [Int; 3] = std::array::from_fn(|i| isqrt(&abs(&(&a[(i + 1) % 3] * &a[(i + 2) % 3]))));
    // (the first of the largest bounds)
    let mut k: usize = 0;
    for i in 1..3 {
        if bounds[i] > bounds[k] {
            k = i;
        }
    }
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    if (&bounds[i] + Int::ONE) * (&bounds[j] + Int::ONE) > Int::from(SEARCH) {
        // sympy/sympy#32050 VI10: x**2 + y**2 = (1 + 10**-14)*z**2 was undecided
        return descended(&a, &factor);
    }
    let mut u: Int = Int::ZERO;
    while u <= bounds[i] {
        let first: Int = &a[i] * &u * &u;
        let mut v: Int = Int::ZERO;
        while v <= bounds[j] {
            let (square, remainder) = div_mod_floor(&-(&first + &a[j] * &v * &v), &a[k]);
            if remainder.is_zero() && !is_negative(&square) && !(u.is_zero() && v.is_zero()) {
                let w: Int = isqrt(&square);
                if &w * &w == square {
                    let mut found: Fractions = [Rat::ZERO, Rat::ZERO, Rat::ZERO];
                    found[i] = &factor[i] * rat_from_int(&u);
                    found[j] = &factor[j] * rat_from_int(&v);
                    found[k] = &factor[k] * rat_from_int(&w);
                    return Ok((true, Some(found)));
                }
            }
            v += Int::ONE;
        }
        u += Int::ONE;
    }
    Ok((true, None))
}

/// Whether the zeros of a form of nonzero determinant are decided, and a
/// primitive one: `(true, None)` when 0 is the only one; a `Value` error for
/// a form of determinant 0 (a pair of lines or a double line, whose zeros are
/// not those of a conic: its kernel is a zero, a singular point)
/// (`cone_point`).
pub fn cone_point(form: &TernaryForm) -> PolyResult<(bool, Option<Vector>)> {
    if determinant(form).is_zero() {
        // sympy/sympy#32050 VI14: the diagonalisation divided by zero
        let shown: Vec<String> = form.iter().map(|c| c.to_string()).collect();
        return Err(value_error(format!(
            "the form ({}) has determinant 0",
            shown.join(", ")
        )));
    }
    let (form_, t) = diagonal(form);
    let (decided, w) = diagonal_point(&form_)?;
    let Some(w) = w else {
        return Ok((decided, None));
    };
    let image: Fractions = std::array::from_fn(|i| &t[i][0] * &w[0] + &t[i][1] * &w[1] + &t[i][2] * &w[2]);
    let point: Vector = primitive(&image);
    assert!(value(form, &point).is_zero(), "a point of the cone");
    Ok((true, Some(point)))
}

/// The second point `Q(D)*P - B(P, D)*D` of the line through `P` with the
/// direction `D = p*U + q*V`, `B(P, D) = Q(P + D) - Q(P) - Q(D)`.
fn lines(form: &TernaryForm, point: &Vector) -> Family {
    let [a, b, c, d, e, f] = form;
    let [x, y, z] = point;
    let two: Int = Int::from(2);
    let gradient: Vector = [
        &two * a * x + d * y + e * z,
        d * x + &two * b * y + f * z,
        e * x + f * y + &two * c * z,
    ];
    // U, V: the unit vectors other than one in the direction of a nonzero coordinate of P
    let skipped: usize = (0..3).rev().find(|&i| !point[i].is_zero()).expect("a nonzero point");
    let (i, j, mixed) = match skipped {
        2 => (0, 1, d),
        1 => (0, 2, e),
        _ => (1, 2, f),
    };
    let coordinate = |n: usize| -> BinaryForm {
        let (s, t, u): (Int, Int, Int) = (&point[n] * &form[i], &point[n] * mixed, &point[n] * &form[j]);
        if n == i {
            [s - &gradient[i], t - &gradient[j], u]
        } else if n == j {
            [s, t - &gradient[i], u - &gradient[j]]
        } else {
            [s, t, u]
        }
    };
    divided(&[coordinate(0), coordinate(1), coordinate(2)])
}

fn divided(family: &Family) -> Family {
    let content: Int = gcd_of(family.iter().flatten());
    std::array::from_fn(|n| std::array::from_fn(|i| &family[n][i] / &content))
}

fn at(g: &BinaryForm, p: &Int, q: &Int) -> Int {
    &g[0] * p * p + &g[1] * p * q + &g[2] * q * q
}

/// The forms at `(m1*p + m2*q, m3*p + m4*q)`.
fn substituted(family: &Family, m: &[Int; 4]) -> Family {
    let [s, t, u, v] = m;
    let two: Int = Int::from(2);
    std::array::from_fn(|n| {
        let g: &BinaryForm = &family[n];
        let [a, b, c] = g;
        [
            at(g, s, u),
            &two * a * s * t + b * (s * v + t * u) + &two * c * u * v,
            at(g, t, v),
        ]
    })
}

/// What is made small by the choice of the basis: the coefficients, then
/// their negative signs, the last coordinate first.
fn measure(family: &Family) -> (Int, usize, Vec<Int>, Vec<Int>) {
    let entries: Vec<&Int> = family.iter().rev().flatten().collect();
    (
        entries.iter().fold(Int::ZERO, |s, c| s + abs(c)),
        entries.iter().filter(|c| is_negative(c)).count(),
        entries.iter().map(|c| abs(c)).collect(),
        entries.iter().map(|c| -(*c).clone()).collect(),
    )
}

/// The steps between the bases of a lattice.
const STEPS: [[i64; 4]; 6] = [
    [1, 1, 0, 1],
    [1, -1, 0, 1],
    [1, 0, 1, 1],
    [1, 0, -1, 1],
    [0, 1, 1, 0],
    [1, 0, 0, -1],
];

/// The same family on a basis with small coefficients, up to the sign (the
/// one of `k`).
fn reduced(family: Family) -> Family {
    let mut best: Family = family;
    loop {
        let negated: Family = best.clone().map(|g| g.map(|c| -c));
        let smaller: Family = std::iter::once(negated)
            .chain(STEPS.iter().map(|step| substituted(&best, &step.map(Int::from))))
            .min_by_key(measure)
            .expect("a step");
        if measure(&smaller) >= measure(&best) {
            return best;
        }
        best = smaller;
    }
}

/// The largest elementary divisor of the matrix of the coefficients: the
/// determinant over the gcd of the minors of order 2.
fn elementary_divisor(family: &Family) -> Int {
    let mut minors: Int = Int::ZERO;
    for (r, s) in [(0, 1), (0, 2), (1, 2)] {
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let minor: Int = &family[r][i] * &family[s][j] - &family[r][j] * &family[s][i];
            minors = gcd(&minors, &minor);
        }
    }
    let [x, y, z] = family;
    let determinant: Int = &x[0] * (&y[1] * &z[2] - &y[2] * &z[1]) - &x[1] * (&y[0] * &z[2] - &y[2] * &z[0])
        + &x[2] * (&y[0] * &z[1] - &y[1] * &z[0]);
    abs(&determinant) / minors
}

/// A basis (in Hermite's form) of the pairs which are multiples of `(p, q)`
/// modulo `c`, as the matrix of [`substituted`].
fn lattice(p: &Int, q: &Int, c: &Int) -> [Int; 4] {
    let (s, _, g) = igcdex(p, c);
    let rest: Int = div_floor(c, &g);
    [g, Int::ZERO, mod_floor(&(s * q), &rest), rest]
}

/// The classes `(p : q)` modulo `prime**v` on which `prime**v`, `v >= 1`, is
/// the part of `prime` in the gcd of the values, as `(prime**v, p, q)`: the
/// gcd depends on the class modulo `modulus = prime**exponent` only.
fn classes(family: &Family, prime: &Int, modulus: &Int) -> BTreeSet<Class> {
    let mut found: BTreeSet<Class> = BTreeSet::new();
    let mut visit = |p: &Int, q: &Int| {
        let content: Int = family.iter().fold(modulus.clone(), |g, form| gcd(&g, &at(form, p, q)));
        if content > Int::ONE {
            let class: Class = (content.clone(), mod_floor(p, &content), mod_floor(q, &content));
            found.insert(class);
        }
    };
    let mut q: Int = Int::ZERO;
    while q < *modulus {
        visit(&Int::ONE, &q);
        q += Int::ONE;
    }
    let mut p: Int = Int::ZERO;
    while p < *modulus {
        visit(&p, &Int::ONE);
        p += prime;
    }
    found
}

/// The class modulo the product of two coprime moduli.
fn crt(first: &Class, second: &Class) -> Class {
    let (m, p, q) = first;
    let (n, r, s) = second;
    let (u, v, _) = igcdex(m, n);
    let mn: Int = m * n;
    let joined = |one: &Int, other: &Int| -> Int { mod_floor(&(one * &v * n + other * &u * m), &mn) };
    let (x, y): (Int, Int) = (joined(p, r), joined(q, s));
    (mn, x, y)
}

/// A primitive zero with small coordinates, by a short search.
fn small_point(form: &TernaryForm) -> Option<Vector> {
    const BOUND: i64 = 12;
    let mut best: Option<(i64, Vector)> = None;
    for x in 0..=BOUND {
        for y in -BOUND..=BOUND {
            for z in -BOUND..=BOUND {
                let size: i64 = x + y.abs() + z.abs();
                if size == 0 || best.as_ref().is_some_and(|(least, _)| size >= *least) {
                    continue;
                }
                let v: Vector = [Int::from(x), Int::from(y), Int::from(z)];
                if gcd_of(&v).is_one() && value(form, &v).is_zero() {
                    best = Some((size, v));
                }
            }
        }
    }
    best.map(|(_, v)| v)
}

/// The integer zeros of a ternary quadratic form as the union of the families
/// `k*(X(p, q), Y(p, q), Z(p, q))` over all the integers `k, p, q`; the empty
/// list when 0 is the only zero, `None` for a form of determinant 0 (a pair
/// of planes or a line) and for coefficients too large for the search
/// (`cone_families`).
///
/// The solutions of `2*x**2 + y**2 = 2*z**2` are `k*(p**2 - 2*q**2, 4*p*q,
/// p**2 + 2*q**2)` and the same with `-x`.
pub fn cone_families(form: &TernaryForm) -> Option<Vec<Family>> {
    if determinant(form).is_zero() {
        return None;
    }
    let point: Vector = match small_point(form) {
        Some(point) => point,
        None => match cone_point(form) {
            Err(_) | Ok((false, _)) => return None,
            Ok((true, None)) => return Some(Vec::new()),
            Ok((true, Some(point))) => point,
        },
    };
    let family: Family = lines(form, &point);
    let divisor: Int = elementary_divisor(&family);
    if divisor > Int::from(FACTORED) {
        return None;
    }
    // the gcd of the values divides the divisor, its part of each prime depends on the class of (p : q)
    // modulo the power of the prime only: a family for each choice, at each prime, of no restriction or
    // of one class where the prime divides the gcd (the union covers every primitive zero once divided)
    let free: Class = (Int::ONE, Int::ZERO, Int::ZERO);
    let mut choices: Vec<Class> = vec![free.clone()];
    for (prime, exponent) in factorint(&divisor, None) {
        let modulus: Int = prime.pow(exponent as usize);
        if modulus > Int::from(CLASSES) {
            return None;
        }
        let mut options: Vec<Class> = vec![free.clone()];
        options.extend(classes(&family, &prime, &modulus));
        choices = choices
            .iter()
            .flat_map(|c| options.iter().map(move |o| crt(c, o)))
            .collect();
        if choices.len() > CHOICES {
            return None;
        }
    }
    let mut families: Vec<Family> = choices
        .iter()
        .map(|(c, p, q)| {
            let basis: [Int; 4] = if *c > Int::ONE {
                lattice(p, q, c)
            } else {
                [Int::ONE, Int::ZERO, Int::ZERO, Int::ONE]
            };
            canonical(&reduced(divided(&substituted(&family, &basis))))
        })
        .collect();
    // (the measure determines the family)
    families.sort_by_cached_key(measure);
    families.dedup();
    Some(families)
}

/// One of the families with the same values up to the sign: `p` and `q`
/// exchanged, `q` negated, all negated (the sign of `k`).
fn canonical(family: &Family) -> Family {
    let mut variants: Vec<Family> = Vec::new();
    for swap in [false, true] {
        for flip in [1, -1] {
            for sign in [1, -1] {
                let (outer, inner): (Int, Int) = (Int::from(sign), Int::from(sign * flip));
                variants.push(family.clone().map(|[a, b, c]| {
                    let (a, c) = if swap { (c, a) } else { (a, c) };
                    [&outer * a, &inner * b, &outer * c]
                }));
            }
        }
    }
    variants.into_iter().min_by_key(measure).expect("a variant")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(c: [i64; 6]) -> TernaryForm {
        c.map(Int::from)
    }

    #[test]
    fn families_of_a_cone() {
        let expected: Vec<Family> = [[[1, 0, -2], [0, 4, 0], [1, 0, 2]], [[-1, 0, 2], [0, 4, 0], [1, 0, 2]]]
            .map(|f: [[i64; 3]; 3]| f.map(|g| g.map(Int::from)))
            .to_vec();
        assert_eq!(cone_families(&form([2, 1, -2, 0, 0, 0])), Some(expected));
    }

    #[test]
    fn only_the_zero_vector() {
        assert_eq!(cone_point(&form([1, 1, -3, 0, 0, 0])).unwrap(), (true, None));
        assert_eq!(cone_families(&form([1, 1, -3, 0, 0, 0])), Some(Vec::new()));
        assert_eq!(cone_families(&form([1, 1, 1, 0, 0, 0])), Some(Vec::new()));
        // a pair of planes
        assert_eq!(cone_families(&form([0, 0, 0, 1, 0, 0])), None);
        assert!(cone_point(&form([0, 0, 0, 1, 0, 0])).is_err());
        assert!(cone_point(&form([1, 1, 0, -2, 0, 0])).is_err());
    }

    /// sympy/sympy#32050 VI10: beyond Holzer's search.
    #[test]
    fn large_coefficients() {
        let n: i64 = 100_000_000_000_000;
        for c in [[n, n, -(n + 1)], [n, n, -100_000_020_000_001]] {
            let large: TernaryForm = form([c[0], c[1], c[2], 0, 0, 0]);
            let (decided, point) = cone_point(&large).unwrap();
            assert!(decided && value(&large, &point.unwrap()).is_zero());
        }
        assert_eq!(cone_point(&form([1, 1, -2_000_006, 0, 0, 0])).unwrap(), (true, None));
    }

    /// The descent and the Hilbert symbols against Holzer's complete search,
    /// on diagonal forms which are reduced.
    #[test]
    fn descent_and_search() {
        let ones: Fractions = [Rat::ONE, Rat::ONE, Rat::ONE];
        let mut compared: usize = 0;
        for (a, b, c) in (1..14i64).flat_map(|a| (1..14i64).flat_map(move |b| (1..14i64).map(move |c| (a, b, -c)))) {
            let v: [Int; 3] = [a, b, c].map(Int::from);
            let coprime: bool = (0..3).all(|i| gcd(&v[i], &v[(i + 1) % 3]).is_one());
            if !coprime || v.iter().any(|n| !squarefree(n).1.is_one()) {
                continue;
            }
            let (decided, searched) = diagonal_point(&v.clone().map(|n| rat_from_int(&n))).unwrap();
            let (found, point) = descended(&v, &ones).unwrap();
            assert!(decided && found && searched.is_none() == point.is_none(), "{v:?}");
            compared += 1;
        }
        assert!(compared > 100);
    }
}
