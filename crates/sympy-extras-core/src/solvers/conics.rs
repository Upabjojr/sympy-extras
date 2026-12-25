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
//! also proves that there is none.

use std::collections::BTreeSet;

use crate::core::intfunc::igcdex;
use crate::ntheory::factor_::factorint;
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

/// Whether the zeros of the diagonal form are decided, and a nonzero one, if
/// any.
fn diagonal_point(form: &Fractions) -> (bool, Option<Fractions>) {
    let scale: Int = form.iter().fold(Int::ONE, |s, d| lcm(&s, &denom(d)));
    let mut a: [Int; 3] = std::array::from_fn(|i| numer(&form[i]) * (&scale / denom(&form[i])));
    let largest: Int = Int::from(FACTORED);
    if a.iter().any(|c| abs(c) > largest) {
        return (false, None);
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
        return (true, None);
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
        return (false, None);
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
                    return (true, Some(found));
                }
            }
            v += Int::ONE;
        }
        u += Int::ONE;
    }
    (true, None)
}

/// Whether the zeros of a form of nonzero determinant are decided, and a
/// primitive one: `(true, None)` when 0 is the only one (`cone_point`).
pub fn cone_point(form: &TernaryForm) -> (bool, Option<Vector>) {
    let (form_, t) = diagonal(form);
    let (decided, w) = diagonal_point(&form_);
    let Some(w) = w else {
        return (decided, None);
    };
    let image: Fractions = std::array::from_fn(|i| &t[i][0] * &w[0] + &t[i][1] * &w[1] + &t[i][2] * &w[2]);
    let point: Vector = primitive(&image);
    assert!(value(form, &point).is_zero(), "a point of the cone");
    (true, Some(point))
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
            (false, _) => return None,
            (true, None) => return Some(Vec::new()),
            (true, Some(point)) => point,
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
        assert_eq!(cone_point(&form([1, 1, -3, 0, 0, 0])), (true, None));
        assert_eq!(cone_families(&form([1, 1, -3, 0, 0, 0])), Some(Vec::new()));
        assert_eq!(cone_families(&form([1, 1, 1, 0, 0, 0])), Some(Vec::new()));
        // a pair of planes
        assert_eq!(cone_families(&form([0, 0, 0, 1, 0, 0])), None);
    }
}
