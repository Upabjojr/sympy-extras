//! Ports of mpmath's `identification.pslq` and of its `polyroots`
//! (Durand–Kerner) for the structure theorem: the integer relations of
//! real numbers given at a working precision, in mpmath's fixed-point
//! arithmetic step for step, and the complex roots of a polynomial.

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use dashu_int::IBig;

use crate::core::evalf::{Complex, Real};

fn floor_div(a: &IBig, b: &IBig) -> IBig {
    let q: IBig = a / b;
    let r: IBig = a - &q * b;
    if r != IBig::ZERO && ((r < IBig::ZERO) != (*b < IBig::ZERO)) {
        q - IBig::ONE
    } else {
        q
    }
}

fn shr(a: &IBig, k: usize) -> IBig {
    // Python's arithmetic shift: the floor of a / 2**k
    floor_div(a, &(IBig::ONE << k))
}

fn abs(a: &IBig) -> IBig {
    if *a < IBig::ZERO {
        -a.clone()
    } else {
        a.clone()
    }
}

fn isqrt(a: &IBig) -> IBig {
    // the floor of the square root of a nonnegative integer
    if *a <= IBig::ZERO {
        return IBig::ZERO;
    }
    crate::numbers::isqrt(a)
}

/// `round_fixed`.
fn round_fixed(x: &IBig, prec: usize) -> IBig {
    shr(&(x + (IBig::ONE << (prec - 1))), prec) << prec
}

/// `sqrt_fixed`: `isqrt(x << prec)`.
fn sqrt_fixed(x: &IBig, prec: usize) -> IBig {
    isqrt(&(x << prec))
}

/// `to_fixed`: the binary float `x` as `floor(x * 2**prec)`.
pub fn to_fixed(x: &Real, prec: usize) -> IBig {
    let repr = x.repr();
    let man: IBig = repr.significand().clone();
    let offset: isize = repr.exponent() + prec as isize;
    if offset >= 0 {
        man << offset as usize
    } else {
        shr(&man, (-offset) as usize)
    }
}

/// mpmath's `pslq(x, maxcoeff=maxcoeff, maxsteps=maxsteps)` at the working
/// precision `prec` (bits): an integer relation of the values, or `None`.
pub fn pslq(values: &[Real], prec: usize, maxcoeff: i64, maxsteps: usize) -> Option<Vec<i64>> {
    pslq_tol(values, prec, maxcoeff, maxsteps, None)
}

/// [`pslq`] with mpmath's `tol` (the default `2**(-0.75*prec)` without it).
pub fn pslq_tol(
    values: &[Real],
    prec: usize,
    maxcoeff: i64,
    maxsteps: usize,
    tolerance: Option<&Real>,
) -> Option<Vec<i64>> {
    let n: usize = values.len();
    if n < 2 || prec < 53 {
        return None;
    }
    let target: usize = (prec as f64 * 0.75) as usize;
    let prec: usize = prec + 60;
    // tol = 2**-target (or the tolerance given) as a fixed-point number
    let tol: IBig = match tolerance {
        Some(t) => to_fixed(t, prec),
        None if prec >= target => IBig::ONE << (prec - target),
        None => IBig::ZERO,
    };
    if tol == IBig::ZERO {
        return None;
    }
    let mut x: Vec<IBig> = vec![IBig::ZERO];
    for v in values {
        x.push(to_fixed(v, prec));
    }
    let minx: IBig = x[1..].iter().map(abs).min().expect("values");
    if minx == IBig::ZERO {
        return None;
    }
    if minx < floor_div(&tol, &IBig::from(100)) {
        return None;
    }
    let one: IBig = IBig::ONE << prec;
    let g: IBig = sqrt_fixed(&floor_div(&(IBig::from(4) << prec), &IBig::from(3)), prec);
    let mut a: HashMap<(usize, usize), IBig> = HashMap::new();
    let mut b: HashMap<(usize, usize), IBig> = HashMap::new();
    let mut h: HashMap<(usize, usize), IBig> = HashMap::new();
    for i in 1..=n {
        for j in 1..=n {
            let v: IBig = if i == j { one.clone() } else { IBig::ZERO };
            a.insert((i, j), v.clone());
            b.insert((i, j), v);
            h.insert((i, j), IBig::ZERO);
        }
    }
    let mut s: Vec<IBig> = vec![IBig::ZERO; n + 1];
    for k in 1..=n {
        let mut t: IBig = IBig::ZERO;
        for xj in &x[k..=n] {
            t += shr(&(xj * xj), prec);
        }
        s[k] = sqrt_fixed(&t, prec);
    }
    let t: IBig = s[1].clone();
    let mut y: Vec<IBig> = x.clone();
    for k in 1..=n {
        y[k] = floor_div(&(&x[k] << prec), &t);
        s[k] = floor_div(&(&s[k] << prec), &t);
    }
    for i in 1..=n {
        for j in i + 1..n {
            h.insert((i, j), IBig::ZERO);
        }
        if i < n {
            let v: IBig = if s[i] != IBig::ZERO {
                floor_div(&(&s[i + 1] << prec), &s[i])
            } else {
                IBig::ZERO
            };
            h.insert((i, i), v);
        }
        for j in 1..i {
            let sjj1: IBig = &s[j] * &s[j + 1];
            let v: IBig = if sjj1 != IBig::ZERO {
                floor_div(&((-(&y[i] * &y[j])) << prec), &sjj1)
            } else {
                IBig::ZERO
            };
            h.insert((i, j), v);
        }
    }
    let get = |m: &HashMap<(usize, usize), IBig>, i: usize, j: usize| -> IBig { m[&(i, j)].clone() };
    for i in 2..=n {
        for j in (1..i).rev() {
            let hjj: IBig = get(&h, j, j);
            if hjj == IBig::ZERO {
                continue;
            }
            let t: IBig = round_fixed(&floor_div(&(get(&h, i, j) << prec), &hjj), prec);
            y[j] = &y[j] + shr(&(&t * &y[i]), prec);
            for k in 1..=j {
                let v: IBig = get(&h, i, k) - shr(&(&t * get(&h, j, k)), prec);
                h.insert((i, k), v);
            }
            for k in 1..=n {
                let v: IBig = get(&a, i, k) - shr(&(&t * get(&a, j, k)), prec);
                a.insert((i, k), v);
                let w: IBig = get(&b, k, j) + shr(&(&t * get(&b, k, i)), prec);
                b.insert((k, j), w);
            }
        }
    }
    let maxc: IBig = IBig::from(maxcoeff);
    for _ in 0..maxsteps {
        let mut m: usize = 0;
        let mut szmax: IBig = IBig::from(-1);
        let mut gi: IBig = IBig::ONE;
        for i in 1..n {
            gi = &gi * &g;
            let sz: IBig = shr(&(&gi * abs(&get(&h, i, i))), prec * (i - 1));
            if sz > szmax {
                m = i;
                szmax = sz;
            }
        }
        y.swap(m, m + 1);
        for i in 1..=n {
            let (p, q) = (get(&h, m, i), get(&h, m + 1, i));
            h.insert((m, i), q);
            h.insert((m + 1, i), p);
            let (p, q) = (get(&a, m, i), get(&a, m + 1, i));
            a.insert((m, i), q);
            a.insert((m + 1, i), p);
            let (p, q) = (get(&b, i, m), get(&b, i, m + 1));
            b.insert((i, m), q);
            b.insert((i, m + 1), p);
        }
        if m + 2 <= n {
            let (hmm, hmm1) = (get(&h, m, m), get(&h, m, m + 1));
            let t0: IBig = sqrt_fixed(&shr(&(&hmm * &hmm + &hmm1 * &hmm1), prec), prec);
            if t0 == IBig::ZERO {
                break;
            }
            let t1: IBig = floor_div(&(&hmm << prec), &t0);
            let t2: IBig = floor_div(&(&hmm1 << prec), &t0);
            for i in m..=n {
                let (t3, t4) = (get(&h, i, m), get(&h, i, m + 1));
                h.insert((i, m), shr(&(&t1 * &t3 + &t2 * &t4), prec));
                h.insert((i, m + 1), shr(&(-(&t2 * &t3) + &t1 * &t4), prec));
            }
        }
        for i in m + 1..=n {
            let top: usize = (i - 1).min(m + 1);
            for j in (1..=top).rev() {
                let hjj: IBig = get(&h, j, j);
                if hjj == IBig::ZERO {
                    break;
                }
                let t: IBig = round_fixed(&floor_div(&(get(&h, i, j) << prec), &hjj), prec);
                y[j] = &y[j] + shr(&(&t * &y[i]), prec);
                for k in 1..=j {
                    let v: IBig = get(&h, i, k) - shr(&(&t * get(&h, j, k)), prec);
                    h.insert((i, k), v);
                }
                for k in 1..=n {
                    let v: IBig = get(&a, i, k) - shr(&(&t * get(&a, j, k)), prec);
                    a.insert((i, k), v);
                    let w: IBig = get(&b, k, j) + shr(&(&t * get(&b, k, i)), prec);
                    b.insert((k, j), w);
                }
            }
        }
        for i in 1..=n {
            let err: IBig = abs(&y[i]);
            if err < tol {
                let vec: Vec<IBig> = (1..=n).map(|j| shr(&round_fixed(&get(&b, j, i), prec), prec)).collect();
                if vec.iter().map(abs).max().is_some_and(|v| v < maxc) {
                    return Some(
                        vec.iter()
                            .map(|v| i64::try_from(v).expect("a small coefficient"))
                            .collect(),
                    );
                }
            }
        }
        let recnorm: IBig = h.values().map(abs).max().unwrap_or(IBig::ZERO);
        if recnorm != IBig::ZERO {
            let norm: IBig = floor_div(
                &shr(&floor_div(&(IBig::ONE << (2 * prec)), &recnorm), prec),
                &IBig::from(100),
            );
            if norm >= maxc {
                break;
            }
        } else {
            break;
        }
    }
    None
}

/// The complex roots of a polynomial with integer coefficients (highest
/// degree first) by the Durand–Kerner iteration of mpmath's `polyroots`, at
/// `prec` bits; `None` when it does not converge in `maxsteps`.
pub fn polyroots(coefficients: &[crate::numbers::Int], prec: usize, maxsteps: usize) -> Option<Vec<Complex>> {
    use crate::core::evalf::{complex, real_rat};
    use crate::numbers::Rat;
    let deg: usize = coefficients.len().checked_sub(1)?;
    if deg == 0 {
        return Some(vec![]);
    }
    let wp: usize = prec + 20;
    let lead: Rat = Rat::from(coefficients[0].clone());
    let monic: Vec<Complex> = coefficients
        .iter()
        .map(|c| complex(real_rat(&(Rat::from(c.clone()) / &lead), wp), real_rat(&Rat::ZERO, wp)))
        .collect();
    let eval = |z: &Complex| -> Complex {
        let mut r: Complex = monic[0].clone();
        for c in &monic[1..] {
            r = &r * z + c;
        }
        r
    };
    let seed: Complex = complex(
        real_rat(
            &Rat::from_parts(crate::numbers::Int::from(4), dashu_int::UBig::from(10u8)),
            wp,
        ),
        real_rat(
            &Rat::from_parts(crate::numbers::Int::from(9), dashu_int::UBig::from(10u8)),
            wp,
        ),
    );
    let mut roots: Vec<Complex> = Vec::new();
    let mut power: Complex = complex(real_rat(&Rat::ONE, wp), real_rat(&Rat::ZERO, wp));
    for _ in 0..deg {
        roots.push(power.clone());
        power = &power * &seed;
    }
    let tiny: Real = real_rat(
        &Rat::from_parts(crate::numbers::Int::ONE, dashu_int::UBig::ONE << prec),
        wp,
    );
    let size = |z: &Complex| -> Real {
        let (a, b) = crate::core::evalf::parts(z);
        (&a * &a + &b * &b).sqrt()
    };
    for _ in 0..maxsteps {
        let mut moved: Real = real_rat(&Rat::ZERO, wp);
        for i in 0..deg {
            let mut denominator: Complex = complex(real_rat(&Rat::ONE, wp), real_rat(&Rat::ZERO, wp));
            for j in 0..deg {
                if i != j {
                    denominator = &denominator * &(&roots[i] - &roots[j]);
                }
            }
            if size(&denominator) == real_rat(&Rat::ZERO, wp) {
                return None;
            }
            let step: Complex = eval(&roots[i]) / &denominator;
            let s: Real = size(&step);
            if s > moved {
                moved = s;
            }
            roots[i] = &roots[i] - &step;
        }
        if moved < tiny {
            return Some(roots);
        }
    }
    None
}

// PORTED FROM mpmath: mpmath/identification.py (findpoly, fracgcd, pslqstring, prodstring,
// quadraticstring, transforms, identify), mpmath 1.3. Copyright (c) 2005-2023 Fredrik Johansson
// and mpmath contributors. BSD 3-clause license.

fn real_at(v: &Real, prec: usize) -> Real {
    v.clone().with_precision(prec).value()
}

fn real_abs(v: &Real) -> Real {
    if *v < Real::ZERO {
        -v.clone()
    } else {
        v.clone()
    }
}

/// mpmath's `findpoly(x, n=1)`: whether `x` is a rational (an integer
/// relation of 1 and `x`), at the working precision.
fn findpoly_linear(x: &Real, prec: usize) -> bool {
    if *x == Real::ZERO {
        return true;
    }
    let one: Real = crate::core::evalf::real_int(&crate::numbers::Int::ONE, prec);
    pslq(&[one, real_at(x, prec)], prec, 1000, 100).is_some()
}

/// Python's `//` on integers.
fn floor_div_i64(a: i64, b: i64) -> i64 {
    let q: i64 = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

/// Python's `%` on integers (the sign of the divisor).
fn floor_mod_i64(a: i64, b: i64) -> i64 {
    a - b * floor_div_i64(a, b)
}

/// `p/q` in lowest terms with Python's integer arithmetic (`fracgcd`).
fn python_fracgcd(p: i64, q: i64) -> Result<i64, (i64, i64)> {
    let (mut x, mut y) = (p, q);
    while y != 0 {
        let r: i64 = floor_mod_i64(x, y);
        x = y;
        y = r;
    }
    let (mut p, mut q) = (p, q);
    if x != 1 {
        p = floor_div_i64(p, x);
        q = floor_div_i64(q, x);
    }
    if q == 1 {
        Ok(p)
    } else {
        Err((p, q))
    }
}

fn pslqstring(r: &[i64], constants: &[(Real, String)]) -> String {
    let q: i64 = r[0];
    let mut parts: Vec<String> = Vec::new();
    for (i, &p) in r[1..].iter().enumerate() {
        if p == 0 {
            continue;
        }
        let cs: String = if constants[i].1 == "1" {
            String::new()
        } else {
            format!("*{}", constants[i].1)
        };
        let term: String = match python_fracgcd(-p, q) {
            Ok(z) if z > 0 => format!("{}{}", z, cs),
            Ok(z) => format!("({}){}", z, cs),
            Err((a, b)) => format!("({}/{}){}", a, b, cs),
        };
        parts.push(term);
    }
    let s: String = parts.join(" + ");
    if s.contains('+') || s.contains('*') {
        return format!("({})", s);
    }
    if s.is_empty() {
        "0".to_string()
    } else {
        s
    }
}

fn prodstring(r: &[i64], constants: &[(Real, String)]) -> Option<String> {
    let q: i64 = r[0];
    let (mut num, mut den): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    for (i, &p) in r[1..].iter().enumerate() {
        if p == 0 {
            continue;
        }
        let cs: &str = &constants[i].1;
        match python_fracgcd(-p, q) {
            Ok(z) => {
                let t: String = if z.abs() == 1 {
                    cs.to_string()
                } else {
                    format!("{}**{}", cs, z.abs())
                };
                if z < 0 {
                    den.push(t)
                } else {
                    num.push(t)
                }
            }
            Err((a, b)) => {
                let t: String = format!("{}**({}/{})", cs, a.abs(), b);
                if a < 0 {
                    den.push(t)
                } else {
                    num.push(t)
                }
            }
        }
    }
    let (num, den) = (num.join("*"), den.join("*"));
    match (num.is_empty(), den.is_empty()) {
        (false, false) => Some(format!("({})/({})", num, den)),
        (false, true) => Some(num),
        (true, false) => Some(format!("1/({})", den)),
        (true, true) => None,
    }
}

fn quadraticstring(t: &Real, a: i64, b: i64, c: i64, prec: usize) -> String {
    let (a, b, c) = if c < 0 { (-a, -b, -c) } else { (a, b, c) };
    let disc: i64 = b * b - 4 * a * c;
    // the root nearer t (with a negative discriminant the two are
    // conjugates, equally far from the real t: the second)
    let first: bool = disc >= 0 && {
        let int = |n: i64| crate::core::evalf::real_int(&crate::numbers::Int::from(n), prec);
        let root: Real = int(disc).sqrt();
        let two_c: Real = int(2 * c);
        let u1: Real = &(&int(-b) + &root) / &two_c;
        let u2: Real = &(&int(-b) - &root) / &two_c;
        real_abs(&(&u1 - t)) < real_abs(&(&u2 - t))
    };
    if first {
        if b != 0 {
            format!("(({}+sqrt({}))/{})", -b, disc, 2 * c)
        } else {
            format!("(sqrt({})/{})", -4 * a * c, 2 * c)
        }
    } else if b != 0 {
        format!("(({}-sqrt({}))/{})", -b, disc, 2 * c)
    } else {
        format!("(-sqrt({})/{})", -4 * a * c, 2 * c)
    }
}

/// The transformation of mpmath's `transforms` number `i` of `x` by the
/// constant `c`, `None` where it is undefined (a logarithm of a number
/// which is not positive).
fn transform(i: usize, x: &Real, c: &Real) -> Option<Real> {
    let ln = |v: Real| -> Option<Real> {
        if v > Real::ZERO {
            Some(v.ln())
        } else {
            None
        }
    };
    let sq = |v: Real| -> Real { &v * &v };
    Some(match i {
        0 => x * c,
        1 => x / c,
        2 => c / x,
        3 => sq(x * c),
        4 => sq(x / c),
        5 => sq(c / x),
        6 => c * &sq(x.clone()),
        7 => &sq(x.clone()) / c,
        8 => c / &sq(x.clone()),
        9 => (x * c).sqrt(),
        10 => (x / c).sqrt(),
        11 => (c / x).sqrt(),
        12 => c * &x.sqrt(),
        13 => &x.sqrt() / c,
        14 => c / &x.sqrt(),
        15 => (x * c).exp(),
        16 => (x / c).exp(),
        17 => (c / x).exp(),
        18 => c * &x.exp(),
        19 => &x.exp() / c,
        20 => c / &x.exp(),
        21 => ln(x * c)?,
        22 => ln(x / c)?,
        23 => ln(c / x)?,
        24 => c * &ln(x.clone())?,
        25 => &ln(x.clone())? / c,
        26 => c / &ln(x.clone())?,
        _ => unreachable!("27 transforms"),
    })
}

/// The formula templates and the flag "skip the constant 1" of mpmath's
/// `transforms`.
const TRANSFORMS: [(&str, bool); 27] = [
    ("$y/$c", false),
    ("$c*$y", true),
    ("$c/$y", false),
    ("sqrt($y)/$c", false),
    ("$c*sqrt($y)", true),
    ("$c/sqrt($y)", false),
    ("sqrt($y)/sqrt($c)", true),
    ("sqrt($c)*sqrt($y)", true),
    ("sqrt($c)/sqrt($y)", true),
    ("$y**2/$c", false),
    ("$c*$y**2", true),
    ("$c/$y**2", false),
    ("$y**2/$c**2", true),
    ("$c**2*$y**2", true),
    ("$c**2/$y**2", true),
    ("log($y)/$c", false),
    ("$c*log($y)", true),
    ("$c/log($y)", false),
    ("log($y/$c)", true),
    ("log($c*$y)", true),
    ("log($c/$y)", false),
    ("exp($y)/$c", false),
    ("$c*exp($y)", true),
    ("$c/exp($y)", false),
    ("exp($y/$c)", true),
    ("exp($c*$y)", true),
    ("exp($c/$y)", false),
];

/// mpmath's `identify(x, constants, tol, maxcoeff, full)` at the working
/// precision `prec` (bits): the formulas found for `x` (the first only
/// unless `full`, all of them shortest first with it), `constants` the
/// named values (sorted by name, as mpmath does with a dict).
pub fn identify(
    x: &Real,
    constants: &[(String, Real)],
    tol: Option<&Real>,
    maxcoeff: i64,
    full: bool,
    prec: usize,
) -> Vec<String> {
    let x: Real = real_at(x, prec);
    if x == Real::ZERO {
        return vec!["0".to_string()];
    }
    if x < Real::ZERO {
        return identify(&-x, constants, tol, maxcoeff, full, prec)
            .into_iter()
            .map(|s| format!("-({})", s))
            .collect();
    }
    let tol: Real = match tol {
        Some(t) => real_at(t, prec),
        None => {
            // eps**0.7
            let eps: Real = real_at(&(Real::ONE >> (prec as isize - 1)), prec);
            (eps.ln() * real_at(&Real::try_from(0.7f64).expect("finite"), prec)).exp()
        }
    };
    let m: i64 = maxcoeff;
    let m2: Real = crate::core::evalf::real_int(&crate::numbers::Int::from(m * m), prec);
    let mut named: Vec<(String, Real)> = constants.to_vec();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    // mpmath's test `1 not in [value for (name, value) in constants]`
    // looks at the names: 1 is always added
    let mut list: Vec<(Real, String)> = vec![(
        crate::core::evalf::real_int(&crate::numbers::Int::ONE, prec),
        "1".to_string(),
    )];
    list.extend(named.into_iter().map(|(n, v)| (real_at(&v, prec), n)));
    let mut solutions: Vec<String> = Vec::new();
    let one: Real = crate::core::evalf::real_int(&crate::numbers::Int::ONE, prec);
    for (i, (ftn, red)) in TRANSFORMS.iter().enumerate() {
        for (c, cn) in &list {
            if *red && cn == "1" {
                continue;
            }
            let Some(t) = transform(i, &x, c) else {
                continue;
            };
            let t: Real = real_at(&t, prec);
            if real_abs(&t) > m2 || real_abs(&t) < tol {
                continue;
            }
            let mut vector: Vec<Real> = vec![t.clone()];
            vector.extend(list.iter().map(|a| a.0.clone()));
            let r = pslq_tol(&vector, prec, m, 100, Some(&tol));
            let mut s: Option<String> = None;
            match r {
                Some(r) if r.iter().map(|v| v.abs()).max().unwrap_or(0) <= m && r[0] != 0 => {
                    s = Some(pslqstring(&r, &list));
                }
                _ => {
                    let t2: Real = real_at(&(&t * &t), prec);
                    if let Some(q) = pslq_tol(&[one.clone(), t.clone(), t2], prec, m, 100, Some(&tol)) {
                        if q.len() == 3 && q[2] != 0 {
                            let (aa, bb, cc) = (q[0], q[1], q[2]);
                            if aa.abs().max(bb.abs()).max(cc.abs()) <= m {
                                s = Some(quadraticstring(&t, aa, bb, cc, prec));
                            }
                        }
                    }
                }
            }
            if let Some(s) = s {
                let formula: String = if cn == "1" && ftn.contains("/$c") {
                    ftn.replace("$y", &s).replace("/$c", "")
                } else {
                    ftn.replace("$y", &s).replace("$c", cn)
                };
                solutions.push(formula);
                if !full {
                    return solutions;
                }
            }
        }
    }
    // a direct multiplicative formula
    if x != one {
        let ilogs: [i64; 4] = [2, 3, 5, 7];
        let ln_of = |n: i64| crate::core::evalf::real_int(&crate::numbers::Int::from(n), prec).ln();
        let mut logs: Vec<(Real, String)> = Vec::new();
        for (a, s) in &list {
            if *a <= Real::ZERO {
                continue;
            }
            let la: Real = real_at(&a.clone().ln(), prec);
            let rational_power: bool = ilogs
                .iter()
                .any(|&i| findpoly_linear(&real_at(&(&la / &ln_of(i)), prec), prec));
            if !rational_power {
                logs.push((la, s.clone()));
            }
        }
        let mut all: Vec<(Real, String)> = ilogs
            .iter()
            .map(|&i| (real_at(&ln_of(i), prec), i.to_string()))
            .collect();
        all.extend(logs);
        let mut vector: Vec<Real> = vec![real_at(&x.clone().ln(), prec)];
        vector.extend(all.iter().map(|a| a.0.clone()));
        if let Some(r) = pslq_tol(&vector, prec, m, 100, Some(&tol)) {
            if r.iter().map(|v| v.abs()).max().unwrap_or(0) <= m && r[0] != 0 {
                if let Some(p) = prodstring(&r, &all) {
                    solutions.push(p);
                }
                if !full {
                    return solutions;
                }
            }
        }
    }
    if full {
        solutions.sort_by_key(|s| s.len());
        return solutions;
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::evalf::real_rat;
    use crate::numbers::Rat;

    fn log(n: u32, prec: usize) -> Real {
        real_rat(&Rat::from(crate::numbers::Int::from(n)), prec).ln()
    }

    #[test]
    fn relations_as_mpmath_finds_them() {
        let p: usize = 269;
        assert_eq!(
            pslq(&[log(2, p), log(3, p), log(6, p)], p, 10_000, 100_000),
            Some(vec![1, 1, -1])
        );
        let t: Real = real_rat(&Rat::from(crate::numbers::Int::from(3)), p).sqrt()
            + real_rat(
                &Rat::from_parts(crate::numbers::Int::ONE, dashu_int::UBig::from(7u8)),
                p,
            );
        let two_pi_t: Real = Real::pi(p) * real_rat(&Rat::from(crate::numbers::Int::from(2)), p) * &t;
        assert_eq!(
            pslq(&[log(12, p), log(2, p), log(3, p), two_pi_t], p, 10_000, 100_000),
            Some(vec![1, -2, -1, 0])
        );
    }

    #[test]
    fn durand_kerner() {
        use crate::numbers::Int;
        let roots = polyroots(&[Int::from(1), Int::from(0), Int::from(-2)], 100, 200).expect("converges");
        assert_eq!(roots.len(), 2);
    }
}
