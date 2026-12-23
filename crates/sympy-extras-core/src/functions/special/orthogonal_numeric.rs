//! The numerical values of the orthogonal polynomials and functions of any
//! degree (what the `numeric` methods of
//! `sympy_extras/functions/special/polynomials.py` and
//! `spherical_harmonics.py` compute with mpmath), by the hypergeometric
//! definitions of mpmath through [`super::hyper::hypercomb`], which takes the
//! limits where a gamma function or a lower parameter is at a pole.

// PORTED FROM MPMATH: mpmath/functions/orthogonal.py (hermite, gegenbauer, jacobi, laguerre, legendre, legenp,
// chebyt, chebyu, spherharm), mpmath/functions/expintegrals.py (betainc), mpmath 1.3
// Copyright (c) 2005-2021 Fredrik Johansson and mpmath contributors. BSD 3-clause license.
// Changes: strict typing; the options of mpmath (type 3, keyword arguments) not ported.

use super::gamma_numeric::gamma;
use super::hyper::{
    c_int, c_rat, complex_power, expj, hyper_value, hypercomb, hypercomb_or_zero, integer_value, is_zero_value,
    nint_distance, nonpositive_integer, pi_c, raise_to, term, HyperTerm,
};
use crate::core::basic::Function;
use crate::core::evalf::{complex, complex_real, complex_sqrt, parts, real_int, Complex, Real};
use crate::numbers::Int;

/// The precision of the parameters of a term.
fn precision_of(v: &Complex) -> usize {
    let (re, im) = parts(v);
    re.precision().max(im.precision()).max(64)
}

/// A precision above every working precision of `hypercomb` at `prec` bits,
/// for the arguments which are not perturbed.
fn largest_precision(prec: usize) -> usize {
    (1000.0 * (prec as f64).powf(0.25)) as usize + 5 * prec + 100
}

/// `(1 - x)/2`.
fn half_one_minus(x: &Complex) -> Complex {
    let wp: usize = precision_of(x);
    &(&c_int(1, wp) - x) / &c_int(2, wp)
}

/// The value of an orthogonal polynomial or function at the values of its
/// arguments; `None` where mpmath has none.
pub fn orthogonal_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    let wp: usize = prec + 20;
    let one: Complex = c_int(1, wp);
    let n: &Complex = &values[0];
    let mn: Complex = -n;
    match f {
        Function::ChebyshevT => hyper_value(
            &[mn, n.clone()],
            &[c_rat(1, 2, wp)],
            &half_one_minus(&raise_to(&values[1], wp.max(precision_of(&values[1])))),
            prec,
        ),
        Function::ChebyshevU => {
            let h: Complex = hyper_value(
                &[mn, n + &c_int(2, wp)],
                &[c_rat(3, 2, wp)],
                &half_one_minus(&raise_to(&values[1], wp.max(precision_of(&values[1])))),
                prec,
            )?;
            Some(&(n + &one) * &h)
        }
        Function::Legendre => legendre_value(n, &values[1], prec),
        Function::Gegenbauer => gegenbauer_value(n, &values[1], &values[2], prec),
        Function::Jacobi => {
            let value: Option<Complex> = jacobi_value(n, &values[1], &values[2], &values[3], prec);
            // the quotients of gamma functions at their poles: no value for the polynomial jacobi(7, -7, -12, -7) =
            // 5406720, which its sum gives, as the evaluated function does
            value.or_else(|| jacobi_sum_value(values, prec))
        }
        Function::Hermite => hermite_value(n, &values[1], prec),
        Function::HermiteProb => {
            // hermite_prob(n, x) = 2**(-n/2)*hermite(n, x/sqrt(2))
            let wp: usize = largest_precision(prec);
            let x: Complex = &raise_to(&values[1], wp) / &complex_sqrt(&c_int(2, wp), wp);
            let h: Complex = hermite_value(n, &x, prec)?;
            let scale: Complex = (&(&mn / &c_int(2, wp)) * &c_int(2, wp).ln()).exp();
            Some(raise_to(&(&scale * &h), prec))
        }
        Function::Laguerre => {
            let x: &Complex = &values[1];
            if let Some(degree) = integer_value(n).filter(|k| *k < 0) {
                // Kummer's relation, as in the evaluation (a pole of gamma over another)
                let value: Complex = hyper_value(&[c_int(degree + 1, wp)], std::slice::from_ref(&one), &-x, prec)?;
                return Some(&x.exp() * &value);
            }
            hyper_value(&[mn], std::slice::from_ref(&one), x, prec)
        }
        Function::AssocLaguerre if values[1].is_zero() => {
            orthogonal_value(Function::Laguerre, &[n.clone(), values[2].clone()], prec)
        }
        Function::AssocLaguerre => {
            let (a, z) = (&values[1], &values[2]);
            let h = |p: &[Complex]| -> Vec<HyperTerm> {
                let a: &Complex = &p[0];
                let one: Complex = c_int(1, precision_of(a));
                let n: Complex = raise_to(n, precision_of(a));
                vec![term(
                    vec![],
                    vec![],
                    vec![&(a + &n) + &one],
                    vec![a + &one, &n + &one],
                    vec![-&n],
                    vec![a + &one],
                    z.clone(),
                )]
            };
            hypercomb_or_zero(&h, std::slice::from_ref(a), prec)
        }
        Function::AssocLegendre => legenp_value(n, &values[1], &values[2], prec),
        _ => None,
    }
}

/// `legendre(n, x)` (mpmath's `legendre`): the bits lost near the zero of a
/// polynomial of odd degree at 0 are added.
fn legendre_value(n: &Complex, x: &Complex, prec: usize) -> Option<Complex> {
    let mut wp: usize = prec;
    if let Some(degree) = integer_value(n) {
        if (degree + i64::from(degree < 0)).rem_euclid(2) == 1 {
            if is_zero_value(x) {
                return Some(c_int(0, prec));
            }
            let size: f64 = super::hyper::log2_size(x);
            if size < -5.0 {
                wp += (-size) as usize + 1;
            }
        }
    }
    let one: Complex = c_int(1, wp + 20);
    let x: Complex = raise_to(x, (wp + 20).max(precision_of(x)));
    hyper_value(&[-n, n + &one], std::slice::from_ref(&one), &half_one_minus(&x), wp)
}

/// The Legendre function of the first kind on the cut, `assoc_legendre(n, m,
/// z)` (mpmath's `legenp` of type 2).
fn legenp_value(n: &Complex, m: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    if is_zero_value(m) {
        return legendre_value(n, z, prec);
    }
    let wp: usize = largest_precision(prec);
    let z: Complex = raise_to(z, wp);
    let (plus, minus): (Complex, Complex) = (&c_int(1, wp) + &z, &c_int(1, wp) - &z);
    let w: Complex = half_one_minus(&z);
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let (n, m) = (&p[0], &p[1]);
        let wp: usize = precision_of(m);
        let one: Complex = c_int(1, wp);
        let g: Complex = m / &c_int(2, wp);
        vec![term(
            vec![plus.clone(), minus.clone()],
            vec![g.clone(), -&g],
            vec![],
            vec![&one - m],
            vec![-n, n + &one],
            vec![&one - m],
            w.clone(),
        )]
    };
    hypercomb_or_zero(&h, &[n.clone(), m.clone()], prec)
}

/// `gegenbauer(n, a, x)`.
fn gegenbauer_value(n: &Complex, a: &Complex, x: &Complex, prec: usize) -> Option<Complex> {
    let c = |k: i64| -> Complex { c_int(k, prec + 20) };
    if let Some(degree) = integer_value(n).filter(|k| (0..=10_000).contains(k)) {
        // a polynomial, by its recurrence k*C(k) = 2*x*(k + a - 1)*C(k - 1) - (k + 2*a - 2)*C(k - 2): mpmath's product
        // of a binomial coefficient and a 2F1 is 0 for every degree where 2*a is a nonpositive integer
        let (mut before, mut value): (Complex, Complex) = (c(0), c(1));
        for k in 1..=degree {
            let first: Complex = &(&(&c(2) * x) * &(&(&c(k) + a) - &c(1))) * &value;
            let second: Complex = &(&(&c(k) + &(a + a)) - &c(2)) * &before;
            let next: Complex = &(&first - &second) / &c(k);
            before = value;
            value = next;
        }
        return Some(value);
    }
    if nonpositive_integer(a).is_some() {
        return Some(c_int(0, prec));
    }
    let w: Complex = half_one_minus(&raise_to(x, largest_precision(prec)));
    let of = |n: &Complex, a: &Complex, wp: usize| -> Vec<HyperTerm> {
        let one: Complex = c_int(1, wp);
        let a2: Complex = a + a;
        vec![term(
            vec![],
            vec![],
            vec![n + &a2],
            vec![n + &one, a2.clone()],
            vec![-n, n + &a2],
            vec![a + &c_rat(1, 2, wp)],
            w.clone(),
        )]
    };
    if nonpositive_integer(&(a + &c_rat(1, 2, precision_of(a)))).is_some() {
        if nonpositive_integer(&(n + &c_int(1, precision_of(n)))).is_some() {
            return None; // a function with two limits (mpmath: NotImplementedError)
        }
        let h = |p: &[Complex]| of(&raise_to(n, precision_of(&p[0])), &p[0], precision_of(&p[0]));
        return hypercomb(&h, std::slice::from_ref(a), prec);
    }
    let h = |p: &[Complex]| of(&p[0], &raise_to(a, precision_of(&p[0])), precision_of(&p[0]));
    hypercomb(&h, std::slice::from_ref(n), prec)
}

/// `jacobi(n, a, b, x)` (mpmath's `jacobi`), `None` where both `a` and `b` are
/// negative integers and the quotient of gamma functions has a pole.
fn jacobi_value(n: &Complex, a: &Complex, b: &Complex, x: &Complex, prec: usize) -> Option<Complex> {
    let big: usize = largest_precision(prec);
    let x: Complex = raise_to(x, big);
    if nonpositive_integer(a).is_none() {
        let w: Complex = half_one_minus(&x);
        let h = |p: &[Complex]| -> Vec<HyperTerm> {
            let n: &Complex = &p[0];
            let wp: usize = precision_of(n);
            let (one, a, b) = (c_int(1, wp), raise_to(a, wp), raise_to(b, wp));
            let top: Complex = &(&a + n) + &one;
            vec![term(
                vec![],
                vec![],
                vec![top.clone()],
                vec![n + &one, &a + &one],
                vec![-n, &top + &b],
                vec![&a + &one],
                w.clone(),
            )]
        };
        return hypercomb_or_zero(&h, std::slice::from_ref(n), prec);
    }
    if integer_value(b).is_none() {
        let w: Complex = &(&x + &c_int(1, big)) / &c_int(2, big);
        let h = |p: &[Complex]| -> Vec<HyperTerm> {
            let (n, a) = (&p[0], &p[1]);
            let wp: usize = precision_of(n);
            let (one, b) = (c_int(1, wp), raise_to(b, wp));
            vec![term(
                vec![],
                vec![],
                vec![-&b],
                vec![n + &one, &(-&b) - n],
                vec![-n, &(&(a + &b) + n) + &one],
                vec![&b + &one],
                w.clone(),
            )]
        };
        return hypercomb_or_zero(&h, &[n.clone(), a.clone()], prec);
    }
    // binomial(n + a, n)*2F1(-n, 1 + n + a + b; a + 1; (1 - x)/2)
    let wp: usize = prec + 20;
    let one: Complex = c_int(1, wp);
    let (top, first, second): (Complex, Complex, Complex) = (&(n + a) + &one, n + &one, a + &one);
    let denominator: Complex = &gamma(&first, wp)? * &gamma(&second, wp)?;
    let binomial: Complex = &gamma(&top, wp)? / &denominator;
    let h: Complex = hyper_value(&[-n, &top + b], &[second], &half_one_minus(&x), prec)?;
    Some(&binomial * &h)
}

/// The value of a Jacobi polynomial by the sum of `binomial(n + a, n -
/// k)*binomial(n + b, k)*((x - 1)/2)**k*((x + 1)/2)**(n - k)`, `None` for a
/// degree which is not a nonnegative integer.
fn jacobi_sum_value(values: &[Complex], prec: usize) -> Option<Complex> {
    let degree: i64 = integer_value(&values[0]).filter(|k| *k >= 0)?;
    let wp: usize = prec + 2 * usize::try_from(degree).ok()? + 40;
    let c = |k: i64| -> Complex { c_int(k, wp) };
    // the binomial coefficients binomial(top, k), k = 0, ..., degree
    let binomials = |top: &Complex| -> Vec<Complex> {
        let mut row: Vec<Complex> = vec![c(1)];
        for k in 1..=degree {
            let factor: Complex = &(top - &c(k - 1)) / &c(k);
            let next: Complex = &row[(k - 1) as usize] * &factor;
            row.push(next);
        }
        row
    };
    let powers = |base: &Complex| -> Vec<Complex> {
        let mut row: Vec<Complex> = vec![c(1)];
        for k in 1..=degree {
            let next: Complex = &row[(k - 1) as usize] * base;
            row.push(next);
        }
        row
    };
    let first: Vec<Complex> = binomials(&(&c(degree) + &values[1]));
    let second: Vec<Complex> = binomials(&(&c(degree) + &values[2]));
    let below: Vec<Complex> = powers(&(&(&values[3] - &c(1)) / &c(2)));
    let above: Vec<Complex> = powers(&(&(&values[3] + &c(1)) / &c(2)));
    let mut total: Complex = c(0);
    for k in 0..=(degree as usize) {
        let rest: usize = degree as usize - k;
        total = &total + &(&(&first[rest] * &second[k]) * &(&below[k] * &above[rest]));
    }
    Some(total)
}

/// The value of Hermite's function `hermite(n, z)` of any degree (mpmath's
/// `hermite`): the asymptotic function `2F0` for `re(z) > 0`, with a
/// reflection formula elsewhere.
fn hermite_value(n: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = largest_precision(prec);
    let n: Complex = raise_to(n, wp);
    let (one, two, half) = (c_int(1, wp), c_int(2, wp), c_rat(1, 2, wp));
    // -n/2, (1 - n)/2
    let first: Complex = -&(&n * &half);
    let second: Complex = &first + &half;
    if is_zero_value(z) {
        let h = |_: &[Complex]| -> Vec<HyperTerm> {
            vec![term(
                vec![two.clone(), pi_c(wp)],
                vec![n.clone(), half.clone()],
                vec![],
                vec![second.clone()],
                vec![],
                vec![],
                c_int(0, wp),
            )]
        };
        return hypercomb_or_zero(&h, &[], prec);
    }
    let z: Complex = raise_to(z, wp);
    let (re, im) = parts(&z);
    let polynomial: bool = nonpositive_integer(&-&n).is_some();
    let real: bool = is_real(&n) && is_real(&z);
    if re == Real::ZERO && !polynomial {
        // 2F0 is on its cut: the 1F1 form (http://functions.wolfram.com/HypergeometricFunctions/HermiteHGeneral/26/01/02/0001/)
        let square: Complex = &z * &z;
        let h = |_: &[Complex]| -> Vec<HyperTerm> {
            vec![
                term(
                    vec![two.clone(), pi_c(wp)],
                    vec![n.clone(), half.clone()],
                    vec![],
                    vec![second.clone()],
                    vec![first.clone()],
                    vec![half.clone()],
                    square.clone(),
                ),
                term(
                    vec![two.clone(), pi_c(wp), -&z],
                    vec![&n + &one, half.clone(), one.clone()],
                    vec![],
                    vec![first.clone()],
                    vec![second.clone()],
                    vec![c_rat(3, 2, wp)],
                    square.clone(),
                ),
            ]
        };
        return hypercomb_or_zero(&h, &[], prec);
    }
    let square: Complex = &z * &z;
    let reciprocal: Complex = -&(&one / &square);
    let direct: bool = polynomial || re > Real::ZERO || (re == Real::ZERO && im > Real::ZERO);
    let h = |_: &[Complex]| -> Vec<HyperTerm> {
        let argument: Complex = if direct { z.clone() } else { -&z };
        let mut terms: Vec<HyperTerm> = vec![term(
            vec![two.clone(), argument.clone()],
            vec![n.clone(), n.clone()],
            vec![],
            vec![],
            vec![first.clone(), second.clone()],
            vec![],
            reciprocal.clone(),
        )];
        if !direct {
            terms.push(term(
                vec![two.clone(), pi_c(wp), argument],
                vec![&n + &two, half.clone(), one.clone()],
                vec![],
                vec![first.clone()],
                vec![second.clone()],
                vec![c_rat(3, 2, wp)],
                square.clone(),
            ));
        }
        terms
    };
    let value: Complex = hypercomb_or_zero(&h, &[], prec)?;
    Some(if real {
        complex_real(parts(&value).0, prec)
    } else {
        value
    })
}

/// The value of a spherical harmonic whose degree is not a nonnegative
/// integer or whose order is not an integer (the general case of mpmath's
/// `spherharm`), `None` where it is infinite.
pub fn spherharm_value(
    degree: &Complex,
    order: &Complex,
    theta: &Complex,
    phi: &Complex,
    prec: usize,
) -> Option<Complex> {
    let big: usize = largest_precision(prec);
    // cos and sin of theta/2
    let i: Complex = complex(Real::ZERO.with_precision(big).value(), real_int(&Int::ONE, big));
    let wave: Complex = (&(&i * &raise_to(theta, big)) / &c_int(2, big)).exp();
    let back: Complex = &c_int(1, big) / &wave;
    let cosine: Complex = &(&wave + &back) / &c_int(2, big);
    let sine: Complex = &(&wave - &back) / &(&c_int(2, big) * &i);
    let (theta_real, phi) = (is_real(theta), raise_to(phi, big));
    let tidy = |v: Complex| -> Complex {
        if theta_real {
            complex_real(parts(&v).0, big)
        } else {
            v
        }
    };
    let (cos2, sin2): (Complex, Complex) = (tidy(&cosine * &cosine), tidy(&sine * &sine));
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let (l, m) = (&p[0], &p[1]);
        let wp: usize = precision_of(l);
        let one: Complex = c_int(1, wp);
        let (below, above): (Complex, Complex) = (&(l - m) + &one, &(l + m) + &one);
        let infinite = || {
            vec![term(
                vec![c_int(0, wp)],
                vec![c_int(-1, wp)],
                vec![],
                vec![],
                vec![],
                vec![],
                c_int(0, wp),
            )]
        };
        let on_a_pole = |v: &Complex| {
            let (n, distance) = nint_distance(v);
            n <= 0 && distance < 8.0 - prec as f64
        };
        // (at a pole: hypercomb perturbs the parameters and asks again)
        let at_rest: bool = *l == raise_to(degree, wp) && *m == raise_to(order, wp);
        if at_rest && [&below, &above, &(&one - m)].into_iter().any(on_a_pole) {
            return infinite();
        }
        let (Some(first), Some(second)) = (gamma(&below, wp), gamma(&above, wp)) else {
            return infinite();
        };
        let half: Complex = c_rat(1, 2, wp);
        let half_m: Complex = m / &c_int(2, wp);
        vec![term(
            vec![
                &half * &expj(&(m * &phi), wp),
                &(&(l + l) + &one) / &pi_c(wp),
                first,
                second,
                cos2.clone(),
                sin2.clone(),
            ],
            vec![
                one.clone(),
                half.clone(),
                half.clone(),
                -&half,
                half_m.clone(),
                -&half_m,
            ],
            vec![],
            vec![&one - m],
            vec![-l, l + &one],
            vec![&one - m],
            sin2.clone(),
        )]
    };
    hypercomb(&h, &[degree.clone(), order.clone()], prec)
}

fn is_real(v: &Complex) -> bool {
    parts(v).1 == Real::ZERO
}

/// The incomplete beta function from `x1` to `x2`, over `beta(a, b)` when
/// `regularized` (mpmath's `betainc`).
pub fn betainc_value(values: &[Complex], regularized: bool, prec: usize) -> Option<Complex> {
    let (a, b, x1, x2) = (&values[0], &values[1], &values[2], &values[3]);
    if x1 == x2 {
        return Some(c_int(0, prec));
    }
    let beta = |a: &Complex, wp: usize| -> Option<Complex> {
        crate::functions::combinatorial::factorials::gamma_product(&[a.clone(), b.clone()], &[a + b], wp)
    };
    // x**a*2F1(a, 1 - b; a + 1; x)
    let part = |a: &Complex, x: &Complex, wp: usize| -> Option<Complex> {
        let one: Complex = c_int(1, wp);
        let series: Complex = hyper_value(&[a.clone(), &one - b], &[a + &one], x, wp)?;
        Some(&complex_power(&raise_to(x, wp.max(precision_of(x))), a, wp)? * &series)
    };
    let mut wp: usize = prec + 10;
    let mut a: Complex = a.clone();
    let mut value: Complex = if is_zero_value(x1) {
        if *x2 == c_int(1, prec) {
            let whole: Complex = beta(&a, prec)?;
            if !regularized {
                return Some(whole);
            }
            return if is_zero_value(&whole) {
                None
            } else {
                Some(c_int(1, prec))
            };
        }
        // (0**a: infinite for re(a) <= 0, where the first of the two parts is)
        part(&a, x2, wp)?
    } else {
        let (n, distance) = nint_distance(&a);
        if n <= 0 {
            if distance < 8.0 - prec as f64 {
                // a pole of the two parts, which cancels: the limit
                wp = 2 * wp + 20;
                let shift: Complex =
                    complex_real(real_int(&Int::ONE, wp) / real_int(&(Int::ONE << (prec + 10)), wp), wp);
                a = &raise_to(&a, wp) + &shift;
            } else if distance < -4.0 {
                wp += (-distance) as usize;
            }
        }
        // the bits which cancel in the difference
        let mut tries: usize = 0;
        loop {
            let (second, first): (Complex, Complex) = (part(&a, x2, wp)?, part(&a, x1, wp)?);
            let difference: Complex = &second - &first;
            let size: f64 = super::hyper::log2_size(&second).max(super::hyper::log2_size(&first));
            let lost: f64 = size - super::hyper::log2_size(&difference);
            tries += 1;
            if n > 0 && distance > -4.0 && lost.is_finite() && lost > 10.0 && tries < 4 {
                wp += lost as usize + 10;
                continue;
            }
            break difference;
        }
    };
    value = &value / &a;
    if regularized {
        if nonpositive_integer(b).is_some() && nonpositive_integer(&(&a + b)).is_none() {
            // the beta function is infinite
            return Some(c_int(0, prec));
        }
        let whole: Complex = beta(&a, wp)?;
        if is_zero_value(&whole) {
            return None;
        }
        value = &value / &whole;
    }
    Some(raise_to(&value, prec))
}
