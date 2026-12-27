//! The numerical values of the Struve, Anger, Weber, Lommel, Kelvin, Whittaker
//! and parabolic cylinder functions (what the `numeric` methods of
//! `struve.py`, `lommel.py`, `kelvin.py`, `whittaker.py` and
//! `parabolic_cylinder.py` compute with mpmath), by the hypergeometric
//! definitions of mpmath through [`super::hyper::hypercomb`], which takes the
//! limits where a gamma function or a lower parameter is at a pole.

// PORTED FROM MPMATH: mpmath/functions/bessel.py (struveh, struvel, _anger, lommels1, lommels2, ber, bei, ker,
// kei, whitm, whitw), mpmath/functions/hypergeometric.py (hyperu), mpmath/functions/orthogonal.py
// (_hermite_param, pcfd, pcfv), mpmath 1.3
// Copyright (c) 2005-2021 Fredrik Johansson and mpmath contributors. BSD 3-clause license.
// Changes: strict typing; the keyword arguments not ported.

use super::hyper::{
    c_int, c_rat, complex_power, expj, forced_series, hyper_value, hypercomb, integer_value, is_zero_value,
    nonpositive_integer, pi_c, raise_to, term, HyperTerm,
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

fn is_real(v: &Complex) -> bool {
    parts(v).1 == Real::ZERO
}

/// `(cos(pi*u), sin(pi*u))`, exact where one of them is zero (mpmath's
/// `cospi_sinpi`).
fn cospi_sinpi(u: &Complex) -> (Complex, Complex) {
    let wp: usize = precision_of(u);
    let two: Complex = c_int(2, wp);
    if let Some(n) = integer_value(&(u * &two)) {
        let (c, s) = match n.rem_euclid(4) {
            0 => (1, 0),
            1 => (0, 1),
            2 => (-1, 0),
            _ => (0, -1),
        };
        return (c_int(c, wp), c_int(s, wp));
    }
    let wave: Complex = expj(&(&pi_c(wp + 10) * u), wp + 10);
    let back: Complex = &c_int(1, wp + 10) / &wave;
    let i: Complex = complex(Real::ZERO.with_precision(wp).value(), real_int(&Int::ONE, wp));
    let (c, s) = (&(&wave + &back) / &two, &(&wave - &back) / &(&two * &i));
    if is_real(u) {
        return (complex_real(parts(&c).0, wp), complex_real(parts(&s).0, wp));
    }
    (c, s)
}

/// The value of the function `f` at the values of its arguments; `None`
/// where mpmath raises or gives an infinite value (`mp_value`).
pub(crate) fn order_argument_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    let value: Complex = match f {
        Function::StruveH => struve(&values[0], &values[1], false, prec),
        Function::StruveL => struve(&values[0], &values[1], true, prec),
        Function::AngerJ => anger(&values[0], &values[1], false, prec),
        Function::WeberE => anger(&values[0], &values[1], true, prec),
        Function::LommelS1 => lommels1(&values[0], &values[1], &values[2], prec),
        Function::LommelS2 => lommels2(&values[0], &values[1], &values[2], prec),
        Function::KelvinBer => kelvin_first(&values[0], &values[1], false, prec),
        Function::KelvinBei => kelvin_first(&values[0], &values[1], true, prec),
        Function::KelvinKer => kelvin_second(&values[0], &values[1], false, prec),
        Function::KelvinKei => kelvin_second(&values[0], &values[1], true, prec),
        Function::WhittakerM => whittaker(&values[0], &values[1], &values[2], false, prec),
        Function::WhittakerW => whittaker(&values[0], &values[1], &values[2], true, prec),
        Function::ParabolicCylinderD => pcfd(&values[0], &values[1], prec),
        Function::ParabolicCylinderV => pcfv(&values[0], &values[1], prec),
        _ => None,
    }?;
    let (re, im) = parts(&value);
    if re.repr().is_infinite() || im.repr().is_infinite() {
        return None;
    }
    if is_real_valued(f, values) {
        // (mpmath computes with real numbers)
        return Some(complex_real(re, prec));
    }
    Some(value)
}

/// Whether the function is real at these arguments: real parameters and a
/// positive argument, or a real one of an entire function or of an integer
/// power times one.
fn is_real_valued(f: Function, values: &[Complex]) -> bool {
    if !values.iter().all(is_real) {
        return false;
    }
    let z: Real = parts(&values[values.len() - 1]).0;
    if z > Real::ZERO {
        return true;
    }
    let integral = |v: &Complex| parts(v).0.clone() == parts(v).0.floor();
    match f {
        Function::StruveH | Function::StruveL | Function::KelvinBer | Function::KelvinBei | Function::LommelS1 => {
            integral(&values[0])
        }
        Function::WhittakerM => integral(&(&values[1] + &c_rat(1, 2, precision_of(&values[1])))),
        Function::AngerJ | Function::WeberE | Function::ParabolicCylinderD | Function::ParabolicCylinderV => true,
        _ => false,
    }
}

/// `struveh(n, z)`, `struvel(n, z)`: http://functions.wolfram.com/Bessel-TypeFunctions/StruveH/26/01/02/,
/// StruveL/26/01/02/.
fn struve(n: &Complex, z: &Complex, modified: bool, prec: usize) -> Option<Complex> {
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let n: &Complex = &p[0];
        let wp: usize = precision_of(n);
        let half_z: Complex = &raise_to(z, wp) / &c_int(2, wp);
        let square: Complex = &half_z * &half_z;
        let root_pi: Complex = complex_sqrt(&pi_c(wp), wp);
        let upper: Complex = n + &c_rat(3, 2, wp);
        vec![term(
            vec![half_z, &root_pi / &c_int(2, wp)],
            vec![n + &c_int(1, wp), c_int(-1, wp)],
            vec![],
            vec![upper.clone()],
            vec![c_int(1, wp)],
            vec![c_rat(3, 2, wp), upper],
            if modified { square } else { -&square },
        )]
    };
    hypercomb(&h, std::slice::from_ref(n), prec)
}

/// `angerj(v, z)`, `webere(v, z)` (`_anger`).
fn anger(v: &Complex, z: &Complex, weber: bool, prec: usize) -> Option<Complex> {
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let v: &Complex = &p[0];
        let wp: usize = precision_of(v);
        let one: Complex = c_int(1, wp);
        let u: Complex = v / &c_int(2, wp);
        let m: Complex = c_rat(3, 2, wp);
        let (a1, a2, b1, b2) = (&m - &u, &m + &u, &one - &u, &one + &u);
        let (c, s) = cospi_sinpi(&u);
        let half_z: Complex = &raise_to(z, wp) / &c_int(2, wp);
        let w: Complex = -&(&half_z * &half_z);
        let (first, second) = if weber { (-&c, s) } else { (s, c) };
        vec![
            term(
                vec![half_z, first],
                vec![one.clone(), one.clone()],
                vec![],
                vec![a1.clone(), a2.clone()],
                vec![one.clone()],
                vec![a1, a2],
                w.clone(),
            ),
            term(
                vec![second],
                vec![one.clone()],
                vec![],
                vec![b1.clone(), b2.clone()],
                vec![one],
                vec![b1, b2],
                w,
            ),
        ]
    };
    hypercomb(&h, std::slice::from_ref(v), prec)
}

/// `-z**2/4` at the precision `wp`.
fn minus_quarter_square(z: &Complex, wp: usize) -> Complex {
    let half_z: Complex = &raise_to(z, wp) / &c_int(2, wp);
    -&(&half_z * &half_z)
}

/// The term `[u - v + 1, u + v + 1, z]**[-1, -1, u + 1]*1F2(1; (u - v + 3)/2,
/// (u + v + 3)/2; w)` of the Lommel functions.
fn lommel_first(u: &Complex, v: &Complex, z: &Complex, w: &Complex, wp: usize) -> HyperTerm {
    let (one, two, three) = (c_int(1, wp), c_int(2, wp), c_int(3, wp));
    let (difference, sum) = (u - v, u + v);
    term(
        vec![&difference + &one, &sum + &one, raise_to(z, wp)],
        vec![-&one, -&one, u + &one],
        vec![],
        vec![],
        vec![one],
        vec![&(&difference + &three) / &two, &(&sum + &three) / &two],
        w.clone(),
    )
}

/// `lommels1(u, v, z)`.
fn lommels1(u: &Complex, v: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let wp: usize = precision_of(&p[0]);
        vec![lommel_first(&p[0], &p[1], z, &minus_quarter_square(z, wp), wp)]
    };
    hypercomb(&h, &[u.clone(), v.clone()], prec)
}

/// `lommels2(u, v, z)`.
fn lommels2(u: &Complex, v: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let (u, v) = (&p[0], &p[1]);
        let wp: usize = precision_of(u);
        let (one, two) = (c_int(1, wp), c_int(2, wp));
        let w: Complex = minus_quarter_square(z, wp);
        let zz: Complex = raise_to(z, wp);
        let half = |e: Complex| -> Complex { &e / &two };
        let bessel = |v: &Complex| -> HyperTerm {
            // [2, z], [u+v-1, -v], [v, (u+v+1)/2], [(v-u+1)/2], [], [1-v], w
            let sum: Complex = u + v;
            term(
                vec![two.clone(), zz.clone()],
                vec![&sum - &one, -v],
                vec![v.clone(), half(&sum + &one)],
                vec![half(&(v - u) + &one)],
                vec![],
                vec![&one - v],
                w.clone(),
            )
        };
        vec![lommel_first(u, v, z, &w, wp), bessel(v), bessel(&-v)]
    };
    hypercomb(&h, &[u.clone(), v.clone()], prec)
}

/// `-(z/4)**4` at the precision `wp`.
fn kelvin_argument(z: &Complex, wp: usize) -> Complex {
    let quarter: Complex = &raise_to(z, wp) / &c_int(4, wp);
    let square: Complex = &quarter * &quarter;
    -&(&square * &square)
}

/// `ber(n, z)`, `bei(n, z)`:
/// http://functions.wolfram.com/Bessel-TypeFunctions/KelvinBer2/26/01/02/0001/, KelvinBei2/26/01/02/0001/.
fn kelvin_first(n: &Complex, z: &Complex, imaginary: bool, prec: usize) -> Option<Complex> {
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let n: &Complex = &p[0];
        let wp: usize = precision_of(n);
        let (one, two, half) = (c_int(1, wp), c_int(2, wp), c_rat(1, 2, wp));
        let r: Complex = kelvin_argument(z, wp);
        let half_z: Complex = &raise_to(z, wp) / &two;
        let half_n: Complex = n / &two;
        let (cos, sin) = cospi_sinpi(&(n * &c_rat(3, 4, wp)));
        // the coefficients of the two series: cos, -sin for ber, sin, cos for bei
        let (even, odd) = if imaginary { (sin, cos) } else { (cos, -&sin) };
        vec![
            term(
                vec![even, half_z.clone()],
                vec![one.clone(), n.clone()],
                vec![],
                vec![n + &one],
                vec![],
                vec![half.clone(), &half_n + &half, &half_n + &one],
                r.clone(),
            ),
            term(
                vec![odd, half_z],
                vec![one.clone(), n + &two],
                vec![],
                vec![n + &two],
                vec![],
                vec![c_rat(3, 2, wp), &half_n + &c_rat(3, 2, wp), &half_n + &one],
                r,
            ),
        ]
    };
    hypercomb(&h, std::slice::from_ref(n), prec)
}

/// `ker(n, z)`, `kei(n, z)`:
/// http://functions.wolfram.com/Bessel-TypeFunctions/KelvinKer2/26/01/02/0001/, KelvinKei2/26/01/02/0001/.
fn kelvin_second(n: &Complex, z: &Complex, imaginary: bool, prec: usize) -> Option<Complex> {
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let n: &Complex = &p[0];
        let wp: usize = precision_of(n);
        let (one, two, half) = (c_int(1, wp), c_int(2, wp), c_rat(1, 2, wp));
        let r: Complex = kelvin_argument(z, wp);
        let zz: Complex = raise_to(z, wp);
        let (cos1, sin1) = cospi_sinpi(&(n * &c_rat(1, 4, wp)));
        let (cos3, sin3) = cospi_sinpi(&(n * &c_rat(3, 4, wp)));
        // factor*2**(e - 3)*z**(-e)*gamma(e)*0F3(; 1/2, (1 - e)/2, 1 - e/2; r)
        let even = |factor: Complex, e: &Complex| -> HyperTerm {
            let half_e: Complex = e / &two;
            term(
                vec![two.clone(), zz.clone(), factor],
                vec![e - &c_int(3, wp), -e, one.clone()],
                vec![e.clone()],
                vec![],
                vec![],
                vec![half.clone(), &half - &half_e, &one - &half_e],
                r.clone(),
            )
        };
        // factor*2**(e - 3)*z**(2 - e)*gamma(e - 1)*0F3(; 3/2, (3 - e)/2, 1 - e/2; r)
        let odd = |factor: Complex, e: &Complex| -> HyperTerm {
            let half_e: Complex = e / &two;
            term(
                vec![two.clone(), zz.clone(), factor],
                vec![e - &c_int(3, wp), &two - e, one.clone()],
                vec![e - &one],
                vec![],
                vec![],
                vec![c_rat(3, 2, wp), &c_rat(3, 2, wp) - &half_e, &one - &half_e],
                r.clone(),
            )
        };
        let four: Complex = c_int(4, wp);
        let minus_n: Complex = -n;
        if imaginary {
            // (2**(n - 1) = 4*2**(n - 3))
            vec![
                odd(-&cos3, n),
                even(-&(&four * &sin3), n),
                even(-&(&four * &sin1), &minus_n),
                odd(-&cos1, &minus_n),
            ]
        } else {
            vec![
                even(&four * &cos1, &minus_n),
                odd(-&sin1, &minus_n),
                even(&four * &cos3, n),
                odd(-&sin3, n),
            ]
        }
    };
    hypercomb(&h, std::slice::from_ref(n), prec)
}

/// Kummer's function `U(a, b, z)` for `z != 0` (mpmath's `hyperu`): the
/// asymptotic series when its terms get below the precision, else two `1F1`.
fn hyperu(a: &Complex, b: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = prec + 10;
    let one: Complex = c_int(1, wp);
    let (aa, zz) = (raise_to(a, wp), raise_to(z, wp));
    let bb: Complex = &(&one + &aa) - &raise_to(b, wp);
    let reciprocal: Complex = -&(&one / &zz);
    if let Some(v) = forced_series(&[aa.clone(), bb], &[], &reciprocal, wp, wp) {
        return Some(&v / &complex_power(&zz, &aa, wp)?);
    }
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let (a, b) = (&p[0], &p[1]);
        let wp: usize = precision_of(a);
        let (one, two) = (c_int(1, wp), c_int(2, wp));
        let w: Complex = cospi_sinpi(b).1;
        let zz: Complex = raise_to(z, wp);
        let shifted: Complex = &(a - b) + &one;
        vec![
            term(
                vec![pi_c(wp), w.clone()],
                vec![one.clone(), -&one],
                vec![],
                vec![shifted.clone(), b.clone()],
                vec![a.clone()],
                vec![b.clone()],
                zz.clone(),
            ),
            term(
                vec![-&pi_c(wp), w, zz.clone()],
                vec![one.clone(), -&one, &one - b],
                vec![],
                vec![a.clone(), &two - b],
                vec![shifted],
                vec![&two - b],
                zz,
            ),
        ]
    };
    hypercomb(&h, &[a.clone(), b.clone()], prec)
}

/// `whitm(k, m, z)`, `whitw(k, m, z)`.
fn whittaker(k: &Complex, m: &Complex, z: &Complex, second: bool, prec: usize) -> Option<Complex> {
    // (defun_wrapped: ten guard bits)
    let wp: usize = prec + 10;
    let half: Complex = c_rat(1, 2, wp);
    let (k, m, z) = (raise_to(k, wp), raise_to(m, wp), raise_to(z, wp));
    if is_zero_value(&z) {
        // 0**(1/2 + m), infinite or undefined otherwise
        let re: Real = parts(&m).0;
        let size: Real = if second && re < Real::ZERO { -re } else { re };
        let vanishes: bool = if second {
            size < parts(&half).0
        } else {
            size > -parts(&half).0
        };
        return vanishes.then(|| c_int(0, prec));
    }
    let y: Complex = &half + &m;
    let b: Complex = &c_int(1, wp) + &(&c_int(2, wp) * &m);
    let kummer: Complex = if second {
        hyperu(&(&y - &k), &b, &z, wp)?
    } else {
        if nonpositive_integer(&b).is_some() {
            return None;
        }
        hyper_value(&[&y - &k], &[b], &z, wp)?
    };
    let front: Complex = (-&(&half * &z)).exp();
    let (fr, fi) = parts(&front);
    if fr.repr().is_infinite() || fi.repr().is_infinite() {
        return None;
    }
    Some(raise_to(&(&(&front * &complex_power(&z, &y, wp)?) * &kummer), prec))
}

/// The hypergeometric terms of `pcfd(n, z)` at the precision `wp`
/// (`_hermite_param` with `parabolic_cylinder`): `2F0` for `re(z) > 0`
/// (http://functions.wolfram.com/HypergeometricFunctions/HermiteHGeneral/06/02/0009/),
/// with a reflection formula elsewhere (HermiteHGeneral/16/01/01/0006/).
fn hermite_terms(n: &Complex, z: &Complex, wp: usize) -> Vec<HyperTerm> {
    let (one, two, half) = (c_int(1, wp), c_int(2, wp), c_rat(1, 2, wp));
    let n: Complex = raise_to(n, wp);
    let z: Complex = raise_to(z, wp);
    // q*n, q*(n - 1) for q = -1/2
    let first: Complex = -&(&n * &half);
    let second: Complex = &first + &half;
    if is_zero_value(&z) {
        return vec![term(
            vec![two, pi_c(wp)],
            vec![&n + &first, half],
            vec![],
            vec![second],
            vec![],
            vec![],
            c_int(0, wp),
        )];
    }
    let (re, im) = parts(&z);
    let direct: bool = nonpositive_integer(&-&n).is_some() || re > Real::ZERO || (re == Real::ZERO && im > Real::ZERO);
    let square: Complex = &z * &z;
    let front: Complex = (-&(&square / &c_int(4, wp))).exp();
    let w: Complex = &z * &complex_sqrt(&half, wp);
    let w2: Complex = &square / &two;
    let reciprocal: Complex = -&(&one / &w2);
    let argument: Complex = if direct { w } else { -&w };
    let mut terms: Vec<HyperTerm> = vec![term(
        vec![two.clone(), argument.clone(), front.clone()],
        vec![&n + &first, n.clone(), one.clone()],
        vec![],
        vec![],
        vec![first.clone(), second.clone()],
        vec![],
        reciprocal,
    )];
    if !direct {
        terms.push(term(
            vec![two.clone(), pi_c(wp), argument, front],
            vec![&(&n + &two) + &first, half, one.clone(), one],
            vec![],
            vec![first],
            vec![second],
            vec![c_rat(3, 2, wp)],
            w2,
        ));
    }
    terms
}

/// `pcfd(n, z)`.
fn pcfd(n: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let wp: usize = largest_precision(prec);
    let h = |_: &[Complex]| -> Vec<HyperTerm> { hermite_terms(n, z, wp) };
    hypercomb(&h, &[], prec)
}

/// `pcfv(a, z)`.
fn pcfv(a: &Complex, z: &Complex, prec: usize) -> Option<Complex> {
    let twice: Complex = &c_int(2, precision_of(a)) * a;
    if integer_value(&twice).is_some_and(|n| n % 2 != 0) {
        // faster for half-integers (not the integers: the formula has another sign there)
        let wp: usize = largest_precision(prec);
        let (one, half, quarter) = (c_int(1, wp), c_rat(1, 2, wp), c_rat(1, 4, wp));
        let i: Complex = complex(Real::ZERO.with_precision(wp).value(), real_int(&Int::ONE, wp));
        let (n, zz) = (raise_to(a, wp), raise_to(z, wp));
        let h = |_: &[Complex]| -> Vec<HyperTerm> {
            let turned: Complex = -&(&zz * &i);
            let mut first: Vec<HyperTerm> = hermite_terms(&-&(&n + &half), &zz, wp);
            for t in first.iter_mut() {
                t.bases.push(i.clone());
                t.exponents.push(one.clone());
                t.gamma_denominator.push(&half - &n);
            }
            let (c, s) = cospi_sinpi(&(&(&half * &n) - &quarter));
            let root: Complex = complex_sqrt(&(&c_int(2, wp) / &pi_c(wp)), wp);
            let u: Complex = &(&c + &(&i * &s)) * &root;
            let mut second: Vec<HyperTerm> = hermite_terms(&(&n - &half), &turned, wp);
            for t in second.iter_mut() {
                t.bases.push(u.clone());
                t.exponents.push(one.clone());
            }
            first.append(&mut second);
            first
        };
        return hypercomb(&h, &[], prec);
    }
    let h = |p: &[Complex]| -> Vec<HyperTerm> {
        let n: &Complex = &p[0];
        let wp: usize = precision_of(n);
        let (one, half, quarter) = (c_int(1, wp), c_rat(1, 2, wp), c_rat(1, 4, wp));
        let zz: Complex = raise_to(z, wp);
        let square: Complex = &zz * &zz;
        let u: Complex = &square / &c_int(2, wp);
        let front: Complex = (-&(&square / &c_int(4, wp))).exp();
        let half_n: Complex = n * &half;
        let sum: Complex = &half_n + &quarter;
        let (c, s) = cospi_sinpi(&sum);
        let pole: Complex = &half - n;
        vec![
            term(
                vec![pi_c(wp), c_rat(1, 2, wp), front.clone(), s],
                vec![-&half, sum.clone(), one.clone(), one.clone()],
                vec![&quarter - &half_n],
                vec![pole.clone()],
                vec![sum.clone()],
                vec![half.clone()],
                u.clone(),
            ),
            term(
                vec![pi_c(wp), c_rat(1, 2, wp), front, zz, c],
                vec![-&half, &half_n - &quarter, one.clone(), one.clone(), one.clone()],
                vec![&(&one - &quarter) - &half_n],
                vec![pole],
                vec![&(&half_n + &one) - &quarter],
                vec![c_rat(3, 2, wp)],
                u,
            ),
        ]
    };
    hypercomb(&h, std::slice::from_ref(a), prec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn value(f: Function, arguments: &[(i64, i64)]) -> String {
        let prec: usize = 80;
        let values: Vec<Complex> = arguments
            .iter()
            .map(|(p, q)| complex_real(crate::core::evalf::real_rat(&rat(*p, *q), 120), 120))
            .collect();
        let v: Complex = order_argument_value(f, &values, prec).expect("a value");
        assert!(is_real(&v));
        format!("{:.15e}", parts(&v).0.to_f64().value())
    }

    /// (the values are mpmath 1.3's)
    #[test]
    fn values_against_mpmath() {
        for (f, arguments, expected) in CASES {
            assert_eq!(value(*f, arguments), *expected, "{:?} {:?}", f, arguments);
        }
    }

    type Case = (Function, &'static [(i64, i64)], &'static str);

    const CASES: &[Case] = &[
        (Function::StruveH, &[(1, 3), (5, 2)], "8.779734468758550e-1"),
        (Function::StruveH, &[(-2, 1), (5, 2)], "-2.940822813591758e-1"),
        (Function::StruveH, &[(1, 1), (-3, 1)], "1.020109569186450e0"),
        (Function::StruveH, &[(1, 3), (60, 1)], "1.384628854248253e-1"),
        (Function::StruveL, &[(1, 3), (5, 2)], "2.760794412532375e0"),
        (Function::AngerJ, &[(1, 3), (5, 2)], "2.888783322110207e-1"),
        (Function::AngerJ, &[(5, 2), (-5, 2)], "2.035458534201005e-1"),
        (Function::WeberE, &[(2, 1), (5, 2)], "3.943437241214327e-2"),
        (Function::WeberE, &[(1, 3), (-7, 1)], "1.958948095613691e-1"),
        (Function::WeberE, &[(3, 1), (20, 1)], "-1.545066121460946e-1"),
        (Function::LommelS1, &[(1, 3), (1, 5), (5, 2)], "1.066510112035142e0"),
        (Function::LommelS2, &[(1, 3), (1, 5), (5, 2)], "5.212392042428627e-1"),
        (Function::LommelS2, &[(1, 1), (0, 1), (5, 2)], "1.000000000000000e0"),
        (Function::LommelS2, &[(2, 1), (1, 1), (5, 2)], "2.500000000000000e0"),
        (Function::KelvinBer, &[(0, 1), (3, 1)], "-2.213802495986939e-1"),
        (Function::KelvinBer, &[(1, 3), (3, 1)], "-1.175119978191684e0"),
        (Function::KelvinBei, &[(2, 1), (-3, 1)], "-8.910223637797733e-1"),
        (Function::KelvinBei, &[(-3, 2), (3, 1)], "-5.283871054053738e-1"),
        (Function::KelvinKer, &[(0, 1), (3, 1)], "-6.702923330379870e-2"),
        (Function::KelvinKer, &[(2, 1), (3, 1)], "1.283912669573346e-1"),
        (Function::KelvinKer, &[(1, 3), (12, 1)], "-7.437509179744284e-5"),
        (Function::KelvinKei, &[(0, 1), (3, 1)], "-5.112188404598678e-2"),
        (Function::KelvinKei, &[(1, 3), (3, 1)], "-9.990934835099460e-3"),
        (Function::WhittakerM, &[(1, 3), (1, 5), (5, 2)], "1.413951792649293e0"),
        (Function::WhittakerM, &[(1, 3), (1, 2), (-5, 2)], "-4.613578270098905e0"),
        (Function::WhittakerW, &[(1, 3), (1, 5), (5, 2)], "3.904150501267982e-1"),
        (Function::WhittakerW, &[(1, 3), (1, 2), (5, 2)], "4.182326545771061e-1"),
        (
            Function::WhittakerW,
            &[(1, 3), (1, 5), (100, 1)],
            "8.953550828853346e-22",
        ),
        (Function::ParabolicCylinderD, &[(1, 3), (5, 2)], "2.888940419302295e-1"),
        (Function::ParabolicCylinderD, &[(1, 3), (-5, 2)], "-1.060098068343890e0"),
        (Function::ParabolicCylinderD, &[(-1, 1), (0, 1)], "1.253314137315500e0"),
        (Function::ParabolicCylinderD, &[(-2, 1), (-1, 1)], "3.486731456806089e0"),
        (Function::ParabolicCylinderV, &[(1, 3), (5, 2)], "3.340459394112618e0"),
        (Function::ParabolicCylinderV, &[(1, 2), (5, 2)], "3.806494349601877e0"),
        (Function::ParabolicCylinderV, &[(5, 2), (1, 1)], "2.049008111307229e0"),
        (Function::ParabolicCylinderV, &[(2, 1), (-3, 1)], "1.998265518366115e-3"),
    ];
}
