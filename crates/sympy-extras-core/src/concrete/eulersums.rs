//! Port of `sympy_extras/concrete/eulersums.py`: series of polygamma
//! functions and harmonic numbers summed through the Euler sums `S(p, q) =
//! Sum(harmonic(n, p)/n**q, (n, 1, oo))` in zeta values (Euler's formula
//! for `p = 1`, the symmetry for `p = q`, Flajolet–Salvy for an odd weight,
//! the known sums of weight six), and the integral representation of
//! `Sum(polygamma(0, n)/n**s)` for a symbolic `s`.
//!
//! **Series with rational weights** ([`harmonic_series`], the method of
//! `Sum.doit`). A summand which is a polynomial of degree at most two in
//! harmonic numbers and polygamma functions of `k + a` (integer `a`), times
//! a rational function of `k` whose poles are integers, times a weight `1`,
//! `(-1)**k`, `w**k` or `w**k/k!`, is written as `sum_X X_k R_X(k)` over the
//! monomials `X_k = 1, H_k^(p), H_k**2` (the shifts `H_{k+a} = H_k +
//! sum_{j=1}^{a} (k + j)**(-p)` go into the rational parts). Each `R_X` is
//! split into partial fractions `c/(k + a)**m`, and the substitution `n = k
//! + a` gives a known series less finitely many terms, less a sum of a
//! rational function. With the weight `1`:
//!
//! * `X = H_k` needs `R = O(k**(-2))`; its simple poles have residues adding
//!   up to 0, and their terms are summed together (`sum_n H_n/n` cancels);
//!   the poles of higher order give Euler's `S(1, m)`;
//! * for `p >= 2` the harmonic number is written through its tail `T_k^(p) =
//!   zeta(p) - H_k^(p)`, whose series `sum_n T_n^(p) n**(-m) = S(m, p) -
//!   zeta(m + p)` converge for every `m >= 1`, and whose polynomial weights
//!   are summed by exchanging the sums (Faulhaber's formula);
//! * `X = H_k**2` gives the quadratic sums `sum_n H_n**2 n**(-q) = 2 zeta(q,
//!   1, 1) + 2 S(1, q + 1) - 2 zeta(q + 2) + S(2, q)`, with `zeta(q, 1, 1)`
//!   from the generating function of the multiple zeta values `zeta(m + 2,
//!   {1}^n)` (Drinfeld's formula \[BBB\]).
//!
//! The alternating sums use the values `A(p, q) = sum_n (-1)**(n+1) H_n^(p)
//! n**(-q)` known in closed form (\[Sita\], \[BBG\]). The geometric weights
//! use the generating functions `sum_k H_k^(p) w**k = Li_p(w)/(1 - w)`,
//! `sum_k H_k**2 w**k = (log(1 - w)**2 + Li_2(w))/(1 - w)` (and their
//! derivatives `(w d/dw)**r` for the polynomial weights) and `sum_k H_k
//! w**k/k = Li_2(w) + log(1 - w)**2/2`, on `|w| < 1` (a `Piecewise` with the
//! condition for a symbolic `w`, nothing for a number `|w| >= 1`); the
//! exponential weight `sum_k H_k w**k/k! = exp(w)*(gamma + log(w) +
//! E_1(w))` follows from `H_k = sum_{j=1}^{k} (-1)**(j+1) binomial(k, j)/j`
//! (with a case at `w = 0`, where the sum is 0 and the closed form
//! undefined). The parts without harmonic numbers whose poles are not all
//! integers, and those with the weight `w**k/k!`, are summed by the
//! summation of the core. A summand outside these forms, a part which
//! diverges on its own, or a value missing from the tables gives `None`.
//!
//! References
//! ==========
//!
//! 1. \[BBB\] J. M. Borwein, D. M. Bradley, D. J. Broadhurst, *Evaluations of
//!    k-fold Euler/Zagier sums: a compendium of results for arbitrary k*,
//!    Electronic Journal of Combinatorics 4(2) (1997), equation (10).
//! 2. \[Sita\] R. Sitaramachandrarao, *A formula of S. Ramanujan*, Journal of
//!    Number Theory 25 (1987).
//! 3. \[BBG\] D. H. Bailey, J. M. Borwein, R. Girgensohn, *Experimental
//!    evaluation of Euler sums*, Experimental Mathematics 3 (1994).

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::combinatorial::exact::{comb, factorial as int_factorial};
use crate::functions::elementary::exponential::{exp, log};
use crate::functions::special::error_functions::integral_function;
use crate::functions::special::zeta_functions::{bernoulli_number, polylog};
use crate::numbers::{rat, rat_from_int, Int, Rat};
use crate::orderedmap::OrderedMap;

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn rational(p: i64, q: i64) -> R {
    Basic::rational(p.into(), q.into())
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}
fn zeta_of(s: &Basic) -> R {
    crate::functions::special::zeta_functions::zeta(s, None)
}
fn zeta_k(k: i64) -> R {
    zeta_of(&int(k))
}
fn binomial(n: i64, k: i64) -> R {
    crate::functions::combinatorial::factorials::binomial(&int(n), &int(k))
}
fn harmonic(n: i64, m: Option<i64>) -> R {
    match m {
        None => crate::functions::combinatorial::numbers::harmonic(&int(n), None),
        Some(m) => crate::functions::combinatorial::numbers::harmonic(&int(n), Some(&int(m))),
    }
}
fn integer_of(e: &Basic) -> Option<i64> {
    let r = e.as_rational()?;
    if !r.is_int() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(r)).ok()
}
fn factors_of(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}

/// The Euler sum `S(p, q)` in zeta values, or `None` when no evaluation is
/// known (`euler_sum`).
pub fn euler_sum(p: i64, q: i64) -> R2 {
    if p < 1 || q < 2 {
        return Ok(None);
    }
    if p == 1 {
        let mut total: Basic = mul(&[add(&[int(1), rational(q, 2)?])?, zeta_k(q + 1)?])?;
        let mut products: Vec<Basic> = Vec::new();
        for k in 1..q - 1 {
            products.push(mul(&[zeta_k(k + 1)?, zeta_k(q - k)?])?);
        }
        total = sub(&total, &mul(&[rational(1, 2)?, add(&products)?])?)?;
        return Ok(Some(expand(&total)?));
    }
    if p == q {
        let total: Basic = div(&add(&[pow(&zeta_k(p)?, &int(2))?, zeta_k(2 * p)?])?, &int(2))?;
        return Ok(Some(expand(&total)?));
    }
    let w: i64 = p + q;
    if w % 2 == 1 {
        return Ok(Some(odd_weight(p, q)?));
    }
    if q == 1 {
        return Ok(None);
    }
    let s24 = || -> R { sub(&pow(&zeta_k(3)?, &int(2))?, &div(&zeta_k(6)?, &int(3))?) };
    if (p, q) == (2, 4) {
        return Ok(Some(expand(&s24()?)?));
    }
    if (p, q) == (4, 2) {
        // from the symmetry with S(2, 4)
        let total: Basic = sub(&add(&[mul(&[zeta_k(2)?, zeta_k(4)?])?, zeta_k(6)?])?, &s24()?)?;
        return Ok(Some(expand(&total)?));
    }
    Ok(None)
}

/// Flajolet–Salvy, Theorem 3.1, for an odd weight `p + q`
/// (`_odd_weight`).
fn odd_weight(p: i64, q: i64) -> R {
    let w: i64 = p + q;
    let sign: i64 = if p % 2 == 0 { 1 } else { -1 };
    let mut total: Basic = mul(&[
        zeta_k(w)?,
        sub(
            &sub(&rational(1, 2)?, &mul(&[rational(sign, 2)?, binomial(w - 1, p)?])?)?,
            &mul(&[rational(sign, 2)?, binomial(w - 1, q)?])?,
        )?,
    ])?;
    if p % 2 == 1 && p > 1 {
        total = add(&[total, mul(&[zeta_k(p)?, zeta_k(q)?])?])?;
    }
    for k in 1..=q / 2 {
        total = add(&[
            total,
            mul(&[
                int(sign),
                binomial(w - 2 * k - 1, p - 1)?,
                zeta_k(2 * k)?,
                zeta_k(w - 2 * k)?,
            ])?,
        ])?;
    }
    for k in 1..=p / 2 {
        total = add(&[
            total,
            mul(&[
                int(sign),
                binomial(w - 2 * k - 1, q - 1)?,
                zeta_k(2 * k)?,
                zeta_k(w - 2 * k)?,
            ])?,
        ])?;
    }
    expand(&total)
}

/// `(c, f, q)` with `term == c*f*n**(-q)`, `c` free of `n` and `f` a
/// single harmonic number or polygamma factor (`_split`).
fn split(term: &Basic, n: &Basic) -> PolyResult<Option<(Basic, Basic, i64)>> {
    let mut constant: Vec<Basic> = Vec::new();
    let mut special: Vec<Basic> = Vec::new();
    let mut q: i64 = 0;
    for f in factors_of(term) {
        if !f.has(n) {
            constant.push(f);
        } else if f.is_pow() && f.args()[0] == *n && integer_of(&f.args()[1]).is_some() {
            q -= integer_of(&f.args()[1]).unwrap_or(0);
        } else if f == *n {
            q -= 1;
        } else {
            special.push(f);
        }
    }
    if special.len() != 1 {
        return Ok(None);
    }
    Ok(Some((mul(&constant)?, special.remove(0), q)))
}

/// `(p, shift)` with `f == harmonic(n + shift, p)`, a polygamma
/// `polygamma(m, n + a)` giving `(m + 1, a - 1)` (`_harmonic_data`).
fn harmonic_data(f: &Basic, n: &Basic) -> PolyResult<Option<(i64, i64)>> {
    if f.is_function(Function::Harmonic) {
        let argument: &Basic = &f.args()[0];
        let p: Option<i64> = if f.args().len() > 1 {
            integer_of(&f.args()[1])
        } else {
            Some(1)
        };
        let shift: Option<i64> = integer_of(&sub(argument, n)?);
        return Ok(match (p, shift) {
            (Some(p), Some(shift)) => Some((p, shift)),
            _ => None,
        });
    }
    if f.is_function(Function::PolyGamma) {
        let m: Option<i64> = integer_of(&f.args()[0]);
        let shift: Option<i64> = integer_of(&sub(&f.args()[1], n)?);
        return Ok(match (m, shift) {
            (Some(m), Some(shift)) if m >= 0 => Some((m + 1, shift - 1)),
            _ => None,
        });
    }
    Ok(None)
}

/// `f` as `scale*harmonic(n + shift, p) + constant` (`_to_harmonic`).
fn to_harmonic(f: &Basic, n: &Basic) -> PolyResult<Option<(Basic, i64, i64, Basic)>> {
    let Some((p, shift)) = harmonic_data(f, n)? else {
        return Ok(None);
    };
    if f.is_function(Function::PolyGamma) {
        let m: i64 = p - 1;
        if m == 0 {
            // psi(n + a) = H_{n + a - 1} - gamma
            return Ok(Some((int(1), shift, 1, crate::core::mul::neg(&Basic::euler_gamma())?)));
        }
        let scale: Basic = mul(&[
            pow(&int(-1), &int(m))?,
            crate::functions::combinatorial::factorials::factorial(&int(m))?,
        ])?;
        let constant: Basic = crate::core::mul::neg(&mul(&[scale.clone(), zeta_k(p)?])?)?;
        return Ok(Some((scale, shift, p, constant)));
    }
    Ok(Some((int(1), shift, p, Basic::zero())))
}

/// `Sum(expr, (k, lower, oo))` for a rational function with poles at
/// integers through partial fractions (`_rational_tail`).
fn rational_tail(expr: &Basic, k: &Basic, lower: i64) -> R2 {
    let decomposed: Basic = crate::polys::partfrac::apart(expr, Some(k), false)?;
    let terms: Vec<Basic> = if decomposed.is_add() {
        decomposed.args().to_vec()
    } else {
        vec![decomposed]
    };
    let mut total: Basic = Basic::zero();
    let mut simple: Basic = Basic::zero();
    for term in terms {
        let (c, rest) = crate::core::expr::as_independent(&term, k, false)?;
        if !rest.has(k) {
            return Ok(None);
        }
        let (base, m): (Basic, i64) = match integer_of(if rest.is_pow() { &rest.args()[1] } else { &rest }) {
            Some(e) if rest.is_pow() && e < 0 => (rest.args()[0].clone(), -e),
            _ => {
                let inverse: Basic = div(&int(1), &rest)?;
                if crate::core::expr::polynomial_like(
                    &inverse,
                    std::slice::from_ref(k),
                    crate::core::expr::PolynomialKind::Polynomial,
                ) == Some(true)
                {
                    (inverse, 1)
                } else {
                    return Ok(None);
                }
            }
        };
        let Some(a) = integer_of(&sub(&base, k)?) else {
            return Ok(None);
        };
        if lower + a < 1 {
            return Ok(None);
        }
        if m == 1 {
            simple = add(&[simple, c.clone()])?;
            total = sub(&total, &mul(&[c, harmonic(lower + a - 1, None)?])?)?;
        } else {
            total = add(&[total, mul(&[c, sub(&zeta_k(m)?, &harmonic(lower + a - 1, Some(m))?)?])?])?;
        }
    }
    if simple != Basic::zero() {
        return Ok(None);
    }
    Ok(Some(expand(&total)?))
}

/// `Sum(term, (n, lower, oo))` for a summand `c*f(n)/n**q` with `f` a
/// harmonic number or a polygamma function, in zeta values
/// (`polygamma_series`).
pub fn polygamma_series(term: &Basic, n: &Basic, lower: &Basic) -> R2 {
    let Some(l) = integer_of(lower).filter(|l| *l >= 1) else {
        return Ok(None);
    };
    let Some((c, f, q)) = split(term, n)? else {
        return Ok(None);
    };
    let converted = to_harmonic(&f, n)?;
    let Some((scale, shift, p, constant)) = converted.filter(|_| q >= 2) else {
        return Ok(None);
    };
    if l + shift < 0 {
        // a harmonic number with a negative index (a pole of polygamma)
        return Ok(None);
    }
    let Some(base) = euler_sum(p, q)? else {
        return Ok(None);
    };
    let k: Basic = crate::core::symbol::Dummy::new("k", &[]).0;
    let mut head: Vec<Basic> = Vec::new();
    for j in 1..l {
        head.push(div(&harmonic(j, Some(p))?, &pow(&int(j), &int(q))?)?);
    }
    let mut total: Basic = sub(&base, &add(&head)?)?;
    let offsets: Vec<i64> = if shift > 0 {
        (1..=shift).collect()
    } else {
        (0..-shift).map(|j| -j).collect()
    };
    for offset in offsets {
        let summand: Basic = div(
            &int(1),
            &mul(&[pow(&add(&[k.clone(), int(offset)])?, &int(p))?, pow(&k, &int(q))?])?,
        )?;
        let Some(extra) = rational_tail(&summand, &k, l)? else {
            return Ok(None);
        };
        total = if shift > 0 {
            add(&[total, extra])?
        } else {
            sub(&total, &extra)?
        };
    }
    let mut powers: Vec<Basic> = Vec::new();
    for j in 1..l {
        powers.push(pow(&int(j), &int(-q))?);
    }
    total = add(&[
        mul(&[scale, total])?,
        mul(&[constant, sub(&zeta_k(q)?, &add(&powers)?)?])?,
    ])?;
    Ok(Some(expand(&mul(&[c, total])?)?))
}

/// `Sum(polygamma(0, n)/n**s, (n, 1, oo))` through the integral
/// representation of `psi`, for a symbolic `s`
/// (`polygamma_integral_representation`).
pub fn polygamma_integral_representation(term: &Basic, n: &Basic) -> R2 {
    let mut exponent: Option<Basic> = None;
    let mut found: bool = false;
    let mut constant: Vec<Basic> = Vec::new();
    for f in factors_of(term) {
        if f.is_function(Function::PolyGamma) && f.args()[0] == Basic::zero() && f.args()[1] == *n {
            found = true;
        } else if f.is_pow() && f.args()[0] == *n && !f.args()[1].has(n) {
            exponent = Some(crate::core::mul::neg(&f.args()[1])?);
        } else if !f.has(n) {
            constant.push(f);
        } else {
            return Ok(None);
        }
    }
    let Some(s) = exponent.filter(|_| found) else {
        return Ok(None);
    };
    let t: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
    let integrand: Basic = div(
        &sub(
            &zeta_of(&s)?,
            &div(&crate::functions::special::zeta_functions::polylog(&s, &t)?, &t)?,
        )?,
        &sub(&int(1), &t)?,
    )?;
    let integral: Basic = crate::integrals::integral::integral(&integrand, &t, Some((&Basic::zero(), &Basic::one())))?;
    let gamma_term: Basic = crate::core::mul::neg(&mul(&[Basic::euler_gamma(), zeta_of(&s)?])?)?;
    Ok(Some(mul(&[mul(&constant)?, add(&[gamma_term, integral])?])?))
}

// ---------------------------------------------------------------------
// the values of the series of the monomials

fn number(c: &Rat) -> Basic {
    Basic::from_rational(c.clone())
}
fn neg(e: &Basic) -> R {
    crate::core::mul::neg(e)
}
fn small_comb(n: i64, k: i64) -> PolyResult<Int> {
    comb(&Int::from(n), k as u64)
}
/// `n**e` for `e >= 0`.
fn int_pow(n: i64, e: i64) -> Int {
    Int::from(n).pow(e as usize)
}
/// `1/n**m`.
fn reciprocal_power(n: i64, m: i64) -> Rat {
    crate::numbers::rat_from_parts(Int::ONE, int_pow(n, m))
}

/// The multiple zeta value `zeta(q, 1, ..., 1)` with `r` ones (`sum_{n_0 >
/// n_1 > ... > n_r >= 1} n_0**(-q) (n_1 ... n_r)**(-1)`, `q >= 2`) in zeta
/// values, by the generating function `sum_{m, n >= 0} zeta(m + 2, {1}^n)
/// x**(m+1) y**(n+1) = 1 - exp(sum_{k >= 2} zeta(k)(x**k + y**k - (x +
/// y)**k)/k)` (Drinfeld's formula) (`zeta_ones`).
pub fn zeta_ones(q: i64, r: i64) -> R {
    if q < 2 || r < 0 {
        return Err(PolyError::Value("zeta_ones needs q >= 2 and r >= 0".to_string()));
    }
    if r == 0 {
        return zeta_k(q);
    }
    let (xs, ys) = (q - 1, r + 1);
    // the exponent: the monomials x**i*y**(k - i) with 0 < i < k (x**k and y**k cancel)
    let mut exponent: OrderedMap<(i64, i64), Basic> = OrderedMap::new();
    for k in 2..=xs + ys {
        for i in 1.max(k - ys)..=(k - 1).min(xs) {
            let c: Basic = Basic::rational(-small_comb(k, i)?, Int::from(k))?;
            exponent.insert((i, k - i), mul(&[c, zeta_k(k)?])?);
        }
    }
    let mut total: Basic = Basic::zero();
    let mut power: OrderedMap<(i64, i64), Basic> = OrderedMap::new();
    power.insert((0, 0), Basic::one());
    for j in 1..=xs.min(ys) {
        let mut product: OrderedMap<(i64, i64), Basic> = OrderedMap::new();
        for ((a, b), c) in power.iter() {
            for ((e, g), d) in exponent.iter() {
                if a + e <= xs && b + g <= ys {
                    let key = (a + e, b + g);
                    let term: Basic = mul(&[c.clone(), d.clone(), rational(1, j)?])?;
                    let sum: Basic = match product.get(&key) {
                        Some(before) => add(&[before.clone(), term])?,
                        None => term,
                    };
                    product.insert(key, sum);
                }
            }
        }
        power = product;
        // (only the coefficient of x**xs*y**ys of the total is read)
        if let Some(value) = power.get(&(xs, ys)) {
            total = add(&[total, value.clone()])?;
        }
    }
    expand(&neg(&total)?)
}

/// `Sum(harmonic(n)**2/n**q, (n, 1, oo))` in zeta values, or `None` when no
/// evaluation is known: writing `H_n**2` as a sum over pairs, `2 zeta(q, 1,
/// 1) + 2 S(1, q + 1) - 2 zeta(q + 2) + S(2, q)` with [`zeta_ones`] and
/// [`euler_sum`] (known for `q = 2, 4` and every odd `q`)
/// (`quadratic_euler_sum`).
pub fn quadratic_euler_sum(q: i64) -> R2 {
    if q < 2 {
        return Ok(None);
    }
    let (Some(square), Some(linear)) = (euler_sum(2, q)?, euler_sum(1, q + 1)?) else {
        return Ok(None);
    };
    let total: Basic = add(&[
        mul(&[int(2), zeta_ones(q, 2)?])?,
        mul(&[int(2), linear])?,
        mul(&[int(-2), zeta_k(q + 2)?])?,
        square,
    ])?;
    Ok(Some(expand(&total)?))
}

/// Dirichlet's `eta(s) = sum_n (-1)**(n+1) n**(-s)` at a positive integer
/// (`_eta`).
fn eta(s: i64) -> R {
    if s == 1 {
        return log(&int(2));
    }
    let factor: Basic = number(&(Rat::ONE - reciprocal_power(2, s - 1)));
    expand(&mul(&[factor, zeta_k(s)?])?)
}

/// `Sum((-1)**(n + 1)*harmonic(n, p)/n**q, (n, 1, oo))` in closed form, or
/// `None` when it is not in the table: `A(1, 1)`, `A(1, q)` for an even `q`
/// (Sitaramachandrarao: `2 A(1, q) = (q + 1) eta(q + 1) - zeta(q + 1) - 2
/// sum_{j=1}^{q/2-1} eta(2j) zeta(q + 1 - 2j)`), `A(1, 3)` and `A(2, 1)`
/// (Bailey, Borwein, Girgensohn) (`alternating_euler_sum`).
pub fn alternating_euler_sum(p: i64, q: i64) -> R2 {
    let pi_power = |n: i64| -> R { pow(&Basic::pi(), &int(n)) };
    let l2: Basic = log(&int(2))?;
    if (p, q) == (1, 1) {
        return Ok(Some(sub(
            &div(&pi_power(2)?, &int(12))?,
            &div(&pow(&l2, &int(2))?, &int(2))?,
        )?));
    }
    if p == 1 && q >= 2 && q % 2 == 0 {
        let mut total: Basic = sub(
            &mul(&[rational(q + 1, 2)?, eta(q + 1)?])?,
            &div(&zeta_k(q + 1)?, &int(2))?,
        )?;
        let mut products: Vec<Basic> = Vec::new();
        for j in 1..q / 2 {
            products.push(mul(&[eta(2 * j)?, zeta_k(q + 1 - 2 * j)?])?);
        }
        total = sub(&total, &add(&products)?)?;
        return Ok(Some(expand(&total)?));
    }
    if (p, q) == (1, 3) {
        let logs: Basic = sub(&mul(&[pi_power(2)?, pow(&l2, &int(2))?])?, &pow(&l2, &int(4))?)?;
        let total: Basic = add(&[
            mul(&[rational(11, 360)?, pi_power(4)?])?,
            div(&logs, &int(12))?,
            mul(&[int(-2), polylog(&int(4), &rational(1, 2)?)?])?,
            mul(&[rational(-7, 4)?, zeta_k(3)?, l2])?,
        ])?;
        return Ok(Some(expand(&total)?));
    }
    if (p, q) == (2, 1) {
        return Ok(Some(sub(&zeta_k(3)?, &div(&mul(&[pi_power(2)?, l2])?, &int(12))?)?));
    }
    Ok(None)
}

/// `sum_{n >= 1} (zeta(p) - H_n^(p)) n**(-m) = S(m, p) - zeta(m + p)` for `p
/// >= 2`, `m >= 1` (exchanging the sums) (`_tail_euler_sum`).
fn tail_euler_sum(p: i64, m: i64) -> R2 {
    match euler_sum(m, p)? {
        None => Ok(None),
        Some(value) => Ok(Some(expand(&sub(&value, &zeta_k(m + p)?)?)?)),
    }
}

// ---------------------------------------------------------------------
// rational functions whose poles are integers

/// The product of two polynomials given by their coefficients (lowest
/// first) (`_poly_mul`).
fn poly_mul(a: &[Basic], b: &[Basic]) -> PolyResult<Vec<Basic>> {
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let mut out: Vec<Basic> = vec![Basic::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        if *x == Basic::zero() {
            continue;
        }
        for (j, y) in b.iter().enumerate() {
            out[i + j] = add(&[out[i + j].clone(), mul(&[x.clone(), y.clone()])?])?;
        }
    }
    Ok(out)
}

/// The coefficients of `(k + a)**m`, lowest first (`_linear_power`).
fn linear_power(a: i64, m: i64) -> PolyResult<Vec<Basic>> {
    (0..=m)
        .map(|i| Ok(Basic::integer(small_comb(m, i)? * int_pow(a, m - i))))
        .collect()
}

/// The coefficients of `p` times `t + a` (lowest first).
fn times_linear(p: &[Rat], a: i64) -> Vec<Rat> {
    let a: Rat = rat(a, 1);
    (0..=p.len())
        .map(|i| {
            let shifted: Rat = if i > 0 { p[i - 1].clone() } else { Rat::ZERO };
            match p.get(i) {
                Some(c) => shifted + &a * c,
                None => shifted,
            }
        })
        .collect()
}

/// `numerator(k)/prod((k + a)**m for a, m in poles)`: a rational function of
/// the index whose poles are integers (the coefficients of the numerator,
/// lowest first, free of the index) (`_IntegerRational`).
#[derive(Clone, Debug)]
struct IntegerRational {
    numerator: Vec<Basic>,
    poles: OrderedMap<i64, i64>,
}

impl IntegerRational {
    fn new(numerator: Vec<Basic>, poles: &OrderedMap<i64, i64>) -> IntegerRational {
        let mut kept: OrderedMap<i64, i64> = OrderedMap::new();
        for (a, m) in poles.iter() {
            if *m != 0 {
                kept.insert(*a, *m);
            }
        }
        IntegerRational { numerator, poles: kept }
    }

    /// A polynomial (`_constant` for one coefficient).
    fn polynomial(numerator: Vec<Basic>) -> IntegerRational {
        IntegerRational::new(numerator, &OrderedMap::new())
    }

    fn times(&self, other: &IntegerRational) -> PolyResult<IntegerRational> {
        let mut poles: OrderedMap<i64, i64> = self.poles.clone();
        for (a, m) in other.poles.iter() {
            let before: i64 = poles.get(a).copied().unwrap_or(0);
            poles.insert(*a, before + m);
        }
        Ok(IntegerRational::new(
            poly_mul(&self.numerator, &other.numerator)?,
            &poles,
        ))
    }

    fn scaled(&self, c: &Basic) -> PolyResult<IntegerRational> {
        let numerator: Vec<Basic> = self
            .numerator
            .iter()
            .map(|x| mul(&[c.clone(), x.clone()]))
            .collect::<PolyResult<_>>()?;
        Ok(IntegerRational::new(numerator, &self.poles))
    }

    /// The numerator over the denominator of `poles` (a multiple of ours)
    /// (`_raised`).
    fn raised(&self, poles: &OrderedMap<i64, i64>) -> PolyResult<Vec<Basic>> {
        let mut numerator: Vec<Basic> = self.numerator.clone();
        for (a, m) in poles.iter() {
            let extra: i64 = m - self.poles.get(a).copied().unwrap_or(0);
            if extra != 0 {
                numerator = poly_mul(&numerator, &linear_power(*a, extra)?)?;
            }
        }
        Ok(numerator)
    }

    fn plus(&self, other: &IntegerRational) -> PolyResult<IntegerRational> {
        let mut poles: OrderedMap<i64, i64> = self.poles.clone();
        for (a, m) in other.poles.iter() {
            let before: i64 = poles.get(a).copied().unwrap_or(0);
            poles.insert(*a, before.max(*m));
        }
        let (mut mine, mut theirs) = (self.raised(&poles)?, other.raised(&poles)?);
        let size: usize = mine.len().max(theirs.len());
        mine.resize(size, Basic::zero());
        theirs.resize(size, Basic::zero());
        let numerator: Vec<Basic> = mine
            .into_iter()
            .zip(theirs)
            .map(|(x, y)| add(&[x, y]))
            .collect::<PolyResult<_>>()?;
        Ok(IntegerRational::new(numerator, &poles))
    }

    fn as_expr(&self, k: &Basic) -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in self.numerator.iter().enumerate() {
            terms.push(mul(&[c.clone(), pow(k, &int(i as i64))?])?);
        }
        let mut factors: Vec<Basic> = Vec::new();
        for (a, m) in self.poles.iter() {
            factors.push(pow(&add(&[k.clone(), int(*a)])?, &int(*m))?);
        }
        div(&add(&terms)?, &mul(&factors)?)
    }

    /// The partial fractions: the polynomial part by long division, the
    /// coefficient of `1/(k + a)**(M - j)` as the `j`-th Taylor coefficient
    /// at `k = -a` of the numerator over the other factors of the
    /// denominator (whose series has rational coefficients) (`fractions`).
    fn fractions(&self) -> PolyResult<Fractions> {
        let mut denominator: Vec<Rat> = vec![Rat::ONE];
        for (a, m) in self.poles.iter() {
            for _ in 0..*m {
                denominator = times_linear(&denominator, *a);
            }
        }
        let size: usize = denominator.len() - 1;
        let mut remainder: Vec<Basic> = self.numerator.clone();
        let mut quotient: Vec<Basic> = vec![Basic::zero(); remainder.len().saturating_sub(size)];
        for i in (size..remainder.len()).rev() {
            let c: Basic = remainder[i].clone();
            quotient[i - size] = c.clone();
            if c == Basic::zero() {
                continue;
            }
            for (j, d) in denominator.iter().enumerate() {
                let at: usize = i - size + j;
                remainder[at] = sub(&remainder[at], &mul(&[c.clone(), number(d)])?)?;
            }
        }
        remainder.truncate(size);
        let mut terms: Vec<((i64, i64), Basic)> = Vec::new();
        for (a, multiplicity) in self.poles.iter() {
            let count: usize = *multiplicity as usize;
            // the numerator at k = -a + t, up to t**(multiplicity - 1)
            let mut shifted: Vec<Basic> = Vec::new();
            for u in 0..count {
                let mut parts: Vec<Basic> = Vec::new();
                for (i, r) in remainder.iter().enumerate().skip(u) {
                    let c: Int = small_comb(i as i64, u as i64)? * int_pow(-a, (i - u) as i64);
                    parts.push(mul(&[r.clone(), Basic::integer(c)])?);
                }
                shifted.push(add(&parts)?);
            }
            let mut others: Vec<Rat> = vec![Rat::ONE];
            for (b, m) in self.poles.iter() {
                if b != a {
                    for _ in 0..*m {
                        others = times_linear(&others, b - a);
                    }
                }
            }
            let mut inverse: Vec<Rat> = vec![Rat::ONE / &others[0]];
            for j in 1..count {
                let mut sum: Rat = Rat::ZERO;
                for i in 1..=j.min(others.len() - 1) {
                    sum += &others[i] * &inverse[j - i];
                }
                inverse.push(-sum / &others[0]);
            }
            for j in 0..count {
                let mut parts: Vec<Basic> = Vec::new();
                for u in 0..=j {
                    parts.push(mul(&[shifted[u].clone(), number(&inverse[j - u])])?);
                }
                let c: Basic = expand(&add(&parts)?)?;
                if c != Basic::zero() {
                    terms.push(((*a, multiplicity - j as i64), c));
                }
            }
        }
        let mut polynomial: Vec<Basic> = quotient.iter().map(expand).collect::<PolyResult<_>>()?;
        while polynomial.last().is_some_and(|c| *c == Basic::zero()) {
            polynomial.pop();
        }
        Ok(Fractions { polynomial, terms })
    }
}

/// The partial fractions of an [`IntegerRational`]: a polynomial
/// (coefficients lowest first) and the terms `c/(k + a)**m` by `(a, m)`
/// (`_Fractions`).
#[derive(Clone, Debug)]
struct Fractions {
    polynomial: Vec<Basic>,
    terms: Vec<((i64, i64), Basic)>,
}

impl Fractions {
    /// The degree of the polynomial part (`-1` for none).
    fn degree(&self) -> i64 {
        self.polynomial.len() as i64 - 1
    }

    /// The sum of the coefficients of the simple poles (0 for a function
    /// which is `O(k**-2)` with no polynomial part).
    fn residues(&self) -> R {
        let simple: Vec<Basic> = self
            .terms
            .iter()
            .filter(|((_, m), _)| *m == 1)
            .map(|(_, c)| c.clone())
            .collect();
        expand(&add(&simple)?)
    }

    fn is_zero(&self) -> bool {
        self.polynomial.is_empty() && self.terms.is_empty()
    }

    /// Whether the function is not `O(k**-2)`.
    fn is_slow(&self) -> PolyResult<bool> {
        Ok(self.degree() >= 0 || self.residues()? != Basic::zero())
    }
}

fn constant(c: Basic) -> IntegerRational {
    IntegerRational::polynomial(vec![c])
}

/// `1/(k + a)**m` (`_pole`).
fn pole(a: i64, m: i64) -> IntegerRational {
    let mut poles: OrderedMap<i64, i64> = OrderedMap::new();
    poles.insert(a, m);
    IntegerRational::new(vec![Basic::one()], &poles)
}

/// `H_{k+s}^(p) - H_k^(p)`: `sum_{j=1}^{s} (k + j)**(-p)` or
/// `-sum_{j=0}^{-s-1} (k - j)**(-p)` (`_shift`).
fn shift(s: i64, p: i64) -> PolyResult<IntegerRational> {
    let mut total: IntegerRational = constant(Basic::zero());
    if s > 0 {
        for j in 1..=s {
            crate::timeout::check()?;
            total = total.plus(&pole(j, p))?;
        }
    } else {
        for j in 0..-s {
            crate::timeout::check()?;
            total = total.plus(&pole(-j, p).scaled(&int(-1))?)?;
        }
    }
    Ok(total)
}

/// `delta_a(n) = H_n^(p) - H_{n-a}^(p)`, the correction of the substitution
/// `n = k + a` (`_delta`).
fn delta(a: i64, p: i64) -> PolyResult<IntegerRational> {
    shift(-a, p)?.scaled(&int(-1))
}

// ---------------------------------------------------------------------
// finite sums with exact rationals

/// `H_0^(p), ..., H_last^(p)` (`_harmonic_numbers`).
fn harmonic_numbers(last: i64, p: i64) -> Vec<Rat> {
    let mut values: Vec<Rat> = vec![Rat::ZERO];
    for n in 1..=last {
        let next: Rat = &values[values.len() - 1] + reciprocal_power(n, p);
        values.push(next);
    }
    values
}

/// `sum(term(n) for n in range(first, last + 1))` (`_finite`).
fn finite_sum(first: i64, last: i64, term: impl Fn(i64) -> Rat) -> Basic {
    let mut total: Rat = Rat::ZERO;
    for n in first..=last {
        total += term(n);
    }
    Basic::from_rational(total)
}

/// The coefficients (lowest first) of `F_r(j) = sum_{k=0}^{j-1} k**r` (with
/// `0**0 = 1`) (`_faulhaber`).
fn faulhaber(r: i64) -> PolyResult<Vec<Rat>> {
    let mut coefficients: Vec<Rat> = vec![Rat::ZERO; r as usize + 2];
    for i in 0..=r {
        let b: Rat = if i == 1 {
            rat(-1, 2)
        } else {
            bernoulli_number(i as u64)?
        };
        coefficients[(r + 1 - i) as usize] += rat_from_int(&small_comb(r + 1, i)?) * b / rat(r + 1, 1);
    }
    Ok(coefficients)
}

/// The largest lower limit of the series summed here (its first terms are
/// added exactly).
const LARGEST_START: i64 = 500;

// ---------------------------------------------------------------------
// the weight 1

/// `sum_{n >= start}` of a rational function: `O(n**-2)`, its poles below
/// `start` (`_tail`).
fn tail(fr: &Fractions, start: i64) -> R2 {
    if fr.is_slow()? {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for ((a, m), c) in &fr.terms {
        let first: i64 = start + a;
        if first < 1 {
            return Ok(None);
        }
        total = if *m == 1 {
            sub(&total, &mul(&[c.clone(), harmonic(first - 1, None)?])?)?
        } else {
            let value: Basic = sub(&zeta_k(*m)?, &harmonic(first - 1, Some(*m))?)?;
            add(&[total, mul(&[c.clone(), value])?])?
        };
    }
    Ok(Some(total))
}

/// `sum_{k >= start} H_k R(k)` for `R = O(k**-2)`: each pole `c/(k + a)**m`
/// gives `S(1, m) - sum_{n < N} H_n n**(-m) - sum_{n >= N} delta_a(n)
/// n**(-m)`, `N = start + a`, where `S(1, 1)` is taken as 0 (the residues
/// add up to 0 and the partial sums `sum_{n <= K + a} H_n/n` have the same
/// limit for every `a`) (`_harmonic_tail`).
fn harmonic_tail(fr: &Fractions, start: i64) -> R2 {
    if fr.is_slow()? {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for ((a, m), c) in &fr.terms {
        crate::timeout::check()?;
        let first: i64 = start + a;
        if first < 1 {
            return Ok(None);
        }
        let base: Option<Basic> = if *m >= 2 {
            euler_sum(1, *m)?
        } else {
            Some(Basic::zero())
        };
        let Some(base) = base else { return Ok(None) };
        let h: Vec<Rat> = harmonic_numbers(first, 1);
        let finite: Basic = finite_sum(1, first - 1, |n| &h[n as usize] * reciprocal_power(n, *m));
        let Some(correction) = tail(&delta(*a, 1)?.times(&pole(0, *m))?.fractions()?, first)? else {
            return Ok(None);
        };
        let value: Basic = sub(&sub(&base, &finite)?, &correction)?;
        total = add(&[total, mul(&[c.clone(), value])?])?;
    }
    Ok(Some(total))
}

/// `sum_{k >= start} T_k^(p) R(k)`, `T_k^(p) = zeta(p) - H_k^(p)`, `p >= 2`,
/// for `R = O(k**(p - 3))`: the polynomial part by exchanging the sums,
/// `sum_{k >= L} k**r T_k^(p) = sum_{j > L} j**(-p) (F_r(j) - F_r(L))`, each
/// pole by the substitution `n = k + a` and `sum_n T_n^(p) n**(-m) = S(m, p)
/// - zeta(m + p)` (`_zeta_tail_tail`).
fn zeta_tail_tail(fr: &Fractions, start: i64, p: i64) -> R2 {
    if fr.degree() > p - 3 || start < 0 {
        return Ok(None);
    }
    let zeta_tail = |s: i64| -> R { sub(&zeta_k(s)?, &harmonic(start, Some(s))?) };
    let mut total: Basic = Basic::zero();
    for (r, coefficient) in fr.polynomial.iter().enumerate() {
        if *coefficient == Basic::zero() {
            continue;
        }
        let f: Vec<Rat> = faulhaber(r as i64)?;
        let mut at_start: Rat = Rat::ZERO;
        for (i, c) in f.iter().enumerate() {
            at_start += c * rat_from_int(&int_pow(start, i as i64));
        }
        let mut value: Basic = mul(&[number(&-at_start), zeta_tail(p)?])?;
        for (i, c) in f.iter().enumerate() {
            if *c != Rat::ZERO {
                value = add(&[value, mul(&[number(c), zeta_tail(p - i as i64)?])?])?;
            }
        }
        total = add(&[total, mul(&[coefficient.clone(), value])?])?;
    }
    for ((a, m), c) in &fr.terms {
        crate::timeout::check()?;
        let first: i64 = start + a;
        if first < 1 {
            return Ok(None);
        }
        let Some(base) = tail_euler_sum(p, *m)? else {
            return Ok(None);
        };
        let h: Vec<Rat> = harmonic_numbers(first, p);
        let finite: Basic = sub(
            &mul(&[zeta_k(p)?, finite_sum(1, first - 1, |n| reciprocal_power(n, *m))])?,
            &finite_sum(1, first - 1, |n| &h[n as usize] * reciprocal_power(n, *m)),
        )?;
        let Some(correction) = tail(&delta(*a, p)?.times(&pole(0, *m))?.fractions()?, first)? else {
            return Ok(None);
        };
        let value: Basic = add(&[sub(&base, &finite)?, correction])?;
        total = add(&[total, mul(&[c.clone(), value])?])?;
    }
    Ok(Some(total))
}

/// `sum_{k >= start} H_k**2 R(k)` for `R = O(k**-2)`, as [`harmonic_tail`]
/// with `H_{n-a}**2 = H_n**2 - 2 delta_a(n) H_n + delta_a(n)**2` and
/// [`quadratic_euler_sum`] (`_square_tail`).
fn square_tail(fr: &Fractions, start: i64) -> R2 {
    if fr.is_slow()? {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for ((a, m), c) in &fr.terms {
        crate::timeout::check()?;
        let first: i64 = start + a;
        if first < 1 {
            return Ok(None);
        }
        let base: Option<Basic> = if *m >= 2 {
            quadratic_euler_sum(*m)?
        } else {
            Some(Basic::zero())
        };
        let Some(base) = base else { return Ok(None) };
        let h: Vec<Rat> = harmonic_numbers(first, 1);
        let finite: Basic = finite_sum(1, first - 1, |n| {
            &h[n as usize] * &h[n as usize] * reciprocal_power(n, *m)
        });
        let d: IntegerRational = delta(*a, 1)?;
        let over: IntegerRational = d.times(&pole(0, *m))?;
        let linear: Option<Basic> = harmonic_tail(&over.scaled(&int(-2))?.fractions()?, first)?;
        let square: Option<Basic> = tail(&d.times(&d)?.times(&pole(0, *m))?.fractions()?, first)?;
        let (Some(linear), Some(square)) = (linear, square) else {
            return Ok(None);
        };
        let value: Basic = add(&[sub(&base, &finite)?, linear, square])?;
        total = add(&[total, mul(&[c.clone(), value])?])?;
    }
    Ok(Some(total))
}

// ---------------------------------------------------------------------
// the weight (-1)**k

/// `(-1)**a`.
fn parity_sign(a: i64) -> i64 {
    if a.rem_euclid(2) == 0 {
        1
    } else {
        -1
    }
}

/// `sum_{n >= start} (-1)**n R(n)` for `R = O(1/n)`, through `eta(m)`
/// (`_alternating_tail`).
fn alternating_tail(fr: &Fractions, start: i64) -> R2 {
    if fr.degree() >= 0 {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for ((a, m), c) in &fr.terms {
        let first: i64 = start + a;
        if first < 1 {
            return Ok(None);
        }
        let finite: Basic = finite_sum(1, first - 1, |u| rat(parity_sign(u), 1) * reciprocal_power(u, *m));
        let value: Basic = sub(&neg(&eta(*m)?)?, &finite)?;
        total = add(&[total, mul(&[c.clone(), int(parity_sign(*a)), value])?])?;
    }
    Ok(Some(total))
}

/// `sum_{k >= start} (-1)**k H_k^(p) R(k)` for `R = O(1/k)`: a pole
/// `c/(k + a)**m` gives `(-1)**a` times `-A(p, m)` less the sum of `(-1)**n
/// H_n^(p) n**(-m)` for `n < N` and that of `(-1)**n delta_a(n) n**(-m)` for
/// `n >= N` (`_alternating_harmonic_tail`).
fn alternating_harmonic_tail(fr: &Fractions, start: i64, p: i64) -> R2 {
    if fr.degree() >= 0 {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for ((a, m), c) in &fr.terms {
        crate::timeout::check()?;
        let first: i64 = start + a;
        if first < 1 {
            return Ok(None);
        }
        let Some(base) = alternating_euler_sum(p, *m)? else {
            return Ok(None);
        };
        let h: Vec<Rat> = harmonic_numbers(first, p);
        let finite: Basic = finite_sum(1, first - 1, |n| {
            rat(parity_sign(n), 1) * &h[n as usize] * reciprocal_power(n, *m)
        });
        let correction: Option<Basic> = alternating_tail(&delta(*a, p)?.times(&pole(0, *m))?.fractions()?, first)?;
        let Some(correction) = correction else {
            return Ok(None);
        };
        let value: Basic = sub(&sub(&neg(&base)?, &finite)?, &correction)?;
        total = add(&[total, mul(&[c.clone(), int(parity_sign(*a)), value])?])?;
    }
    Ok(Some(total))
}

// ---------------------------------------------------------------------
// the weights w**k and w**k/k!

/// `1 - w`.
fn one_less(w: &Basic) -> R {
    sub(&Basic::one(), w)
}

/// `Li_p(w)` with `Li_1(w) = -log(1 - w)`, `Li_0(w) = w/(1 - w)` (`_li`).
fn li(p: i64, w: &Basic) -> R {
    match p {
        0 => div(w, &one_less(w)?),
        1 => neg(&log(&one_less(w)?)?),
        _ => polylog(&int(p), w),
    }
}

/// `polylog(1, u)` as `-log(1 - u)` (the derivatives of `polylog(2, u)`)
/// (`_without_li1`).
fn without_li1(e: &Basic) -> R {
    let is_li1 = |node: &Basic| node.is_function(Function::PolyLog) && node.args()[0] == Basic::one();
    let found: Vec<Basic> = e.atoms(Some(&is_li1));
    if found.is_empty() {
        return Ok(e.clone());
    }
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in found {
        let value: Basic = neg(&log(&one_less(&node.args()[1])?)?)?;
        rule.push((node, value));
    }
    xreplaced(e, &rule)
}

/// `e` with `rule` substituted and evaluated (`_xreplaced`).
#[allow(clippy::mutable_key_type)]
fn xreplaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: std::collections::HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

/// `(z d/dz)**r` of `base(z)` at `z = w` (`_theta`).
fn theta(base: &dyn Fn(&Basic) -> R, r: usize, w: &Basic) -> R {
    let z: Basic = Dummy::new("z", &[]).0;
    let mut e: Basic = base(&z)?;
    for _ in 0..r {
        crate::timeout::check()?;
        e = without_li1(&expand(&mul(&[
            z.clone(),
            crate::core::function::derivative(&e, &z)?,
        ])?)?)?;
    }
    xreplaced(&e, &[(z, w.clone())])
}

/// `sum(c(n)*n**r*w**n for n in range(start))`.
fn finite_powers(start: i64, r: usize, w: &Basic, c: impl Fn(i64) -> PolyResult<Rat>) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for n in 0..start {
        let weight: Rat = c(n)? * rat_from_int(&int_pow(n, r as i64));
        terms.push(mul(&[number(&weight), pow(w, &int(n))?])?);
    }
    add(&terms)
}

/// `sum_{n >= start} w**n R(n)` (`|w| < 1`): the polynomial part by `(w
/// d/dw)**r (1/(1 - w))`, a pole `c/(n + a)**m` by `w**(-a) (Li_m(w) -
/// sum_{u < N} w**u u**(-m))` (`_geometric_tail`).
fn geometric_tail(fr: &Fractions, start: i64, w: &Basic) -> R2 {
    if start < 0 {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for (r, coefficient) in fr.polynomial.iter().enumerate() {
        if *coefficient != Basic::zero() {
            let finite: Basic = finite_powers(start, r, w, |_| Ok(Rat::ONE))?;
            let whole: Basic = theta(&|z: &Basic| div(&Basic::one(), &one_less(z)?), r, w)?;
            total = add(&[total, mul(&[coefficient.clone(), sub(&whole, &finite)?])?])?;
        }
    }
    for ((a, m), c) in &fr.terms {
        let first: i64 = start + a;
        if first < 1 {
            return Ok(None);
        }
        let mut terms: Vec<Basic> = Vec::new();
        for u in 1..first {
            terms.push(mul(&[number(&reciprocal_power(u, *m)), pow(w, &int(u))?])?);
        }
        let value: Basic = sub(&li(*m, w)?, &add(&terms)?)?;
        total = add(&[total, mul(&[c.clone(), pow(w, &int(-a))?, value])?])?;
    }
    Ok(Some(total))
}

/// `sum_{k >= start} w**k H_k^(p) R(k)` (`|w| < 1`) from `sum_k H_k^(p) w**k
/// = Li_p(w)/(1 - w)` for the polynomial part and, for `p = 1`, `sum_k H_k
/// w**k/k = Li_2(w) + log(1 - w)**2/2` for the simple poles; `None` for the
/// other poles (`_geometric_harmonic_tail`).
fn geometric_harmonic_tail(fr: &Fractions, start: i64, w: &Basic, p: i64) -> R2 {
    if start < 0 {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    let h: Vec<Rat> = harmonic_numbers(start.max(1), p);
    for (r, coefficient) in fr.polynomial.iter().enumerate() {
        if *coefficient != Basic::zero() {
            let finite: Basic = finite_powers(start, r, w, |n| Ok(h[n as usize].clone()))?;
            let whole: Basic = theta(&|z: &Basic| div(&li(p, z)?, &one_less(z)?), r, w)?;
            total = add(&[total, mul(&[coefficient.clone(), sub(&whole, &finite)?])?])?;
        }
    }
    for ((a, m), c) in &fr.terms {
        let first: i64 = start + a;
        if p != 1 || *m != 1 || first < 1 {
            return Ok(None);
        }
        let hs: Vec<Rat> = harmonic_numbers(first, 1);
        let mut terms: Vec<Basic> = Vec::new();
        for n in 1..first {
            let weight: Rat = &hs[n as usize] / rat(n, 1);
            terms.push(mul(&[number(&weight), pow(w, &int(n))?])?);
        }
        let finite: Basic = add(&terms)?;
        let correction: Option<Basic> = geometric_tail(&delta(*a, 1)?.times(&pole(0, 1))?.fractions()?, first, w)?;
        let Some(correction) = correction else {
            return Ok(None);
        };
        let generating: Basic = add(&[
            polylog(&int(2), w)?,
            div(&pow(&log(&one_less(w)?)?, &int(2))?, &int(2))?,
        ])?;
        let value: Basic = sub(&sub(&generating, &finite)?, &correction)?;
        total = add(&[total, mul(&[c.clone(), pow(w, &int(-a))?, value])?])?;
    }
    Ok(Some(total))
}

/// `sum_{k >= start} w**k H_k**2 P(k)` for a polynomial `P` from `sum_k
/// H_k**2 w**k = (log(1 - w)**2 + Li_2(w))/(1 - w)`
/// (`_geometric_square_tail`).
fn geometric_square_tail(fr: &Fractions, start: i64, w: &Basic) -> R2 {
    if !fr.terms.is_empty() || start < 0 {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    let h: Vec<Rat> = harmonic_numbers(start.max(1), 1);
    let generating = |z: &Basic| -> R {
        let square: Basic = pow(&log(&one_less(z)?)?, &int(2))?;
        div(&add(&[square, polylog(&int(2), z)?])?, &one_less(z)?)
    };
    for (r, coefficient) in fr.polynomial.iter().enumerate() {
        if *coefficient != Basic::zero() {
            let finite: Basic = finite_powers(start, r, w, |n| Ok(&h[n as usize] * &h[n as usize]))?;
            let value: Basic = theta(&generating, r, w)?;
            total = add(&[total, mul(&[coefficient.clone(), sub(&value, &finite)?])?])?;
        }
    }
    Ok(Some(total))
}

/// `sum_{k >= start} H_k P(k) w**k/k!` for a polynomial `P`, from `sum_k H_k
/// w**k/k! = exp(w)*(gamma + log(w) + E_1(w))` (which is `exp(w) sum_{j >=
/// 1} (-1)**(j+1) w**j/(j j!)` by `H_k = sum_{j=1}^{k} (-1)**(j+1)
/// binomial(k, j)/j`); for a real `w` the bracket is `gamma + log|w| -
/// Ei(-w)` (the principal branches of `log` and `E_1` cancel their imaginary
/// parts on `w < 0`) (`_exponential_harmonic_tail`).
fn exponential_harmonic_tail(fr: &Fractions, start: i64, w: &Basic) -> R2 {
    use crate::core::expr::is_true;
    if !fr.terms.is_empty() || start < 0 {
        return Ok(None);
    }
    let generating = |z: &Basic| -> R {
        let minus_ei = || -> R { neg(&integral_function(Function::Ei, &[neg(z)?])?) };
        let bracket: Basic = if is_true(w, Predicate::positive) {
            add(&[Basic::euler_gamma(), log(z)?, minus_ei()?])?
        } else if is_true(w, Predicate::negative) {
            add(&[Basic::euler_gamma(), log(&neg(z)?)?, minus_ei()?])?
        } else {
            let e1: Basic = integral_function(Function::Expint, &[Basic::one(), z.clone()])?;
            add(&[Basic::euler_gamma(), log(z)?, e1])?
        };
        mul(&[exp(z)?, bracket])
    };
    let mut total: Basic = Basic::zero();
    let h: Vec<Rat> = harmonic_numbers(start.max(1), 1);
    for (r, coefficient) in fr.polynomial.iter().enumerate() {
        if *coefficient != Basic::zero() {
            let finite: Basic = finite_powers(start, r, w, |n| {
                Ok(&h[n as usize] / rat_from_int(&int_factorial(n as u64)?))
            })?;
            let value: Basic = theta(&generating, r, w)?;
            total = add(&[total, mul(&[coefficient.clone(), sub(&value, &finite)?])?])?;
        }
    }
    Ok(Some(total))
}

// ---------------------------------------------------------------------
// the summand split by weight and monomial

/// The kind of a weight (`_Weight`, with the base `w`): `1`, `(-1)**k`,
/// `w**k`, `w**k/k!`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum WeightKind {
    One,
    Alternating,
    Geometric,
    Exponential,
}

type Weight = (WeightKind, Basic);

/// A monomial of harmonic numbers (`_Monomial`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Monomial {
    /// `1`.
    One,
    /// `harmonic(k, p)`.
    H(i64),
    /// `zeta(p) - harmonic(k, p)`.
    T(i64),
    /// `harmonic(k)**2`.
    HH,
}

/// `alpha*harmonic(k, p) + beta(k)`, defined for `k >= least` (`_Factor`).
#[derive(Clone, Debug)]
struct Factor {
    alpha: Basic,
    p: i64,
    beta: IntegerRational,
    least: i64,
}

/// `s` when `e == k + s` for an integer `s` (`_integer_shift`).
fn integer_shift(e: &Basic, k: &Basic) -> PolyResult<Option<i64>> {
    Ok(integer_of(&expand(&sub(e, k)?)?))
}

/// A harmonic number `harmonic(k + s, p)` or a polygamma function
/// `polygamma(m, k + s)` as a [`Factor`] (`_harmonic_factor`).
fn harmonic_factor(g: &Basic, k: &Basic) -> PolyResult<Option<Factor>> {
    if g.is_function(Function::Harmonic) {
        let s: Option<i64> = integer_shift(&g.args()[0], k)?;
        let p: Option<i64> = if g.args().len() > 1 {
            integer_of(&g.args()[1])
        } else {
            Some(1)
        };
        let (Some(s), Some(p)) = (s, p.filter(|p| *p >= 1)) else {
            return Ok(None);
        };
        return Ok(Some(Factor {
            alpha: Basic::one(),
            p,
            beta: shift(s, p)?,
            least: -s,
        }));
    }
    if g.is_function(Function::PolyGamma) {
        let m: Option<i64> = integer_of(&g.args()[0]).filter(|m| *m >= 0);
        let (Some(m), Some(s)) = (m, integer_shift(&g.args()[1], k)?) else {
            return Ok(None);
        };
        // polygamma(m, k + s) = (-1)**(m + 1)*m!*(zeta(m + 1) - harmonic(k + s - 1, m + 1)), psi(k + s) = H_{k+s-1} - gamma
        let shifted: IntegerRational = shift(s - 1, m + 1)?;
        if m == 0 {
            return Ok(Some(Factor {
                alpha: Basic::one(),
                p: 1,
                beta: shifted.plus(&constant(neg(&Basic::euler_gamma())?))?,
                least: 1 - s,
            }));
        }
        let alpha: Basic = Basic::integer(Int::from(parity_sign(m)) * int_factorial(m as u64)?);
        let zeta_part: Basic = mul(&[neg(&alpha)?, zeta_k(m + 1)?])?;
        return Ok(Some(Factor {
            beta: constant(zeta_part).plus(&shifted.scaled(&alpha)?)?,
            alpha,
            p: m + 1,
            least: 1 - s,
        }));
    }
    Ok(None)
}

/// The coefficients of a polynomial, the constant first
/// (`_polynomial_coefficients`).
fn polynomial_coefficients(e: &Basic, k: &Basic) -> PolyResult<Vec<Basic>> {
    let mut coefficients: Vec<Basic> = crate::polys::polytools::Poly::new(e, std::slice::from_ref(k))?.all_coeffs()?;
    coefficients.reverse();
    Ok(coefficients)
}

/// `(c, poles)` with `base == c*prod((k + a)**m)`, when the polynomial
/// `base` has integer roots only (`_integer_poles`).
fn integer_poles(base: &Basic, k: &Basic) -> PolyResult<Option<(Basic, OrderedMap<i64, i64>)>> {
    let (mut constant, factors) = match crate::polys::polytools::factor_list(base, std::slice::from_ref(k)) {
        Ok(found) => found,
        Err(e) if gives_no_factors(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut poles: OrderedMap<i64, i64> = OrderedMap::new();
    for (factor, m) in factors {
        if !factor.has(k) {
            constant = mul(&[constant, pow(&factor, &m)?])?;
            continue;
        }
        let coefficients: Vec<Basic> = polynomial_coefficients(&factor, k)?;
        if coefficients.len() != 2 || !coefficients.iter().all(Basic::is_rational_class) {
            return Ok(None);
        }
        let root: Basic = div(&coefficients[0], &coefficients[1])?;
        let (Some(root), Some(multiplicity)) = (integer_of(&root), integer_of(&m)) else {
            return Ok(None);
        };
        let before: i64 = poles.get(&root).copied().unwrap_or(0);
        poles.insert(root, before + multiplicity);
        constant = mul(&[constant, pow(&coefficients[1], &m)?])?;
    }
    Ok(Some((constant, poles)))
}

/// `BasePolynomialError`, `ValueError` or `NotImplementedError` (a part of
/// the port which is missing goes through).
fn gives_no_factors(e: &PolyError) -> bool {
    match e {
        PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_) | PolyError::Value(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        _ => false,
    }
}

/// One term of the summand: its weight, its parts by monomial (with integer
/// poles), or the term itself when its poles are not all integers (no
/// harmonic number then), and the least index where it is defined
/// (`_Term`).
#[derive(Clone, Debug)]
struct Term {
    weight: Weight,
    parts: Vec<(Monomial, IntegerRational)>,
    plain: Option<Basic>,
    least: i64,
}

/// No harmonic number restricts the range of a term.
const ANY_INDEX: i64 = -1_000_000_000;

/// The most terms into which [`products`] multiplies a summand out.
const MOST_PRODUCTS: usize = 200;

fn is_rational_in(e: &Basic, k: &Basic) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(k), crate::core::expr::PolynomialKind::Rational)
        == Some(true)
}
fn is_polynomial_in(e: &Basic, k: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(k),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true)
}

/// The integer exponent of a power of a sum.
fn power_of_a_sum(e: &Basic) -> Option<i64> {
    if e.is_pow() && e.args()[0].is_add() {
        return integer_of(&e.args()[1]);
    }
    None
}

/// `[p + q for p in products for q in terms]`.
fn joined(products: &[Vec<Basic>], terms: &[Vec<Basic>]) -> Vec<Vec<Basic>> {
    let mut out: Vec<Vec<Basic>> = Vec::new();
    for p in products {
        for q in terms {
            out.push(p.iter().chain(q).cloned().collect());
        }
    }
    out
}

/// `e` multiplied out into a sum of products (the lists of their factors)
/// over its sums which are not rational functions of `k`, leaving the
/// rational functions whole (`expand` would multiply the denominators out,
/// `2**k*(k + 2)` into `2**k*k + 2*2**k`); `None` beyond [`MOST_PRODUCTS`]
/// products (`_products`).
fn products(e: &Basic, k: &Basic) -> PolyResult<Option<Vec<Vec<Basic>>>> {
    if e.is_add() {
        let mut terms: Vec<Vec<Basic>> = Vec::new();
        for a in e.args() {
            let Some(found) = products(a, k)? else {
                return Ok(None);
            };
            terms.extend(found);
        }
        return Ok(if terms.len() <= MOST_PRODUCTS {
            Some(terms)
        } else {
            None
        });
    }
    if let Some(n) = power_of_a_sum(e) {
        if 1 < n && n <= 4 && !is_rational_in(&e.args()[0], k) {
            return power_products(&e.args()[0], n, k);
        }
    }
    if e.is_mul() {
        let mut out: Vec<Vec<Basic>> = vec![Vec::new()];
        for g in e.args() {
            if g.has(k) && !is_rational_in(g, k) && (g.is_add() || power_of_a_sum(g).is_some_and(|n| n > 1)) {
                let Some(found) = products(g, k)? else {
                    return Ok(None);
                };
                out = joined(&out, &found);
                if out.len() > MOST_PRODUCTS {
                    return Ok(None);
                }
            } else {
                for p in &mut out {
                    p.push(g.clone());
                }
            }
        }
        return Ok(Some(out));
    }
    Ok(Some(vec![vec![e.clone()]]))
}

/// `base**power` multiplied out (see [`products`]) (`_power_products`).
fn power_products(base: &Basic, power: i64, k: &Basic) -> PolyResult<Option<Vec<Vec<Basic>>>> {
    let Some(terms) = products(base, k)? else {
        return Ok(None);
    };
    let mut out: Vec<Vec<Basic>> = vec![Vec::new()];
    for _ in 0..power {
        out = joined(&out, &terms);
        if out.len() > MOST_PRODUCTS {
            return Ok(None);
        }
    }
    Ok(Some(out))
}

fn is_harmonic(e: &Basic) -> bool {
    e.is_function(Function::Harmonic) || e.is_function(Function::PolyGamma)
}

/// A product of factors of the summand as a [`Term`], or `None` when it is
/// not a product of harmonic numbers, polygamma functions, a rational
/// function, `w**(a*k + b)` and `1/k!` (`_parse_term`).
fn parse_term(term: &[Basic], k: &Basic) -> PolyResult<Option<Term>> {
    let mut factor_out: Basic = Basic::one();
    let mut rational: IntegerRational = constant(Basic::one());
    let mut plain: bool = false;
    let mut factors: Vec<Factor> = Vec::new();
    let mut base: Basic = Basic::one();
    let mut exponential: bool = false;
    for g in term {
        if !g.has(k) {
            factor_out = mul(&[factor_out, g.clone()])?;
            continue;
        }
        if is_harmonic(g) {
            let Some(found) = harmonic_factor(g, k)? else {
                return Ok(None);
            };
            factors.push(found);
        } else if g.is_pow() && is_harmonic(&g.args()[0]) {
            let power: Option<i64> = integer_of(&g.args()[1]).filter(|n| *n >= 1);
            let (Some(found), Some(power)) = (harmonic_factor(&g.args()[0], k)?, power) else {
                return Ok(None);
            };
            for _ in 0..power {
                factors.push(found.clone());
            }
        } else if g.is_pow() && !g.args()[0].has(k) {
            let (b, e) = (&g.args()[0], &g.args()[1]);
            let slope: Basic = crate::core::function::derivative(e, k)?;
            let offset: Basic = expand(&sub(e, &mul(&[slope.clone(), k.clone()])?)?)?;
            if !crate::core::expr::is_integer_class(&slope) || slope == Basic::zero() || offset.has(k) {
                return Ok(None);
            }
            base = mul(&[base, pow(b, &slope)?])?;
            factor_out = mul(&[factor_out, pow(b, &offset)?])?;
        } else if g.is_pow()
            && g.args()[0].is_function(Function::Factorial)
            && g.args()[1] == Basic::negative_one()
            && g.args()[0].args()[0] == *k
            && !exponential
        {
            exponential = true;
        } else if is_polynomial_in(g, k) {
            rational = rational.times(&IntegerRational::polynomial(polynomial_coefficients(g, k)?))?;
        } else if is_rational_in(g, k) {
            let (numerator, denominator) = crate::core::expr::as_numer_denom(g)?;
            let poles: Option<(Basic, OrderedMap<i64, i64>)> = if is_polynomial_in(&numerator, k) {
                integer_poles(&denominator, k)?
            } else {
                None
            };
            let Some((c, roots)) = poles else {
                plain = true;
                continue;
            };
            factor_out = div(&factor_out, &c)?;
            rational = rational.times(&IntegerRational::new(polynomial_coefficients(&numerator, k)?, &roots))?;
        } else {
            return Ok(None);
        }
    }
    let weight: Weight = if exponential {
        (WeightKind::Exponential, base)
    } else if base == Basic::one() {
        (WeightKind::One, Basic::one())
    } else if base == Basic::negative_one() {
        (WeightKind::Alternating, Basic::negative_one())
    } else {
        (WeightKind::Geometric, base)
    };
    if plain {
        return Ok(if factors.is_empty() {
            Some(Term {
                weight,
                parts: Vec::new(),
                plain: Some(mul(term)?),
                least: ANY_INDEX,
            })
        } else {
            None
        });
    }
    // the product of the factors alpha*H + beta, by monomial
    let mut expanded: Vec<(Vec<i64>, IntegerRational)> = vec![(Vec::new(), rational.scaled(&factor_out)?)];
    for factor in &factors {
        crate::timeout::check()?;
        let mut next: Vec<(Vec<i64>, IntegerRational)> = Vec::new();
        for (orders, r) in &expanded {
            let mut longer: Vec<i64> = orders.clone();
            longer.push(factor.p);
            next.push((longer, r.scaled(&factor.alpha)?));
        }
        for (orders, r) in &expanded {
            next.push((orders.clone(), r.times(&factor.beta)?));
        }
        expanded = next;
    }
    let mut parts: Vec<(Monomial, IntegerRational)> = Vec::new();
    for (mut orders, r) in expanded {
        orders.sort_unstable();
        let monomial: Monomial = match orders.as_slice() {
            [] => Monomial::One,
            [p] => Monomial::H(*p),
            [1, 1] => Monomial::HH,
            _ => return Ok(None),
        };
        parts.push((monomial, r));
    }
    let least: i64 = factors.iter().map(|f| f.least).max().unwrap_or(ANY_INDEX);
    Ok(Some(Term {
        weight,
        parts,
        plain: None,
        least,
    }))
}

/// The factor of the summand which `weight` stands for (`_weight_factor`).
fn weight_factor(weight: &Weight, k: &Basic) -> R {
    let (kind, w) = weight;
    match kind {
        WeightKind::One => Ok(Basic::one()),
        WeightKind::Exponential => div(&pow(w, k)?, &crate::functions::combinatorial::factorials::factorial(k)?),
        WeightKind::Alternating | WeightKind::Geometric => pow(w, k),
    }
}

/// `Sum(f, (k, start, oo))` by the summation of the core
/// ([`eval_sum`](super::summations::eval_sum), no cases of the parameters)
/// within a fifth of the time limit of the settings: a part of a series
/// summed here (the summation of a rational function with repeated complex
/// poles can take minutes) (`_sub_sum`).
pub(crate) fn sub_sum(f: &Basic, k: &Basic, start: i64) -> R2 {
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 5.0);
    let limits = (k.clone(), int(start), Basic::oo());
    Ok(crate::timeout::attempt_within(budget, || super::summations::eval_sum(f, &limits, false))?.flatten())
}

/// `value` when it is a single finite value of the summation (`_finite` of
/// the series of zeta values).
pub(crate) fn single_finite_value(value: Option<Basic>) -> Option<Basic> {
    let refused = |e: &Basic| {
        matches!(
            e.head(),
            Head::Sum | Head::Piecewise | Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    };
    value.filter(|v| !v.preorder().iter().any(refused))
}

/// The sum of a summand without harmonic numbers by the summation of the
/// core; `None` unless it is a single finite value (`_sum_of_rational`).
fn sum_of_rational(f: &Basic, k: &Basic, start: i64) -> R2 {
    Ok(single_finite_value(sub_sum(f, k, start)?))
}

/// The series of a monomial with a weight and a rational function
/// (`_evaluate`).
fn evaluate(weight: &Weight, monomial: Monomial, fr: &Fractions, start: i64) -> R2 {
    let (kind, w) = weight;
    match (kind, monomial) {
        (WeightKind::One, Monomial::One) => tail(fr, start),
        (WeightKind::One, Monomial::H(_)) => harmonic_tail(fr, start),
        (WeightKind::One, Monomial::T(p)) => zeta_tail_tail(fr, start, p),
        (WeightKind::One, Monomial::HH) => square_tail(fr, start),
        (WeightKind::Alternating, Monomial::One) => alternating_tail(fr, start),
        (WeightKind::Alternating, Monomial::H(p)) => alternating_harmonic_tail(fr, start, p),
        (WeightKind::Geometric, Monomial::One) => geometric_tail(fr, start, w),
        (WeightKind::Geometric, Monomial::H(p)) => geometric_harmonic_tail(fr, start, w, p),
        (WeightKind::Geometric, Monomial::HH) => geometric_square_tail(fr, start, w),
        (WeightKind::Exponential, Monomial::H(1)) => exponential_harmonic_tail(fr, start, w),
        // (T has the weight 1 only)
        (WeightKind::Alternating | WeightKind::Geometric | WeightKind::Exponential, _) => Ok(None),
    }
}

/// `groups[key] = groups[key].plus(r) if key in groups else r`.
fn add_to_group(
    groups: &mut OrderedMap<(Weight, Monomial), IntegerRational>,
    key: (Weight, Monomial),
    r: IntegerRational,
) -> PolyResult<()> {
    let sum: IntegerRational = match groups.get(&key) {
        Some(before) => before.plus(&r)?,
        None => r,
    };
    groups.insert(key, sum);
    Ok(())
}

/// `sums[key] = sums.get(key, 0) + value`.
fn add_to_sum<K: std::hash::Hash + Eq + Clone>(
    sums: &mut OrderedMap<K, Basic>,
    key: K,
    value: Basic,
) -> PolyResult<()> {
    let sum: Basic = match sums.get(&key) {
        Some(before) => add(&[before.clone(), value])?,
        None => value,
    };
    sums.insert(key, sum);
    Ok(())
}

/// `Sum(term, (k, lower, oo))` for a summand of degree at most two in
/// harmonic numbers `harmonic(k + a, p)` and polygamma functions
/// `polygamma(m, k + a)` (integer `a`), with rational coefficients in `k`
/// whose poles are integers, and a weight `1`, `(-1)**k`, `w**k` or
/// `w**k/k!` (see the module); `None` when the summand is not of this form,
/// a part of it diverges or a value is not in the tables. A symbolic `w`
/// gives the value on `Abs(w) < 1` and the sum otherwise; a number `w` with
/// `|w| >= 1` gives `None` (`harmonic_series`).
#[allow(clippy::mutable_key_type)]
pub fn harmonic_series(f: &Basic, k: &Basic, lower: &Basic) -> R2 {
    use crate::core::logic::{and_, false_, true_};
    let start: Option<i64> = integer_of(lower).filter(|l| l.abs() <= LARGEST_START);
    let Some(start) = start.filter(|_| f.preorder().iter().any(is_harmonic)) else {
        return Ok(None);
    };
    let mut groups: OrderedMap<(Weight, Monomial), IntegerRational> = OrderedMap::new();
    let mut plain: OrderedMap<Weight, Basic> = OrderedMap::new();
    let mut least: i64 = ANY_INDEX;
    let Some(terms) = products(f, k)? else {
        return Ok(None);
    };
    for t in &terms {
        crate::timeout::check()?;
        let Some(parsed) = parse_term(t, k)? else {
            return Ok(None);
        };
        least = least.max(parsed.least);
        if let Some(term) = parsed.plain {
            add_to_sum(&mut plain, parsed.weight.clone(), term)?;
        }
        for (monomial, r) in parsed.parts {
            add_to_group(&mut groups, (parsed.weight.clone(), monomial), r)?;
        }
    }
    if start < least {
        // a harmonic number at a negative integer, or a pole of polygamma, in the range
        return Ok(None);
    }
    // with the weight 1, harmonic(k, p) = zeta(p) - T_k for p >= 2 (the tail converges with more weights)
    let keys: Vec<(Weight, Monomial)> = groups.keys().cloned().collect();
    for key in keys {
        let p: i64 = match (key.0 .0, key.1) {
            (WeightKind::One, Monomial::H(p)) if p >= 2 => p,
            _ => continue,
        };
        let Some(r) = groups.remove(&key) else { continue };
        add_to_group(&mut groups, (key.0.clone(), Monomial::T(p)), r.scaled(&int(-1))?)?;
        add_to_group(&mut groups, (key.0, Monomial::One), r.scaled(&zeta_k(p)?)?)?;
    }
    let mut total: Basic = Basic::zero();
    let mut conditions: Vec<Basic> = Vec::new();
    // the weights w**k/k!: their values, and the values at w = 0 (the k = 0 term), where the closed forms with log(w)
    // are undefined
    let mut exponential: OrderedMap<Basic, Basic> = OrderedMap::new();
    let mut at_zero: OrderedMap<Basic, Basic> = OrderedMap::new();
    for ((weight, monomial), r) in groups.iter() {
        if *monomial == Monomial::One && (plain.contains_key(weight) || weight.0 == WeightKind::Exponential) {
            // summed by the summation of the core (with the terms whose poles are not integers)
            let term: Basic = mul(&[r.as_expr(k)?, weight_factor(weight, k)?])?;
            add_to_sum(&mut plain, weight.clone(), term)?;
            continue;
        }
        let fr: Fractions = r.fractions()?;
        if fr.is_zero() {
            continue;
        }
        let Some(value) = evaluate(weight, *monomial, &fr, start)? else {
            return Ok(None);
        };
        if weight.0 == WeightKind::Geometric {
            let size: Basic = crate::functions::elementary::complexes::abs_(&weight.1)?;
            let condition: Basic = crate::core::relational::lt(&size, &Basic::one())?;
            if condition == false_() {
                return Ok(None);
            }
            if condition != true_() {
                conditions.push(condition);
            }
        }
        if weight.0 == WeightKind::Exponential {
            // (a harmonic number vanishes at k = 0)
            add_to_sum(&mut exponential, weight.1.clone(), value)?;
            continue;
        }
        total = add(&[total, value])?;
    }
    for (weight, e) in plain.iter() {
        let Some(value) = sum_of_rational(e, k, start)? else {
            return Ok(None);
        };
        if weight.0 == WeightKind::Exponential {
            add_to_sum(&mut exponential, weight.1.clone(), value)?;
            if start == 0 {
                at_zero.insert(weight.1.clone(), xreplaced(e, &[(k.clone(), Basic::zero())])?);
            }
            continue;
        }
        total = add(&[total, value])?;
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    let symbolic: Vec<Basic> = exponential
        .keys()
        .filter(|w| !w.free_symbols().is_empty() && !crate::core::expr::is_false(w, Predicate::zero))
        .cloned()
        .collect();
    if symbolic.len() > 1 {
        return Ok(None);
    }
    for w in &symbolic {
        let mut parts: Vec<Basic> = vec![total.clone()];
        parts.extend(
            exponential
                .iter()
                .filter(|(v, _)| *v != w)
                .map(|(_, value)| value.clone()),
        );
        parts.extend(at_zero.get(w).cloned());
        cases.push((expand(&add(&parts)?)?, crate::core::relational::eq(w, &Basic::zero())?));
    }
    let mut parts: Vec<Basic> = vec![total];
    parts.extend(exponential.iter().map(|(_, value)| value.clone()));
    let total: Basic = expand(&add(&parts)?)?;
    if conditions.is_empty() && cases.is_empty() {
        return Ok(Some(total));
    }
    if conditions.is_empty() {
        cases.push((total, true_()));
    } else {
        cases.push((total, and_(&conditions)));
        let limit: Basic = Basic::new(Head::Tuple, vec![k.clone(), lower.clone(), Basic::oo()]);
        cases.push((super::expr_with_limits::sum_(f, &[limit])?, true_()));
    }
    Ok(Some(crate::functions::elementary::piecewise::piecewise(&cases)?))
}

/// The method of [`sum_methods`](super::sum_methods) for the series of this
/// module: [`harmonic_series`], then the series of zeta values of
/// [`zeta_value_series`](super::zetasums::zeta_value_series) (`None` at once
/// for a finite range or a summand with neither) (`euler_series_method`).
pub fn euler_series_method(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R2 {
    if !matches!(b.head(), Head::Infinity) || !crate::core::expr::is_integer_class(a) {
        return Ok(None);
    }
    let nodes: Vec<Basic> = f.preorder();
    if nodes.iter().any(is_harmonic) {
        return harmonic_series(f, i, a);
    }
    if nodes.iter().any(|e| e.is_function(Function::Zeta)) {
        return super::zetasums::zeta_value_series(f, i, a);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(e: PolyResult<Option<Basic>>) -> String {
        e.expect("no error").map_or("None".to_string(), |v| v.to_string())
    }

    #[test]
    fn values_of_the_tables() {
        assert_eq!(zeta_ones(3, 1).expect("a value").to_string(), "pi**4/360");
        assert_eq!(text(quadratic_euler_sum(2)), "17*pi**4/360");
        assert_eq!(text(alternating_euler_sum(1, 2)), "5*zeta(3)/8");
        assert_eq!(text(alternating_euler_sum(2, 2)), "None");
    }

    fn read(text: &str, k: &Basic) -> Basic {
        let parsed: Basic = crate::core::parsing::parse(text, true).expect("an expression");
        crate::core::subs::subs(&parsed, &crate::core::symbol::Symbol::new("k", &[]).0, k).expect("a substitution")
    }

    /// The examples of the docstrings of `harmonic_series` and
    /// `zeta_value_series`.
    #[test]
    fn series_of_the_docstrings() {
        let k: Basic = crate::core::symbol::Symbol::new("k", &[(Predicate::integer, true)]).0;
        let cases: [(&str, i64, &str); 14] = [
            ("harmonic(k)/(k*(k + 1))", 1, "pi**2/6"),
            ("(-1)**(k + 1)*harmonic(k)/k", 1, "-log(2)**2/2 + pi**2/12"),
            ("harmonic(k)**2/k**2", 1, "17*pi**4/360"),
            ("harmonic(k, 2)/k**3", 1, "-9*zeta(5)/2 + pi**2*zeta(3)/2"),
            ("polygamma(2, k)", 1, "-pi**2/3"),
            (
                "harmonic(k)*x**k",
                1,
                "Piecewise((-log(1 - x)/(1 - x), Abs(x) < 1), (Sum(x**k*harmonic(k), (k, 1, oo)), True))",
            ),
            ("harmonic(k)/factorial(k)", 1, "-E*Ei(-1) + EulerGamma*E"),
            (
                "harmonic(k)*x**k/factorial(k)",
                1,
                "Piecewise((0, Eq(x, 0)), (exp(x)*log(x) + exp(x)*expint(1, x) + EulerGamma*exp(x), True))",
            ),
            ("harmonic(k)/k", 1, "None"),
            ("harmonic(k)*2**k", 1, "None"),
            ("zeta(k) - 1", 2, "1"),
            ("zeta(2*k) - 1", 1, "3/4"),
            ("(-1)**k*(zeta(k) - 1)", 2, "1/2"),
            ("zeta(2*k)/4**k", 1, "1/2"),
        ];
        for (term, lower, expected) in cases {
            let found: PolyResult<Option<Basic>> = euler_series_method(&read(term, &k), &k, &int(lower), &Basic::oo());
            assert_eq!(text(found), expected, "{}", term);
        }
    }

    #[test]
    fn partial_fractions_of_integer_poles() {
        // k/((k + 1)*(k + 2)**2) = -1/(k + 1) + 1/(k + 2) + 2/(k + 2)**2
        let r: IntegerRational = IntegerRational::polynomial(vec![int(0), int(1)])
            .times(&pole(1, 1))
            .and_then(|r| r.times(&pole(2, 2)))
            .expect("a product");
        let fr: Fractions = r.fractions().expect("fractions");
        assert_eq!(fr.degree(), -1);
        assert_eq!(fr.terms, vec![((1, 1), int(-1)), ((2, 2), int(2)), ((2, 1), int(1))]);
    }

    #[test]
    fn faulhaber_of_the_squares() {
        assert_eq!(
            faulhaber(2).expect("coefficients"),
            vec![Rat::ZERO, rat(1, 6), rat(-1, 2), rat(1, 3)]
        );
    }
}
