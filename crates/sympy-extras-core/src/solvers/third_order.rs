//! Port of `sympy_extras/solvers/third_order.py`: third order linear
//! differential equations solved through second order ones, and generalized
//! hypergeometric equations of order three.
//!
//! **Symmetric squares.** The products of two solutions of a second order
//! equation `w'' + p w' + q w = 0` satisfy its symmetric square, a third order
//! equation. A monic `L = D**3 + a2 D**2 + a1 D + a0` is a symmetric square
//! exactly when (\[vH07\], (1); \[Si85\], Lemma 3.4)
//!
//! `a2'' + 6 a0 - 3 a1' + 2 a2 (a2' - a1 + 2 a2**2/9) = 0`,
//!
//! and then of `L2 = D**2 + a2/3 D - (a2'/3 - a1 + 2 a2**2/9)/4` (\[vH07\], (2)):
//! `w1**2, w1 w2, w2**2` is a basis of the solutions of `L` for a basis `w1, w2`
//! of `L2`. The second order equation is solved by
//! [`dsolve_linear`](super::linear_ode::dsolve_linear).
//!
//! **Gauge equivalence** (van Hoeij's ReduceOrder 3 -> 2 \[vH07\], simplifying
//! Singer \[Si85\]). An irreducible `L3` whose solutions are written through those
//! of second order equations is gauge equivalent to a symmetric square: an
//! operator `R = b0 + b1 D + b2 D**2` maps its solutions bijectively onto those of
//! a symmetric square `L_R`. Then the symmetric square of `L3` (order six) has an
//! exponential solution `u` (the value of the invariant quadratic form), with
//! `u**3` rational once the term `a2` of `L3` is removed by the factor
//! `exp(-Integral(a2/3))` (the characters of the possible Galois groups have
//! trivial cubes, \[vH07\] 2.1), so only the local exponents of the regular part
//! are searched. With `L` the operator of the solutions of `L3` divided by
//! `sqrt(u)`, `1` solves the symmetric square of `L`, and `R` makes `L_R` a
//! symmetric square exactly when `(b0, b1, b2)` is a point of the conic
//! (\[vH07\], (3), (4))
//!
//! `b0**2 + c b1**2 - 2 c b0 b2 + c' b1 b2 + (c''/2 + a1 c + a2 c'/2) b2**2 = 0`,
//!
//! `c = (a0'' + 7 a0' a2/3 + a0 (4 a2**2/9 + 4 a1 - a2'/3))/(a2'' + 6 a0 - 3 a1' +
//! 2 a2 (a2' - a1 + 2 a2**2/9))`,
//!
//! over `k = Q(x)` (or the field of the parameters). Completing the squares
//! (`b0 = X + c Z`, `b1 = Y - c' Z/(2 c)`, `b2 = Z`) gives `X**2 + c Y**2 + d Z**2
//! = 0` with `d = c''/2 + a1 c + a2 c'/2 - c**2 - c'**2/(4 c)`, solved by the
//! lattice method of van Hoeij and Cremona \[vHC06\] ([`conic_point`]): the
//! coefficients are made squarefree and coprime in pairs polynomials `alpha1
//! X1**2 + alpha2 X2**2 + alpha3 X3**2`; a square root `t` of `-alpha_k/alpha_j`
//! modulo each irreducible factor of `alpha_i` gives the linear conditions `X_j =
//! t X_k`, under which the form is divisible by `alpha1 alpha2 alpha3`; with the
//! degrees of `X_i` bounded so that the form has a smaller degree, a nonzero
//! solution of the linear system is a point. When the degrees of the `alpha_i` do
//! not all have the same parity the count of unknowns exceeds that of the
//! conditions by one, so a point exists; otherwise the bounds are raised by one
//! and the leading coefficients must solve the conic `sum lc(alpha_i) v_i**2 = 0`
//! over the constants ([`cone_point`](super::conics::cone_point) over `Q`). Where a
//! square root (modulo a linear factor, or at infinity) is not rational, the
//! constants are extended by it (Tsen's theorem: the conic has a point over
//! `Qbar(x)`), so `L2` may have algebraic constants. The inverse `S` of the gauge
//! transformation comes from the linear system `S R = 1` modulo `L` (\[vH07\] 1.2),
//! `R` is multiplied by a rational function so that the term in `D**2` of `L_R` is
//! small (\[vH07\] 2.3), and the solutions of `L3` are `sqrt(u)
//! exp(-Integral(a2/3)) S(w_a w_b)`, with `w''` replaced by `-p w' - q w` (so that
//! only the solutions and their first derivatives occur).
//!
//! **Generalized hypergeometric equations.** Writing `L` in `theta = t d/dt` for a
//! local variable `t = x - c` at a singular point (or `t = 1/x`), an operator with
//! two terms, `t**m (Q0(theta) + t**k Q1(theta))` with `deg Q0 = 3`, `deg Q1 = p <=
//! 3`, is the equation of `t**rho pF2(a; b; lam t**k)` (\[DLMF\] 16.8.3): for each
//! root `rho` of `Q0`, `b = 1 + (rho - rho')/k` over the two other roots, `a = (rho -
//! sigma)/k` over the roots `sigma` of `Q1`, and `lam = -lc(Q1) k**(p-3)/lc(Q0)`.
//! This gives `0F2`, `1F2`, `2F2` and `3F2` of an argument `lam (x - c)**k` or `lam
//! x**(-k)`. The three solutions form a basis when no two roots of `Q0` differ by a
//! multiple of `k` (a symbolic difference is generic, as in
//! [`special`](super::special)); otherwise (a logarithmic point) the other end of a
//! `3F2` is tried, and else nothing is returned.
//!
//! Choices (see `docs/conventions.md`, *Third order linear equations*): the
//! symmetric square is tried first, so that a basis in products of solutions of a
//! second order equation (Bessel, `2F1`, Airy, Kovacic's Liouvillian functions) is
//! preferred to the generalized hypergeometric functions (Clausen's `3F2(2a, 2b, a
//! + b; a + b + 1/2, 2a + 2b; x)` is `2F1(a, b; a + b + 1/2; x)**2`); a point of
//! the conic over `k(x)` is preferred to one with algebraic constants; the
//! solutions are generic in the parameters (the isolated values where they
//! degenerate are the business of the callers' cases, as for `dsolve_linear`).
//!
//! References: \[Si85\] M. F. Singer, Solving homogeneous linear differential
//! equations in terms of second order linear differential equations, American
//! Journal of Mathematics 107 (1985), 663-696. \[vH07\] M. van Hoeij, Solving third
//! order linear differential equations in terms of second order equations, ISSAC
//! 2007, 355-360. \[vHC06\] M. van Hoeij, J. Cremona, Solving conics over function
//! fields, Journal de Théorie des Nombres de Bordeaux 18 (2006), 595-606. \[DLMF\]
//! NIST Digital Library of Mathematical Functions, 16.8 (the differential equation
//! of the generalized hypergeometric function).

use std::collections::{BTreeMap, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, Int, Rat};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::rationalfield::{RationalField, QQ};
use crate::polys::domains::sparsefractionfield::{SparseFracElement, SparseFractionField};
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;
use crate::polys::polytools;

use super::kovacic::{failure, replaced};
use super::linear_ode::{
    binomial, dsolve_linear, equation_of, exp_integral, exponents_status, factor_list, falling, function_of,
    independent, indicial_at, indicial_at_infinity, inverse, is_rational_function, log_derivative, normal, nullspace,
    places, polynomial_gcd, polynomial_operator, product, root_multiplicities, sum, LinearOperator, UPoly,
};

type R = PolyResult<Basic>;
/// An element of the native field of rational functions.
type Frac = SparseFracElement<RationalField>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn mul(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn power(a: &Basic, n: i64) -> R {
    pow(a, &int(n))
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(a, &power(b, -1)?)
}
fn sqrt(e: &Basic) -> R {
    pow(e, &Basic::half())
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn symbol(name: &str) -> Basic {
    crate::core::symbol::Symbol::new(name, &[]).0
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn rational_of(e: &Basic) -> Option<Rat> {
    match e.head() {
        Head::Rational { value, .. } => Some(value.clone()),
        _ => None,
    }
}
fn integer_of(e: &Basic) -> Option<i64> {
    rational_of(e)
        .filter(|v| v.is_int())
        .and_then(|v| i64::try_from(&numer(&v)).ok())
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}

/// The value, `None` for what the polynomial routines raise on coefficients
/// they cannot take (`except _FAILURES`).
fn caught<T>(value: PolyResult<T>) -> PolyResult<Option<T>> {
    match value {
        Ok(v) => Ok(Some(v)),
        Err(e) if failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The value, `None` for a `ValueError` (`except ValueError`).
fn no_value_error<T>(value: PolyResult<T>) -> PolyResult<Option<T>> {
    match value {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The `n`-th derivative of a rational function, normalised (`_d`).
fn d(e: &Basic, x: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    normal(&diff(e, x, n)?)
}

/// The coefficients `[a_0, ..., a_{n-1}]` of an operator of order below `n`
/// (`_padded`).
fn padded(l: &LinearOperator, n: usize) -> Vec<Basic> {
    let mut c: Vec<Basic> = l.coefficients.clone();
    while c.len() < n {
        c.push(Basic::zero());
    }
    c
}

// ---------------------------------------------------------------------------
// operators

/// The monic operator of order three with the coefficients `[a_0, a_1, a_2,
/// a_3]`, `None` when they are not rational functions of `x` or the order is not
/// three (`_operator`).
fn operator(coefficients: &[Basic], x: &Basic) -> PolyResult<Option<LinearOperator>> {
    let mut normalised: Vec<Basic> = Vec::new();
    for c in coefficients {
        if crate::core::logic::is_boolean(c) || !is_rational_function(c, x) {
            return Ok(None);
        }
        normalised.push(normal(c)?);
    }
    let l: LinearOperator = LinearOperator::new(&normalised, x);
    if l.order() != 3 {
        return Ok(None);
    }
    Ok(Some(l.monic()?))
}

/// The operator whose solutions are `y*exp(Integral(rho))` for the solutions
/// `y` of `L` (`rho` rational): Leibniz's rule on `L(f u)/f` with `f'/f = -rho`,
/// as in [`LinearOperator::transformed`]; monic when `L` is. Over the native
/// field of rational functions ([`Functions`]), on the expressions when it does
/// not take the coefficients (`_twisted`).
fn twisted(l: &LinearOperator, rho: &Basic) -> PolyResult<LinearOperator> {
    let x: &Basic = &l.x;
    let native = (|| -> PolyResult<LinearOperator> {
        let mut exprs: Vec<Basic> = l.coefficients.clone();
        exprs.push(rho.clone());
        let f = Functions::new(&exprs, x);
        let twisted: Vec<Frac> = f.twisted(&f.all_of(&l.coefficients)?, &f.of(&normal(&neg(rho)?)?)?);
        f.linear_operator(&twisted)
    })();
    if let Some(found) = caught(native)? {
        return Ok(found);
    }
    let sigma: Basic = normal(&neg(rho)?)?;
    let mut ratios: Vec<Basic> = vec![Basic::one()];
    for i in 0..l.order() {
        let following: Basic = normal(&add(&diff(&ratios[i], x, 1)?, &mul(&sigma, &ratios[i])?)?)?;
        ratios.push(following);
    }
    let mut shifted: Vec<Basic> = vec![Basic::zero(); l.order() + 1];
    for (i, a) in l.coefficients.iter().enumerate() {
        if is_zero(a) {
            continue;
        }
        for j in 0..=i {
            shifted[j] = add(&shifted[j], &mul(&mul(&int(binomial(i, j)), a)?, &ratios[i - j])?)?;
        }
    }
    let normalised: Vec<Basic> = shifted.iter().map(normal).collect::<PolyResult<_>>()?;
    Ok(LinearOperator::new(&normalised, x))
}

/// `a2' w - a1 + 2 a2**2/9`, the bracket of \[vH07\] (1) (`w = 1`) and (2) (`w =
/// 1/3`).
fn bracket(a1: &Basic, a2: &Basic, derivative: &Basic) -> R {
    add(&sub(derivative, a1)?, &div(&mul(&int(2), &power(a2, 2)?)?, &int(9))?)
}

/// The left side of \[vH07\] (1) for a monic operator of order three: zero
/// exactly when it is a symmetric square (`_square_defect`).
fn square_defect(l: &LinearOperator) -> R {
    let x: &Basic = &l.x;
    let native = (|| -> R {
        let f = Functions::new(&l.coefficients, x);
        f.expr(&f.square_defect(&f.all_of(&l.coefficients)?)?)
    })();
    if let Some(found) = caught(native)? {
        return Ok(found);
    }
    let (a0, a1, a2) = (&l.coefficients[0], &l.coefficients[1], &l.coefficients[2]);
    let mut total: Basic = add(&d(a2, x, 2)?, &mul(&int(6), a0)?)?;
    total = sub(&total, &mul(&int(3), &d(a1, x, 1)?)?)?;
    normal(&add(
        &total,
        &mul(&mul(&int(2), a2)?, &bracket(a1, a2, &d(a2, x, 1)?)?)?,
    )?)
}

/// The monic second order operator `L_2` whose symmetric square is the monic
/// form of the third order `L`, or `None` (\[vH07\] (1), (2); \[Si85\] Lemma 3.4)
/// (`symmetric_square_root`).
pub fn symmetric_square_root(l: &LinearOperator) -> PolyResult<Option<LinearOperator>> {
    if l.order() != 3 {
        return Ok(None);
    }
    let m: LinearOperator = l.monic()?;
    let x: &Basic = &l.x;
    let f = Functions::new(&m.coefficients, x);
    let native = f.all_of(&m.coefficients).and_then(|a| f.square_root(&a));
    if let Some(root) = caught(native)? {
        return root.map(|c| f.linear_operator(&c)).transpose();
    }
    if !is_zero(&square_defect(&m)?) {
        return Ok(None);
    }
    let (a1, a2) = (&m.coefficients[1], &m.coefficients[2]);
    let inner: Basic = bracket(a1, a2, &div(&d(a2, x, 1)?, &int(3))?)?;
    let q: Basic = normal(&div(&neg(&inner)?, &int(4))?)?;
    let p: Basic = normal(&div(a2, &int(3))?)?;
    Ok(Some(LinearOperator::new(&[q, p, Basic::one()], x)))
}

/// `(L_R, S)`: the monic operator whose solutions are the images `R(y)` of the
/// solutions of `L`, and the inverse map `S` (of order below that of `L`,
/// `S(R(y)) = y`); `None` when `R` is not a bijection of the solutions (a common
/// solution of `R` and `L`). The remainders of `D**i R` modulo `L` (on the right)
/// give both: a linear relation among the first `n + 1` of them is `L_R`, and `S`
/// solves `sum s_i D**i R = 1` (\[vH07\] 1.2) (`gauge_image`).
pub fn gauge_image(l: &LinearOperator, r: &LinearOperator) -> PolyResult<Option<(LinearOperator, LinearOperator)>> {
    let x: &Basic = &l.x;
    let n: usize = l.order();
    if n < 1 {
        return Ok(None);
    }
    let m: LinearOperator = l.monic()?;
    if r.order() < n {
        let mut exprs: Vec<Basic> = m.coefficients.clone();
        exprs.extend(r.coefficients.iter().cloned());
        let f = Functions::new(&exprs, x);
        let native = (|| f.gauge(&f.all_of(&m.coefficients)?, &f.all_of(&r.coefficients)?))();
        match caught(native)? {
            Some(None) => return Ok(None),
            Some(Some((image, inverse))) => {
                return Ok(Some((f.linear_operator(&image)?, f.linear_operator(&inverse)?)));
            }
            None => {}
        }
    }
    let derivation: LinearOperator = LinearOperator::new(&[Basic::zero(), Basic::one()], x);
    let mut vectors: Vec<Vec<Basic>> = Vec::new();
    let mut remainder: LinearOperator = r.right_remainder(&m)?;
    for _ in 0..=n {
        vectors.push(padded(&remainder, n));
        remainder = derivation.mul(&remainder)?.right_remainder(&m)?;
    }
    let columns = |count: usize| -> Vec<Vec<Basic>> {
        (0..n)
            .map(|j| (0..count).map(|i| vectors[i][j].clone()).collect())
            .collect()
    };
    let Some(inverse_rows) = inverse(&columns(n))? else {
        return Ok(None);
    };
    let first: Vec<Basic> = inverse_rows
        .iter()
        .map(|row| normal(&row[0]))
        .collect::<PolyResult<_>>()?;
    let s: LinearOperator = LinearOperator::new(&first, x);
    for relation in nullspace(&columns(n + 1), n + 1)? {
        let last: &Basic = &relation[n];
        if !is_zero(last) {
            let image: Vec<Basic> = relation
                .iter()
                .map(|c| normal(&div(c, last)?))
                .collect::<PolyResult<_>>()?;
            return Ok(Some((LinearOperator::new(&image, x), s)));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// conics over Q(x): van Hoeij and Cremona's lattice method

/// `(core, root)` with `q = core*root**2` and `core` a squarefree integer
/// (`_rational_square_split`).
fn rational_square_split(q: &Rat) -> PolyResult<(Basic, Basic)> {
    let n: Int = numer(q) * denom(q);
    if n.is_zero() {
        return Ok((Basic::zero(), Basic::one()));
    }
    let mut core: Int = if crate::numbers::is_negative(&n) {
        -Int::ONE
    } else {
        Int::ONE
    };
    let mut root: Int = Int::ONE;
    for (prime, e) in crate::ntheory::factor_::factorint(&crate::numbers::abs(&n), None) {
        if e % 2 == 1 {
            core *= &prime;
        }
        for _ in 0..e / 2 {
            root *= &prime;
        }
    }
    Ok((Basic::integer(core), Basic::rational(root, denom(q))?))
}

/// `(core, root)` with `alpha = core*root**2`, `core` squarefree in `x` (and a
/// squarefree integer content), `None` when the native `sqf_list` cannot take
/// `alpha` (`_square_split`).
fn square_split(alpha: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some((content, factors)) = caught(polytools::sqf_list(alpha, std::slice::from_ref(x)))? else {
        return Ok(None);
    };
    let mut core: Basic = Basic::one();
    let mut root: Basic = Basic::one();
    for (f, m) in &factors {
        let Some(k) = integer_of(m) else {
            return Ok(None);
        };
        if k % 2 == 1 {
            core = mul(&core, f)?;
        }
        if k >= 2 {
            root = mul(&root, &power(f, k / 2)?)?;
        }
    }
    let (content_core, content_root) = match rational_of(&content) {
        Some(c) => rational_square_split(&c)?,
        None => (content, Basic::one()),
    };
    Ok(Some((expand(&mul(&content_core, &core)?)?, mul(&content_root, &root)?)))
}

fn degree(e: &Basic, x: &Basic) -> PolyResult<i64> {
    Ok(UPoly::of(e, x)?.degree())
}

/// A square root of a constant and whether it lies in the field of the
/// constants (a rational number, or a rational function of the parameters with
/// even multiplicities); `sqrt(v)` otherwise (`_constant_sqrt`).
fn constant_sqrt(v: &Basic) -> PolyResult<(Basic, bool)> {
    let v: Basic = normal(v)?;
    if rational_of(&v).is_some() {
        let r: Basic = sqrt(&v)?;
        let rational: bool = rational_of(&r).is_some();
        return Ok((r, rational));
    }
    let (num, den) = numer_denom(&v)?;
    let mut parts: Vec<Basic> = Vec::new();
    for part in [num, den] {
        let Some((content, factors)) = caught(polytools::factor_list(&part, &[]))? else {
            return Ok((sqrt(&v)?, false));
        };
        if rational_of(&content).is_none() {
            return Ok((sqrt(&v)?, false));
        }
        let root: Basic = sqrt(&content)?;
        if rational_of(&root).is_none() {
            return Ok((sqrt(&v)?, false));
        }
        let mut value: Basic = root;
        for (f, m) in &factors {
            match integer_of(m) {
                Some(k) if k % 2 == 0 => value = mul(&value, &power(f, k / 2)?)?,
                _ => return Ok((sqrt(&v)?, false)),
            }
        }
        parts.push(value);
    }
    Ok((normal(&div(&parts[0], &parts[1])?)?, true))
}

/// The inverse of `a` modulo `P` over the field of the coefficients (the
/// extended Euclidean algorithm on [`UPoly`]), `None` when they have a common
/// factor (`_inverse_mod`).
fn inverse_mod(a: &UPoly, p: &UPoly) -> PolyResult<Option<UPoly>> {
    let x: &Basic = &p.x;
    let (mut r0, mut r1) = (p.clone(), a.rem(p)?);
    let mut s0: UPoly = UPoly::new(BTreeMap::new(), x);
    let mut s1: UPoly = UPoly::new(BTreeMap::from([(0, Basic::one())]), x);
    while !r1.is_zero() {
        let (quotient, remainder) = r0.div(&r1)?;
        let product: UPoly = UPoly::of(&expand(&mul(&quotient.as_expr()?, &s1.as_expr()?)?)?, x)?;
        r0 = r1;
        r1 = remainder;
        let following: UPoly = s0.sub_poly(&product)?;
        s0 = s1;
        s1 = following;
    }
    if r0.degree() != 0 {
        return Ok(None);
    }
    Ok(Some(s0.scaled(&power(&r0.coeff(0), -1)?)?.rem(p)?))
}

/// A polynomial `t` with `t**2 = f` modulo the irreducible `p` (`f` a rational
/// function whose denominator is prime to `p`), or `None` when `f` is not a
/// square in `Q[x]/(p)` (or the norms tried are not squarefree). Trager's norm:
/// the factors `h` over `Q` of `N(U) = Res_x(p, (U + j x)**2 - f)` are reduced
/// modulo `(U + j x)**2 - f` over `Q[x]/(p)`; a remainder `alpha U + beta` with
/// `alpha` nonzero gives the root `U = -beta/alpha`, so `t = U + j x`
/// (`_sqrt_mod`).
fn sqrt_mod(f: &Basic, p: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let modulus: UPoly = UPoly::of(p, x)?;
    let (num, den) = numer_denom(&normal(f)?)?;
    let Some(inverse) = inverse_mod(&UPoly::of(&den, x)?, &modulus)? else {
        return Ok(None);
    };
    let reduced: UPoly = UPoly::of(&expand(&mul(&num, &inverse.as_expr()?)?)?, x)?.rem(&modulus)?;
    if reduced.is_zero() {
        return Ok(Some(Basic::zero()));
    }
    if reduced.degree() == 0 {
        let (root, rational) = constant_sqrt(&reduced.coeff(0))?;
        if rational {
            return Ok(Some(root));
        }
    }
    let u: Basic = dummy("U");
    for j in 0..4 {
        let shift: Basic = mul(&int(j), x)?;
        let quadratic: Basic = expand(&sub(&power(&add(&u, &shift)?, 2)?, &reduced.as_expr()?)?)?;
        let factored = polytools::resultant_expr(p, &quadratic, std::slice::from_ref(x))
            .and_then(|norm| polytools::factor_list(&norm, std::slice::from_ref(&u)));
        let Some((_, factors)) = caught(factored)? else {
            continue;
        };
        if factors.iter().any(|(_, m)| *m != Basic::one()) {
            continue;
        }
        for (h, _) in &factors {
            let root = (|| -> PolyResult<Option<UPoly>> {
                let r: UPoly = UPoly::of(h, &u)?.rem(&UPoly::of(&quadratic, &u)?)?;
                let alpha: UPoly = UPoly::of(&expand(&r.coeff(1))?, x)?.rem(&modulus)?;
                let beta: UPoly = UPoly::of(&expand(&r.coeff(0))?, x)?.rem(&modulus)?;
                if alpha.is_zero() {
                    return Ok(None);
                }
                let Some(alpha_inverse) = inverse_mod(&alpha, &modulus)? else {
                    return Ok(None);
                };
                let value: Basic = expand(&mul(&neg(&beta.as_expr()?)?, &alpha_inverse.as_expr()?)?)?;
                Ok(Some(UPoly::of(&value, x)?.rem(&modulus)?))
            })();
            let Some(s) = caught(root)?.flatten() else {
                continue;
            };
            let t: Basic = UPoly::of(&expand(&add(&s.as_expr()?, &shift)?)?, x)?
                .rem(&modulus)?
                .as_expr()?;
            let check: UPoly = UPoly::of(&expand(&power(&t, 2)?)?, x)?
                .rem(&modulus)?
                .sub_poly(&reduced)?;
            if check.is_zero() {
                return Ok(Some(t));
            }
        }
        return Ok(None);
    }
    Ok(None)
}

/// A nonzero `v` with `sum leading[i]*v[i]**2 = 0` over the constants: a rational
/// one by [`cone_point`](super::conics::cone_point) when there is one, else one
/// with a square root of a constant (`_constant_conic`).
fn constant_conic(leading: &[Basic; 3]) -> PolyResult<[Basic; 3]> {
    let rationals: Vec<Rat> = leading.iter().filter_map(rational_of).collect();
    if rationals.len() == 3 {
        let mut scale: Int = Int::ONE;
        for l in &rationals {
            scale *= denom(l);
        }
        let integer = |l: &Rat| -> Int { numer(l) * (&scale / denom(l)) };
        let form: super::conics::TernaryForm = [
            integer(&rationals[0]),
            integer(&rationals[1]),
            integer(&rationals[2]),
            Int::ZERO,
            Int::ZERO,
            Int::ZERO,
        ];
        if let Some((_, Some(point))) = no_value_error(super::conics::cone_point(&form))? {
            return Ok(point.map(Basic::integer));
        }
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (root, rational) = constant_sqrt(&div(&neg(&leading[j])?, &leading[i])?)?;
        if rational {
            let mut v: [Basic; 3] = [Basic::zero(), Basic::zero(), Basic::zero()];
            v[i] = root;
            v[j] = Basic::one();
            return Ok(v);
        }
    }
    let (root, _) = constant_sqrt(&div(&neg(&leading[1])?, &leading[0])?)?;
    Ok([root, Basic::one(), Basic::zero()])
}

/// `(alphas, scales)`: the diagonal form made polynomial, squarefree and coprime
/// in pairs, `X_i = scales[i]*X_i'` (\[vHC06\] section 2; Legendre's reduction over
/// `Q`) (`_reduced_conic`).
fn reduced_conic(alphas: &[Basic; 3], x: &Basic) -> PolyResult<Option<([Basic; 3], [Basic; 3])>> {
    let mut scales: [Basic; 3] = [Basic::one(), Basic::one(), Basic::one()];
    let mut current: [Basic; 3] = alphas.clone();
    for i in 0..3 {
        let (num, den) = numer_denom(&normal(&alphas[i])?)?;
        current[i] = expand(&mul(&num, &den)?)?;
        scales[i] = mul(&scales[i], &den)?;
    }
    for _ in 0..64 {
        for i in 0..3 {
            let Some((core, root)) = square_split(&current[i], x)? else {
                return Ok(None);
            };
            current[i] = core;
            scales[i] = normal(&div(&scales[i], &root)?)?;
        }
        let common: Basic = polynomial_gcd(&polynomial_gcd(&current[0], &current[1], x)?, &current[2], x)?;
        if common.has(x) {
            for c in current.iter_mut() {
                *c = normal(&div(c, &common)?)?;
            }
            continue;
        }
        let mut coprime: bool = true;
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let g: Basic = polynomial_gcd(&current[i], &current[j], x)?;
            if g.has(x) {
                current[i] = normal(&div(&current[i], &g)?)?;
                current[j] = normal(&div(&current[j], &g)?)?;
                current[k] = expand(&mul(&current[k], &g)?)?;
                scales[k] = mul(&scales[k], &g)?;
                coprime = false;
                break;
            }
        }
        if coprime {
            return Ok(Some((current, scales)));
        }
    }
    Ok(None)
}

/// A nonzero solution `(X, Y, Z)` of `X**2 + c*Y**2 + d*Z**2 = 0` for rational
/// functions `c, d` of `x`: rational functions over the field of the coefficients
/// when the lattice method of van Hoeij and Cremona \[vHC06\] finds such a point,
/// with the constants extended by square roots where a local condition (modulo a
/// linear factor, or at infinity) requires it; `None` when a square root modulo an
/// irreducible factor of degree two or more does not exist in its residue field,
/// or the coefficients are not taken by the polynomial routines (`conic_point`).
pub fn conic_point(c: &Basic, d: &Basic, x: &Basic) -> PolyResult<Option<[Basic; 3]>> {
    let (c, d) = (normal(c)?, normal(d)?);
    if is_zero(&c) {
        return Ok(Some([Basic::zero(), Basic::one(), Basic::zero()]));
    }
    if is_zero(&d) {
        return Ok(Some([Basic::zero(), Basic::zero(), Basic::one()]));
    }
    let Some((alphas, scales)) = caught(reduced_conic(&[Basic::one(), c.clone(), d.clone()], x))?.flatten() else {
        return Ok(None);
    };
    let Some(point) = caught(lattice_point(&alphas, x))?.flatten() else {
        return Ok(None);
    };
    let scaled = |i: usize| -> R { normal(&mul(&scales[i], &point[i])?) };
    let found: [Basic; 3] = [scaled(0)?, scaled(1)?, scaled(2)?];
    let value: Basic = add(
        &add(&power(&found[0], 2)?, &mul(&c, &power(&found[1], 2)?)?)?,
        &mul(&d, &power(&found[2], 2)?)?,
    )?;
    if !is_zero(&normal(&expand(&value)?)?) {
        return Ok(None);
    }
    Ok(Some(found))
}

/// The unknown coefficients of the three polynomials of a point: `X_i` has those
/// of `x**0, ..., x**bounds[i]` (`bounds` and `position`).
struct Unknowns {
    bounds: [i64; 3],
    offsets: [usize; 3],
    count: usize,
}

impl Unknowns {
    fn new(bounds: [i64; 3]) -> Unknowns {
        let sizes: [usize; 3] = bounds.map(|b| usize::try_from(b + 1).unwrap_or(0));
        Unknowns {
            bounds,
            offsets: [0, sizes[0], sizes[0] + sizes[1]],
            count: sizes[0] + sizes[1] + sizes[2],
        }
    }

    /// The column of the coefficient of `x**m` in `X_i`.
    fn at(&self, i: usize, m: i64) -> usize {
        self.offsets[i] + m as usize
    }
}

/// The row of the condition `X_j(beta) = t X_k(beta)` at a root `beta` of
/// `alpha_i`, `t**2 = target(beta)` (`_root_condition`).
fn root_condition(
    beta: &Basic,
    target: &Basic,
    j: usize,
    k: usize,
    unknowns: &Unknowns,
    x: &Basic,
) -> PolyResult<Vec<Basic>> {
    let (t, _) = constant_sqrt(&replaced(target, &[(x.clone(), beta.clone())])?)?;
    let mut row: Vec<Basic> = vec![Basic::zero(); unknowns.count];
    for m in 0..=unknowns.bounds[j] {
        let p: usize = unknowns.at(j, m);
        row[p] = add(&row[p], &power(beta, m)?)?;
    }
    for m in 0..=unknowns.bounds[k] {
        let p: usize = unknowns.at(k, m);
        row[p] = sub(&row[p], &mul(&t, &power(beta, m)?)?)?;
    }
    Ok(row)
}

/// `sum weights[l]*vectors[l]`, normalised.
fn combination(weights: &[Basic], values: &[&Basic]) -> R {
    let terms: Vec<Basic> = weights
        .iter()
        .zip(values)
        .map(|(w, v)| mul(w, v))
        .collect::<PolyResult<_>>()?;
    normal(&sum(&terms)?)
}

/// A nonzero zero of `sum alphas[i]*X_i**2` for polynomials which are squarefree
/// and coprime in pairs (\[vHC06\]) (`_lattice_point`).
fn lattice_point(alphas: &[Basic; 3], x: &Basic) -> PolyResult<Option<[Basic; 3]>> {
    let degrees: [i64; 3] = [degree(&alphas[0], x)?, degree(&alphas[1], x)?, degree(&alphas[2], x)?];
    let n: i64 = degrees.iter().sum();
    let parity: [i64; 3] = degrees.map(|e| e.rem_euclid(2));
    let same: bool = parity[0] == parity[1] && parity[1] == parity[2];
    // deg alpha_i X_i**2 < n (or <= n when the parities agree)
    let unknowns = Unknowns::new(degrees.map(|e| {
        if same {
            (n - e).div_euclid(2)
        } else {
            (n - e + 1).div_euclid(2) - 1
        }
    }));
    let bounds: &[i64; 3] = &unknowns.bounds;
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for i in 0..3 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        for (p, _) in factor_list(&alphas[i], x)? {
            let modulus: UPoly = UPoly::of(&p, x)?;
            if modulus.degree() < 1 {
                continue;
            }
            let target: Basic = normal(&div(&neg(&alphas[k])?, &alphas[j])?)?;
            if modulus.degree() == 1 {
                let beta: Basic = normal(&div(&neg(&modulus.coeff(0))?, &modulus.coeff(1))?)?;
                rows.push(root_condition(&beta, &target, j, k, &unknowns, x)?);
                continue;
            }
            let Some(t_poly) = sqrt_mod(&target, &p, x)? else {
                // no square root in Q[x]/(p): a point needs the constants
                // extended by the roots of p and more, refused
                return Ok(None);
            };
            let height: usize = modulus.degree() as usize;
            let mut block: Vec<Vec<Basic>> = vec![vec![Basic::zero(); unknowns.count]; height];
            for m in 0..=bounds[j] {
                let reduced: UPoly = UPoly::of(&power(x, m)?, x)?.rem(&modulus)?;
                let q: usize = unknowns.at(j, m);
                for (r, row) in block.iter_mut().enumerate() {
                    row[q] = add(&row[q], &reduced.coeff(r as i64))?;
                }
            }
            for m in 0..=bounds[k] {
                let reduced: UPoly = UPoly::of(&expand(&mul(&t_poly, &power(x, m)?)?)?, x)?.rem(&modulus)?;
                let q: usize = unknowns.at(k, m);
                for (r, row) in block.iter_mut().enumerate() {
                    row[q] = sub(&row[q], &reduced.coeff(r as i64))?;
                }
            }
            rows.extend(block);
        }
    }
    // (without rows, the unit vectors)
    let space: Vec<Vec<Basic>> = nullspace(&rows, unknowns.count)?;
    if space.is_empty() {
        return Ok(None);
    }
    let vector: Vec<Basic> = if !same {
        space[0].clone()
    } else {
        let tops: Vec<Vec<Basic>> = (0..3)
            .map(|i| {
                let t: usize = unknowns.at(i, bounds[i]);
                space.iter().map(|w| w[t].clone()).collect()
            })
            .collect();
        // a combination whose leading coefficients vanish is a strict solution
        let relations: Vec<Vec<Basic>> = nullspace(&tops, space.len())?;
        let weights: Vec<Basic> = if let Some(relation) = relations.into_iter().next() {
            relation
        } else {
            if space.len() != 3 {
                return Ok(None);
            }
            let leading: [Basic; 3] = [
                UPoly::of(&alphas[0], x)?.lc(),
                UPoly::of(&alphas[1], x)?.lc(),
                UPoly::of(&alphas[2], x)?.lc(),
            ];
            let v: [Basic; 3] = constant_conic(&leading)?;
            let Some(inverse_rows) = inverse(&tops)? else {
                return Ok(None);
            };
            inverse_rows
                .iter()
                .map(|row| combination(row, &[&v[0], &v[1], &v[2]]))
                .collect::<PolyResult<_>>()?
        };
        (0..unknowns.count)
            .map(|q| combination(&weights, &space.iter().map(|w| &w[q]).collect::<Vec<_>>()))
            .collect::<PolyResult<_>>()?
    };
    let polynomial = |i: usize| -> R {
        let terms: Vec<Basic> = (0..=bounds[i])
            .map(|m| mul(&vector[unknowns.at(i, m)], &power(x, m)?))
            .collect::<PolyResult<_>>()?;
        normal(&sum(&terms)?)
    };
    let point: [Basic; 3] = [polynomial(0)?, polynomial(1)?, polynomial(2)?];
    if point.iter().all(is_zero) {
        return Ok(None);
    }
    Ok(Some(point))
}

// ---------------------------------------------------------------------------
// the reduction

/// A third order operator `L_3` written through a second order one: the solutions
/// of `L_3` are `factor*S(w_a*w_b)` for the solutions `w_a, w_b` of
/// `second_order`, with the operator `S` of order two at most (`1` when `L_3` is a
/// symmetric square up to the factor). `factor` is `exp(Integral(rho))` written as
/// powers and an exponential, `rho` its rational logarithmic derivative
/// (`SecondOrderReduction`).
#[derive(Clone, Debug)]
pub struct SecondOrderReduction {
    pub second_order: LinearOperator,
    pub inverse_gauge: LinearOperator,
    pub rho: Basic,
}

impl SecondOrderReduction {
    /// The basis `factor*S(w_a*w_b)` of `L_3` from a basis `w` of the second order
    /// operator (`None` when the factor is not found) (`solutions`).
    pub fn solutions(&self, w: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
        let x: &Basic = &self.second_order.x;
        let factor: Basic = if is_zero(&self.rho) {
            Basic::one()
        } else {
            match exp_integral(&self.rho, x)? {
                Some(factor) => factor,
                None => return Ok(None),
            }
        };
        let (q, p) = (&self.second_order.coefficients[0], &self.second_order.coefficients[1]);
        let s: Vec<Basic> = padded(&self.inverse_gauge, 3);
        // S(F) = s0 F + s1 F' + s2 F'', F = wa wb, w'' = -p w' - q w
        let alpha: Basic = normal(&sub(&s[0], &mul(&mul(&int(2), q)?, &s[2])?)?)?;
        let beta: Basic = normal(&sub(&s[1], &mul(p, &s[2])?)?)?;
        let gamma: Basic = normal(&mul(&int(2), &s[2])?)?;
        let mut found: Vec<Basic> = Vec::new();
        for (a, b) in [(0, 0), (0, 1), (1, 1)] {
            let (wa, wb) = (&w[a], &w[b]);
            let mut terms: Vec<Basic> = Vec::new();
            if !is_zero(&alpha) {
                terms.push(mul(&mul(&alpha, wa)?, wb)?);
            }
            if !is_zero(&beta) {
                let derivative: Basic = add(&mul(&diff(wa, x, 1)?, wb)?, &mul(wa, &diff(wb, x, 1)?)?)?;
                terms.push(mul(&beta, &derivative)?);
            }
            if !is_zero(&gamma) {
                terms.push(mul(&mul(&gamma, &diff(wa, x, 1)?)?, &diff(wb, x, 1)?)?);
            }
            found.push(mul(&factor, &sum(&terms)?)?);
        }
        Ok(Some(found))
    }
}

/// `s = prod g**[c]` over the simple irreducible factors `g` of the denominator of
/// `rho` at which the residue `c` of `rho` is a rational number, `[c]` the nearest
/// integer: `rho - s'/s` has the residues `c - [c]` (\[vH07\] 2.3)
/// (`_residue_rounding`).
fn residue_rounding(rho: &Basic, x: &Basic) -> R {
    let (num, den) = numer_denom(&normal(rho)?)?;
    let polynomials = (|| Ok((UPoly::of(&num, x)?, UPoly::of(&den, x)?)))();
    let Some((num_poly, den_poly)) = no_value_error(polynomials)? else {
        return Ok(Basic::one());
    };
    if den_poly.degree() < 1 {
        return Ok(Basic::one());
    }
    let mut factors: Vec<Basic> = Vec::new();
    for (g_expr, multiplicity) in factor_list(&den, x)? {
        if multiplicity != 1 {
            continue;
        }
        let g: UPoly = UPoly::of(&g_expr, x)?;
        if g.degree() < 1 {
            continue;
        }
        let (cofactor, remainder) = den_poly.div(&g)?;
        if !remainder.is_zero() {
            continue;
        }
        let target: UPoly = num_poly.rem(&g)?;
        let product: Basic = expand(&mul(&cofactor.as_expr()?, &g.diff()?.as_expr()?)?)?;
        let unit: UPoly = UPoly::of(&normal(&product)?, x)?.rem(&g)?;
        if target.is_zero() || unit.is_zero() || target.degree() != unit.degree() {
            continue;
        }
        let c: Basic = normal(&div(&target.lc(), &unit.lc())?)?;
        let Some(value) = rational_of(&c) else {
            continue;
        };
        if !target.sub_poly(&unit.scaled(&c)?)?.is_zero() {
            continue;
        }
        let (p, q) = (numer(&value), denom(&value));
        let two: Int = Int::from(2);
        let nearest: Int = crate::numbers::div_floor(&(&two * p + &q), &(&two * &q));
        if !nearest.is_zero() {
            factors.push(pow(&g_expr, &Basic::integer(nearest))?);
        }
    }
    product(&factors)
}

/// The native field `Q(x, parameters)` of sparse rational functions (`x` its first
/// variable): the operator arithmetic of the order six symmetric square, done on
/// expressions, spends its time in `cancel` (`_Functions`).
struct Functions {
    x: Basic,
    renamed: Vec<(Basic, Basic)>,
    restored: Vec<(Basic, Basic)>,
    field: SparseFractionField<RationalField>,
}

impl Functions {
    fn new(exprs: &[Basic], x: &Basic) -> Functions {
        let mut parameters: Vec<Basic> = Vec::new();
        for e in exprs {
            for s in e.free_symbols() {
                if s.is_symbol() && s != *x && !parameters.contains(&s) {
                    parameters.push(s);
                }
            }
        }
        parameters.sort_by_cached_key(crate::core::sorting::sort_key);
        let mut names: Vec<String> = vec!["_t3x".to_string()];
        names.extend((0..parameters.len()).map(|i| format!("_t3p{}", i)));
        let symbols: Vec<Basic> = std::iter::once(x.clone()).chain(parameters).collect();
        Functions {
            x: x.clone(),
            renamed: symbols
                .iter()
                .zip(&names)
                .map(|(s, n)| (s.clone(), symbol(n)))
                .collect(),
            restored: symbols
                .iter()
                .zip(&names)
                .map(|(s, n)| (symbol(n), s.clone()))
                .collect(),
            field: SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names)),
        }
    }

    fn of(&self, e: &Basic) -> PolyResult<Frac> {
        self.field.from_expr(&replaced(e, &self.renamed)?)
    }

    fn all_of(&self, exprs: &[Basic]) -> PolyResult<Vec<Frac>> {
        exprs.iter().map(|e| self.of(e)).collect()
    }

    fn expr(&self, v: &Frac) -> R {
        replaced(&self.field.to_expr(v)?, &self.restored)
    }

    /// The operator with the coefficients as they are.
    fn linear_operator(&self, coefficients: &[Frac]) -> PolyResult<LinearOperator> {
        let c: Vec<Basic> = coefficients.iter().map(|v| self.expr(v)).collect::<PolyResult<_>>()?;
        Ok(LinearOperator::new(&c, &self.x))
    }

    fn diff(&self, v: &Frac) -> Frac {
        self.field.diff(v, 0)
    }

    /// [`twisted`] with `sigma = -rho` (`L(f u)/f` for `f'/f = sigma`) (`twisted`).
    fn twisted(&self, coefficients: &[Frac], sigma: &Frac) -> Vec<Frac> {
        let k = &self.field;
        let n: usize = coefficients.len() - 1;
        let mut ratios: Vec<Frac> = vec![k.one()];
        for i in 0..n {
            let following: Frac = k.add(&self.diff(&ratios[i]), &k.mul(sigma, &ratios[i]));
            ratios.push(following);
        }
        let mut shifted: Vec<Frac> = vec![k.zero(); n + 1];
        for (i, a) in coefficients.iter().enumerate() {
            if k.is_zero(a) {
                continue;
            }
            for l in 0..=i {
                let weighted: Frac = k.mul(&k.from_int(binomial(i, l)), a);
                shifted[l] = k.add(&shifted[l], &k.mul(&weighted, &ratios[i - l]));
            }
        }
        shifted
    }

    /// The monic symmetric square of a monic operator of order three when it has
    /// order six (`None` otherwise): the system of the monomials `y**2, y*y', y'**2,
    /// y*y'', y'*y'', y''**2` and the cyclic vector `y**2`
    /// (`linear_ode._symmetric_system`) (`symmetric_square`).
    fn symmetric_square(&self, coefficients: &[Frac]) -> PolyResult<Option<Vec<Frac>>> {
        let k = &self.field;
        let monomials: [[usize; 3]; 6] = [[2, 0, 0], [1, 1, 0], [1, 0, 1], [0, 2, 0], [0, 1, 1], [0, 0, 2]];
        let position: HashMap<[usize; 3], usize> = monomials.iter().enumerate().map(|(p, e)| (*e, p)).collect();
        let size: usize = monomials.len();
        let mut system: Vec<Vec<Frac>> = vec![vec![k.zero(); size]; size];
        for (p, e) in monomials.iter().enumerate() {
            for i in 0..3 {
                if e[i] == 0 {
                    continue;
                }
                let weight: Frac = k.from_int(e[i] as i64);
                let mut lowered: [usize; 3] = *e;
                lowered[i] -= 1;
                if i < 2 {
                    let mut raised: [usize; 3] = lowered;
                    raised[i + 1] += 1;
                    let q: usize = position[&raised];
                    system[p][q] = k.add(&system[p][q], &weight);
                } else {
                    for j in 0..3 {
                        if k.is_zero(&coefficients[j]) {
                            continue;
                        }
                        let mut raised: [usize; 3] = lowered;
                        raised[j] += 1;
                        let q: usize = position[&raised];
                        system[p][q] = k.sub(&system[p][q], &k.mul(&weight, &coefficients[j]));
                    }
                }
            }
        }
        let mut first: Vec<Frac> = vec![k.zero(); size];
        first[0] = k.one();
        let mut rows: Vec<Vec<Frac>> = vec![first];
        for step in 0..size {
            let v: &Vec<Frac> = &rows[step];
            let mut following: Vec<Frac> = Vec::new();
            for j in 0..size {
                let mut value: Frac = self.diff(&v[j]);
                for i in 0..size {
                    if !k.is_zero(&v[i]) && !k.is_zero(&system[i][j]) {
                        value = k.add(&value, &k.mul(&v[i], &system[i][j]));
                    }
                }
                following.push(value);
            }
            rows.push(following);
        }
        let transposed: Vec<Vec<Frac>> = (0..size)
            .map(|i| rows.iter().map(|row| row[i].clone()).collect())
            .collect();
        self.single_relation(&transposed, size + 1)
    }

    /// The relation among the `columns` columns with last coefficient one, `None`
    /// when there is not exactly one, or its last coefficient is zero.
    fn single_relation(&self, rows: &[Vec<Frac>], columns: usize) -> PolyResult<Option<Vec<Frac>>> {
        let k = &self.field;
        let relations: Vec<Vec<Frac>> = k.nullspace(rows, columns)?;
        if relations.len() != 1 || k.is_zero(&relations[0][columns - 1]) {
            return Ok(None);
        }
        let last: Frac = k.invert(&relations[0][columns - 1])?;
        Ok(Some(relations[0].iter().map(|c| k.mul(c, &last)).collect()))
    }

    fn rational(&self, p: i64, q: i64) -> PolyResult<Frac> {
        let k = &self.field;
        Ok(k.mul(&k.from_int(p), &k.invert(&k.from_int(q))?))
    }

    /// \[vH07\] (1): `a2'' + 6 a0 - 3 a1' + 2 a2 (a2' - a1 + 2 a2**2/9)`
    /// (`square_defect`).
    fn square_defect(&self, a: &[Frac]) -> PolyResult<Frac> {
        let k = &self.field;
        let (a0, a1, a2) = (&a[0], &a[1], &a[2]);
        let d2: Frac = self.diff(a2);
        let inner: Frac = k.add(&k.sub(&d2, a1), &k.mul(&self.rational(2, 9)?, &k.mul(a2, a2)));
        let mut total: Frac = k.add(&self.diff(&d2), &k.mul(&k.from_int(6), a0));
        total = k.sub(&total, &k.mul(&k.from_int(3), &self.diff(a1)));
        Ok(k.add(&total, &k.mul(&k.mul(&k.from_int(2), a2), &inner)))
    }

    /// \[vH07\] (2): `[q, p, 1]` of `L_2`, or `None` (`square_root`).
    fn square_root(&self, a: &[Frac]) -> PolyResult<Option<Vec<Frac>>> {
        let k = &self.field;
        if !k.is_zero(&self.square_defect(a)?) {
            return Ok(None);
        }
        let (a1, a2) = (&a[1], &a[2]);
        let third: Frac = self.rational(1, 3)?;
        let inner: Frac = k.add(
            &k.sub(&k.mul(&third, &self.diff(a2)), a1),
            &k.mul(&self.rational(2, 9)?, &k.mul(a2, a2)),
        );
        Ok(Some(vec![
            k.mul(&self.rational(-1, 4)?, &inner),
            k.mul(&third, a2),
            k.one(),
        ]))
    }

    /// `(c, c', d)` of \[vH07\] (3), (4) and of the diagonal form `X**2 + c Y**2 + d
    /// Z**2` for the monic `a` (with `1` a solution of its symmetric square, checked
    /// by `c' = 2 (a0 - a2 c)/3`); `None` when it is a symmetric square or not
    /// normalised (`conic`).
    fn conic(&self, a: &[Frac]) -> PolyResult<Option<[Frac; 3]>> {
        let k = &self.field;
        let (a0, a1, a2) = (&a[0], &a[1], &a[2]);
        let defect: Frac = self.square_defect(a)?;
        if k.is_zero(&defect) {
            return Ok(None);
        }
        let d0: Frac = self.diff(a0);
        let inner: Frac = k.add(
            &k.sub(
                &k.mul(&self.rational(4, 9)?, &k.mul(a2, a2)),
                &k.mul(&self.rational(1, 3)?, &self.diff(a2)),
            ),
            &k.mul(&k.from_int(4), a1),
        );
        let numerator: Frac = k.add(
            &k.add(&self.diff(&d0), &k.mul(&self.rational(7, 3)?, &k.mul(&d0, a2))),
            &k.mul(a0, &inner),
        );
        let c: Frac = k.mul(&numerator, &k.invert(&defect)?);
        let c1: Frac = self.diff(&c);
        let expected: Frac = k.mul(&self.rational(2, 3)?, &k.sub(a0, &k.mul(a2, &c)));
        if !k.is_zero(&k.sub(&c1, &expected)) {
            return Ok(None);
        }
        if k.is_zero(&c) {
            return Ok(Some([c, c1, k.zero()]));
        }
        let half: Frac = self.rational(1, 2)?;
        let e: Frac = k.add(
            &k.add(&k.mul(&half, &self.diff(&c1)), &k.mul(a1, &c)),
            &k.mul(&half, &k.mul(a2, &c1)),
        );
        let d: Frac = k.sub(
            &k.sub(&e, &k.mul(&c, &c)),
            &k.mul(&k.mul(&c1, &c1), &k.invert(&k.mul(&k.from_int(4), &c))?),
        );
        Ok(Some([c, c1, d]))
    }

    /// [`gauge_image`] for the monic `a` of order `n` and `R` of order below `n`: the
    /// remainders of `D**i R`, `D (sum v_i D**i) = sum (v_i' + v_{i-1}) D**i` with
    /// `D**n = -sum a_i D**i`; `None` when `R` is not a bijection of the solutions
    /// (`gauge`).
    fn gauge(&self, a: &[Frac], b: &[Frac]) -> PolyResult<Option<(Vec<Frac>, Vec<Frac>)>> {
        let k = &self.field;
        let n: usize = a.len() - 1;
        let mut start: Vec<Frac> = b.to_vec();
        while start.len() < n {
            start.push(k.zero());
        }
        let mut vectors: Vec<Vec<Frac>> = vec![start];
        for step in 0..n {
            let last: &Vec<Frac> = &vectors[step];
            let top: &Frac = &last[n - 1];
            let following: Vec<Frac> = (0..n)
                .map(|i| {
                    let derivative: Frac = self.diff(&last[i]);
                    let raised: Frac = if i == 0 {
                        derivative
                    } else {
                        k.add(&last[i - 1], &derivative)
                    };
                    k.sub(&raised, &k.mul(top, &a[i]))
                })
                .collect();
            vectors.push(following);
        }
        let augmented: Vec<Vec<Frac>> = (0..n)
            .map(|j| {
                let mut row: Vec<Frac> = (0..n).map(|i| vectors[i][j].clone()).collect();
                row.push(if j == 0 { k.from_int(-1) } else { k.zero() });
                row
            })
            .collect();
        let Some(mut inverse) = self.single_relation(&augmented, n + 1)? else {
            return Ok(None);
        };
        inverse.truncate(n);
        let transposed: Vec<Vec<Frac>> = (0..n).map(|j| vectors.iter().map(|v| v[j].clone()).collect()).collect();
        Ok(self.single_relation(&transposed, n + 1)?.map(|image| (image, inverse)))
    }

    /// The coefficients times the least common multiple of their denominators
    /// (`cleared`).
    fn cleared(&self, coefficients: &[Frac]) -> Vec<Frac> {
        let k = &self.field;
        let mut common = k.ring.one();
        for c in coefficients {
            common = k.ring.lcm(&common, &c.denom);
        }
        let factor: Frac = k.from_ring(&common);
        coefficients.iter().map(|c| k.mul(c, &factor)).collect()
    }

    /// The operator with polynomial coefficients (the denominators cleared in the
    /// field) (`operator`).
    fn operator(&self, coefficients: &[Frac]) -> PolyResult<LinearOperator> {
        self.linear_operator(&self.cleared(coefficients))
    }
}

/// One exponent of each class modulo the integers in `Z/3`, the smallest (the
/// polynomial of the ansatz takes the integer shifts) (`_cube_root_exponents`).
fn cube_root_exponents(exponents: &[Basic]) -> Vec<Rat> {
    let three: Int = Int::from(3);
    let mut values: Vec<Rat> = exponents
        .iter()
        .filter_map(rational_of)
        .filter(|r| denom(r) == Int::ONE || denom(r) == three)
        .collect();
    values.sort();
    let mut chosen: Vec<Rat> = Vec::new();
    for e in values {
        if !chosen.iter().any(|r| (&e - r).is_int()) {
            chosen.push(e);
        }
    }
    chosen
}

/// The polynomial solutions of degree at most `bound` of the operator with the
/// coefficients `M`: the images `M(x**k)` in the field and the linear system of
/// their coefficients (`_bounded_polynomial_solutions`).
fn bounded_polynomial_solutions(f: &Functions, m: &[Frac], bound: usize) -> PolyResult<Vec<Basic>> {
    let field = &f.field;
    let x: &Basic = &f.x;
    let cleared: Vec<Frac> = f.cleared(m);
    let generator: Frac = field.gens()[0].clone();
    let mut columns: Vec<UPoly> = Vec::new();
    for k in 0..=bound {
        let mut total: Frac = field.zero();
        for (i, c) in cleared.iter().enumerate() {
            if i > k || field.is_zero(c) {
                continue;
            }
            let mut weight: Int = Int::ONE;
            for j in 0..i {
                weight *= Int::from(k - j);
            }
            let weighted: Frac = field.mul(c, &field.from_integer(&weight));
            total = field.add(&total, &field.mul(&weighted, &field.pow(&generator, (k - i) as u64)));
        }
        columns.push(UPoly::of(&expand(&f.expr(&total)?)?, x)?);
    }
    let top: i64 = columns.iter().map(UPoly::degree).max().unwrap_or(-1);
    if top < 0 {
        return (0..=bound).map(|k| power(x, k as i64)).collect();
    }
    let rows: Vec<Vec<Basic>> = (0..=top)
        .map(|j| columns.iter().map(|c| c.coeff(j)).collect())
        .collect();
    nullspace(&rows, bound + 1)?
        .iter()
        .map(|vector| {
            let terms: Vec<Basic> = vector
                .iter()
                .enumerate()
                .map(|(k, v)| mul(v, &power(x, k as i64)?))
                .collect::<PolyResult<_>>()?;
            sum(&terms)
        })
        .collect()
}

/// The sums of two of three exponents, in the order of `i <= j`.
fn sums_of_two(roots: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut sums: Vec<Basic> = Vec::new();
    for i in 0..3 {
        for j in i..3 {
            sums.push(normal(&add(&roots[i], &roots[j])?)?);
        }
    }
    Ok(sums)
}

/// The exponential solutions `u` of the symmetric square of the monic `L` without
/// term in `D**2`, `u**3` rational (\[vH07\] 2.1): `u = prod (x - c)**e_c P(x)`, with
/// `e_c` in `Z/3` at the singular points `c` of `L` (`u` is analytic where `L` is
/// regular), the sums of two exponents of `L` at a regular singular point (those of
/// its symmetric square), and the degree of the polynomial `P` from the exponents at
/// infinity (sums of two again when `L` is regular singular there; those of the
/// symmetric square otherwise). The ansatz of
/// [`hyperexponential_solutions`](super::linear_ode::hyperexponential_solutions)
/// without exponential parts, with the local data of the order three operator, on
/// the native field of rational functions (`_invariant_values`).
fn invariant_values(l: &LinearOperator) -> PolyResult<Vec<Basic>> {
    let x: &Basic = &l.x;
    let f = Functions::new(&l.coefficients, x);
    let native = f.all_of(&l.coefficients).and_then(|a| f.symmetric_square(&a));
    let Some(square) = caught(native)?.flatten() else {
        return Ok(Vec::new());
    };
    let p3: LinearOperator = polynomial_operator(l)?;
    let mut l6: Option<LinearOperator> = None;
    let sixth = |known: &mut Option<LinearOperator>| -> PolyResult<LinearOperator> {
        if let Some(l6) = known {
            return Ok(l6.clone());
        }
        let l6: LinearOperator = polynomial_operator(&f.operator(&square)?)?;
        *known = Some(l6.clone());
        Ok(l6)
    };
    let mut found_places: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for (q, _) in places(p3.leading_coefficient(), x)? {
        let indicial: UPoly = indicial_at(&p3, &q)?;
        let roots: Option<Vec<Basic>> = if indicial.degree() == 3 {
            all_roots(&indicial.as_expr()?, &indicial.x)?
        } else {
            None
        };
        let sums: Vec<Basic> = match roots {
            Some(roots) => sums_of_two(&roots)?,
            None => exponents_status(&sixth(&mut l6)?, &q)?.0,
        };
        let chosen: Vec<Rat> = cube_root_exponents(&sums);
        if chosen.is_empty() {
            return Ok(Vec::new());
        }
        found_places.push((q.as_expr()?, chosen.into_iter().map(Basic::from_rational).collect()));
    }
    let at_infinity: UPoly = indicial_at_infinity(&p3)?;
    let mut degrees: Option<Vec<Basic>> = None;
    if at_infinity.degree() == 3 {
        if let Some(found) = all_roots(&at_infinity.as_expr()?, &at_infinity.x)? {
            degrees = Some(sums_of_two(&found)?);
        }
    }
    let degrees: Vec<Basic> = match degrees {
        Some(degrees) => degrees,
        None => {
            let at_infinity_6: UPoly = indicial_at_infinity(&sixth(&mut l6)?)?;
            match all_roots(&at_infinity_6.as_expr()?, &at_infinity_6.x)? {
                Some(degrees) => degrees,
                None => return Ok(Vec::new()),
            }
        }
    };
    let mut combinations: Vec<Vec<Basic>> = vec![Vec::new()];
    for (_, exponents) in &found_places {
        combinations = combinations
            .iter()
            .flat_map(|c| {
                exponents.iter().map(move |e| {
                    let mut extended: Vec<Basic> = c.clone();
                    extended.push(e.clone());
                    extended
                })
            })
            .collect();
    }
    combinations.truncate(200);
    let mut solutions: Vec<Basic> = Vec::new();
    for combination in combinations {
        let mut shifts: Vec<Basic> = Vec::new();
        for ((q, _), e) in found_places.iter().zip(&combination) {
            shifts.push(mul(e, &int(degree(q, x)?))?);
        }
        let shift: Basic = sum(&shifts)?;
        let mut bound: i64 = -1;
        for target in &degrees {
            if let Some(b) = integer_of(&normal(&sub(target, &shift)?)?) {
                bound = bound.max(b);
            }
        }
        let Ok(bound) = usize::try_from(bound) else {
            continue;
        };
        let mut factors: Vec<Basic> = Vec::new();
        let mut logarithmic: Vec<Basic> = Vec::new();
        for ((q, _), e) in found_places.iter().zip(&combination) {
            factors.push(pow(q, e)?);
            logarithmic.push(div(&mul(e, &d(q, x, 1)?)?, q)?);
        }
        let factor: Basic = product(&factors)?;
        let sigma: Basic = normal(&sum(&logarithmic)?)?;
        let polynomials = f
            .of(&sigma)
            .and_then(|sigma| bounded_polynomial_solutions(&f, &f.twisted(&square, &sigma), bound));
        for p in caught(polynomials)?.unwrap_or_default() {
            solutions.push(mul(&factor, &p)?);
        }
    }
    independent(&solutions, x)
}

/// Whether the local exponents at the rational regular singular points allow a
/// gauge equivalent symmetric square: those of the twisted symmetric square of an
/// `L_2` with exponents `alpha, beta` are `2 alpha + g, alpha + beta + g, 2 beta +
/// g`, and a gauge transformation moves each of them by an integer, so some ordering
/// `e_1, e_2, e_3` has `e_1 + e_3 - 2 e_2` an integer. `false` only when the three
/// exponents are known and no ordering does (`_exponents_allow_square`).
pub fn exponents_allow_square(l: &LinearOperator) -> PolyResult<bool> {
    let p: LinearOperator = polynomial_operator(l)?;
    for (q, _) in places(p.leading_coefficient(), &p.x)? {
        if q.degree() != 1 {
            continue;
        }
        let indicial: UPoly = indicial_at(&p, &q)?;
        if indicial.degree() != 3 {
            continue;
        }
        let Some(exponents) = all_roots(&indicial.as_expr()?, &indicial.x)? else {
            continue;
        };
        let mut refuted: bool = true;
        for (m, a, b) in [(0, 1, 2), (1, 0, 2), (2, 0, 1)] {
            let value: Basic = normal(&sub(
                &add(&exponents[a], &exponents[b])?,
                &mul(&int(2), &exponents[m])?,
            )?)?;
            if !crate::core::expr::is_false(&value, Predicate::integer) {
                refuted = false;
            }
        }
        if refuted {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `R` multiplied by a rational function `s` chosen to make the term in `D**2` of
/// `L_R` small: `L_R` twisted by `s`, `S` composed with `1/s` (`_rescaled`).
fn rescaled(image: LinearOperator, inverse: LinearOperator) -> PolyResult<(LinearOperator, LinearOperator)> {
    let x: Basic = image.x.clone();
    let s: Basic = residue_rounding(&normal(&div(&image.coefficients[2], &int(3))?)?, &x)?;
    if s == Basic::one() {
        return Ok((image, inverse));
    }
    let reciprocal: LinearOperator = LinearOperator::new(&[normal(&power(&s, -1)?)?], &x);
    Ok((twisted(&image, &log_derivative(&s, &x)?)?, inverse.mul(&reciprocal)?))
}

/// A measure of a second order operator: the degrees of the numerators and
/// denominators of its coefficients (`_size`).
fn size(l2: &LinearOperator) -> PolyResult<i64> {
    let mut total: i64 = 0;
    for c in &l2.coefficients {
        let (num, den) = numer_denom(&normal(c)?)?;
        for part in [num, den] {
            total += no_value_error(degree(&part, &l2.x))?.map_or(100, |k| k.max(0));
        }
    }
    Ok(total)
}

/// The points `(b_0, b_1, b_2)` of the conic (3) from a point of the diagonal form
/// `X**2 + c Y**2 + d Z**2` and its sign changes `(+-X, +-Y, Z)` (different gauge
/// transformations, among which the one with the smallest `L_2` is taken, \[vH07\]
/// 2.4) (`_conic_candidates`).
fn conic_candidates(c: &Basic, d_: &Basic, x: &Basic) -> PolyResult<Vec<[Basic; 3]>> {
    let c1: Basic = d(c, x, 1)?;
    if is_zero(c) {
        return Ok(vec![[Basic::zero(), Basic::one(), Basic::zero()]]);
    }
    let Some([px, py, pz]) = conic_point(c, d_, x)? else {
        return Ok(Vec::new());
    };
    let mut found: Vec<[Basic; 3]> = Vec::new();
    for (sx, sy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let b0: Basic = normal(&add(&mul(&int(sx), &px)?, &mul(c, &pz)?)?)?;
        let shift: Basic = div(&mul(&c1, &pz)?, &mul(&int(2), c)?)?;
        let b1: Basic = normal(&sub(&mul(&int(sy), &py)?, &shift)?)?;
        let b: [Basic; 3] = [b0, b1, pz.clone()];
        if b.iter().all(is_zero) {
            continue;
        }
        found.push(b);
    }
    Ok(found)
}

/// \[vH07\] ReduceOrder 3 -> 2 for a monic `L3` which is not a symmetric square: the
/// exponential solutions `u` of the symmetric square of the normalised operator, the
/// conic of each, its points and the gauge transformations they give; of those which
/// make `L_R` a symmetric square (checked), the one with the smallest `L_2`. The
/// coefficients must be rational functions over `Q` and the parameters (the native
/// field of [`Functions`]) (`_gauge_reduction`).
fn gauge_reduction(l3: &LinearOperator) -> PolyResult<Option<SecondOrderReduction>> {
    let x: &Basic = &l3.x;
    if !exponents_allow_square(l3)? {
        return Ok(None);
    }
    let f = Functions::new(&l3.coefficients, x);
    let Some(a) = caught(f.all_of(&l3.coefficients))? else {
        return Ok(None);
    };
    let k = &f.field;
    let a2: &Basic = &l3.coefficients[2];
    let normalised: Vec<Frac> = f.twisted(&a, &k.mul(&f.rational(-1, 3)?, &a[2]));
    for u in invariant_values(&f.linear_operator(&normalised)?)? {
        let r: Basic = log_derivative(&u, x)?;
        if !is_rational_function(&r, x) {
            continue;
        }
        let native = (|| -> PolyResult<(Vec<Frac>, Option<[Frac; 3]>)> {
            let l: Vec<Frac> = f.twisted(&normalised, &k.mul(&f.rational(1, 2)?, &f.of(&r)?));
            let conic = f.conic(&l)?;
            Ok((l, conic))
        })();
        let Some((l, Some([c, _, d_]))) = caught(native)? else {
            continue;
        };
        let candidates: Vec<[Basic; 3]> = conic_candidates(&f.expr(&c)?, &f.expr(&d_)?, x)?;
        let source: LinearOperator = f.linear_operator(&l)?;
        let mut best: Option<SecondOrderReduction> = None;
        let mut seen: Vec<LinearOperator> = Vec::new();
        for b in &candidates {
            let gauge: LinearOperator = LinearOperator::new(b, x).primitive()?;
            let mut known: bool = false;
            for other in &seen {
                if other.equals(&gauge)? {
                    known = true;
                    break;
                }
            }
            if known {
                continue;
            }
            seen.push(gauge.clone());
            let Some((image, inverse)) = gauge_image(&source, &gauge)? else {
                continue;
            };
            let (image, inverse) = rescaled(image, inverse)?;
            let Some(second) = symmetric_square_root(&image)? else {
                continue;
            };
            let smaller: bool = match &best {
                None => true,
                Some(found) => size(&second)? < size(&found.second_order)?,
            };
            if smaller {
                best = Some(SecondOrderReduction {
                    second_order: second,
                    inverse_gauge: inverse,
                    rho: normal(&sub(&div(&r, &int(2))?, &div(a2, &int(3))?)?)?,
                });
            }
        }
        if best.is_some() {
            return Ok(best);
        }
    }
    Ok(None)
}

/// The reduction of a symmetric square to its root.
fn square_reduction(root: LinearOperator) -> SecondOrderReduction {
    let identity: LinearOperator = LinearOperator::new(&[Basic::one()], &root.x);
    SecondOrderReduction {
        second_order: root,
        inverse_gauge: identity,
        rho: Basic::zero(),
    }
}

/// The third order equation `a_3 y''' + a_2 y'' + a_1 y' + a_0 y = 0`
/// (`coefficients = [a_0, a_1, a_2, a_3]`, rational functions of `x`) written through
/// a second order one: a symmetric square (\[vH07\] case (1)), or gauge equivalent to
/// one (case (3), van Hoeij's ReduceOrder); `None` when neither is found
/// (`reduce_to_second_order`).
pub fn reduce_to_second_order(coefficients: &[Basic], x: &Basic) -> PolyResult<Option<SecondOrderReduction>> {
    let Some(l3) = operator(coefficients, x)? else {
        return Ok(None);
    };
    if let Some(root) = symmetric_square_root(&l3)? {
        return Ok(Some(square_reduction(root)));
    }
    gauge_reduction(&l3)
}

/// A basis of the solutions of a second order operator, by [`dsolve_linear`]
/// (`_second_order_basis`).
fn second_order_basis(l2: &LinearOperator) -> PolyResult<Option<Vec<Basic>>> {
    let y: Basic = function_of("y", &l2.x)?;
    let found: Vec<Basic> = dsolve_linear(&equation_of(l2)?, &y, true, true, false)?;
    Ok(Some(independent(&found, &l2.x)?).filter(|found| found.len() == 2))
}

// ---------------------------------------------------------------------------
// generalized hypergeometric equations

/// `L = sum_j t**j Q_j(theta_t)` (up to a factor) for the local variable `t = x -
/// c`, or `t = 1/x` when `c` is `None` (`theta_x = -theta_t`): `t**i D**i` is the
/// falling factorial of `theta` (`_theta_terms`).
fn theta_terms(l: &LinearOperator, c: Option<&Basic>, theta: &Basic) -> PolyResult<BTreeMap<i64, Basic>> {
    let x: &Basic = &l.x;
    let p: LinearOperator = l.primitive()?;
    let t: Basic = dummy("t");
    let mut terms: BTreeMap<i64, Basic> = BTreeMap::new();
    for (i, a) in p.coefficients.iter().enumerate() {
        if is_zero(a) {
            continue;
        }
        let order: i64 = i as i64;
        // a_i(t + c) t**(-i) [theta]_i, or
        // a_i(x) x**(-i) [theta_x]_i, x**k = t**(-k), theta_x = -theta_t
        let (polynomial, factorial, sign): (UPoly, Basic, i64) = match c {
            Some(c) => {
                let shifted: Basic = expand(&replaced(a, &[(x.clone(), add(&t, c)?)])?)?;
                (UPoly::of(&shifted, &t)?, falling(theta, i)?, 1)
            }
            None => (UPoly::of(a, x)?, falling(&neg(theta)?, i)?, -1),
        };
        for (k, coefficient) in &polynomial.terms {
            let key: i64 = sign * (k - order);
            let current: Basic = terms.get(&key).cloned().unwrap_or_else(Basic::zero);
            terms.insert(key, add(&current, &mul(coefficient, &factorial)?)?);
        }
    }
    let mut result: BTreeMap<i64, Basic> = BTreeMap::new();
    for (j, q) in terms {
        let q: Basic = expand(&q)?;
        if !is_zero(&q) {
            result.insert(j, q);
        }
    }
    Ok(result)
}

/// The roots of a polynomial with their multiplicities, `None` when some are not
/// found (`_all_roots`).
fn all_roots(q: &Basic, theta: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let polynomial: UPoly = UPoly::of(q, theta)?;
    let mut roots: Vec<Basic> = Vec::new();
    for (r, m) in root_multiplicities(&polynomial)? {
        roots.extend(std::iter::repeat(r).take(m));
    }
    Ok(Some(roots).filter(|roots| roots.len() as i64 == polynomial.degree()))
}

/// Whether `(a - b)/k` is known to be an integer (`_congruent`).
fn congruent(a: &Basic, b: &Basic, k: i64) -> PolyResult<bool> {
    let quotient: Basic = normal(&div(&sub(a, b)?, &int(k))?)?;
    Ok(crate::core::expr::is_true(&quotient, Predicate::integer))
}

/// The basis `t**rho pF2(a; b; lam t**k)` of an operator with two terms in `theta`
/// at the point `c` (`None`: infinity) (`_hypergeometric_at`).
fn hypergeometric_at(l: &LinearOperator, c: Option<&Basic>) -> PolyResult<Option<Vec<Basic>>> {
    let x: &Basic = &l.x;
    let theta: Basic = dummy("theta");
    let terms: Vec<(i64, Basic)> = theta_terms(l, c, &theta)?.into_iter().collect();
    let [(low, lowest), (high, highest)] = terms.as_slice() else {
        return Ok(None);
    };
    let k: i64 = high - low;
    let q0: UPoly = UPoly::of(lowest, &theta)?;
    let q1: UPoly = UPoly::of(highest, &theta)?;
    if q0.degree() != 3 || q1.degree() > 3 {
        return Ok(None);
    }
    let rhos: Option<Vec<Basic>> = all_roots(lowest, &theta)?;
    let sigmas: Option<Vec<Basic>> = if q1.degree() > 0 {
        all_roots(highest, &theta)?
    } else {
        Some(Vec::new())
    };
    let (Some(rhos), Some(sigmas)) = (rhos, sigmas) else {
        return Ok(None);
    };
    for i in 0..3 {
        for j in i + 1..3 {
            if congruent(&rhos[i], &rhos[j], k)? {
                return Ok(None);
            }
        }
    }
    let scale: Basic = power(&int(k), q1.degree() - 3)?;
    let lam: Basic = normal(&div(&mul(&neg(&q1.lc())?, &scale)?, &q0.lc())?)?;
    let local: Basic = match c {
        Some(c) => sub(x, c)?,
        None => power(x, -1)?,
    };
    let argument: Basic = mul(&lam, &power(&local, k)?)?;
    let mut found: Vec<Basic> = Vec::new();
    for (i, rho) in rhos.iter().enumerate() {
        let upper: Vec<Basic> = sigmas
            .iter()
            .map(|sigma| normal(&div(&sub(rho, sigma)?, &int(k))?))
            .collect::<PolyResult<_>>()?;
        let lower: Vec<Basic> = rhos
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, other)| normal(&add(&Basic::one(), &div(&sub(rho, other)?, &int(k))?)?))
            .collect::<PolyResult<_>>()?;
        let series: Basic = crate::functions::special::hyper::hyper(&upper, &lower, &argument)?;
        found.push(mul(&pow(&local, rho)?, &series)?);
    }
    Ok(Some(found))
}

/// A basis of solutions `(x - c)**rho pF2(a; b; lam*(x - c)**k)` (or in `1/x`) of a
/// third order equation which is a generalized hypergeometric equation (\[DLMF\]
/// 16.8.3) for `p <= 3` in a local variable at a singular point or at infinity, or
/// `None` (`coefficients = [a_0, a_1, a_2, a_3]`) (`hypergeometric_third_order`).
pub fn hypergeometric_third_order(coefficients: &[Basic], x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(l) = operator(coefficients, x)? else {
        return Ok(None);
    };
    let leading: Basic = l.primitive()?.coefficients[3].clone();
    let roots = UPoly::of(&leading, x).and_then(|p| root_multiplicities(&p));
    let mut points: Vec<Basic> = no_value_error(roots)?
        .unwrap_or_default()
        .into_iter()
        .map(|(r, _)| r)
        .collect();
    points.sort_by_cached_key(crate::core::sorting::sort_key);
    if !points.contains(&Basic::zero()) {
        points.push(Basic::zero());
    }
    for c in points.iter().map(Some).chain(std::iter::once(None)) {
        let found: Option<Vec<Basic>> = hypergeometric_at(&l, c)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------

/// A basis of the solutions of `a_3 y''' + a_2 y'' + a_1 y' + a_0 y = 0`
/// (`coefficients = [a_0, a_1, a_2, a_3]`, rational functions of `x`) through a
/// second order equation or a generalized hypergeometric function, or `None`:
///
/// 1. a symmetric square: products of the solutions of the second order equation
///    (\[vH07\] case (1));
/// 2. a generalized hypergeometric equation `0F2`, `1F2`, `2F2`, `3F2`
///    ([`hypergeometric_third_order`]);
/// 3. an equation gauge equivalent to a symmetric square (van Hoeij's ReduceOrder,
///    \[vH07\] case (3)).
///
/// The second order equations are solved by [`dsolve_linear`]; the solutions are
/// generic in the parameters (`third_order_solutions`).
pub fn third_order_solutions(coefficients: &[Basic], x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(l3) = operator(coefficients, x)? else {
        return Ok(None);
    };
    let root: Option<LinearOperator> = symmetric_square_root(&l3)?;
    let is_square: bool = root.is_some();
    if let Some(root) = root {
        if let Some(basis) = second_order_basis(&root)? {
            let found: Option<Vec<Basic>> = square_reduction(root).solutions(&basis)?;
            if found.is_some() {
                return Ok(found);
            }
        }
    }
    let hypergeometric: Option<Vec<Basic>> = hypergeometric_third_order(coefficients, x)?;
    if hypergeometric.is_some() || is_square {
        return Ok(hypergeometric);
    }
    let Some(reduction) = gauge_reduction(&l3)? else {
        return Ok(None);
    };
    match second_order_basis(&reduction.second_order)? {
        Some(basis) => reduction.solutions(&basis),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn operator_of(coefficients: &[Basic], x: &Basic) -> LinearOperator {
        LinearOperator::new(coefficients, x)
    }

    fn texts(l: &LinearOperator) -> Vec<String> {
        l.coefficients.iter().map(|c| c.to_string()).collect()
    }

    /// Airy's equation, its symmetric square and the operator of the derivatives.
    #[test]
    fn airy() {
        let x: Basic = symbol("x");
        let airy: LinearOperator = operator_of(&[neg(&x).unwrap(), int(0), int(1)], &x);
        let square: LinearOperator = airy.symmetric_power(2).unwrap();
        assert_eq!(
            texts(&symmetric_square_root(&square).unwrap().unwrap()),
            ["-x", "0", "1"]
        );
        let cube_roots: LinearOperator = operator_of(&[int(1), int(0), int(0), int(1)], &x);
        assert!(symmetric_square_root(&cube_roots).unwrap().is_none());
        let derivation: LinearOperator = operator_of(&[int(0), int(1)], &x);
        let (image, inverse) = gauge_image(&airy, &derivation).unwrap().unwrap();
        assert_eq!(texts(&image), ["-x", "-1/x", "1"]);
        assert_eq!(texts(&inverse), ["0", "1/x"]);
        // a common solution: D - 1 and D**2 - 1 share exp(x)
        let l: LinearOperator = operator_of(&[int(-1), int(0), int(1)], &x);
        let r: LinearOperator = operator_of(&[int(-1), int(1)], &x);
        assert!(gauge_image(&l, &r).unwrap().is_none());
    }

    /// A conic with a rational point, and one without (`-x` is not a square modulo
    /// `x**2 + 1`).
    #[test]
    fn conics() {
        let x: Basic = symbol("x");
        let ratio: Basic = div(&sub(&x, &int(1)).unwrap(), &x).unwrap();
        let d_: Basic = mul(&int(48), &power(&ratio, 2).unwrap()).unwrap();
        let point: Vec<String> = conic_point(&int(-12), &d_, &x)
            .unwrap()
            .unwrap()
            .iter()
            .map(|e| e.to_string())
            .collect();
        assert_eq!(point, ["0", "1/2", "x/(4*x - 4)"]);
        let refused: Basic = sub(&neg(&power(&x, 2).unwrap()).unwrap(), &int(1)).unwrap();
        assert!(conic_point(&x, &refused, &x).unwrap().is_none());
    }

    /// `y''' = y` through `0F2`, and the residue classes of the exponents.
    #[test]
    fn hypergeometric() {
        let x: Basic = symbol("x");
        let found: Vec<String> = hypergeometric_third_order(&[int(-1), int(0), int(0), int(1)], &x)
            .unwrap()
            .unwrap()
            .iter()
            .map(|e| e.to_string())
            .collect();
        assert_eq!(
            found,
            [
                "x**2*hyper((), (4/3, 5/3), x**3/27)",
                "x*hyper((), (2/3, 4/3), x**3/27)",
                "hyper((), (1/3, 2/3), x**3/27)"
            ]
        );
        let third = |p: i64| Basic::rational(Int::from(p), Int::from(3)).unwrap();
        let chosen: Vec<Rat> = cube_root_exponents(&[third(4), int(2), third(1), int(-1), Basic::half()]);
        let expected: Vec<Rat> = [int(-1), third(1)].iter().filter_map(rational_of).collect();
        assert_eq!(chosen, expected);
    }
    /// The answers of the Python function: a symmetric square (Clausen's formula),
    /// generalized hypergeometric equations, van Hoeij's example (ISSAC 2007, 2.3), the
    /// square of Legendre's equation of degree 1/3 mapped by `(x**2 - 1) D + x`, and an
    /// equation whose exponents allow no reduction.
    #[test]
    fn solutions_of_the_reference() {
        let x: Basic = symbol("x");
        let cases: [(&[&[i64]], &str); 6] = [
            // clausen
            (
                &[&[-2], &[18, -58], &[0, 54, -81], &[0, 0, 18, -18]],
                "hyper((1/6, 1/3), (1,), x)**2, sqrt(1 - x)*hyper((1/6, 1/3), (1,), x)*hyper((2/3, 5/6), (3/2,), 1 - x), (1 - x)*hyper((2/3, 5/6), (3/2,), 1 - x)**2",
            ),
            // 3F2
            (
                &[&[-35], &[48, -2065], &[0, 1248, -3430], &[0, 0, 840, -840]],
                "x**(4/5)*hyper((21/20, 17/15, 13/10), (38/35, 9/5), x), x**(5/7)*hyper((27/28, 22/21, 17/14), (32/35, 12/7), x), hyper((1/4, 1/3, 1/2), (1/5, 2/7), x)",
            ),
            // 1F2_quadratic
            (
                &[&[0, -6], &[10, 0, -15], &[0, 50], &[0, 0, 15]],
                "hyper((-3/10,), (1/6, 1/2), x**2/4)/x, x**(2/3)*hyper((8/15,), (4/3, 11/6), x**2/4), hyper((1/5,), (2/3, 3/2), x**2/4)",
            ),
            // van_hoeij
            (
                &[&[0, 12], &[4, -12, 24, -16], &[0, -1], &[0, 0, -1, 1]],
                "x*(1 - x)*exp(-4*x)*hyper((1/2,), (2,), 4*x)**2/12 - x*(-2*x*exp(-2*x)*hyper((1/2,), (2,), 4*x) + x*exp(-2*x)*hyper((3/2,), (3,), 4*x) + exp(-2*x)*hyper((1/2,), (2,), 4*x))*exp(-2*x)*hyper((1/2,), (2,), 4*x)/12, -x*(2*exp(2*x)*meijerg(((), (1/2,)), ((0, 1), ()), 4*x) - exp(2*x)*meijerg(((), (1/2,)), ((1, 1), ()), 4*x)/x)*exp(-2*x)*hyper((1/2,), (2,), 4*x)/24 + (1 - x)*hyper((1/2,), (2,), 4*x)*meijerg(((), (1/2,)), ((0, 1), ()), 4*x)/12 - (-2*x*exp(-2*x)*hyper((1/2,), (2,), 4*x) + x*exp(-2*x)*hyper((3/2,), (3,), 4*x) + exp(-2*x)*hyper((1/2,), (2,), 4*x))*exp(2*x)*meijerg(((), (1/2,)), ((0, 1), ()), 4*x)/24, -(2*exp(2*x)*meijerg(((), (1/2,)), ((0, 1), ()), 4*x) - exp(2*x)*meijerg(((), (1/2,)), ((1, 1), ()), 4*x)/x)*exp(2*x)*meijerg(((), (1/2,)), ((0, 1), ()), 4*x)/12 + (1 - x)*exp(4*x)*meijerg(((), (1/2,)), ((0, 1), ()), 4*x)**2/(12*x)",
            ),
            // gauged_legendre
            (
                &[&[-34, 0, -50], &[0, 34, 0, 2], &[-9, 0, -36, 0, 45], &[0, 9, 0, -18, 0, 9]],
                "-x*(1 - x)*(x + 1)*legendre(1/3, x)**2/(9*x**2 - 9) + 2*sqrt(1 - x)*sqrt(x + 1)*(sqrt(1 - x)*sqrt(x + 1)*(x*legendre(1/3, x) - legendre(-2/3, x))/(3*(x**2 - 1)) + sqrt(1 - x)*legendre(1/3, x)/(2*sqrt(x + 1)) - sqrt(x + 1)*legendre(1/3, x)/(2*sqrt(1 - x)))*legendre(1/3, x)/9, -x*(1 - x)*hyper((4/3, 4/3), (8/3,), 2/(x + 1))*legendre(1/3, x)/((x + 1)**(1/3)*(9*x**2 - 9)) + sqrt(1 - x)*sqrt(x + 1)*(-5*sqrt(1 - x)*hyper((4/3, 4/3), (8/3,), 2/(x + 1))/(6*(x + 1)**(11/6)) - 4*sqrt(1 - x)*hyper((7/3, 7/3), (11/3,), 2/(x + 1))/(3*(x + 1)**(17/6)) - hyper((4/3, 4/3), (8/3,), 2/(x + 1))/(2*sqrt(1 - x)*(x + 1)**(5/6)))*legendre(1/3, x)/9 + sqrt(1 - x)*(sqrt(1 - x)*sqrt(x + 1)*(x*legendre(1/3, x) - legendre(-2/3, x))/(3*(x**2 - 1)) + sqrt(1 - x)*legendre(1/3, x)/(2*sqrt(x + 1)) - sqrt(x + 1)*legendre(1/3, x)/(2*sqrt(1 - x)))*hyper((4/3, 4/3), (8/3,), 2/(x + 1))/(9*(x + 1)**(5/6)), -x*(1 - x)*hyper((4/3, 4/3), (8/3,), 2/(x + 1))**2/((x + 1)**(5/3)*(9*x**2 - 9)) + 2*sqrt(1 - x)*(-5*sqrt(1 - x)*hyper((4/3, 4/3), (8/3,), 2/(x + 1))/(6*(x + 1)**(11/6)) - 4*sqrt(1 - x)*hyper((7/3, 7/3), (11/3,), 2/(x + 1))/(3*(x + 1)**(17/6)) - hyper((4/3, 4/3), (8/3,), 2/(x + 1))/(2*sqrt(1 - x)*(x + 1)**(5/6)))*hyper((4/3, 4/3), (8/3,), 2/(x + 1))/(9*(x + 1)**(5/6))",
            ),
            // refused
            (
                &[&[-10, -10], &[4], &[0, 23], &[0, 0, 10]],
                "None",
            ),
        ];
        for (rows, expected) in cases {
            let coefficients: Vec<Basic> = rows
                .iter()
                .map(|row| {
                    let terms: Vec<Basic> = row
                        .iter()
                        .enumerate()
                        .map(|(k, c)| mul(&int(*c), &power(&x, k as i64).unwrap()).unwrap())
                        .collect();
                    sum(&terms).unwrap()
                })
                .collect();
            let found: Option<Vec<Basic>> = third_order_solutions(&coefficients, &x).unwrap();
            let shown: String = found.map_or("None".to_string(), |v| {
                v.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")
            });
            assert_eq!(shown, expected);
        }
    }
}
