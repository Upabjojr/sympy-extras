//! Port of `sympy_extras/integrals/risch/mixed_primitive.py`.
//!
//! Radicals over a tower whose top is an inverse trigonometric or hyperbolic function: the
//! integrands with `asin(v)`, `acos(v)`, `asinh(v)`, `acosh(v)` (`asec`, `acsc`, `asech`,
//! `acsch`) of one Moebius function `v` of `x`, and radicals whose radicands mix `x` with
//! these functions (`sqrt(x + asin(x))`, `(acosh(x) + x)**(1/3)`), or square roots dependent
//! on the one of the conic through a locally constant sign (`sqrt(x**2 - 1)` next to
//! `acosh(x)`, whose derivative has `sqrt(x - 1)*sqrt(x + 1)`).
//!
//! **The change of variable.** The functions of one conic ([`super::arcs`]) are logarithms
//! over the field `\mathbb{Q}(x, r)` of the square root `r` of the conic, which a rational
//! parametrisation `x = X(p)`, `r = Q(p)` makes the rational function field
//! `\mathbb{Q}(p)`: `asin(v) == 2*atan(p)`, `asinh(v) == log(p)`, `acosh(v) == log(p)`,
//! identities of the principal branches (see [`super::arcs`]). The integrand `f(x)` becomes
//! `g(p) = f(X(p)) X'(p)`, rational in `p`, in the transcendental generator `atan(p)` or
//! `log(p)` and in the radicals of the integrand, whose radicands are now rational functions
//! of `p` and of the generator: a radical over a transcendental tower, which
//! [`super::radical_tower`] decides (the components in the powers of the radical, a Risch
//! differential equation for each, the residues and units of the curve over `K[t]`;
//! \[Bronstein90\], \[Risch\]). The change of variable is a decision procedure: `x
//! \leftrightarrow p` is algebraic, so `\int f\,dx = G(p(x))` is elementary if and only if
//! `\int g\,dp = G(p)` is (elementary functions are closed under composition with algebraic
//! functions), and a `NonElementaryIntegral` of `g` is one of `f`. A radical `B**(k/n)` of
//! the integrand becomes `B(X(p), ...)**(k/n)`, whose value at `p = p(x)` is that of the
//! user's radical (the radicand takes the same value), and the antiderivative is written
//! back by `arcs::Back`: the rational functions of `p` reduced modulo `r^2 = R(x)`, the
//! generator through the user's function and the radicals of the answer through their
//! radicands written back the same way.
//!
//! **Dependent square roots.** A square root `sqrt(B)` with `B = \lambda R`, `R = r^2` the
//! radicand of the conic and `\lambda` a rational number, is `sigma*sqrt(lambda)*r` with
//! `sigma = sqrt(B)/(sqrt(lambda)*r)`, `sigma**2 == 1`: `sigma` is locally constant (`1` for
//! `x > 1`, `-1` for `x < -1` with `sqrt(x**2 - 1)` and the `r = sqrt(x - 1)*sqrt(x + 1)` of
//! `acosh(x)`), and `1` everywhere for `\lambda > 0` on the circle and the conic of `asinh`
//! (`(lambda*R)**(1/2) == lambda**(1/2)*R**(1/2)` for the principal roots), where nothing is
//! needed. The integrand is `g_0 + \sigma g_1` with `g_0`, `g_1` free of `sigma`; since
//! `sigma` is constant wherever the radicals are analytic, `\int g_0 + \sigma \int g_1` is an
//! antiderivative. When one component has no elementary integral and the other has one, `f`
//! has none on every region where `sigma` is constant (\[Liouville\]: the integral of `g_0
//! \pm g_1` minus the elementary one of the other component would be elementary); when both
//! have none, `g_0 + g_1` and `g_0 - g_1` (the integrand where `sigma` is `1`, respectively
//! `-1`) are integrated again, and the verdict is given only when neither has an elementary
//! integral.
//!
//! What is not done (`None`): several conics, arguments which are not Moebius functions of
//! `x` over the rationals, parameters, square roots of `x` dependent on the conic's through
//! two different signs (`sqrt(x**2 - 1)` and `sqrt(1 - x**2)` next to `acosh(x)`), radicals
//! of `x` which the Risch algorithm in `p` does not decide (`sqrt(x)*sqrt(x + asin(x))`:
//! `sqrt(x)` makes an elliptic curve in `p`), and the cases which [`super::radical_tower`]
//! refuses.
//!
//! Behaviour decisions (also in `docs/conventions.md`): the antiderivative is written
//! through the user's functions and radicals, the locally constant `sigma` through its value
//! `sqrt(B)/(sqrt(lambda)*r)` (so `1/(sqrt(x**2 - 1)*sqrt(acosh(x)))` integrates to
//! `2*sqrt(x**2 - 1)*sqrt(acosh(x))/(sqrt(x - 1)*sqrt(x + 1))`, right on both sides of the
//! cut `[-1, 1]`, where `sigma` is `1` and `-1`).
//!
//! # References
//!
//! - \[Bronstein90\] M. Bronstein, *Integration of elementary functions*, J. Symb. Comp. 9
//!   (1990): the integration of algebraic functions over a transcendental tower.
//! - \[Risch\] R. H. Risch, *The solution of the problem of integration in finite terms*,
//!   Bull. AMS 76 (1970).
//! - \[Liouville\] M. Bronstein, *Symbolic Integration I: Transcendental Functions*, 2nd
//!   edition, Springer, 2005, section 5.1 (Liouville's theorem).

use super::algebraic_primitive::{distributed, refused};
use super::arcs::{
    depending_terms, display, has_arcs, moebius, paired, same, split_logs, Arc, Back, Conic, Family, ARCS,
};
use super::risch::{
    add, atoms, has_any, int, is_fn, is_non_elementary, mul, non_elementary_integral, pw, risch_integrate_separate,
    small_rational, smaller_first, unsupported_constant, xrep,
};
use super::tower::RationalFunction;
use crate::core::basic::{Basic, Head};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, rat_is_negative, Int, Rat};

type R = PolyResult<Basic>;

/// `e0 + sigma*e1`, `sigma**2 == 1`.
type Signed = (Basic, Basic);

fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}

fn sqrt(e: &Basic) -> R {
    pw(e, &small_rational(1, 2))
}

/// The polynomial errors, `ValueError` and `ZeroDivisionError` of the Python.
fn is_algebra_error(e: &PolyError) -> bool {
    matches!(
        e,
        PolyError::Value(_) | PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_) | PolyError::ZeroDivision(_)
    ) && !is_non_elementary(e)
}

/// The integral of `f`, with the inverse trigonometric or hyperbolic functions of one conic
/// of a Moebius function of `x` and radicals whose radicands mix `x` with them or square
/// roots dependent on the conic's, as [`risch_integrate_separate`] returns it: `(ans, i)`,
/// `ans` elementary and `i` a proved `NonElementaryIntegral` or `0`; `None` when `f` is not
/// of this kind or the integral is not decided (see the module documentation).
/// `sqrt(x + asinh(x))*(1 + 1/sqrt(x**2 + 1))` integrates to `2*x*sqrt(x + asinh(x))/3 +
/// 2*sqrt(x + asinh(x))*asinh(x)/3` (`integrate_mixed_arcs`).
pub fn integrate_mixed_arcs(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<Option<(Basic, Basic)>> {
    if !has_arcs(f, x) || f.free_symbols().iter().any(|s| s != x) {
        return Ok(None);
    }
    match integrate(f, x, handle_first, rewrite_complex, conds) {
        Ok(found) => Ok(Some(found)),
        Err(e) if unsupported_constant(&e) || is_algebra_error(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `_integrate`.
fn integrate(
    f: &Basic,
    x: &Basic,
    handle_first: &str,
    rewrite_complex: Option<bool>,
    conds: &str,
) -> PolyResult<(Basic, Basic)> {
    let mut arcs: Vec<Arc> = smaller_first(atoms(f, &|a| is_fn(a, &ARCS) && a.has(x)))
        .iter()
        .map(Arc::new)
        .collect::<PolyResult<_>>()?;
    let (family, v): (Family, Basic) = match arcs.first() {
        Some(first) => (first.family, first.v.clone()),
        None => return Err(refused(format!("no inverse function in {}", f))),
    };
    if arcs.iter().any(|a| a.family != family) {
        return Err(refused(format!("several conics in {}", f)));
    }
    let minus_v: Basic = mul(&[int(-1), v.clone()])?;
    for other in arcs.iter_mut().skip(1) {
        if same(&other.v, &v)? {
            continue;
        }
        if family != Family::Acosh && same(&other.v, &minus_v)? {
            other.negate()?;
            continue;
        }
        return Err(refused(format!(
            "the arguments of the functions of {} have different conics",
            f
        )));
    }
    let Some([a, b, c, d]) = moebius(&v, x)? else {
        return Err(refused(format!(
            "the argument {} is not a Moebius function of {}",
            v, x
        )));
    };
    let p: Basic = dummy("p");
    let conic: Conic = Conic::new(family, &v, x, &p)?;
    let vp: &RationalFunction = &conic.v_of_p;
    let x_of_p: RationalFunction = d.mul(vp)?.sub(&b)?.div(&a.sub(&c.mul(vp)?)?)?;
    let dx: Basic = x_of_p.diff(&p)?.as_expr()?;
    let mut reps: Vec<(Basic, Basic)> = Vec::new();
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    let mut placeholders: Vec<Basic> = Vec::new();
    for arc in &arcs {
        let h: Basic = dummy("h");
        reps.push((arc.node.clone(), h.clone()));
        placeholders.push(h.clone());
        let base: Basic = conic.base_of_p(arc.kind)?;
        values.push((h, add(&[mul(&[arc.sign.clone(), base])?, arc.shift.clone()])?));
    }
    let mut g: Basic = xrep(f, &reps)?;
    let rh: Basic = dummy("r");
    values.push((rh.clone(), conic.r_of_p.as_expr()?));
    if family == Family::Acosh {
        let big_v: RationalFunction = RationalFunction::from_expr(&v)?;
        let one: RationalFunction = RationalFunction::one();
        g = paired(&g, x, &big_v.sub(&one)?, &big_v.add(&one)?, &rh)?;
    }
    let sigma: Basic = dummy("sigma");
    // the value of sigma and whether lambda is negative
    let mut sigma_value: Option<(Basic, bool)> = None;
    let mut radicals: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(&g, &|n| n.is_pow()) {
        let base: &Basic = &node.args()[0];
        let Some(exponent) = node.args()[1].as_rational().filter(|e| !e.is_int()) else {
            continue;
        };
        if has_any(base, &placeholders) || !base.has(x) {
            // a radical over the tower (its radicand mixes x and the
            // functions), or a constant: a radical in p as it is
            continue;
        }
        if denom(exponent) != Int::from(2) {
            continue;
        }
        let Some(lam) = ratio(base, &conic.radicand)? else {
            // another radical of x: a radical of a rational function of p
            continue;
        };
        let k: Basic = Basic::integer(numer(exponent));
        let negative: bool = rat_is_negative(&lam);
        let lam: Basic = Basic::from_rational(lam);
        if family != Family::Acosh && !negative {
            // (lam*R)**(k/2) == lam**(k/2)*sqrt(R)**k for lam > 0
            let value: Basic = mul(&[pw(&lam, &node.args()[1])?, pw(&rh, &k)?])?;
            radicals.push((node.clone(), value));
            continue;
        }
        // sqrt(lam*R) == sigma*sqrt(lam)*r, sigma**2 == 1 locally constant,
        // and (lam*R)**(k/2) == sqrt(lam*R)**k
        match &sigma_value {
            Some((_, known)) if *known != negative => {
                return Err(refused(format!(
                    "square roots of {} with two signs over the conic",
                    conic.radicand.as_expr()?
                )))
            }
            Some(_) => {}
            None => {
                let root: Basic = mul(&[sqrt(&lam)?, conic.r_expr.clone()])?;
                sigma_value = Some((mul(&[sqrt(base)?, pw(&root, &int(-1))?])?, negative));
            }
        }
        // (k is odd: sigma**k == sigma)
        let value: Basic = mul(&[sigma.clone(), pw(&sqrt(&lam)?, &k)?, pw(&rh, &k)?])?;
        radicals.push((node.clone(), value));
    }
    let sigma_value: Option<Basic> = sigma_value.map(|(value, _)| value);
    g = xrep(&g, &radicals)?;
    g = crate::core::subs::subs(&g, x, &x_of_p.as_expr()?)?;
    g = xrep(&g, &values)?;
    if g.has(x) {
        return Err(refused(format!("the integrand {} is not a function of the conic", f)));
    }
    let parts: Signed = if sigma_value.is_none() {
        (mul(&[g, dx.clone()])?, Basic::zero())
    } else {
        let Some((g0, g1)) = sigma_parts(&g, &sigma)? else {
            return Err(refused(format!(
                "the integrand {} is not a polynomial in the sign",
                f
            )));
        };
        (mul(&[g0, dx.clone()])?, mul(&[g1, dx.clone()])?)
    };
    let (node, gen_value) = display(&arcs, &conic, &v)?;
    let placeholder: Basic = dummy("A");
    let back: Back = Back {
        conic: &conic,
        value: crate::core::subs::subs(&gen_value, &node, &placeholder)?,
        placeholder: placeholder.clone(),
    };
    let to_x = |e: &Basic| -> R {
        let found: Basic = xrep(&back.to_x(e)?, &[(placeholder.clone(), node.clone())])?;
        if found.has(&p) {
            return Err(refused(format!("{} could not be written back in {}", e, x)));
        }
        Ok(found)
    };

    let mut answers: Vec<Basic> = Vec::new();
    let mut rests: Vec<Basic> = Vec::new();
    let one: Basic = Basic::one();
    for (part, factor) in [(&parts.0, &one), (&parts.1, sigma_value.as_ref().unwrap_or(&one))] {
        if *part == Basic::zero() {
            continue;
        }
        let (ans_p, rest_p) = risch_integrate_separate(part, &p, None, handle_first, rewrite_complex, conds)?;
        answers.push(distributed(factor, &to_x(&ans_p)?)?);
        if matches!(rest_p.head(), Head::NonElementaryIntegral) {
            let left: Basic = mul(&[rest_p.args()[0].clone(), pw(&dx, &int(-1))?])?;
            rests.push(distributed(factor, &to_x(&left)?)?);
        }
    }
    if rests.len() > 1 {
        // both components nonelementary: g_0 + sigma*g_1 is decided only if
        // it is nonelementary for both values of sigma
        for s in [1i64, -1] {
            let whole: Basic = add(&[parts.0.clone(), mul(&[int(s), parts.1.clone()])?])?;
            let (_, rest) = risch_integrate_separate(&whole, &p, None, handle_first, rewrite_complex, conds)?;
            if !matches!(rest.head(), Head::NonElementaryIntegral) {
                return Err(refused(format!("{} may be elementary where the sign is {}", f, s)));
            }
        }
    }
    let ans: Basic = split_logs(&depending_terms(&add(&answers)?, x)?, x)?;
    if rests.is_empty() {
        return Ok((ans, Basic::zero()));
    }
    if ans == Basic::zero() {
        return Ok((Basic::zero(), non_elementary_integral(f, x)?));
    }
    Ok((ans, non_elementary_integral(&add(&rests)?, x)?))
}

/// `B/target` if it is a nonzero rational number (`_ratio`).
fn ratio(b: &Basic, target: &RationalFunction) -> PolyResult<Option<Rat>> {
    let quotient = || RationalFunction::from_expr(b)?.div(target);
    match quotient() {
        Ok(q) => Ok(q.as_fraction().filter(|q| !q.is_zero())),
        Err(e)
            if unsupported_constant(&e)
                || matches!(
                    e,
                    PolyError::ZeroDivision(_) | PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_)
                ) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// `(e0, e1)` with `e == e0 + sigma*e1` and `sigma**2 == 1`, the `e_i` free of `sigma`; `None`
/// when `sigma` is inside another function (`_sigma_parts`).
fn sigma_parts(e: &Basic, sigma: &Basic) -> PolyResult<Option<Signed>> {
    if !e.has(sigma) {
        return Ok(Some((e.clone(), Basic::zero())));
    }
    if e == sigma {
        return Ok(Some((Basic::zero(), Basic::one())));
    }
    if e.is_add() {
        let (mut e0, mut e1): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
        for t in e.args() {
            let Some((t0, t1)) = sigma_parts(t, sigma)? else {
                return Ok(None);
            };
            e0.push(t0);
            e1.push(t1);
        }
        return Ok(Some((add(&e0)?, add(&e1)?)));
    }
    let unit: Signed = (Basic::one(), Basic::zero());
    if e.is_mul() {
        let mut acc: Signed = unit;
        for t in e.args() {
            let Some(found) = sigma_parts(t, sigma)? else {
                return Ok(None);
            };
            acc = signed_product(&acc, &found)?;
        }
        return Ok(Some(acc));
    }
    if !e.is_pow() {
        return Ok(None);
    }
    let Some(n) = super::logderivative::integer_of(&e.args()[1]) else {
        return Ok(None);
    };
    let Some(mut base) = sigma_parts(&e.args()[0], sigma)? else {
        return Ok(None);
    };
    let n: i64 = i64::try_from(&n).map_err(|_| refused(format!("the exponent {} is too large", n)))?;
    if n < 0 {
        // (b0 + sigma*b1)**(-1) == (b0 - sigma*b1)/(b0**2 - b1**2)
        let norm: Basic = add(&[pw(&base.0, &int(2))?, mul(&[int(-1), pw(&base.1, &int(2))?])?])?;
        if norm == Basic::zero() {
            return Ok(None);
        }
        let inverse: Basic = pw(&norm, &int(-1))?;
        base = (
            mul(&[base.0, inverse.clone()])?,
            mul(&[int(-1), base.1, inverse])?,
        );
    }
    let mut power: Signed = unit;
    for _ in 0..n.unsigned_abs() {
        crate::timeout::check()?;
        power = signed_product(&power, &base)?;
    }
    Ok(Some(power))
}

/// `(u0 + sigma*u1)*(w0 + sigma*w1)` with `sigma**2 == 1` (`_product`).
fn signed_product(u: &Signed, w: &Signed) -> PolyResult<Signed> {
    let product = |a: &Basic, b: &Basic| mul(&[a.clone(), b.clone()]);
    Ok((
        add(&[product(&u.0, &w.0)?, product(&u.1, &w.1)?])?,
        add(&[product(&u.0, &w.1)?, product(&u.1, &w.0)?])?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_in_the_sign() {
        let e = |t: &str| crate::core::parsing::parse(t, true).unwrap();
        let split = |t: &str| sigma_parts(&e(t), &e("s")).unwrap();
        assert_eq!(split("a + b*s"), Some((e("a"), e("b"))));
        assert_eq!(split("s**3"), Some((e("0"), e("1"))));
        assert_eq!(split("1/(2 + s)"), Some((e("2/3"), e("-1/3"))));
        assert_eq!(split("1/(1 + s)"), None);
        assert_eq!(split("exp(s)"), None);
    }
}
