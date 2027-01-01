//! Port of `sympy_extras/integrals/meijer_transforms.py`: integral transforms
//! through Meijer G-functions: the rules of the inverse Laplace transform which
//! [`crate::integrals::meijerint::meijerint_inversion`] applies when the
//! rewriting of the transform as G-functions fails, the inverse Mellin transform
//! over a given strip, and the Hankel and the Fourier sine and cosine transforms.
//!
//! The inverse Laplace transform ([`laplace_inversion_rules`]) of
//!
//! * a power `C x**(-nu)` is `C t**(nu - 1)/Gamma(nu)` for `Re nu > 0` [AS]
//!   (29.3.7);
//! * a sum is the sum of the transforms of its terms, grouped by their exponential
//!   factors (each group a shift of its own);
//! * `H(x + c)` is `exp(-c t) h(t)` [AS] (29.2.12): a quadratic `a x**2 + b x + c'`
//!   is written `a (x + b/(2a))**2 + ...` (the square completed), so that `1/(x**2
//!   + 2x + 2)` is that of `exp(-t) sin(t)`; and the radicands `a (x + c)` of the
//!   powers with exponents which are not integers are moved to `a x`, so that `1/(x
//!   (x - 1) sqrt(x + 3))` is `exp(-3t)` times the transform of a rational function
//!   of `sqrt(x)`;
//! * a polynomial in `x` with a coefficient which vanishes without being `0` (`1 -
//!   sin(w)**2 - cos(w)**2`, proved zero by the structure theorem of
//!   [`crate::simplify::structure`]) is written without it first, and a power
//!   `(x**m)**r`, `0 < |m| <= 2`, as `x**(m r)`, which it is on `Re x > 0`;
//! * a rational function is the sum of the transforms of its partial fractions;
//! * a quotient of gamma functions of `x` all of whose poles lie left of a line,
//!   `F(x) = int_0^1 u**(x - 1) phi(u) du`, is `phi(exp(-t))` [Doetsch] (the
//!   substitution `u = exp(-t)`): `phi` is the inverse Mellin transform of `F`, a
//!   G-function `G^{n,0}_{n,n}` which vanishes for `u > 1` [L] (section 5.2), and
//!   `F` decays like `x**(-mu)`, `Re mu > 0`, `mu` the excess of the lower
//!   parameters of the denominators over those of the numerators;
//!   `Gamma(x)/Gamma(x + a)` is the transform of `(1 - exp(-t))**(a -
//!   1)/Gamma(a)`;
//! * a transform with logarithms or inverse tangents which vanishes at infinity is
//!   `-g(t)/t`, `g` the inverse transform of its derivative [AS] (29.2.15): `log((x
//!   + a)/(x + b))` is that of `(exp(-b t) - exp(-a t))/t`.
//!
//! The inverse Mellin transform ([`inverse_mellin_transform`]) of a quotient of
//! gamma functions over a strip is a sum of G-functions; their residue sums are
//! taken on both sides of the contour, the poles left of it for the small
//! arguments and those right of it for the large ones (Slater's theorem, [L]
//! section 5.2), so that the result is a `Piecewise` in `x < x0` and `x > x0` when
//! the two differ (`x0 = 1` for a G-function of `x`).
//!
//! The Hankel transform `int_0^oo f(r) J_nu(k r) r dr` and the sine and cosine
//! transforms `sqrt(2/pi) int_0^oo f(t) sin(w t) dt` (SymPy's normalisations, under
//! which the transforms are their own inverses) are the integrals of products of
//! two G-functions over `(0, oo)` by [`meijerint_definite`], with their conditions,
//! for a positive transform variable; a negative or real one gets the parity of the
//! kernel (the cosine even, the sine odd, `J_nu` of an integer order even or odd).
//!
//! References
//! ==========
//!
//! - [AS] M. Abramowitz, I. A. Stegun, *Handbook of Mathematical Functions*,
//!   Dover, 1965, sections 29.2 and 29.3.
//! - [Doetsch] G. Doetsch, *Introduction to the Theory and Application of the
//!   Laplace Transformation*, Springer, 1974, chapters 2 and 5.
//! - [L] Y. L. Luke, *The special functions and their approximations*, volume 1,
//!   Academic Press, 1969.
//! - [DLMF] NIST Digital Library of Mathematical Functions, section 10.27 (the
//!   Bessel functions of imaginary argument).
//! - [PK] R. B. Paris, D. Kaminski, *Asymptotics and Mellin–Barnes integrals*,
//!   Cambridge University Press, 2001, section 3.1 (the inversion theorem: the mean
//!   of the one-sided limits at a jump).

use super::expression::ex;
use super::meijerint::*;
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is, polynomial_like, PolynomialKind};
use crate::error::PolyResult;
use crate::functions::elementary::piecewise::has_piecewise;
use crate::functions::special::bessel::{besseli, besselj};
use crate::numbers::{Int, Rat};
use crate::polys::polytools::Poly;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
type Found = PolyResult<Option<ConditionalExpr>>;

/// The inverse Laplace transform of an expression of the variable, at the time of
/// the caller: `(value, condition)` or `None` (`Inverter`).
pub type Inverter<'a> = &'a dyn Fn(&Basic) -> PolyResult<Option<ConditionalExpr>>;

/// A rule of the inverse Laplace transform: the transform of `e(x)` at `t`, the
/// inversion of the pieces by the inverter, or `None` (`InversionRule`).
type InversionRule = fn(&Basic, &Basic, &Basic, Inverter) -> PolyResult<Option<ConditionalExpr>>;

/// The value of `f` within the time limit of the settings, `None` when it gives up
/// (`attempt(f, settings.timeout, native=True)`).
fn attempted<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(crate::settings::settings().timeout, f)
}

fn is_polynomial(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true)
}

fn is_rational_function(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Rational) == Some(true)
}

fn has_nan(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::NaN))
}

fn has_g(e: &Basic) -> bool {
    has_any(e, &is_meijerg)
}

/// `get_coeff_exp`, `None` on a `ValueError`.
fn monomial(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    match get_coeff_exp(e, x) {
        Ok(found) => Ok(Some(found)),
        Err(e) if is_value_error(&e) || is_coeff_exp_error(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

// ---------------------------------------------------------------------------
// the inverse Laplace transform

/// `C*x**(-nu)` is the transform of `C*t**(nu - 1)/gamma(nu)` for `re(nu) > 0` ([AS]
/// 29.3.7); a polynomial (`nu` a nonpositive integer) is that of no function
/// (`_power_rule`).
fn power_rule(e: &Basic, x: &Basic, t: &Basic, _invert: Inverter) -> Found {
    let Some((c, b)) = monomial(e, x)? else {
        return Ok(None);
    };
    let nu: Basic = ng(&b)?;
    if b == zero() || (yes(&nu, Predicate::integer) && yes(&nu, Predicate::nonpositive)) {
        return Ok(None);
    }
    let cond: Basic = my_unpolarify_cond(&gt(&re(&nu)?, &zero())?)?;
    if is_false(&cond) {
        return Ok(None);
    }
    let power: Basic = p2(t, &s2(&nu, &one())?)?;
    let value: Basic = (ex(c) * power / gamma(&nu) * heaviside(t)).get()?;
    Ok(Some((value, cond)))
}

/// `Poly(base, x)`, `None` on a polynomial error, a `ValueError` or a `TypeError`.
fn poly_in(base: &Basic, x: &Basic) -> PolyResult<Option<Poly>> {
    match Poly::new(base, std::slice::from_ref(x)) {
        Ok(p) => Ok(Some(p)),
        Err(e) if is_polynomial_error(&e) || is_type_or_value_error(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether the coefficient `c` may be zero without being 0: it has a sum and a
/// function or a power with an exponent which is not an integer (a polynomial in the
/// parameters with rational coefficients is expanded, and its zero is 0)
/// (`_may_hide_zero`).
fn may_hide_zero(c: &Basic) -> bool {
    let irregular = |n: &Basic| {
        matches!(n.head(), Head::Function(_) | Head::Undefined(_)) || (n.is_pow() && !is_integer_node(&n.args()[1]))
    };
    !is_rational(c) && has_any(c, &Basic::is_add) && has_any(c, &irregular)
}

/// A polynomial in `x` in `e` with a coefficient which is zero without being 0 (`1 -
/// sin(w)**2 - cos(w)**2`, proved zero by [`crate::simplify::structure::is_zero`]):
/// `e` with the coefficient removed. The square completed in `x**2 + 2*sin(w)*x + 1 -
/// cos(w)**2` leaves such a constant term `d`, and the inverse transform of `1/(x**2 +
/// d)`, `sin(sqrt(d)*t)/sqrt(d)`, was then a quotient by zero at every `w`
/// (sympy/sympy#32173 LI6) (`_hidden_zeros_rule`).
fn hidden_zeros_rule(e: &Basic, x: &Basic, _t: &Basic, invert: Inverter) -> Found {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in e.preorder() {
        if !node.is_add() || !node.has(x) || rule.iter().any(|(n, _)| *n == node) || !is_polynomial(&node, x) {
            continue;
        }
        let Some(p) = poly_in(&node, x)? else {
            continue;
        };
        let mut kept: Vec<Basic> = Vec::new();
        let mut removed: bool = false;
        for (monomial_, c) in p.terms()? {
            if may_hide_zero(&c) && crate::simplify::structure::is_zero(&c, &[])? == Some(true) {
                removed = true;
            } else {
                let k: i64 = monomial_.first().map_or(0, |k| i64::from(*k));
                kept.push(m2(&c, &p2(x, &int(k))?)?);
            }
        }
        if removed {
            rule.push((node, add_n(&kept)?));
        }
    }
    if rule.is_empty() {
        return Ok(None);
    }
    let simpler: Basic = xreplace(e, &rule)?;
    // (a denominator which is zero altogether: no transform)
    if simpler == *e || has_nan_zoo(&simpler) {
        return Ok(None);
    }
    invert(&simpler)
}

/// `(x**m)**r` with a rational `m`, `0 < |m| <= 2`, is `x**(m*r)` on the half-plane
/// `re(x) > 0` (`|m*arg(x)| < pi` there), which determines the transform:
/// `sqrt(x**2)/(sqrt(x) + 1)**3` is that of `x/(sqrt(x) + 1)**3` (sympy/sympy#32173
/// LI7: SymPy took it for `sqrt(x)/(sqrt(x) + 1)**3`). `(x**3)**(1/2)` has its cuts on
/// the rays `arg(x) = +-pi/3`, inside every right half-plane: no Laplace transform,
/// left alone (`_nested_powers_rule`).
fn nested_powers_rule(e: &Basic, x: &Basic, _t: &Basic, invert: Inverter) -> Found {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let (two, minus_two): (Rat, Rat) = (Rat::from(Int::from(2)), Rat::from(Int::from(-2)));
    for node in e.preorder() {
        if !node.is_pow() || !node.args()[0].is_pow() || node.args()[1].has(x) {
            continue;
        }
        let (inner, exponent) = (&node.args()[0], &node.args()[1]);
        if inner.args()[0] != *x {
            continue;
        }
        if let Some(m) = inner.args()[1].as_rational() {
            if !m.is_zero() && minus_two <= *m && *m <= two {
                let power: Basic = p2(x, &m2(&inner.args()[1], exponent)?)?;
                rule.push((node.clone(), power));
            }
        }
    }
    if rule.is_empty() {
        return Ok(None);
    }
    let simpler: Basic = xreplace(e, &rule)?;
    if simpler == *e {
        return Ok(None);
    }
    invert(&simpler)
}

/// The sum of the inverse transforms of `pieces` (`_invert_terms`).
fn invert_terms(pieces: &[Basic], invert: Inverter) -> Found {
    let mut value: Basic = zero();
    let mut cond: Basic = true_();
    for piece in pieces {
        let Some((v, c)) = invert(piece)? else {
            return Ok(None);
        };
        value = a2(&value, &v)?;
        cond = and_(&[cond, c]);
        if is_false(&cond) {
            return Ok(None);
        }
    }
    Ok(Some((value, cond)))
}

/// The terms of `e` (its products multiplied out) grouped by their exponential
/// factors linear in `x`, each group summed; `None` when `e` is not a sum
/// (`_shift_groups`).
fn shift_groups(e: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let expanded: Basic = expand_mul(e)?;
    if !expanded.is_add() {
        return Ok(None);
    }
    let mut groups: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for term in expanded.args() {
        let (_, shift) = split_shift(term, x)?;
        match groups.iter_mut().find(|(s, _)| *s == shift) {
            Some(entry) => entry.1.push(term.clone()),
            None => groups.push((shift, vec![term.clone()])),
        }
    }
    groups
        .iter()
        .map(|(_, terms)| add_n(terms))
        .collect::<PolyResult<Vec<Basic>>>()
        .map(Some)
}

/// A sum whose terms have different exponential factors (shifts): each group of the
/// terms with one shift as a whole (`(1 - exp(-a*x))/x` is the transform of
/// `Heaviside(t) - Heaviside(t - a)`) (`_shifts_rule`).
fn shifts_rule(e: &Basic, x: &Basic, _t: &Basic, invert: Inverter) -> Found {
    match shift_groups(e, x)?.filter(|groups| groups.len() >= 2) {
        Some(groups) => invert_terms(&groups, invert),
        None => Ok(None),
    }
}

/// A sum term by term, when it cannot be inverted as a whole (`_terms_rule`).
fn terms_rule(e: &Basic, _x: &Basic, _t: &Basic, invert: Inverter) -> Found {
    let expanded: Basic = expand_mul(e)?;
    if !expanded.is_add() {
        return Ok(None);
    }
    invert_terms(expanded.args(), invert)
}

/// `b/(2*a)` for `base = a*x**2 + b*x + c` (`a`, `b`, `c` free of `x`, `b` not zero);
/// `None` otherwise (`_quadratic_centre`).
fn quadratic_centre(base: &Basic, x: &Basic) -> OptR {
    if !is_polynomial(base, x) {
        return Ok(None);
    }
    let Some(p) = poly_in(base, x)? else {
        return Ok(None);
    };
    if p.degree(0)? != 2 {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = p.all_coeffs()?;
    let (a, b) = (&coefficients[0], &coefficients[1]);
    if *b == zero() || b.has(x) || a.has(x) {
        return Ok(None);
    }
    d2(b, &m2(&int(2), a)?).map(Some)
}

/// `H(x + c)` is the transform of `exp(-c*t)*h(t)` ([AS] 29.2.12): when every
/// quadratic of `e` (the bases of its powers, its factors) is `a*(x + c)**2 + d` with
/// one `c`, `e(x - c)` is inverted (`_completed_square_rule`).
fn completed_square_rule(e: &Basic, x: &Basic, t: &Basic, invert: Inverter) -> Found {
    let mut centres: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        let bases: Vec<Basic> = if node.is_pow() && node.args()[0].has(x) {
            vec![node.args()[0].clone()]
        } else if node.is_mul() {
            node.args().iter().filter(|f| f.is_add() && f.has(x)).cloned().collect()
        } else {
            Vec::new()
        };
        for base in bases {
            if let Some(centre) = quadratic_centre(&base, x)?.filter(|c| !centres.contains(c)) {
                centres.push(centre);
            }
        }
    }
    match centres.as_slice() {
        [c] => shifted_inversion(e, x, t, c, invert),
        _ => Ok(None),
    }
}

/// `exp(-c*t)*h(t)`, `h` the inverse transform of `e(x - c)` with its polynomials in
/// `x` expanded ([AS] 29.2.12) (`_shifted_inversion`).
fn shifted_inversion(e: &Basic, x: &Basic, t: &Basic, c: &Basic, invert: Inverter) -> Found {
    let mut moved: Basic = subs(e, x, &s2(x, c)?)?;
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in moved.preorder() {
        let target: Basic = if node.is_pow() && node.args()[0].has(x) && is_polynomial(&node.args()[0], x) {
            node.args()[0].clone()
        } else if node.is_add() && node.has(x) && is_polynomial(&node, x) {
            node
        } else {
            continue;
        };
        let expanded: Basic = expand(&target)?;
        rule.push((target, expanded));
    }
    if !rule.is_empty() {
        moved = xreplace(&moved, &rule)?;
    }
    if moved == *e {
        return Ok(None);
    }
    let Some((value, cond)) = invert(&moved)? else {
        return Ok(None);
    };
    let decay: Basic = exp(&(-ex(c) * t).get()?)?;
    Ok(Some((m2(&decay, &value)?, cond)))
}

/// `c` for `base = a*(x + c)` (`a`, `c` free of `x`); `None` otherwise
/// (`_linear_centre`).
fn linear_centre(base: &Basic, x: &Basic) -> OptR {
    if !is_polynomial(base, x) {
        return Ok(None);
    }
    let Some(p) = poly_in(base, x)? else {
        return Ok(None);
    };
    if p.degree(0)? != 1 {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = p.all_coeffs()?;
    let (a, c) = (&coefficients[0], &coefficients[1]);
    if a.has(x) || c.has(x) {
        return Ok(None);
    }
    d2(c, a).map(Some)
}

/// The shift `H(x + c)` of [AS] 29.2.12 for the radicands: when every power of `e`
/// with an exponent which is not an integer has a base `a*(x + c)`, with one `c` which
/// is not 0, `e(x - c)` is inverted: `1/(x*(x - 1)*sqrt(x + 3))` is the transform of
/// `exp(-3*t)*h(t)`, `h` the inverse transform of `1/((x - 3)*(x - 4)*sqrt(x))`, a
/// rational function of `sqrt(x)` (sympy/sympy#32173 LI2: SymPy's entry for `1/(x*(x -
/// a)*sqrt(x))` was applied to `sqrt(x + b)`) (`_radicand_shift_rule`).
fn radicand_shift_rule(e: &Basic, x: &Basic, t: &Basic, invert: Inverter) -> Found {
    let mut centres: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        if !node.is_pow() || !node.args()[0].has(x) || is_integer_node(&node.args()[1]) {
            continue;
        }
        if node.args()[1].has(x) {
            return Ok(None);
        }
        let Some(centre) = linear_centre(&node.args()[0], x)? else {
            return Ok(None);
        };
        if !centres.contains(&centre) {
            centres.push(centre);
        }
    }
    match centres.as_slice() {
        [c] if *c != zero() => shifted_inversion(e, x, t, c, invert),
        _ => Ok(None),
    }
}

/// A rational function term by term, by its partial fractions
/// (`_partial_fractions_rule`).
fn partial_fractions_rule(e: &Basic, x: &Basic, _t: &Basic, invert: Inverter) -> Found {
    if !is_rational_function(e, x) {
        return Ok(None);
    }
    match attempted(|| crate::polys::partfrac::apart(e, Some(x), false))?.filter(Basic::is_add) {
        Some(decomposed) => invert_terms(decomposed.args(), invert),
        None => Ok(None),
    }
}

/// A proper rational function of `sqrt(x)` with simple poles
/// ([`inversion_in_the_square_root`]) (`_square_root_rule`).
fn square_root_rule(e: &Basic, x: &Basic, t: &Basic, _invert: Inverter) -> Found {
    inversion_in_the_square_root(e, x, t)
}

/// The expression of `expansion` (a `Piecewise` of `hyperexpand` or not) which holds
/// at the point `inside` of the region where its series converge; `None` when there
/// is none without G-functions (`_series_piece`).
fn series_piece(expansion: &Basic, z: &Basic, inside: &Basic) -> OptR {
    if !matches!(expansion.head(), Head::Piecewise) {
        return Ok(Some(expansion.clone()).filter(|e| !has_g(e)));
    }
    for pair in expansion.args() {
        if is_true(&subs(&pair.args()[1], z, inside)?) && !has_g(&pair.args()[0]) {
            return Ok(Some(pair.args()[0].clone()));
        }
    }
    Ok(None)
}

fn rewritten_as_gamma(e: &Basic, pattern: Function) -> R {
    crate::core::rewriting::rewrite(e, &[pattern], "gamma", &crate::core::rewriting::RewriteHints::default())
}

/// A quotient of gamma functions of `x` (with rational factors), all its poles left
/// of a line, as the Mellin transform `Integral(u**(x - 1)*phi(u), (u, 0, 1))`: the
/// transform of `phi(exp(-t))` [Doetsch].
///
/// `phi` is the inverse Mellin transform, `fac*G^{0,n}_{n,n}(C/u**k | a; b)` ([L]
/// 5.2), which vanishes for `u**k > C`: for `t < -log(C)/k`. A Laplace transform
/// needs `C <= 1`; the Mellin transform of `phi` exists for `re(sum(a) - sum(b)) >
/// 0` (`e` decays like a power then), the case `p = q`, `delta = 0` of [P], section
/// 2.24.2 (`_gamma_quotient_rule`).
fn gamma_quotient_rule(e: &Basic, x: &Basic, t: &Basic, invert: Inverter) -> Found {
    let gammas_of_x = |e: &Basic| has_any(e, &|n| is_fn(n, &[Function::Gamma]) && n.has(x));
    let mut rewritten: Basic = e.clone();
    if has_heads(e, &[Function::Beta]) {
        rewritten = rewritten_as_gamma(&rewritten, Function::Beta)?;
    }
    if has_heads(&rewritten, &[Function::RisingFactorial, Function::FallingFactorial]) {
        rewritten = rewritten_as_gamma(&rewritten, Function::RisingFactorial)?;
        rewritten = rewritten_as_gamma(&rewritten, Function::FallingFactorial)?;
    }
    if !gammas_of_x(&rewritten) {
        return Ok(None);
    }
    // a quotient which is a rational function (gamma(x)/gamma(x + 1))
    if let Some(simpler) = attempted(|| gammasimp(&rewritten))? {
        if simpler != rewritten && !gammas_of_x(&simpler) {
            return invert(&simpler);
        }
    }
    let (an, ap, bm, bq, c, k, fac) = match rewrite_gamma(&rewritten, x, None, Some(&oo())) {
        Ok(found) => found,
        Err(e) if is_type_or_value_error(&e) || is_polynomial_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if !ap.is_empty()
        || !bm.is_empty()
        || an.len() != bq.len()
        || an.is_empty()
        || !yes(&k, Predicate::positive)
        || !yes(&c, Predicate::positive)
    {
        return Ok(None);
    }
    let u: Basic = new_dummy("u", true);
    let phi: Basic = flip_g(&g_(&an, &[], &[], &bq, &d2(&c, &p2(&u, &k)?)?)?)?;
    let Some(expanded) = attempted(|| expanded_at(&phi, &zero()))? else {
        return Ok(None);
    };
    let Some(expansion) = series_piece(&expanded, &u, &half())? else {
        return Ok(None);
    };
    let excess: Basic = s2(&add_n(&an)?, &add_n(&bq)?)?;
    let cond: Basic = my_unpolarify_cond(&and_(&[gt(&re(&excess)?, &zero())?, le(&c, &one())?]))?;
    if is_false(&cond) {
        return Ok(None);
    }
    let start: Basic = (-ex(log(&c)) / k).get()?;
    let at: Basic = subs(&expansion, &u, &exp(&ng(t)?)?)?;
    let value: Basic = (ex(fac) * at * heaviside(&s2(t, &start)?)).get()?;
    Ok(Some((my_unpolarify(&value)?, cond)))
}

/// `hyperexpand(e, place=place)`.
fn expanded_at(e: &Basic, place: &Basic) -> R {
    use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
    hyperexpand(e, false, Rewrite::Default, Some(place))
}

/// `_logarithm_free`.
fn logarithm_free(e: &Basic) -> bool {
    !has_heads(
        e,
        &[
            Function::Log,
            Function::Atan,
            Function::Acot,
            Function::Atanh,
            Function::Acoth,
        ],
    )
}

fn has_limit(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::Limit))
}

/// `F` with logarithms or inverse tangents, `F(oo) = 0`: the transform of `g(t)/t`,
/// `g` the inverse transform of `-F'` ([AS] 29.2.15, `L[g(t)/t](s) = Integral(L[g](u),
/// (u, s, oo))`) (`_derivative_rule`).
fn derivative_rule(e: &Basic, x: &Basic, t: &Basic, invert: Inverter) -> Found {
    if logarithm_free(e) {
        return Ok(None);
    }
    let slope = attempted(|| cancel(&ng(&crate::core::function::derivative(e, x)?)?))?;
    let Some(slope) = slope.filter(|d| logarithm_free(d) && *d != zero()) else {
        return Ok(None);
    };
    let mut pieces: Basic = slope.clone();
    if is_rational_function(&slope, x) {
        if let Some(decomposed) = attempted(|| crate::polys::partfrac::apart(&slope, Some(x), false))? {
            pieces = decomposed;
        }
    }
    let at_infinity = attempted(|| crate::core::limits::limit(e, x, &oo(), "+"))?;
    if at_infinity != Some(zero()) {
        return Ok(None);
    }
    let Some((value, cond)) = invert(&pieces)?.filter(|f| !has_heads(&f.0, &[Function::DiracDelta])) else {
        return Ok(None);
    };
    Ok(Some((d2(&value, t)?, cond)))
}

/// `exp(+-I*pi*nu/2)` times the other Bessel function for a Bessel function `J` or
/// `I` of `w*exp_polar(+-I*pi/2)`.
fn rotated(node: &Basic) -> OptR {
    if !is_fn(node, &[Function::BesselI, Function::BesselJ]) {
        return Ok(None);
    }
    let (order, argument) = (&node.args()[0], &node.args()[1]);
    let half_turn: Basic = m2(&imag(), &pi())?;
    for factor_ in mul_args(argument) {
        if !is_fn(&factor_, &[Function::ExpPolar]) {
            continue;
        }
        let turn: Basic = d2(&factor_.args()[0], &half_turn)?;
        if turn != half() && turn != rational(-1, 2) {
            continue;
        }
        let rest: Basic = d2(argument, &factor_)?;
        if has_heads(&rest, &[Function::ExpPolar]) {
            return Ok(None);
        }
        let other: Basic = if is_fn(node, &[Function::BesselI]) {
            besselj(order, &rest)?
        } else {
            besseli(order, &rest)?
        };
        let phase: Basic = exp(&(ex(turn) * imag() * pi() * order).get()?)?;
        return m2(&phase, &other).map(Some);
    }
    Ok(None)
}

/// `e` with the Bessel functions `besseli(nu, w*exp_polar(+-I*pi/2))` and `besselj(nu,
/// w*exp_polar(+-I*pi/2))` written as `exp(+-I*pi*nu/2)*besselj(nu, w)` and
/// `exp(+-I*pi*nu/2)*besseli(nu, w)` ([DLMF] 10.27.6: `I_nu(z) = z**nu*g(z**2)` and
/// `J_nu(z) = z**nu*g(-z**2)` with one entire `g`, so that the identities hold on
/// every sheet, the power `w**nu` the same on both sides), which the expansions of
/// the inverse transforms leave with polar arguments (`rotate_bessel`).
pub fn rotate_bessel(e: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(e, &|n| is_fn(n, &[Function::BesselI, Function::BesselJ])) {
        if let Some(found) = rotated(&node)? {
            rule.push((node, found));
        }
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    // the factors exp(I*pi*c) of the polar powers and of the rotation together
    use crate::simplify::powsimp::{count_ops, powsimp, Combine};
    let combined: Basic = powsimp(&xreplace(e, &rule)?, true, Combine::Exp, false, &count_ops)?;
    let i: Basic = imag();
    let mut exponents_: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms_where(&combined, &|n| is_fn(n, &[Function::Exp]) && n.args()[0].has(&i)) {
        let written: Basic = exp(&expand_mul(&node.args()[0])?)?;
        exponents_.push((node, written));
    }
    if exponents_.is_empty() {
        return Ok(combined);
    }
    xreplace(&combined, &exponents_)
}

/// The rules tried before the rewriting as G-functions (`_EARLY_RULES`).
const EARLY_RULES: [InversionRule; 4] = [hidden_zeros_rule, nested_powers_rule, power_rule, shifts_rule];

/// The rules tried after it, in this order (`_LATE_RULES`).
const LATE_RULES: [InversionRule; 7] = [
    completed_square_rule,
    partial_fractions_rule,
    square_root_rule,
    radicand_shift_rule,
    gamma_quotient_rule,
    terms_rule,
    derivative_rule,
];

/// The inverse Laplace transform of `e` (no exponential factor linear in `x`) at `t`
/// by the first rule which applies (module documentation): with `before` those tried
/// before the rewriting as G-functions (a power, a sum of terms with different
/// shifts), else those tried after it (a completed square, partial fractions, a
/// rational function of `sqrt(x)`, a quotient of gamma functions, a sum term by term,
/// the derivative rule for logarithms). `invert` inverts the pieces (it is
/// [`meijerint_inversion`]'s own inversion, which applies the shifts). `None` when no
/// rule applies (`laplace_inversion_rules`).
pub fn laplace_inversion_rules(e: &Basic, x: &Basic, t: &Basic, invert: Inverter, before: bool) -> Found {
    let rules: &[InversionRule] = if before { &EARLY_RULES } else { &LATE_RULES };
    for rule in rules {
        if let Some((value, cond)) = rule(e, x, t, invert)? {
            return Ok(Some((factor_terms(&value)?, cond)));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// the inverse Mellin transform

/// A point strictly inside the strip `(a, b)`: the middle, or one unit from the finite
/// end; `None` for the whole plane (`_point_of`).
fn point_of(strip: &(Basic, Basic)) -> OptR {
    let (a, b) = strip;
    let unbounded: (bool, bool) = (
        matches!(a.head(), Head::NegativeInfinity),
        matches!(b.head(), Head::Infinity),
    );
    match unbounded {
        (true, true) => Ok(None),
        (true, false) => s2(b, &one()).map(Some),
        (false, true) => a2(a, &one()).map(Some),
        (false, false) => d2(&a2(a, b)?, &int(2)).map(Some),
    }
}

/// The condition under which the Mellin transform of `g` (a G-function of `x`)
/// converges at `s0`: that of `Integral(x**(s0 - 1)*g, (x, 0, oo))` ([L] 5.6.1, [P]
/// 2.24.2) (`_mellin_condition`).
fn mellin_condition(g: &Basic, x: &Basic, s0: &Basic) -> R {
    let (_, h) = rewrite_saxena_1(&one(), &p2(x, &s2(s0, &one())?)?, g, x)?;
    my_unpolarify_cond(&check_antecedents_1(&h, x, false)?)
}

/// A term `C*x**alpha*G(c*x**b)` of an inverse Mellin transform: `G`, `alpha` and `b`
/// (`_GTerm`).
type PowerTerm = (Basic, Basic, Basic);

/// `(G, alpha, b)` for `term == C*x**alpha*G(c*x**b)` with `b` a real number of known
/// sign; `None` otherwise (`_g_term`).
fn g_term(term: &Basic, x: &Basic) -> PolyResult<Option<PowerTerm>> {
    let (gs, others): (Vec<Basic>, Vec<Basic>) = coeff_mul(term, x)?.1.into_iter().partition(is_meijerg);
    let [g] = gs.as_slice() else {
        return Ok(None);
    };
    let mut alpha: Basic = zero();
    for f in &others {
        if f == x {
            alpha = a2(&alpha, &one())?;
        } else if f.is_pow() && f.args()[0] == *x && !f.args()[1].has(x) {
            alpha = a2(&alpha, &f.args()[1])?;
        } else {
            return Ok(None);
        }
    }
    let Some((_, b)) = monomial(&g_argument(g), x)? else {
        return Ok(None);
    };
    if !yes(&b, Predicate::extended_real) || !(yes(&b, Predicate::positive) || yes(&b, Predicate::negative)) {
        return Ok(None);
    }
    Ok(Some((g.clone(), alpha, b)))
}

fn is_infinite_end(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}

/// The strip of `Re s` whose vertical lines separate the poles of the Mellin–Barnes
/// integrand of the term: its inverse Mellin transform over a strip is the term only
/// when the strip lies inside this one.
///
/// `G(z) = (1/2 pi i) Integral(... Gamma(b_j - u) ... Gamma(1 - a_j + u) ... z**u, u)`
/// with the poles `b_j + k` (`j <= m`) right of the contour and `a_j - 1 - k` (`j <=
/// n`) left of it ([L] 5.2); for `z = c*x**b` the variable of the Mellin transform is
/// `s = -b*u`, moved by `-alpha` for the factor `x**alpha` (`_separation_strip`).
fn separation_strip(term: &PowerTerm) -> PolyResult<(Basic, Basic)> {
    use crate::functions::elementary::miscellaneous::{max_, min_};
    let (g, alpha, b) = term;
    let (an, bm) = (g_an(g), g_bm(g));
    let left: Basic = if an.is_empty() {
        neg_oo()
    } else {
        max_(
            &an.iter()
                .map(|a| s2(&re(a)?, &one()))
                .collect::<PolyResult<Vec<Basic>>>()?,
        )?
    };
    let right: Basic = if bm.is_empty() {
        oo()
    } else {
        min_(&bm.iter().map(re).collect::<PolyResult<Vec<Basic>>>()?)?
    };
    // scale*end for a positive scale, an infinite end kept (_scaled_end)
    let scaled = |scale: &Basic, end: Basic| -> R {
        if is_infinite_end(&end) {
            Ok(end)
        } else {
            m2(scale, &end)
        }
    };
    let (lower, upper) = if yes(b, Predicate::positive) {
        (scaled(b, ng(&right)?)?, scaled(b, ng(&left)?)?)
    } else {
        let scale: Basic = ng(b)?;
        (scaled(&scale, left)?, scaled(&scale, right)?)
    };
    let shift: Basic = re(alpha)?;
    let moved = |end: Basic, infinite: Basic| -> R {
        if end == infinite {
            Ok(end)
        } else {
            s2(&end, &shift)
        }
    };
    Ok((moved(lower, neg_oo())?, moved(upper, oo())?))
}

/// `a <= b` for the ends of strips (`-oo` and `oo` allowed) (`_at_most`).
fn at_most(a: &Basic, b: &Basic) -> R {
    if *b == oo() || *a == neg_oo() {
        return Ok(true_());
    }
    if *a == oo() || *b == neg_oo() {
        return Ok(false_());
    }
    le(a, b)
}

/// The condition for the strip `inner` to lie inside `outer` (`_within`).
fn within(inner: &(Basic, Basic), outer: &(Basic, Basic)) -> R {
    Ok(and_(&[at_most(&outer.0, &inner.0)?, at_most(&inner.1, &outer.1)?]))
}

/// The poles of the Mellin–Barnes integrand of the term strictly inside the strip
/// (finite numbers at both ends); `None` when a parameter is not a real number
/// (`_term_poles`).
fn term_poles(term: &PowerTerm, strip: &(Basic, Basic)) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::evalf::to_float;
    use crate::functions::elementary::integers::{ceiling, floor};
    let (g, alpha, b) = term;
    let (lo, hi) = strip;
    let whole = |e: Basic| -> PolyResult<i64> {
        int_value(&e).ok_or_else(|| type_error(&format!("cannot convert {} to an integer", e)))
    };
    // s(k) = s0 + step*k, k = 0, 1, ...: the right poles b_j + k, the left ones a_j - 1 - k
    let mut families: Vec<(Basic, Basic)> = Vec::new();
    for c in g_bm(g) {
        families.push(((-ex(b) * &c - alpha).get()?, ng(b)?));
    }
    for a in g_an(g) {
        families.push(((-ex(b) * s2(&a, &one()) - alpha).get()?, b.clone()));
    }
    let mut found: Vec<Basic> = Vec::new();
    for (s0, step) in families {
        if !(is_number(&s0) && yes(&s0, Predicate::extended_real) && is_number(&step)) {
            return Ok(None);
        }
        let mut bounds: (Basic, Basic) = (d2(&s2(lo, &s0)?, &step)?, d2(&s2(hi, &s0)?, &step)?);
        if to_float(&bounds.1)? < to_float(&bounds.0)? {
            bounds = (bounds.1, bounds.0);
        }
        let first: i64 = whole(floor(&bounds.0)?)?.max(0);
        let last: i64 = whole(ceiling(&bounds.1)?)?;
        for k in first..=last {
            let pole: Basic = a2(&s0, &m2(&step, &int(k))?)?;
            if is_true(&lt(lo, &pole)?) && is_true(&lt(&pole, hi)?) {
                found.push(pole);
            }
        }
    }
    Ok(Some(found))
}

/// Whether `F` has a finite limit at each of the `poles` (`_removable`).
fn removable(big_f: &Basic, s: &Basic, poles: &[Basic]) -> PolyResult<bool> {
    for pole in poles {
        let value = attempted(|| crate::core::limits::limit(big_f, s, pole, "+"))?;
        if !value.is_some_and(|v| !has_limit(&v) && yes(&v, Predicate::finite)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The point `x0 > 0` at which the argument `c*x**b` of `g` has modulus 1, and `b`;
/// `None` when `b` is not a nonzero real number (`_boundary`).
fn boundary(g: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some((c, b)) = monomial(&g_argument(g), x)? else {
        return Ok(None);
    };
    if !yes(&b, Predicate::extended_real) || b == zero() {
        return Ok(None);
    }
    let x0: Basic = p2(&abs_(&unpolarify(&c, false)?)?, &d2(&int(-1), &b)?)?;
    Ok(Some((x0, b)))
}

/// `_one_sided_limit`.
fn one_sided_limit(e: &Basic, x: &Basic, x0: &Basic, direction: &str) -> OptR {
    let found = attempted(|| crate::core::limits::limit(e, x, x0, direction))?;
    Ok(found.filter(|l| !has_limit(l) && yes(l, Predicate::finite)))
}

/// `C*G` with `G` a G-function of `x` with as many upper as lower parameters: the
/// residues left of the contour for small `x`, those right of it for large `x`, as a
/// `Piecewise` in `x < x0` and `x > x0` (one expression when they agree); at `x0` the
/// mean of the one-sided limits ([PK] 3.1; their common value where the function is
/// continuous), the G-function there when they are not found. `hyperexpand` for
/// another `G` (`_expand_on_both_sides`).
fn expand_on_both_sides(term: &Basic, x: &Basic) -> R {
    let whole = || my_unpolarify(&hyperexpand(term)?);
    let (c, factors) = coeff_mul(term, x)?;
    let (gs, others): (Vec<Basic>, Vec<Basic>) = factors.into_iter().partition(is_meijerg);
    let [g] = gs.as_slice() else { return whole() };
    if g_ap(g).len() != g_bq(g).len() {
        return whole();
    }
    let rest: Basic = m2(&c, &mul_n(&others)?)?;
    let Some((x0, b)) = boundary(g, x)? else {
        return whole();
    };
    let (small, large) = if yes(&b, Predicate::positive) {
        (zero(), Basic::zoo())
    } else {
        (Basic::zoo(), zero())
    };
    let left = series_piece(&my_unpolarify(&expanded_at(g, &small)?)?, x, &d2(&x0, &int(2))?)?;
    let right = series_piece(&my_unpolarify(&expanded_at(g, &large)?)?, x, &m2(&int(2), &x0)?)?;
    let (Some(left), Some(right)) = (left, right) else {
        return whole();
    };
    if attempted(|| cancel(&s2(&left, &right)?))? == Some(zero()) {
        return m2(&rest, &left);
    }
    let below = one_sided_limit(&left, x, &x0, "-")?;
    let above = one_sided_limit(&right, x, &x0, "+")?;
    let at: Basic = match (&below, &above) {
        (Some(below), Some(above)) => {
            if cancel(&s2(below, above)?)? == zero() {
                let value: Basic = piecewise(&[(left, le(x, &x0)?), (right, true_())])?;
                return m2(&rest, &value);
            }
            d2(&a2(below, above)?, &int(2))?
        }
        _ => subs(g, x, &x0)?,
    };
    let value: Basic = piecewise(&[(left, lt(x, &x0)?), (right, gt(x, &x0)?), (at, true_())])?;
    m2(&rest, &value)
}

/// The inverse Mellin transform `f(x) = 1/(2 pi i) int_{c - i oo}^{c + i oo} F(s)
/// x**(-s) ds` of `F`, `c` in the strip `(a, b)` (`-oo` and `oo` allowed), for `x >
/// 0`, with the condition under which it holds; `None` when `F` is not a quotient of
/// gamma functions (sines, cosines, tangents, rational and exponential factors
/// allowed) or the strip is crossed by a pole (`inverse_mellin_transform`).
///
/// The value is a sum of G-functions, each written as the sum of its residues: those
/// of the poles left of the contour for small `x` and those right of it for large `x`
/// (Slater's theorem). When the two differ the value is a `Piecewise` in `x < x0` and
/// `x > x0` (`x0 = 1` for a G-function of `x`) with, at `x = x0`, the mean of the
/// one-sided limits (the inversion theorem, [PK] 3.1) or, when they are not found,
/// the G-function there. The condition is that the strip separates the poles of the
/// Mellin-Barnes integrand of each G-function (decided, or a condition on the
/// parameters when a pole's side is not: `1/(s - a)` over `(0, 1)` with the pole put
/// right of the strip needs `re(a) >= 1`) and that its Mellin transform converges at a
/// point of the strip ([L] 5.6.1): `F` is then the transform of `f`. The terms of a
/// sum whose poles in a finite strip cancel are inverted on one line of it; over an
/// infinite strip such a sum has no inverse here.
pub fn inverse_mellin_transform(f: &Basic, s: &Basic, x: &Basic, strip: &(Basic, Basic)) -> Found {
    if is(&strip.0, Predicate::extended_real) == Some(false) || is(&strip.1, Predicate::extended_real) == Some(false) {
        return Ok(None);
    }
    if is_false(&lt(&strip.0, &strip.1)?) {
        return Ok(None);
    }
    let xp: Basic = new_dummy("x", true);
    let f: Basic = subs(f, x, &xp)?;
    let found = attempted(|| inverse_mellin_meijerg(&f, s, &xp, strip))?.flatten();
    let Some(found) = found.filter(|v| !has_nan_zoo(v)) else {
        return Ok(None);
    };
    let mut terms: Vec<PowerTerm> = Vec::new();
    for term in add_args(&found) {
        match g_term(&term, &xp)? {
            Some(entry) => terms.push(entry),
            None => return Ok(None),
        }
    }
    // each term is the inverse of its part of F over the whole strip only
    // when the strip separates the poles of its Mellin-Barnes integrand: a
    // pole whose side was not decided was put right of the strip (1/(s - a)
    // over (0, oo) gave -Heaviside(x - 1)/x**a with re(a) > 1, sympy/sympy#32173
    // MH5, MH11), and the terms of a sum were inverted with a pole inside the
    // strip on different sides ((2**s - 1)/s written as two gamma quotients
    // over (-oo, oo) gave 1 + the window, MH1)
    let mut separated: Vec<Basic> = Vec::new();
    for entry in &terms {
        separated.push(within(strip, &separation_strip(entry)?)?);
    }
    let mut cond: Basic = and_(&separated);
    let mut s0: Option<Basic> = point_of(strip)?;
    if is_false(&cond) {
        // the terms inverted on one line of a finite strip: right when F is
        // regular in the strip, the poles of the terms there cancelling
        let Some(line) = contour_line(strip)? else {
            return Ok(None);
        };
        let on: (Basic, Basic) = (line.clone(), line.clone());
        for entry in &terms {
            if !is_true(&within(&on, &separation_strip(entry)?)?) {
                return Ok(None);
            }
        }
        let mut poles: Vec<Basic> = Vec::new();
        for entry in &terms {
            match term_poles(entry, strip)? {
                Some(inside) => poles.extend(inside),
                None => return Ok(None),
            }
        }
        if !removable(&f, s, &poles)? {
            return Ok(None);
        }
        cond = true_();
        s0 = Some(line);
    }
    let mut value: Basic = zero();
    for (term, (g, alpha, _)) in add_args(&found).iter().zip(&terms) {
        if let Some(s0) = &s0 {
            cond = and_(&[cond, mellin_condition(g, &xp, &a2(s0, alpha)?)?]);
            if is_false(&cond) {
                return Ok(None);
            }
        }
        let Some(expanded) = attempted(|| expand_on_both_sides(term, &xp))? else {
            return Ok(None);
        };
        value = a2(&value, &expanded)?;
    }
    if has_piecewise(&value) {
        value = piecewise_fold(&value, None)?;
    }
    Ok(Some((subs(&value, &xp, x)?, subs(&cond, &xp, x)?)))
}

// ---------------------------------------------------------------------------
// the Hankel, sine and cosine transforms

/// `value` simplified (the native `simplify`, within the time limit) when that is not
/// longer; the hyperbolic functions as exponentials first (`cosh(a*w) - sinh(a*w)` is
/// `exp(-a*w)`) (`_tidy`).
fn tidy(value: &Basic) -> R {
    let hyperbolic: bool = has_heads(value, &[Function::Sinh, Function::Cosh]) && !has_piecewise(value);
    let candidate: Basic = if hyperbolic {
        super::meijer_series::as_exponentials(value)?
    } else {
        value.clone()
    };
    use crate::simplify::simplify::{simplify, Options};
    let simpler = attempted(|| simplify(&candidate, &Options::default()))?;
    Ok(simpler
        .filter(|s| !has_nan(s) && node_count(s) <= node_count(value))
        .unwrap_or_else(|| value.clone()))
}

/// `factor*Integral(f(t)*kernel(w*t), (t, 0, oo))` by [`meijerint_definite`], computed
/// for a positive `w`.
///
/// A `w` without assumptions is taken positive. For a negative or a real `w` the value
/// at `|w|` is reflected by the `parity` of the kernel (`1` for the cosine, `-1` for
/// the sine; `0` for one of no parity, the Bessel function of a symbolic order, whose
/// transform is then given for a positive `w` only): the formula for `w > 0` is not
/// the value at a negative `w` (the cosine transform of `x**(-1/3)` at a negative `kn`
/// was `kn**(-2/3)` times a constant, complex where the transform is real,
/// sympy/sympy#32173 MH6). At `w = 0` the sine transform is 0; the value of the cosine
/// transform there is the limit of the formula when that is finite (the integral of
/// `f` converges then) (`_transform`).
fn transform(f: &Basic, t: &Basic, w: &Basic, kernel: &dyn Fn(&Basic) -> R, factor_: &Basic, parity: i64) -> Found {
    let wp: Basic = new_dummy("w", true);
    let tp: Basic = new_dummy("t", true);
    let integrand: Basic = m2(&subs(f, t, &tp)?, &kernel(&m2(&wp, &tp)?)?)?;
    let found = attempted(|| meijerint_definite(&integrand, &tp, &zero(), &oo()))?.flatten();
    let Some((value, cond)) = found.filter(|v| !is_false(&v.1) && !has_nan(&v.0)) else {
        return Ok(None);
    };
    let value_at_positive: Basic = tidy(&m2(factor_, &value)?)?;
    let at = |place: &Basic| subs(&value_at_positive, &wp, place);
    if yes(w, Predicate::positive) || !yes(w, Predicate::extended_real) {
        return Ok(Some((at(w)?, subs(&cond, &wp, w)?)));
    }
    if parity == 0 {
        return Ok(None);
    }
    let minus_w: Basic = ng(w)?;
    if yes(w, Predicate::negative) {
        return Ok(Some((m2(&int(parity), &at(&minus_w)?)?, subs(&cond, &wp, &minus_w)?)));
    }
    // a real w of unknown sign: the formula itself when it has the parity
    // of the kernel, the value at |w| reflected otherwise
    let direct: Basic = at(w)?;
    let reflected = attempted(|| {
        expand(&s2(&subs(&direct, w, &minus_w)?, &m2(&int(parity), &direct)?)?)
    })?;
    let mut result: Basic = if reflected == Some(zero()) {
        direct
    } else {
        let even: Basic = at(&abs_(w)?)?;
        if parity < 0 {
            m2(&sign(w)?, &even)?
        } else {
            even
        }
    };
    let condition: Basic = subs(&cond, &wp, &abs_(w)?)?;
    if parity < 0 && subs(&result, w, &zero())? != zero() {
        let origin: Basic = crate::core::relational::rel(RelOp::Eq, w, &zero());
        result = piecewise(&[(zero(), origin), (result, true_())])?;
    }
    Ok(Some((result, condition)))
}

/// `(g, b, true)` for `f == g*sin(b*t)`, `(g, b, false)` for `f == g*cos(b*t)`, `b` a
/// nonzero real constant; `None` otherwise (`_trigonometric_factor`).
fn trigonometric_factor(f: &Basic, t: &Basic) -> PolyResult<Option<(Basic, Basic, bool)>> {
    let factors: Vec<Basic> = mul_args(f);
    for (i, factor_) in factors.iter().enumerate() {
        if !is_fn(factor_, &[Function::Sin, Function::Cos]) {
            continue;
        }
        let argument: &Basic = &factor_.args()[0];
        let b: Basic = crate::core::function::derivative(argument, t)?;
        if b.has(t)
            || expand(&s2(argument, &m2(&b, t)?)?)? != zero()
            || b == zero()
            || !yes(&b, Predicate::extended_real)
        {
            continue;
        }
        let mut others: Vec<Basic> = factors.clone();
        others.remove(i);
        return Ok(Some((mul_n(&others)?, b, is_fn(factor_, &[Function::Sin]))));
    }
    Ok(None)
}

/// The sine (`sine`) or cosine transform of `f`. A factor `sin(b*t)` or `cos(b*t)` of
/// `f` is first taken into the kernel by the product formulas (`sin(w*t)*cos(b*t) =
/// (sin((w + b)*t) + sin((w - b)*t))/2`, ...): the transforms of the rest at the real
/// frequencies `w +- b`. The product of three functions, `exp(-t)*cos(2*t)*sin(w*t)`,
/// took the G-function integrator the whole time limit for no value
/// (sympy/sympy#32173 FT10) (`_sine_or_cosine`).
fn sine_or_cosine(f: &Basic, t: &Basic, w: &Basic, sine: bool) -> Found {
    if let Some((g, b, factor_sine)) = trigonometric_factor(f, t)? {
        if let Some(found) = by_product_formulas(&g, t, w, &b, sine, factor_sine)? {
            return Ok(Some(found));
        }
    }
    let (kernel, parity): (fn(&Basic) -> R, i64) = if sine { (sin, -1) } else { (cos, 1) };
    transform(f, t, w, &kernel, &symmetric_factor()?, parity)
}

/// The sine or cosine transform of `g*sin(b*t)` (`factor_sine`) or `g*cos(b*t)` from
/// those of `g` at `w +- b`; `None` when one of them is not found.
fn by_product_formulas(g: &Basic, t: &Basic, w: &Basic, b: &Basic, sine: bool, factor_sine: bool) -> Found {
    let frequency: Basic = crate::core::symbol::Dummy::new("omega", &[(Predicate::real, true)]).0;
    let (above, below) = (a2(w, b)?, s2(w, b)?);
    // sin(wt) cos(bt) = (sin((w + b)t) + sin((w - b)t))/2, sin(wt) sin(bt) = (cos((w - b)t) - cos((w + b)t))/2,
    // cos(wt) cos(bt) = (cos((w + b)t) + cos((w - b)t))/2, cos(wt) sin(bt) = (sin((w + b)t) - sin((w - b)t))/2
    let part_sine: bool = sine != factor_sine;
    let parts: [(Basic, i64); 2] = match (sine, factor_sine) {
        (true, true) => [(below, 1), (above, -1)],
        (false, true) => [(above, 1), (below, -1)],
        _ => [(above, 1), (below, 1)],
    };
    // (both parts are of the same kind: one transform)
    let Some((value, holds)) = sine_or_cosine(g, t, &frequency, part_sine)? else {
        return Ok(None);
    };
    let mut total: Basic = zero();
    let mut condition: Basic = true_();
    for (at, sign_) in parts {
        let part: Basic = d2(&m2(&int(sign_), &subs(&value, &frequency, &at)?)?, &int(2))?;
        total = a2(&total, &part)?;
        condition = and_(&[condition, subs(&holds, &frequency, &at)?]);
    }
    if is_false(&condition) {
        return Ok(None);
    }
    Ok(Some((tidy(&total)?, condition)))
}

/// `sqrt(2/pi)`, the factor of the sine and cosine transforms.
fn symmetric_factor() -> R {
    sqrt(&d2(&int(2), &pi())?)
}

/// The Hankel transform `int_0^oo f(r) J_nu(k r) r dr` of `f` for `k > 0` (SymPy's
/// normalisation, its own inverse for `re(nu) > -1/2` [Doetsch]), with the condition
/// under which it holds; `None` when the integral of the two G-functions is not found
/// (`hankel_transform`).
///
/// A `k` without assumptions is taken positive. For an integer order a negative or real
/// `k` gets the parity of `J_nu` (`J_nu(-z) = (-1)**nu*J_nu(z)`); for another order the
/// transform is given for a positive `k` only (`None` for a negative or real one).
pub fn hankel_transform(f: &Basic, r: &Basic, k: &Basic, nu: &Basic) -> Found {
    if !r.is_symbol() {
        return Err(type_error("the variable of the transform must be a symbol"));
    }
    // J_nu is even or odd for an integer order; otherwise k is taken positive
    let parity: i64 = match nu.as_rational().filter(|n| n.is_int()) {
        None => 0,
        Some(n) if (n.numerator() % Int::from(2)).is_zero() => 1,
        Some(_) => -1,
    };
    transform(&m2(f, r)?, r, k, &|z| besselj(nu, z), &one(), parity)
}

/// The inverse Hankel transform `int_0^oo F(k) J_nu(k r) k dk` of `F` for `r > 0`: the
/// same integral as [`hankel_transform`] (`inverse_hankel_transform`).
pub fn inverse_hankel_transform(f: &Basic, k: &Basic, r: &Basic, nu: &Basic) -> Found {
    hankel_transform(f, k, r, nu)
}

/// The sine transform `sqrt(2/pi) int_0^oo f(t) sin(w t) dt` of `f` for `w > 0`
/// (SymPy's normalisation, under which it is its own inverse), with the condition under
/// which it holds; `None` when the integral is not found (`sine_transform`).
///
/// A `w` without assumptions is taken positive; the transform is odd in `w`, so that a
/// negative `w` gets the value at `-w` with the sign changed, and a real `w` the
/// formula itself when it is odd, `sign(w)` times the value at `|w|` otherwise (0 at
/// `w = 0`).
pub fn sine_transform(f: &Basic, t: &Basic, w: &Basic) -> Found {
    sine_or_cosine(f, t, w, true)
}

/// The cosine transform `sqrt(2/pi) int_0^oo f(t) cos(w t) dt` of `f` for `w > 0`
/// (SymPy's normalisation, under which it is its own inverse) (`cosine_transform`).
///
/// A `w` without assumptions is taken positive; the transform is even in `w`, so that a
/// negative `w` gets the value at `-w`, and a real `w` the formula itself when it is
/// even, the value at `|w|` otherwise.
pub fn cosine_transform(f: &Basic, t: &Basic, w: &Basic) -> Found {
    sine_or_cosine(f, t, w, false)
}

/// The inverse sine transform of `F`, for `t > 0`: the sine transform again (the
/// normalisation is symmetric) (`inverse_sine_transform`).
pub fn inverse_sine_transform(f: &Basic, w: &Basic, t: &Basic) -> Found {
    sine_transform(f, w, t)
}

/// The inverse cosine transform of `F`, for `t > 0`: the cosine transform again (the
/// normalisation is symmetric) (`inverse_cosine_transform`).
pub fn inverse_cosine_transform(f: &Basic, w: &Basic, t: &Basic) -> Found {
    cosine_transform(f, w, t)
}
