//! The rational functions of `sympy_extras/integrals/indefinite.py`: the
//! partial fractions whose poles need Cardano's or Ferrari's formulas are
//! integrated as sums over their poles, the others by `ratint`
//! (`_split_over_constants`, `_split_over_rationals`, `_by_residues`).

use super::{replaced, Basic, Head, PolyResult, R};
use crate::core::symbol::Dummy;
use crate::error::PolyError;
use crate::integrals::ellipticfractions::{coefficients, get, number_field, top, AlgebraicConstants, Constants};
use crate::integrals::expression::{ex, E};
use crate::integrals::logarithmic::{expand, mul_args, soft};
use crate::integrals::risch::rationaltools::{ratint, ratint_ratpart, Integrand};
use crate::numbers::{denom, Int, Rat};
use crate::polys::densearith::{dup_div, dup_mul};
use crate::polys::densetools::dup_shift;
use crate::polys::domains::algebraicfield::{AlgebraicElement, AlgebraicField};
use crate::polys::domains::domain::Domain;
use crate::polys::euclidtools::dup_invert;
use crate::polys::factortools::dup_ext_factor;
use crate::polys::polytools::{Poly, PolyOrExpr};

/// A term of a decomposition into partial fractions, with whether the roots
/// of its denominator are given by Cardano's or Ferrari's formulas or not
/// at all.
type Term = (Basic, bool);

fn is_number_radical(node: &Basic) -> Option<&Rat> {
    if !node.is_pow() {
        return None;
    }
    node.args()[1].as_rational().filter(|q| !q.is_int())
}

/// The roots `b**(1/q)` of positive rational numbers in `e`; `None` when
/// there is a root of another base (`_roots_of_rationals`).
fn roots_of_rationals(e: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        let Some(exponent) = is_number_radical(&node) else {
            continue;
        };
        let base: &Basic = &node.args()[0];
        if !base.as_rational().is_some_and(|b| *b > Rat::ZERO) {
            return Ok(None);
        }
        let root: Basic = ex(base)
            .pow(Basic::from_rational(Rat::ONE / Rat::from(denom(exponent))))
            .get()?;
        if !found.contains(&root) {
            found.push(root);
        }
    }
    Ok(Some(found))
}

/// `s` and the largest `k` for which `Q` is a polynomial in `(x - s)**k`,
/// `s` the mean of its roots (`_centre`).
fn centre(q: &[AlgebraicElement], k: &AlgebraicField) -> PolyResult<(AlgebraicElement, usize)> {
    let n: usize = q.len() - 1;
    let mean: AlgebraicElement = k.mul(&q[1], &k.invert(&k.mul(&q[0], &k.from_int(-(n as i64))))?);
    let mut step: usize = 0;
    for (i, c) in dup_shift(q, &mean, k).iter().enumerate() {
        if !k.is_zero(c) {
            step = gcd(step, n - i);
        }
    }
    Ok((mean, step))
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The partial fraction `part/factor**multiplicity`, with whether the roots
/// of the irreducible `factor`, of degree 3 or more, are given by Cardano's
/// or Ferrari's formulas or not at all: not those of a polynomial in `(x -
/// s)**k` of degree 1 or 2 in it. Over the latter the powers of `x - s` in
/// the numerator are taken apart by their residues modulo `k`: the residues
/// of `(x + 1)/(x**4 + sqrt(2)*x**2 + 1)` are the roots of a general
/// quartic, those of its two terms the roots of biquadratic ones
/// (`_terms_over`).
fn terms_over(
    part: &[AlgebraicElement],
    factor: &[AlgebraicElement],
    multiplicity: usize,
    field: &AlgebraicConstants,
    x: &Basic,
) -> PolyResult<Vec<Term>> {
    let k: &AlgebraicField = field.domain();
    let below: Basic = ex(field.polynomial(factor, x)).pow(multiplicity as i64).get()?;
    let whole: Basic = (ex(field.polynomial(part, x)) / &below).get()?;
    if factor.len() < 4 {
        return Ok(vec![(whole, false)]);
    }
    let (mean, step) = centre(factor, k)?;
    if factor.len() - 1 > 2 * step {
        return Ok(vec![(whole, true)]);
    }
    if multiplicity > 1 {
        return Ok(vec![(whole, false)]);
    }
    let centred: Vec<AlgebraicElement> = dup_shift(part, &mean, k);
    let last: usize = centred.len() - 1;
    let y: Basic = (ex(x) - field.expression(&mean)).get()?;
    let mut terms: Vec<Term> = Vec::new();
    for residue in 0..step {
        let mut kept: Vec<Basic> = Vec::new();
        for (i, c) in centred.iter().enumerate() {
            if !k.is_zero(c) && (last - i) % step == residue {
                kept.push((ex(field.expression(c)) * ex(&y).pow((last - i) as i64)).get()?);
            }
        }
        if !kept.is_empty() {
            terms.push(((ex(crate::core::add::add(&kept)) / &below).get()?, false));
        }
    }
    Ok(if terms.len() > 1 { terms } else { vec![(whole, false)] })
}

/// The antiderivative `sum p(r)/q'(r)*log(x - r)` over the roots `r` of the
/// square-free `q`, `deg p < deg q`. (In the form of Lazard, Rioboo and
/// Trager, `sum s*log(S(s, x))` over the roots `s` of the resultant, the
/// arguments may cross the branch cut of the logarithm between the poles;
/// `x - r` with a complex `r` does not.) (`_over_the_poles`)
fn over_the_poles(p: &Basic, q: &Basic, x: &Basic) -> R {
    let t: Basic = Dummy::new("t", &[]).0;
    let rule: Vec<(Basic, Basic)> = vec![(x.clone(), t.clone())];
    let slope: Basic = crate::core::function::diff(q, &[(x.clone(), 1)])?;
    let residue: E = ex(replaced(p, &rule)) / replaced(&slope, &rule);
    let logarithm: Basic = crate::functions::elementary::exponential::log(&(ex(x) - &t).get()?)?;
    let body: Basic = (residue * &logarithm).get()?;
    Ok(crate::polys::rootoftools::node(&replaced(q, &rule)?, &t, &body, &t))
}

/// The proper part of the rational function `f` of `x`, whose coefficients
/// are numbers with roots of rational numbers, as partial fractions over
/// the number field of the coefficients, and its polynomial part; `f` alone
/// when the coefficients have no root. With each term whether the roots of
/// its denominator, a power of an irreducible polynomial, need Cardano's
/// formulas ([`terms_over`]). The logarithmic part of the whole fraction
/// has the roots of a polynomial of the degree of the denominator: `1/(x**3
/// - 12*11**(1/3)*x/11 + 1)` had Cardano's formulas with nested complex
/// cube roots, on which the checks of the antiderivative took minutes, and
/// has the pole `11**(-1/3)` (`_split_over_constants`).
fn split_over_constants(f: &Basic, x: &Basic) -> PolyResult<Vec<Term>> {
    let whole: Vec<Term> = vec![(f.clone(), false)];
    if !only_variable(f, x) || f.preorder().iter().any(|n| matches!(n.head(), Head::ImaginaryUnit)) {
        return Ok(whole);
    }
    match roots_of_rationals(f)? {
        Some(radicals) if radicals.is_empty() => return split_over_rationals(f, x),
        Some(_) => {}
        None => return Ok(whole),
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(f)?;
    let (Some(p), Some(q)) = (coefficients(&numerator, x)?, coefficients(&denominator, x)?) else {
        return Ok(whole);
    };
    if p.is_empty() || top(&q) < 3 {
        return Ok(whole);
    }
    // the roots in the expanded coefficients: sqrt(2)*sqrt(3) is sqrt(6)
    // there, which is not one of those of f (the denominator (x**2 - 2)*(x -
    // sqrt(2))*(x + sqrt(3)) was not factored)
    let mut parts: Vec<Basic> = p.values().cloned().collect();
    for c in q.values() {
        parts.push((ex(c) * x).get()?);
    }
    let Some(mut constants) = roots_of_rationals(&crate::core::add::add(&parts)?)?.filter(|c| !c.is_empty()) else {
        return Ok(whole);
    };
    constants.sort_by_cached_key(Basic::to_string);
    let Some(field) = number_field(&constants)? else {
        return Ok(whole);
    };
    let field: AlgebraicConstants = AlgebraicConstants::new(field);
    let k: &AlgebraicField = field.domain();
    let mut dense: Vec<Vec<AlgebraicElement>> = Vec::new();
    for collected in [&p, &q] {
        let mut row: Vec<AlgebraicElement> = Vec::new();
        for n in (0..=top(collected)).rev() {
            match field.element(&get(collected, n))? {
                Some(c) => row.push(c),
                None => return Ok(whole),
            }
        }
        dense.push(row);
    }
    let (lead, factors) = dup_ext_factor(&dense[1], k)?;
    if factors.is_empty() || (factors.len() == 1 && factors[0].0.len() < 4) {
        return Ok(whole);
    }
    let inverse: AlgebraicElement = k.invert(&lead)?;
    let p: Vec<AlgebraicElement> = dense[0].iter().map(|c| k.mul(c, &inverse)).collect();
    let mut powers: Vec<Vec<AlgebraicElement>> = Vec::new();
    let mut product: Vec<AlgebraicElement> = vec![k.one()];
    for (factor, multiplicity) in &factors {
        let mut power: Vec<AlgebraicElement> = vec![k.one()];
        for _ in 0..*multiplicity {
            power = dup_mul(&power, factor, k);
        }
        product = dup_mul(&product, &power, k);
        powers.push(power);
    }
    let (quotient, rest) = dup_div(&p, &product, k)?;
    let mut terms: Vec<Term> = Vec::new();
    if !quotient.is_empty() {
        terms.push((field.polynomial(&quotient, x)?, false));
    }
    for ((factor, multiplicity), power) in factors.iter().zip(&powers) {
        let others: Vec<AlgebraicElement> = dup_div(&product, power, k)?.0;
        let scaled: Vec<AlgebraicElement> = dup_mul(&rest, &dup_invert(&others, power, k)?, k);
        let part: Vec<AlgebraicElement> = dup_div(&scaled, power, k)?.1;
        if !part.is_empty() {
            terms.extend(terms_over(&part, factor, *multiplicity, &field, x)?);
        }
    }
    Ok(terms)
}

fn only_variable(f: &Basic, x: &Basic) -> bool {
    let free = f.free_symbols();
    free.len() == 1 && free.contains(x)
}

/// Whether the roots of the irreducible `q` with rational coefficients are
/// written by Cardano's formulas in complex radicals (a cubic with three
/// real roots, the casus irreducibilis) or by Ferrari's (a quartic which is
/// not biquadratic in `x - s`, `s` the mean of its roots)
/// (`_needs_formulas`).
fn needs_formulas(q: &Poly, x: &Basic) -> PolyResult<bool> {
    match q.degree(0)? {
        3 => Ok(match q.discriminant()? {
            PolyOrExpr::Expr(d) => d.as_rational().is_some_and(|d| *d > Rat::ZERO),
            PolyOrExpr::Poly(_) => false,
        }),
        4 => {
            let coefficients: Vec<Basic> = q.all_coeffs()?;
            let mean: E = -ex(&coefficients[1]) / (ex(4) * &coefficients[0]);
            let shifted: Basic = (ex(x) + mean).get()?;
            let centred: Basic = expand(&replaced(&q.as_expr()?, &[(x.clone(), shifted)])?)?;
            Ok(Poly::new(&centred, std::slice::from_ref(x))?.nth(&[1])? != Basic::zero())
        }
        _ => Ok(false),
    }
}

/// `Poly(e, x, domain='QQ')`, `None` when it is not one.
fn over_rationals(e: &Basic, x: &Basic) -> PolyResult<Option<Poly>> {
    let found: Option<Poly> = soft(Poly::new(e, std::slice::from_ref(x)))?;
    Ok(found.filter(|p| p.domain.params.is_empty() && !p.domain.fraction))
}

/// [`split_over_constants`] for rational coefficients: the partial
/// fractions over the irreducible factors of the denominator whose roots
/// need the formulas of [`needs_formulas`], each with `true`, and the rest
/// of `f` as one term with `false`; `f` alone when no factor needs them.
/// (The bug: `1/(x**4 + x + 1)` had Ferrari's formulas in nested complex
/// radicals, whose checks took 43 s, and `1/(x**3 - 3*x + 1)` Cardano's,
/// 30 s: the sum over the poles is SymPy's answer for both.)
/// (`_split_over_rationals`)
fn split_over_rationals(f: &Basic, x: &Basic) -> PolyResult<Vec<Term>> {
    let whole: Vec<Term> = vec![(f.clone(), false)];
    let denominator: Basic = crate::core::expr::as_numer_denom(f)?.1;
    let Some(below) = over_rationals(&denominator, x)? else {
        return Ok(whole);
    };
    if below.degree(0)? < 3 {
        return Ok(whole);
    }
    let Some((_, factors)) = soft(below.factor_list())? else {
        return Ok(whole);
    };
    let mut needing: Vec<(Poly, usize)> = Vec::new();
    for (q, k) in factors {
        if needs_formulas(&q, x)? {
            needing.push((q, k));
        }
    }
    if needing.is_empty() {
        return Ok(whole);
    }
    let mut groups: Vec<Vec<Basic>> = vec![Vec::new(); needing.len()];
    let mut rest: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&crate::polys::partfrac::apart(f, Some(x), false)?) {
        let Some(bottom) = over_rationals(&crate::core::expr::as_numer_denom(&term)?.1, x)? else {
            return Ok(whole);
        };
        let mut home: Option<usize> = None;
        for (i, (q, _)) in needing.iter().enumerate() {
            if bottom.degree(0)? > 0 && bottom.div(q)?.1.is_zero() {
                home = Some(i);
                break;
            }
        }
        match home {
            Some(i) => groups[i].push(term),
            None => rest.push(term),
        }
    }
    let mut terms: Vec<Term> = Vec::new();
    if !rest.is_empty() {
        terms.push((crate::core::add::add(&rest)?, false));
    }
    for ((q, k), group) in needing.iter().zip(&groups) {
        if group.is_empty() {
            continue;
        }
        // (over q**k itself: the rational part of Hermite's reduction needs
        // the power as the denominator)
        let power: Basic = ex(q.as_expr()?).pow(*k as i64).get()?;
        let numerator: Basic = super::cancel(&(ex(crate::core::add::add(group)) * &power).get()?)?;
        terms.push(((ex(&numerator) / &power).get()?, true));
    }
    Ok(terms)
}

/// The antiderivative of the proper `f`, its denominator a power of an
/// irreducible polynomial: the rational part of Hermite's reduction and
/// [`over_the_poles`] (`_by_residues`).
fn by_residues(f: &Basic, x: &Basic) -> R {
    let (mut numerator, mut denominator) = crate::core::expr::as_numer_denom(f)?;
    let mut rational: Basic = Basic::zero();
    if mul_args(&denominator).iter().any(|e| e.is_pow() && e.args()[0].has(x)) {
        // (a power, or a power times a number: 127*(x**3 - 3*x + 1)**2)
        let rest: Basic;
        (rational, rest) = ratint_ratpart(&numerator, &denominator, x)?;
        if rest == Basic::zero() {
            return Ok(rational);
        }
        (numerator, denominator) = crate::core::expr::as_numer_denom(&rest)?;
    }
    denominator = expand(&denominator)?;
    let lead: Basic = match coefficients(&denominator, x)? {
        Some(collected) if !collected.is_empty() => get(&collected, top(&collected)),
        _ => Basic::one(),
    };
    if lead.as_rational().is_some() {
        // (601*x**3 + 601*sqrt(2)*x + 601)
        numerator = expand(&(ex(&numerator) / &lead).get()?)?;
        denominator = expand(&(ex(&denominator) / &lead).get()?)?;
    }
    (ex(&rational) + over_the_poles(&numerator, &denominator, x)).get()
}

/// The antiderivative of a rational function (`by_parts` of `_rational`).
pub(super) fn antiderivative(f: &Basic, x: &Basic) -> R {
    // with parameters, the partial fractions one by one: the logarithmic
    // part of the whole has the roots of the resultant, rational functions
    // of the parameters with poles at values at which the integral is an
    // ordinary one; (the roots of x**3 + sqrt(2)*x + 1 by Cardano's
    // formulas: the checks of the antiderivative took 43 s)
    let terms: Vec<Term> = if f.free_symbols().iter().any(|s| s != x) {
        crate::core::expr::terms_of(&crate::polys::partfrac::apart(f, Some(x), false)?)
            .into_iter()
            .map(|term| (term, false))
            .collect()
    } else {
        split_over_constants(f, x)?
    };
    let symbol: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
    let mut parts: Vec<Basic> = Vec::new();
    for (term, formulas) in &terms {
        parts.push(if *formulas {
            by_residues(term, x)?
        } else {
            ratint(&Integrand::of(term)?, x, &symbol, None)?
        });
    }
    crate::core::add::add(&parts)
}

/// Whether `f` is a rational function of `x` with number coefficients and
/// `F` has a root of a number which is not a square root of a positive
/// rational one (`(-1)**(1/3)`, a cube root, a radical under a radical)
/// (`_radical_rational_antiderivative`).
pub(super) fn has_radical_antiderivative(big_f: &Basic, f: &Basic, x: &Basic) -> bool {
    if !only_variable(f, x) || !only_variable(big_f, x) || !crate::integrals::logarithmic::is_rational_function(f, x) {
        return false;
    }
    big_f.preorder().iter().any(|node| {
        if node.has(x) {
            return false;
        }
        is_number_radical(node).is_some_and(|exponent| {
            denom(exponent) != Int::from(2u8) || !node.args()[0].as_rational().is_some_and(|b| *b >= Rat::ZERO)
        })
    })
}

/// The norms `u**2 - v**2*R` free of `x` of the bases of negative powers
/// and the arguments of logarithms `u + v*sqrt(R)` in `e` (`u`, `v`, `R`
/// with `x`): at a zero of the norm in the parameters the base vanishes on
/// a whole interval of `x` (`x + sqrt(x**2 + a)` for `x < 0` at `a = 0`),
/// where `e` is no longer an antiderivative though it may still be defined
/// (the bug: the antiderivative of `sqrt(x**2 + a)`, `(x + sqrt(a +
/// x**2))**2/8 - a**2/(8*(x + sqrt(a + x**2))**2) + ...`, was `(x +
/// Abs(x))**2/8` at `a = 0`, constant for `x < 0`)
/// (`_vanishing_radical_norms`).
pub(super) fn vanishing_radical_norms(e: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::core::assumptions::Predicate;
    use crate::core::basic::Function;
    let mut bases: Vec<Basic> = Vec::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_pow() || n.is_function(Function::Log))) {
        if node.is_function(Function::Log) || crate::core::expr::is(&node.args()[1], Predicate::negative) == Some(true)
        {
            bases.push(node.args()[0].clone());
        }
    }
    let mut norms: Vec<Basic> = Vec::new();
    for base in &bases {
        if !base.has(x) {
            continue;
        }
        let half: Basic = Basic::half();
        let radicals: Vec<Basic> = base.atoms(Some(&|n: &Basic| {
            n.is_pow() && n.args()[1] == half && n.args()[0].has(x)
        }));
        let [radical] = radicals.as_slice() else {
            continue;
        };
        let t: Basic = Dummy::new("t", &[]).0;
        let marked: Basic = base.xreplace(&std::collections::HashMap::from([(radical.clone(), t.clone())]));
        let radicand: &Basic = &radical.args()[0];
        let Some((u, v)) = modulo_square(&expand(&marked)?, &t, radicand)? else {
            continue;
        };
        if v == Basic::zero() {
            continue;
        }
        let mut norm: Basic = expand(&(ex(&u).pow(2) - ex(&v).pow(2) * radicand).get()?)?;
        if norm.has(x) {
            // a norm (x + 1)**2*(a**2 - 4) (or (2 - a)/x) vanishes identically where the content in x of its
            // numerator does (the bug: the antiderivative of the derivative of 3*log(x + 1 + sqrt(x**2 + a*x +
            // 1)) - sqrt(x**2 + a*x + 1)/(x + 1) has the denominator 2*x**2 + (a + 2)*x + a + 2*(x +
            // 1)*sqrt(x**2 + a*x + 1), which vanishes for x < 1 at a = -2 and for x < -1 at a = 2, and had no
            // case there)
            norm = content_in(&crate::simplify::radsimp::fraction(&super::cancel(&norm)?)?.0, x)?;
        }
        if !norm.has(x) && !norm.free_symbols().is_empty() && !norms.contains(&norm) {
            norms.push(norm);
        }
        // the base of an Euler substitution, -1 + (sqrt(a*x**2 + 1) - 1)/x, is constant where the radicand
        // loses its degree in x (the bug: the antiderivative of 2/((x + 1)*sqrt(a*x**2 + 1)) had no case at a =
        // 0, where it is a constant, log(0))
        if polynomial_in(radicand, x) {
            let leading: Basic = match Poly::new(radicand, std::slice::from_ref(x)).and_then(|p| p.LC()) {
                Ok(leading) => leading,
                Err(PolyError::Polys(..)) => continue,
                Err(error) => return Err(error),
            };
            if !leading.free_symbols().is_empty() && !norms.contains(&leading) {
                norms.push(leading);
            }
        }
    }
    Ok(norms)
}

fn polynomial_in(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true)
}

/// The leading coefficients with parameters of the polynomials of the
/// `RootSum` in `e`: at a zero the degree drops, roots (residues) go to
/// infinity and the sum over the remaining ones is no longer an
/// antiderivative, though it is defined (the bug: the antiderivative of
/// `1/(x**3 + a)`, `RootSum(27*_t**3*a**2 - 1, Lambda(_t, _t*log(3*_t*a +
/// x)))`, had no case at `a = 0`, where the sum over the roots of `-1` is
/// `0`) (`_vanishing_leading_coefficients`).
pub(super) fn vanishing_leading_coefficients(e: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::polys::rootoftools;
    let mut leading: Vec<Basic> = Vec::new();
    for node in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::RootSum))) {
        let (f, _, _, t) = rootoftools::parts(&node);
        let coefficients: Vec<Basic> = rootoftools::polynomial_coefficients(f, t)?;
        let Some(lc) = coefficients.first() else {
            continue;
        };
        if !lc.has(x) && !lc.free_symbols().is_empty() && !leading.contains(lc) {
            leading.push(lc.clone());
        }
    }
    Ok(leading)
}

/// `(u, v)` with `e == u + v*t` modulo `t**2 == R`, `e` a polynomial in
/// `t`; `None` when it is not one (`_modulo_square`).
fn modulo_square(e: &Basic, t: &Basic, r: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let mut u: Vec<Basic> = Vec::new();
    let mut v: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(&expand(e)?) {
        let (coefficient, power_of_t) = crate::core::expr::as_independent(&term, t, false)?;
        let power: i64 = if power_of_t == Basic::one() {
            0
        } else if power_of_t == *t {
            1
        } else if power_of_t.is_pow() && power_of_t.args()[0] == *t {
            let exponent: Option<i64> = power_of_t.args()[1]
                .as_rational()
                .filter(|q| q.is_int())
                .and_then(|q| i64::try_from(q.numerator()).ok());
            match exponent {
                Some(n) if n > 0 => n,
                _ => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        let part: Basic = (ex(&coefficient) * ex(r).pow(power / 2)).get()?;
        if power % 2 == 0 {
            u.push(part);
        } else {
            v.push(part);
        }
    }
    Ok(Some((
        expand(&crate::core::add::add(&u)?)?,
        super::cancel(&expand(&crate::core::add::add(&v)?)?)?,
    )))
}

/// The gcd of the coefficients of the polynomial `e` in `x`; `e` itself
/// when it is not a polynomial in `x` (`_content_in`).
fn content_in(e: &Basic, x: &Basic) -> R {
    if !polynomial_in(e, x) {
        return Ok(e.clone());
    }
    let compute = || -> R {
        let coefficients: Vec<Basic> = Poly::new(e, std::slice::from_ref(x))?.all_coeffs()?;
        let mut content: Basic = coefficients[0].clone();
        for coefficient in &coefficients[1..] {
            content = crate::polys::polytools::gcd_expr(&content, coefficient, &[])?;
        }
        Ok(content)
    };
    match compute() {
        Err(PolyError::Polys(..)) => Ok(e.clone()),
        other => other,
    }
}
