//! Port of `sympy_extras/concrete/products.py`: the evaluation of
//! `Product(f, (k, a, n))` (`eval_product`, `product_doit`, `product`):
//! direct products, the roots of a polynomial term as rising factorials,
//! products of products, powers with a summed exponent, deltas.

#![allow(clippy::mutable_key_type)]

use crate::concrete::delta::Limit;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn mul_all(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn rf(a: &Basic, k: &Basic) -> R {
    crate::functions::combinatorial::factorials::rf(a, k)
}
fn count_of(n: &Basic, a: &Basic) -> R {
    a2(&s2(n, a)?, &int(1))
}
fn tuple(l: &Limit) -> Basic {
    Basic::new(Head::Tuple, vec![l.0.clone(), l.1.clone(), l.2.clone()])
}
fn as_int(e: &Basic) -> Option<i64> {
    match e.head() {
        Head::Rational {
            integer_class: true, ..
        } => i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok(),
        _ => None,
    }
}

fn eval_product_direct(term: &Basic, limits: &Limit) -> R {
    let (k, a, n) = limits;
    let count: i64 = as_int(&count_of(n, a)?).ok_or_else(|| PolyError::Value("an integer count".to_string()))?;
    let factors: Vec<Basic> = (0..count)
        .map(|j| subs(term, k, &a2(a, &int(j))?))
        .collect::<PolyResult<_>>()?;
    mul_all(&factors)
}

fn doit_of(term: &Basic, limits: &Limit) -> R {
    let p: Basic = crate::concrete::expr_with_limits::product_(term, &[tuple(limits)])?;
    if matches!(p.head(), Head::Product) {
        return product_doit(&p, true);
    }
    Ok(p)
}

/// The product of `term` over the limits, `None` when it is not found
/// (`eval_product`).
pub fn eval_product(term: &Basic, limits: &Limit) -> OptR {
    let (k, a, n) = limits;
    if !term.free_symbols().contains(k) {
        if is(&s2(term, &int(1))?, Predicate::zero) == Some(true) {
            return Ok(Some(int(1)));
        }
        let power: Basic = pw(term, &count_of(n, a)?)?;
        if matches!(n.head(), Head::Infinity) && !matches!(a.head(), Head::NegativeInfinity) {
            // (the product of a constant to infinity converges where it is 1: (2**(a - b))**oo had no case a = b)
            if let Some(conditions) = unit_conditions(term)? {
                let cases: Option<Basic> = isolated_points(term, k, a, &conditions)?;
                if let Some(cases) = cases.filter(|c| matches!(c.head(), Head::Piecewise)) {
                    let known: usize = cases.args().len() - 1;
                    let mut pairs: Vec<(Basic, Basic)> = cases.args()[..known]
                        .iter()
                        .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
                        .collect();
                    pairs.push((power, crate::core::logic::true_()));
                    return Ok(Some(crate::functions::elementary::piecewise::piecewise(&pairs)?));
                }
            }
        }
        return Ok(Some(power));
    }
    let rational: bool = is_rational_in(term, k);
    if matches!(n.head(), Head::Infinity) && !matches!(a.head(), Head::NegativeInfinity) && rational {
        return infinite_rational_product(term, k, a);
    }
    if matches!(n.head(), Head::Infinity) && !matches!(a.head(), Head::NegativeInfinity) {
        if let Some(exponent) = exponent_of(term, k)? {
            // exp(h(k)) or c**h(k): the product converges with the sum of h, at isolated values of the
            // parameters for a sum which diverges for the others (exp((a - b)/k) at a = b)
            let mut excluded: std::collections::BTreeSet<Basic> = a.free_symbols().into_iter().collect();
            excluded.insert(k.clone());
            let parameters: Vec<Basic> = parameters_of(&exponent, &excluded);
            let conditions: Option<Vec<Basic>> = if parameters.is_empty() {
                None
            } else {
                super::common_zeros::sum_convergence_conditions(&exponent, k, &parameters)?
            };
            if let Some(conditions) = conditions {
                let isolated: Option<Basic> = isolated_points(term, k, a, &conditions)?;
                if isolated.is_some() {
                    return Ok(isolated);
                }
            }
        }
    }
    if matches!(a.head(), Head::NegativeInfinity) && !matches!(n.head(), Head::Infinity) && rational {
        let minus: std::collections::HashMap<Basic, Basic> =
            [(k.clone(), crate::core::mul::neg(k)?)].into_iter().collect();
        let mirrored: Basic = crate::core::function::xreplace_evaluated(term, &minus)?;
        return infinite_rational_product(&mirrored, k, &crate::core::mul::neg(n)?);
    }
    if a == n {
        return Ok(Some(subs(term, k, a)?));
    }
    if term
        .preorder()
        .iter()
        .any(|e| matches!(e.head(), Head::Function(Function::KroneckerDelta)))
        && crate::concrete::delta::has_simple_delta(term, k)?
    {
        return Ok(Some(crate::concrete::delta::deltaproduct(term, limits)?));
    }
    let dif: Basic = s2(n, a)?;
    let definite: Option<i64> = as_int(&dif);
    if definite.is_some_and(|d| d < 100) {
        return Ok(Some(eval_product_direct(term, limits)?));
    }
    let polynomial: bool = crate::core::expr::polynomial_like(
        term,
        std::slice::from_ref(k),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true);
    if polynomial {
        let poly = match crate::polys::polytools::Poly::new(term, std::slice::from_ref(k)) {
            // algebraic coefficients: the roots below are over QQ and
            // polynomial domains
            Ok(p) if is_ex(&p) => return eval_polynomial_ex(term, limits),
            Ok(p) => p,
            Err(PolyError::Polys(crate::error::PolysErrorKind::CoercionFailed, _)) => {
                return eval_polynomial_ex(term, limits)
            }
            Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
                return eval_polynomial_ex(term, limits)
            }
            Err(e) => return Err(e),
        };
        let (mut big_a, mut big_b, mut big_d) = (int(1), int(1), int(1));
        let found = crate::polys::polyroots::roots(term, std::slice::from_ref(k), true, true, None)?;
        let mut multiplicity: i64 = 0;
        for (r, m) in found.iter() {
            let m: i64 = *m as i64;
            multiplicity += m;
            big_a = m2(&big_a, &pw(&rf(&s2(a, r)?, &count_of(n, a)?)?, &int(m))?)?;
            big_d = m2(&big_d, &pw(&s2(k, r)?, &int(m))?)?;
        }
        // SymPy builds Q = prod((n - r)**m), a constant in k, and takes the
        // product of quo(poly, Q.as_poly(k)), the whole polynomial again:
        // wrong when some roots are found, a recursion without end when none
        // is. The remaining factor is the monic cofactor of the roots found,
        // and with no root found the other methods are tried (issue #25)
        if multiplicity > 0 {
            if multiplicity < poly.degree(0)? {
                let divisor = crate::polys::polytools::Poly::new(&big_d, std::slice::from_ref(k))?;
                let cofactor: Basic = poly.div(&divisor)?.0.monic()?.as_expr()?;
                big_b = doit_of(&cofactor, limits)?;
            }
            let lc: Basic = poly.LC()?;
            return Ok(Some(m2(&m2(&pw(&lc, &count_of(n, a)?)?, &big_a)?, &big_b)?));
        }
    }
    if term.is_add() {
        let factored: Basic = crate::core::exprtools::factor_terms(term, false, false, true, true)?;
        if factored.is_mul() {
            return eval_product(&factored, limits);
        }
    } else if term.is_mul() {
        let without_k: Basic = mul_all(&term.args().iter().filter(|f| !f.has(k)).cloned().collect::<Vec<_>>())?;
        let with_k: Vec<Basic> = term.args().iter().filter(|f| f.has(k)).cloned().collect();
        let count: Basic = count_of(n, a)?;
        if with_k.len() >= 2 {
            let mut exclude: Vec<Basic> = Vec::new();
            let mut include: Vec<Basic> = Vec::new();
            for t in &with_k {
                match eval_product(t, limits)? {
                    Some(p) => exclude.push(p),
                    None => include.push(t.clone()),
                }
            }
            if exclude.is_empty() {
                return Ok(None);
            }
            let rest: Basic = doit_of(&mul_all(&include)?, limits)?;
            return Ok(Some(m2(&m2(&pw(&without_k, &count)?, &mul_all(&exclude)?)?, &rest)?));
        }
        let p1: Basic = match eval_product(&with_k[0], limits)? {
            Some(p) => p,
            None => doit_of(&with_k[0], limits)?,
        };
        return Ok(Some(m2(&pw(&without_k, &count)?, &p1)?));
    } else if term.is_pow() {
        let (base, exponent) = (&term.args()[0], &term.args()[1]);
        if !base.has(k) {
            let s: Basic = crate::concrete::summations::summation(exponent, limits)?;
            return Ok(Some(pw(base, &s)?));
        }
        if !exponent.has(k) {
            let p2: Option<Basic> = power_product(base, exponent, limits)?;
            if p2.is_some() {
                return Ok(p2);
            }
        }
    } else if matches!(term.head(), Head::Product) {
        let evaluated: Basic = product_doit(term, true)?;
        // (a product which stays one: SymPy evaluates it again without end, sympy/sympy#31288 P9)
        if !matches!(evaluated.head(), Head::Product) {
            return eval_product(&evaluated, limits);
        }
    }
    if definite.is_some() {
        return Ok(Some(eval_product_direct(term, limits)?));
    }
    Ok(None)
}

/// The integers below the range at which a zero or a pole of a base is looked
/// for (`_ZEROS_BELOW`).
const ZEROS_BELOW: i64 = 50;

/// The product of `base**exponent`, the exponent free of the index: the power
/// of the product of the bases for an integer exponent and for bases which are
/// not negative. A constant factor `c` of a polynomial base is taken out before
/// (`sqrt(-k)` is `I*sqrt(k)` for `k > 0`); `None` when the signs are not known.
/// SymPy takes the power of the product always: `sqrt(-4)*sqrt(-3)` as
/// `sqrt(12)` (sympy/sympy#31288, P1; `_power_product`).
fn power_product(base: &Basic, exponent: &Basic, limits: &Limit) -> OptR {
    let (k, a, n) = limits;
    let raised = |whole: Option<Basic>| -> OptR { whole.map(|w| pw(&w, exponent)).transpose() };
    if is(exponent, Predicate::integer) == Some(true) {
        return raised(eval_product(base, limits)?);
    }
    if not_negative_over(base, limits)? {
        return raised(eval_product(base, limits)?);
    }
    let p = match crate::concrete::gosper::UPoly::of(base, k) {
        Ok(p) => p,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let constant: Basic = p.lc();
    let monic: Basic = p.monic()?.as_expr(k)?;
    if constant == int(1) || !not_negative_over(&monic, limits)? {
        return Ok(None);
    }
    let Some(whole) = eval_product(&monic, limits)? else {
        return Ok(None);
    };
    Ok(Some(m2(
        &pw(&constant, &m2(exponent, &count_of(n, a)?)?)?,
        &pw(&whole, exponent)?,
    )?))
}

/// Whether the values of `base` in the range are known not to be negative,
/// those between the bounds of a reversed range as well (Karr's convention)
/// when the range may be one, up to the first zero or pole below the lower
/// bound: beyond it the product of the bases is 0 or `zoo` as the one of their
/// powers (`_not_negative_over`).
fn not_negative_over(base: &Basic, limits: &Limit) -> PolyResult<bool> {
    use crate::core::relational::{ge, le};
    let (k, a, n) = limits;
    let whole: Basic =
        crate::core::symbol::Dummy::new(&super::common_zeros::symbol_name(k), &[(Predicate::integer, true)]).0;
    let seconds: Option<f64> = crate::settings::settings().timeout.map(|t| t / 10.0);
    let known = |e: &Basic, conditions: &[Basic]| -> PolyResult<bool> {
        if let Some(decided) = is(e, Predicate::nonnegative) {
            return Ok(decided);
        }
        let found = crate::timeout::attempt_within(seconds, || {
            crate::assumptions::ask::ask(&ge(e, &int(0))?, conditions, None)
        })?;
        Ok(found == Some(Some(true)))
    };
    let anywhere: Basic = subs(base, k, &whole)?;
    if known(&anywhere, &[])? {
        return Ok(true);
    }
    let mut inside: Vec<Basic> = Vec::new();
    if is(a, Predicate::extended_real) == Some(true) && is(n, Predicate::extended_real) == Some(true) {
        for bound in [ge(&whole, a)?, le(&whole, n)?] {
            if bound != crate::core::logic::true_() {
                inside.push(bound);
            }
        }
    }
    let offset: Basic =
        crate::core::symbol::Dummy::new("offset", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    if !(known(&subs(base, k, &a2(a, &offset)?)?, &[])? || (!inside.is_empty() && known(&anywhere, &inside)?)) {
        return Ok(false);
    }
    if is(&count_of(n, a)?, Predicate::extended_nonnegative) == Some(true) {
        return Ok(true);
    }
    for step in 1..ZEROS_BELOW {
        crate::timeout::check()?;
        let value: Basic = subs(base, k, &s2(a, &int(step))?)?;
        if is(&value, Predicate::zero) == Some(true) || matches!(value.head(), Head::ComplexInfinity) {
            return Ok(true);
        }
        if is(&value, Predicate::nonnegative) != Some(true) {
            return Ok(false);
        }
    }
    Ok(false)
}

/// Whether the domain of `p` is `EX` (`Poly.is_ex`): never as long as
/// `Poly::new` refuses these coefficients (`CoercionFailed`).
// WAVE10: owned by polys
pub(crate) fn is_ex(_: &crate::polys::polytools::Poly) -> bool {
    false
}

fn eval_polynomial_ex(term: &Basic, limits: &Limit) -> OptR {
    let (k, a, n) = limits;
    let poly = match crate::concrete::gosper::UPoly::of(term, k) {
        Ok(p) => p,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let found: Vec<Basic> = match crate::polys::polyroots::ex_roots(&poly.as_expr(k)?, k) {
        Ok(f) => f,
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        Err(e) => return Err(e),
    };
    if found.is_empty() {
        return Ok(None);
    }
    let mut counts: Vec<(Basic, i64)> = Vec::new();
    for r in found {
        match counts.iter_mut().find(|(s, _)| *s == r) {
            Some(entry) => entry.1 += 1,
            None => counts.push((r, 1)),
        }
    }
    let mut big_a: Basic = int(1);
    let mut multiplicity: i64 = 0;
    for (r, m) in &counts {
        multiplicity += m;
        big_a = m2(&big_a, &pw(&rf(&s2(a, r)?, &count_of(n, a)?)?, &int(*m))?)?;
    }
    if multiplicity < poly.degree() {
        // SymPy's quo(poly, Q.as_poly(k)) divides by a constant in k (issue
        // #25): the cofactor of the roots found is not known here
        return Ok(None);
    }
    Ok(Some(m2(&pw(&poly.lc(), &count_of(n, a)?)?, &big_a)?))
}

const CANCEL_SECONDS: Option<f64> = Some(5.0);
const GAMMASIMP_SECONDS: Option<f64> = Some(5.0);
const MAX_POINTS: usize = 8;

fn is_rational_in(term: &Basic, k: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        term,
        std::slice::from_ref(k),
        crate::core::expr::PolynomialKind::Rational,
    ) == Some(true)
}

fn undefined(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}

/// The roots of `p` with their multiplicities (rational numbers, radicals or
/// `CRootOf` for rational coefficients, else the closed forms of `roots` or
/// `ex_roots`), `None` when not all are found (`_roots_of`).
fn roots_of(p: &crate::concrete::gosper::UPoly, k: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::error::{PolysErrorKind, NOT_PORTED_PREFIX};
    let d: i64 = p.degree();
    if d <= 0 {
        return Ok(Some(Vec::new()));
    }
    let e: Basic = p.as_expr(k)?;
    if p.c.iter().all(Basic::is_rational_class) {
        return Ok(Some(crate::polys::complexrootof::all_roots(&e, Some(k), true)?));
    }
    let missing = |m: &str| m.starts_with(NOT_PORTED_PREFIX);
    let counted = crate::polys::polytools::Poly::new(&e, std::slice::from_ref(k))
        .and_then(|_| crate::polys::polyroots::roots(&e, std::slice::from_ref(k), true, true, None));
    let mut found: Vec<Basic> = Vec::new();
    match counted {
        Ok(counted) => {
            for (r, multiplicity) in counted.iter() {
                found.extend(std::iter::repeat(r.clone()).take(*multiplicity));
            }
        }
        Err(PolyError::NotImplemented(m)) if missing(&m) => return Err(PolyError::NotImplemented(m)),
        Err(
            PolyError::NotImplemented(_)
            | PolyError::Polys(PolysErrorKind::CoercionFailed | PolysErrorKind::PolynomialError, _),
        ) => match crate::polys::polyroots::ex_roots(&e, k) {
            Ok(roots) => found = roots,
            Err(PolyError::NotImplemented(m)) if !missing(&m) => return Ok(None),
            Err(error) => return Err(error),
        },
        Err(error) => return Err(error),
    }
    Ok(if found.len() as i64 == d { Some(found) } else { None })
}

/// The product of `term`, a rational function of `k`, from `m` to infinity,
/// the limit of the partial products; `None` when it is not found or does not
/// exist.
///
/// With `term = c*prod(k - alpha_i)/prod(k - beta_j)` (`alpha_i`, `beta_j` the
/// roots of the numerator and the denominator in lowest terms) the partial
/// product up to `N` is `c**(N - m + 1)*prod(Gamma(N + 1 - alpha_i)/Gamma(m -
/// alpha_i))*prod(Gamma(m - beta_j)/Gamma(N + 1 - beta_j))`, whose limit is
/// `prod(Gamma(m - beta_j))/prod(Gamma(m - alpha_i))` when the degrees are
/// equal, `c = 1` and `sum(alpha_i) = sum(beta_j)` (otherwise it is `0`,
/// infinite or does not exist: `None`). A root of the denominator at an
/// integer of the range is a factor which is undefined (`None`); a root of the
/// numerator there, a factor zero: the product is `0` (the partial products are
/// zero from that factor on). The quotient of gamma functions is simplified by
/// `gammasimp`. E. T. Whittaker, G. N. Watson, A Course of Modern Analysis,
/// section 12.13 (`infinite_rational_product`).
pub fn infinite_rational_product(term: &Basic, k: &Basic, m: &Basic) -> OptR {
    use crate::concrete::gosper::UPoly;
    use crate::core::expr::as_numer_denom;
    use crate::polys::polytools::cancel;
    let (numerator, denominator) = as_numer_denom(term)?;
    let first: Option<crate::numbers::Rat> = if crate::core::expr::is_integer_class(m) {
        m.as_rational().cloned()
    } else {
        None
    };
    let in_range = |r: &Basic| first.as_ref().is_some_and(|m| r.as_rational().is_some_and(|r| r >= m));
    if first.is_some() {
        let poles: Vec<Basic> = integer_roots(&denominator, k)?
            .into_iter()
            .filter(|r| in_range(r))
            .collect();
        if !poles.is_empty() {
            // a factor undefined, 0/0 too (cancel would remove it); the values of the parameter which cancel the
            // factor are cases
            let mut conditions: Vec<Basic> = Vec::new();
            for r in poles {
                let rule: std::collections::HashMap<Basic, Basic> = [(k.clone(), r)].into_iter().collect();
                conditions.push(crate::core::function::xreplace_evaluated(&numerator, &rule)?);
            }
            return isolated_points(term, k, m, &conditions);
        }
    }
    let Some(reduced) = crate::timeout::attempt_within(CANCEL_SECONDS, || cancel(term, &[]))? else {
        return Ok(None);
    };
    if !reduced.free_symbols().contains(k) {
        return Ok(if reduced == int(1) { Some(int(1)) } else { None });
    }
    let (numerator, denominator) = as_numer_denom(&reduced)?;
    let (p, q): (UPoly, UPoly) = match (UPoly::of(&numerator, k), UPoly::of(&denominator, k)) {
        (Ok(p), Ok(q)) => (p, q),
        (Err(PolyError::Value(_)), _) | (_, Err(PolyError::Value(_))) => return Ok(None),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    if first.is_some() && integer_roots(&numerator, k)?.iter().any(in_range) {
        // the partial products are 0 from that factor on
        return Ok(Some(int(0)));
    }
    let d: i64 = p.degree().max(q.degree());
    let mut conditions: Vec<Basic> = Vec::new();
    for j in [d, d - 1] {
        let difference: Basic = s2(&m2(&p.nth(j), &q.lc())?, &m2(&q.nth(j), &p.lc())?)?;
        conditions.push(cancel(&difference, &[])?);
    }
    conditions.push(cancel(&s2(&p.lc(), &q.lc())?, &[])?);
    if p.degree() != q.degree() || conditions.iter().any(|c| *c != int(0)) {
        return isolated_points(term, k, m, &conditions);
    }
    gamma_quotient(&p, &q, k, m)
}

/// Whether `term` is a power of a positive number other than 1
/// (`_unit_conditions` and `_exponent_of` take its exponent).
fn is_power_of_a_positive_number(term: &Basic) -> PolyResult<bool> {
    if !term.is_pow() {
        return Ok(false);
    }
    let base: &Basic = &term.args()[0];
    Ok(crate::core::assumptions::is_number(base)
        && is(base, Predicate::positive) == Some(true)
        && is(&s2(base, &int(1))?, Predicate::zero) == Some(false))
}

/// Expressions whose common zeros are the values of the parameters at which
/// `term` (free of the index) is 1: the exponent of a power of a positive
/// number other than 1 or of an exponential, `term - 1` for a rational
/// function of the parameters; `None` otherwise (`_unit_conditions`).
fn unit_conditions(term: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if term.is_function(Function::Exp) {
        return Ok(Some(vec![term.args()[0].clone()]));
    }
    if is_power_of_a_positive_number(term)? {
        return Ok(Some(vec![term.args()[1].clone()]));
    }
    let symbols: Vec<Basic> = term.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    let rational: bool =
        crate::core::expr::polynomial_like(term, &symbols, crate::core::expr::PolynomialKind::Rational) == Some(true);
    if !symbols.is_empty() && rational {
        return Ok(Some(vec![s2(term, &int(1))?]));
    }
    Ok(None)
}

/// `h` when `term` is `exp(h)` or `c**h` for a positive number `c` other
/// than 1, `h` a rational function of `k` (times the logarithm of `c`, which
/// does not change where the sum of `h` converges) (`_exponent_of`).
fn exponent_of(term: &Basic, k: &Basic) -> OptR {
    let h: Basic = if term.is_function(Function::Exp) {
        term.args()[0].clone()
    } else if is_power_of_a_positive_number(term)? {
        term.args()[1].clone()
    } else {
        return Ok(None);
    };
    Ok(Some(h).filter(|h| h.has(k) && is_rational_in(h, k)))
}

/// The integer roots of `polynomial` in `k` (those of its linear factors),
/// whatever its other coefficients (`_integer_roots`).
fn integer_roots(polynomial: &Basic, k: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::polys::polytools::{cancel, factor_list, Poly};
    if !polynomial.has(k) {
        return Ok(Vec::new());
    }
    let factored = crate::timeout::attempt_within(CANCEL_SECONDS, || factor_list(polynomial, std::slice::from_ref(k)))?;
    let Some((_, factors)) = factored else {
        return Ok(Vec::new());
    };
    let mut found: Vec<Basic> = Vec::new();
    for (factor, _) in factors {
        let p = Poly::new(&factor, std::slice::from_ref(k))?;
        if p.degree(0)? != 1 {
            continue;
        }
        let root: Basic = cancel(&d2(&crate::core::mul::neg(&p.nth(&[0])?)?, &p.LC()?)?, &[])?;
        if crate::core::expr::is_integer_class(&root) {
            found.push(root);
        }
    }
    Ok(found)
}

/// The symbols of `term` other than `excluded`, by name.
fn parameters_of(term: &Basic, excluded: &std::collections::BTreeSet<Basic>) -> Vec<Basic> {
    let mut parameters: Vec<Basic> = term
        .free_symbols()
        .into_iter()
        .filter(|s| s.is_symbol() && !excluded.contains(s))
        .collect();
    parameters.sort_by_key(super::common_zeros::symbol_name);
    parameters
}

/// The product of `term` from `m` to infinity, which does not converge or has
/// an undefined factor for the generic values of its parameters, at the real
/// points where the `conditions` (expressions whose numerators vanish there:
/// the conditions of convergence, the numerator at a pole) hold, as
/// `Piecewise` cases before the unevaluated product
/// ([`super::common_zeros::common_zeros`]: isolated values of one parameter,
/// and for two parameters the points and the curves, `Eq(a + b, 1)` for `(k +
/// a)*(k + b)/(k*(k + 1))`, which had none); `None` when there are none
/// (`_isolated_points`).
fn isolated_points(term: &Basic, k: &Basic, m: &Basic, conditions: &[Basic]) -> OptR {
    use crate::concrete::expr_with_limits::product_;
    let mut excluded: std::collections::BTreeSet<Basic> = m.free_symbols().into_iter().collect();
    excluded.insert(k.clone());
    let parameters: Vec<Basic> = parameters_of(term, &excluded);
    if parameters.is_empty() || parameters.len() > 2 {
        return Ok(None);
    }
    let limits: Limit = (k.clone(), m.clone(), Basic::oo());
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let zeros = super::common_zeros::common_zeros(conditions, &parameters)?;
    for (condition, rule) in zeros.into_iter().take(MAX_POINTS) {
        let rule: std::collections::HashMap<Basic, Basic> = rule.into_iter().collect();
        let at: Basic = crate::core::function::xreplace_evaluated(term, &rule)?;
        let mut value: Option<Basic> = if at == int(1) { Some(int(1)) } else { None };
        if at.has(k) {
            // (with the special values of the parameters left: the product of (k**2 + a*k + b)/(k**2 + 1) at a = 0,
            // sin(pi*sqrt(-b))/(sqrt(-b)*sinh(pi)), at b = 0 too)
            let inner: Basic = product_(&at, &[tuple(&limits)])?;
            let evaluated: Basic = if matches!(inner.head(), Head::Product) {
                product_doit(&inner, false)?
            } else {
                inner
            };
            value = if matches!(evaluated.head(), Head::Product) {
                None
            } else {
                Some(evaluated)
            };
        }
        let Some(value) = value.filter(|v| !undefined(v)) else {
            continue;
        };
        if matches!(value.head(), Head::Piecewise) {
            // (the cases of the product on the curve, with the condition of the curve)
            for pair in value.args() {
                let (e, c): (&Basic, &Basic) = (&pair.args()[0], &pair.args()[1]);
                if !matches!(e.head(), Head::Product) {
                    pairs.push((e.clone(), crate::core::logic::and_(&[condition.clone(), c.clone()])));
                }
            }
        } else {
            pairs.push((value, condition));
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    pairs.push((product_(term, &[tuple(&limits)])?, crate::core::logic::true_()));
    Ok(Some(crate::functions::elementary::piecewise::piecewise(&pairs)?))
}

/// `prod(Gamma(m - beta))/prod(Gamma(m - alpha))` over the roots of `Q` and
/// `P`, simplified by `gammasimp` when no root is a `CRootOf`
/// (`_gamma_quotient`).
fn gamma_quotient(
    p: &crate::concrete::gosper::UPoly,
    q: &crate::concrete::gosper::UPoly,
    k: &Basic,
    m: &Basic,
) -> OptR {
    use crate::functions::special::gamma_functions::gamma;
    let (Some(alphas), Some(mut betas)) = (roots_of(p, k)?, roots_of(q, k)?) else {
        return Ok(None);
    };
    // (without the factors which cancel left, coefficients it does not take)
    let mut kept: Vec<Basic> = Vec::new();
    for r in alphas {
        match betas.iter().position(|b| *b == r) {
            Some(index) => {
                betas.remove(index);
            }
            None => kept.push(r),
        }
    }
    let gammas = |roots: &[Basic]| -> R {
        let factors: Vec<Basic> = roots.iter().map(|r| gamma(&s2(m, r)?)).collect::<PolyResult<_>>()?;
        mul_all(&factors)
    };
    let value: Basic = d2(&gammas(&betas)?, &gammas(&kept)?)?;
    if undefined(&value) {
        return Ok(None);
    }
    if value
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::ComplexRootOf(_)))
    {
        return Ok(Some(value));
    }
    let simplified =
        crate::timeout::attempt_within(GAMMASIMP_SECONDS, || crate::simplify::gammasimp::gammasimp(&value))?;
    let Some(simplified) = simplified else {
        return Ok(Some(value));
    };
    if undefined(&simplified) || periodic_poles(&simplified) {
        return Ok(Some(value));
    }
    if !simplified.free_symbols().is_empty() && simplified.preorder().len() > value.preorder().len() {
        // (gammasimp's pi/sin(pi*x) with the polynomial factors of the shifts: their zeros, removable, would each
        // need a case)
        return Ok(Some(value));
    }
    if simplified.is_mul() {
        // (1 - I)*(1 + I)*sinh(pi)/(2*pi): the constant factors expanded
        let (free, constant): (Vec<Basic>, Vec<Basic>) = simplified
            .args()
            .iter()
            .cloned()
            .partition(|f| !f.free_symbols().is_empty());
        let constant: Basic = mul_all(&constant)?;
        let expanded =
            crate::timeout::attempt_within(GAMMASIMP_SECONDS, || crate::core::function::expand_default(&constant))?;
        if let Some(expanded) = expanded {
            let mut factors: Vec<Basic> = vec![expanded];
            factors.extend(free);
            return Ok(Some(mul_all(&factors)?));
        }
    }
    Ok(Some(simplified))
}

/// Whether `e` divides by a trigonometric or hyperbolic function of its
/// parameters: `gammasimp` writes `gamma(x)*gamma(1 - x)` as `pi/sin(pi*x)`,
/// undefined at every integer `x` where the product of the gamma functions in
/// a quotient may be finite (the product of `(a + k**2 + 4*k + 11)/(k**2 + 4*k
/// + 6)` from 3 at `a = -8`): infinitely many isolated values which cannot all
/// get cases (`_periodic_poles`).
fn periodic_poles(e: &Basic) -> bool {
    let entire = |n: &Basic| {
        matches!(
            n.head(),
            Head::Function(Function::Sin | Function::Cos | Function::Sinh | Function::Cosh)
        )
    };
    e.preorder().iter().any(|node| {
        if node.free_symbols().is_empty() {
            return false;
        }
        if matches!(
            node.head(),
            Head::Function(
                Function::Tan
                    | Function::Cot
                    | Function::Sec
                    | Function::Csc
                    | Function::Tanh
                    | Function::Coth
                    | Function::Sech
                    | Function::Csch
            )
        ) {
            return true;
        }
        node.is_pow()
            && is(&node.args()[1], Predicate::negative) == Some(true)
            && node.args()[0].preorder().iter().any(entire)
    })
}

/// The product evaluated over its limits in turn, with the cases of the
/// special values of the parameters (`product_doit`).
pub fn product_doit(p: &Basic, deep: bool) -> R {
    product_doit_with(p, deep, true)
}

/// [`product_doit`]; with `special_values` a case for the isolated values of
/// the parameters at which the closed form is undefined
/// ([`with_product_special_values`]).
pub fn product_doit_with(p: &Basic, deep: bool, special_values: bool) -> R {
    use crate::concrete::expr_with_limits::{limits, product_};
    let lims: Vec<Limit> = limits(p);
    let mut reps: Vec<(Basic, Basic)> = Vec::new();
    for xab in &lims {
        if let Some(d) = crate::concrete::summations::dummy_with_inherited_properties(xab) {
            reps.push((xab.0.clone(), d));
        }
    }
    if !reps.is_empty() {
        let forward: std::collections::HashMap<Basic, Basic> = reps.iter().cloned().collect();
        let undo: std::collections::HashMap<Basic, Basic> = reps.iter().map(|(k, v)| (v.clone(), k.clone())).collect();
        // (the bound variables only: SymPy also replaces the free k of Product(k, (k, 1, 3), (j, 1, Abs(k))), which
        // then is positive, 6**k for 6**Abs(k), sympy/sympy#31288 P3)
        let replaced: Basic = crate::core::traversal::rename_bound(p, &forward)?;
        return Ok(product_doit_with(&replaced, deep, special_values)?.xreplace(&undo));
    }
    let mut f: Basic = p.args()[0].clone();
    for (index, (i, a, b)) in lims.iter().enumerate() {
        let given: Basic = f.clone();
        // (the limits evaluated, as in sum_doit)
        let (mut a, mut b) = if deep {
            (crate::core::function::doit(a)?, crate::core::function::doit(b)?)
        } else {
            (a.clone(), b.clone())
        };
        let dif: Basic = s2(&b, &a)?;
        if is(&dif, Predicate::integer) == Some(true) && is(&dif, Predicate::negative) == Some(true) {
            let (na, nb) = (a2(&b, &int(1))?, s2(&a, &int(1))?);
            a = na;
            b = nb;
            f = d2(&int(1), &f)?;
        }
        let limit: Limit = (i.clone(), a, b);
        match eval_product(&f, &limit)? {
            Some(g) if !matches!(g.head(), Head::NaN) => {
                f = if special_values {
                    with_product_special_values(&g, &f, &limit)?
                } else {
                    g
                };
            }
            _ => {
                let rest: Vec<Basic> = lims[index..].iter().map(tuple).collect();
                // (the factor before it was inverted for the reversed limits, which are not swapped here: SymPy
                // returns the reciprocal of the product, sympy/sympy#31288 P2)
                return product_(&crate::simplify::powsimp::powsimp_default(&given)?, &rest);
            }
        }
    }
    if deep && !matches!(f.head(), Head::Piecewise) {
        // (a Piecewise with the unevaluated product as its last case: Product((k**2 + a*k)/(k**2 + 1), (k, 1,
        // oo)).doit() evaluated it again and again, a Piecewise nested 200 deep)
        return crate::core::function::doit(&f);
    }
    crate::simplify::powsimp::powsimp_default(&f)
}

/// `Product(f, *limits)` evaluated, with a case for the isolated values of the
/// parameters at which the closed form is undefined (`product`).
pub fn product(f: &Basic, limit: &Limit) -> R {
    product_with(f, limit, true)
}

/// [`product`], without the cases when `special_values` is `false`.
pub fn product_with(f: &Basic, limit: &Limit, special_values: bool) -> R {
    let p: Basic = crate::concrete::expr_with_limits::product_(f, &[tuple(limit)])?;
    if !matches!(p.head(), Head::Product) {
        return Ok(p);
    }
    product_doit_with(&p, false, special_values)
}

/// `value`, the product of `term` over `limits` (bounds which are not both
/// integers), with a case for each isolated value of the parameters of `term`
/// at which it is undefined and the factors are defined, the product computed
/// again there ([`crate::special_values::with_special_values`]): the product of
/// `a*k + 1` from 0 to `n`, `a**(n + 1)*RisingFactorial(1/a, n + 1)`, was
/// undefined at `a = 0`, where it is 1 (`with_product_special_values`).
pub fn with_product_special_values(value: &Basic, term: &Basic, limits: &Limit) -> R {
    use crate::special_values::Point;
    let (k, a, n) = limits;
    if crate::core::expr::is_integer_class(a) && crate::core::expr::is_integer_class(n) {
        return Ok(value.clone());
    }
    let mut excluded: std::collections::BTreeSet<Basic> = a.free_symbols().into_iter().collect();
    excluded.extend(n.free_symbols());
    excluded.insert(k.clone());
    let parameters: Vec<Basic> = parameters_of(term, &excluded);
    if parameters.is_empty() {
        return Ok(value.clone());
    }
    let at = |point: &Point| -> R {
        let rule: std::collections::HashMap<Basic, Basic> = point.iter().cloned().collect();
        crate::core::function::xreplace_evaluated(term, &rule)
    };
    let defined = |point: &Point| -> bool {
        let Ok(factor) = at(point) else {
            return false;
        };
        !undefined(&factor) && !crate::concrete::karr::pole_in_range(&factor, k, a, n).unwrap_or(false)
    };
    let compute = |point: &Point, _assumptions: &[Basic]| -> OptR {
        let factor: Basic = at(point)?;
        Ok(Some(match eval_product(&factor, limits)? {
            Some(found) => found,
            None => crate::concrete::expr_with_limits::product_(&factor, &[tuple(limits)])?,
        }))
    };
    crate::special_values::with_special_values(
        value,
        &parameters,
        &[],
        &compute,
        Some(&defined),
        false,
        None,
        true,
        None,
        false,
        &[],
    )
}
