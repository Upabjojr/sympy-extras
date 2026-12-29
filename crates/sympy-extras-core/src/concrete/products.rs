//! Port of `sympy_extras/concrete/products.py`: the evaluation of
//! `Product(f, (k, a, n))` (`eval_product`, `product_doit`, `product`):
//! direct products, the roots of a polynomial term as rising factorials,
//! products of products, powers with a summed exponent, deltas; not SymPy's:
//! the products telescoping by the doubling of their arguments
//! ([`telescoping_product`]) and the rising factorials over factorials which
//! are rational functions ([`plain_factorials`]).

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
    if is(term, Predicate::commutative) == Some(false) {
        return noncommutative_product(term, limits);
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
            Ok(p) if !p.is_ex() => p,
            // (algebraic coefficients, over EX: the roots below are over QQ and polynomial domains)
            Ok(_) | Err(PolyError::Polys(crate::error::PolysErrorKind::CoercionFailed, _)) => {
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
    if !(term.is_pow() && !term.args()[0].has(k)) {
        // (not SymPy's: cos(x/2**k), 1 + x**(2**k), telescoping by the doubling of their arguments; x**(2**k) is
        // x**(sum of 2**k) below)
        let found: Option<Basic> = telescoping_product(term, limits)?;
        if found.is_some() {
            return Ok(found);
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
            if is_infinity(n) && has_product(&rest) {
                // (the products of the factors to infinity may be 0 and oo, the product of all of them is
                // not: SymPy gives 0 for that of (1 + x**(1/2**k))/2, which is (x - 1)/log(x))
                return Ok(None);
            }
            return Ok(Some(m2(&m2(&pw(&without_k, &count)?, &mul_all(&exclude)?)?, &rest)?));
        }
        let p1: Basic = match eval_product(&with_k[0], limits)? {
            Some(p) => p,
            None => doit_of(&with_k[0], limits)?,
        };
        if is_infinity(n) && without_k != int(1) && has_product(&p1) {
            // (as above: 0*Product(...) for the constant factor 1/2)
            return Ok(None);
        }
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

/// The product of a term which does not commute, the factors in the order of
/// the index (as the product of its terms one by one): the product of its
/// commutative factors times its non-commutative part to the number of terms,
/// when that part does not depend on the index, or times its base to the sum
/// of the exponents, when it is a power of one base which does not (the powers
/// of one base commute with one another); term by term over a range of fewer
/// than 100 integers; `None` otherwise. The factors were taken apart as if
/// they commuted: the product of `A**k*B` from 1 to `n` was `B**n*A**(n**2/2 +
/// n/2)`, `B**2*A**3` at `n = 2` where it is `A*B*A**2*B`, and a polynomial in
/// `k` with a non-commutative coefficient, `A*k`, raised a `PolynomialError`
/// (sympy/sympy#32058 SP3, SP14; `_noncommutative_product`).
fn noncommutative_product(term: &Basic, limits: &Limit) -> OptR {
    let (k, a, n) = limits;
    let count: Basic = count_of(n, a)?;
    let commutes = |f: &Basic| is(f, Predicate::commutative) == Some(true);
    let (scalars, ordered): (Vec<Basic>, Vec<Basic>) =
        crate::core::expr::factors_of(term).into_iter().partition(commutes);
    if let Some(scalar) = eval_product(&mul_all(&scalars)?, limits)? {
        if ordered.iter().all(|f| !f.free_symbols().contains(k)) {
            return m2(&scalar, &pw(&mul_all(&ordered)?, &count)?).map(Some);
        }
        if let [power] = ordered.as_slice() {
            if power.is_pow() && !power.args()[0].free_symbols().contains(k) {
                let sum: Basic = crate::concrete::summations::summation(&power.args()[1], limits)?;
                return m2(&scalar, &pw(&power.args()[0], &sum)?).map(Some);
            }
        }
    }
    if as_int(&count).is_some_and(|c| (0..=100).contains(&c)) {
        return eval_product_direct(term, limits).map(Some);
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
    let _evaluating = crate::core::parameters::evaluating();
    product_doit_with(p, deep, true)
}

/// [`product_doit`]; with `special_values` a case for the isolated values of
/// the parameters at which the closed form is undefined
/// ([`with_product_special_values`]).
pub fn product_doit_with(p: &Basic, deep: bool, special_values: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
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
            Some(mut g) if !matches!(g.head(), Head::NaN) => {
                use crate::core::expr::is_integer_class;
                if !(is_integer_class(&limit.1) && is_integer_class(&limit.2)) {
                    // (not SymPy's: RisingFactorial(2, n)/factorial(n) is n + 1)
                    g = plain_factorials(&g)?;
                }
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
    if !f
        .preorder()
        .iter()
        .any(|node| node.is_pow() && !crate::core::expr::is_integer_class(&node.args()[1]))
    {
        // (no powers to combine: powsimp would rebuild (n + 1)/(2*n), the product of 1 - 1/k**2, as
        // (n/2 + 1/2)/n)
        return Ok(f);
    }
    crate::simplify::powsimp::powsimp_default(&f)
}

/// `Product(f, *limits)` evaluated, with a case for the isolated values of the
/// parameters at which the closed form is undefined (`product`). The factors
/// are multiplied in the order of the index: a factor which does not commute
/// has a closed form only where that order does not matter (see
/// docs/conventions.md, "Products of factors which do not commute").
pub fn product(f: &Basic, limit: &Limit) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    product_with(f, limit, true)
}

/// [`product`], without the cases when `special_values` is `false`.
pub fn product_with(f: &Basic, limit: &Limit, special_values: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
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

// ---------------------------------------------------------------------
// rising factorials over factorials (not SymPy's)

/// `e` with the rising factorials and factorials of each class whose exponents
/// add up to 0 written as the rational function they are: `rf(x, N)` and
/// `rf(y, M)` are in one class when `x - y` and `N - M` are integers
/// (`factorial(N)` is `rf(1, N)`), and then `rf(y, M) = rf(x, N)*rf(x + N, (y +
/// M) - (x + N))/rf(x, y - x)` with the rising factorials of integer lengths
/// written as products. The factors of the other classes are kept: `rf(2,
/// n)/factorial(n)` is `n + 1`, `rf(1/2, n)/factorial(n)` stays.
///
/// The two are equal wherever `e` is defined (the identity of `Gamma(z +
/// d)/Gamma(z)` with the finite products); the rational function may be defined
/// where `e` is not, `0*zoo` at a pole of a factorial (`plain_factorials`).
pub fn plain_factorials(e: &Basic) -> R {
    use crate::core::expr::{factors_of, is_integer_class};
    if matches!(e.head(), Head::Piecewise) {
        let pairs: Vec<(Basic, Basic)> = e
            .args()
            .iter()
            .map(|pair| Ok((plain_factorials(&pair.args()[0])?, pair.args()[1].clone())))
            .collect::<PolyResult<_>>()?;
        return crate::functions::elementary::piecewise::piecewise(&pairs);
    }
    let factorial_like = |n: &Basic| {
        matches!(
            n.head(),
            Head::Function(Function::RisingFactorial | Function::Factorial)
        )
    };
    if !e.preorder().iter().any(factorial_like) {
        return Ok(e.clone());
    }
    /// The argument, the length and the exponent of a rising factorial.
    type Piece = (Basic, Basic, i64);
    let mut pieces: Vec<Piece> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for factor in factors_of(e) {
        let (base, exponent) = base_and_exponent(&factor);
        match as_int(&exponent) {
            Some(p) if base.is_function(Function::RisingFactorial) => {
                pieces.push((base.args()[0].clone(), base.args()[1].clone(), p));
            }
            Some(p) if base.is_function(Function::Factorial) => pieces.push((int(1), base.args()[0].clone(), p)),
            _ => others.push(factor),
        }
    }
    let mut classes: Vec<Vec<Piece>> = Vec::new();
    for piece in pieces {
        let mut place: Option<usize> = None;
        for (index, group) in classes.iter().enumerate() {
            let (x0, n0, _) = &group[0];
            if is_integer_class(&s2(&piece.0, x0)?) && is_integer_class(&s2(&piece.1, n0)?) {
                place = Some(index);
                break;
            }
        }
        match place {
            Some(index) => classes[index].push(piece),
            None => classes.push(vec![piece]),
        }
    }
    let mut changed: bool = false;
    for group in classes {
        let (x0, n0) = (group[0].0.clone(), group[0].1.clone());
        if group.iter().map(|(_, _, p)| p).sum::<i64>() != 0 {
            for (x, n, p) in &group {
                others.push(pw(&rf_or_factorial(x, n)?, &int(*p))?);
            }
            continue;
        }
        changed = true;
        let end: Basic = a2(&x0, &n0)?;
        for (x, n, p) in &group {
            let (Some(top), Some(bottom)) = (as_int(&s2(&a2(x, n)?, &end)?), as_int(&s2(x, &x0)?)) else {
                return Err(PolyError::Arithmetic("the class of a rising factorial".to_string()));
            };
            let quotient: Basic = d2(&shifted_product(&end, top)?, &shifted_product(&x0, bottom)?)?;
            others.push(pw(&quotient, &int(*p))?);
        }
    }
    if !changed {
        return Ok(e.clone());
    }
    crate::polys::polytools::factor(&mul_all(&others)?, &[], false, true)
}

/// The base and the exponent of a power, `(e, 1)` of anything else.
fn base_and_exponent(e: &Basic) -> (Basic, Basic) {
    if e.is_pow() {
        (e.args()[0].clone(), e.args()[1].clone())
    } else {
        (e.clone(), int(1))
    }
}

fn rf_or_factorial(x: &Basic, n: &Basic) -> R {
    if *x == int(1) {
        return crate::functions::combinatorial::factorials::factorial(n);
    }
    rf(x, n)
}

/// `Gamma(z + d)/Gamma(z)` for an integer `d`: `z*(z + 1)*...*(z + d - 1)`, or
/// `1/((z - 1)*...*(z + d))` below 0 (`_shifted_product`).
fn shifted_product(z: &Basic, d: i64) -> R {
    if d >= 0 {
        return mul_all(&(0..d).map(|j| a2(z, &int(j))).collect::<PolyResult<Vec<_>>>()?);
    }
    let below: Vec<Basic> = (1..=-d).map(|j| s2(z, &int(j))).collect::<PolyResult<_>>()?;
    d2(&int(1), &mul_all(&below)?)
}

// ---------------------------------------------------------------------
// telescoping products of doubling arguments (not SymPy's)

/// The steps of the solution of a Mahler equation (`_MAHLER_STEPS`).
const MAHLER_STEPS: usize = 16;

fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn replaced(e: &Basic, old: &Basic, new: &Basic) -> R {
    let rule: std::collections::HashMap<Basic, Basic> = [(old.clone(), new.clone())].into_iter().collect();
    crate::core::function::xreplace_evaluated(e, &rule)
}
fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}
fn has_product(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Product))
}

/// The factors of `e` which contain `x` (the irreducible ones of
/// `factor_list(e, x)`).
fn factors_with(e: &Basic, x: &Basic) -> PolyResult<Vec<Basic>> {
    let (_, factors) = crate::polys::polytools::factor_list(e, std::slice::from_ref(x))?;
    Ok(factors.into_iter().map(|(f, _)| f).filter(|f| f.has(x)).collect())
}

/// `(c, g)` with `R(u) = c*g(u**q)/g(u)`, `g` a rational function of `u` (the
/// solution of the Mahler equation of order 1 with a rational right-hand
/// side), `None` when none is found: `R` is a rational function of `u` with
/// rational coefficients, `q >= 2`.
///
/// The zeros and poles of `R` are those of `g(u**q)` and `g(u)`. A zero `h` of
/// `R` is matched with the pole `h(u**q)` when there is one (a factor `h` of
/// the denominator of `g`), else it comes from a factor `p` of the numerator of
/// `g` with `h | p(u**q)`, `p` the minimal polynomial of `alpha**q` for the
/// roots `alpha` of `h` (a resultant), the poles the other way round; the
/// powers of `u` give `u**m` with `(q - 1)*m` their exponent. The orbits `alpha
/// -> alpha**q` of the roots of unity end in cycles, the others need the
/// matching pair: at most `16` steps are made, none of which may raise the
/// degree of what is left above that of `R` plus `q` (a step which does
/// introduces the poles `p(u**q)` of an unmatched zero, and the next ones grow
/// `q` times as fast), and the solution is checked.
///
/// K. Mahler, *Arithmetische Eigenschaften der Lösungen einer Klasse von
/// Funktionalgleichungen*, Math. Ann. 101 (1929), 342-366
/// (`mahler_telescoper`).
pub fn mahler_telescoper(r: &Basic, u: &Basic, q: i64) -> PolyResult<Option<(Basic, Basic)>> {
    use crate::core::expr::as_numer_denom;
    use crate::polys::polytools::Poly;
    let zero: Basic = int(0);
    let (numerator, denominator) = as_numer_denom(&cancel(r)?)?;
    let only_u = |e: &Basic| e.free_symbols().iter().all(|s| s == u);
    if numerator == zero || !only_u(&numerator) || !only_u(&denominator) {
        return Ok(None);
    }
    let poly = |e: &Basic| Poly::new(e, std::slice::from_ref(u));
    let (p, d): (Poly, Poly) = match poly(&numerator).and_then(|p| Ok((p, poly(&denominator)?))) {
        Ok(found) => found,
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            return Err(PolyError::NotImplemented(m))
        }
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::NotImplemented(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let (above, below): (Vec<Basic>, Vec<Basic>) = (p.all_coeffs()?, d.all_coeffs()?);
    if !above.iter().chain(&below).all(Basic::is_rational_class) {
        return Ok(None);
    }
    let order_at_zero =
        |coefficients: &[Basic]| -> i64 { coefficients.iter().rev().take_while(|c| **c == int(0)).count() as i64 };
    let e: i64 = order_at_zero(&above) - order_at_zero(&below);
    if e.rem_euclid(q - 1) != 0 {
        return Ok(None);
    }
    let m: i64 = e.div_euclid(q - 1);
    let mut c: Basic = cancel(&d2(&p.LC()?, &d.LC()?)?)?;
    let mut left: Basic = cancel(&d2(r, &m2(&c, &pw(u, &int(e))?)?)?)?;
    let v: Basic = crate::core::symbol::Dummy::new("v", &[]).0;
    let mut upper: Vec<Basic> = Vec::new();
    let mut lower: Vec<Basic> = Vec::new();
    let u_q: Basic = pw(u, &int(q))?;
    // the minimal polynomial of alpha**q, alpha a root of the irreducible h
    let image = |h: &Basic| -> OptR {
        let resultant: Basic = crate::polys::polytools::resultant_expr(h, &s2(&v, &u_q)?, std::slice::from_ref(u))?;
        let found: Vec<Basic> = factors_with(&resultant, &v)?;
        let [found] = found.as_slice() else {
            return Ok(None);
        };
        Ok(Some(poly(&subs(found, &v, u)?)?.monic()?.as_expr()?))
    };
    let divides = |power: &Basic, whole: &Basic| -> PolyResult<bool> { Ok(poly(whole)?.rem(&poly(power)?)?.is_zero()) };
    let first: i64 = p.degree(0)? + d.degree(0)? + q;
    let mut settled: bool = false;
    for _ in 0..MAHLER_STEPS {
        let (top, bottom) = as_numer_denom(&left)?;
        if top.free_symbols().is_empty() && bottom.free_symbols().is_empty() {
            settled = true;
            break;
        }
        if poly(&top)?.degree(0)? + poly(&bottom)?.degree(0)? > first {
            return Ok(None);
        }
        if let Some(h) = factors_with(&top, u)?.into_iter().next() {
            let power: Basic = subs(&h, u, &u_q)?;
            if divides(&power, &bottom)? {
                left = cancel(&d2(&m2(&left, &power)?, &h)?)?;
                lower.push(h);
                continue;
            }
            let Some(p) = image(&h)? else {
                return Ok(None);
            };
            left = cancel(&d2(&m2(&left, &p)?, &subs(&p, u, &u_q)?)?)?;
            upper.push(p);
            continue;
        }
        let Some(h) = factors_with(&bottom, u)?.into_iter().next() else {
            return Err(PolyError::Index("list index out of range".to_string()));
        };
        let power: Basic = subs(&h, u, &u_q)?;
        if divides(&power, &top)? {
            left = cancel(&d2(&m2(&left, &h)?, &power)?)?;
            upper.push(h);
            continue;
        }
        let Some(p) = image(&h)? else {
            return Ok(None);
        };
        left = cancel(&d2(&m2(&left, &subs(&p, u, &u_q)?)?, &p)?)?;
        lower.push(p);
    }
    if !settled || !left.free_symbols().is_empty() {
        return Ok(None);
    }
    c = cancel(&m2(&c, &left)?)?;
    let g: Basic = cancel(&d2(&m2(&pw(u, &int(m))?, &mul_all(&upper)?)?, &mul_all(&lower)?)?)?;
    let quotient: Basic = d2(&m2(&c, &subs(&g, u, &u_q)?)?, &g)?;
    if cancel(&s2(&quotient, r)?)? != zero {
        return Ok(None);
    }
    Ok(Some((c, g)))
}

/// `(Q, t, Z)`: `term` written in `Z = Q**k` (`Q >= 2`) as `t`, free of `k`,
/// from its powers `q**(sigma*k + tau)` of one integer `q`, `sigma` an integer;
/// `None` when there are none or `k` is left (`_kernel`).
fn kernel(term: &Basic, k: &Basic) -> PolyResult<Option<(crate::numbers::Int, Basic, Basic)>> {
    use crate::core::function::{diff, expand_default, xreplace_evaluated};
    use crate::numbers::{denom, numer, Int};
    // the power, the slope and the rest of its exponent for the integer base
    let mut slopes: Vec<(Basic, i64, Basic)> = Vec::new();
    let mut base: Option<Int> = None;
    for p in term.atoms(Some(&|n: &Basic| n.is_pow())) {
        let (b, exponent) = (&p.args()[0], &p.args()[1]);
        let Some(value) = b.as_rational().filter(|_| b.is_rational_class()) else {
            continue;
        };
        if !exponent.has(k) {
            continue;
        }
        // ((1/q)**k is q**(-k))
        let sign: i64 = if value.is_int() { 1 } else { -1 };
        let q: Int = if sign == 1 { numer(value) } else { denom(value) };
        if (sign == -1 && numer(value) != Int::ONE) || q < Int::from(2) {
            continue;
        }
        let slope: Basic = diff(exponent, &[(k.clone(), 1)])?;
        let rest: Basic = expand_default(&s2(exponent, &m2(&slope, k)?)?)?;
        let Some(slope) = as_int(&slope).filter(|s| *s != 0 && !rest.has(k)) else {
            continue;
        };
        if base.as_ref().is_some_and(|known| *known != q) {
            return Ok(None);
        }
        base = Some(q);
        slopes.push((p, sign * slope, m2(&int(sign), &rest)?));
    }
    let Some(base) = base else {
        return Ok(None);
    };
    let g: i64 = slopes.iter().fold(0, |g, (_, s, _)| gcd(g, s.abs()));
    let z: Basic = crate::core::symbol::Dummy::new("Z", &[(Predicate::positive, true)]).0;
    let whole: Basic = Basic::integer(base.clone());
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for (p, s, rest) in &slopes {
        rule.insert(p.clone(), m2(&pw(&whole, rest)?, &pw(&z, &int(s / g))?)?);
    }
    let t: Basic = xreplace_evaluated(term, &rule)?;
    if t.has(k) {
        return Ok(None);
    }
    // (the power of the base as an exact number: a slope which does not fit is no kernel)
    let Some(q) = u32::try_from(g).ok().filter(|g| *g < 4096) else {
        return Ok(None);
    };
    Ok(Some(((0..q).fold(Int::ONE, |power, _| power * &base), t, z)))
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn is_circular(n: &Basic) -> bool {
    matches!(n.head(), Head::Function(Function::Sin | Function::Cos))
}
fn is_hyperbolic(n: &Basic) -> bool {
    matches!(n.head(), Head::Function(Function::Sinh | Function::Cosh))
}

/// The sines and cosines of `e`, sorted: the first of them gives the form of
/// the telescoped product (`_trig_nodes`).
fn trig_nodes(e: &Basic) -> Vec<Basic> {
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| is_circular(n) || is_hyperbolic(n)));
    nodes.sort_by_cached_key(crate::core::sorting::sort_key);
    nodes
}

fn apply(f: Function, x: &Basic) -> R {
    use crate::functions::elementary::hyperbolic::{cosh, sinh};
    use crate::functions::elementary::trigonometric::{cos, sin};
    match f {
        Function::Sin => sin(x),
        Function::Sinh => sinh(x),
        Function::Cos => cos(x),
        _ => cosh(x),
    }
}

/// `r` with each `sin`, `cos` (`sinh`, `cosh`) of an integer multiple `j` of
/// `base` written in `E**j` and `E**(-j)`, `E` a symbol for `exp(I*base)` (`F`
/// for `exp(base)`), cancelled: the constant it is, `None` when it depends on
/// `E`, `F` or `Z` (`_constant_ratio`).
fn constant_ratio(r: &Basic, base: &Basic, z: &Basic) -> OptR {
    let e: Basic = crate::core::symbol::Dummy::new("E", &[]).0;
    let f: Basic = crate::core::symbol::Dummy::new("F", &[]).0;
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in trig_nodes(r) {
        let j: Basic = cancel(&d2(&node.args()[0], base)?)?;
        if !crate::core::expr::is_integer_class(&j) {
            return Ok(None);
        }
        let x: &Basic = if is_circular(&node) { &e } else { &f };
        let (up, down) = (pw(x, &j)?, pw(x, &crate::core::mul::neg(&j)?)?);
        let two: Basic = int(2);
        let value: Basic = match node.head() {
            Head::Function(Function::Sin) => d2(&s2(&up, &down)?, &m2(&two, &Basic::imaginary_unit())?)?,
            Head::Function(Function::Sinh) => d2(&s2(&up, &down)?, &two)?,
            _ => d2(&a2(&up, &down)?, &two)?,
        };
        rule.insert(node, value);
    }
    let value: Basic = cancel(&crate::core::function::xreplace_evaluated(r, &rule)?)?;
    if [&e, &f, z].into_iter().any(|s| value.has(s)) || !trig_nodes(&value).is_empty() {
        return Ok(None);
    }
    Ok(Some(value))
}

/// The function `name(scale*w)**e` of a trigonometric telescoper.
#[derive(Debug, Clone)]
struct TrigForm {
    name: Function,
    scale: Basic,
    e: i64,
    w: Basic,
}

/// The function `g(u)`, `u = b**w`, of a telescoper in a power: `w1` is `w` at
/// `Z = 1`, `u` the symbol of `g`.
#[derive(Debug, Clone)]
struct PowerForm {
    g: Basic,
    b: Basic,
    w1: Basic,
    u: Basic,
}

/// The data of the limit of `c**N*G(N + 1)`.
#[derive(Debug, Clone)]
enum Form {
    Trig(TrigForm),
    Power(PowerForm),
}

/// `term(k) = c*G(k + 1)/G(k)` with `G(k) = G_Z(Z = Q**k)`; the data of the
/// limit of `c**N*G(N + 1)`: `G_Z` is `name(scale*w)**e` of the argument `w`
/// ([`Form::Trig`]), or `g(u)` of `u = b**w`, and `w` tends to 0 (`down`) or to
/// infinity (`_Telescoped`).
#[derive(Debug, Clone)]
struct Telescoped {
    c: Basic,
    g: Basic,
    q: crate::numbers::Int,
    z: Basic,
    down: bool,
    form: Form,
}

/// Whether the argument is divided (`Some(true)`) or multiplied (`Some(false)`)
/// by `q` when `Z` is multiplied by it; `None` when it is neither.
fn direction(w: &Basic, z: &Basic, q: &crate::numbers::Int) -> PolyResult<Option<bool>> {
    let whole: Basic = Basic::integer(q.clone());
    let ratio: Basic = cancel(&d2(&replaced(w, z, &m2(&whole, z)?)?, w)?)?;
    if ratio == d2(&int(1), &whole)? {
        return Ok(Some(true));
    }
    Ok(if ratio == whole { Some(false) } else { None })
}

/// The least common multiple of the denominators of `multiples`.
fn common_denominator(multiples: &[Basic]) -> Basic {
    let mut common: crate::numbers::Int = crate::numbers::Int::ONE;
    for m in multiples {
        if let Some(value) = m.as_rational() {
            common = crate::numbers::lcm(&common, &crate::numbers::denom(value));
        }
    }
    Basic::integer(common)
}

/// `t(Z) = c*G(Q*Z)/G(Z)` with `G = f(scale*w)**e` (`f` among `sin`, `cos` or
/// `sinh`, `cosh`, `scale` among `1`, `Q`, `1/2`, `Q/2`, `e = +-1`), `w` the
/// argument of whose integer multiples the functions of `t` are: `cos(w) =
/// sin(2*w)/(2*sin(w))`, checked as an identity of rational functions of
/// `exp(I*w/2)` (`_trig_telescoped`).
fn trig_telescoped(t: &Basic, z: &Basic, q: &crate::numbers::Int) -> PolyResult<Option<Telescoped>> {
    let nodes: Vec<Basic> = trig_nodes(t);
    let Some(first) = nodes.first() else {
        return Ok(None);
    };
    let w: Basic = first.args()[0].clone();
    let mut multiples: Vec<Basic> = Vec::new();
    for node in &nodes {
        let multiple: Basic = cancel(&d2(&node.args()[0], &w)?)?;
        if !multiple.is_rational_class() {
            return Ok(None);
        }
        multiples.push(multiple);
    }
    // (w the argument of which the others are integer multiples: x/Z of x/Z and 2*x/Z)
    let w: Basic = d2(&w, &common_denominator(&multiples))?;
    let Some(down) = direction(&w, z, q)? else {
        return Ok(None);
    };
    // (the arguments of the candidates are w*Q**j/2, j = 0, 1)
    let base: Basic = d2(&w, &int(2))?;
    let hyperbolic: bool = nodes.iter().any(is_hyperbolic);
    if hyperbolic && nodes.iter().any(is_circular) {
        return Ok(None);
    }
    let names: [Function; 2] = if hyperbolic {
        [Function::Sinh, Function::Cosh]
    } else {
        [Function::Sin, Function::Cos]
    };
    let whole: Basic = Basic::integer(q.clone());
    let q_z: Basic = m2(&whole, z)?;
    let scales: [Basic; 4] = [
        int(1),
        whole.clone(),
        Basic::rational(1.into(), 2.into())?,
        d2(&whole, &int(2))?,
    ];
    // G(k + 1)/G(k) is f(r*Q*w)**e/f(r*w)**e, r = 1, 1/2 (1 + 2*cos(2*y) = sin(3*y)/sin(y))
    for name in names {
        for scale in &scales {
            for e in [1, -1] {
                let g: Basic = pw(&apply(name, &m2(scale, &w)?)?, &int(e))?;
                let quotient: Basic = d2(&m2(t, &g)?, &replaced(&g, z, &q_z)?)?;
                if let Some(c) = constant_ratio(&quotient, &base, z)?.filter(|c| *c != int(0)) {
                    return Ok(Some(Telescoped {
                        c,
                        g,
                        q: q.clone(),
                        z: z.clone(),
                        down,
                        form: Form::Trig(TrigForm {
                            name,
                            scale: scale.clone(),
                            e,
                            w,
                        }),
                    }));
                }
            }
        }
    }
    Ok(None)
}

/// `t(Z) = c*G(Q*Z)/G(Z)` with `G = g(u)`, `u = b**w(Z)` the power of `t` whose
/// exponent `w` has `Z` (the others integer powers of it), `t` a rational
/// function `R` of `u`: `R(u) = c*g(u**Q)/g(u)` when `w` grows with `Z`
/// ([`mahler_telescoper`]), `1/R(v**Q) = g(v**Q)/(c*g(v))` when it decreases
/// (`u = v**Q`) (`_power_telescoped`).
fn power_telescoped(t: &Basic, z: &Basic, q: &crate::numbers::Int) -> PolyResult<Option<Telescoped>> {
    let mut nodes: Vec<Basic> = t.atoms(Some(&|p: &Basic| {
        p.is_pow() && p.args()[1].has(z) && !p.args()[0].has(z)
    }));
    nodes.sort_by_cached_key(crate::core::sorting::sort_key);
    let Some(first) = nodes.first() else {
        return Ok(None);
    };
    let (b, w) = (first.args()[0].clone(), first.args()[1].clone());
    // (w the exponent of which the others are integer multiples: x**Z of x**(2*Z))
    let mut multiples: Vec<Basic> = Vec::new();
    for p in &nodes {
        let multiple: Basic = cancel(&d2(&p.args()[1], &w)?)?;
        if p.args()[0] != b || !multiple.is_rational_class() {
            return Ok(None);
        }
        multiples.push(multiple);
    }
    let common: Basic = common_denominator(&multiples);
    let w: Basic = d2(&w, &common)?;
    let Some(down) = direction(&w, z, q)? else {
        return Ok(None);
    };
    let u: Basic = crate::core::symbol::Dummy::new("u", &[]).0;
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for (p, m) in nodes.iter().zip(&multiples) {
        rule.insert(p.clone(), pw(&u, &m2(m, &common)?)?);
    }
    let r: Basic = cancel(&crate::core::function::xreplace_evaluated(t, &rule)?)?;
    if r.has(z) {
        return Ok(None);
    }
    // (a polynomial of a degree which does not fit is out of reach)
    let Ok(small) = i64::try_from(q) else {
        return Ok(None);
    };
    let solved: Option<(Basic, Basic)> = if down {
        let v: Basic = crate::core::symbol::Dummy::new("v", &[]).0;
        let inverse: Basic = cancel(&d2(&int(1), &subs(&r, &u, &pw(&v, &int(small))?)?)?)?;
        match mahler_telescoper(&inverse, &v, small)? {
            Some((c, g)) => Some((cancel(&d2(&int(1), &c)?)?, subs(&g, &v, &u)?)),
            None => None,
        }
    } else {
        mahler_telescoper(&r, &u, small)?
    };
    let Some((c, g)) = solved else {
        return Ok(None);
    };
    Ok(Some(Telescoped {
        c,
        g: subs(&g, &u, &pw(&b, &w)?)?,
        q: q.clone(),
        z: z.clone(),
        down,
        form: Form::Power(PowerForm {
            g,
            b,
            w1: subs(&w, z, &int(1))?,
            u,
        }),
    }))
}

/// `term` as the quotient of consecutive values of a function of a power
/// (`_telescoped`).
fn telescoped(term: &Basic, k: &Basic) -> PolyResult<Option<Telescoped>> {
    if term.is_pow() && term.args()[0].has(k) {
        if let Some(p) = as_int(&term.args()[1]) {
            // (cos(x/2**k)**2: the base telescopes, its power too)
            let Some(found) = telescoped(&term.args()[0], k)? else {
                return Ok(None);
            };
            let form: Form = match found.form {
                Form::Trig(trig) => Form::Trig(TrigForm { e: trig.e * p, ..trig }),
                Form::Power(power) => Form::Power(PowerForm {
                    g: pw(&power.g, &int(p))?,
                    ..power
                }),
            };
            return Ok(Some(Telescoped {
                c: pw(&found.c, &int(p))?,
                g: pw(&found.g, &int(p))?,
                q: found.q,
                z: found.z,
                down: found.down,
                form,
            }));
        }
    }
    let Some((q, t, z)) = kernel(term, k)? else {
        return Ok(None);
    };
    let found: Option<Telescoped> = trig_telescoped(&t, &z, &q)?;
    if found.is_some() {
        return Ok(found);
    }
    power_telescoped(&t, &z, &q)
}

/// The product of `term` over `limits` when `term(k) = c*G(k + 1)/G(k)` for a
/// function `G` of a power `Q**k` (`Q >= 2`): the partial products are `c**(n -
/// a + 1)*G(n + 1)/G(a)`. `None` when `term` is no such quotient.
///
/// Two kinds of `G` are found: a power of `sin`, `sinh`, `cos` or `cosh` of a
/// multiple of the argument of the functions of `term`, the argument being
/// multiplied or divided by `Q` from one factor to the next (`cos(y) =
/// sin(2*y)/(2*sin(y))`, `1 + 2*cos(2*y) = sin(3*y)/sin(y)`), checked as an
/// identity of rational functions of `exp(I*y)`; a rational function `g(u)` of
/// the power `u = b**w(k)` whose exponent is multiplied or divided by `Q`,
/// `term` a rational function `R(u)` with `R(u) = c*g(u**Q)/g(u)`
/// ([`mahler_telescoper`]: `1 + u = (1 - u**2)/(1 - u)`).
///
/// To infinity, `c**N*G(N + 1)` has a limit `L` in three cases: the argument
/// `w` of the functions tends to 0 (`G ~ (scale*w)**mu`, `mu = e` for `sin**e`,
/// `sinh**e`, 0 for `cos`, `cosh`) and `c = Q**mu`; `u = b**w` with `w` growing,
/// `|b**w(0)| < 1` (a condition, `u -> 0`), `c = 1` and `g(0)` finite and not 0;
/// `u` with `w` decreasing (`u -> 1`, `u - 1 ~ w*log(b)`), `g ~ kappa*(u -
/// 1)**mu` and `c = Q**mu`. The product is `c**(1 - a)*L/G(a)`: `sin(x)/x` for
/// the product of `cos(x/2**k)` from 1, `1/(1 - x)` for that of `1 + x**(2**k)`
/// from 0, `(x - 1)/log(x)` for that of `(1 + x**(1/2**k))/2` from 1. Otherwise
/// `None`. Where `w` is 0 (`x = 0` for `cos(x/2**k)`) every factor is the term
/// at `w = 0`, 1, and so is the product: that case is given when `L` is
/// undefined there (`mu != 0`). The value is that of the meromorphic function of
/// the parameters: at a value where a factor is undefined (`x = pi` for
/// `1/cos(x/2**k)`) the product is, the closed form need not be.
///
/// A finite product whose closed form has a denominator with the upper limit or
/// with a trigonometric function is given where they do not vanish, the product
/// unevaluated elsewhere: `sin(x)/(2**n*sin(x/2**n))` for the product of
/// `cos(x/2**k)` from 1 to `n`, where `sin(x/2**n) != 0`. When `G(a)` is 0 or
/// undefined the closed form is not used: `u` at a fixed point of `u -> u**Q`
/// from `a` on makes the term constant, its power for `n >= a - 1` (`1 +
/// (-1)**(2**k)` from 2, the case `x = -1` of `1 + x**(2**k)`); otherwise
/// `None`. The other isolated values of the parameters get their cases from
/// [`with_product_special_values`], through `product`.
///
/// I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and Products*,
/// 7th ed., Academic Press, 2007, section 1.43 (`telescoping_product`).
pub fn telescoping_product(term: &Basic, limits: &Limit) -> OptR {
    use crate::concrete::expr_with_limits::product_;
    use crate::core::logic::{and_, false_, true_};
    use crate::core::relational::{eq, ge, lt, ne};
    use crate::functions::elementary::piecewise::piecewise;
    let (k, a, n) = limits;
    if matches!(a.head(), Head::NegativeInfinity | Head::Infinity) || matches!(n.head(), Head::NegativeInfinity) {
        return Ok(None);
    }
    let Some(found) = telescoped(term, k)? else {
        return Ok(None);
    };
    let whole: Basic = Basic::integer(found.q.clone());
    let one: Basic = int(1);
    let zero: Basic = int(0);
    let g_at = |at: &Basic| -> R {
        use crate::simplify::powsimp::{count_ops, powsimp, Combine};
        powsimp(
            &subs(&found.g, &found.z, &pw(&whole, at)?)?,
            true,
            Combine::All,
            false,
            &count_ops,
        )
    };
    let unevaluated = || product_(term, &[tuple(limits)]);
    let start: Basic = g_at(a)?;
    if start == zero || undefined(&start) {
        // (1 + x**(2**k) from 2 at x = -1: u = 1 from the start on, a fixed point of u -> u**Q, where g is 0;
        // the term is constant there, the product its power from the start on)
        let Form::Power(power) = &found.form else {
            return Ok(None);
        };
        if found.down || is_infinity(n) {
            return Ok(None);
        }
        let u_at = |at: &Basic| -> R { pw(&power.b, &m2(&power.w1, &pw(&whole, at)?)?) };
        if u_at(a)? != u_at(&a2(a, &one)?)? {
            return Ok(None);
        }
        let constant: Basic = replaced(term, k, a)?;
        if undefined(&constant) {
            return Ok(None);
        }
        let value: Basic = pw(&constant, &count_of(n, a)?)?;
        return piecewise(&[(value, ge(n, &s2(a, &one)?)?), (unevaluated()?, true_())]).map(Some);
    }
    if !is_infinity(n) {
        let end: Basic = g_at(&a2(n, &one)?)?;
        let value: Basic = tidy(&d2(&m2(&pw(&found.c, &count_of(n, a)?)?, &end)?, &start)?)?;
        let (_, denominator) = crate::core::expr::as_numer_denom(&value)?;
        let limit_symbols = n.free_symbols();
        let mut conditions: Vec<Basic> = Vec::new();
        for d in crate::core::expr::factors_of(&denominator) {
            if limit_symbols.iter().any(|s| d.has(s)) || !trig_nodes(&d).is_empty() {
                conditions.push(ne(&d, &zero)?);
            }
        }
        if conditions.contains(&false_()) {
            return Ok(None);
        }
        conditions.retain(|c| *c != true_());
        if conditions.is_empty() {
            return Ok(Some(value));
        }
        return piecewise(&[(value, and_(&conditions)), (unevaluated()?, true_())]).map(Some);
    }
    let c: &Basic = &found.c;
    // (c**(1 - a))
    let constant = || -> R { cancel(&pw(c, &s2(&one, a)?)?) };
    match &found.form {
        Form::Trig(trig) => {
            if !found.down {
                return Ok(None);
            }
            let mu: i64 = if matches!(trig.name, Function::Sin | Function::Sinh) {
                trig.e
            } else {
                0
            };
            if cancel(&s2(c, &pw(&whole, &int(mu))?)?)? != zero {
                return Ok(None);
            }
            // w = A/Z: G(Q**(N + 1)) ~ (scale*A/Q**(N + 1))**mu
            let big_a: Basic = cancel(&m2(&trig.w, &found.z)?)?;
            let limit: Basic = m2(&pw(&m2(&trig.scale, &big_a)?, &int(mu))?, &pw(&whole, &int(-mu))?)?;
            let value: Basic = d2(&m2(&constant()?, &limit)?, &start)?;
            if big_a.free_symbols().is_empty() || mu == 0 {
                return Ok(Some(value));
            }
            // (at A = 0 every factor is the term at w = 0, 1 where the product converges: x/sin(x) for the
            // product of 1/cos(x/2**k) has no case there)
            let rule: std::collections::HashMap<Basic, Basic> = trig_nodes(term)
                .into_iter()
                .map(|node| {
                    let odd: bool = matches!(node.head(), Head::Function(Function::Sin | Function::Sinh));
                    (node, int(i64::from(!odd)))
                })
                .collect();
            if crate::core::function::xreplace_evaluated(term, &rule)? != one {
                return Ok(Some(value));
            }
            piecewise(&[(one, eq(&big_a, &zero)?), (value, true_())]).map(Some)
        }
        Form::Power(power) if !found.down => {
            if cancel(&s2(c, &one)?)? != zero {
                return Ok(None);
            }
            let at_zero: Basic = cancel(&subs(&power.g, &power.u, &zero)?)?;
            if undefined(&at_zero) || at_zero == zero {
                return Ok(None);
            }
            let value: Basic = tidy(&d2(&at_zero, &start)?)?;
            let base: Basic = pw(&power.b, &power.w1)?;
            let condition: Basic = lt(&crate::functions::elementary::complexes::abs_(&base)?, &one)?;
            if condition == true_() {
                return Ok(Some(value));
            }
            if condition == false_() {
                return Ok(None);
            }
            piecewise(&[(value, condition), (unevaluated()?, true_())]).map(Some)
        }
        Form::Power(power) => {
            use crate::polys::polytools::Poly;
            let u: &Basic = &power.u;
            let poly = |e: &Basic| Poly::new(e, std::slice::from_ref(u));
            let divisor: Poly = poly(&s2(u, &one)?)?;
            // the polynomial without its factors u - 1, their number
            let stripped = |e: &Basic| -> PolyResult<(Poly, i64)> {
                let (mut p, mut count) = (poly(e)?, 0i64);
                while p.degree(0)? > 0 && p.rem(&divisor)?.is_zero() {
                    p = p.quo(&divisor)?;
                    count += 1;
                }
                Ok((p, count))
            };
            let (top, bottom) = crate::core::expr::as_numer_denom(&power.g)?;
            let ((top, zeros), (bottom, poles)) = (stripped(&top)?, stripped(&bottom)?);
            let mu: i64 = zeros - poles;
            let kappa: Basic = cancel(&d2(
                &subs(&top.as_expr()?, u, &one)?,
                &subs(&bottom.as_expr()?, u, &one)?,
            )?)?;
            if cancel(&s2(c, &pw(&whole, &int(mu))?)?)? != zero || kappa == zero {
                return Ok(None);
            }
            // u = b**(w1/Q**k): u - 1 ~ w1*log(b)/Q**k
            let slope: Basic = m2(&power.w1, &crate::functions::elementary::exponential::log(&power.b)?)?;
            let limit: Basic = m2(&m2(&kappa, &pw(&slope, &int(mu))?)?, &pw(&whole, &int(-mu))?)?;
            let value: Basic = d2(&m2(&constant()?, &limit)?, &start)?;
            tidy(&crate::polys::polytools::factor(&value, &[], false, true)?).map(Some)
        }
    }
}

/// `e` with the sign of a negative numerator moved into a denominator which is
/// a sum: `1/(1 - x)` for `-1/(x - 1)` (`_tidy`).
fn tidy(e: &Basic) -> R {
    use crate::core::mul::neg;
    let (numerator, denominator) = crate::core::expr::as_numer_denom(e)?;
    if denominator.is_add() && crate::core::printing::could_extract_minus_sign(&numerator) {
        let opposite: Basic = crate::core::function::expand_default(&neg(&denominator)?)?;
        return d2(&neg(&numerator)?, &opposite);
    }
    Ok(e.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::printing::sstr;

    fn symbol(name: &str, integer: bool) -> Basic {
        let facts = [(Predicate::integer, true)];
        crate::core::symbol::Symbol::new(name, if integer { &facts } else { &[] }).0
    }

    /// The equations of `test_mahler_telescoper`.
    #[test]
    fn mahler_equations() {
        let u: Basic = symbol("u", false);
        let (one, two) = (int(1), int(2));
        let (square, cube) = (pw(&u, &two).unwrap(), pw(&u, &int(3)).unwrap());
        let solved = |r: &Basic, q: i64| {
            mahler_telescoper(r, &u, q)
                .unwrap()
                .map(|(c, g)| format!("{} {}", sstr(&c), sstr(&g)))
        };
        let plus: Basic = a2(&one, &u).unwrap();
        assert_eq!(solved(&plus, 2), Some("1 u - 1".to_string()));
        let minus: Basic = a2(&s2(&one, &u).unwrap(), &square).unwrap();
        assert_eq!(solved(&minus, 2), Some("1 u**2 + u + 1".to_string()));
        let cubic: Basic = a2(&plus, &square).unwrap();
        assert_eq!(solved(&cubic, 3), Some("1 u - 1".to_string()));
        assert_eq!(solved(&cubic, 2), None);
        assert_eq!(solved(&a2(&one, &cube).unwrap(), 3), None);
        assert_eq!(solved(&a2(&one, &m2(&two, &u).unwrap()).unwrap(), 2), None);
    }

    /// The products of `test_sum_round_SG.py`.
    #[test]
    fn telescoping_products() {
        let (k, n, x) = (symbol("k", true), symbol("n", true), symbol("x", false));
        let (one, two) = (int(1), int(2));
        let shown = |f: &Basic, a: &Basic, b: &Basic| sstr(&product(f, &(k.clone(), a.clone(), b.clone())).unwrap());
        let power: Basic = pw(&two, &k).unwrap();
        let halved: Basic = apply(Function::Cos, &d2(&x, &power).unwrap()).unwrap();
        assert_eq!(
            shown(&halved, &one, &Basic::oo()),
            "Piecewise((1, Eq(x, 0)), (sin(x)/x, True))"
        );
        assert_eq!(
            shown(&halved, &one, &n),
            "Piecewise((sin(x)/(2**n*sin(x/2**n)), Ne(sin(x/2**n), 0)), (Product(cos(x/2**k), (k, 1, n)), True))"
        );
        let doubled: Basic = a2(&one, &pw(&x, &power).unwrap()).unwrap();
        assert_eq!(
            shown(&doubled, &int(0), &Basic::oo()),
            "Piecewise((1/(1 - x), Abs(x) < 1), (Product(x**(2**k) + 1, (k, 0, oo)), True))"
        );
        let quotient: Basic = a2(&one, &d2(&one, &k).unwrap()).unwrap();
        assert_eq!(shown(&quotient, &one, &n), "n + 1");
        let squares: Basic = s2(&one, &d2(&one, &pw(&k, &two).unwrap()).unwrap()).unwrap();
        assert_eq!(shown(&squares, &two, &n), "(n + 1)/(2*n)");
    }
}
