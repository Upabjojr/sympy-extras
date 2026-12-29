//! Port of `sympy_extras/solvers/dsolve.py`: the general solutions of
//! ordinary differential equations by the classical methods (linear
//! equations with constant coefficients, Euler's equations, the reduction
//! to the lowest derivative, the algorithms for rational coefficients,
//! variation of parameters; separable, Bernoulli, exact and homogeneous
//! first order equations; products of factors). The particular solution of an
//! equation with constant coefficients or of Euler's equation with parameters
//! or irrational numbers (or of the third order and more) is found by
//! undetermined coefficients: linear algebra over the field of the
//! parameters, no quadrature.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::solvers::kovacic::{coefficients as poly_coefficients, failure, replaced};

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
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
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pow(b, &int(-1))?])
}
fn sqrt(e: &Basic) -> R {
    pow(e, &Basic::half())
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn sum(terms: &[Basic]) -> R {
    if terms.is_empty() {
        Ok(Basic::zero())
    } else {
        add(terms)
    }
}
fn eq(a: &Basic, b: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, a, b)
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn attempt<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout(), f)
}
fn is_expr(b: &Basic) -> bool {
    !crate::core::logic::is_boolean(b) && !crate::sets::sets::is_set(b) && !matches!(b.head(), Head::Tuple)
}
fn terms_of(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn factors_of(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn is_eq(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(RelOp::Eq))
}

/// The normal form by the native `cancel`, `e` itself when it fails
/// (`_normal`).
fn normal(e: &Basic) -> R {
    match crate::polys::polytools::cancel(e, &[]) {
        Ok(c) => Ok(c),
        Err(err) if failure(&err) => Ok(e.clone()),
        Err(err) => Err(err),
    }
}

/// The expression which is zero (`_as_zero`).
fn as_zero(equation: &Basic) -> R {
    if is_eq(equation) {
        let (lhs, rhs) = (&equation.args()[0], &equation.args()[1]);
        if is_expr(lhs) && is_expr(rhs) {
            return sub(lhs, rhs);
        }
        return Err(PolyError::Type(format!(
            "{} is not an equation of expressions",
            equation
        )));
    }
    if !is_expr(equation) {
        return Err(PolyError::Type(format!("{} is not an equation", equation)));
    }
    Ok(equation.clone())
}

/// The variable of `f(x)` (`_variable`).
fn variable(f: &Basic) -> PolyResult<Basic> {
    if f.args().len() != 1 || !f.args()[0].is_symbol() {
        return Err(PolyError::Value(format!("{} is not a function of one symbol", f)));
    }
    Ok(f.args()[0].clone())
}

/// The order of the highest derivative of `f` in `e` (`_order`).
fn order(e: &Basic, f: &Basic) -> PolyResult<u64> {
    let x: Basic = variable(f)?;
    let mut n: u64 = 0;
    for d in e.atoms(Some(&|t: &Basic| matches!(t.head(), Head::Derivative))) {
        if d.args()[0] == *f {
            let mut count: u64 = 0;
            for pair in &d.args()[1..] {
                if pair.args()[0] == x {
                    count += pair.args()[1]
                        .as_rational()
                        .and_then(|r| u64::try_from(&crate::numbers::numer(r)).ok())
                        .unwrap_or(1);
                }
            }
            n = n.max(count);
        }
    }
    Ok(n)
}

/// `n` constants `C1, C2, ...` not in `taken` (`_constants`).
pub(crate) fn constants(taken: &BTreeSet<Basic>, n: usize) -> Vec<Basic> {
    let names: BTreeSet<String> = taken.iter().map(|s| s.to_string()).collect();
    let mut result: Vec<Basic> = Vec::new();
    let mut k: usize = 1;
    while result.len() < n {
        let name: String = format!("C{}", k);
        if !names.contains(&name) {
            result.push(crate::core::symbol::Symbol::new(&name, &[]).0);
        }
        k += 1;
    }
    result
}

fn symbols_of(e: &Basic) -> BTreeSet<Basic> {
    e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect()
}

fn closed_integral(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    crate::integrals::indefinite::closed_antiderivative(e, x, false, false, None)
}

// ---------------------------------------------------------------------------
// linear equations

/// `([a_0, ..., a_n], b)` with `a_n y^(n) + ... + a_0 y = b`, when the
/// equation is linear in `f` (`linear_coefficients`).
pub fn linear_coefficients(equation: &Basic, f: &Basic) -> PolyResult<Option<(Vec<Basic>, Basic)>> {
    let e: Basic = as_zero(equation)?;
    let x: Basic = variable(f)?;
    let n: u64 = order(&e, f)?;
    let mut coefficients: Vec<Basic> = Vec::new();
    let mut rest: Basic = expand(&e)?;
    for i in (0..=n).rev() {
        let term: Basic = diff(f, &x, i)?;
        let c: Basic = crate::core::expr::coeff(&rest, &term)?;
        if c != Basic::zero() {
            rest = expand(&sub(&rest, &mul(&[c.clone(), term])?)?)?;
        }
        coefficients.push(c);
    }
    if rest.has(f) || coefficients.iter().any(|c| c.has(f)) {
        return Ok(None);
    }
    coefficients.reverse();
    if *coefficients.last().expect("nonempty") == Basic::zero() {
        return Ok(None);
    }
    Ok(Some((coefficients, neg(&rest)?)))
}

/// The coefficients times the product of their distinct denominators
/// (`_cleared`).
fn cleared(p: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut denominators: Vec<Basic> = Vec::new();
    for c in p {
        let d: Basic = crate::core::expr::as_numer_denom(&normal(c)?)?.1;
        if d != Basic::one() {
            let mut known: bool = false;
            for e in &denominators {
                if expand(&sub(&d, e)?)? == Basic::zero() {
                    known = true;
                    break;
                }
            }
            if !known {
                denominators.push(d);
            }
        }
    }
    if denominators.is_empty() {
        return Ok(p.to_vec());
    }
    let common: Basic = mul(&denominators)?;
    p.iter().map(|c| normal(&mul(&[c.clone(), common.clone()])?)).collect()
}

/// `e`, a polynomial in `m`, with the denominators of its coefficients
/// cleared (`_cleared_polynomial`).
fn cleared_polynomial(e: &Basic, m: &Basic) -> R {
    let terms: BTreeMap<i64, Basic> = poly_coefficients(e, m)?;
    let degree: i64 = terms.keys().next_back().copied().unwrap_or(0);
    let coefficients: Vec<Basic> = (0..=degree)
        .map(|i| terms.get(&i).cloned().unwrap_or_else(Basic::zero))
        .collect();
    let c: Vec<Basic> = cleared(&coefficients)?;
    let mut parts: Vec<Basic> = Vec::new();
    for (i, ci) in c.iter().enumerate() {
        parts.push(mul(&[ci.clone(), pow(m, &int(i as i64))?])?);
    }
    expand(&sum(&parts)?)
}

type Roots = Vec<(Basic, usize)>;

fn sorted_roots(mut pairs: Roots) -> Roots {
    pairs.sort_by_cached_key(|(r, _)| crate::core::sorting::sort_key(r));
    pairs
}

/// The roots of `sum p_i m**i` with their multiplicities, `None` when they
/// are not all found (`_characteristic_roots`).
fn characteristic_roots(p: &[Basic]) -> PolyResult<Option<Roots>> {
    let m: Basic = dummy("m");
    let mut parts: Vec<Basic> = Vec::new();
    for (i, c) in p.iter().enumerate() {
        parts.push(mul(&[c.clone(), pow(&m, &int(i as i64))?])?);
    }
    let polynomial: Basic = sum(&parts)?;
    // (roots, but for a cubic whose depressed coefficient is zero without being written 0, which Cardano's
    // formula made nan for every value of the parameters)
    let found = match crate::polys::polyroots::generic_roots(&polynomial, std::slice::from_ref(&m), true, true) {
        Ok(found) => found,
        Err(e) if failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let pairs: Roots = found
        .iter()
        .filter(|(r, _)| is_expr(r))
        .map(|(r, k)| (r.clone(), *k))
        .collect();
    if pairs.iter().map(|(_, k)| *k).sum::<usize>() != p.len() - 1 {
        return Ok(None);
    }
    Ok(Some(sorted_roots(pairs)))
}

/// `(a, b)` with `r = a + b I` when `r` has an explicit imaginary part
/// (`_real_imaginary`).
fn real_imaginary(r: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
    if !r.has(&i_unit) {
        return Ok(None);
    }
    let a: Basic = replaced(r, &[(i_unit.clone(), Basic::zero())])?;
    let b: Basic = crate::core::expr::coeff(&expand(&sub(r, &a)?)?, &i_unit)?;
    if b == Basic::zero()
        || b.has(&i_unit)
        || is(&b, Predicate::extended_real) != Some(true)
        || is(&a, Predicate::extended_real) != Some(true)
        || expand(&sub(&add(&[a.clone(), mul(&[b.clone(), i_unit])?])?, r)?)? != Basic::zero()
    {
        return Ok(None);
    }
    Ok(Some((expand(&a)?, b)))
}

/// The solutions for the roots, a conjugate pair as real functions
/// (`_root_basis`).
fn root_basis(pairs: &Roots, x: &Basic, t: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let euler: bool = t != x;
    let mut basis: Vec<Basic> = Vec::new();
    let mut done: Vec<Basic> = Vec::new();
    let power = |k: usize| -> R {
        if k != 0 {
            pow(t, &int(k as i64))
        } else {
            Ok(Basic::one())
        }
    };
    let growth = |a: &Basic| -> R {
        if euler {
            pow(x, a)
        } else {
            exp(&mul(&[a.clone(), x.clone()])?)
        }
    };
    for (r, k) in pairs {
        let mut seen: bool = false;
        for d in &done {
            if expand(&sub(r, d)?)? == Basic::zero() {
                seen = true;
                break;
            }
        }
        if seen {
            continue;
        }
        if let Some((a, mut b)) = real_imaginary(r)? {
            let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
            let conjugate: Basic = sub(&a, &mul(&[b.clone(), i_unit])?)?;
            let mut partner: bool = false;
            for (q, j) in pairs {
                if j == k && expand(&sub(q, &conjugate)?)? == Basic::zero() {
                    partner = true;
                    break;
                }
            }
            if partner {
                done.push(conjugate);
                if b.is_number_node() && is(&b, Predicate::negative) == Some(true) {
                    b = neg(&b)?;
                }
                let bt: Basic = mul(&[b.clone(), t.clone()])?;
                for j in 0..*k {
                    basis.push(mul(&[power(j)?, growth(&a)?, sin(&bt)?])?);
                    basis.push(mul(&[power(j)?, growth(&a)?, cos(&bt)?])?);
                }
                continue;
            }
        }
        done.push(r.clone());
        for j in 0..*k {
            basis.push(mul(&[power(j)?, growth(r)?])?);
        }
    }
    Ok(basis)
}

/// A basis of the solutions of `sum a_i y^(i) = 0`, `None` when not all of
/// them are found (`linear_basis`).
pub fn linear_basis(coefficients: &[Basic], x: &Basic, general: bool) -> PolyResult<Option<Vec<Basic>>> {
    let n: usize = coefficients.len() - 1;
    let leading: &Basic = &coefficients[n];
    let p: Vec<Basic> = coefficients
        .iter()
        .map(|c| normal(&div(c, leading)?))
        .collect::<PolyResult<_>>()?;
    if n == 0 {
        return Ok(Some(Vec::new()));
    }
    if p.iter().all(|c| !c.has(x)) {
        return match characteristic_roots(&cleared(&p)?)? {
            None => Ok(None),
            Some(pairs) => Ok(Some(root_basis(&pairs, x, x)?)),
        };
    }
    let scaled: Vec<Basic> = p
        .iter()
        .enumerate()
        .map(|(i, c)| normal(&mul(&[c.clone(), pow(x, &int((n - i) as i64))?])?))
        .collect::<PolyResult<_>>()?;
    if scaled.iter().all(|c| !c.has(x)) {
        // Euler: x**n y^(n) + ... with y = x**m
        let m: Basic = dummy("m");
        let indicial: Basic = indicial_polynomial(&scaled, &m)?;
        let found: Roots = match cleared_polynomial(&indicial, &m)
            .and_then(|poly| crate::polys::polyroots::generic_roots(&poly, std::slice::from_ref(&m), true, true))
        {
            Ok(found) => found
                .iter()
                .filter(|(r, _)| is_expr(r))
                .map(|(r, k)| (r.clone(), *k))
                .collect(),
            Err(e) if failure(&e) => Vec::new(),
            Err(e) => return Err(e),
        };
        if found.iter().map(|(_, k)| *k).sum::<usize>() == n {
            return Ok(Some(root_basis(&sorted_roots(found), x, &log(x)?)?));
        }
    }
    if n == 1 {
        let minus: Basic = neg(&p[0])?;
        return Ok(Some(vec![match closed_integral(&minus, x)? {
            None => exp(&crate::integrals::integral::integral(&minus, x, None)?)?,
            Some(exponent) => simplified_exp(&exponent)?,
        }]));
    }
    let k: usize = p.iter().take_while(|c| **c == Basic::zero()).count();
    if k > 0 {
        let Some(reduced) = linear_basis(&p[k..], x, general)? else {
            return Ok(None);
        };
        let mut basis: Vec<Basic> = (0..k)
            .map(|j| {
                if j != 0 {
                    pow(x, &int(j as i64))
                } else {
                    Ok(Basic::one())
                }
            })
            .collect::<PolyResult<_>>()?;
        for v in reduced {
            let mut w: Basic = v;
            for _ in 0..k {
                let Some(integral) = closed_integral(&w, x)? else {
                    return Ok(None);
                };
                w = integral;
            }
            basis.push(w);
        }
        return Ok(Some(basis));
    }
    if !general {
        return Ok(None);
    }
    let y: Basic =
        std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("_y", None, &[])).apply(vec![x.clone()])?;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in p.iter().enumerate() {
        terms.push(mul(&[c.clone(), diff(&y, x, i as u64)?])?);
    }
    let equation: Basic = sum(&terms)?;
    let found: Option<Vec<Basic>> =
        match attempt(|| crate::solvers::linear_ode::dsolve_linear(&equation, &y, true, false, false)) {
            Ok(found) => found,
            Err(e) if failure(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
    Ok(found.filter(|b| b.len() == n))
}

/// `exp(exponent)` with the logarithms of the exponent taken out
/// (`_simplified_exp`).
fn simplified_exp(exponent: &Basic) -> R {
    let value: Basic = exp(exponent)?;
    match crate::simplify::powsimp::powsimp_default(&value) {
        Ok(v) => Ok(v),
        Err(e) if failure(&e) => Ok(value),
        Err(e) => Err(e),
    }
}

/// The general solution of a linear equation (`_linear`).
fn linear(coefficients: &[Basic], b: &Basic, f: &Basic, taken: &BTreeSet<Basic>) -> PolyResult<Option<Vec<Basic>>> {
    let x: Basic = variable(f)?;
    let n: usize = coefficients.len() - 1;
    let Some(found_basis) = linear_basis(coefficients, &x, true)?.filter(|v| v.len() == n) else {
        return Ok(None);
    };
    // a basis is defined up to constant factors: the numbers are left out
    let basis: Vec<Basic> = found_basis
        .iter()
        .map(|b| without_number(b, &x))
        .collect::<PolyResult<_>>()?;
    let mut particular: Basic = Basic::zero();
    let leading: &Basic = &coefficients[n];
    // (with parameters or irrational numbers, whose equations at the special values of the parameters must be
    // solved within the budget of the cases, and from the third order on: the bug was that y(4) + (k -
    // 3)*y(3) + (3 - 3*k)*y(2) + (3*k - 1)*y(1) - k*y = sin(x) at k = -1 took variation of parameters 3
    // seconds, the whole budget, and its triple root had no case)
    let parametric: bool = coefficients
        .iter()
        .chain(std::iter::once(b))
        .any(|c| symbols_of(c).iter().any(|s| *s != x) || !rational_numbers(c));
    let undetermined: Option<Basic> = if *b != Basic::zero() && (parametric || n >= 3) {
        let p: Vec<Basic> = coefficients
            .iter()
            .map(|c| normal(&div(c, leading)?))
            .collect::<PolyResult<_>>()?;
        parametric_particular(&p, &normal(&div(b, leading)?)?, &x)?
    } else {
        None
    };
    if let Some(undetermined) = undetermined {
        // (with parameters: variation of parameters and the simplification of its quadratures took more than
        // the budget of the cases of the special values, which were then missing: the resonance a = -4*k - 4
        // of a*y'' + 2*y' + k*y = exp(x/2))
        particular = reduced_particular(&undetermined, &basis, &x)?;
    } else if *b != Basic::zero() {
        let l = crate::solvers::linear_ode::LinearOperator::new(coefficients, &x);
        let found: Option<Basic> =
            match attempt(|| crate::solvers::factorization::variation_of_parameters(&l, &basis, b)) {
                Ok(found) => found,
                Err(e) if failure(&e) => return Ok(None),
                Err(e) => return Err(e),
            };
        let Some(found) = found else {
            return Ok(None);
        };
        // a right-hand side with jumps or point masses: the particular solution in its family (Heaviside, Abs,
        // Piecewise), each piece simplified
        let stepped: Option<Basic> = in_family(&found, &x, b)?;
        particular = reduced_particular(&stepped.map_or_else(|| tidy(&found), Ok)?, &basis, &x)?;
    }
    let cs: Vec<Basic> = constants(taken, n);
    let mut parts: Vec<Basic> = vec![particular.clone()];
    for (c, s) in cs.iter().zip(&basis) {
        parts.push(mul(&[c.clone(), s.clone()])?);
    }
    let mut general: Basic = add(&parts)?;
    if n == 1 && particular != Basic::zero() && !crate::solvers::distributional::has_steps(b, &x) {
        // SymPy's form of the first order (C1 + Integral(Q/y1)) y1 when shorter
        let quotient: Basic = tidy(&div(&particular, &basis[0])?)?;
        let factored: Basic = mul(&[add(&[cs[0].clone(), quotient])?, basis[0].clone()])?;
        if ops(&factored)? < ops(&general)? {
            general = factored;
        }
    }
    Ok(Some(vec![eq(f, &general)]))
}

/// `e` written as [`crate::solvers::distributional::in_family`] does when `like`
/// has steps in `x`, `None` otherwise (`_in_family`).
fn in_family(e: &Basic, x: &Basic, like: &Basic) -> PolyResult<Option<Basic>> {
    if !crate::solvers::distributional::has_steps(like, x) {
        return Ok(None);
    }
    crate::solvers::distributional::in_family(e, x, like)
}

fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

/// The particular solution without its terms which are constant multiples
/// of solutions of the basis (`_reduced_particular`).
fn reduced_particular(particular: &Basic, basis: &[Basic], x: &Basic) -> R {
    let terms: Vec<Basic> = terms_of(&expand(particular)?);
    let mut kept: Vec<Basic> = Vec::new();
    for term in &terms {
        let mut absorbed: bool = false;
        for b in basis {
            if *b != Basic::zero() && !normal(&div(term, b)?)?.has(x) {
                absorbed = true;
                break;
            }
        }
        if !absorbed {
            kept.push(term.clone());
        }
    }
    if kept.len() == terms.len() {
        return Ok(particular.clone());
    }
    sum(&kept)
}

/// `b` without a constant factor which is a nonzero number
/// (`_without_number`).
fn without_number(b: &Basic, _x: &Basic) -> R {
    if !b.is_mul() {
        return Ok(b.clone());
    }
    let numbers: usize = b
        .args()
        .iter()
        .filter(|f| is_expr(f) && f.free_symbols().is_empty())
        .count();
    if numbers == 0 {
        return Ok(b.clone());
    }
    let rest: Vec<Basic> = b
        .args()
        .iter()
        .filter(|f| is_expr(f) && !f.free_symbols().is_empty())
        .cloned()
        .collect();
    if rest.is_empty() {
        Ok(b.clone())
    } else {
        mul(&rest)
    }
}

/// A term `c x**j exp(s x) cos(w x + phi)` (`sin` when `is_sin`, no
/// trigonometric factor when `w` is 0) of a right-hand side (`_ForcingTerm`).
pub(crate) struct ForcingTerm {
    pub(crate) c: Basic,
    pub(crate) j: usize,
    pub(crate) s: Basic,
    pub(crate) w: Basic,
    pub(crate) phi: Basic,
    pub(crate) is_sin: bool,
}

/// `(slope, rest)` with `argument = slope x + rest`, both free of `x`, when it
/// is so (`_linear_in`).
fn linear_in(argument: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let slope: Basic = diff(argument, x, 1)?;
    if slope.has(x) {
        return Ok(None);
    }
    let rest: Basic = expand(&sub(argument, &mul(&[slope.clone(), x.clone()])?)?)?;
    Ok(if rest.has(x) { None } else { Some((slope, rest)) })
}

/// The positive integer `e`.
fn positive_integer(e: &Basic) -> Option<usize> {
    if !crate::core::expr::is_integer_class(e) {
        return None;
    }
    usize::try_from(&crate::numbers::numer(e.as_rational()?))
        .ok()
        .filter(|k| *k > 0)
}

/// `term` as `c t**j g(s) cos(w t + phi)` or `... sin(w t + phi)` (see
/// [`ForcingTerm`]), with `t = x`, `g(s) = exp(s x)` or, for an Euler
/// equation, `t = log(x)`, `g(s) = x**s`; `None` when it is not of that form
/// (two trigonometric factors, a power of one, a negative power of `t`)
/// (`_forcing_term`).
pub(crate) fn forcing_term(term: &Basic, x: &Basic, euler: bool) -> PolyResult<Option<ForcingTerm>> {
    let t: Basic = if euler { dummy("t") } else { x.clone() };
    let term: Basic = if euler {
        replaced(term, &[(log(x)?, t.clone())])?
    } else {
        term.clone()
    };
    let mut c: Basic = Basic::one();
    let mut j: usize = 0;
    let mut s: Basic = Basic::zero();
    let mut trigonometric: Option<(Basic, Basic, bool)> = None;
    for factor in factors_of(&term) {
        let of_base = |base: &Basic| factor.is_pow() && factor.args()[0] == *base;
        if !factor.has(x) && !factor.has(&t) {
            c = mul(&[c, factor])?;
        } else if factor == t {
            j += 1;
        } else if let Some(k) = of_base(&t).then(|| positive_integer(&factor.args()[1])).flatten() {
            j += k;
        } else if euler && factor == *x {
            s = add(&[s, Basic::one()])?;
        } else if euler && of_base(x) && !factor.args()[1].has(x) && !factor.args()[1].has(&t) {
            s = add(&[s, factor.args()[1].clone()])?;
        } else if !euler && factor.is_function(Function::Exp) {
            let Some((slope, rest)) = linear_in(&factor.args()[0], x)? else {
                return Ok(None);
            };
            s = add(&[s, slope])?;
            c = mul(&[c, exp(&rest)?])?;
        } else if (factor.is_function(Function::Sin) || factor.is_function(Function::Cos)) && trigonometric.is_none() {
            let argument: &Basic = &factor.args()[0];
            let linear: Option<(Basic, Basic)> = if euler && argument.has(x) {
                None
            } else {
                linear_in(argument, &t)?
            };
            let Some((slope, rest)) = linear.filter(|(slope, _)| *slope != Basic::zero()) else {
                return Ok(None);
            };
            trigonometric = Some((slope, rest, factor.is_function(Function::Sin)));
        } else {
            return Ok(None);
        }
    }
    let (w, phi, is_sin) = trigonometric.unwrap_or_else(|| (Basic::zero(), Basic::zero(), false));
    Ok(Some(ForcingTerm {
        c,
        j,
        s,
        w,
        phi,
        is_sin,
    }))
}

/// The derivative of a polynomial by its coefficients, from the constant
/// term, with as many coefficients (`_polynomial_derivative`).
fn polynomial_derivative(p: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = p
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, a)| mul(&[int(i as i64), a.clone()]))
        .collect::<PolyResult<_>>()?;
    result.push(Basic::zero());
    Ok(result)
}

/// The derivative of `exp(s x) (A cos(t) + B sin(t))`, `t = w x + phi`, as the
/// pair of polynomials of the same form (`_shifted_derivative`).
fn shifted_derivative(a: &[Basic], b: &[Basic], s: &Basic, w: &Basic) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    let part = |p: &[Basic], q: &[Basic], w: &Basic| -> PolyResult<Vec<Basic>> {
        let dp: Vec<Basic> = polynomial_derivative(p)?;
        p.iter()
            .zip(&dp)
            .zip(q)
            .map(|((p, dp), q)| add(&[mul(&[s.clone(), p.clone()])?, dp.clone(), mul(&[w.clone(), q.clone()])?]))
            .collect()
    };
    Ok((part(a, b, w)?, part(b, a, &neg(w)?)?))
}

/// The seconds of the proof that a number is zero (a root of the characteristic
/// polynomial) (`_ZERO_PROOF_SECONDS`).
const ZERO_PROOF_SECONDS: f64 = 0.5;

/// Whether the number `value`, which is not written `0`, is proved zero
/// (`GoldenRatio**2 - GoldenRatio - 1`, `1 + exp(2*I*pi/3) + exp(-2*I*pi/3)`)
/// (`_hidden_zero`).
fn hidden_zero(value: &Basic) -> PolyResult<bool> {
    if value.is_number_class() || !crate::core::assumptions::is_number(value) {
        return Ok(false);
    }
    crate::solvers::ode_cases::proved_identically_zero(value, ZERO_PROOF_SECONDS)
}

/// The linear form `e` in the `unknowns` with its coefficients which are proved
/// zero ([`hidden_zero`]) written `0` (`_without_hidden_zeros`).
fn without_hidden_zeros(e: &Basic, unknowns: &[Basic]) -> R {
    let mut rest: Basic = e.clone();
    let mut terms: Vec<Basic> = Vec::new();
    for u in unknowns {
        let c: Basic = crate::core::expr::coeff(&rest, u)?;
        if c == Basic::zero() {
            continue;
        }
        rest = expand(&sub(&rest, &mul(&[c.clone(), u.clone()])?)?)?;
        let c: Basic = normal(&c)?;
        if !hidden_zero(&c)? {
            terms.push(mul(&[c, u.clone()])?);
        }
    }
    let constant: Basic = normal(&rest)?;
    if !hidden_zero(&constant)? {
        terms.push(constant);
    }
    sum(&terms)
}

/// A solution of `sum p_i y^(i) = c x**j exp(s x) cos(w x + phi)` (or `sin`),
/// constant `p_i`, by undetermined coefficients: `exp(s x) x**m (A cos + B
/// sin)` with polynomials `A`, `B` of degree `j`, `m` the multiplicity of `s +
/// w I` as a root of the characteristic polynomial (identically in the
/// parameters). For an Euler equation (`euler`), `p` are the coefficients of
/// the indicial polynomial and the same in `t = log(x)`: `x**s t**m (A cos(w t
/// + phi) + B sin(w t + phi))` (`_undetermined_term`).
fn undetermined_term(p: &[Basic], term: &ForcingTerm, x: &Basic, euler: bool) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let (j, s, w) = (term.j, &term.s, &term.w);
    let trigonometric: bool = *w != Basic::zero();
    let root: Basic = add(&[s.clone(), mul(&[w.clone(), Basic::imaginary_unit()])?])?;
    let mut m: usize = 0;
    let mut derivative: Vec<Basic> = p.to_vec();
    while m < p.len() - 1 {
        let mut parts: Vec<Basic> = Vec::new();
        for (i, a) in derivative.iter().enumerate() {
            parts.push(if i > 0 {
                mul(&[a.clone(), pow(&root, &int(i as i64))?])?
            } else {
                a.clone()
            });
        }
        let value: Basic = normal(&expand(&sum(&parts)?)?)?;
        if value != Basic::zero() && !hidden_zero(&value)? {
            break;
        }
        derivative.remove(0);
        for (i, a) in derivative.iter_mut().enumerate() {
            *a = mul(&[int(i as i64 + 1), a.clone()])?;
        }
        m += 1;
    }
    let size: usize = m + j + 1;
    let named = |name: &str| -> Vec<Basic> { (0..=j).map(|i| dummy(&format!("{}{}", name, i))).collect() };
    let us: Vec<Basic> = named("u");
    let vs: Vec<Basic> = if trigonometric { named("v") } else { Vec::new() };
    let mut a: Vec<Basic> = vec![Basic::zero(); m];
    a.extend(us.iter().cloned());
    let mut b: Vec<Basic> = vec![Basic::zero(); m];
    b.extend(vs.iter().cloned());
    b.resize(size, Basic::zero());
    let scaled =
        |c: &Basic, p: &[Basic]| -> PolyResult<Vec<Basic>> { p.iter().map(|e| mul(&[c.clone(), e.clone()])).collect() };
    let summed = |p: &[Basic], q: &[Basic]| -> PolyResult<Vec<Basic>> {
        p.iter().zip(q).map(|(e, g)| add(&[e.clone(), g.clone()])).collect()
    };
    let mut total_a: Vec<Basic> = scaled(&p[0], &a)?;
    let mut total_b: Vec<Basic> = scaled(&p[0], &b)?;
    let mut current: (Vec<Basic>, Vec<Basic>) = (a.clone(), b.clone());
    for p_i in &p[1..] {
        current = shifted_derivative(&current.0, &current.1, s, w)?;
        total_a = summed(&total_a, &scaled(p_i, &current.0)?)?;
        total_b = summed(&total_b, &scaled(p_i, &current.1)?)?;
    }
    let mut equations: Vec<Basic> = Vec::new();
    for d in 0..size {
        let target = |wanted: bool| {
            if d == j && wanted {
                Basic::one()
            } else {
                Basic::zero()
            }
        };
        equations.push(expand(&sub(&total_a[d], &target(!term.is_sin))?)?);
        if trigonometric {
            equations.push(expand(&sub(&total_b[d], &target(term.is_sin))?)?);
        }
    }
    let unknowns: Vec<Basic> = us.iter().chain(&vs).cloned().collect();
    // (sympy/sympy#32046 DH11: the coefficient GoldenRatio**2 - GoldenRatio - 1 of u0, which is zero, made the
    // system of y'' - y' - y = exp(GoldenRatio*x) inconsistent and the particular solution zoo*exp(GoldenRatio*x))
    let equations: Vec<Basic> = equations
        .iter()
        .map(|e| without_hidden_zeros(e, &unknowns))
        .collect::<PolyResult<_>>()?;
    let (generic, back) = placeholders(&equations, &unknowns)?;
    let solution: Option<Vec<Basic>> = match crate::solvers::linsolve::solve_linear_unique(&generic, &unknowns) {
        Ok(found) => found,
        Err(e) if failure(&e) => None,
        Err(e) => return Err(e),
    };
    let Some(solution) = solution else {
        return Ok(None);
    };
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for (u, v) in unknowns.iter().zip(&solution) {
        let value: Basic = normal(&replaced(v, &back)?)?;
        if value
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
        {
            return Ok(None);
        }
        values.push((u.clone(), value));
    }
    let t: Basic = if euler { log(x)? } else { x.clone() };
    let polynomial = |q: &[Basic]| -> R {
        let mut parts: Vec<Basic> = Vec::new();
        for (i, a) in q.iter().enumerate() {
            let coefficient: Basic = normal(&mul(&[term.c.clone(), replaced(a, &values)?])?)?;
            parts.push(if i > 0 {
                mul(&[coefficient, pow(&t, &int(i as i64))?])?
            } else {
                coefficient
            });
        }
        sum(&parts)
    };
    let mut shape: Basic = polynomial(&a)?;
    if trigonometric {
        let angle: Basic = add(&[mul(&[w.clone(), t.clone()])?, term.phi.clone()])?;
        shape = add(&[mul(&[shape, cos(&angle)?])?, mul(&[polynomial(&b)?, sin(&angle)?])?])?;
    }
    let growth: Basic = if euler {
        pow(x, s)?
    } else {
        exp(&mul(&[s.clone(), x.clone()])?)?
    };
    Ok(Some(mul(&[growth, shape])?))
}

/// Whether the numbers of `e` are rational: no `sqrt(6)`, `pi`, `I`
/// (`_rational_numbers`).
fn rational_numbers(e: &Basic) -> bool {
    e.preorder().iter().all(|node| {
        if node.is_pow() {
            return !node.free_symbols().is_empty();
        }
        node.is_rational_class()
            || !(node.args().is_empty() && is_expr(node) && crate::core::assumptions::is_number(node))
    })
}

/// The `equations` with the numbers which are not rational (`sqrt(6)`, `I`,
/// `pi`) and the functions of the parameters (`sqrt(a)`) replaced by symbols,
/// the same in every equation, so that their coefficients are rational
/// functions; and the replacements back (`_placeholders`).
pub(crate) fn placeholders(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<(Vec<Basic>, Vec<(Basic, Basic)>)> {
    fn walk(node: &Basic, unknowns: &[Basic], back: &mut Vec<(Basic, Basic)>) -> R {
        if node.is_symbol() || node.is_rational_class() {
            return Ok(node.clone());
        }
        if node.is_add() || node.is_mul() {
            let mut args: Vec<Basic> = Vec::new();
            for a in node.args() {
                args.push(walk(a, unknowns, back)?);
            }
            return if node.is_add() { sum(&args) } else { mul(&args) };
        }
        if node.is_pow() && crate::core::expr::is_integer_class(&node.args()[1]) {
            return pow(&walk(&node.args()[0], unknowns, back)?, &node.args()[1]);
        }
        if symbols_of(node).iter().any(|s| unknowns.contains(s)) {
            return Ok(node.clone());
        }
        if let Some((d, _)) = back.iter().find(|(_, known)| known == node) {
            return Ok(d.clone());
        }
        let d: Basic = dummy(&format!("g{}", back.len()));
        back.push((d.clone(), node.clone()));
        Ok(d)
    }
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    let mut result: Vec<Basic> = Vec::new();
    for e in equations {
        result.push(walk(e, unknowns, &mut back)?);
    }
    Ok((result, back))
}

/// The indicial polynomial `sum c_i m (m - 1) ... (m - i + 1)` of Euler's
/// equation.
fn indicial_polynomial(scaled: &[Basic], m: &Basic) -> R {
    let mut indicial: Basic = Basic::zero();
    for (i, c) in scaled.iter().enumerate() {
        let mut falling: Basic = Basic::one();
        for j in 0..i {
            falling = mul(&[falling, sub(m, &int(j as i64))?])?;
        }
        indicial = add(&[indicial, mul(&[c.clone(), falling])?])?;
    }
    Ok(indicial)
}

/// A particular solution of `sum p_i y^(i) = b` (`p_n = 1`) by undetermined
/// coefficients, for constant coefficients and for Euler's equations (through
/// the indicial polynomial); `None` otherwise (`_parametric_particular`).
fn parametric_particular(p: &[Basic], b: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let n: usize = p.len() - 1;
    if p.iter().all(|c| !c.has(x)) {
        return undetermined_coefficients(p, b, x, false);
    }
    let scaled: Vec<Basic> = p
        .iter()
        .enumerate()
        .map(|(i, c)| normal(&mul(&[c.clone(), pow(x, &int((n - i) as i64))?])?))
        .collect::<PolyResult<_>>()?;
    if scaled.iter().any(|c| c.has(x)) {
        return Ok(None);
    }
    let m: Basic = dummy("m");
    let terms: BTreeMap<i64, Basic> = match poly_coefficients(&expand(&indicial_polynomial(&scaled, &m)?)?, &m) {
        Ok(terms) => terms,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if terms.keys().next_back().copied().unwrap_or(0) != n as i64 {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = (0..=n as i64)
        .map(|i| terms.get(&i).cloned().unwrap_or_else(Basic::zero))
        .collect();
    let forcing: Basic = normal(&mul(&[b.clone(), pow(x, &int(n as i64))?])?)?;
    undetermined_coefficients(&coefficients, &forcing, x, true)
}

/// A particular solution of `sum p_i y^(i) = b` with constant coefficients
/// `p_i` and a right-hand side which is a sum of terms `x**j exp(s x) cos(w x
/// + phi)`, `x**j exp(s x) sin(w x + phi)` (SymPy's
/// `nth_linear_constant_coeff_undetermined_coefficients`, written with the
/// exponential shift: linear algebra over the field of the parameters, no
/// quadrature); `None` for another right-hand side or coefficients outside
/// that field. With `euler`, `p` are the coefficients of the indicial
/// polynomial of an Euler equation and the terms `x**s log(x)**j cos(w log(x)
/// + phi)`, ... of `b` are those of the right-hand side `x**n b/a_n`
/// (`_undetermined_coefficients`).
fn undetermined_coefficients(p: &[Basic], b: &Basic, x: &Basic, euler: bool) -> PolyResult<Option<Basic>> {
    let mut terms: Vec<ForcingTerm> = Vec::new();
    for summand in terms_of(&expand(b)?) {
        // (the common factors of a denominator taken out: -3/(4*k*sqrt(x) + 2*sqrt(x)) is -3/((4*k +
        // 2)*sqrt(x)))
        let factored: Basic = crate::core::exprtools::factor_terms(&summand, false, false, false, true)?;
        let Some(found) = forcing_term(&factored, x, euler)? else {
            return Ok(None);
        };
        terms.push(found);
    }
    let mut parts: Vec<Basic> = Vec::new();
    for term in &terms {
        let Some(part) = undetermined_term(p, term, x, euler)? else {
            return Ok(None);
        };
        parts.push(part);
    }
    Ok(Some(sum(&parts)?))
}

/// A particular solution in a short form (`_tidy`).
fn tidy(e: &Basic) -> R {
    let options = crate::simplify::simplify::Options::default();
    Ok(attempt(|| crate::simplify::simplify::simplify(e, &options))?.unwrap_or_else(|| e.clone()))
}

// ---------------------------------------------------------------------------
// first order equations

/// The `y` with `g(y) = value` by elementary inversions (`_invert`).
pub(crate) fn invert(g: &Basic, y: &Basic, value: &Basic) -> PolyResult<Vec<Basic>> {
    if g == y {
        return Ok(vec![value.clone()]);
    }
    if !g.has(y) {
        return Ok(Vec::new());
    }
    if g.is_add() {
        let (independent, dependent) = crate::core::expr::as_independent(g, y, true)?;
        if independent != Basic::zero() {
            return invert(&dependent, y, &sub(value, &independent)?);
        }
    } else if g.is_mul() {
        let (independent, dependent) = crate::core::expr::as_independent(g, y, false)?;
        if independent != Basic::one() {
            return invert(&dependent, y, &div(value, &independent)?);
        }
    } else if g.is_pow() {
        let (base, exponent) = (&g.args()[0], &g.args()[1]);
        if !exponent.has(y) {
            if *exponent == int(2) {
                let mut found: Vec<Basic> = invert(base, y, &sqrt(value)?)?;
                found.extend(invert(base, y, &neg(&sqrt(value)?)?)?);
                return Ok(found);
            }
            let root: Basic = pow(value, &pow(exponent, &int(-1))?)?;
            let even: bool =
                crate::core::expr::is_integer_class(exponent) && is(exponent, Predicate::even) == Some(true);
            let mut found: Vec<Basic> = invert(base, y, &root)?;
            if even {
                // both real branches of an even power (y**(-2) = v gave y = 1/sqrt(v) alone, the general
                // solution of y' = y**3 without its branch y = -1/sqrt(v))
                found.extend(invert(base, y, &neg(&root)?)?);
            }
            return Ok(found);
        }
        if !base.has(y) {
            return invert(exponent, y, &div(&log(value)?, &log(base)?)?);
        }
    } else if g.is_function(Function::Exp) {
        let argument: &Basic = &g.args()[0];
        if crate::core::printing::could_extract_minus_sign(argument) {
            // SymPy's form: exp(-y) = v gives y = log(1/v)
            return invert(&neg(argument)?, y, &log(&normal(&pow(value, &int(-1))?)?)?);
        }
        return invert(argument, y, &log(value)?);
    } else if g.is_function(Function::Log) {
        return invert(&g.args()[0], y, &exp(value)?);
    } else if g.is_function(Function::Asinh) {
        return invert(&g.args()[0], y, &crate::functions::elementary::hyperbolic::sinh(value)?);
    }
    // a polynomial of degree two in y
    let terms: BTreeMap<i64, Basic> = match poly_coefficients(&sub(g, value)?, y) {
        Ok(t) => t,
        Err(PolyError::Value(_)) => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    if terms.keys().next_back() == Some(&2) && terms.keys().next().is_some_and(|k| *k >= 0) {
        let get = |k: i64| terms.get(&k).cloned().unwrap_or_else(Basic::zero);
        let (a, b, c) = (get(2), get(1), get(0));
        let d: Basic = sqrt(&sub(&pow(&b, &int(2))?, &mul(&[int(4), a.clone(), c])?)?)?;
        let two_a: Basic = mul(&[int(2), a])?;
        return Ok(vec![
            normal(&div(&add(&[neg(&b)?, d.clone()])?, &two_a)?)?,
            normal(&div(&sub(&neg(&b)?, &d)?, &two_a)?)?,
        ]);
    }
    Ok(Vec::new())
}

/// `lhs(u) = rhs` solved for `u = f` when inverted, else the implicit
/// relation in `f` (`_implicit_or_explicit`).
fn implicit_or_explicit(lhs: &Basic, rhs: &Basic, u: &Basic, f: &Basic) -> PolyResult<Vec<Basic>> {
    let values: Vec<Basic> = invert(lhs, u, rhs)?;
    let rule: Vec<(Basic, Basic)> = vec![(u.clone(), f.clone())];
    if !values.is_empty() {
        return values.iter().map(|v| Ok(eq(f, &replaced(v, &rule)?))).collect();
    }
    Ok(vec![eq(&replaced(lhs, &rule)?, &replaced(rhs, &rule)?)])
}

/// `(g(x), h(u))` with `R = g h`, `None` when `R` does not separate
/// (`_separated`).
fn separated(r: &Basic, x: &Basic, u: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if !r.has(u) {
        return Ok(Some((r.clone(), Basic::one())));
    }
    let mut candidates: Vec<Basic> = vec![r.clone()];
    match crate::polys::polytools::factor(r, &[], false, true) {
        Ok(f) => candidates.push(f),
        Err(e) if failure(&e) => {}
        Err(e) => return Err(e),
    }
    for candidate in candidates {
        let mut g_parts: Vec<Basic> = Vec::new();
        let mut h_parts: Vec<Basic> = Vec::new();
        let mut separates: bool = true;
        for factor in factors_of(&candidate) {
            if !factor.has(u) {
                g_parts.push(factor);
            } else if !factor.has(x) {
                h_parts.push(factor);
            } else {
                separates = false;
                break;
            }
        }
        if separates {
            let g: Basic = if g_parts.is_empty() {
                Basic::one()
            } else {
                mul(&g_parts)?
            };
            let h: Basic = if h_parts.is_empty() {
                Basic::one()
            } else {
                mul(&h_parts)?
            };
            return Ok(Some((g, h)));
        }
    }
    Ok(None)
}

type Method = fn(&Basic, &Basic, &Basic, &Basic, &Basic) -> PolyResult<Option<Vec<Basic>>>;

fn separable(r: &Basic, x: &Basic, u: &Basic, f: &Basic, c: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some((g, h)) = separated(r, x, u)? else {
        return Ok(None);
    };
    let left: Option<Basic> = closed_integral(&normal(&pow(&h, &int(-1))?)?, u)?;
    let right: Option<Basic> = closed_integral(&g, x)?;
    let (Some(left), Some(right)) = (left, right) else {
        return Ok(None);
    };
    Ok(Some(implicit_or_explicit(&left, &add(&[right, c.clone()])?, u, f)?))
}

/// `y' = P y + Q y**n` (`_bernoulli`).
fn bernoulli(r: &Basic, x: &Basic, u: &Basic, f: &Basic, c: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut p: Basic = Basic::zero();
    let mut q: Basic = Basic::zero();
    let mut n: Option<Basic> = None;
    for term in terms_of(&expand(r)?) {
        let (coefficient, rest) = crate::core::expr::as_independent(&term, u, false)?;
        if rest == *u {
            p = add(&[p, coefficient])?;
            continue;
        }
        if rest == Basic::one() {
            return Ok(None);
        }
        if rest.is_pow() && rest.args()[0] == *u && !rest.args()[1].has(x) && !rest.args()[1].has(u) {
            let exponent: Basic = rest.args()[1].clone();
            let same: bool = match &n {
                None => true,
                Some(m) => expand(&sub(m, &exponent)?)? == Basic::zero(),
            };
            if same {
                n = Some(exponent);
                q = add(&[q, coefficient])?;
                continue;
            }
        }
        return Ok(None);
    }
    let Some(n) = n else {
        return Ok(None);
    };
    if q == Basic::zero() || n == Basic::one() || n == Basic::zero() {
        return Ok(None);
    }
    let k: Basic = sub(&int(1), &n)?;
    let Some(integrating) = closed_integral(&neg(&mul(&[k.clone(), p])?)?, x)? else {
        return Ok(None);
    };
    let mu: Basic = simplified_exp(&integrating)?;
    let Some(quadrature) = closed_integral(&normal(&mul(&[k.clone(), q, mu.clone()])?)?, x)? else {
        return Ok(None);
    };
    let v: Basic = div(&add(&[quadrature, c.clone()])?, &mu)?;
    // every real branch of y**k = v (y' = y**3/x + 2*k*x*y gave y = 1/sqrt(v) alone, without y = -1/sqrt(v)
    // and its cases)
    let branches: Vec<Basic> = if crate::core::expr::is_integer_class(&k) {
        invert(&pow(u, &k)?, u, &v)?
    } else {
        Vec::new()
    };
    if branches.is_empty() {
        return Ok(Some(vec![eq(f, &pow(&v, &pow(&k, &int(-1))?)?)]));
    }
    Ok(Some(branches.iter().map(|w| eq(f, w)).collect()))
}

/// An integrating factor of `M + N y' = 0` which depends on `x` alone (when
/// `(M_y - N_x)/N` is free of `y`) or on `y` alone (when `(N_x - M_y)/M` is free
/// of `x`), as SymPy's `1st_exact` finds them; `None` otherwise
/// (`_integrating_factor`).
fn integrating_factor(m: &Basic, n: &Basic, difference: &Basic, x: &Basic, u: &Basic) -> PolyResult<Option<Basic>> {
    let in_x: Basic = normal(&div(difference, n)?)?;
    if !in_x.has(u) {
        return closed_integral(&in_x, x)?.as_ref().map(simplified_exp).transpose();
    }
    let in_y: Basic = normal(&div(&neg(difference)?, m)?)?;
    if !in_y.has(x) {
        return closed_integral(&in_y, u)?.as_ref().map(simplified_exp).transpose();
    }
    Ok(None)
}

/// `M + N y' = 0` with `M_y = N_x`: the potential `F` with `F_x = M`, `F_y = N`
/// is constant. An equation which is not exact is made exact by an integrating
/// factor of `x` or of `y` alone ([`integrating_factor`]) (`_exact`).
fn exact(m: &Basic, n: &Basic, x: &Basic, u: &Basic, f: &Basic, c: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut m: Basic = m.clone();
    let mut n: Basic = n.clone();
    let difference: Basic = normal(&sub(&diff(&m, u, 1)?, &diff(&n, x, 1)?)?)?;
    if difference != Basic::zero() {
        // (sympy/sympy#32046 DF1: cos(y)*y' + sin(y)/x + sin(x) = 0, exact once multiplied by x, was not solved,
        // and solve_ode spent 384 seconds in the symmetry method to find nothing)
        let Some(mu) = integrating_factor(&m, &n, &difference, x, u)? else {
            return Ok(None);
        };
        m = normal(&mul(&[m, mu.clone()])?)?;
        n = normal(&mul(&[n, mu])?)?;
        if normal(&sub(&diff(&m, u, 1)?, &diff(&n, x, 1)?)?)? != Basic::zero() {
            return Ok(None);
        }
    }
    let Some(first) = closed_integral(&m, x)? else {
        return Ok(None);
    };
    let rest: Basic = normal(&sub(&n, &diff(&first, u, 1)?)?)?;
    if rest.has(x) {
        return Ok(None);
    }
    let second: Option<Basic> = if rest != Basic::zero() {
        closed_integral(&rest, u)?
    } else {
        Some(Basic::zero())
    };
    let Some(second) = second else {
        return Ok(None);
    };
    Ok(Some(implicit_or_explicit(&add(&[first, second])?, c, u, f)?))
}

/// `R(x, x w) = R(1, w)` (`_homogeneous`).
fn homogeneous(r: &Basic, x: &Basic, u: &Basic, f: &Basic, c: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let w: Basic = dummy("w");
    let mut scaled: Basic = normal(&replaced(r, &[(u.clone(), mul(&[x.clone(), w.clone()])?)])?)?;
    let mut side: Option<Basic> = None;
    if scaled.has(x) {
        // sqrt(x**2 + y**2) is x*sqrt(1 + w**2) for x > 0 and its opposite for x < 0: the sign of x is a constant s
        // on either side, sqrt(x**2)/x (sympy/sympy#31017, C7)
        let positive: Basic = crate::core::symbol::Dummy::new("X", &[(Predicate::positive, true)]).0;
        let s: Basic = dummy("s");
        let at = |value: &Basic| -> R {
            normal(&replaced(
                r,
                &[
                    (x.clone(), value.clone()),
                    (u.clone(), mul(&[value.clone(), w.clone()])?),
                ],
            )?)
        };
        let (right, left) = (at(&positive)?, at(&neg(&positive)?)?);
        if right.has(&positive) || left.has(&positive) {
            return Ok(None);
        }
        scaled = add(&[
            div(&add(&[right.clone(), left.clone()])?, &int(2))?,
            div(&mul(&[s.clone(), sub(&right, &left)?])?, &int(2))?,
        ])?;
        side = Some(s);
    }
    let denominator: Basic = normal(&sub(&scaled, &w)?)?;
    if denominator == Basic::zero() {
        return Ok(None);
    }
    let Some(mut left) = closed_integral(&normal(&pow(&denominator, &int(-1))?)?, &w)? else {
        return Ok(None);
    };
    if let Some(side) = side {
        // log(s*x) = log(|x|): the I*pi of log(x) at x < 0 is no constant once multiplied by the sign s in the
        // inversion (y = x*sinh((C1 + log(x))*sqrt(x**2)/x) did not solve x*y' = y + sqrt(x**2 + y**2) at x < 0)
        let logarithm: Basic = log(&mul(&[side.clone(), x.clone()])?)?;
        let values: Vec<Basic> = invert(&left, &w, &add(&[c.clone(), logarithm])?)?;
        let sign: (Basic, Basic) = (side, div(&sqrt(&pow(x, &int(2))?)?, x)?);
        if !values.is_empty() {
            let found: Vec<Basic> = values
                .iter()
                .map(|v| Ok(eq(f, &mul(&[x.clone(), replaced(v, std::slice::from_ref(&sign))?])?)))
                .collect::<PolyResult<_>>()?;
            return Ok(Some(found));
        }
        left = replaced(&left, &[sign])?;
    }
    let relation: Basic = sub(&replaced(&left, &[(w, div(u, x)?)])?, &log(x)?)?;
    Ok(Some(implicit_or_explicit(&relation, c, u, f)?))
}

fn soft<T>(found: PolyResult<Option<T>>) -> PolyResult<Option<T>> {
    match found {
        Err(e) if failure(&e) => Ok(None),
        other => other,
    }
}

/// Whether `value` is a power with an exponent which is not an integer (one
/// branch of a root) (`_one_branch`).
fn one_branch(value: &Basic) -> bool {
    value.is_pow() && !crate::core::expr::is_integer_class(&value.args()[1])
}

fn first_order(e: &Basic, f: &Basic, taken: &BTreeSet<Basic>) -> PolyResult<Option<Vec<Basic>>> {
    let x: Basic = variable(f)?;
    let (u, p) = (dummy("y"), dummy("p"));
    let derivative: Basic = crate::core::function::derivative_node(f, &[(x.clone(), 1)]);
    let replaced_e: Basic = replaced(&replaced(e, &[(derivative, p.clone())])?, &[(f.clone(), u.clone())])?;
    if replaced_e.has(f)
        || replaced_e
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::Derivative))
    {
        return Ok(None);
    }
    let terms: BTreeMap<i64, Basic> = match poly_coefficients(&replaced_e, &p) {
        Ok(t) => t,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    if terms.keys().any(|k| *k != 0 && *k != 1) || !terms.contains_key(&1) {
        return Ok(None);
    }
    let (n, m) = (terms[&1].clone(), terms.get(&0).cloned().unwrap_or_else(Basic::zero));
    let c: Basic = constants(taken, 1).remove(0);
    let r: Basic = normal(&neg(&div(&m, &n)?)?)?;
    let methods: [(Method, bool); 2] = [(separable, false), (bernoulli, true)];
    let mut fallback: Option<Vec<Basic>> = None;
    for (method, last) in methods {
        let Some(found) = soft(method(&r, &x, &u, f, &c))? else {
            continue;
        };
        let complete: bool = found.iter().all(|s| s.args()[0] == *f && !one_branch(&s.args()[1]));
        if complete || (fallback.is_none() && last) {
            return Ok(Some(found));
        }
        // an implicit separable solution (or one branch of a root): Bernoulli's explicit one first (log(y +
        // k)/(2*k) - log(y)/(2*k) = C1 + x for y' = -2*k*y - 2*y**2 was undefined at k = 0, and the cases of
        // the isolated values of the parameters are made of explicit solutions only), unless it is one branch
        // of a root (y = 1/sqrt(v) of y' = 2*k*y - y**3, whose relation has y = -1/sqrt(v) too)
        if fallback.is_none() {
            fallback = Some(found);
        }
    }
    if fallback.is_some() {
        return Ok(fallback);
    }
    if let Some(found) = soft(exact(&m, &n, &x, &u, f, &c))? {
        return Ok(Some(found));
    }
    soft(homogeneous(&r, &x, &u, f, &c))
}

// ---------------------------------------------------------------------------
// the dispatcher

/// The factors of `e` with `f` in them and their exponents (a negative one for a
/// factor of the denominator), when `e` is a product of several (SymPy's hint
/// `factorable`) (`_factors`).
fn factors(e: &Basic, f: &Basic) -> PolyResult<Vec<(Basic, crate::numbers::Int)>> {
    let x: Basic = variable(f)?;
    let n: u64 = order(e, f)?;
    let jets: Vec<Basic> = (0..=n).map(|i| dummy(&format!("y{}", i))).collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for i in (1..=n).rev() {
        rule.push((
            crate::core::function::derivative_node(f, &[(x.clone(), i)]),
            jets[i as usize].clone(),
        ));
    }
    rule.push((f.clone(), jets[0].clone()));
    let replaced_e: Basic = replaced(e, &rule)?;
    let factored: Basic = match crate::polys::polytools::factor(&replaced_e, &[], false, true) {
        Ok(fac) => fac,
        Err(err) if failure(&err) => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    if !factored.is_mul() {
        return Ok(Vec::new());
    }
    let back: Vec<(Basic, Basic)> = (0..=n)
        .map(|i| Ok((jets[i as usize].clone(), diff(f, &x, i)?)))
        .collect::<PolyResult<_>>()?;
    let mut found: Vec<(Basic, crate::numbers::Int)> = Vec::new();
    for g in factored.args() {
        if !jets.iter().any(|j| g.has(j)) {
            continue;
        }
        let exponent: Option<crate::numbers::Int> = if g.is_pow() && crate::core::expr::is_integer_class(&g.args()[1]) {
            g.args()[1].as_rational().map(crate::numbers::numer)
        } else {
            None
        };
        found.push(match exponent {
            Some(k) => (replaced(&g.args()[0], &back)?, k),
            None => (replaced(g, &back)?, crate::numbers::int(1)),
        });
    }
    Ok(if found.len() > 1 { found } else { Vec::new() })
}

/// Whether `g` has no zeros: an exponential, a power of a positive number
/// (`_never_zero`).
fn never_zero(g: &Basic) -> bool {
    if g.is_function(Function::Exp) {
        return true;
    }
    g.is_pow()
        && !g.args()[1].free_symbols().iter().any(|s| g.args()[0].has(s))
        && is(&g.args()[0], Predicate::positive) == Some(true)
}

/// The functions `y = z(x)` at which the factor `g(x, y)` (no derivative in it)
/// vanishes, when it is a polynomial in `y` whose roots are all found, empty when
/// it has no zeros; `None` otherwise (`_algebraic_zeros`).
fn algebraic_zeros(g: &Basic, f: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if never_zero(g) {
        return Ok(Some(Vec::new()));
    }
    let u: Basic = dummy("u");
    let numerator: Basic = crate::core::expr::as_numer_denom(&normal(&replaced(g, &[(f.clone(), u.clone())])?)?)?.0;
    let terms: BTreeMap<i64, Basic> = match poly_coefficients(&numerator, &u) {
        Ok(terms) => terms,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let degree: i64 = terms.keys().next_back().copied().unwrap_or(0);
    if degree == 0 {
        return Ok(Some(Vec::new()));
    }
    if degree == 1 {
        let constant: Basic = terms.get(&0).cloned().unwrap_or_else(Basic::zero);
        return Ok(Some(vec![normal(&div(&neg(&constant)?, &terms[&1])?)?]));
    }
    let found = match crate::polys::polyroots::generic_roots(&numerator, std::slice::from_ref(&u), true, true) {
        Ok(found) => found,
        Err(e) if failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if found.iter().map(|(_, k)| *k as i64).sum::<i64>() != degree {
        return Ok(None);
    }
    Ok(Some(found.iter().map(|(r, _)| r.clone()).filter(is_expr).collect()))
}

/// Whether the equation `e = 0` holds for `y = z(x)`: its left-hand side, with
/// `y` and its derivatives replaced, is exactly zero (no pole of another factor
/// there) (`_vanishes_at`).
fn vanishes_at(e: &Basic, f: &Basic, z: &Basic) -> PolyResult<bool> {
    let x: Basic = variable(f)?;
    let mut rule: Vec<(Basic, Basic)> = vec![(f.clone(), z.clone())];
    for i in 1..=order(e, f)? {
        rule.push((
            crate::core::function::derivative_node(f, &[(x.clone(), i)]),
            diff(z, &x, i)?,
        ));
    }
    let value: Basic = match replaced(e, &rule) {
        Ok(value) => value,
        Err(err) if failure(&err) => return Ok(false),
        Err(err) => return Err(err),
    };
    if value
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
    {
        return Ok(false);
    }
    Ok(value == Basic::zero() || normal(&value)? == Basic::zero())
}

/// The solutions of a product: the general solutions of each factor of the
/// numerator with a derivative, and the zeros `y = z(x)` of the algebraic factors
/// of the numerator at which the whole equation vanishes (not the poles of
/// another factor); `None` when a factor with a derivative is not solved
/// (sympy/sympy#32046 DF8: the solutions of the other factors alone are not the
/// general solution), or when there are none. The zeros of a factor which is no
/// polynomial in `y` (`sin(y)`) are not looked for: such a factor is left out, as
/// the first order hints divide by it (`_factorable`).
fn factorable(e: &Basic, factors: &[(Basic, crate::numbers::Int)], f: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut solutions: Vec<Basic> = Vec::new();
    for (g, k) in factors {
        if *k < crate::numbers::Int::ZERO {
            continue;
        }
        if order(g, f)? > 0 {
            let found: Vec<Basic> = dsolve(g, f)?;
            if found.is_empty() {
                return Ok(None);
            }
            for s in found {
                if !solutions.contains(&s) {
                    solutions.push(s);
                }
            }
            continue;
        }
        let Some(zeros) = algebraic_zeros(g, f)? else {
            // (sin(y)*(y' - 1): the constant solutions k*pi are not found)
            continue;
        };
        // (sympy/sympy#32046 DF5, DF13: the zero y = -x of the factor y + x of (y**2 - x**2)*y'/(y - x)**2 and (x
        // + y)*y' was missing; y = x, a pole of the first equation, is no solution)
        for z in &zeros {
            let candidate: Basic = eq(f, z);
            if !solutions.contains(&candidate) && vanishes_at(e, f, z)? {
                solutions.push(candidate);
            }
        }
    }
    Ok(if solutions.is_empty() { None } else { Some(solutions) })
}

/// `e` with its numbers which are not integers written as floats of `digits`
/// digits, inside the functions as well (`evalf` leaves the arguments of
/// `exp(x*(-1/2 + sqrt(5)/2))`); the integer exponents stay (`_floated`).
fn floated(e: &Basic, digits: usize) -> R {
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    if crate::core::assumptions::is_number(e) {
        return crate::core::evalf::evalf(e, digits, &[]);
    }
    let args: Vec<Basic> = if e.is_pow() && crate::core::expr::is_integer_class(&e.args()[1]) {
        vec![floated(&e.args()[0], digits)?, e.args()[1].clone()]
    } else {
        e.args()
            .iter()
            .map(|a| if is_expr(a) { floated(a, digits) } else { Ok(a.clone()) })
            .collect::<PolyResult<_>>()?
    };
    let value: Basic = crate::core::function::rebuild_evaluated(e, args)?;
    if !is_expr(&value) {
        return Err(PolyError::Type(format!("{} is not an expression", value)));
    }
    Ok(value)
}

/// The solution with its numbers written as floats of `digits` digits (`f`
/// stays) (`_with_floats`).
fn with_floats(solution: &Basic, f: &Basic, digits: usize) -> R {
    let (lhs, rhs) = (&solution.args()[0], &solution.args()[1]);
    let left: Basic = if lhs == f { lhs.clone() } else { floated(lhs, digits)? };
    Ok(eq(&left, &floated(rhs, digits)?))
}

/// The right hand side of the explicit general solution of [`dsolve`] and
/// its constants, `None` when it does not give one explicit solution
/// (`explicit_solution`).
pub fn explicit_solution(equation: &Basic, f: &Basic) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let found: Vec<Basic> = dsolve(equation, f)?;
    if found.len() != 1 || found[0].args()[0] != *f {
        return Ok(None);
    }
    let rhs: Basic = found[0].args()[1].clone();
    if !is_expr(&rhs) {
        return Ok(None);
    }
    let taken: BTreeSet<String> = symbols_of(&as_zero(equation)?).iter().map(|s| s.to_string()).collect();
    let mut cs: Vec<(usize, Basic)> = Vec::new();
    for s in symbols_of(&rhs) {
        let name: String = s.to_string();
        if taken.contains(&name) {
            continue;
        }
        if let Some(digits) = name.strip_prefix('C') {
            if !digits.is_empty() && digits.chars().all(|ch| ch.is_ascii_digit()) {
                cs.push((digits.parse().unwrap_or(0), s));
            }
        }
    }
    cs.sort_by_key(|(k, _)| *k);
    Ok(Some((rhs, cs.into_iter().map(|(_, s)| s).collect())))
}

/// Independent solutions of a homogeneous linear equation by the methods
/// which need no algorithm for rational coefficients (`solution_parts`).
pub fn solution_parts(equation: &Basic, f: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some((coefficients, b)) = linear_coefficients(equation, f)? else {
        return Ok(None);
    };
    if b != Basic::zero() {
        return Ok(None);
    }
    let Some(basis) = linear_basis(&coefficients, &variable(f)?, false)? else {
        return Ok(None);
    };
    let parts: Vec<Basic> = basis
        .into_iter()
        .filter(|b| !crate::solvers::linear_ode::has_integral(b))
        .collect();
    Ok(if parts.is_empty() { None } else { Some(parts) })
}

/// The general solution of an ordinary differential equation in `f` by the
/// classical methods, as a list of equations; `[]` when none applies
/// (`dsolve`).
///
/// A float is the rational number it stores, as in the recurrences, the matrices
/// and `solve`: the equation of these numbers is solved and the numbers of its
/// solutions are written back as floats of the largest precision of the input.
/// `0.1` is not `1/10`, and `y'' + 0.2*y' + 0.01*y` has two close exponentials,
/// not `exp(-x/10)` and `x*exp(-x/10)`; `nsimplify` the input for the decimal
/// fractions.
///
/// A product of factors is solved factor by factor only when every factor with a
/// derivative is solved (else `[]`: the solutions of some factors are no general
/// solution); a factor free of derivatives adds its zeros when it is a polynomial
/// in `f` whose roots are found and which make the whole equation vanish, not
/// where it has a pole. The zeros of other factors (`sin(f)`: `f = k*pi`) are not
/// given.
pub fn dsolve(equation: &Basic, f: &Basic) -> PolyResult<Vec<Basic>> {
    let _evaluating = crate::core::parameters::evaluating();
    let e: Basic = as_zero(equation)?;
    variable(f)?;
    let n: u64 = order(&e, f)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let floats: Vec<Basic> = e.atoms(Some(&|a: &Basic| a.is_float()));
    if let Some(digits) = floats
        .iter()
        .filter_map(Basic::float_precision)
        .map(crate::core::float::prec_to_dps)
        .max()
    {
        // (sympy/sympy#32046 DH5: with the coefficients 2.0 and 1.0 the characteristic roots were not found and y''
        // + 2.0*y' + 1.0*y gave a family without its solution exp(-x)) a float is the rational number it stores, as
        // in the recurrences, the matrices and solve: the equation of these numbers is solved, the numbers of the
        // solutions are written back as floats of the largest precision
        let rule: Vec<(Basic, Basic)> = floats
            .iter()
            .filter_map(|a| Some((a.clone(), Basic::from_rational(a.exact_value()?.clone()))))
            .collect();
        return dsolve(&replaced(&e, &rule)?, f)?
            .iter()
            .map(|s| with_floats(s, f, digits as usize))
            .collect();
    }
    let taken: BTreeSet<Basic> = symbols_of(&e);
    if let Some((coefficients, b)) = linear_coefficients(&e, f)? {
        return Ok(linear(&coefficients, &b, f, &taken)?.unwrap_or_default());
    }
    let found_factors = factors(&e, f)?;
    if !found_factors.is_empty() {
        if let Some(solutions) = factorable(&e, &found_factors, f)? {
            return Ok(solutions);
        }
    }
    if n == 1 {
        return Ok(first_order(&e, f, &taken)?.unwrap_or_default());
    }
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    fn e(text: &str) -> Basic {
        parse(text, true).expect("an expression")
    }

    /// The solutions of the equation in `x`, `y`, `p = y'`, `q = y''`.
    fn solved(text: &str) -> Vec<String> {
        let x: Basic = e("x");
        let y: Basic = std::sync::Arc::new(crate::core::basic::UndefinedFunction::new("y", None, &[]))
            .apply(vec![x.clone()])
            .expect("a function");
        let rule: Vec<(Basic, Basic)> = vec![
            (e("y"), y.clone()),
            (e("p"), diff(&y, &x, 1).expect("a derivative")),
            (e("q"), diff(&y, &x, 2).expect("a derivative")),
        ];
        let equation: Basic = replaced(&e(text), &rule).expect("an equation");
        dsolve(&equation, &y)
            .expect("no error")
            .iter()
            .map(|s| s.args()[1].to_string())
            .collect()
    }

    #[test]
    fn zeros_of_algebraic_factors() {
        // sympy/sympy#32046 DF5, DF13, DF8
        assert_eq!(solved("(x + y)*p"), ["-x", "C1"]);
        assert_eq!(solved("(y**2 - x**2)*p/(y - x)**2"), ["-x", "C1"]);
        assert!(solved("(p - y)*(p - sin(x*y) - cos(y))").is_empty());
    }

    #[test]
    fn hidden_zeros() {
        // sympy/sympy#32046 DH11
        let golden: Basic = Basic::golden_ratio();
        let square: Basic = pow(&golden, &int(2)).unwrap();
        assert!(hidden_zero(&add(&[square, neg(&golden).unwrap(), int(-1)]).unwrap()).unwrap());
        assert!(!hidden_zero(&golden).unwrap() && !hidden_zero(&int(0)).unwrap());
    }

    #[test]
    fn right_hand_sides_with_steps() {
        assert_eq!(
            solved("p + y - Heaviside(x - 1)"),
            ["C1*exp(-x) + (1 - exp(1 - x))*Heaviside(x - 1)"]
        );
        assert_eq!(solved("p - sign(x)"), ["C1 + Abs(x)"]);
    }

    #[test]
    fn floats_are_the_numbers_they_store() {
        let x: Basic = e("x");
        let value: Basic = floated(&e("exp(x*(-1/2 + sqrt(5)/2)) + x**2"), 15).unwrap();
        assert_eq!(value.to_string(), "x**2 + exp(0.618033988749895*x)");
        assert_eq!(floated(&x, 15).unwrap(), x);
    }
}
