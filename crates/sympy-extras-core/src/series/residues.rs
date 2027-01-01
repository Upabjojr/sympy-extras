//! Port of `sympy_extras/series/residues.py` (SymPy's `residue`): the
//! coefficient of `1/(x - x0)` in the Laurent series. Besides SymPy's
//! method:
//!
//! - the point at infinity: `Res_oo f = -Res_(w=0) f(1/w)/w**2` (Ahlfors,
//!   *Complex Analysis*, 5.1);
//! - poles at a symbolic point: `gamma(u)` and `polygamma(m, u)` whose
//!   argument is there a nonpositive integer with symbols are written by the
//!   reflection formulas (DLMF 5.5.3, 5.15.6); `beta`, the factorials,
//!   `binomial`, `harmonic` and `lowergamma` (in its first argument) with
//!   `gamma` and `polygamma` when their series fails;
//! - essential singularities: a sum of products `A(x) B(1/x)` with `A`
//!   meromorphic at 0 and `B` entire, by the convolution of the coefficients
//!   of both, given as formulas by the formal power series (Mitrinović,
//!   Kečkić, *The Cauchy Method of Residues*, ch. 1);
//! - a branch point has no residue: `NotImplementedError` (SymPy gave 0 for
//!   `sqrt(x)`).

// PORTED FROM SYMPY: sympy/series/residues.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.
// Changes: typed; the essential singularities of entire functions of 1/x,
// the point at infinity, the symbolic poles of gamma and polygamma and the
// refusal at branch points are not SymPy's.

use std::collections::{BTreeMap, HashMap};

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{factors_of, is, is_expr, is_integer_class, terms_of};
use crate::core::function::{expand_method, xreplace_evaluated};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::subs::subs;
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::inverse_rewrites::{call, i as imaginary, n as num, pi, X};

type R = PolyResult<Basic>;

/// The entire functions of the essential singularities (`_ENTIRE`).
const ENTIRE: [Function; 5] = [
    Function::Exp,
    Function::Sin,
    Function::Cos,
    Function::Sinh,
    Function::Cosh,
];

fn is_entire(e: &Basic) -> bool {
    ENTIRE.iter().any(|f| e.is_function(*f))
}

fn not_implemented<T>(message: String) -> PolyResult<T> {
    Err(PolyError::NotImplemented(message))
}

/// `isinstance(e, Integer)`: its value.
fn integer(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}

fn has_order(e: &Basic) -> bool {
    e.preorder().iter().any(crate::core::series::is_order)
}

fn coeff_mul(e: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    if e.is_mul() {
        let free: Vec<Basic> = e.args().iter().filter(|f| !f.has(x)).cloned().collect();
        let dep: Vec<Basic> = e.args().iter().filter(|f| f.has(x)).cloned().collect();
        return Ok((crate::core::mul::mul(&free)?, crate::core::mul::mul(&dep)?));
    }
    if e.has(x) {
        return Ok((Basic::one(), e.clone()));
    }
    Ok((e.clone(), Basic::one()))
}

/// The residue at 0 of a sum of products of integer powers of `x` and of
/// functions of `1/x` which are entire (exponentials, sines, ... of
/// polynomials in `1/x`), when one of these occurs: such a function is
/// analytic in `w = 1/x` for every `w` but 0, so that its Laurent series in
/// `x` at 0 is the one in `w` at 0, and the residue is the coefficient of
/// `w`; `None` for another expression (`_essential_residue`).
///
/// `x**2*exp(1/x)` had the residue 0 (in SymPy too), and has 1/6.
fn essential_residue(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !e.preorder().iter().any(is_entire) {
        return Ok(None);
    }
    let w: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
    let g: Basic = crate::core::subs::subs(e, x, &crate::core::power::pow(&w, &Basic::negative_one())?)?;
    let mut found: bool = false;
    let mut least: i64 = 0;
    for term in terms_of(&g) {
        let mut shift: i64 = 0;
        for factor in factors_of(&term) {
            if !factor.has(&w) {
                continue;
            }
            let (base, exponent): (Basic, Basic) = if factor.is_function(Function::Exp) {
                (factor.clone(), Basic::one())
            } else {
                crate::core::expr::as_base_exp(&factor)?
            };
            let power: Option<i64> = if exponent.is_integer_value() {
                exponent
                    .as_rational()
                    .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
            } else {
                None
            };
            let Some(power) = power else {
                return Ok(None);
            };
            if base == w {
                shift = match shift.checked_add(power) {
                    Some(total) => total,
                    None => return Ok(None),
                };
                continue;
            }
            if power < 0 || !is_entire(&base) {
                return Ok(None);
            }
            let polynomial: bool = crate::core::expr::polynomial_like(
                &base.args()[0],
                std::slice::from_ref(&w),
                crate::core::expr::PolynomialKind::Polynomial,
            ) == Some(true);
            if !polynomial {
                return Ok(None);
            }
            found = true;
        }
        least = least.min(shift);
    }
    if !found {
        return Ok(None);
    }
    // (the orders below w are lost by the powers of w in the denominators)
    let raised: Basic = crate::core::mul::mul(&[g, crate::core::power::pow(&w, &Basic::int(-least))?])?;
    let series: Basic = crate::core::series::series(
        &expand_method(&raised)?,
        Some(&w),
        &Basic::zero(),
        2 - least,
        "+",
        None,
        &Basic::zero(),
    )?;
    let expansion: Basic = expand_method(&crate::core::order::remove_o(&series)?)?;
    crate::core::expr::coeff(&expansion, &crate::core::power::pow(&w, &Basic::int(1 - least))?).map(Some)
}

/// The residue at 0 of `k*exp(c*x + d)*x**(-n)` for a positive integer `n` with
/// symbols, `k*exp(d)*c**(n - 1)/factorial(n - 1)`: the series has no term
/// `1/x` to be read (sympy/sympy#31275, V217) (`_residue_of_symbolic_order`).
fn residue_of_symbolic_order(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut order: Basic = Basic::zero();
    let mut exponent: Basic = Basic::zero();
    let mut k: Basic = Basic::one();
    for factor in factors_of(e) {
        if !factor.has(x) {
            k = mul(&[k, factor])?;
        } else if factor.is_function(Function::Exp) {
            exponent = add(&[exponent, factor.args()[0].clone()])?;
        } else if factor.is_pow() && factor.args()[0] == *x && !factor.args()[1].has(x) {
            order = sub(&order, &factor.args()[1])?;
        } else if factor == *x {
            order = sub(&order, &Basic::one())?;
        } else {
            return Ok(None);
        }
    }
    if order.free_symbols().is_empty()
        || is(&order, Predicate::integer) != Some(true)
        || is(&order, Predicate::positive) != Some(true)
    {
        return Ok(None);
    }
    let c: Basic = crate::core::function::derivative(&exponent, x)?;
    if c.has(x) {
        return Ok(None);
    }
    let d: Basic = crate::core::subs::subs(&exponent, x, &Basic::zero())?;
    let below: Basic = sub(&order, &Basic::one())?;
    let top: Basic = mul(&[
        k,
        crate::functions::elementary::exponential::exp(&d)?,
        crate::core::power::pow(&c, &below)?,
    ])?;
    div(&top, &crate::functions::combinatorial::factorials::factorial(&below)?).map(Some)
}

// ---------------------------------------------------------------- poles at a symbolic point

/// `e` with the `gamma(u)` and `polygamma(m, u)` whose argument is at `x =
/// 0` a nonpositive integer with symbols (`u = x - n`, `n` a nonnegative
/// integer) written by the reflection formulas, the period of the sine and
/// the cotangent taken out: `gamma(u) = (-1)**u0*pi/(sin(pi*(u -
/// u0))*gamma(1 - u))`, `psi_m(u) = (-1)**m*psi_m(1 - u) - pi*d^m/dv^m
/// cot(pi*v)` at `v = u - u0` (<https://dlmf.nist.gov/5.5.E3>,
/// <https://dlmf.nist.gov/5.15.E6>). The series of `gamma(x - n)` treated
/// `gamma(-n)` as a finite value, and the residue was 0. A symbolic integer
/// of unknown sign raises `NotImplementedError`; a symbol which is not known
/// to be an integer is a generic point (no pole) (`_reflected_poles`).
#[allow(clippy::mutable_key_type)]
fn reflected_poles(e: &Basic, x: &Basic) -> R {
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        n.is_function(Function::Gamma) || n.is_function(Function::PolyGamma)
    }));
    nodes.sort_by_cached_key(|n| n.to_string());
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in nodes {
        let polygamma: bool = node.is_function(Function::PolyGamma);
        let u: &Basic = node.args().last().expect("a function of an argument");
        if !u.has(x) || (polygamma && node.args()[0].has(x)) {
            continue;
        }
        let u0: Basic = subs(u, x, &Basic::zero())?;
        if u0.is_number_class() || u0.free_symbols().is_empty() || is(&u0, Predicate::integer) != Some(true) {
            continue;
        }
        match is(&u0, Predicate::nonpositive) {
            Some(false) => continue,
            None => return not_implemented(format!("whether {} is a pole of {} is not known", u0, node)),
            Some(true) => {}
        }
        let v: Basic = expand_method(&sub(u, &u0)?)?;
        let reflected: Basic = expand_method(&sub(&Basic::one(), u)?)?;
        let value: X = if !polygamma {
            let sign: X = num(-1).binary(X::of(&neg(&u0)?), pow);
            sign * pi() / (call(Function::Sin, pi() * X::of(&v)) * call(Function::Gamma, X::of(&reflected)))
        } else {
            let order: &Basic = &node.args()[0];
            let Some(m) = integer(order).filter(|m| *m >= 0) else {
                return not_implemented(format!("the poles of {}", node));
            };
            let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
            let mut cotangent: Basic = call(Function::Cot, pi() * X::of(&t)).0?;
            for _ in 0..m {
                crate::timeout::check()?;
                cotangent = crate::core::function::diff(&cotangent, &[(t.clone(), 1)])?;
            }
            let sign: X = num(if m % 2 == 0 { 1 } else { -1 });
            sign * X(crate::functions::special::gamma_functions::polygamma(order, &reflected))
                - pi() * X(subs(&cotangent, &t, &v))
        };
        rules.insert(node.clone(), value.0?);
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, &rules)
}

/// `e` with the functions whose series has no rule at their poles written
/// with `gamma` and `polygamma`: `beta`, the factorials and binomials,
/// `harmonic` (`polygamma(0, z + 1) + EulerGamma`) and `lowergamma(s, y)` of
/// a moving `s` (`gamma(s) - uppergamma(s, y)`, the second entire in `s`)
/// (`_with_gamma`).
#[allow(clippy::mutable_key_type)]
fn with_gamma(e: &Basic, x: &Basic) -> R {
    use crate::core::rewriting::{rewrite, RewriteHints};
    let moving = |e: &Basic, kind: Function| e.preorder().iter().any(|n| n.is_function(kind) && n.has(x));
    let mut out: Basic = e.clone();
    for kind in [
        Function::Beta,
        Function::Factorial,
        Function::Binomial,
        Function::RisingFactorial,
        Function::FallingFactorial,
    ] {
        if moving(&out, kind) {
            out = rewrite(&out, &[kind], "gamma", &RewriteHints::default())?;
        }
    }
    if moving(&out, Function::Harmonic) {
        out = rewrite(&out, &[Function::Harmonic], "polygamma", &RewriteHints::default())?;
    }
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in out.atoms(Some(&|n: &Basic| n.is_function(Function::LowerGamma))) {
        let (s, y) = (&node.args()[0], &node.args()[1]);
        if s.has(x) && !y.has(x) {
            use crate::functions::special::gamma_functions::{gamma, uppergamma};
            rules.insert(node.clone(), sub(&gamma(s)?, &uppergamma(s, y)?)?);
        }
    }
    if !rules.is_empty() {
        out = xreplace_evaluated(&out, &rules)?;
    }
    Ok(out)
}

// ---------------------------------------------------------------- the Laurent series

/// `NotImplementedError` when `e` has a branch point at 0: a power `b**q`
/// (`q` not an integer) or a logarithm `log(b)` of a `b` which vanishes at 0
/// is discontinuous across the curves where `b` is negative, which end at 0
/// (a jump by the factor `exp(2*pi*I*q)`, or by `2*pi*I`), unless `e` does
/// not change by these jumps (the nodes with the same `b` together):
/// `cosh(sqrt(x))` and `sin(sqrt(x))/x**(3/2)` are analytic, `sqrt(x**2)`
/// (`x` or `-x` by the half plane, which the series read as `x`) and
/// `sqrt(x)` are not (`_check_single_valued`).
#[allow(clippy::mutable_key_type)]
fn check_single_valued(e: &Basic, x: &Basic) -> PolyResult<()> {
    let mut groups: Vec<(Basic, HashMap<Basic, Basic>)> = Vec::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_pow() || n.is_function(Function::Log))) {
        if !node.has(x) {
            continue;
        }
        let base: &Basic = &node.args()[0];
        let jump: Basic = if node.is_pow() {
            let exponent: &Basic = &node.args()[1];
            if !base.has(x) || is(exponent, Predicate::integer) == Some(true) {
                continue;
            }
            if exponent.has(x) {
                return not_implemented(format!("{} at 0: the power of a moving exponent", node));
            }
            (call(Function::Exp, num(2) * pi() * imaginary() * X::of(exponent)) * X::of(&node)).0?
        } else {
            (X::of(&node) + num(2) * pi() * imaginary()).0?
        };
        if is(&subs(base, x, &Basic::zero())?, Predicate::zero) != Some(true) {
            continue;
        }
        match groups.iter_mut().find(|(b, _)| b == base) {
            Some((_, rules)) => {
                rules.insert(node.clone(), jump);
            }
            None => groups.push((base.clone(), HashMap::from([(node.clone(), jump)]))),
        }
    }
    for (base, rules) in &groups {
        let change: Basic = sub(&xreplace_evaluated(e, rules)?, e)?;
        if crate::core::function::expand_default(&change)? != Basic::zero() {
            return not_implemented(format!(
                "{} has a branch point at 0 (the cut of a power or logarithm of {}): no residue",
                e, base
            ));
        }
    }
    Ok(())
}

/// The coefficient of `1/x` in the Laurent series of `e` at 0, from the
/// core's series; `NotImplementedError` for an expansion which is not a
/// Laurent series (fractional powers, logarithms: no isolated singularity)
/// (`_laurent_residue`).
fn laurent_residue(e: &Basic, x: &Basic) -> R {
    check_single_valued(e, x)?;
    let mut s: Basic = e.clone();
    for n in [0i64, 1, 2, 4, 8, 16, 32] {
        s = crate::core::series::nseries(e, x, n, None, &Basic::zero())?;
        let order: Option<Basic> = crate::core::order::getn(&s)?;
        if !has_order(&s) || order.is_some_and(|o| is(&o, Predicate::nonnegative) == Some(true)) {
            break;
        }
    }
    if has_order(&s) {
        if let Some(order) = crate::core::order::getn(&s)?.filter(|o| !is_integer_class(o)) {
            // (an O(x**(1/2)) with nothing before it: sqrt(x) had the residue 0)
            return not_implemented(format!(
                "the expansion of {} at 0 is not a Laurent series: O({}**{})",
                e, x, order
            ));
        }
    }
    let collected: Basic = crate::simplify::radsimp::collect(
        &crate::core::order::remove_o(&s)?,
        std::slice::from_ref(x),
        None,
        Some(false),
    )?;
    let inverse: Basic = pow(x, &Basic::negative_one())?;
    let mut res: Basic = Basic::zero();
    for arg in terms_of(&collected) {
        let (c, m) = coeff_mul(&arg, x)?;
        let integer_power: bool = m.is_pow() && m.args()[0] == *x && is_integer_class(&m.args()[1]);
        if !(m == Basic::one() || m == *x || integer_power) {
            return not_implemented(format!("term of unexpected form: {}", m));
        }
        if m == inverse {
            res = add(&[res, c])?;
        }
    }
    Ok(res)
}

// ---------------------------------------------------------------- essential singularities

fn coeff_exponent(e: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::solvers::solvers::as_coeff_exponent(e, x)
}

fn negative_integer(e: &Basic) -> bool {
    is_integer_class(e) && is(e, Predicate::negative) == Some(true)
}

/// Whether `e` is infinite at `x = 0` as a polynomial in `1/x` (a term
/// `c*x**(-k)`, `k > 0`) (`_negative_power`).
fn negative_power(e: &Basic, x: &Basic) -> PolyResult<bool> {
    for term in terms_of(&expand_method(e)?) {
        if negative_integer(&coeff_exponent(&term, x)?.1) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `(regular, singular)`: the terms of `u` regular at 0 and those which are
/// a polynomial in `1/x` without a constant term; `None` when the singular
/// terms are not of this form (`_essential_part`).
fn essential_part(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let mut regular: Vec<Basic> = Vec::new();
    let mut singular: Vec<Basic> = Vec::new();
    for term in terms_of(&expand_method(u)?) {
        let (c, exponent) = coeff_exponent(&term, x)?;
        if c.has(x) {
            regular.push(term);
        } else if negative_integer(&exponent) {
            singular.push(term);
        } else if is(&exponent, Predicate::nonnegative) == Some(true) {
            regular.push(term);
        } else {
            return Ok(None);
        }
    }
    Ok(Some((add(&regular)?, add(&singular)?)))
}

fn is_infinity(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
    )
}

/// Whether `f` is meromorphic at 0 by its form: every function in it has an
/// argument finite at 0, and every power of an expression which vanishes at
/// 0 an integer exponent (`_regular_at_zero`).
fn regular_at_zero(f: &Basic, x: &Basic) -> PolyResult<bool> {
    for node in f.atoms(Some(&|n: &Basic| {
        n.is_pow() || (matches!(n.head(), Head::Function(_)) && !n.is_function(Function::Mod))
    })) {
        if !node.has(x) {
            continue;
        }
        if node.is_pow() {
            let (base, exponent) = (&node.args()[0], &node.args()[1]);
            if exponent.has(x) {
                if base.has(x) {
                    return Ok(false);
                }
                continue;
            }
            if is_integer_class(exponent) {
                continue;
            }
            let base0: Basic = subs(base, x, &Basic::zero())?;
            if is(&base0, Predicate::zero) != Some(false) || is_infinity(&base0) || matches!(base0.head(), Head::NaN) {
                return Ok(false);
            }
            continue;
        }
        if node.is_function(Function::Log) {
            return Ok(false);
        }
        for arg in node.args() {
            if !is_expr(arg) || !arg.has(x) {
                continue;
            }
            let value: Basic = subs(arg, x, &Basic::zero())?;
            if value.preorder().iter().any(is_infinity) || matches!(value.head(), Head::NaN) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// `(A, B)` with `term = A*B`, `B` a product of entire functions of
/// polynomials in `1/x` (at least one) and `A` meromorphic at 0; `None` for
/// another term (`_split_essential`).
fn split_essential(term: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    use crate::functions::elementary::exponential::exp;
    let mut a: Vec<Basic> = Vec::new();
    let mut b: Vec<Basic> = Vec::new();
    for factor in factors_of(term) {
        if !factor.has(x) {
            a.push(factor);
            continue;
        }
        let (mut base, mut power): (Basic, Basic) = (factor.clone(), Basic::one());
        if factor.is_pow()
            && is_integer_class(&factor.args()[1])
            && is(&factor.args()[1], Predicate::positive) == Some(true)
            && is_entire(&factor.args()[0])
        {
            base = factor.args()[0].clone();
            power = factor.args()[1].clone();
        }
        if is_entire(&base) {
            let inner: &Basic = &base.args()[0];
            if negative_power(inner, x)? {
                let Some((regular, singular)) = essential_part(inner, x)? else {
                    return Ok(None);
                };
                if base.is_function(Function::Exp) {
                    b.push(pow(&exp(&singular)?, &power)?);
                    a.push(pow(&exp(&regular)?, &power)?);
                    continue;
                }
                if regular != Basic::zero() {
                    return Ok(None);
                }
                b.push(factor);
                continue;
            }
        }
        if !regular_at_zero(&factor, x)? {
            return Ok(None);
        }
        a.push(factor);
    }
    if b.is_empty() {
        return Ok(None);
    }
    Ok(Some((mul(&a)?, mul(&b)?)))
}

/// The Laurent coefficients of a function at 0 from its formal power series:
/// finitely many `finite[j]` and, from `start` on, the `formula` in `k` at
/// the exponents `k = residue mod modulus` (`_Coefficients`).
struct Coefficients {
    finite: BTreeMap<i64, Basic>,
    formula: Basic,
    k: Basic,
    start: i64,
    modulus: i64,
    residue: i64,
}

impl Coefficients {
    /// The coefficient of the infinite part at the exponent `j`
    /// (`series_at`).
    fn series_at(&self, j: i64) -> R {
        if j < self.start || (j - self.residue).rem_euclid(self.modulus) != 0 {
            return Ok(Basic::zero());
        }
        subs(&self.formula, &self.k, &Basic::int(j))
    }

    fn at(&self, j: i64) -> R {
        let finite: Basic = self.finite.get(&j).cloned().unwrap_or_else(Basic::zero);
        add(&[finite, self.series_at(j)?])
    }
}

/// `(E, m, r)`: `formula` is `E` at `k = r mod m` and 0 elsewhere
/// (`Piecewise((E, Eq(Mod(k, m), r)), (0, True))`, the form of the formal
/// power series), or `(formula, 1, 0)` (`_formula_with_congruence`).
fn formula_with_congruence(formula: &Basic, k: &Basic) -> Option<(Basic, i64, i64)> {
    if !matches!(formula.head(), Head::Piecewise) {
        return Some((formula.clone(), 1, 0));
    }
    let [first, second] = formula.args() else {
        return None;
    };
    let (value, condition) = (&first.args()[0], &first.args()[1]);
    let (other, last) = (&second.args()[0], &second.args()[1]);
    if !(matches!(last.head(), Head::BooleanTrue)
        && *other == Basic::zero()
        && matches!(condition.head(), Head::Relational(RelOp::Eq)))
    {
        return None;
    }
    let (lhs, rhs) = (&condition.args()[0], &condition.args()[1]);
    if !(lhs.is_function(Function::Mod) && lhs.args()[0] == *k) {
        return None;
    }
    let (m, r) = (integer(&lhs.args()[1])?, integer(rhs)?);
    if m <= 0 {
        return None;
    }
    Some((value.clone(), m, r.rem_euclid(m)))
}

/// The Laurent coefficients of `f` at 0 as formulas, from
/// [`crate::series::formal::compute_fps`]; `None` when there is none of the
/// form needed (`_laurent_coefficients`).
fn laurent_coefficients(f: &Basic, x: &Basic) -> PolyResult<Option<Coefficients>> {
    if !f.has(x) {
        return Ok(Some(Coefficients {
            finite: BTreeMap::from([(0, f.clone())]),
            formula: Basic::zero(),
            k: crate::core::symbol::Dummy::new("k", &[]).0,
            start: 0,
            modulus: 1,
            residue: 0,
        }));
    }
    let found = match crate::series::formal::compute_fps(f, x, &Basic::zero(), 1, true, 4, true, false) {
        Ok(found) => found,
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => None,
        Err(PolyError::Value(_) | PolyError::Pole(_) | PolyError::ZeroDivision(_)) => None,
        Err(e) => return Err(e),
    };
    let Some((ak, xk, ind)) = found else {
        return Ok(None);
    };
    if xk.variable != ak.variable {
        return Ok(None);
    }
    let k: Basic = ak.variable.clone();
    // (the terms are ak[k]*xk[k] for k from the start of ak: Sum(ak*xk, (k, ak.start, oo)))
    if xk.formula != pow(x, &k)? {
        return Ok(None);
    }
    let Some(start) = integer(&ak.start) else {
        return Ok(None);
    };
    let Some((formula, modulus, residue)) = formula_with_congruence(&ak.formula, &k) else {
        return Ok(None);
    };
    let mut finite: BTreeMap<i64, Basic> = BTreeMap::new();
    for term in terms_of(&expand_method(&ind)?) {
        if term == Basic::zero() {
            continue;
        }
        let (c, exponent) = coeff_exponent(&term, x)?;
        let Some(j) = integer(&exponent).filter(|_| !c.has(x)) else {
            return Ok(None);
        };
        let old: Basic = finite.remove(&j).unwrap_or_else(Basic::zero);
        finite.insert(j, add(&[old, c])?);
    }
    Ok(Some(Coefficients {
        finite,
        formula,
        k,
        start,
        modulus,
        residue,
    }))
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 {
        a.abs()
    } else {
        gcd(b, a % b)
    }
}

/// `(r, m)` with `k = r mod m` the solutions of `k = r1 mod m1` and `k = r2
/// mod m2` (the Chinese remainder theorem), `None` when there is none
/// (`_congruence`).
fn congruence(r1: i64, m1: i64, r2: i64, m2: i64) -> Option<(i64, i64)> {
    let g: i64 = gcd(m1, m2);
    if (r2 - r1) % g != 0 {
        return None;
    }
    let m: i64 = (m1 / g).checked_mul(m2)?;
    let mut r: i64 = r1.rem_euclid(m1);
    while r < m {
        if r.rem_euclid(m2) == r2.rem_euclid(m2) {
            return Some((r, m));
        }
        r += m1;
    }
    None
}

/// The coefficient of `x**(-1)` in `A(x)*B(1/x)`: `sum(a[k - 1]*b[k], k >=
/// 0)`, the infinite part summed by the native summation (`_convolution`).
fn convolution(a: &Coefficients, b: &Coefficients) -> R {
    let mut total: Basic = Basic::zero();
    for (j, c) in &a.finite {
        if j + 1 >= 0 {
            total = add(&[total, mul(&[c.clone(), b.at(j + 1)?])?])?;
        }
    }
    for (j, c) in &b.finite {
        total = add(&[total, mul(&[c.clone(), a.series_at(j - 1)?])?])?;
    }
    let Some((r, m)) = congruence(b.residue, b.modulus, a.residue + 1, a.modulus) else {
        return Ok(total);
    };
    let mut first: i64 = b.start.max(a.start + 1).max(0);
    first += (r - first).rem_euclid(m);
    let t: Basic =
        crate::core::symbol::Dummy::new("t", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    let index: Basic = (num(m) * X::of(&t) + first).0?;
    let summand: Basic = mul(&[
        subs(&a.formula, &a.k, &sub(&index, &Basic::one())?)?,
        subs(&b.formula, &b.k, &index)?,
    ])?;
    if summand == Basic::zero() {
        return Ok(total);
    }
    let series: Basic =
        crate::concrete::expr_with_limits::node(Head::Sum, &summand, &[(t, Basic::zero(), Basic::oo())])?;
    add(&[total, crate::core::function::doit(&series)?])
}

/// The residue at 0 of a sum of products `A(x)*B(1/x)`, `A` meromorphic at 0
/// and `B` entire, by the convolution of their Laurent coefficients; `None`
/// for another expression (`_essential_convolution`).
fn essential_convolution(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let w: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
    let inverse: Basic = div(&Basic::one(), &w)?;
    let mut total: Basic = Basic::zero();
    for term in terms_of(e) {
        if !term.has(x) {
            continue;
        }
        let Some((a_part, b_part)) = split_essential(&term, x)? else {
            if !regular_at_zero(&term, x)? {
                return Ok(None);
            }
            total = add(&[total, laurent_residue(&term, x)?])?;
            continue;
        };
        let b_w: Basic = subs(&b_part, x, &inverse)?;
        if !regular_at_zero(&b_w, &w)? {
            return Ok(None);
        }
        let (a, b) = (laurent_coefficients(&a_part, x)?, laurent_coefficients(&b_w, &w)?);
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(None);
        };
        total = add(&[total, convolution(&a, &b)?])?;
    }
    Ok(Some(total))
}

/// Whether an entire function in `e` has an argument with a pole at 0 (an
/// essential singularity) (`_essential`).
fn essential(e: &Basic, x: &Basic) -> PolyResult<bool> {
    for node in e.atoms(Some(&is_entire)) {
        if node.has(x) && negative_power(&node.args()[0], x)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The residue of `expr` at `x = x0`: the coefficient of `1/(x - x0)` in the
/// Laurent series; at `x0 = oo` (or `-oo`, `zoo`: the point at infinity of
/// the Riemann sphere) minus the residue of `expr(1/w)/w**2` at `w = 0`.
/// `NotImplementedError` for an expansion of another form (a branch point,
/// which has no residue, or an essential singularity not of the form
/// `A(x)*B(1/x)`, `A` meromorphic and `B` entire); at an essential
/// singularity of that form the residue is a convergent series, a `Sum` when
/// it has no closed form (`residue`).
pub fn residue(expr: &Basic, x: &Basic, x0: &Basic) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    if is_infinity(x0) {
        let w: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
        let inverted: Basic = subs(expr, x, &div(&Basic::one(), &w)?)?;
        let moved: Basic = div(&inverted, &pow(&w, &Basic::int(2))?)?;
        return neg(&residue(&moved, &w, &Basic::zero())?);
    }
    if *x0 != Basic::zero() {
        return residue_at_zero(&subs(expr, x, &add(&[x.clone(), x0.clone()])?)?, x);
    }
    residue_at_zero(expr, x)
}

fn residue_at_zero(e: &Basic, x: &Basic) -> R {
    let e: Basic = reflected_poles(e, x)?;
    if let Some(found) = essential_residue(&e, x)? {
        return Ok(found);
    }
    if essential(&e, x)? {
        return match essential_convolution(&e, x)? {
            Some(found) => Ok(found),
            None => not_implemented(format!("the residue of {} at an essential singularity", e)),
        };
    }
    if let Some(symbolic) = residue_of_symbolic_order(&e, x)? {
        return Ok(symbolic);
    }
    match laurent_residue(&e, x) {
        Err(raised @ PolyError::Pole(_)) => {
            let rewritten: Basic = with_gamma(&e, x)?;
            if rewritten == e {
                return Err(raised);
            }
            laurent_residue(&reflected_poles(&rewritten, x)?, x)
        }
        found => found,
    }
}

#[cfg(test)]
mod tests {
    use super::congruence;

    #[test]
    fn congruences_by_the_chinese_remainder_theorem() {
        assert_eq!(congruence(1, 2, 2, 3), Some((5, 6)));
        assert_eq!(congruence(0, 2, 1, 2), None);
        assert_eq!(congruence(0, 1, -1, 1), Some((0, 1)));
        assert_eq!(congruence(1, 4, 3, 6), Some((9, 12)));
    }
}
