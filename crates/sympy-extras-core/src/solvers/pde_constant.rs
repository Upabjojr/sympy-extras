//! Port of `sympy_extras/solvers/pde_constant.py`: linear partial differential
//! equations with constant coefficients.
//!
//! An equation `P(d) u = f` with constant coefficients has the symbol `P(xi_1,
//! ..., xi_n)` (`u_xy` is `xi_1 xi_2`). Here:
//!
//! * the *exponential solutions* `e^{k . x}` of the homogeneous equation, `P(k)
//!   = 0`, as families in parameters ([`exponential_solutions`]; `e^{k x + k^2
//!   t}` for the heat equation);
//! * the *factorisation* of the operator into first order factors `a . grad +
//!   c` ([`linear_factors`]): the irreducible factors of the symbol over the
//!   field of its coefficients split into linear factors when the roots in one
//!   of the `xi_j` are affine in the others;
//! * the *general solution* of a homogeneous equation whose symbol is a product
//!   of linear factors ([`pdsolve_constant`]): the kernel of `(a . grad + c)^m`
//!   is `e^{-c x_j/a_j} sum_{r < m} x_j^r F_r(eta)` with `eta` the `n - 1`
//!   linear invariants `x_i - a_i x_j/a_j` of the factor, and the kernel of a
//!   product of distinct factors is the sum of their kernels: they commute, and
//!   each acts on the kernel of another as a first order operator in the
//!   invariants plus a constant, or as a nonzero constant plus a nilpotent part
//!   for a parallel factor, which is onto (Hörmander, *The analysis of linear
//!   partial differential operators* II, 10.2);
//! * a *particular solution* of `P(d) u = f` for a right side which is a sum of
//!   polynomials times exponentials and sines or cosines of linear forms, by
//!   undetermined coefficients: with `alpha + i beta` a zero of order `r` of
//!   `P`, the ansatz `e^{alpha . x}(A(x) cos beta . x + B(x) sin beta . x)` with
//!   polynomials of degree `deg f + r` always has a solution; for other right
//!   sides, when the symbol splits, the first order factors are inverted one
//!   after the other along their characteristics.
//!
//! Every solution is verified by substitution.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function};
use crate::error::PolyResult;
use crate::matrices::dense::ExprMatrix;
use crate::matrices::linalg::LinearSolution;
use crate::polys::polyroots::RootsResult;
use crate::polys::polytools::Poly;
use crate::solvers::names::{free_name, name_of, names_in};
use crate::solvers::pde_common::{
    add, applied_functions, arbitrary_functions, as_zero, attempt, check_explicit, diff, diff_counts, div, dummy, eq,
    exp, expand, factors_of, free_of_any, has_any, int, is_zero_node, monomials_of_degree, mul, neg, nonzero_counts,
    polynomial, pow, replaced, same_function, settings_timeout, simplified, sub, symbol, terms_of, undefined,
    value_error, JetEquation, Rule, R,
};
use crate::solvers::pde_first_order::{combination, pdsolve_first_order};

/// A linear equation `P(d) u = f` with constant coefficients
/// (`ConstantCoefficientEquation`).
#[derive(Debug, Clone)]
pub struct ConstantCoefficientEquation {
    /// The unknown.
    pub u: Basic,
    /// The independent variables `x_i`.
    pub variables: Vec<Basic>,
    /// The variables `xi_i` of the symbol.
    pub xi: Vec<Basic>,
    /// `P(xi)`, a polynomial.
    pub symbol: Basic,
    /// `f(x)`.
    pub rhs: Basic,
}

impl ConstantCoefficientEquation {
    /// `P(d)` applied to `value` (`apply`).
    pub fn apply(&self, value: &Basic) -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for (monomial, coefficient) in Poly::new(&self.symbol, &self.xi)?.terms()? {
            let index: Vec<u64> = monomial.iter().map(|m| u64::from(*m)).collect();
            let mut term: Basic = value.clone();
            for count in nonzero_counts(&self.variables, &index) {
                term = diff_counts(&term, &[count])?;
            }
            terms.push(mul(&[coefficient, term])?);
        }
        add(&terms)
    }

    /// The equation `P(d) u - f` (`equation`).
    pub fn equation(&self) -> R {
        sub(&self.apply(&self.u)?, &self.rhs)
    }
}

/// `{s: 0 for s in symbols}`.
fn at_zero(symbols: &[Basic]) -> Rule {
    symbols.iter().map(|s| (s.clone(), Basic::zero())).collect()
}

/// The symbol and the right side of a linear equation with constant
/// coefficients (`None` for any other equation)
/// (`constant_coefficient_equation`).
pub fn constant_coefficient_equation(equation: &Basic, u: &Basic) -> PolyResult<Option<ConstantCoefficientEquation>> {
    let jet = JetEquation::new(equation, u)?;
    let e: Basic = expand(&jet.expression)?;
    let symbols: Vec<Basic> = jet.symbols();
    let xi: Vec<Basic> = jet
        .variables
        .iter()
        .map(|v| dummy(&format!("xi_{}", name_of(v))))
        .collect();
    let mut terms: Vec<Basic> = Vec::new();
    for (index, s) in &jet.jets {
        let c: Basic = diff(&e, s)?;
        if has_any(&c, &symbols) || free_of_any(&c, &jet.variables) {
            return Ok(None);
        }
        if !is_zero_node(&c) {
            let mut factors: Vec<Basic> = vec![c];
            for (z, m) in nonzero_counts(&xi, index) {
                factors.push(pow(&z, &order_node(m))?);
            }
            terms.push(mul(&factors)?);
        }
    }
    let rest: Basic = replaced(&e, &at_zero(&symbols))?;
    if terms.is_empty() {
        return Ok(None);
    }
    Ok(Some(ConstantCoefficientEquation {
        u: u.clone(),
        variables: jet.variables,
        xi,
        symbol: add(&terms)?,
        rhs: neg(&rest)?,
    }))
}

/// An order of differentiation as an integer node.
fn order_node(m: u64) -> Basic {
    Basic::from_rational(crate::numbers::Rat::from(crate::numbers::Int::from(m)))
}

/// A first order factor `a . grad + c` of an operator, with its multiplicity;
/// the coefficients are normalized so that the first nonzero `a_j` is 1
/// (`LinearFactor`).
#[derive(Debug, Clone, PartialEq)]
pub struct LinearFactor {
    pub a: Vec<Basic>,
    pub c: Basic,
    pub multiplicity: usize,
}

impl LinearFactor {
    /// (`__repr__`)
    pub fn repr(&self) -> String {
        let shown: Vec<String> = self.a.iter().map(Basic::to_string).collect();
        format!(
            "LinearFactor([{}], {}, {})",
            shown.join(", "),
            self.c,
            self.multiplicity
        )
    }
}

/// The coefficients of an affine form and its constant.
type Affine = (Vec<Basic>, Basic);

/// The coefficients and the constant of `e`, affine in `xi` (by
/// differentiation: the coefficients may be complex, which the native `Poly`
/// does not take) (`_affine`).
fn affine(e: &Basic, xi: &[Basic]) -> PolyResult<Option<Affine>> {
    let e: Basic = expand(e)?;
    let mut coefficients: Vec<Basic> = Vec::new();
    for z in xi {
        let c: Basic = diff(&e, z)?;
        if has_any(&c, xi) {
            return Ok(None);
        }
        coefficients.push(c);
    }
    let constant: Basic = replaced(&e, &at_zero(xi))?;
    let rest: Basic = sub(&sub(&e, &combination(&coefficients, xi)?)?, &constant)?;
    if !is_zero_node(&expand(&rest)?) {
        return Ok(None);
    }
    Ok(Some((coefficients, constant)))
}

/// `(a, c)` divided by the first nonzero `a_j`, simplified (`_normalized`).
fn normalized(a: &[Basic], c: &Basic) -> PolyResult<Option<Affine>> {
    let Some(lead) = a.iter().find(|e| !is_zero_node(e)) else {
        return Ok(None);
    };
    let scaled: Vec<Basic> = a
        .iter()
        .map(|e| simplified(&div(e, lead)?))
        .collect::<PolyResult<_>>()?;
    Ok(Some((scaled, simplified(&div(c, lead)?)?)))
}

/// The symbol as a product of first order factors (and a constant), `None`
/// when it does not split so (`linear_factors`).
pub fn linear_factors(symbol: &Basic, xi: &[Basic]) -> PolyResult<Option<Vec<LinearFactor>>> {
    let found = attempt(settings_timeout(), || {
        crate::polys::polytools::factor_list(&expand(symbol)?, xi)
    })?;
    let Some((_, factors)) = found else {
        return Ok(None);
    };
    let mut result: Vec<LinearFactor> = Vec::new();
    for (f, m) in factors {
        let m: usize = multiplicity(&m)?;
        let Some(pieces) = split(&f, xi)? else {
            return Ok(None);
        };
        for (a, c) in pieces {
            let Some((a, c)) = normalized(&a, &c)? else {
                continue;
            };
            match result.iter_mut().find(|g| g.a == a && g.c == c) {
                Some(g) => g.multiplicity += m,
                None => result.push(LinearFactor { a, c, multiplicity: m }),
            }
        }
    }
    Ok(Some(result))
}

/// The multiplicity of a factor, an integer node.
pub(crate) fn multiplicity(m: &Basic) -> PolyResult<usize> {
    m.as_rational()
        .and_then(|q| usize::try_from(q.numerator().clone()).ok())
        .ok_or_else(|| crate::error::PolyError::Type(format!("expected a multiplicity, got {}", m)))
}

/// The linear factors of an irreducible factor of the symbol (`_split`).
fn split(f: &Basic, xi: &[Basic]) -> PolyResult<Option<Vec<Affine>>> {
    if !has_any(f, xi) {
        return Ok(Some(Vec::new()));
    }
    if let Some(shape) = affine(f, xi)? {
        return Ok(Some(vec![shape]));
    }
    let Some(p) = polynomial(Poly::new(f, xi))? else {
        return Ok(None);
    };
    let degree: i64 = p.total_degree();
    for (j, z) in xi.iter().enumerate() {
        let generator: &[Basic] = std::slice::from_ref(z);
        let Some(pz) = polynomial(Poly::new(f, generator))? else {
            continue;
        };
        if pz.degree(0)? != degree {
            continue;
        }
        let others: Vec<Basic> = xi.iter().filter(|w| *w != z).cloned().collect();
        let found: Option<RootsResult> = attempt(settings_timeout(), || {
            crate::polys::polyroots::roots(f, generator, true, true, None)
        })?;
        let Some(found) = found.filter(|r| r.values().sum::<usize>() as i64 == degree) else {
            continue;
        };
        let mut pieces: Vec<Affine> = Vec::new();
        for (root, multiplicity) in found.iter() {
            let Some((coefficients, constant)) = affine(root, &others)? else {
                pieces.clear();
                break;
            };
            let mut a: Vec<Basic> = coefficients.iter().map(neg).collect::<PolyResult<_>>()?;
            a.insert(j, Basic::one());
            let c: Basic = neg(&constant)?;
            for _ in 0..*multiplicity {
                pieces.push((a.clone(), c.clone()));
            }
        }
        if !pieces.is_empty() {
            return Ok(Some(pieces));
        }
    }
    Ok(None)
}

/// The index `j` of the variable along a factor and the `n - 1` linear
/// invariants `x_i - a_i x_j / a_j` (`_invariants`).
fn invariants(a: &[Basic], x: &[Basic]) -> PolyResult<(usize, Vec<Basic>)> {
    // (the simplest coefficient: 1 or a number)
    let simplicity = |k: &usize| {
        let unit: bool = a[*k] == Basic::one() || a[*k] == Basic::negative_one();
        (!unit, !is_number(&a[*k]), *k)
    };
    let j: usize = (0..a.len())
        .filter(|k| !is_zero_node(&a[*k]))
        .min_by_key(simplicity)
        .ok_or_else(|| value_error("a first order factor without derivatives".to_string()))?;
    let mut found: Vec<Basic> = Vec::new();
    for (i, v) in x.iter().enumerate() {
        if i != j {
            let form: Basic = sub(v, &div(&mul(&[a[i].clone(), x[j].clone()])?, &a[j])?)?;
            found.push(primitive_form(&expand(&form)?, x)?);
        }
    }
    Ok((j, found))
}

/// A linear form without denominators free of the variables, the coefficient
/// of the first variable positive (`x + c*t` for `t + x/c`)
/// (`_primitive_form`).
fn primitive_form(e: &Basic, x: &[Basic]) -> R {
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?)?;
    let mut e: Basic = if free_of_any(&denominator, x) {
        e.clone()
    } else {
        expand(&numerator)?
    };
    let i: Basic = Basic::imaginary_unit();
    for v in x {
        let c: Basic = diff(&e, v)?;
        if !is_zero_node(&c) {
            if c == i || c == neg(&i)? {
                e = expand(&mul(&[neg(&c)?, e])?)?;
            } else if negative_form(&c) {
                e = expand(&neg(&e)?)?;
            }
            break;
        }
    }
    let coefficients: Vec<Basic> = x.iter().map(|v| simplified(&diff(&e, v)?)).collect::<PolyResult<_>>()?;
    combination(&coefficients, x)
}

/// The general solution of `(a . grad + c)^m u = 0` (`_kernel`).
fn kernel(factor: &LinearFactor, x: &[Basic], taken: &mut BTreeSet<String>) -> R {
    let (j, arguments) = invariants(&factor.a, x)?;
    let functions = arbitrary_functions(taken, factor.multiplicity);
    let mut terms: Vec<Basic> = Vec::new();
    for (r, f) in (0_i64..).zip(&functions) {
        terms.push(mul(&[pow(&x[j], &int(r))?, f.apply(arguments.clone())?])?);
    }
    let weight: Basic = if is_zero_node(&factor.c) {
        Basic::one()
    } else {
        let exponent: Basic = div(&mul(&[neg(&factor.c)?, x[j].clone()])?, &factor.a[j])?;
        exp(&expand(&exponent)?)?
    };
    mul(&[weight, add(&terms)?])
}

/// The exponential solutions `u = e^{k . x}` of a homogeneous linear equation
/// with constant coefficients, as families in parameters named `k`, `k1`, ...:
/// the root of `P(k) = 0` in the variable of the lowest degree
/// (`exponential_solutions`).
pub fn exponential_solutions(equation: &Basic, u: &Basic) -> PolyResult<Vec<Basic>> {
    let Some(e) = constant_coefficient_equation(equation, u)? else {
        return Err(value_error(
            "a linear equation with constant coefficients is expected".to_string(),
        ));
    };
    if !is_zero_node(&e.rhs) {
        return Err(value_error("the equation is not homogeneous".to_string()));
    }
    let mut taken = names_in(&[as_zero(equation)?, u.clone()]);
    let degrees: Vec<i64> = Poly::new(&e.symbol, &e.xi)?.degree_list()?;
    let lowest: Option<(i64, usize)> = degrees.into_iter().zip(0..).filter(|(d, _)| *d > 0).min();
    let Some((_, j)) = lowest else {
        return Ok(Vec::new());
    };
    let mut parameters: Vec<Basic> = Vec::new();
    for _ in 1..e.xi.len() {
        let name: String = free_name("k", &taken);
        parameters.push(symbol(&name));
        taken.insert(name);
    }
    let others: Vec<Basic> = e.xi.iter().filter(|z| **z != e.xi[j]).cloned().collect();
    let rule: Rule = others.into_iter().zip(parameters.iter().cloned()).collect();
    let in_j: Basic = replaced(&e.symbol, &rule)?;
    let found: RootsResult = crate::polys::polyroots::roots(&in_j, std::slice::from_ref(&e.xi[j]), true, true, None)?;
    let mut roots: Vec<Basic> = found.keys().cloned().collect();
    roots.sort_by_key(Basic::to_string);
    let homogeneous: Basic = e.equation()?;
    let mut results: Vec<Basic> = Vec::new();
    for root in roots {
        let mut values: Vec<Basic> = parameters.clone();
        values.insert(j, root);
        let solution: Basic = exp(&expand(&combination(&values, &e.variables)?)?)?;
        if check_explicit(&homogeneous, u, &solution, None)? {
            results.push(eq(u, &solution));
        }
    }
    Ok(results)
}

// ---------------------------------------------------------------------------
// particular solutions

/// `coefficient * exp(alpha . x) * {1, cos, sin}(beta . x)` with a polynomial
/// coefficient (`_Term`).
struct Term {
    expr: Basic,
    polynomial: Basic,
    alpha: Basic,
    beta: Basic,
}

/// Whether `e` is a linear form in `x` (`_linear_in`).
fn linear_in(e: &Basic, x: &[Basic]) -> PolyResult<bool> {
    Ok(affine(e, x)?.is_some_and(|(_, constant)| is_zero_node(&constant)))
}

/// The linear exponent of a factor `exp(l)` or `exp(l)**n`.
fn exponential_part(factor: &Basic, x: &[Basic]) -> PolyResult<Option<Basic>> {
    if factor.is_function(Function::Exp) {
        let argument: &Basic = &factor.args()[0];
        return Ok(linear_in(argument, x)?.then(|| argument.clone()));
    }
    if factor.is_pow() {
        let (base, n) = (&factor.args()[0], &factor.args()[1]);
        if base.is_function(Function::Exp) && n.is_integer_value() && linear_in(&base.args()[0], x)? {
            return Ok(Some(mul(&[n.clone(), base.args()[0].clone()])?));
        }
    }
    Ok(None)
}

/// The right side as polynomials times exponentials and trigonometric functions
/// of linear forms (`None` for another right side) (`_terms`).
fn terms(f: &Basic, x: &[Basic]) -> PolyResult<Option<Vec<Term>>> {
    let mut result: Vec<Term> = Vec::new();
    for term in terms_of(&expand(f)?) {
        let mut coefficient: Vec<Basic> = Vec::new();
        let mut alpha: Vec<Basic> = Vec::new();
        let mut trig: Vec<Basic> = Vec::new();
        for factor in factors_of(&term) {
            if !free_of_any(&factor, x) {
                coefficient.push(factor);
            } else if let Some(exponent) = exponential_part(&factor, x)? {
                alpha.push(exponent);
            } else if (factor.is_function(Function::Sin) || factor.is_function(Function::Cos))
                && linear_in(&factor.args()[0], x)?
            {
                trig.push(factor.args()[0].clone());
            } else {
                let Some(p) = polynomial(Poly::new(&factor, x))? else {
                    return Ok(None);
                };
                if p.coeffs()?.iter().any(|c| free_of_any(c, x)) {
                    return Ok(None);
                }
                coefficient.push(factor);
            }
        }
        if trig.len() > 1 {
            return Ok(None);
        }
        result.push(Term {
            expr: term,
            polynomial: mul(&coefficient)?,
            alpha: add(&alpha)?,
            beta: trig.pop().unwrap_or_else(Basic::zero),
        });
    }
    Ok(Some(result))
}

/// The order of the zero of the symbol at `point` (0 when it does not vanish
/// there): the lowest power of `s` in `P(point + s xi)` (`_vanishing_order`).
fn vanishing_order(symbol: &Basic, xi: &[Basic], point: &[Basic]) -> PolyResult<usize> {
    let s: Basic = dummy("s");
    let shift: Rule = xi
        .iter()
        .zip(point)
        .map(|(z, p)| Ok((z.clone(), add(&[p.clone(), mul(&[s.clone(), z.clone()])?])?)))
        .collect::<PolyResult<_>>()?;
    let mut g: Basic = expand(&replaced(symbol, &shift)?)?;
    let origin: Rule = at_zero(std::slice::from_ref(&s));
    let mut order: usize = 0;
    loop {
        let value: Basic = expand(&replaced(&g, &origin)?)?;
        if !is_zero_node(&simplified(&value)?) || !g.has(&s) {
            return Ok(order);
        }
        g = diff(&g, &s)?;
        order += 1;
    }
}

/// The products of the variables of degree at most `degree` (`_monomials`).
fn monomials_up_to(x: &[Basic], degree: usize) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    for d in 0..=degree {
        result.extend(monomials_of_degree(x, d)?);
    }
    Ok(result)
}

/// A particular solution of `P(d) u = f` with constant coefficients and a right
/// side made of polynomials, exponentials, sines and cosines of linear forms,
/// by undetermined coefficients (`None` for another right side)
/// (`particular_solution`).
pub fn particular_solution(equation: &Basic, u: &Basic) -> PolyResult<Option<Basic>> {
    let Some(e) = constant_coefficient_equation(equation, u)? else {
        return Ok(None);
    };
    if is_zero_node(&e.rhs) {
        return Ok(Some(Basic::zero()));
    }
    let Some(found) = terms(&e.rhs, &e.variables)? else {
        return Ok(None);
    };
    let mut groups: Vec<((Basic, Basic), Vec<Term>)> = Vec::new();
    for term in found {
        let mut beta: Basic = term.beta.clone();
        // (cos(-b) and sin(-b) in the group of b: the ansatz has both)
        if !is_zero_node(&beta) && negative_form(&beta) {
            beta = expand(&neg(&beta)?)?;
        }
        let key: (Basic, Basic) = (expand(&term.alpha)?, beta);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, group)) => group.push(term),
            None => groups.push((key, vec![term])),
        }
    }
    let mut pieces: Vec<Basic> = Vec::new();
    for ((alpha, beta), group) in &groups {
        let Some(piece) = group_particular(&e, alpha, beta, group)? else {
            return Ok(None);
        };
        pieces.push(piece);
    }
    add(&pieces).map(Some)
}

/// Whether the numerical coefficient is negative (`_negative_form`).
fn negative_form(e: &Basic) -> bool {
    crate::core::expr::is_true(&crate::core::expr::as_coeff_mul(e).0, Predicate::negative)
}

/// The coefficients of a linear form, zeros for 0.
fn form_coefficients(e: &Basic, x: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    if is_zero_node(e) {
        return Ok(Some(vec![Basic::zero(); x.len()]));
    }
    Ok(affine(e, x)?.map(|(coefficients, _)| coefficients))
}

/// A particular solution for the terms with one exponential and one argument of
/// the sines and cosines (`_group_particular`).
fn group_particular(
    e: &ConstantCoefficientEquation,
    alpha: &Basic,
    beta: &Basic,
    group: &[Term],
) -> PolyResult<Option<Basic>> {
    let x: &[Basic] = &e.variables;
    let rhs: Basic = add(&group.iter().map(|t| t.expr.clone()).collect::<Vec<Basic>>())?;
    let mut degree: i64 = 0;
    for t in group {
        let Some(p) = polynomial(Poly::new(&t.polynomial, x))? else {
            return Ok(None);
        };
        degree = degree.max(p.total_degree());
    }
    let (Some(alpha_shape), Some(beta_shape)) = (form_coefficients(alpha, x)?, form_coefficients(beta, x)?) else {
        return Ok(None);
    };
    let point: Vec<Basic> = alpha_shape
        .into_iter()
        .zip(beta_shape)
        .map(|(a, b)| add(&[a, mul(&[Basic::imaginary_unit(), b])?]))
        .collect::<PolyResult<_>>()?;
    let r: usize = vanishing_order(&e.symbol, &e.xi, &point)?;
    let monomials: Vec<Basic> = monomials_up_to(x, degree.max(0) as usize + r)?;
    let names = |letter: &str| -> Vec<Basic> {
        (0..monomials.len())
            .map(|i| dummy(&format!("{}{}", letter, i)))
            .collect()
    };
    let oscillates: bool = !is_zero_node(beta);
    let mut unknowns: Vec<Basic> = names("a");
    let a: Basic = combination(&unknowns, &monomials)?;
    let weight: Basic = if is_zero_node(alpha) { Basic::one() } else { exp(alpha)? };
    // the trigonometric functions with their symbols
    let mut trig: Rule = Vec::new();
    let ansatz: Basic = if oscillates {
        let unknowns_b: Vec<Basic> = names("b");
        let b: Basic = combination(&unknowns_b, &monomials)?;
        unknowns.extend(unknowns_b);
        let cosine: Basic = crate::functions::elementary::trigonometric::cos(beta)?;
        let sine: Basic = crate::functions::elementary::trigonometric::sin(beta)?;
        trig.push((cosine.clone(), dummy("C")));
        trig.push((sine.clone(), dummy("S")));
        mul(&[weight.clone(), add(&[mul(&[a, cosine])?, mul(&[b, sine])?])?])?
    } else {
        mul(&[weight.clone(), a])?
    };
    let residual: Basic = sub(&e.apply(&ansatz)?, &rhs)?;
    // divided by the exponential, the trigonometric functions as symbols
    let scaled: Basic = if is_zero_node(alpha) {
        residual
    } else {
        div(&residual, &weight)?
    };
    let reduced: Basic = expand(&replaced(&expand(&scaled)?, &trig)?)?;
    let mut generators: Vec<Basic> = x.to_vec();
    generators.extend(trig.iter().map(|(_, s)| s.clone()));
    let Some(p) = polynomial(Poly::new(&reduced, &generators))? else {
        return Ok(None);
    };
    let origin: Rule = at_zero(&unknowns);
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    let mut rhs_column: Vec<Basic> = Vec::new();
    for coefficient in p.coeffs()? {
        let row: Vec<Basic> = unknowns
            .iter()
            .map(|c| diff(&coefficient, c))
            .collect::<PolyResult<_>>()?;
        if row
            .iter()
            .any(|entry| has_any(entry, &unknowns) || has_any(entry, &generators))
        {
            return Ok(None);
        }
        let constant: Basic = replaced(&coefficient, &origin)?;
        if has_any(&constant, &generators) {
            return Ok(None);
        }
        rows.push(row);
        rhs_column.push(neg(&constant)?);
    }
    let solution: Option<LinearSolution> = attempt(settings_timeout(), || {
        crate::matrices::linalg::linear_solve(&ExprMatrix::from_rows(&rows)?, &ExprMatrix::column(rhs_column))
    })?
    .flatten();
    let Some(solution) = solution else {
        return Ok(None);
    };
    let values: Rule = unknowns
        .iter()
        .enumerate()
        .map(|(i, c)| (c.clone(), solution.particular.at(i, 0).clone()))
        .collect();
    expand(&replaced(&ansatz, &values)?).map(Some)
}

/// The general solution of a linear equation with constant coefficients whose
/// symbol is a product of first order factors (empty otherwise): the sum of the
/// kernels of the factors, plus a particular solution of the right side
/// (`pdsolve_constant`).
pub fn pdsolve_constant(equation: &Basic, u: &Basic) -> PolyResult<Vec<Basic>> {
    let Some(e) = constant_coefficient_equation(equation, u)? else {
        return Ok(Vec::new());
    };
    let Some(factors) = linear_factors(&e.symbol, &e.xi)? else {
        return Ok(Vec::new());
    };
    let mut taken = names_in(&[as_zero(equation)?, u.clone()]);
    let mut parts: Vec<Basic> = Vec::new();
    for f in &factors {
        parts.push(kernel(f, &e.variables, &mut taken)?);
    }
    let particular: Option<Basic> = match particular_solution(equation, u)? {
        Some(found) => Some(found),
        None => sequential_particular(&e, &factors)?,
    };
    let Some(particular) = particular else {
        return Ok(Vec::new());
    };
    parts.push(particular);
    let solution: Basic = add(&parts)?;
    if !check_explicit(&e.equation()?, u, &solution, None)? {
        return Ok(Vec::new());
    }
    Ok(vec![eq(u, &solution)])
}

/// A particular solution by inverting the first order factors one after the
/// other along their characteristics (`_sequential_particular`).
fn sequential_particular(e: &ConstantCoefficientEquation, factors: &[LinearFactor]) -> PolyResult<Option<Basic>> {
    let mut value: Basic = e.rhs.clone();
    let name: String = free_name("w", &names_in(&[e.rhs.clone(), e.u.clone()]));
    let w: Basic = undefined(&name).apply(e.variables.clone())?;
    let gradient: Vec<Basic> = e.variables.iter().map(|v| diff(&w, v)).collect::<PolyResult<_>>()?;
    for f in factors {
        for _ in 0..f.multiplicity {
            let transport: Basic = combination(&f.a, &gradient)?;
            let operator: Basic = add(&[transport, mul(&[f.c.clone(), w.clone()])?, neg(&value)?])?;
            let solutions: Vec<Basic> = pdsolve_first_order(&operator, &w, None)?;
            let Some(solution) = solutions.first().filter(|s| s.args()[0] == w) else {
                return Ok(None);
            };
            let general: &Basic = &solution.args()[1];
            let functions: Vec<Basic> = applied_functions(general)
                .into_iter()
                .filter(|g| !same_function(g, &w))
                .collect();
            value = replaced(general, &at_zero(&functions))?;
        }
    }
    Ok(Some(value))
}
