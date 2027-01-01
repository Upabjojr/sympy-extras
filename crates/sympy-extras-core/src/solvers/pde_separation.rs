//! Port of `sympy_extras/solvers/pde_separation.py`: separation of variables
//! for partial differential equations.
//!
//! *Multiplicative separation* ([`separate_variables`]): the ansatz `u = X(x)
//! V(y, ...)` turns a linear homogeneous equation divided by `u` into `sum
//! c_ij (X^(i)/X)(V_j/V)`; it separates when there are no mixed derivatives and
//! a multiplier `m` (one over the coefficient of a derivative, or 1) makes the
//! coefficients of the `X` terms depend on `x` alone, those of the `V` terms on
//! the other variables alone and the coefficient of `u` a sum of such parts
//! (checked by differentiation). With the separation constant `lambda`, the
//! separated equations are `sum_i m c_i0 X^(i) + (f_0 + lambda) X = 0` and
//! `sum_j m c_0j V_j + (g_0 - lambda) V = 0`, and the second is separated again
//! for more variables. *Additive separation* (`kind='sum'`), `u = X(x) + V(y,
//! ...)`, applies to equations (also nonlinear) which become `f(x, X', ...) +
//! g(y, V_y, ...) = 0`.
//!
//! [`product_solutions`] solves the separated ordinary differential equations
//! with [`crate::solvers::ode::solve_ode`] (generic in `lambda`, with the cases
//! of its isolated values, `lambda = 0` for `X'' + lambda X = 0`, as the ODE
//! solver gives them) and returns the products. No series of eigenfunctions is
//! formed: that needs boundary data.
//!
//! SymPy's `pde_separate` (`sympy/solvers/pde.py`) returns the two sides of a
//! separated equation; here the separated equations themselves, with the
//! constant, are returned.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::basic::Basic;
use crate::error::PolyResult;
use crate::solvers::names::{constants_in, free_name, name_of, names_in};
use crate::solvers::pde_common::{
    add, as_zero, attempt, check_explicit, derivative_node, derivatives_of, diff, diff_counts, div, dummy, eq, expand,
    free_of_any, has_any, has_function, is_zero, is_zero_node, lookup, mul, neg, nonzero_counts, replaced,
    settings_timeout, simplified, sub, symbol, terms_of, undefined, value_error, variable_count, JetEquation,
    MultiIndex, Rule, R,
};

/// The kind of a separation: a product or a sum of functions of one variable
/// (`'product'`, `'sum'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeparationKind {
    Product,
    Sum,
}

impl SeparationKind {
    /// The kind of its name; `Value` for another one.
    pub fn from_name(name: &str) -> PolyResult<SeparationKind> {
        match name {
            "product" => Ok(SeparationKind::Product),
            "sum" => Ok(SeparationKind::Sum),
            _ => Err(value_error("kind must be 'product' or 'sum'".to_string())),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SeparationKind::Product => "product",
            SeparationKind::Sum => "sum",
        }
    }
}

/// A separation of variables (`Separation`).
#[derive(Debug, Clone)]
pub struct Separation {
    pub kind: SeparationKind,
    /// The factors (or terms) of the ansatz, one per variable.
    pub functions: Vec<Basic>,
    /// The separation constants, one less than the functions.
    pub constants: Vec<Basic>,
    /// The separated ordinary differential equations (`= 0`), the `k`-th in
    /// `functions[k]`.
    pub equations: Vec<Basic>,
    /// The product (or the sum) of the functions.
    pub ansatz: Basic,
}

impl Separation {
    pub fn new(
        kind: SeparationKind,
        functions: Vec<Basic>,
        constants: Vec<Basic>,
        equations: Vec<Basic>,
    ) -> PolyResult<Separation> {
        let ansatz: Basic = match kind {
            SeparationKind::Product => mul(&functions)?,
            SeparationKind::Sum => add(&functions)?,
        };
        Ok(Separation {
            kind,
            functions,
            constants,
            equations,
            ansatz,
        })
    }

    /// (`__repr__`)
    pub fn repr(&self) -> String {
        let list = |items: &[Basic]| {
            let shown: Vec<String> = items.iter().map(Basic::to_string).collect();
            format!("[{}]", shown.join(", "))
        };
        format!(
            "Separation({}, {}, {})",
            self.ansatz,
            list(&self.constants),
            list(&self.equations)
        )
    }
}

/// The name of the function of a variable: the name capitalized (`R` for `r`,
/// `Theta` for `theta`), `default` when that is taken or no different
/// (`_capital`).
fn capital(name: &str, default: &str, taken: &BTreeSet<String>) -> String {
    let mut letters = name.chars();
    let capital: String = match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => String::new(),
    };
    if capital != name && !taken.contains(&capital) {
        capital
    } else {
        default.to_string()
    }
}

/// `f` itself or its derivative (`_derivative`).
fn derivative_of(f: &Basic, counts: &[(Basic, u64)]) -> Basic {
    if counts.is_empty() {
        f.clone()
    } else {
        derivative_node(f, counts)
    }
}

/// `e = f(first) + g(rest)` by its terms (constants to `f`) (`_split_terms`).
fn split_terms(e: &Basic, first: &[Basic], rest: &[Basic]) -> PolyResult<Option<(Basic, Basic)>> {
    let mut f_terms: Vec<Basic> = Vec::new();
    let mut g_terms: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(e)?) {
        if !free_of_any(&term, rest) {
            f_terms.push(term);
        } else if !free_of_any(&term, first) {
            g_terms.push(term);
        } else {
            return Ok(None);
        }
    }
    Ok(Some((add(&f_terms)?, add(&g_terms)?)))
}

/// One step of a separation: the function of the first variable, the one of the
/// others, the constant and the two separated equations.
struct Step {
    first: Basic,
    rest: Basic,
    constant: Basic,
    first_equation: Basic,
    rest_equation: Basic,
}

/// A new name, added to `taken`.
fn take_name(base: &str, taken: &mut BTreeSet<String>) -> String {
    let name: String = free_name(base, taken);
    taken.insert(name.clone());
    name
}

/// Whether a derivative is by the first variable and another one.
fn is_mixed(index: &MultiIndex) -> bool {
    index[0] > 0 && index[1..].iter().any(|m| *m > 0)
}

/// `u = X(x) V(rest)`: the two functions, the constant and the two separated
/// equations (`_separate_product`).
fn separate_product(equation: &Basic, u: &Basic, taken: &mut BTreeSet<String>) -> PolyResult<Option<Step>> {
    let jet = JetEquation::new(equation, u)?;
    let x: &Basic = &jet.variables[0];
    let rest: &[Basic] = &jet.variables[1..];
    let e: Basic = expand(&jet.expression)?;
    let symbols: Vec<Basic> = jet.symbols();
    // linear and homogeneous
    let zeros: Rule = symbols.iter().map(|s| (s.clone(), Basic::zero())).collect();
    if !is_zero_node(&replaced(&e, &zeros)?) {
        return Ok(None);
    }
    let mut coefficients: Vec<(MultiIndex, Basic)> = Vec::new();
    for (index, s) in &jet.jets {
        let c: Basic = diff(&e, s)?;
        if has_any(&c, &symbols) {
            return Ok(None);
        }
        if !is_zero_node(&c) {
            coefficients.push((index.clone(), c));
        }
    }
    // no mixed derivatives between x and the rest
    if coefficients.iter().any(|(index, _)| is_mixed(index)) {
        return Ok(None);
    }
    let x_terms: Vec<(MultiIndex, Basic)> = coefficients.iter().filter(|(i, _)| i[0] > 0).cloned().collect();
    let rest_terms: Vec<(MultiIndex, Basic)> = coefficients
        .iter()
        .filter(|(i, _)| i[1..].iter().any(|m| *m > 0))
        .cloned()
        .collect();
    let Some(highest) = x_terms.iter().map(|(i, _)| i[0]).max() else {
        return Ok(None);
    };
    if rest_terms.is_empty() {
        return Ok(None);
    }
    let c0: Basic = lookup(&coefficients, &vec![0; jet.variables.len()])
        .cloned()
        .unwrap_or_else(Basic::zero);
    // the multipliers: one over the coefficient of the highest derivative by x,
    // over those of the other variables, over the other ones by x, and 1
    let mut candidates: Vec<Basic> = Vec::new();
    let of_highest = x_terms.iter().filter(|(i, _)| i[0] == highest);
    let of_others = x_terms.iter().filter(|(i, _)| i[0] != highest);
    for (_, c) in of_highest.chain(&rest_terms).chain(of_others) {
        candidates.push(div(&Basic::one(), c)?);
    }
    candidates.push(Basic::one());
    let scaled = |m: &Basic, terms: &[(MultiIndex, Basic)]| -> PolyResult<Vec<(MultiIndex, Basic)>> {
        terms
            .iter()
            .map(|(index, c)| Ok((index.clone(), simplified(&mul(&[m.clone(), c.clone()])?)?)))
            .collect()
    };
    let only_x: &[Basic] = std::slice::from_ref(x);
    for m in candidates {
        let scaled_x = scaled(&m, &x_terms)?;
        let scaled_rest = scaled(&m, &rest_terms)?;
        if scaled_x.iter().any(|(_, c)| free_of_any(c, rest)) || scaled_rest.iter().any(|(_, c)| free_of_any(c, only_x))
        {
            continue;
        }
        let Some((f0, g0)) = split_terms(&simplified(&mul(&[m, c0.clone()])?)?, only_x, rest)? else {
            continue;
        };
        let x_name: String = take_name(&capital(name_of(x), "X", taken), taken);
        let first: Basic = undefined(&x_name).apply(vec![x.clone()])?;
        let constant: Basic = symbol(&take_name("lambda", taken));
        let mut x_equation: Vec<Basic> = Vec::new();
        for (index, c) in &scaled_x {
            x_equation.push(mul(&[c.clone(), derivative_node(&first, &[(x.clone(), index[0])])])?);
        }
        x_equation.push(mul(&[add(&[f0, constant.clone()])?, first.clone()])?);
        let base: String = match rest {
            [only] => capital(name_of(only), "T", taken),
            _ => "V".to_string(),
        };
        let other: Basic = undefined(&take_name(&base, taken)).apply(rest.to_vec())?;
        let mut rest_equation: Vec<Basic> = Vec::new();
        for (index, c) in &scaled_rest {
            rest_equation.push(mul(&[
                c.clone(),
                derivative_node(&other, &nonzero_counts(rest, &index[1..])),
            ])?);
        }
        rest_equation.push(mul(&[sub(&g0, &constant)?, other.clone()])?);
        return Ok(Some(Step {
            first,
            rest: other,
            constant,
            first_equation: add(&x_equation)?,
            rest_equation: add(&rest_equation)?,
        }));
    }
    Ok(None)
}

/// `u = X(x) + V(rest)` (`_separate_sum`).
fn separate_sum(equation: &Basic, u: &Basic, taken: &mut BTreeSet<String>) -> PolyResult<Option<Step>> {
    let jet = JetEquation::new(equation, u)?;
    let x: &Basic = &jet.variables[0];
    let rest: &[Basic] = &jet.variables[1..];
    if jet.jets.iter().any(|(index, _)| is_mixed(index)) || jet.expression.has(jet.unknown()) {
        return Ok(None);
    }
    let of_x: Vec<&(MultiIndex, Basic)> = jet.jets.iter().filter(|(index, _)| index[0] > 0).collect();
    let of_rest: Vec<&(MultiIndex, Basic)> = jet
        .jets
        .iter()
        .filter(|(index, _)| index[1..].iter().any(|m| *m > 0))
        .collect();
    let x_symbols: Vec<Basic> = of_x.iter().map(|(_, s)| s.clone()).collect();
    let rest_symbols: Vec<Basic> = of_rest.iter().map(|(_, s)| s.clone()).collect();
    let mut first_symbols: Vec<Basic> = x_symbols.clone();
    first_symbols.push(x.clone());
    let mut other_symbols: Vec<Basic> = rest_symbols.clone();
    other_symbols.extend(rest.iter().cloned());
    let Some((f, g)) = split_terms(&jet.expression, &first_symbols, &other_symbols)? else {
        return Ok(None);
    };
    if !free_of_any(&f, &x_symbols) || !free_of_any(&g, &rest_symbols) {
        return Ok(None);
    }
    let x_name: String = take_name(&capital(name_of(x), "X", taken), taken);
    let first: Basic = undefined(&x_name).apply(vec![x.clone()])?;
    let base: String = match rest {
        [only] => capital(name_of(only), "V", taken),
        _ => "V".to_string(),
    };
    let other: Basic = undefined(&take_name(&base, taken)).apply(rest.to_vec())?;
    let constant: Basic = symbol(&take_name("lambda", taken));
    let rule_x: Rule = of_x
        .iter()
        .map(|(index, s)| (s.clone(), derivative_of(&first, &[(x.clone(), index[0])])))
        .collect();
    let rule_rest: Rule = of_rest
        .iter()
        .map(|(index, s)| (s.clone(), derivative_of(&other, &nonzero_counts(rest, &index[1..]))))
        .collect();
    Ok(Some(Step {
        first,
        rest: other,
        first_equation: add(&[replaced(&f, &rule_x)?, constant.clone()])?,
        rest_equation: sub(&replaced(&g, &rule_rest)?, &constant)?,
        constant,
    }))
}

/// The separation of the variables of a partial differential equation into
/// ordinary differential equations, `None` when it does not separate (see the
/// module) (`separate_variables`).
pub fn separate_variables(equation: &Basic, u: &Basic, kind: SeparationKind) -> PolyResult<Option<Separation>> {
    let mut current_equation: Basic = as_zero(equation)?;
    let mut current: Basic = u.clone();
    let mut taken = names_in(&[current_equation.clone(), u.clone()]);
    let mut functions: Vec<Basic> = Vec::new();
    let mut constants: Vec<Basic> = Vec::new();
    let mut equations: Vec<Basic> = Vec::new();
    loop {
        let found: Option<Step> = match kind {
            SeparationKind::Product => separate_product(&current_equation, &current, &mut taken)?,
            SeparationKind::Sum => separate_sum(&current_equation, &current, &mut taken)?,
        };
        let Some(step) = found else {
            return Ok(None);
        };
        functions.push(step.first);
        constants.push(step.constant);
        equations.push(step.first_equation);
        if step.rest.args().len() == 1 {
            functions.push(step.rest);
            equations.push(step.rest_equation);
            return Separation::new(kind, functions, constants, equations).map(Some);
        }
        current_equation = step.rest_equation;
        current = step.rest;
    }
}

/// The product solutions of a separable linear equation: the separated ordinary
/// differential equations solved (with the cases of the isolated values of the
/// separation constants) and multiplied, verified by substitution; empty when
/// the equation does not separate or an ordinary differential equation is not
/// solved (`product_solutions`).
pub fn product_solutions(equation: &Basic, u: &Basic) -> PolyResult<Vec<Basic>> {
    let Some(separation) = separate_variables(equation, u, SeparationKind::Product)? else {
        return Ok(Vec::new());
    };
    let timeout = settings_timeout();
    let zero_form: Basic = as_zero(equation)?;
    let mut taken = names_in(&[zero_form.clone(), u.clone()]);
    let mut factors: Vec<Basic> = Vec::new();
    let mut count: usize = 0;
    for (f, ode) in separation.functions.iter().zip(&separation.equations) {
        let found: Option<Vec<Basic>> = attempt(timeout, || {
            crate::solvers::ode::solve_ode(ode, f, 2, true, timeout, true, None, true)
        })?;
        let found: Vec<Basic> = found.unwrap_or_default();
        let Some(solution) = found.first() else {
            return Ok(Vec::new());
        };
        let rhs: &Basic = &solution.args()[1];
        if solution.args()[0] != *f || has_function(rhs, f) {
            return Ok(Vec::new());
        }
        let mut constants: Vec<Basic> = constants_in(rhs);
        constants.sort_by_key(|c| name_of(c)[1..].parse::<u64>().unwrap_or(u64::MAX));
        // (all at once: a new name may be that of a constant not renamed yet)
        let mut rename: Rule = Vec::new();
        for c in constants {
            count += 1;
            rename.push((c, symbol(&take_name(&format!("C{}", count), &mut taken))));
        }
        factors.push(replaced(rhs, &rename)?);
    }
    let mut product: Basic = Basic::one();
    for factor in &factors {
        product = mul(&[product, factor.clone()])?;
    }
    if check_explicit(equation, u, &product, None)? {
        return Ok(vec![eq(u, &product)]);
    }
    // (a product of cases, r**sqrt(-lambda) in one, which the substitution does
    // not simplify to zero: the separation itself is checked, and each factor in
    // its own equation)
    if !separation_holds(&zero_form, u, &separation)? {
        return Ok(Vec::new());
    }
    for ((f, ode), factor) in separation.functions.iter().zip(&separation.equations).zip(&factors) {
        if crate::solvers::ode::check_ode_solution(ode, &eq(f, factor), f, timeout, true)? != Some(true) {
            return Ok(Vec::new());
        }
    }
    Ok(vec![eq(u, &product)])
}

/// Whether the equation at `u = X(x) V(y) ...` vanishes once the highest
/// derivative of each function is replaced by its value from its separated
/// equation (an exact check of the separation) (`_separation_holds`).
fn separation_holds(equation: &Basic, u: &Basic, separation: &Separation) -> PolyResult<bool> {
    let mut rule: Rule = vec![(u.clone(), separation.ansatz.clone())];
    for d in derivatives_of(equation, u) {
        let value: Basic = diff_counts(&separation.ansatz, &variable_count(&d)?)?;
        rule.push((d, value));
    }
    let mut substituted: Basic = replaced(equation, &rule)?;
    for (f, ode) in separation.functions.iter().zip(&separation.equations) {
        let mut order: Option<u64> = None;
        for d in derivatives_of(ode, f) {
            let total: u64 = variable_count(&d)?.iter().map(|(_, m)| *m).sum();
            order = order.max(Some(total));
        }
        let Some(order) = order else {
            return Ok(false);
        };
        let highest: Basic = derivative_node(f, &[(f.args()[0].clone(), order)]);
        let h: Basic = dummy("h");
        let linear: Basic = replaced(ode, &[(highest.clone(), h.clone())])?;
        let coefficient: Basic = diff(&linear, &h)?;
        if is_zero_node(&coefficient) || coefficient.has(&h) {
            return Ok(false);
        }
        let rest: Basic = replaced(&linear, &[(h, Basic::zero())])?;
        substituted = replaced(&substituted, &[(highest, div(&neg(&rest)?, &coefficient)?)])?;
    }
    is_zero(&substituted, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_the_separated_functions() {
        let taken: BTreeSet<String> = ["R".to_string()].into_iter().collect();
        assert_eq!(capital("theta", "T", &taken), "Theta");
        assert_eq!(capital("r", "X", &taken), "X");
        assert_eq!(capital("X1", "T", &taken), "T");
    }
}
