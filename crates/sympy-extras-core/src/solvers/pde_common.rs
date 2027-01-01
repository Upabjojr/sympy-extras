//! Port of `sympy_extras/solvers/pde_common.py`: the steps which the solvers
//! of partial differential equations share.
//!
//! An equation in an unknown `u(x_1, ..., x_n)` (the arguments distinct
//! symbols) is written with symbols for `u` and its derivatives
//! ([`JetEquation`]); the arbitrary functions of a general solution get names
//! which the equation does not use ([`arbitrary_functions`]); a solution is
//! checked by substitution ([`check_explicit`], through
//! [`crate::solvers::pde::check_pde_solution`], and [`check_implicit`] for a
//! relation `G(x, u) = 0` of a first order equation, by implicit
//! differentiation).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::error::{PolyError, PolyResult};
use crate::numbers::rat;
use crate::solvers::names::{free_name, name_of, names_in};
use crate::solvers::undefinedpartials::UndefinedPartials;

/// A fallible expression.
pub(crate) type R = PolyResult<Basic>;
/// A time limit in seconds, `None` without limit.
pub(crate) type Timeout = Option<f64>;
/// The orders of differentiation in the independent variables.
pub type MultiIndex = Vec<u64>;
/// The substitution of a `dict[Basic, Basic]`, in the order of its insertion.
pub(crate) type Rule = Vec<(Basic, Basic)>;

// ---------------------------------------------------------------------------
// the operations of the core, shared by the modules `pde_*`

pub(crate) fn int(n: i64) -> Basic {
    Basic::int(n)
}
pub(crate) fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
pub(crate) fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
pub(crate) fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
pub(crate) fn sqrt(a: &Basic) -> R {
    pow(a, &Basic::half())
}
pub(crate) fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
pub(crate) fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
pub(crate) fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
/// The derivative by one variable (`diff(e, x)`).
pub(crate) fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
/// The derivative by variables with their orders (`diff(e, (x, n), ...)`).
pub(crate) fn diff_counts(e: &Basic, counts: &[(Basic, u64)]) -> R {
    crate::core::function::diff(e, counts)
}
/// The unevaluated `Derivative(e, (x, n), ...)`.
pub(crate) fn derivative_node(e: &Basic, counts: &[(Basic, u64)]) -> Basic {
    crate::core::function::derivative_node(e, counts)
}
pub(crate) fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
pub(crate) fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
pub(crate) fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
pub(crate) fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
pub(crate) fn symbol(name: &str) -> Basic {
    crate::core::symbol::Symbol::new(name, &[]).0
}
pub(crate) fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
/// The undefined function `Function(name)`.
pub(crate) fn undefined(name: &str) -> Arc<UndefinedFunction> {
    Arc::new(UndefinedFunction::new(name, None, &[]))
}
/// The unevaluated equation `Eq(a, b)`.
pub(crate) fn eq(a: &Basic, b: &Basic) -> Basic {
    crate::core::relational::rel(RelOp::Eq, a, b)
}
pub(crate) fn is_eq(e: &Basic) -> bool {
    matches!(e.head(), Head::Relational(RelOp::Eq))
}
pub(crate) fn is_zero_node(e: &Basic) -> bool {
    *e == Basic::zero()
}
/// Whether one of the `patterns` occurs in `e` (`e.has(*patterns)`).
pub(crate) fn has_any(e: &Basic, patterns: &[Basic]) -> bool {
    !patterns.is_empty() && e.preorder().iter().any(|n| patterns.contains(n))
}
/// Whether one of `symbols` is free in `e` (`e.free_symbols & set(symbols)`).
pub(crate) fn free_of_any(e: &Basic, symbols: &[Basic]) -> bool {
    e.free_symbols().iter().any(|s| symbols.contains(s))
}
pub(crate) fn terms_of(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
pub(crate) fn factors_of(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
pub(crate) fn attempt<T>(timeout: Timeout, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout, f)
}
/// The time limit of the settings.
pub(crate) fn settings_timeout() -> Timeout {
    crate::settings::settings().timeout
}
/// `settings.timeout if timeout is None else timeout`.
pub(crate) fn limit(timeout: Timeout) -> Timeout {
    timeout.or_else(settings_timeout)
}
pub(crate) fn value_error(message: String) -> PolyError {
    PolyError::Value(message)
}
pub(crate) fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}
/// `e` simplified within the time limit, `e` itself when it is not
/// (`_simplified`, `_tidy`).
pub(crate) fn simplified(e: &Basic) -> R {
    Ok(attempt(settings_timeout(), || simplify(e))?.unwrap_or_else(|| e.clone()))
}
/// An optional value of a step where Python catches `BasePolynomialError`.
pub(crate) fn polynomial<T>(found: PolyResult<T>) -> PolyResult<Option<T>> {
    match found {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Polys(..)) => Ok(None),
        Err(e) => Err(e),
    }
}
/// The value of `key` in an association list.
pub(crate) fn lookup<'a, K: PartialEq, V>(items: &'a [(K, V)], key: &K) -> Option<&'a V> {
    items.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}
/// `itertools.combinations_with_replacement(range(n), d)`.
pub(crate) fn combinations_with_replacement(n: usize, d: usize) -> Vec<Vec<usize>> {
    let mut result: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..d {
        let mut longer: Vec<Vec<usize>> = Vec::new();
        for c in &result {
            for i in c.last().copied().unwrap_or(0)..n {
                let mut next: Vec<usize> = c.clone();
                next.push(i);
                longer.push(next);
            }
        }
        result = longer;
    }
    result
}
/// The products of degree `d` of the variables, in the order of
/// `combinations_with_replacement`.
pub(crate) fn monomials_of_degree(x: &[Basic], d: usize) -> PolyResult<Vec<Basic>> {
    combinations_with_replacement(x.len(), d)
        .iter()
        .map(|c| mul(&c.iter().map(|i| x[*i].clone()).collect::<Vec<Basic>>()))
        .collect()
}

// ---------------------------------------------------------------------------
// the port

/// An error for a value which is no expression.
fn expression(e: &Basic, message: &str) -> PolyResult<()> {
    if crate::core::logic::is_boolean(e) || matches!(e.head(), Head::Tuple) || crate::sets::sets::is_set(e) {
        return Err(PolyError::Type(format!("{}, got {}", message, e)));
    }
    Ok(())
}

/// `lhs - rhs` of an equation, or the expression itself (`as_zero`).
pub fn as_zero(equation: &Basic) -> R {
    if is_eq(equation) {
        return sub(&equation.args()[0], &equation.args()[1]);
    }
    expression(equation, "an equation or an expression is expected")?;
    Ok(equation.clone())
}

/// `e` with the keys of `rule` replaced, the rebuilt nodes evaluated (SymPy's
/// `xreplace`) (`replaced`).
pub fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    let result: Basic = crate::core::function::xreplace_evaluated(e, &map)?;
    expression(&result, "expected an expression")?;
    Ok(result)
}

/// Whether `e` is proved zero: by the native `simplify` within the time limit
/// (the derivatives of undefined functions at compound arguments written in
/// one form first); `false` when not proved (`is_zero`).
pub fn is_zero(e: &Basic, timeout: Timeout) -> PolyResult<bool> {
    if is_zero_node(e) {
        return Ok(true);
    }
    let partials = UndefinedPartials::new();
    let result: Option<Basic> = attempt(limit(timeout), || simplify(&partials.forward(e)?))?;
    Ok(result.is_some_and(|r| is_zero_node(&r)))
}

/// Whether `a` and `b` are applications of the same undefined function.
pub(crate) fn same_function(a: &Basic, b: &Basic) -> bool {
    match (a.head(), b.head()) {
        (Head::Undefined(f), Head::Undefined(g)) => f == g,
        _ => false,
    }
}

/// The name of the undefined function of an application.
pub(crate) fn function_name(f: &Basic) -> String {
    match f.head() {
        Head::Undefined(g) => g.name.clone(),
        _ => f.to_string(),
    }
}

/// The applications of undefined functions in `e`, each once
/// (`e.atoms(AppliedUndef)`).
pub(crate) fn applied_functions(e: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Undefined(_))))
}

/// The derivatives of `f` itself in `e`, each once.
pub(crate) fn derivatives_of(e: &Basic, f: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Derivative) && n.args()[0] == *f
    }))
}

/// The variables of a derivative with their integer orders
/// (`variable_count`); `Value` for a derivative of symbolic order.
pub(crate) fn variable_count(d: &Basic) -> PolyResult<Vec<(Basic, u64)>> {
    if crate::core::function::has_symbolic_order(d) {
        return Err(value_error(format!("{} has a symbolic order of differentiation", d)));
    }
    Ok(crate::core::function::derivative_counts(d))
}

/// An equation in `u(x_1, ..., x_n)` with symbols for `u` and its derivatives
/// (`JetEquation`).
#[derive(Debug, Clone)]
pub struct JetEquation {
    /// The unknown.
    pub u: Basic,
    /// Its arguments, the independent variables.
    pub variables: Vec<Basic>,
    /// The equation (`= 0`) with `u` and every derivative of `u` replaced by
    /// the symbols of `jets`.
    pub expression: Basic,
    /// The multi-index of each derivative (`(0, ..., 0)` for `u`) with its
    /// symbol.
    pub jets: Vec<(MultiIndex, Basic)>,
    /// The order of the equation.
    pub order: u64,
}

impl JetEquation {
    pub fn new(equation: &Basic, u: &Basic) -> PolyResult<JetEquation> {
        let variables: Vec<Basic> = u.args().to_vec();
        let distinct: BTreeSet<&Basic> = variables.iter().collect();
        if !matches!(u.head(), Head::Undefined(_))
            || variables.is_empty()
            || !variables.iter().all(Basic::is_symbol)
            || distinct.len() != variables.len()
        {
            return Err(value_error(format!(
                "the unknown must be a function of distinct symbols, got {}",
                u
            )));
        }
        let e: Basic = as_zero(equation)?;
        let taken = names_in(&[e.clone(), u.clone()]);
        let mut jets: Vec<(MultiIndex, Basic)> = Vec::new();
        let mut rule: Rule = Vec::new();
        for d in derivatives_of(&e, u) {
            let mut index: MultiIndex = vec![0; variables.len()];
            for (v, m) in variable_count(&d)? {
                let Some(i) = variables.iter().position(|w| *w == v) else {
                    return Err(value_error(format!(
                        "a derivative by {}, which is no argument of {}",
                        v, u
                    )));
                };
                index[i] += m;
            }
            let s: Basic = match lookup(&jets, &index) {
                Some(s) => s.clone(),
                None => {
                    let digits: String = index.iter().map(u64::to_string).collect();
                    let s: Basic = dummy(&free_name(&format!("u_{}", digits), &taken));
                    jets.push((index, s.clone()));
                    s
                }
            };
            rule.push((d, s));
        }
        let unknown: Basic = dummy(&free_name("U", &taken));
        jets.push((vec![0; variables.len()], unknown.clone()));
        rule.push((u.clone(), unknown));
        let expression: Basic = replaced(&e, &rule)?;
        if has_function(&expression, u) {
            return Err(value_error(format!(
                "the unknown occurs at other arguments or under a derivative of a compound expression in {}",
                e
            )));
        }
        let order: u64 = jets.iter().map(|(index, _)| index.iter().sum()).max().unwrap_or(0);
        Ok(JetEquation {
            u: u.clone(),
            variables,
            expression,
            jets,
            order,
        })
    }

    /// The symbol of a derivative (`None` when it does not occur) (`jet`).
    pub fn jet(&self, index: &MultiIndex) -> Option<&Basic> {
        lookup(&self.jets, index)
    }

    /// The symbol of the unknown (`U`).
    pub fn unknown(&self) -> &Basic {
        self.jet(&vec![0; self.variables.len()])
            .expect("the symbol of the unknown")
    }

    /// The symbols of `u` and its derivatives (`jets.values()`).
    pub fn symbols(&self) -> Vec<Basic> {
        self.jets.iter().map(|(_, s)| s.clone()).collect()
    }

    /// The symbols of the derivatives of positive order
    /// (`derivative_symbols`).
    pub fn derivative_symbols(&self) -> Vec<Basic> {
        let mut jets: Vec<&(MultiIndex, Basic)> = self.jets.iter().collect();
        jets.sort_by(|a, b| a.0.cmp(&b.0));
        jets.into_iter()
            .filter(|(index, _)| index.iter().sum::<u64>() > 0)
            .map(|(_, s)| s.clone())
            .collect()
    }

    /// The symbols with `u` and its derivatives which they stand for.
    pub(crate) fn back_rule(&self) -> Rule {
        self.jets
            .iter()
            .map(|(index, s)| {
                let counts = nonzero_counts(&self.variables, index);
                let value: Basic = if counts.is_empty() {
                    self.u.clone()
                } else {
                    derivative_node(&self.u, &counts)
                };
                (s.clone(), value)
            })
            .collect()
    }

    /// `e` with the symbols written as `u` and its derivatives (`back`).
    pub fn back(&self, e: &Basic) -> R {
        replaced(e, &self.back_rule())
    }
}

/// The variables with their nonzero orders.
pub(crate) fn nonzero_counts(variables: &[Basic], index: &[u64]) -> Vec<(Basic, u64)> {
    variables
        .iter()
        .cloned()
        .zip(index.iter().copied())
        .filter(|(_, m)| *m > 0)
        .collect()
}

/// `count` undefined functions named `F, G, H, ...`, with names not in `taken`
/// (then `F1, F2, ...`); the names are added to `taken`
/// (`arbitrary_functions`).
pub fn arbitrary_functions(taken: &mut BTreeSet<String>, count: usize) -> Vec<Arc<UndefinedFunction>> {
    let letters = "FGHKLMNPQRSTVW";
    let mut result: Vec<Arc<UndefinedFunction>> = Vec::new();
    for _ in 0..count {
        let name: String = letters
            .chars()
            .map(String::from)
            .find(|c| !taken.contains(c))
            .unwrap_or_else(|| free_name("F", taken));
        taken.insert(name.clone());
        result.push(undefined(&name));
    }
    result
}

/// Whether `u = value` solves the equation (proved by substitution and the
/// native `simplify`) (`check_explicit`).
pub fn check_explicit(equation: &Basic, u: &Basic, value: &Basic, timeout: Timeout) -> PolyResult<bool> {
    crate::solvers::pde::check_pde_solution(&as_zero(equation)?, u, value, limit(timeout))
}

/// Whether the relation `G(x, u) = 0` (`relation` is `G`, an expression in `u`
/// and the variables) defines solutions of a first order equation: the
/// derivatives `u_{x_i} = -G_{x_i}/G_u` are substituted, and the numerator
/// proved zero (`check_implicit`).
pub fn check_implicit(equation: &Basic, u: &Basic, relation: &Basic, timeout: Timeout) -> PolyResult<bool> {
    let jet = JetEquation::new(equation, u)?;
    if jet.order != 1 {
        return Err(value_error(
            "an implicit solution is checked for first order equations only".to_string(),
        ));
    }
    let unknown: &Basic = jet.unknown();
    let g: Basic = replaced(relation, &[(u.clone(), unknown.clone())])?;
    if has_function(&g, u) {
        return Err(value_error(format!(
            "the unknown occurs at other arguments in {}",
            relation
        )));
    }
    let partials = UndefinedPartials::new();
    let g: Basic = partials.forward(&g)?;
    let g_u: Basic = partials.derivative(&g, unknown)?;
    if is_zero(&g_u, timeout)? {
        return Ok(false);
    }
    let mut rule: Rule = Vec::new();
    for (i, v) in jet.variables.iter().enumerate() {
        if let Some(s) = jet.jet(&unit_index(jet.variables.len(), i)) {
            rule.push((s.clone(), div(&neg(&partials.derivative(&g, v)?)?, &g_u)?));
        }
    }
    let residual: Basic = mul(&[replaced(&jet.expression, &rule)?, g_u])?;
    is_zero(&partials.forward(&residual)?, timeout)
}

/// The multi-index of the first derivative by the variable `i` of `n`.
pub(crate) fn unit_index(n: usize, i: usize) -> MultiIndex {
    (0..n).map(|j| u64::from(j == i)).collect()
}

/// The root of `e = 0` for `v` when `v` occurs in one term, under a chain of
/// invertible functions (a constant factor, a power with an exponent free of
/// `v`, an exponential, a logarithm), with the principal branch of each
/// inverse (`None` otherwise). A candidate: the callers verify what they make
/// of it. With `injective`, only when the root is the only one, or the only
/// real one: every step is a logarithm, an exponential, a power `1/n` (whose
/// inverse is the power `n`), never a power `n` with its `n` roots
/// (`isolated_root`).
pub fn isolated_root(e: &Basic, v: &Basic, injective: bool) -> PolyResult<Option<Basic>> {
    let mut lhs: Basic = e.clone();
    let mut rhs: Basic = Basic::zero();
    for _ in 0..20 {
        if lhs == *v {
            return Ok(Some(rhs));
        }
        if lhs.is_add() {
            let dependent: Vec<Basic> = lhs.args().iter().filter(|t| t.has(v)).cloned().collect();
            if dependent.len() != 1 {
                return Ok(None);
            }
            let rest: Basic = sub(&lhs, &dependent[0])?;
            rhs = sub(&rhs, &rest)?;
            lhs = dependent[0].clone();
        } else if lhs.is_mul() {
            let (c, dependent) = crate::core::expr::as_independent(&lhs, v, false)?;
            if c == Basic::one() || is_zero_node(&c) {
                return Ok(None);
            }
            rhs = div(&rhs, &c)?;
            lhs = dependent;
        } else if lhs.is_pow() {
            let (base, exponent) = (lhs.args()[0].clone(), lhs.args()[1].clone());
            if !exponent.has(v) {
                if injective && !odd_power(&exponent) {
                    return Ok(None);
                }
                rhs = pow(&rhs, &div(&Basic::one(), &exponent)?)?;
                lhs = base;
            } else if !base.has(v) {
                rhs = div(&log(&rhs)?, &log(&base)?)?;
                lhs = exponent;
            } else {
                return Ok(None);
            }
        } else if lhs.is_function(Function::Exp) {
            rhs = log(&rhs)?;
            lhs = lhs.args()[0].clone();
        } else if lhs.is_function(Function::Log) {
            rhs = exp(&rhs)?;
            lhs = lhs.args()[0].clone();
        } else {
            return Ok(None);
        }
    }
    Ok(None)
}

/// Whether solving `x^e = r` loses no root: `e = +-1/n` (the principal root
/// `x^{1/n}` is one to one, `x = r^n`), not `x^3 = r` with its three cube
/// roots (`_odd_power`).
fn odd_power(e: &Basic) -> bool {
    e.as_rational()
        .is_some_and(|q| *q.numerator() == *rat(1, 1).numerator() || *q.numerator() == *rat(-1, 1).numerator())
}

/// Whether the function of `u` occurs in `e` (at any arguments)
/// (`has_function`).
pub fn has_function(e: &Basic, u: &Basic) -> bool {
    e.preorder().iter().any(|a| same_function(a, u))
}

/// The symbols sorted by their names (`key=lambda s: s.name`).
pub(crate) fn sorted_by_name(mut symbols: Vec<Basic>) -> Vec<Basic> {
    symbols.sort_by_key(|s| name_of(s).to_string());
    symbols
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combinations_in_the_order_of_itertools() {
        assert_eq!(
            combinations_with_replacement(3, 2),
            vec![
                vec![0, 0],
                vec![0, 1],
                vec![0, 2],
                vec![1, 1],
                vec![1, 2],
                vec![2, 2]
            ]
        );
        assert_eq!(combinations_with_replacement(2, 0), vec![Vec::<usize>::new()]);
    }

    #[test]
    fn arbitrary_functions_avoid_the_taken_names() {
        let mut taken: BTreeSet<String> = ["G".to_string()].into_iter().collect();
        let names = |fs: Vec<Arc<UndefinedFunction>>| fs.iter().map(|f| f.name.clone()).collect::<Vec<String>>();
        assert_eq!(names(arbitrary_functions(&mut taken, 3)), ["F", "H", "K"]);
        assert_eq!(names(arbitrary_functions(&mut taken, 1)), ["L"]);
    }

    #[test]
    fn isolated_root_takes_one_to_one_steps_only() {
        let (x, s) = (symbol("x"), symbol("s"));
        let cube: Basic = sub(&pow(&s, &int(3)).unwrap(), &x).unwrap();
        assert_eq!(isolated_root(&cube, &s, true).unwrap(), None);
        let third: Basic = Basic::from_rational(rat(1, 3));
        let root: Basic = sub(&pow(&s, &third).unwrap(), &x).unwrap();
        assert_eq!(
            isolated_root(&root, &s, true).unwrap(),
            Some(pow(&x, &int(3)).unwrap())
        );
    }

    #[test]
    fn jets_of_an_equation() {
        let (x, y) = (symbol("x"), symbol("y"));
        let u: Basic = undefined("u").apply(vec![x.clone(), y.clone()]).unwrap();
        let e: Basic = add(&[
            diff_counts(&u, &[(x.clone(), 2)]).unwrap(),
            mul(&[x, diff(&u, &y).unwrap()]).unwrap(),
            neg(&u).unwrap(),
        ])
        .unwrap();
        let jet = JetEquation::new(&e, &u).unwrap();
        let mut indices: Vec<MultiIndex> = jet.jets.iter().map(|(i, _)| i.clone()).collect();
        indices.sort();
        assert_eq!(jet.order, 2);
        assert_eq!(indices, vec![vec![0, 0], vec![0, 1], vec![2, 0]]);
        assert_eq!(jet.back(&jet.expression).unwrap(), e);
    }
}
