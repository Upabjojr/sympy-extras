//! Port of `sympy_extras/integrals/conditions.py`: values which hold under
//! a condition on the parameters (`ConditionalValue`), the conditions
//! decided against the assumptions, and the numerical comparisons of the
//! integrators: the sample points of the region of the assumptions
//! (`sample_values`), `numerically_equal` and `numerical_verdict`, with the
//! structure theorem as a second opinion.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::assumptions::ask::ask;
use crate::assumptions::facts::{element, Facts};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::core::function::xreplace_evaluated;
use crate::core::logic::{and_, boolean, or_};
use crate::core::relational as rl;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::random::PyRandom;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
/// Values of symbols.
pub type Values = Vec<(Basic, Basic)>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn rational(p: i64, q: u64) -> Basic {
    Basic::from_rational(Rat::from_parts(Int::from(p), dashu_int::UBig::from(q)))
}
fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}
fn is_false(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}
fn minus(e: &Basic) -> R {
    crate::core::mul::mul(&[int(-1), e.clone()])
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), minus(b)?])
}

/// A value with the condition under which it holds (`ConditionalValue`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConditionalValue {
    pub value: Basic,
    pub condition: Basic,
    /// A value of `elliptic_integral` whose condition leaves out every
    /// isolated value of the parameter at which it is not defined: they need
    /// not be looked for again (`SettledValue`, a subclass in Python).
    pub settled: bool,
}

impl ConditionalValue {
    pub fn new(value: Basic, condition: Basic) -> ConditionalValue {
        ConditionalValue {
            value,
            condition,
            settled: false,
        }
    }

    /// The value multiplied by `factor` (`scaled`).
    pub fn scaled(&self, factor: &Basic) -> PolyResult<ConditionalValue> {
        Ok(ConditionalValue::new(
            crate::core::mul::mul(&[factor.clone(), self.value.clone()])?,
            self.condition.clone(),
        ))
    }

    /// The sum, holding when both conditions do (`add`).
    pub fn add(&self, other: &ConditionalValue) -> PolyResult<ConditionalValue> {
        Ok(ConditionalValue::new(
            crate::core::add::add(&[self.value.clone(), other.value.clone()])?,
            and_(&[self.condition.clone(), other.condition.clone()]),
        ))
    }

    /// The same value under `condition` as well (`with_condition`).
    pub fn with_condition(&self, condition: &Basic) -> ConditionalValue {
        ConditionalValue::new(self.value.clone(), and_(&[self.condition.clone(), condition.clone()]))
    }

    /// The `(value, condition)` pairs of a value which is a `Piecewise` of
    /// cases whose disjunction is the condition (`cases`).
    pub fn cases(&self) -> Option<Vec<(Basic, Basic)>> {
        if !matches!(self.value.head(), Head::Piecewise) {
            return None;
        }
        let pairs: Vec<(Basic, Basic)> = self
            .value
            .args()
            .iter()
            .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
            .collect();
        let conditions: Vec<Basic> = pairs.iter().map(|(_, c)| c.clone()).collect();
        if pairs.iter().any(|(_, c)| is_true(c)) || self.condition != or_(&conditions) {
            return None;
        }
        Some(pairs)
    }

    /// The value where the condition holds, `otherwise` elsewhere
    /// (`as_piecewise`).
    pub fn as_piecewise(&self, otherwise: &Basic) -> R {
        use crate::functions::elementary::piecewise::piecewise;
        if is_true(&self.condition) {
            return Ok(self.value.clone());
        }
        if let Some(mut branches) = self.cases() {
            branches.push((otherwise.clone(), boolean(true)));
            return piecewise(&branches);
        }
        piecewise(&[
            (self.value.clone(), self.condition.clone()),
            (otherwise.clone(), boolean(true)),
        ])
    }

    /// The value under `function(value, condition)` as well, case by case
    /// for a value which is a `Piecewise` of cases (`restricted`).
    pub fn restricted(&self, function: &dyn Fn(&Basic, &Basic) -> R) -> PolyResult<ConditionalValue> {
        use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
        let Some(branches) = self.cases() else {
            return Ok(self.with_condition(&function(&self.value, &self.condition)?));
        };
        let mut conditions: Vec<Basic> = Vec::new();
        let mut pairs: Vec<Basic> = Vec::new();
        for (v, c) in branches {
            let kept: Basic = and_(&[c.clone(), function(&v, &c)?]);
            pairs.push(expr_cond_pair(&v, &kept));
            conditions.push(kept);
        }
        Ok(ConditionalValue::new(piecewise_node(pairs), or_(&conditions)))
    }

    /// `repr`.
    pub fn repr(&self) -> String {
        if is_true(&self.condition) {
            format!("ConditionalValue({})", self.value)
        } else {
            format!("ConditionalValue({}, {})", self.value, self.condition)
        }
    }
}

/// The conditions that no lower parameter of a hypergeometric function of
/// `value` is 0, -1, -2, ...: the function is not defined there, and a
/// factor `1/gamma(nu + 1)`, zero, hides it (the bug: the integral of
/// `x**s*exp(-a*x)*besselj(nu, b*x)` over `(0, oo)` was 0 at `nu = -2`, `s
/// = 5/2`; sympy/sympy#31287; `lower_parameters_defined`).
pub fn lower_parameters_defined(value: &Basic) -> PolyResult<Vec<Basic>> {
    let mut conditions: Vec<Basic> = Vec::new();
    let mut nodes: Vec<Basic> = value.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Hyper)));
    nodes.sort_by_cached_key(crate::core::sorting::sort_key);
    let symbols = value.free_symbols();
    for node in nodes {
        for q in crate::functions::special::hyper::hyper_bq(&node) {
            // (a parameter of the value, not the bound variable of a Subs)
            let free = q.free_symbols();
            if free.is_empty() || !free.is_subset(&symbols) || is(q, Predicate::integer) == Some(false) {
                continue;
            }
            let real: Basic = crate::functions::elementary::complexes::re(q)?;
            if is(&real, Predicate::positive) == Some(true) {
                continue;
            }
            // (q = nu + 1 is an integer when nu is)
            let terms: Vec<Basic> = crate::core::expr::terms_of(q)
                .into_iter()
                .filter(|t| !t.is_integer_value())
                .collect();
            let shifted: Basic = crate::core::add::add(&terms)?;
            let floor: Basic = crate::functions::elementary::integers::floor(&shifted)?;
            let statement: Basic = or_(&[rl::gt(&real, &int(0))?, rl::ne(&shifted, &floor)?]);
            if !is_true(&statement) && !conditions.contains(&statement) {
                conditions.push(statement);
            }
        }
    }
    Ok(conditions)
}

/// The conjuncts of the assumptions which concern the `symbols`, or symbols
/// which other conjuncts relate to them, and those other symbols (sorted by
/// name); the conjuncts of unrelated symbols are left out
/// (`_related_statements`).
fn related_statements(symbols: &[Basic], assumptions: &[Basic]) -> (Vec<Basic>, Vec<Basic>) {
    let parts: Vec<Basic> = assumptions.iter().flat_map(conjuncts).collect();
    let mut related: std::collections::BTreeSet<Basic> = symbols.iter().cloned().collect();
    let mut kept: Vec<bool> = vec![false; parts.len()];
    let mut changed: bool = true;
    while changed {
        changed = false;
        for (i, part) in parts.iter().enumerate() {
            if kept[i] {
                continue;
            }
            let free = part.free_symbols();
            if free.is_empty() || free.iter().any(|s| related.contains(s)) {
                kept[i] = true;
                related.extend(free);
                changed = true;
            }
        }
    }
    let statements: Vec<Basic> = parts
        .into_iter()
        .zip(&kept)
        .filter(|(_, k)| **k)
        .map(|(part, _)| part)
        .collect();
    let mut linked: Vec<Basic> = related.into_iter().filter(|s| !symbols.contains(s)).collect();
    linked.sort_by_key(crate::integrals::antiderivative::symbol_name);
    (statements, linked)
}

pub(crate) fn conjuncts(condition: &Basic) -> Vec<Basic> {
    if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    }
}

/// `condition` without the conjuncts the assumptions settle; `None` when
/// it is refuted (`decide`).
pub fn decide(condition: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    if is_true(condition) {
        return Ok(Some(boolean(true)));
    }
    if is_false(condition) {
        return Ok(None);
    }
    let mut remaining: Vec<Basic> = Vec::new();
    for part in conjuncts(condition) {
        let part_: Basic = settled(&part, assumptions)?;
        match ask(&part_, assumptions, None)? {
            Some(false) => return Ok(None),
            None => remaining.push(part_),
            Some(true) => {}
        }
    }
    if remaining.len() > 1 && ask(&and_(&remaining), assumptions, None)? == Some(false) {
        // (each can hold, all of them together cannot: the bug: exp(-a*t)*log(t) over (-oo, oo) had a value for
        // (a > 0) & (a < 0))
        return Ok(None);
    }
    Ok(Some(and_(&remaining)))
}

fn settled(part: &Basic, assumptions: &[Basic]) -> R {
    if matches!(part.head(), Head::Or) {
        let alternatives: Vec<Basic> = part
            .args()
            .iter()
            .map(|a| settled(a, assumptions))
            .collect::<PolyResult<_>>()?;
        if alternatives.iter().any(is_true) {
            return Ok(boolean(true));
        }
        return Ok(or_(&alternatives));
    }
    if matches!(part.head(), Head::And) {
        let parts: Vec<Basic> = part
            .args()
            .iter()
            .map(|a| settled(a, assumptions))
            .collect::<PolyResult<_>>()?;
        let mut kept: Vec<Basic> = Vec::new();
        for c in parts {
            let verdict: Option<bool> = if is_true(&c) {
                Some(true)
            } else {
                ask(&c, assumptions, None)?
            };
            if verdict != Some(true) {
                kept.push(c);
            }
        }
        return Ok(if kept.is_empty() { boolean(true) } else { and_(&kept) });
    }
    canonical(&real_form(part, assumptions)?)
}

fn inequality(b: &Basic) -> Option<RelOp> {
    match b.head() {
        Head::Relational(op) if matches!(op, RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge) => Some(*op),
        _ => None,
    }
}

fn relation(op: RelOp, lhs: &Basic, rhs: &Basic) -> R {
    match op {
        RelOp::Lt => rl::lt(lhs, rhs),
        RelOp::Le => rl::le(lhs, rhs),
        RelOp::Gt => rl::gt(lhs, rhs),
        RelOp::Ge => rl::ge(lhs, rhs),
        _ => Err(PolyError::Type(format!("expected an inequality, got {:?}", op))),
    }
}

/// The parts of a sum independent of the symbols and the rest
/// (`as_independent(*symbols, as_Add=True)`).
fn independent_terms(e: &Basic, symbols: &[Basic]) -> PolyResult<(Basic, Basic)> {
    let depends = |t: &Basic| t.free_symbols().iter().any(|s| symbols.contains(s));
    if !e.is_add() {
        return Ok(if depends(e) {
            (int(0), e.clone())
        } else {
            (e.clone(), int(0))
        });
    }
    let free: Vec<Basic> = e.args().iter().filter(|a| !depends(a)).cloned().collect();
    let dependent: Vec<Basic> = e.args().iter().filter(|a| depends(a)).cloned().collect();
    Ok((crate::core::add::add(&free)?, crate::core::add::add(&dependent)?))
}

/// An inequality with the constant of its left side moved to the right
/// (`canonical`).
pub fn canonical(condition: &Basic) -> R {
    if let Some(op) = inequality(condition) {
        let lhs: &Basic = &condition.args()[0];
        if lhs.is_add() {
            let syms: Vec<Basic> = lhs.free_symbols().into_iter().collect();
            let (constant, rest) = independent_terms(lhs, &syms)?;
            if constant != int(0) {
                return relation(op, &rest, &sub(&condition.args()[1], &constant)?);
            }
        }
    }
    Ok(condition.clone())
}

fn is_real(e: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(is(e, Predicate::extended_real) == Some(true)
        || ask(&element(e, &crate::sets::sets::reals())?, assumptions, None)? == Some(true))
}

fn has_re_im(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(Function::Re | Function::Im)))
}

pub(crate) fn real_part(e: &Basic, assumptions: &[Basic]) -> R {
    use crate::functions::elementary::complexes::re;
    let part: Basic = re(e)?;
    if !has_re_im(&part) {
        return Ok(part);
    }
    let mut syms: Vec<Basic> = e.free_symbols().into_iter().collect();
    syms.sort_by_key(crate::core::symbol::name_key);
    let mut replacement: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for p in syms {
        let real: bool = is(&p, Predicate::extended_real) == Some(true)
            || ask(&element(&p, &crate::sets::sets::reals())?, assumptions, None)? == Some(true);
        if real {
            let name: String = match p.head() {
                Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
                _ => p.to_string(),
            };
            let d: Basic = crate::core::symbol::Dummy::new(&name, &[(Predicate::real, true)]).0;
            replacement.insert(p.clone(), d.clone());
            back.insert(d, p);
        }
    }
    if replacement.is_empty() {
        return Ok(part);
    }
    let substituted: Basic = xreplace_evaluated(e, &replacement)?;
    xreplace_evaluated(&re(&substituted)?, &back)
}

/// The cases of a `Piecewise` with the conditions on the argument of an odd
/// negative power of a real parameter, `Abs(arg(1/a)) < pi`, as the relation
/// `a > 0`: `1/a` has the sign of `a` and is not known real (`a` can be
/// zero), so that [`real_form`] leaves it. For the result of an integral
/// alone: the methods work on the forms which the condition gives them (the
/// bug: with the relation in its place `log(t**2 + a)/(t**2 + b)` over `(0,
/// oo)` lost the value which holds for a negative `a` as well)
/// (`without_reciprocals`).
pub fn without_reciprocals(value: &Basic, assumptions: &[Basic]) -> R {
    if !matches!(value.head(), Head::Piecewise) {
        return Ok(value.clone());
    }
    let on_reciprocal = |node: &Basic| -> OptR {
        let op: RelOp = match inequality(node) {
            Some(op) if matches!(op, RelOp::Lt | RelOp::Le) => op,
            _ => return Ok(None),
        };
        let lhs: &Basic = &node.args()[0];
        if !(lhs.is_function(Function::Abs) && lhs.args()[0].is_function(Function::Arg)) {
            return Ok(None);
        }
        let e: &Basic = &lhs.args()[0].args()[0];
        if !e.is_pow() || !e.args()[1].is_integer_value() {
            return Ok(None);
        }
        let exponent: Int = match e.args()[1].as_rational() {
            Some(value) => crate::numbers::numer(value),
            None => return Ok(None),
        };
        if exponent >= Int::ZERO || (&exponent % Int::from(2)).is_zero() || !is_real(&e.args()[0], assumptions)? {
            return Ok(None);
        }
        let direct: Basic =
            crate::functions::elementary::complexes::abs_(&crate::functions::elementary::argument::arg(&e.args()[0])?)?;
        let written: Basic = real_form(&relation(op, &direct, &node.args()[1])?, assumptions)?;
        if written.preorder().iter().any(|n| n.is_function(Function::Arg)) {
            return Ok(None);
        }
        Ok(Some(written))
    };
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in value.preorder() {
        if matches!(node.head(), Head::Relational(_)) && !rule.contains_key(&node) {
            if let Some(written) = on_reciprocal(&node)? {
                rule.insert(node, written);
            }
        }
    }
    // (Python's xreplace: the rebuilt nodes are not evaluated)
    Ok(if rule.is_empty() {
        value.clone()
    } else {
        value.xreplace(&rule)
    })
}

/// A condition `Abs(arg(e)) < c` rewritten for a real `e` (`real_form`).
pub fn real_form(condition: &Basic, assumptions: &[Basic]) -> R {
    let op: Option<RelOp> = inequality(condition);
    let lhs: &Basic = match condition.args().first() {
        Some(l) => l,
        None => return Ok(condition.clone()),
    };
    if !(matches!(op, Some(RelOp::Lt | RelOp::Le))
        && matches!(lhs.head(), Head::Function(Function::Abs))
        && matches!(lhs.args()[0].head(), Head::Function(Function::Arg)))
    {
        return Ok(condition.clone());
    }
    let e: Basic = lhs.args()[0].args()[0].clone();
    let bound: Basic = condition.args()[1].clone();
    let pi: Basic = Basic::pi();
    if bound == int(0) {
        // |arg e| <= 0: the argument is zero, e is positive (the bug: the condition Abs(arg(a**(-2))) <= 0 of the
        // Meijer G-function theorems was left as it was for a real a, and a positive one)
        if op == Some(RelOp::Lt) {
            return Ok(boolean(false));
        }
        if is(&e, Predicate::positive) == Some(true) {
            return Ok(boolean(true));
        }
        if positive(&e, assumptions)? {
            // (positive wherever it is defined and not zero)
            let mut parts: Vec<Basic> = Vec::new();
            for u in vanishing_factors(&e, assumptions)? {
                parts.push(rl::ne(&u, &int(0))?);
            }
            return Ok(and_(&parts));
        }
        if is_real(&e, assumptions)? {
            return rl::gt(&e, &int(0));
        }
        return Ok(condition.clone());
    }
    let bound_positive: bool = is(&bound, Predicate::positive) == Some(true);
    if bound_positive && positive(&e, assumptions)? {
        return Ok(boolean(true));
    }
    let excess: Basic = sub(&bound, &pi)?;
    if bound_positive && (is(&excess, Predicate::positive) == Some(true) || (bound == pi && op == Some(RelOp::Le))) {
        return Ok(boolean(true));
    }
    if bound == pi && e.is_pow() && e.args()[1] == int(2) && !is_real(&e.args()[0], assumptions)? {
        let rp: Basic = real_part(&e.args()[0], assumptions)?;
        if !has_re_im(&rp)
            && (ask(&rl::gt(&rp, &int(0))?, assumptions, None)? == Some(true)
                || ask(&rl::lt(&rp, &int(0))?, assumptions, None)? == Some(true))
        {
            return Ok(boolean(true));
        }
    }
    if bound == crate::core::mul::mul(&[pi.clone(), rational(1, 2)])? && !is_real(&e, assumptions)? {
        let rp: Basic = real_part(&e, assumptions)?;
        if !has_re_im(&rp) {
            match ask(&rl::gt(&rp, &int(0))?, assumptions, None)? {
                Some(true) => return Ok(boolean(true)),
                Some(false) => return Ok(boolean(false)),
                None => {}
            }
        }
    }
    if is_real(&e, assumptions)? {
        if bound_positive && is(&excess, Predicate::positive) == Some(true) {
            return Ok(boolean(true));
        }
        if bound_positive && is(&excess, Predicate::nonpositive) == Some(true) {
            return rl::gt(&e, &int(0));
        }
    }
    Ok(condition.clone())
}

/// The factors of a product which [`positive`] takes for positive at whose
/// zeros it is zero or undefined: the bases of the even powers of real
/// numbers and the arguments of the absolute values, those which are not
/// known to be nonzero (`_vanishing_factors`).
fn vanishing_factors(e: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    if e.is_mul() {
        let mut found: Vec<Basic> = Vec::new();
        for factor in e.args() {
            for u in vanishing_factors(factor, assumptions)? {
                if !found.contains(&u) {
                    found.push(u);
                }
            }
        }
        return Ok(found);
    }
    if e.is_pow() {
        let base: &Basic = &e.args()[0];
        if positive(base, assumptions)? {
            return vanishing_factors(base, assumptions);
        }
        return Ok(if is(base, Predicate::nonzero) == Some(true) {
            Vec::new()
        } else {
            vec![base.clone()]
        });
    }
    if matches!(e.head(), Head::Function(Function::Abs)) {
        let inner: &Basic = &e.args()[0];
        return Ok(if is(inner, Predicate::nonzero) != Some(true) {
            vec![inner.clone()]
        } else {
            Vec::new()
        });
    }
    Ok(Vec::new())
}

/// Whether `e` is positive under the assumptions, factor by factor
/// (`positive`).
pub fn positive(e: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if e.is_mul() {
        for f in e.args() {
            if !positive(f, assumptions)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        if positive(&e.args()[0], assumptions)? {
            return Ok(true);
        }
        return Ok(is(&e.args()[1], Predicate::even) == Some(true) && is_real(&e.args()[0], assumptions)?);
    }
    if matches!(e.head(), Head::Function(Function::Abs)) {
        return Ok(true);
    }
    if is(e, Predicate::positive) == Some(true) {
        return Ok(true);
    }
    if is(e, Predicate::extended_real) == Some(false) {
        return Ok(false);
    }
    Ok(ask(&rl::gt(e, &int(0))?, assumptions, None)? == Some(true))
}

fn name_of(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

/// Each symbol mapped to a plain dummy of the same name (every symbol
/// carries `commutative`, so every one is flagged) (`plain_symbols`).
pub fn plain_symbols(symbols: &[Basic]) -> Vec<(Basic, Basic)> {
    symbols
        .iter()
        .map(|s| (s.clone(), crate::core::symbol::Dummy::new(&name_of(s), &[]).0))
        .collect()
}

fn plain_of(plain: &[(Basic, Basic)], s: &Basic) -> Basic {
    plain
        .iter()
        .find(|(t, _)| t == s)
        .map(|(_, p)| p.clone())
        .unwrap_or_else(|| s.clone())
}

/// The flags of the symbols as statements on their plain counterparts. The
/// value of a symbol is a number: an `extended_positive` one is positive
/// (`_p > 0`), and so on for the other extended signs (`symbol_facts`).
pub fn symbol_facts(symbols: &[Basic], plain: &[(Basic, Basic)]) -> PolyResult<Vec<Basic>> {
    use Predicate as P;
    let mut facts: Vec<Basic> = Vec::new();
    for s in symbols {
        let p: Basic = plain_of(plain, s);
        let yes = |k: P| is(s, k) == Some(true);
        if yes(P::positive) {
            facts.push(rl::gt(&p, &int(0))?);
        } else if yes(P::negative) {
            facts.push(rl::lt(&p, &int(0))?);
        } else if yes(P::nonnegative) {
            facts.push(rl::ge(&p, &int(0))?);
        } else if yes(P::nonpositive) {
            facts.push(rl::le(&p, &int(0))?);
        } else if yes(P::nonzero) {
            facts.push(rl::ne(&p, &int(0))?);
        } else if yes(P::extended_positive) {
            // (a value of the symbol is a number: an extended positive one is positive; the samples of an
            // extended_positive p of piecewise((1, p*x > 1), (0, True)) over (0, 5) were negative, and the value 0
            // passed the check, sympy/sympy#32063 IA1)
            facts.push(rl::gt(&p, &int(0))?);
        } else if yes(P::extended_negative) {
            facts.push(rl::lt(&p, &int(0))?);
        } else if yes(P::extended_nonnegative) {
            facts.push(rl::ge(&p, &int(0))?);
        } else if yes(P::extended_nonpositive) {
            facts.push(rl::le(&p, &int(0))?);
        }
        if yes(P::integer) {
            facts.push(element(&p, &Basic::atom(Head::Integers))?);
        } else if yes(P::real) {
            facts.push(element(&p, &crate::sets::sets::reals())?);
        }
    }
    Ok(facts)
}

/// The assumptions on the plain symbols with the facts of the flags
/// (`with_symbol_facts`).
pub fn with_symbol_facts(assumptions: &[Basic], symbols: &[Basic], plain: &[(Basic, Basic)]) -> PolyResult<Vec<Basic>> {
    let mut facts: Vec<Basic> = symbol_facts(symbols, plain)?;
    let rule: HashMap<Basic, Basic> = plain.iter().cloned().collect();
    for a in assumptions {
        let replaced: Basic = a.xreplace(&rule);
        facts.push(if crate::core::logic::is_boolean(&replaced) {
            replaced
        } else {
            a.clone()
        });
    }
    Ok(facts)
}

fn random_value(rng: &mut PyRandom) -> Basic {
    rational(rng.randint(3, 19), 4)
}

fn instances(formula: &Basic, variables: &[Basic]) -> PolyResult<Option<Vec<Values>>> {
    crate::assumptions::sat::find_instance(formula, variables, Some(&crate::sets::sets::reals()), &[], 1)
}

/// Values of the symbols satisfying the assumptions and their flags
/// (`sample_values`); `None` when there is no instance.
pub fn sample_values(symbols: &[Basic], assumptions: &[Basic], rng: &mut PyRandom) -> PolyResult<Option<Values>> {
    if symbols.is_empty() {
        return Ok(Some(vec![]));
    }
    let (statements, linked) = related_statements(symbols, assumptions);
    if !linked.is_empty() {
        // symbols which the statements relate to the wanted ones are sampled with them, and the statements of
        // other symbols are left out: a statement with a symbol of no value cannot be evaluated at the moved
        // point, which was never moved off the boundary of the region then (the bug: with element(b, Reals)
        // among the assumptions, the case a >= 1 of Abs(x - a) over (0, 1) was checked at a = 1 alone, where
        // the value of 0 < a < 1 agrees, and took it)
        let mut all: Vec<Basic> = symbols.to_vec();
        all.extend(linked);
        let sampled: Option<Values> = sample_values(&all, &statements, rng)?;
        return Ok(sampled.map(|values| values.into_iter().filter(|(s, _)| symbols.contains(s)).collect()));
    }
    let assumptions: &[Basic] = &statements;
    let plain: Vec<(Basic, Basic)> = plain_symbols(symbols);
    let variables: Vec<Basic> = symbols.iter().map(|s| plain_of(&plain, s)).collect();
    let facts: Facts = Facts::new(&with_symbol_facts(assumptions, symbols, &plain)?, None, &variables)?;
    if is_true(&facts.formula) {
        return Ok(Some(symbols.iter().map(|s| (s.clone(), random_value(rng))).collect()));
    }
    let Some(found) = solver_instances(symbols, assumptions, &plain, &facts)? else {
        // statements beyond the solver (Abs(arg(-1/a)) < pi, re(s) > 0): candidates at which every
        // statement evaluates to true
        return evaluated_instance(symbols, assumptions, &plain, rng);
    };
    let Some(witness) = found.into_iter().next() else {
        return Ok(None);
    };
    let mut values: Values = Vec::new();
    for s in symbols {
        let p: Basic = plain_of(&plain, s);
        let v: Basic = match witness.iter().find(|(t, _)| *t == p) {
            Some((_, v)) => v.clone(),
            None => random_value(rng),
        };
        values.push((s.clone(), v));
    }
    // (several symbols at distinct values first: at t2 = t3 the value of Abs((t1 - t2)*(t1 - t3)*(t2 - t3)) over
    // (0, 1) is 0 whatever the order of t2 and t3, and a wrong one was confirmed there)
    let passes: &[bool] = if values.len() > 1 { &[true, false] } else { &[false] };
    for distinct in passes {
        for direction in [1i64, -1] {
            for _ in 0..4 {
                let mut moved: Values = Vec::new();
                for (s, v) in &values {
                    let step: Basic = rational(direction * rng.randint(1, 9), 8);
                    moved.push((s.clone(), crate::core::add::add(&[v.clone(), step])?));
                }
                if *distinct && (1..moved.len()).any(|i| moved[..i].iter().any(|(_, v)| *v == moved[i].1)) {
                    continue;
                }
                let rule: HashMap<Basic, Basic> = moved.iter().map(|(s, v)| (plain_of(&plain, s), v.clone())).collect();
                let instance: Basic = xreplace_evaluated(&facts.formula, &rule)?;
                if crate::core::logic::is_boolean(&instance) && ask(&instance, &[], None)? == Some(true) {
                    return Ok(Some(moved));
                }
            }
        }
    }
    Ok(Some(values))
}

/// The instances of the facts the solver finds: none when there is
/// provably none, `None` when it cannot decide (`_instances`). Irrational
/// bounds (a cell of a region) are beyond the solver: the same region
/// shrunk to rational bounds; no point in the shrunk region says nothing
/// of the region itself.
fn solver_instances(
    symbols: &[Basic],
    assumptions: &[Basic],
    plain: &[(Basic, Basic)],
    facts: &Facts,
) -> PolyResult<Option<Vec<Values>>> {
    let variables: Vec<Basic> = symbols.iter().map(|s| plain_of(plain, s)).collect();
    let found: Option<Vec<Values>> = instances(&facts.formula, &variables)?;
    if found.as_ref().is_some_and(|v| !v.is_empty()) {
        return Ok(found);
    }
    let rationalised: Vec<Basic> = assumptions.iter().map(rational_relation).collect::<PolyResult<_>>()?;
    if rationalised == assumptions {
        return Ok(found);
    }
    let shrunk_facts: Facts = Facts::new(&with_symbol_facts(&rationalised, symbols, plain)?, None, &variables)?;
    let shrunk: Option<Vec<Values>> = instances(&shrunk_facts.formula, &variables)?;
    if shrunk.as_ref().is_some_and(|v| !v.is_empty()) {
        return Ok(shrunk);
    }
    if found.is_none() || shrunk.is_none() {
        return Ok(None);
    }
    Ok(found)
}

/// Whether some values of the symbols satisfy the assumptions and their
/// flags: `Some(false)` when the solver proves that none does, or one of
/// the statements is refuted by the others (`ask`), `None` when it cannot
/// decide (`satisfiable_region`). `sample_values` gives no values in both
/// cases, and only the first excuses a check at a sample.
pub fn satisfiable_region(symbols: &[Basic], assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    if symbols.is_empty() {
        return Ok(Some(true));
    }
    let plain: Vec<(Basic, Basic)> = plain_symbols(symbols);
    let variables: Vec<Basic> = symbols.iter().map(|s| plain_of(&plain, s)).collect();
    let facts: Facts = Facts::new(&with_symbol_facts(assumptions, symbols, &plain)?, None, &variables)?;
    if is_true(&facts.formula) {
        return Ok(Some(true));
    }
    if is_false(&facts.formula) {
        return Ok(Some(false));
    }
    if let Some(found) = solver_instances(symbols, assumptions, &plain, &facts)? {
        return Ok(Some(!found.is_empty()));
    }
    // beyond the solver: a statement which the others refute (s**2/Abs(k**2) <= 1 under k > 0, s > k)
    for (i, statement) in assumptions.iter().enumerate() {
        let others: Vec<Basic> = assumptions[..i]
            .iter()
            .chain(assumptions[i + 1..].iter())
            .cloned()
            .collect();
        let verdict = crate::timeout::attempt_within(Some(EXACT_SECONDS), || ask(statement, &others, None))?;
        if verdict == Some(Some(false)) {
            return Ok(Some(false));
        }
    }
    Ok(None)
}

/// The time of an exact decision (`_EXACT_SECONDS`).
const EXACT_SECONDS: f64 = 1.0;

/// The candidates tried by [`evaluated_instance`] (`_CANDIDATES`).
const CANDIDATES: usize = 60;

/// Whether the statement evaluates to true at the point (`_holds_at`).
fn holds_at(statement: &Basic, rule: &HashMap<Basic, Basic>) -> PolyResult<bool> {
    let instance: Basic = match xreplace_evaluated(statement, rule) {
        Ok(i) => i,
        Err(PolyError::Type(_) | PolyError::Value(_) | PolyError::ZeroDivision(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    if is_true(&instance) {
        return Ok(true);
    }
    if is_false(&instance) || !crate::core::logic::is_boolean(&instance) || !instance.free_symbols().is_empty() {
        return Ok(false);
    }
    Ok(ask(&instance, &[], None)? == Some(true))
}

/// The rational numbers written in the statements, their opposites and
/// inverses, with -1, 0 and 1, in increasing order (the first 32): the
/// boundaries of the regions the statements describe are most often among
/// them (`_breakpoints`).
fn breakpoints(statements: &[Basic]) -> Vec<Rat> {
    let mut found: Vec<Rat> = vec![Rat::from(-1), Rat::ZERO, Rat::ONE];
    let limit: Int = Int::from(1_000_000);
    for statement in statements {
        for node in statement.preorder() {
            if !node.is_number_node() {
                continue;
            }
            let Some(number) = node.as_rational() else { continue };
            let (p, q) = (crate::numbers::numer(number), Int::from(crate::numbers::denom(number)));
            let size: Int = if p < Int::ZERO { -p.clone() } else { p.clone() };
            if size == Int::ZERO || size > limit || q > limit {
                continue;
            }
            let written: Rat = number.clone();
            for v in [
                written.clone(),
                -written.clone(),
                Rat::ONE / written.clone(),
                -(Rat::ONE / written),
            ] {
                if !found.contains(&v) {
                    found.push(v);
                }
            }
        }
    }
    found.sort();
    found.truncate(32);
    found
}

/// `int(r)` of Python: the integer part, towards zero.
fn truncated(r: &Rat) -> i64 {
    let (p, q) = (crate::numbers::numer(r), Int::from(crate::numbers::denom(r)));
    let quotient: Int = &p / &q;
    i64::try_from(&quotient).unwrap_or(0)
}

/// A number between two consecutive breakpoints, or beyond the last on
/// either side; an integer near them for an integer symbol (`_candidate`).
fn candidate(breakpoints: &[Rat], integer: bool, rng: &mut PyRandom) -> Rat {
    let (low, high) = (&breakpoints[0], &breakpoints[breakpoints.len() - 1]);
    if integer {
        return Rat::from(rng.randint(truncated(low) - 4, truncated(high) + 4));
    }
    let cell: usize = rng.randint(0, breakpoints.len() as i64) as usize;
    let eighths = |n: i64| Rat::from_parts(Int::from(n), dashu_int::UBig::from(8u8));
    if cell == 0 {
        return low.clone() - eighths(rng.randint(1, 24));
    }
    if cell == breakpoints.len() {
        return high.clone() + eighths(rng.randint(1, 24));
    }
    let (left, right) = (&breakpoints[cell - 1], &breakpoints[cell]);
    left.clone() + (right.clone() - left.clone()) * eighths(rng.randint(1, 7))
}

/// Values of the symbols at which every assumption and every fact of the
/// flags evaluates to true, among `CANDIDATES` random candidates drawn from
/// the cells which the numbers in the statements cut the line into (in the
/// second half of them complex values for the symbols not known to be
/// real); `None` when none is found, which proves nothing
/// (`_evaluated_instance`).
fn evaluated_instance(
    symbols: &[Basic],
    assumptions: &[Basic],
    plain: &[(Basic, Basic)],
    rng: &mut PyRandom,
) -> PolyResult<Option<Values>> {
    let statements: Vec<Basic> = with_symbol_facts(assumptions, symbols, plain)?;
    let cuts: Vec<Rat> = breakpoints(&statements);
    for attempt in 0..CANDIDATES {
        let mut values: Values = Vec::new();
        for s in symbols {
            let integer: bool = is(s, Predicate::integer) == Some(true);
            let mut value: Basic = Basic::from_rational(candidate(&cuts, integer, rng));
            if attempt >= CANDIDATES / 2 && is(s, Predicate::extended_real).is_none() && rng.random() < 0.5 {
                let imaginary: Basic = Basic::from_rational(candidate(&cuts, false, rng));
                value = crate::core::add::add(&[value, crate::core::mul::mul(&[imaginary, Basic::imaginary_unit()])?])?;
            }
            values.push((s.clone(), value));
        }
        let rule: HashMap<Basic, Basic> = values.iter().map(|(s, v)| (plain_of(plain, s), v.clone())).collect();
        let mut all: bool = true;
        for statement in &statements {
            if !holds_at(statement, &rule)? {
                all = false;
                break;
            }
        }
        if all {
            return Ok(Some(values));
        }
    }
    Ok(None)
}

/// `str(evalf(c, 20))` read back as a fraction: the value rounded to 20
/// significant digits.
fn decimal_20(c: &Basic) -> Option<Rat> {
    let x: Rat = crate::assumptions::analysis::evalf_rational(c, 20)?;
    if x == Rat::ZERO {
        return Some(x);
    }
    let ten = |k: i64| -> Rat {
        let p: Rat = Rat::from(Int::from(10u8).pow(k.unsigned_abs() as usize));
        if k >= 0 {
            p
        } else {
            Rat::ONE / p
        }
    };
    let magnitude: Rat = if crate::numbers::rat_is_negative(&x) {
        -x.clone()
    } else {
        x.clone()
    };
    let mut e: i64 = 0;
    while magnitude >= ten(e) {
        e += 1;
    }
    while magnitude < ten(e - 1) {
        e -= 1;
    }
    let scaled: Rat = &x * ten(20 - e);
    // the nearest integer, ties to even
    let (n, d) = (
        crate::numbers::numer(&scaled),
        Int::from(crate::numbers::denom(&scaled)),
    );
    let two: Int = Int::from(2u8);
    let mut q: Int = &n / &d;
    let mut r: Int = &n - &q * &d;
    if r < Int::ZERO {
        q -= Int::ONE;
        r += &d;
    }
    let twice: Int = &r * &two;
    if twice > d || (twice == d && (&q % &two) != Int::ZERO) {
        q += Int::ONE;
    }
    Some(Rat::from(q) / ten(20 - e))
}

/// An inequality with an irrational constant term replaced by a rational
/// one on the safe side (`_rational_relation`).
fn rational_relation(rel: &Basic) -> R {
    let Some(op) = inequality(rel) else {
        return Ok(rel.clone());
    };
    let expression: Basic = sub(&rel.args()[0], &rel.args()[1])?;
    let mut variables: Vec<Basic> = expression.free_symbols().into_iter().collect();
    variables.sort_by_key(crate::core::symbol::name_key);
    let (constant, rest) = independent_terms(&expression, &variables)?;
    if constant.is_rational_class()
        || !constant.free_symbols().is_empty()
        || is(&constant, Predicate::real) != Some(true)
    {
        // (a constant not known to be irrational is approximated too: the
        // sampler found no point under a > (tan(1/2)**2 - 1)/(tan(1/2)**2 + 1))
        return Ok(rel.clone());
    }
    match crate::polys::polytools::Poly::new(&rest, &variables) {
        Ok(p) => {
            if !p.coeffs()?.iter().all(|c| is(c, Predicate::rational) == Some(true)) {
                return Ok(rel.clone());
            }
        }
        Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_)) => return Ok(rel.clone()),
        Err(e) => return Err(e),
    }
    let Some(approximation) = decimal_20(&constant) else {
        return Ok(rel.clone());
    };
    let margin: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(10u8).pow(12));
    let shifted: Rat = if matches!(op, RelOp::Gt | RelOp::Ge) {
        approximation - margin
    } else {
        approximation + margin
    };
    relation(op, &rest, &Basic::from_rational(-shifted))
}

fn samples_verdict(
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    condition: &Basic,
    samples: usize,
    patient: bool,
) -> PolyResult<Option<bool>> {
    let mut symbols: Vec<Basic> = a.free_symbols().into_iter().chain(b.free_symbols()).collect();
    symbols.sort_by_key(crate::core::symbol::name_key);
    symbols.dedup();
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {})", a, b));
    let mut verdict: Option<bool> = Some(true);
    let rounds: usize = if symbols.is_empty() { 1 } else { samples };
    for _ in 0..rounds {
        let values: Option<Values> = sample_under(&symbols, assumptions, condition, &mut rng)?;
        let outcome: Option<bool> = match &values {
            None => None,
            Some(v) => agree_at(a, b, v),
        };
        if outcome == Some(false) {
            return Ok(Some(false));
        }
        if outcome.is_none() {
            if !patient || values.is_none() {
                return Ok(None);
            }
            verdict = None;
        }
    }
    Ok(verdict)
}

fn sample_under(
    symbols: &[Basic],
    assumptions: &[Basic],
    condition: &Basic,
    rng: &mut PyRandom,
) -> PolyResult<Option<Values>> {
    if is_true(condition) {
        return sample_values(symbols, assumptions, rng);
    }
    if is_false(condition) {
        return Ok(None);
    }
    let mut together: Vec<Basic> = vec![condition.clone()];
    together.extend(assumptions.iter().cloned());
    if let Some(v) = sample_values(symbols, &together, rng)? {
        return Ok(Some(v));
    }
    for _ in 0..4 {
        let Some(values) = sample_values(symbols, assumptions, rng)? else {
            return Ok(None);
        };
        let rule: HashMap<Basic, Basic> = values.iter().cloned().collect();
        if is_true(&xreplace_evaluated(condition, &rule)?) {
            return Ok(Some(values));
        }
    }
    Ok(None)
}

/// Whether `a` and `b` have the same value at the sample (`_agree_at`).
fn agree_at(a: &Basic, b: &Basic, values: &Values) -> Option<bool> {
    use crate::core::evalf::{parts, Real};
    let left = crate::numeric::reliable_value(a, 30, values)?;
    let right = crate::numeric::reliable_value(b, 30, values)?;
    let prec: usize = 30 * 4 + 20;
    let at = |x: &Real| -> Real { x.clone().with_precision(prec).value() };
    let ((lr, li), (rr, ri)) = (parts(&left), parts(&right));
    let (lr, li, rr, ri) = (at(&lr), at(&li), at(&rr), at(&ri));
    let modulus = |x: &Real, y: &Real| -> Real { (x * x + y * y).sqrt() };
    let gap: Real = modulus(&(&lr - &rr), &(&li - &ri));
    let one: Real = crate::core::evalf::real_rat(&Rat::ONE, prec);
    let scale: Real = one + modulus(&lr, &li) + modulus(&rr, &ri);
    let bound: Real = scale / crate::core::evalf::real_rat(&Rat::from(Int::from(10u8).pow(12)), prec);
    Some(gap <= bound)
}

/// Whether `a` and `b` agree at `samples` points of the region of the
/// assumptions (`numerically_equal`).
pub fn numerically_equal(a: &Basic, b: &Basic, assumptions: &[Basic], samples: usize) -> PolyResult<bool> {
    if samples_verdict(a, b, assumptions, &boolean(true), samples, false)? != Some(true) {
        return Ok(false);
    }
    Ok(!provably_different(a, b, assumptions)?)
}

/// Whether the structure theorem proves `a - b` not identically zero
/// (`_provably_different`).
fn provably_different(a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    use crate::simplify::structure::{is_not_elementary, Tower};
    let difference: Basic = sub(a, b)?;
    if difference == int(0) || crate::core::function::count_ops(&difference)? > 120 {
        return Ok(false);
    }
    let decided = crate::timeout::attempt_within(Some(1.0), || {
        let mut tower: Tower = Tower::new(assumptions);
        let value = match tower.element(&difference) {
            Ok(v) => v,
            Err(e) if is_not_elementary(&e) || matches!(e, PolyError::ZeroDivision(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        Ok(!tower.vanishes(&value)? && tower.certifies(&value)?)
    })?;
    Ok(decided == Some(true))
}

/// The verdict of a numerical comparison (`numerical_verdict`): `False`
/// when the values differ at a sample, `True` when they agree at every
/// one, `None` when nothing could be checked.
pub fn numerical_verdict(
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    condition: &Basic,
    samples: usize,
) -> PolyResult<Option<bool>> {
    samples_verdict(a, b, assumptions, condition, samples, true)
}

/// The sum of the values, holding when every condition does (`combine`).
pub fn combine(values: &[ConditionalValue]) -> PolyResult<ConditionalValue> {
    let mut total: ConditionalValue = ConditionalValue::new(int(0), boolean(true));
    for v in values {
        total = total.add(v)?;
    }
    Ok(total)
}
