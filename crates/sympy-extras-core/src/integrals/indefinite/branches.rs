//! The powers and logarithms whose value is not the one the algebraic methods
//! take (`exp(u)**v`, `sqrt(P**3)`, `log(exp(u))`): their list
//! ([`branch_nodes`]), the check of a candidate where they are off their
//! principal forms, and the integration of the principal form with the
//! quotients as constants (part of the port of
//! `sympy_extras/integrals/indefinite.py`).

use std::cell::Cell;

use super::{
    a2, almost_everywhere, attempt, budget, d2, fresh, has_any, imag, int, is_false, is_fn, m2, rational, replaced, s2,
    symbol_name, verified_antiderivative, zero, OptR, QUICK_SECONDS, R,
};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::evalf::{numeric_value, parts, real_int, Complex, Real};
use crate::core::expr::{factors_of, is, terms_of};
use crate::error::PolyResult;
use crate::functions::elementary::exponential::{exp, log, log_node};
use crate::numbers::Int;
use crate::random::PyRandom;

/// A power `B**v` (`v` not known to be an integer) or a logarithm `log(B)`
/// whose base `B` is a product with a factor `exp(u)` or `P**n` (an integer
/// `|n| >= 2`) varying with the variable, and not known to be a nonnegative
/// real number: `log(B)` is `logarithm + 2*pi*I*m`, `logarithm` the sum of the
/// `u`, of the `n*log(P)` and of the logarithms of the other factors, and `m`
/// an integer constant on each region where no factor crosses its cut, but not
/// the same on all of them ([`branch_nodes`]) (`BranchNode`).
#[derive(Debug, Clone, PartialEq)]
pub struct BranchNode {
    pub node: Basic,
    pub base: Basic,
    /// `v` of a power, `None` for a logarithm.
    pub exponent: Option<Basic>,
    pub logarithm: Basic,
    /// `B**v` as the product of the principal powers of the factors
    /// (`exp(v*u)`, `P**(n*v)`, `k**v`), or `logarithm` for a logarithm: the
    /// node is `exp(2*pi*I*m*v)` times it, or it plus `2*pi*I*m`.
    pub principal: Basic,
}

/// The constants of a level of nesting with their values.
type Back = Vec<(Basic, Basic)>;

fn is_exp(e: &Basic) -> bool {
    is_fn(e, &[Function::Exp])
}
fn has_piecewise(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::Piecewise))
}

/// Whether `factor` is `exp(u)`, `P**n` (an integer `|n| >= 2`) or `P**w` (`w`
/// varying with `x`, `a**(c*x)` among them) varying with `x`: the logarithm of
/// a product with such a factor is not the sum of the logarithms of the
/// factors (`log(P**w)` is `w*log(P)` only where the imaginary part of the
/// latter is in `(-pi, pi]`) (`_special_factor`).
fn special_factor(factor: &Basic, x: &Basic) -> bool {
    if is_exp(factor) {
        return factor.has(x);
    }
    if !factor.is_pow() {
        return false;
    }
    let (base, exponent) = (&factor.args()[0], &factor.args()[1]);
    if exponent.has(x) {
        return true;
    }
    let large: bool = matches!(exponent.head(), Head::Rational { .. })
        && exponent.as_rational().is_some_and(|r| {
            crate::numbers::denom(r) == Int::ONE && (*r.numerator() > Int::ONE || *r.numerator() < -Int::ONE)
        });
    base.has(x) && large
}

/// Whether `base` is known to be a nonnegative real number: by the flags of
/// its symbols, or by `ask` under the assumptions (the arguments of its
/// exponential factors real, the rest real and nonnegative)
/// (`_known_nonnegative`).
fn known_nonnegative(base: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is(base, Predicate::nonnegative) == Some(true) {
        return Ok(true);
    }
    if assumptions.is_empty() {
        return Ok(false);
    }
    let reals: Basic = crate::sets::sets::reals();
    let mut statements: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for factor in factors_of(base) {
        if is_exp(&factor) {
            statements.push(crate::assumptions::facts::element(&factor.args()[0], &reals)?);
        } else {
            others.push(factor);
        }
    }
    let rest: Basic = crate::core::mul::mul(&others)?;
    if rest != int(1) {
        statements.push(crate::assumptions::facts::element(&rest, &reals)?);
        statements.push(crate::core::relational::ge(&rest, &zero())?);
    }
    known(&crate::core::logic::and_(&statements), assumptions)
}

/// Whether `ask` proves the statement within the short budget.
fn known(statement: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let answer = attempt(Some(QUICK_SECONDS), || {
        crate::assumptions::ask::ask(statement, assumptions, None)
    })?;
    Ok(answer == Some(Some(true)))
}

/// The powers `B**v` and the logarithms `log(B)` of `f` whose value is not the
/// one the algebraic methods take: with `B = k*exp(u)*P**n`, `log(B)` is
/// `log(k) + u + n*log(P) + 2*pi*I*m` and `B**v` is
/// `k**v*exp(v*u)*P**(n*v)*exp(2*pi*I*m*v)`, the integer `m` depending on the
/// region of the plane (`exp(u)**v` is `exp(u*v)` only where `-pi < im(u) <=
/// pi`, `sqrt(x**3)` is `x**(3/2)` only where `-pi/3 < arg(x) <= pi/3`,
/// `(a**x)**v` is `a**(v*x)` only where `-pi < im(x*log(a)) <= pi`); a base
/// known to be a nonnegative real number (`exp(u)` with `u` real) leaves them
/// equal. The logarithms are nodes only with a factor `exp(u)` or `a**w` in
/// `B`: `log(x**2)` is not `2*log(x)` either, but the methods keep it whole (and
/// its antiderivative `log(x**2)**2/4` of `log(x**2)/x` holds everywhere)
/// (`branch_nodes`).
pub fn branch_nodes(f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<BranchNode>> {
    let is_log = |n: &Basic| is_fn(n, &[Function::Log]);
    let mut atoms: Vec<Basic> = super::atoms_where(f, &|n| n.is_pow() || is_log(n));
    atoms.sort_by_cached_key(|n| n.to_string());
    let mut found: Vec<BranchNode> = Vec::new();
    for node in atoms {
        let base: Basic = node.args()[0].clone();
        let exponent: Option<Basic> = node.is_pow().then(|| node.args()[1].clone());
        if exponent
            .as_ref()
            .is_some_and(|v| is(v, Predicate::integer) == Some(true))
        {
            continue;
        }
        let factors: Vec<Basic> = factors_of(&base);
        if !base.has(x) || !factors.iter().any(|factor| special_factor(factor, x)) {
            continue;
        }
        let exponential =
            |factor: &Basic| (is_exp(factor) || (factor.is_pow() && factor.args()[1].has(x))) && factor.has(x);
        if exponent.is_none() && !factors.iter().any(exponential) {
            // (see above: log(x**2) is kept whole)
            continue;
        }
        if known_nonnegative(&base, assumptions)? {
            continue;
        }
        let mut terms: Vec<Basic> = Vec::new();
        let mut powers: Vec<Basic> = Vec::new();
        for factor in &factors {
            if is_exp(factor) && factor.has(x) {
                let argument: &Basic = &factor.args()[0];
                terms.push(argument.clone());
                if let Some(v) = &exponent {
                    powers.push(exp(&m2(v, argument)?)?);
                }
            } else if factor.is_pow() && special_factor(factor, x) {
                let (inner, power) = (&factor.args()[0], &factor.args()[1]);
                terms.push(m2(power, &log(inner)?)?);
                if let Some(v) = &exponent {
                    powers.push(crate::core::power::pow(inner, &m2(power, v)?)?);
                }
            } else {
                terms.push(log(factor)?);
                if let Some(v) = &exponent {
                    powers.push(crate::core::power::pow(factor, v)?);
                }
            }
        }
        let logarithm: Basic = crate::core::add::add(&terms)?;
        let principal: Basic = if exponent.is_none() {
            logarithm.clone()
        } else {
            crate::core::mul::mul(&powers)?
        };
        found.push(BranchNode {
            node,
            base,
            exponent,
            logarithm,
            principal,
        });
    }
    Ok(found)
}

/// Points of both signs at several scales (`1/2` to `27`), off the axes at the
/// angles `k*pi/6 + 1/7` unless `real`, the nearest first: where a candidate
/// built on the principal branches meets the others (`_branch_points`).
fn branch_points(real: bool) -> PolyResult<Vec<Basic>> {
    let radii: [(i64, i64); 7] = [(1, 2), (1, 1), (19, 10), (7, 2), (13, 2), (12, 1), (27, 1)];
    let mut points: Vec<Basic> = Vec::new();
    for (p, q) in radii {
        let radius: Basic = rational(p, q);
        if real {
            points.push(a2(&radius, &rational(1, 13))?);
            points.push(s2(&m2(&int(-1), &radius)?, &rational(1, 11))?);
            continue;
        }
        for k in 0..12 {
            let angle: f64 = f64::from(k) * std::f64::consts::PI / 6.0 + 1.0 / 7.0;
            let hundredths = |v: f64| rational((100.0 * v).round() as i64, 100);
            let direction: Basic = a2(&hundredths(angle.cos()), &m2(&imag(), &hundredths(angle.sin()))?)?;
            points.push(m2(&radius, &direction)?);
        }
    }
    Ok(points)
}

/// The values of the parameters at which [`differs_on_other_branches`] tests,
/// none an integer (an exponent at an integer has no other branch)
/// (`_BRANCH_VALUES`).
const BRANCH_VALUES: [(i64, i64); 12] = [
    (3, 7),
    (5, 6),
    (7, 5),
    (9, 8),
    (4, 9),
    (13, 10),
    (5, 7),
    (11, 6),
    (13, 8),
    (7, 4),
    (8, 11),
    (3, 5),
];

fn finite(z: &Complex) -> bool {
    let (a, b) = parts(z);
    a.repr().is_finite() && b.repr().is_finite()
}

/// Whether `node` at the point `at` is not its principal form: the integer `m`
/// of [`BranchNode`] is not 0 there, and for a power `exp(2*pi*I*m*v)` is not 1
/// (`_off_principal`).
fn off_principal(node: &BranchNode, at: &[(Basic, Basic)]) -> PolyResult<bool> {
    let base: Basic = replaced(&node.base, at)?;
    if base == zero() {
        return Ok(false);
    }
    let value: Option<Complex> = numeric_value(&log_node(base), 64);
    let logarithm: Option<Complex> = numeric_value(&replaced(&node.logarithm, at)?, 64);
    let (Some(value), Some(logarithm)) = (value.filter(finite), logarithm.filter(finite)) else {
        return Ok(false);
    };
    let turns: f64 = (parts(&value).1 - parts(&logarithm).1).to_f64().value() / (2.0 * std::f64::consts::PI);
    let m: f64 = turns.round();
    if m == 0.0 || (turns - m).abs() > 1e-6 {
        return Ok(false);
    }
    let Some(exponent) = &node.exponent else {
        return Ok(true);
    };
    let Some(v) = numeric_value(&replaced(exponent, at)?, 64) else {
        return Ok(false);
    };
    let (re, im) = parts(&v);
    let angle: f64 = 2.0 * std::f64::consts::PI * m;
    // exp(angle*I*(re + I*im))
    let size: f64 = (-angle * im.to_f64().value()).exp();
    let phase: f64 = angle * re.to_f64().value();
    Ok((size * phase.cos() - 1.0).hypot(size * phase.sin()) > 1e-3)
}

/// Values of the parameters for [`differs_on_other_branches`]: those of
/// [`BRANCH_VALUES`], or a sample under the assumptions when these contradict
/// them (`_branch_values`).
fn branch_values(parameters: &[Basic], assumptions: &[Basic]) -> PolyResult<Option<Back>> {
    let mut values: Back = Vec::new();
    for (k, s) in parameters.iter().enumerate() {
        let (p, q) = BRANCH_VALUES[k % BRANCH_VALUES.len()];
        values.push((s.clone(), rational(p + q * (k / BRANCH_VALUES.len()) as i64, q)));
    }
    let truth: Basic = crate::core::logic::true_();
    for fact in assumptions {
        let concerned: bool = fact.free_symbols().iter().any(|s| parameters.contains(s));
        if concerned && replaced(fact, &values)? != truth {
            let mut rng: PyRandom = PyRandom::from_string("branches");
            return crate::integrals::conditions::sample_values(parameters, assumptions, &mut rng);
        }
    }
    Ok(Some(values))
}

/// Whether `difference`, the derivative of a candidate minus `f`, is clearly
/// not zero, relatively to `f`, at a point where a node of [`branch_nodes`] of
/// `f` or of the difference is not its principal form: complex points when `x`
/// is not known to be real, real ones of both signs otherwise. The algebraic
/// methods (the structure theorem, the Risch algorithm, the rewritten forms)
/// take `exp(u)**v` for `exp(u*v)` and `sqrt(P**3)` for `P**(3/2)`: the
/// antiderivative `exp(x**2)/2` of `x*exp(x)**x` is wrong at `x = -1 + 5*I`
/// (sympy/sympy#13280), `4*Ei(3*x**(9/4)/2)/9` of `exp(x**(9/4))**(3/2)/x` at
/// `x = -236/97`.
///
/// The comparison is relative to `f`: at the fixed points of the first version
/// of the check, `(1/2 + 4*I, ...)`, the integrand `exp(2*x**2)**(3/2)` was
/// `1e-21` and the wrong `erfi` passed (`_differs_on_other_branches`).
pub(super) fn differs_on_other_branches(
    difference: &Basic,
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    let mut nodes: Vec<BranchNode> = branch_nodes(f, x, assumptions)?;
    for node in branch_nodes(difference, x, assumptions)? {
        if !nodes.iter().any(|known| known.node == node.node) {
            nodes.push(node);
        }
    }
    if nodes.is_empty() {
        return Ok(false);
    }
    let mut symbols = difference.free_symbols();
    symbols.extend(f.free_symbols());
    let mut parameters: Vec<Basic> = symbols.into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(symbol_name);
    let Some(values) = branch_values(&parameters, assumptions)? else {
        return Ok(false);
    };
    let real: bool = is(x, Predicate::extended_real) == Some(true)
        || (!assumptions.is_empty()
            && known(
                &crate::assumptions::facts::element(x, &crate::sets::sets::reals())?,
                assumptions,
            )?);
    let tolerance: Real = real_int(&Int::from(10).pow(12), 128);
    let mut tested: usize = 0;
    // (the points tested: up to 3 where a node is off its principal form, and
    // more until each node which is off somewhere has been off at one of them:
    // at the points where sqrt(x**2) only is off, the wrong antiderivative of
    // (a**(c*sqrt(x**2)))**v passes)
    let mut uncovered: Vec<bool> = vec![true; nodes.len()];
    for point in branch_points(real)? {
        let mut at: Back = values.clone();
        at.retain(|(s, _)| s != x);
        at.push((x.clone(), point));
        let mut excluded: bool = false;
        for fact in assumptions {
            if is_false(&replaced(fact, &at)?) {
                excluded = true;
                break;
            }
        }
        if excluded {
            continue;
        }
        let off: Vec<bool> = nodes
            .iter()
            .map(|node| off_principal(node, &at))
            .collect::<PolyResult<_>>()?;
        let new: bool = off.iter().zip(&uncovered).any(|(o, u)| *o && *u);
        if !off.contains(&true) || (tested >= 3 && !new) {
            continue;
        }
        let value = |e: &Basic| -> PolyResult<Option<Real>> {
            let found: Option<Option<Complex>> = attempt(budget(), || Ok(crate::numeric::reliable_value(e, 30, &at)))?;
            Ok(found
                .flatten()
                .filter(finite)
                .map(|z| crate::integrals::quadrature::modulus(&parts(&z))))
        };
        let Some(size) = value(f)? else {
            continue;
        };
        let Some(residual) = value(difference)? else {
            continue;
        };
        if size == Real::ZERO {
            continue;
        }
        if residual * &tolerance > size {
            return Ok(true);
        }
        tested += 1;
        for (u, o) in uncovered.iter_mut().zip(&off) {
            *u = *u && !*o;
        }
        if (tested >= 3 && !uncovered.contains(&true)) || tested >= 3 + nodes.len() {
            break;
        }
    }
    Ok(false)
}

/// How deep the nodes of [`branch_nodes`] are nested in one another at most,
/// for [`principal_form`] (`_NESTING`).
const NESTING: usize = 4;

/// `f` with its nodes of [`branch_nodes`] written as new constants times (or
/// plus, for a logarithm) their principal forms, the innermost first
/// (`(a**(c*sqrt(x**2)))**v` is `k2*a**(c*v*k1*x)`), and the values of the
/// constants, a map for each level of nesting; `None` when `f` has no such
/// node, a node has an exponent which varies with `x` (`exp(x)**x`), or the
/// nodes are nested deeper than [`NESTING`] (`_principal_form`).
pub(super) fn principal_form(f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<(Basic, Vec<Back>)>> {
    let mut g: Basic = f.clone();
    let mut backs: Vec<Back> = Vec::new();
    for _ in 0..NESTING {
        let nodes: Vec<BranchNode> = branch_nodes(&g, x, assumptions)?;
        if nodes.is_empty() {
            return Ok(if backs.is_empty() { None } else { Some((g, backs)) });
        }
        if nodes.iter().any(|n| n.exponent.as_ref().is_some_and(|v| v.has(x))) {
            return Ok(None);
        }
        let mut forward: Back = Vec::new();
        let mut back: Back = Vec::new();
        for node in &nodes {
            if nodes
                .iter()
                .any(|other| other.node != node.node && node.node.has(&other.node))
            {
                continue;
            }
            if node.exponent.is_none() {
                let constant: Basic = fresh("c", &[]);
                forward.push((node.node.clone(), a2(&node.principal, &constant)?));
                back.push((constant, s2(&node.node, &node.principal)?));
            } else {
                let constant: Basic = fresh("c", &[(Predicate::nonzero, true)]);
                forward.push((node.node.clone(), m2(&constant, &node.principal)?));
                back.push((constant, d2(&node.node, &node.principal)?));
            }
        }
        g = replaced(&g, &forward)?;
        backs.push(back);
    }
    Ok(None)
}

/// `F` with the nonzero `constants` of [`principal_form`] (of the powers) taken
/// out of the products of the conditions `Eq(p, 0)` and `Ne(p, 0)` of its
/// `Piecewise` (the cases of the methods for the parameters: `Ne(c*k*log(a),
/// 0)` is `Ne(c*log(a), 0)`); `None` when a condition still depends on a
/// constant (put back, it would depend on `x`: `Ne(c*sqrt(x**2)*log(a)/x, 0)`)
/// (`_constants_out_of_conditions`).
fn constants_out_of_conditions(big_f: &Basic, constants: &[Basic]) -> OptR {
    use crate::core::relational::{eq, ne};
    if !has_piecewise(big_f) {
        return Ok(Some(big_f.clone()));
    }
    let nonzero = |e: &Basic| constants.contains(e) && is(e, Predicate::nonzero) == Some(true);
    let equation = |n: &Basic| {
        matches!(n.head(), Head::Relational(RelOp::Eq) | Head::Relational(RelOp::Ne)) && n.args().len() == 2
    };
    let plain = |relation: &Basic| -> R {
        let (lhs, rhs) = (&relation.args()[0], &relation.args()[1]);
        let side: &Basic = if *rhs == zero() {
            lhs
        } else if *lhs == zero() {
            rhs
        } else {
            return Ok(relation.clone());
        };
        let factors: Vec<Basic> = factors_of(side)
            .into_iter()
            .filter(|factor| !(nonzero(factor) || (factor.is_pow() && nonzero(&factor.args()[0]))))
            .collect();
        let reduced: Basic = crate::core::mul::mul(&factors)?;
        if matches!(relation.head(), Head::Relational(RelOp::Eq)) {
            eq(&reduced, &zero())
        } else {
            ne(&reduced, &zero())
        }
    };
    let left: Cell<bool> = Cell::new(false);
    let rebuilt = |node: &Basic| -> R {
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        for pair in node.args() {
            let condition: Basic = crate::core::function::replace_where(&pair.args()[1], &equation, &plain)?;
            if constants.iter().any(|c| condition.has(c)) {
                left.set(true);
                return Ok(node.clone());
            }
            pairs.push((pair.args()[0].clone(), condition));
        }
        crate::functions::elementary::piecewise::piecewise(&pairs)
    };
    let found: Basic = crate::core::function::replace_where(big_f, &|n| matches!(n.head(), Head::Piecewise), &rebuilt)?;
    Ok(if left.get() { None } else { Some(found) })
}

/// `g` as `Sum(c_i*h_i) + h_0`, each constant a factor of its terms and the `h`
/// free of the constants, as the pairs `(c_i, h_i)` and `(None, h_0)`; `None`
/// when a term has two constants or one inside another factor (`(x + c)*x`,
/// `a**(c*x)`) (`_linear_parts`).
fn linear_parts(g: &Basic, constants: &[Basic]) -> PolyResult<Option<Vec<(Option<Basic>, Basic)>>> {
    let mut groups: Vec<(Option<Basic>, Vec<Basic>)> = Vec::new();
    for term in terms_of(g) {
        let mut found: Option<Basic> = None;
        let mut rest: Vec<Basic> = Vec::new();
        for factor in factors_of(&term) {
            if constants.contains(&factor) {
                if found.is_some() {
                    return Ok(None);
                }
                found = Some(factor);
            } else if constants.iter().any(|c| factor.has(c)) {
                return Ok(None);
            } else {
                rest.push(factor);
            }
        }
        let part: Basic = crate::core::mul::mul(&rest)?;
        match groups.iter_mut().find(|(c, _)| *c == found) {
            Some((_, terms)) => terms.push(part),
            None => groups.push((found, vec![part])),
        }
    }
    let parts: Vec<(Option<Basic>, Basic)> = groups
        .into_iter()
        .map(|(c, terms)| Ok((c, crate::core::add::add(&terms)?)))
        .collect::<PolyResult<_>>()?;
    Ok(Some(parts))
}

/// The antiderivative of [`linear_parts`] term by term, with the names of the
/// methods; `None` when a part has none (`_integrated_parts`).
fn integrated_parts(
    parts: &[(Option<Basic>, Basic)],
    x: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<(Basic, String)>> {
    let mut total: Basic = zero();
    let mut names: Vec<String> = Vec::new();
    for (constant, h) in parts {
        let Some((found, name)) = verified_antiderivative(h, x, assumptions, None)? else {
            return Ok(None);
        };
        let part: Basic = match constant {
            None => found,
            Some(c) => m2(c, &found)?,
        };
        total = a2(&total, &part)?;
        if !names.contains(&name) {
            names.push(name);
        }
    }
    Ok(Some((total, names.join(" and "))))
}

/// An antiderivative of `f` with the nodes of [`branch_nodes`] written as
/// constants times their principal forms, with the name of the method which
/// integrated that form: `exp(u)**v` is `c*exp(u*v)`, `c = exp(2*pi*I*m*v)`
/// constant on each region of the plane, integrated as a parameter and put back
/// as `exp(u)**v*exp(-u*v)` (`sqrt(x**3)` is `c*x**(3/2)`, `c =
/// sqrt(x**3)/x**(3/2)`), and `log(exp(u))` is `u + c`, `c = log(exp(u)) - u`.
/// The antiderivative holds on every region, where the methods on `f` itself,
/// which take `exp(u)**v` for `exp(u*v)`, find one which holds where `m = 0`
/// only (on the real line for a real `u`). `form` is [`principal_form`] of `f`;
/// `None` when it has no antiderivative which checks, or one with a case which
/// depends on a constant (other than as a factor of a product, see
/// [`constants_out_of_conditions`]). A form linear in the constants is
/// integrated term by term, without them ([`linear_parts`]): a constant more
/// changed the samples of the numerical checks of the methods, and the
/// antiderivative `z*hyper((1/r,), (1 + 1/r,), c*v*z**r)` of `exp(c*v*z**r)`
/// was refused for `k*exp(c*v*z**r)` (a sample at `r = -1/4`, where it is not
/// defined) (`_on_principal_branches`).
pub(super) fn on_principal_branches(
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
    form: &(Basic, Vec<Back>),
) -> PolyResult<Option<(Basic, String)>> {
    let (g, backs) = form;
    let constants: Vec<Basic> = backs.iter().flatten().map(|(c, _)| c.clone()).collect();
    let parts: Option<Vec<(Option<Basic>, Basic)>> = linear_parts(g, &constants)?;
    let mut found: Option<(Basic, String)> = match &parts {
        Some(parts) => integrated_parts(parts, x, assumptions)?,
        None => None,
    };
    if found.is_none() && parts.as_ref().map_or(true, |parts| parts.len() > 1) {
        // (the parts together: their antiderivatives may need each other)
        found = verified_antiderivative(g, x, assumptions, None)?;
    }
    let Some((antiderivative, name)) = found else {
        return Ok(None);
    };
    let Some(mut big_f) = constants_out_of_conditions(&antiderivative, &constants)? else {
        return Ok(None);
    };
    for back in backs.iter().rev() {
        big_f = replaced(&big_f, back)?;
    }
    big_f = li_of_logarithms(&big_f)?;
    if has_piecewise(&big_f) {
        // (the quotients inside the cases: a Piecewise times a factor got its
        // special values in another form than a Piecewise)
        big_f = crate::functions::elementary::piecewise::piecewise_fold(&big_f, None)?;
    }
    // F' is f by construction: the antiderivative of the form holds for every
    // value of the constants (it was checked with them as parameters), and the
    // quotient of a node by its principal form (the difference, for a
    // logarithm) is constant on each region; the check left is that of the
    // regions where a node is not its principal form (the whole check of
    // is_antiderivative took a minute more on the long logarithmic forms of
    // sqrt((a + b*x + c*x**2)**3)/x**2)
    let derivative: Basic = crate::core::function::diff(&big_f, &[(x.clone(), 1)])?;
    if differs_on_other_branches(&s2(&almost_everywhere(&derivative)?, f)?, f, x, assumptions)? {
        return Ok(None);
    }
    Ok(Some((big_f, name)))
}

/// `big_f` with `Ei(log(w))` written `li(w)`: the same function on the
/// principal branches, for every complex `w` (a node put back into the
/// antiderivative `Ei(t)` of its form gave `Ei(log(x*exp(x)))` for `(x +
/// 1)*exp(x)/log(x*exp(x))`, whose antiderivative is `li(x*exp(x))`)
/// (`_li_of_logarithms`).
fn li_of_logarithms(big_f: &Basic) -> R {
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for node in big_f.preorder() {
        if !is_fn(&node, &[Function::Ei]) || found.iter().any(|(e, _)| *e == node) {
            continue;
        }
        let logarithm: Basic = node.args()[0].clone();
        if is_fn(&logarithm, &[Function::Log]) && logarithm.args().len() == 1 {
            let li: Basic = crate::functions::apply_function(Function::LogIntegral, &[logarithm.args()[0].clone()])?;
            found.push((node, li));
        }
    }
    // (F.xreplace: structural)
    Ok(if found.is_empty() {
        big_f.clone()
    } else {
        big_f.xreplace(&found.into_iter().collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Basic {
        crate::core::parsing::parse(text, true).expect("an expression")
    }

    #[test]
    fn the_nodes_of_an_integrand() {
        let x: Basic = parse("x");
        let nodes = |text: &str| branch_nodes(&parse(text), &x, &[]).expect("no error");
        for plain in ["exp(x)", "sqrt(x + 1)", "log(x**2)", "exp(x)**2"] {
            assert!(nodes(plain).is_empty(), "{}", plain);
        }
        let found: Vec<BranchNode> = nodes("sqrt(exp(x)) + sqrt(x**3)");
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].principal, parse("exp(x/2)"));
        assert_eq!(found[1].principal, parse("x**(3/2)"));
        assert_eq!(nodes("log(exp(x))")[0].principal, x);
        let positive: Basic = crate::core::relational::gt(&x, &zero()).unwrap();
        assert!(branch_nodes(&parse("sqrt(exp(x))"), &x, &[positive])
            .unwrap()
            .is_empty());
    }

    #[test]
    fn antiderivatives_of_the_principal_branch_alone_are_refused() {
        let x: Basic = parse("x");
        let check = |big_f: &str, f: &str| super::super::is_antiderivative(&parse(big_f), &parse(f), &x, &[]).unwrap();
        assert_eq!(check("2*x**(5/2)/5", "sqrt(x**3)"), Some(false));
        assert_eq!(check("2*x*sqrt(x**3)/5", "sqrt(x**3)"), Some(true));
        assert_eq!(
            check("sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6", "exp(2*x**2)**(3/2)"),
            Some(false)
        );
    }
}
