//! Port of `sympy_extras/integrals/parameterspace.py`: the space of several
//! real parameters cut where an integral changes its nature.
//!
//! With several parameters `p_1, ..., p_k` the polynomials which cut the
//! line of one parameter ([`super::parameterline`]: the values at the ends,
//! the discriminants, the leading coefficients and the resultants of the
//! polynomials `P(x, p)` whose zeros are the singularities) are
//! polynomials in the parameters whose zero sets are the *walls*. A
//! cylindrical algebraic decomposition sign-invariant for their
//! irreducible factors has connected cells on each of which the nature of
//! the integral is that of its rational sample point. The cells of full
//! dimension with the same signs form a *region* ([`Region`]); the
//! condition of a union of regions ([`ParameterSpace::condition`]) is
//! simplified against the sign vectors of all the cells of the
//! decomposition, those of the walls too.
//!
//! References: G. E. Collins, LNCS 33 (1975); S. McCallum, J. Symbolic
//! Comput. 5 (1988).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::basic::{Basic, Head, RelOp};
use crate::core::logic::{and_, false_, or_, true_};
use crate::core::relational as rl;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{numer, Int, Rat};
use crate::polys::polytools::{Poly, PolyOrExpr};

use super::parameterline::{pole_pair_polynomials, singular_polynomials};

type R = PolyResult<Basic>;

/// The factors beyond which the space is not decomposed (`_MAX_FACTORS`).
const MAX_FACTORS: usize = 9;

/// The cells of full dimension beyond which a case analysis is of no use
/// (`_MAX_CELLS`).
const MAX_CELLS: usize = 120;

/// The samples wanted in a region (`_SAMPLES`).
const SAMPLES: usize = 5;

/// The samples of a region on the curves inside it where the radicand at a
/// complex pole is real (`_HIDDEN_SAMPLES`).
const HIDDEN_SAMPLES: usize = 2;

/// A state of a factor in a term of a condition: its sign, `0` for "not
/// zero" and `None` for no relation (`_State`).
type State = Option<i32>;

/// Values of the parameters, in the order of the generators.
pub type Sample = Vec<(Basic, Basic)>;

fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::TimeLimit(m)) => Err(PolyError::TimeLimit(m)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(_) => Ok(None),
    }
}

fn infinite(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}

fn is_rational_number(e: &Basic) -> bool {
    e.is_number_node() && e.as_rational().is_some()
}

/// A region of the space of the parameters: the cells of full dimension
/// on which the factors have the `signs`, with the rational sample of each
/// cell first among the `samples` (`cells` of them, with those of the curves
/// inside it at which a form of the value can fail,
/// [`pole_pair_polynomials`]) and other points of the region after them
/// (`Region`).
#[derive(Clone, Debug)]
pub struct Region {
    pub signs: Vec<i32>,
    pub samples: Vec<Sample>,
    pub cells: usize,
}

/// The space of the `parameters` cut by the zero sets of the `factors`:
/// its `regions` within the assumptions, the sign vectors `realised` by the
/// cells of every dimension, and the `polynomials` in the variable and the
/// parameters whose zeros are the singularities of the integrand; the
/// `points`, the cells of dimension zero within the assumptions, each with
/// its sign vector and its coordinates (`None` when they are not rational)
/// (`ParameterSpace`).
#[derive(Clone, Debug)]
pub struct ParameterSpace {
    pub parameters: Vec<Basic>,
    pub factors: Vec<Basic>,
    pub regions: Vec<Region>,
    pub realised: BTreeSet<Vec<i32>>,
    pub polynomials: Vec<Basic>,
    pub points: Vec<(Vec<i32>, Option<Sample>)>,
}

impl ParameterSpace {
    /// The sign vectors of the cells which satisfy the term (`_satisfying`).
    fn satisfying(&self, term: &[State]) -> Vec<Vec<i32>> {
        self.realised
            .iter()
            .filter(|signs| {
                term.iter().zip(signs.iter()).all(|(state, sign)| match state {
                    None => true,
                    Some(0) => *sign != 0,
                    Some(s) => s == sign,
                })
            })
            .cloned()
            .collect()
    }

    /// Whether every cell whose signs satisfy the term is a cell of full
    /// dimension of a chosen region (`_valid`).
    fn valid(&self, term: &[State], chosen: &BTreeSet<Vec<i32>>) -> bool {
        self.satisfying(term).iter().all(|signs| chosen.contains(signs))
    }

    /// The union of the regions with the indices `chosen` as a condition on
    /// the parameters, simplified within the assumptions (`condition`).
    pub fn condition(&self, chosen: &[usize], walls: &[Vec<i32>]) -> R {
        let mut vectors: BTreeSet<Vec<i32>> = chosen.iter().map(|i| self.regions[*i].signs.clone()).collect();
        if vectors.is_empty() {
            return Ok(false_());
        }
        vectors.extend(walls.iter().cloned());
        let mut terms: Vec<Vec<State>> = Vec::new();
        for i in chosen {
            let mut term: Vec<State> = self.regions[*i].signs.iter().map(|s| Some(*s)).collect();
            // first the walls between two regions of the union (F > 0 and
            // F < 0 become Ne(F, 0)), then the relations the others imply
            let mut changed: bool = true;
            while changed {
                changed = false;
                for position in 0..term.len() {
                    let kept: State = term[position];
                    if kept.is_none() || kept == Some(0) {
                        continue;
                    }
                    let before: usize = self.satisfying(&term).len();
                    term[position] = Some(0);
                    if self.satisfying(&term).len() > before && self.valid(&term, &vectors) {
                        changed = true;
                    } else {
                        term[position] = kept;
                    }
                }
            }
            for position in 0..term.len() {
                let kept: State = term[position];
                term[position] = None;
                if !self.valid(&term, &vectors) {
                    term[position] = kept;
                }
            }
            if !terms.contains(&term) {
                terms.push(term);
            }
        }
        let kept: Vec<Vec<State>> = terms
            .iter()
            .filter(|term| !terms.iter().any(|other| other != *term && weaker(other, term)))
            .cloned()
            .collect();
        let mut parts: Vec<Basic> = Vec::new();
        for found in kept {
            let mut literals: Vec<Basic> = Vec::new();
            for (state, factor) in found.iter().zip(self.factors.iter()) {
                if let Some(state) = state {
                    literals.push(relation(factor, *state)?);
                }
            }
            parts.push(if literals.is_empty() { true_() } else { and_(&literals) });
        }
        Ok(or_(&parts))
    }

    /// The index of the factor which vanishes on the wall `p = g` of
    /// [`Self::linear_walls`] or [`Self::rational_wall`] (`wall_position`).
    pub fn wall_position(&self, wall: &(Basic, Basic)) -> PolyResult<Option<usize>> {
        let (p, g) = wall;
        for (position, factor) in self.factors.iter().enumerate() {
            if !factor.has(p) {
                continue;
            }
            if let Some(value) = rational_solution(factor, p)? {
                if value == *g {
                    return Ok(Some(position));
                }
            }
        }
        Ok(None)
    }

    /// The wall of the factor at `position` as `(p, g)` with a parameter `p`
    /// in which the factor is of degree one, `g` a rational function of the
    /// others; `None` when there is none (`rational_wall`).
    pub fn rational_wall(&self, position: usize) -> PolyResult<Option<(Basic, Basic)>> {
        let factor: &Basic = &self.factors[position];
        for p in &self.parameters {
            if factor.has(p) {
                if let Some(value) = rational_solution(factor, p)? {
                    return Ok(Some((p.clone(), value)));
                }
            }
        }
        Ok(None)
    }

    /// The walls on which a parameter is a polynomial in the others: `(p,
    /// g)` for a factor `c*p - c*g` with a number `c` (`linear_walls`).
    pub fn linear_walls(&self) -> PolyResult<Vec<(Basic, Basic)>> {
        let mut walls: Vec<(Basic, Basic)> = Vec::new();
        for factor in &self.factors {
            for p in &self.parameters {
                if !factor.has(p) {
                    continue;
                }
                if let Some(value) = linear_solution(factor, p)? {
                    walls.push((p.clone(), value));
                    break;
                }
            }
        }
        Ok(walls)
    }
}

/// `-c0/c1` when the factor is `c1*p + c0` with a rational `c1`.
fn linear_solution(factor: &Basic, p: &Basic) -> PolyResult<Option<Basic>> {
    let poly: Poly = Poly::new(factor, std::slice::from_ref(p))?;
    if poly.degree(0)? != 1 {
        return Ok(None);
    }
    let lead: Basic = poly.nth(&[1])?;
    if !is_rational_number(&lead) {
        return Ok(None);
    }
    rational_solution(factor, p)
}

/// `-c0/c1` when the factor is `c1*p + c0`.
fn rational_solution(factor: &Basic, p: &Basic) -> PolyResult<Option<Basic>> {
    let poly: Poly = Poly::new(factor, std::slice::from_ref(p))?;
    if poly.degree(0)? != 1 {
        return Ok(None);
    }
    let lead: Basic = poly.nth(&[1])?;
    let constant: Basic = poly.nth(&[0])?;
    Ok(Some(crate::core::mul::mul(&[
        crate::core::mul::neg(&constant)?,
        crate::core::power::pow(&lead, &Basic::int(-1))?,
    ])?))
}

/// Whether the term `second` implies the term `first` (`_weaker`).
fn weaker(first: &[State], second: &[State]) -> bool {
    first
        .iter()
        .zip(second.iter())
        .all(|(a, b)| a.is_none() || a == b || (*a == Some(0) && b.is_some()))
}

/// `factor > 0`, `factor < 0` or `Ne(factor, 0)`, written on the parameter
/// when the factor is `p - c` or `c - p`, and on the two parameters when it
/// is `p - q` (`Ne(p, q)`, which the case `Eq(p, q)` of the wall completes)
/// (`_relation`).
fn relation(factor: &Basic, state: i32) -> R {
    if factor.is_add() && factor.args().len() == 2 {
        let plus: Vec<Basic> = factor.args().iter().filter(|term| term.is_symbol()).cloned().collect();
        let mut minus: Vec<Basic> = Vec::new();
        for term in factor.args().iter().filter(|term| !term.is_symbol()) {
            minus.push(crate::core::mul::neg(term)?);
        }
        if plus.len() == 1 && minus.len() == 1 && minus[0].is_symbol() {
            if state == 0 {
                return rl::ne(&plus[0], &minus[0]);
            }
            return if state > 0 {
                rl::gt(&plus[0], &minus[0])
            } else {
                rl::lt(&plus[0], &minus[0])
            };
        }
    }
    let (mut constant, mut rest) = if factor.is_symbol() || !factor.is_add() {
        (Basic::zero(), factor.clone())
    } else {
        crate::core::expr::as_coeff_add(factor)
    };
    if !rest.is_symbol() {
        constant = Basic::zero();
        rest = factor.clone();
    }
    let bound: Basic = crate::core::mul::neg(&constant)?;
    if state == 0 {
        return rl::ne(&rest, &bound);
    }
    if state > 0 {
        rl::gt(&rest, &bound)
    } else {
        rl::lt(&rest, &bound)
    }
}

fn expression(value: PolyOrExpr) -> R {
    match value {
        PolyOrExpr::Poly(p) => p.as_expr(),
        PolyOrExpr::Expr(e) => Ok(e),
    }
}

/// The irreducible factors of `u` over the rationals as a polynomial in
/// `gens`; `None` when it is not one (`_factors`).
fn factors_of(u: &Basic, gens: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    if u.free_symbols().iter().any(|s| !gens.contains(s)) {
        return Ok(None);
    }
    let Some(poly) = soft(Poly::new(u, gens))? else {
        return Ok(None);
    };
    if !poly.domain.params.is_empty() {
        return Ok(None);
    }
    let Some((_, found)) = soft(poly.factor_list())? else {
        return Ok(None);
    };
    let mut out: Vec<Basic> = Vec::new();
    for (factor, _) in found {
        out.push(factor.as_expr()?);
    }
    Ok(Some(out))
}

/// Whether `e` is a polynomial in `x` alone with no zero in the closed
/// range, whose ends are numbers or infinite (`_outside`).
fn outside(e: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let free: BTreeSet<Basic> = e.free_symbols();
    if free.len() != 1 || !free.contains(x) || !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
        return Ok(false);
    }
    let Some(roots) = soft(crate::polys::complexrootof::real_roots(e, Some(x), true))? else {
        return Ok(false);
    };
    for root in &roots {
        let below: bool = *a != Basic::negative_oo() && rl::lt(root, a)? == true_();
        if !below && !(*b != Basic::oo() && rl::gt(root, b)? == true_()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The expressions in the parameters whose zero sets are the walls, and
/// the irreducible polynomials in `x` and the parameters whose zeros can be
/// singularities of `f`; with `refine` the derivatives in `x` of the
/// singular polynomials at the finite ends are walls too (Thom's lemma)
/// (`_cut_polynomials`).
fn cut_polynomials(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    parameters: &[Basic],
    refine: bool,
) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>)>> {
    let mut exponents: Vec<Basic> = Vec::new();
    let Some((singular, regular)) = singular_polynomials(f, x, Some(&mut exponents), false)? else {
        return Ok(None);
    };
    let mut gens: Vec<Basic> = vec![x.clone()];
    gens.extend(parameters.iter().cloned());
    let unbounded: bool = *a == Basic::negative_oo() || *b == Basic::oo();
    let mut critical: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for (group, is_critical) in [(&singular, true), (&regular, false)] {
        for u in group {
            let Some(found) = factors_of(u, &gens)? else {
                return Ok(None);
            };
            let target: &mut Vec<Basic> = if is_critical { &mut critical } else { &mut others };
            for factor in found {
                if !target.contains(&factor) {
                    target.push(factor);
                }
            }
        }
    }
    // (the zeros of a numerator outside the range cut nothing: the integrand
    // is regular there, and a pole which meets them does not enter the range;
    // the bug: t*sqrt((a + t)*(t + 1))/(b + t) over (1, 2) had the factors a
    // and b of the meetings at t = 0, and the space was refused for their
    // number)
    let mut cutting: Vec<Basic> = Vec::new();
    for e in others {
        if !critical.contains(&e) && !outside(&e, x, a, b)? {
            cutting.push(e);
        }
    }
    let others: Vec<Basic> = cutting;
    let mut cuts: Vec<Basic> = Vec::new();
    for e in &exponents {
        // (an exponential of a polynomial: where its leading coefficient vanishes the convergence and the form of
        // the value change)
        let Some(lead) = soft(Poly::new(e, std::slice::from_ref(x)).and_then(|poly| poly.LC()))? else {
            return Ok(None);
        };
        cuts.push(lead);
    }
    let mut in_x: Vec<Poly> = Vec::new();
    for e in critical.iter().chain(others.iter()) {
        let is_critical: bool = critical.contains(e);
        if !e.has(x) {
            if is_critical {
                cuts.push(e.clone());
            }
            continue;
        }
        let Some(poly) = soft(Poly::new(e, std::slice::from_ref(x)))? else {
            return Ok(None);
        };
        in_x.push(poly.clone());
        let parametric: bool = e.free_symbols().iter().any(|s| s != x);
        if is_critical {
            // (a zero of a polynomial without parameters crosses an end with parameters too)
            // (one which is at an end for every value of the parameters, as that of log(b - x) over (0, b), cuts
            // nothing: the space was refused for it)
            for end in [a, b] {
                if !infinite(end) && (!end.free_symbols().is_empty() || parametric) {
                    let at_end: Basic = crate::core::function::expand_default(&crate::core::subs::subs(e, x, end)?)?;
                    if at_end != Basic::zero() {
                        cuts.push(at_end);
                    }
                }
            }
        }
        if !parametric {
            continue;
        }
        if is_critical {
            let degree: i64 = poly.degree(0)?;
            if degree >= 2 {
                cuts.push(expression(poly.discriminant()?)?);
            }
            if refine {
                for end in [a, b] {
                    let mut derivative: Basic = e.clone();
                    for _ in 0..(degree - 1).max(0) {
                        derivative = crate::core::function::diff(&derivative, &[(x.clone(), 1)])?;
                        if !infinite(end) {
                            cuts.push(crate::core::subs::subs(&derivative, x, end)?);
                        }
                    }
                }
            }
        }
        if is_critical || unbounded {
            cuts.push(poly.LC()?);
        }
    }
    for (i, first) in in_x.iter().enumerate() {
        for second in &in_x[i + 1..] {
            let mut free: BTreeSet<Basic> = first.as_expr()?.free_symbols();
            free.extend(second.as_expr()?.free_symbols());
            if free.iter().any(|s| s != x) {
                cuts.push(expression(first.resultant(second)?)?);
            }
        }
    }
    if (!a.free_symbols().is_empty() || !b.free_symbols().is_empty()) && !unbounded {
        // the ends meet, and the range turns round
        cuts.push(crate::core::add::sub(b, a)?);
    }
    let singular_factors: Vec<Basic> = critical.into_iter().filter(|e| e.has(x)).collect();
    Ok(Some((cuts, singular_factors)))
}

fn relations_of(statement: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for node in statement.preorder() {
        if matches!(node.head(), Head::Relational(_)) && !found.contains(&node) {
            found.push(node);
        }
    }
    found
}

/// The differences of the sides of the relations among the statements;
/// `None` when a statement on the parameters is not a polynomial relation
/// (`_statement_polynomials`).
fn statement_polynomials(statements: &[Basic], parameters: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: Vec<Basic> = Vec::new();
    for statement in statements {
        if !statement.free_symbols().iter().any(|s| parameters.contains(s)) {
            continue;
        }
        let atoms: Vec<Basic> = relations_of(statement);
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for atom in &atoms {
            found.push(crate::core::add::sub(&atom.args()[0], &atom.args()[1])?);
            rule.insert(atom.clone(), true_());
        }
        let rest: Basic = statement.xreplace(&rule);
        if rest.free_symbols().iter().any(|s| parameters.contains(s)) {
            return Ok(None);
        }
    }
    Ok(Some(found))
}

/// A relation of the statements with its difference as a product: the
/// sign of the constant and the factors of the space with their
/// multiplicities (`_Signed`).
type Signed = (Basic, i32, Vec<(usize, u32)>);

/// The relations among the statements, each with the sign of its
/// difference written on the signs of the factors of the space; `None`
/// when a difference is not a product of them (`_signed_relations`).
fn signed_relations(statements: &[Basic], gens: &[Basic], factors: &[Basic]) -> PolyResult<Option<Vec<Signed>>> {
    let mut found: Vec<Signed> = Vec::new();
    let origin: Sample = gens.iter().map(|p| (p.clone(), Basic::zero())).collect();
    for statement in statements {
        for atom in relations_of(statement) {
            let difference: Basic = crate::core::add::sub(&atom.args()[0], &atom.args()[1])?;
            if difference.free_symbols().iter().any(|s| !gens.contains(s)) {
                return Ok(None);
            }
            let Some(poly) = soft(Poly::new(&difference, gens))? else {
                return Ok(None);
            };
            if !poly.domain.params.is_empty() {
                return Ok(None);
            }
            let Some((constant, parts)) = soft(poly.factor_list())? else {
                return Ok(None);
            };
            let Some(value) = constant.as_rational().filter(|_| constant.is_number_node()).cloned() else {
                return Ok(None);
            };
            if value == Rat::ZERO {
                return Ok(None);
            }
            let mut sign: i32 = if numer(&value) > Int::ZERO { 1 } else { -1 };
            let mut powers: Vec<(usize, u32)> = Vec::new();
            for (part, multiplicity) in parts {
                let e: Basic = part.as_expr()?;
                let multiplicity: u32 = u32::try_from(multiplicity).unwrap_or(u32::MAX);
                if let Some(index) = factors.iter().position(|f| *f == e) {
                    powers.push((index, multiplicity));
                    continue;
                }
                // (a factor which is never zero: its sign anywhere)
                let at = signs_at(std::slice::from_ref(&e), &origin)?;
                let Some(at) = at else {
                    return Ok(None);
                };
                if at[0] == 0 || !never_zero(&e)? {
                    return Ok(None);
                }
                if at[0] < 0 && multiplicity % 2 == 1 {
                    sign = -sign;
                }
            }
            found.push((atom, sign, powers));
        }
    }
    Ok(Some(found))
}

fn verdicts(statements: &[Basic], rule: &HashMap<Basic, Basic>) -> PolyResult<Vec<Basic>> {
    statements
        .iter()
        .map(|statement| crate::core::function::xreplace_evaluated(statement, rule))
        .collect()
}

/// Whether the statements hold on a cell with these signs of the factors;
/// `None` when that is not decided (`_holds_by_signs`).
fn holds_by_signs(statements: &[Basic], signed: Option<&[Signed]>, signs: &[i32]) -> PolyResult<Option<bool>> {
    let Some(signed) = signed else {
        return Ok(None);
    };
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (atom, constant, powers) in signed {
        let mut sign: i32 = *constant;
        for (index, multiplicity) in powers {
            sign *= signs[*index].pow(*multiplicity);
        }
        let truth: bool = match atom.head() {
            Head::Relational(RelOp::Gt) => sign > 0,
            Head::Relational(RelOp::Ge) => sign >= 0,
            Head::Relational(RelOp::Lt) => sign < 0,
            Head::Relational(RelOp::Le) => sign <= 0,
            Head::Relational(RelOp::Eq) => sign == 0,
            Head::Relational(RelOp::Ne) => sign != 0,
            _ => return Ok(None),
        };
        rule.insert(atom.clone(), crate::core::logic::boolean(truth));
    }
    let found: Vec<Basic> = verdicts(statements, &rule)?;
    if found.iter().all(|v| *v == true_()) {
        return Ok(Some(true));
    }
    if found.iter().any(|v| *v == false_()) {
        return Ok(Some(false));
    }
    Ok(None)
}

/// Whether the factor is a polynomial in one parameter without real roots
/// (`_never_zero`).
fn never_zero(factor: &Basic) -> PolyResult<bool> {
    let symbols: BTreeSet<Basic> = factor.free_symbols();
    if symbols.len() != 1 {
        return Ok(false);
    }
    let p: &Basic = symbols.iter().next().expect("one symbol");
    if !p.is_symbol() {
        return Ok(false);
    }
    Ok(soft(crate::polys::complexrootof::real_roots(factor, Some(p), true))?.is_some_and(|roots| roots.is_empty()))
}

fn rule_of(values: &Sample) -> HashMap<Basic, Basic> {
    values.iter().cloned().collect()
}

fn signs_at(factors: &[Basic], values: &Sample) -> PolyResult<Option<Vec<i32>>> {
    let rule: HashMap<Basic, Basic> = rule_of(values);
    let mut signs: Vec<i32> = Vec::new();
    for factor in factors {
        let at: Basic = crate::core::function::xreplace_evaluated(factor, &rule)?;
        let Some(value) = at.as_rational().filter(|_| at.is_number_node()) else {
            return Ok(None);
        };
        signs.push(if *value > Rat::ZERO {
            1
        } else if *value < Rat::ZERO {
            -1
        } else {
            0
        });
    }
    Ok(Some(signs))
}

fn holds(statements: &[Basic], values: &Sample) -> PolyResult<Option<bool>> {
    let found: Vec<Basic> = verdicts(statements, &rule_of(values))?;
    if found.iter().all(|v| *v == true_()) {
        return Ok(Some(true));
    }
    if found.iter().all(|v| *v == true_() || *v == false_()) {
        return Ok(Some(false));
    }
    Ok(None)
}

/// The steps by which a sample is moved to find other points of its
/// region (`_STEPS`).
fn steps() -> [Rat; 6] {
    let r = crate::numbers::rat;
    [r(1, 3), r(-1, 3), r(1, 7), r(-1, 7), r(3, 2), r(-3, 2)]
}

/// Other rational points of the region, near the samples of its cells
/// (`_more_samples`).
fn more_samples(region: &mut Region, parameters: &[Basic], factors: &[Basic], statements: &[Basic]) -> PolyResult<()> {
    let bases: Vec<Sample> = region.samples.clone();
    for base in &bases {
        for step in steps() {
            for p in parameters {
                if region.samples.len() >= SAMPLES {
                    return Ok(());
                }
                let mut moved: Sample = base.clone();
                for entry in moved.iter_mut() {
                    if entry.0 == *p {
                        entry.1 = crate::core::add::add(&[entry.1.clone(), Basic::from_rational(step.clone())])?;
                    }
                }
                if region.samples.contains(&moved) {
                    continue;
                }
                if signs_at(factors, &moved)?.as_deref() == Some(region.signs.as_slice())
                    && holds(statements, &moved)? == Some(true)
                {
                    region.samples.push(moved);
                }
            }
        }
    }
    Ok(())
}

/// The space of the real `parameters` of `Integral(f, (x, a, b))` cut where
/// a singularity of `f` enters or leaves the range, where two of them meet
/// or one goes to infinity, and at the bounds of the polynomial
/// `statements`; `None` when `f` is not built from polynomials with
/// rational coefficients by rational powers and logarithms, when a
/// statement is not polynomial, or when the decomposition has more factors
/// or cells than a case analysis can use (`parameter_space`).
pub fn parameter_space(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    parameters: &[Basic],
    statements: &[Basic],
    refine: bool,
) -> PolyResult<Option<ParameterSpace>> {
    let mut gens: Vec<Basic> = parameters.to_vec();
    gens.sort_by_key(|p| match p.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => p.to_string(),
    });
    let mut free: BTreeSet<Basic> = f.free_symbols();
    free.extend(a.free_symbols());
    free.extend(b.free_symbols());
    if gens.is_empty() || free.iter().any(|s| s != x && !gens.contains(s)) || a.has(x) || b.has(x) {
        return Ok(None);
    }
    for end in [a, b] {
        if !infinite(end)
            && !is_rational_number(end)
            && (end.free_symbols().is_empty() || factors_of(end, &gens)?.is_none())
        {
            return Ok(None);
        }
    }
    let found = cut_polynomials(f, x, a, b, &gens, refine)?;
    let bounds = statement_polynomials(statements, &gens)?;
    let (Some((cuts, polynomials)), Some(bounds)) = (found, bounds) else {
        return Ok(None);
    };
    let mut factors: Vec<Basic> = Vec::new();
    for e in cuts.iter().chain(bounds.iter()) {
        if e.free_symbols().is_empty() {
            if *e == Basic::zero() {
                return Ok(None);
            }
            continue;
        }
        let Some(parts) = factors_of(e, &gens)? else {
            return Ok(None);
        };
        for part in parts {
            if !part.free_symbols().is_empty() && !factors.contains(&part) && !never_zero(&part)? {
                factors.push(part);
            }
        }
    }
    if factors.is_empty() || factors.len() > MAX_FACTORS {
        return Ok(None);
    }
    // the real part of the radicand at a pair of poles keeps its sign in a
    // region, which has parts of different forms otherwise (the bug:
    // 1/((t**2 + a)*sqrt(t + b)) over (1, oo) had no value for b**2 > -a > 0,
    // where b > 0 or b < 0); and where the imaginary part vanishes too, on no
    // wall, the real form of the one sign is not that of the other (the bug:
    // 1/((t**2 - a*t + 1)*sqrt(t**2 + b)) over (0, 1) was 0 at a = 0, b =
    // 1/4); and the cells on which the imaginary part vanishes have a sample,
    // at which a value of the region must hold (`hidden`)
    let mut hidden: Vec<Basic> = Vec::new();
    for (imaginary, real) in pole_pair_polynomials(f, x, &gens)? {
        for (e, is_real) in [(real, true), (imaginary, false)] {
            for part in factors_of(&e, &gens)?.unwrap_or_default() {
                let known: bool = factors.contains(&part) || (!is_real && hidden.contains(&part));
                if !part.free_symbols().is_empty() && !known && !never_zero(&part)? {
                    if is_real {
                        factors.push(part);
                    } else {
                        hidden.push(part);
                    }
                }
            }
        }
    }
    hidden.retain(|part| !factors.contains(part));
    let mut curved: bool = false;
    for part in &hidden {
        let mut linear: bool = false;
        for p in gens.iter().filter(|p| part.has(p)) {
            linear = linear || Poly::new(part, std::slice::from_ref(p))?.degree(0)? == 1;
        }
        curved = curved || !linear;
    }
    if curved {
        // (a curve which may have no rational point: a wall)
        factors.append(&mut hidden);
    }
    let mut cutting: Vec<Basic> = factors.clone();
    cutting.extend(hidden.iter().cloned());
    let Some(cad) = soft(crate::polys::cad::lifting::cylindrical_algebraic_decomposition(
        &cutting, &gens, None,
    ))?
    else {
        return Ok(None);
    };
    let mut realised: BTreeSet<Vec<i32>> = BTreeSet::new();
    let mut points: Vec<(Vec<i32>, Option<Sample>)> = Vec::new();
    let mut regions: Vec<Region> = Vec::new();
    let mut full: usize = 0;
    let mut on_hidden: Vec<(Vec<i32>, Sample)> = Vec::new();
    let signed: Option<Vec<Signed>> = signed_relations(statements, &gens, &factors)?;
    for cell in cad.cells() {
        let mut signs: Vec<i32> = cell.signs.lock().expect("unpoisoned signs").clone();
        signs.truncate(factors.len());
        if !hidden.is_empty() && cell.dimension() < gens.len() && signs.iter().all(|sign| *sign != 0) {
            // (a cell of a hidden polynomial, inside a region)
            if cell.point.iter().all(|coordinate| coordinate.is_rational()) {
                let mut at: Sample = Vec::new();
                for (p, coordinate) in gens.iter().zip(cell.point.iter()) {
                    at.push((p.clone(), Basic::from_rational(coordinate.rational_value()?)));
                }
                if holds(statements, &at)? == Some(true) {
                    on_hidden.push((signs, at));
                }
            }
            continue;
        }
        if cell.dimension() < gens.len() {
            // a cell of a wall: within the assumptions unless the signs of
            // the factors refute a statement
            if holds_by_signs(statements, signed.as_deref(), &signs)? != Some(false) {
                realised.insert(signs.clone());
                if cell.dimension() == 0 {
                    let mut at: Option<Sample> = Some(Vec::new());
                    for (p, coordinate) in gens.iter().zip(cell.point.iter()) {
                        if at.is_none() || !coordinate.is_rational() {
                            at = None;
                            continue;
                        }
                        if let Some(at) = at.as_mut() {
                            at.push((p.clone(), Basic::from_rational(coordinate.rational_value()?)));
                        }
                    }
                    let kept: bool = match &at {
                        None => true,
                        Some(at) => holds(statements, at)? != Some(false),
                    };
                    if kept {
                        points.push((signs, at));
                    }
                }
            }
            continue;
        }
        full += 1;
        if full > MAX_CELLS {
            return Ok(None);
        }
        let mut sample: Sample = Vec::new();
        for (p, coordinate) in gens.iter().zip(cell.point.iter()) {
            sample.push((p.clone(), Basic::from_rational(coordinate.rational_value()?)));
        }
        let Some(admitted) = holds(statements, &sample)? else {
            return Ok(None);
        };
        if !admitted {
            continue;
        }
        realised.insert(signs.clone());
        match regions.iter_mut().find(|region| region.signs == signs) {
            Some(region) => region.samples.push(sample),
            None => regions.push(Region {
                signs,
                samples: vec![sample],
                cells: 0,
            }),
        }
    }
    if regions.is_empty() {
        return Ok(None);
    }
    let mut counted: Vec<Region> = regions
        .into_iter()
        .map(|mut region| {
            let inside = on_hidden.iter().filter(|(signs, _)| *signs == region.signs);
            region
                .samples
                .extend(inside.take(HIDDEN_SAMPLES).map(|(_, at)| at.clone()));
            let cells: usize = region.samples.len();
            Region {
                signs: region.signs,
                samples: region.samples,
                cells,
            }
        })
        .collect();
    for region in counted.iter_mut() {
        more_samples(region, &gens, &factors, statements)?;
    }
    Ok(Some(ParameterSpace {
        parameters: gens,
        factors,
        regions: counted,
        realised,
        polynomials,
        points,
    }))
}
