//! The cases of the parameters by the order of the kinks of an absolute
//! value and by the zero of a linear denominator (the part of
//! `sympy_extras/integrals/definite.py` after `_conditional_integral`:
//! `_absolute_value_orders`, `_decided`, `_outside_integrals`, `_rank`,
//! `_on_piece`, `_linear_denominator_cases`).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use super::integrands::{frequencies, is_polynomial, poly_in};
use super::parameter_cases::unevaluated_piecewise;
use super::{
    a2, caught, d2, definite_integral, exp, expand, fresh, has_head, int, is_false_b, is_number, is_true_b,
    is_unevaluated, log, m2, mul_all, mul_args, ng, p2, pairs, rel_op, s2, subs, to_float, true_b, verify_numerically,
    with, xr, yes, OptCV, Options, MAX_DEPTH,
};
use crate::assumptions::ask::ask;
use crate::assumptions::sat::{satisfiable, Sat};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::core::logic::{and_, false_, not_, or_};
use crate::core::relational as rl;
use crate::error::PolyResult;
use crate::functions::elementary::complexes::{abs_, im, re};
use crate::integrals::conditions::{conjuncts, ConditionalValue};
use crate::polys::polytools::{factor, factor_list, Poly};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The most kinks of an absolute value whose orders are enumerated
/// (`_ORDERED_KINKS`).
const ORDERED_KINKS: usize = 3;

/// The permutations of `items` in the order of `itertools.permutations`.
fn permutations(items: &[Basic]) -> Vec<Vec<Basic>> {
    if items.is_empty() {
        return vec![Vec::new()];
    }
    let mut found: Vec<Vec<Basic>> = Vec::new();
    for (i, first) in items.iter().enumerate() {
        let mut rest: Vec<Basic> = items.to_vec();
        rest.remove(i);
        for tail in permutations(&rest) {
            let mut one: Vec<Basic> = vec![first.clone()];
            one.extend(tail);
            found.push(one);
        }
    }
    found
}

fn unique(items: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for e in items {
        if !found.contains(&e) {
            found.push(e);
        }
    }
    found
}

fn unsatisfiable(formula: &Basic) -> PolyResult<bool> {
    let verdict: Option<Sat> = crate::timeout::attempt_within(Some(2.0), || satisfiable(formula, &[], None))?;
    Ok(matches!(verdict, Some(Sat::Unsatisfiable)))
}

/// Whether `[a, b]` is a finite range with numerical ends.
pub(super) fn numerical_range(a: &Basic, b: &Basic) -> bool {
    [a, b].iter().all(|end| is_number(end) && yes(end, Predicate::finite))
}

/// The zero of a polynomial of degree one in `x` with a real number for its
/// slope.
fn zero_of(linear: &Basic, x: &Basic) -> OptR {
    let Some(line) = poly_in(linear, x)? else {
        return Ok(None);
    };
    if line.degree(0)? != 1 {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = line.all_coeffs()?;
    let (slope, offset) = (&coefficients[0], &coefficients[1]);
    if !is_number(slope) || !yes(slope, Predicate::extended_real) {
        return Ok(None);
    }
    d2(&ng(offset)?, slope).map(Some)
}

/// The kinks: the zeros of the factors of the absolute values and of the
/// relations of the conditions (not inside an unevaluated integral, the
/// branch of an earlier integration which holds for no real value); `None`
/// for an integrand of another kind.
fn kinks_of(f: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut points: Vec<Basic> = Vec::new();
    for node in outside_integrals(f) {
        if !node.has(x) {
            continue;
        }
        if node.is_function(Function::Abs) {
            let argument: &Basic = &node.args()[0];
            if !is_polynomial(argument, x) {
                return Ok(None);
            }
            let factors = match factor_list(argument, std::slice::from_ref(x)) {
                Ok((_, factors)) => factors,
                Err(e) if caught(&e, true) => return Ok(None),
                Err(e) => return Err(e),
            };
            for (linear, _) in factors {
                if linear.has(x) {
                    let Some(zero) = zero_of(&linear, x)? else {
                        return Ok(None);
                    };
                    points.push(zero);
                }
            }
        } else if rel_op(&node).is_some() {
            let Some(zero) = zero_of(&s2(&node.args()[0], &node.args()[1])?, x)? else {
                return Ok(None);
            };
            points.push(zero);
        } else if matches!(node.head(), Head::Function(_) | Head::Undefined(_)) {
            return Ok(None);
        } else if node.is_pow() {
            let n: &Basic = &node.args()[1];
            if !(n.is_integer_value() && yes(n, Predicate::extended_nonnegative)) {
                return Ok(None);
            }
        }
    }
    Ok(Some(points))
}

/// A piecewise polynomial over a finite range with numerical ends: a
/// polynomial in `x` times absolute values of products of linear factors in
/// `x` (or a `Piecewise` of such with conditions linear in `x`), whose kinks
/// `r` depend on the parameters (at most [`ORDERED_KINKS`] of them). In each
/// order of the kinks and the ends the sign of every `x - r` is fixed on each
/// piece of the range between them, so the integral is a polynomial: a case
/// of its own (non-strict inequalities, the value being continuous; the
/// absolute value of a factor free of `x` is resolved by the order where it
/// can be). The orders which the assumptions refute are left out (the bug:
/// `Abs((t1 - t2)*(t1 - t3)*(t2 - t3))` over `(0, 1)` was left unevaluated,
/// and so the iterated integral over the unit cube, `1/30`, Selberg's
/// integral at `beta = 0`, sympy/sympy#6416) (`_absolute_value_orders`).
pub fn absolute_value_orders(f: &Basic, x: &Basic, a: &Basic, b: &Basic, facts: &[Basic]) -> OptCV {
    if !numerical_range(a, b)
        || !is_true_b(&rl::lt(a, b)?)
        || !has_head(f, &|h| matches!(h, Head::Function(Function::Abs) | Head::Piecewise))
    {
        return Ok(None);
    }
    let Some(points) = kinks_of(f, x)? else {
        return Ok(None);
    };
    let points: Vec<Basic> = unique(points);
    let kinks: Vec<Basic> = points
        .iter()
        .filter(|p| !p.free_symbols().is_empty())
        .cloned()
        .collect();
    if kinks.len() > ORDERED_KINKS || kinks.iter().any(|p| is(p, Predicate::extended_real) == Some(false)) {
        return Ok(None);
    }
    let mut fixed: Vec<(f64, Basic)> = Vec::new();
    for p in points.iter().filter(|p| p.free_symbols().is_empty()) {
        if is_true_b(&rl::lt(a, p)?) && is_true_b(&rl::lt(p, b)?) {
            fixed.push((to_float(p).unwrap_or(f64::NAN), p.clone()));
        }
    }
    fixed.sort_by(|p, q| p.0.total_cmp(&q.0));
    let mut merged: Vec<(Basic, Basic)> = Vec::new();
    for order in permutations(&kinks) {
        let n: usize = order.len();
        for below in 0..=n {
            for above in 0..=n - below {
                let mut relations: Vec<Basic> = Vec::new();
                for w in order.windows(2) {
                    relations.push(rl::le(&w[0], &w[1])?);
                }
                if below > 0 {
                    relations.push(rl::le(&order[below - 1], a)?);
                }
                if below < n {
                    relations.push(rl::ge(&order[below], a)?);
                }
                if above > 0 {
                    relations.push(rl::ge(&order[n - above], b)?);
                }
                if n > above {
                    relations.push(rl::le(&order[n - above - 1], b)?);
                }
                let inside: &[Basic] = &order[below..n - above];
                // the numbers inside the range among the kinks inside: each between two of them, a case of
                // its own
                let mut arrangements: Vec<Vec<Basic>> = vec![Vec::new()];
                for (_, p) in &fixed {
                    let mut grown: Vec<Vec<Basic>> = Vec::new();
                    for extra in &arrangements {
                        for slot in 0..=inside.len() {
                            let mut more: Vec<Basic> = extra.clone();
                            if slot > 0 {
                                more.push(rl::ge(p, &inside[slot - 1])?);
                            }
                            if slot < inside.len() {
                                more.push(rl::le(p, &inside[slot])?);
                            }
                            grown.push(more);
                        }
                    }
                    arrangements = grown;
                }
                let placed: Vec<Basic> = fixed.iter().map(|(_, p)| p.clone()).collect();
                for extra in arrangements {
                    let mut all: Vec<Basic> = relations.clone();
                    all.extend(extra);
                    let condition: Basic = and_(&all);
                    if is_false_b(&condition) || unsatisfiable(&and_(&with(facts, std::slice::from_ref(&condition))))? {
                        continue;
                    }
                    // (decided inside the case, where the inequalities are strict: the value is continuous up
                    // to its walls)
                    let mut strict: Vec<Basic> = Vec::new();
                    for r in conjuncts(&condition) {
                        strict.push(match rel_op(&r) {
                            Some(RelOp::Le) => rl::lt(&r.args()[0], &r.args()[1])?,
                            Some(RelOp::Ge) => rl::gt(&r.args()[0], &r.args()[1])?,
                            _ => r,
                        });
                    }
                    if unsatisfiable(&and_(&with(facts, &strict)))? {
                        continue;
                    }
                    let mut known: Vec<Basic> = facts.to_vec();
                    known.extend(strict);
                    let mut among: Vec<Basic> = vec![a.clone()];
                    among.extend(inside.iter().cloned());
                    among.extend(placed.iter().cloned());
                    let mut ends: Vec<(usize, Basic)> = Vec::new();
                    for p in unique([a.clone(), b.clone()].into_iter().chain(among[1..].iter().cloned())) {
                        ends.push((rank(&p, &among, &known)?, p));
                    }
                    ends.sort_by_key(|(k, _)| *k);
                    if ends[0].1 != *a || ends[ends.len() - 1].1 != *b {
                        return Ok(None);
                    }
                    let mut total: Basic = Basic::zero();
                    for w in ends.windows(2) {
                        let (left, right) = (&w[0].1, &w[1].1);
                        let mut there: Vec<Basic> = known.clone();
                        there.push(rl::ge(left, a)?);
                        there.push(rl::le(right, b)?);
                        let Some(piece) = on_piece(f, x, left, right, &there)? else {
                            return Ok(None);
                        };
                        // (a coefficient whose domain is not ported, a float or I: CoercionFailed; pi is in
                        // ZZ[pi], sqrt(2) in EX)
                        let Some(poly) = poly_in(&expand(&piece)?, x)? else {
                            return Ok(None);
                        };
                        let coefficients: Vec<Basic> = poly.all_coeffs()?;
                        let mut terms: Vec<Basic> = Vec::new();
                        for (i, c) in coefficients.iter().enumerate() {
                            let k: Basic = int((coefficients.len() - i) as i64);
                            terms.push(d2(&m2(c, &p2(x, &k)?)?, &k)?);
                        }
                        let primitive: Basic = crate::core::add::add(&terms)?;
                        total = s2(&a2(&total, &subs(&primitive, x, right)?)?, &subs(&primitive, x, left)?)?;
                    }
                    let value: Basic = factor(&expand(&total)?, &[], false, true)?;
                    match merged.iter_mut().find(|(v, _)| *v == value) {
                        Some((_, c)) => *c = or_(&[c.clone(), condition]),
                        None => merged.push((value, condition)),
                    }
                }
            }
        }
    }
    if merged.is_empty() {
        return Ok(None);
    }
    let mut parameters = f.free_symbols();
    parameters.remove(x);
    let mut real: bool = true;
    for p in &parameters {
        if !yes(p, Predicate::extended_real) {
            let statement: Basic = crate::assumptions::facts::element(p, &crate::sets::sets::reals())?;
            if ask(&statement, facts, None)? != Some(true) {
                real = false;
                break;
            }
        }
    }
    if !real {
        // (the orders hold for real parameters only: the unevaluated integral for the others)
        let conditions: Vec<Basic> = merged.iter().map(|(_, c)| c.clone()).collect();
        return Ok(Some(ConditionalValue::new(
            unevaluated_piecewise(&merged),
            or_(&conditions),
        )));
    }
    if merged.len() == 1 {
        return Ok(Some(ConditionalValue::new(merged.remove(0).0, true_b())));
    }
    // (the orders cover every real value of the parameters: the last case is the rest)
    if let Some(last) = merged.last_mut() {
        last.1 = true_b();
    }
    Ok(Some(ConditionalValue::new(unevaluated_piecewise(&merged), true_b())))
}

/// Whether `condition` holds under `known`, relation by relation (`ask`
/// leaves a conjunction undecided whose one relation is false) (`_decided`).
fn decided(condition: &Basic, known: &[Basic]) -> PolyResult<Option<bool>> {
    if is_true_b(condition) {
        return Ok(Some(true));
    }
    if is_false_b(condition) {
        return Ok(Some(false));
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for relation in condition.atoms(Some(&|n: &Basic| rel_op(n).is_some())) {
        if let Some(holds) = ask(&relation, known, None)? {
            rule.insert(relation, if holds { true_b() } else { false_() });
        }
    }
    let found: Basic = if rule.is_empty() {
        condition.clone()
    } else {
        crate::core::function::xreplace_evaluated(condition, &rule)?
    };
    if is_true_b(&found) {
        return Ok(Some(true));
    }
    if is_false_b(&found) {
        return Ok(Some(false));
    }
    ask(&found, known, None)
}

/// The nodes of `e`, parents first, without those inside an unevaluated
/// `Integral` (`_outside_integrals`).
pub(super) fn outside_integrals(e: &Basic) -> Vec<Basic> {
    fn collect(e: &Basic, found: &mut Vec<Basic>) {
        if matches!(e.head(), Head::Integral) {
            return;
        }
        found.push(e.clone());
        for argument in e.args() {
            collect(argument, found);
        }
    }
    let mut found: Vec<Basic> = Vec::new();
    collect(e, &mut found);
    found
}

/// The number of the points `among` (the lower end, the kinks inside and the
/// numbers placed among them) below `p` under the relations `known` (the
/// order of a case of [`absolute_value_orders`]) (`_rank`).
fn rank(p: &Basic, among: &[Basic], known: &[Basic]) -> PolyResult<usize> {
    let mut count: usize = 0;
    for q in among {
        if q != p && ask(&rl::le(q, p)?, known, None)? == Some(true) {
            count += 1;
        }
    }
    Ok(count)
}

/// `f` on the piece `(left, right)` of the range: each absolute value with
/// its sign there and each `Piecewise` by the branch which holds there,
/// decided by the relations `known` (`x` taken strictly between the ends);
/// `None` when one is not decided (`_on_piece`).
fn on_piece(f: &Basic, x: &Basic, left: &Basic, right: &Basic, known: &[Basic]) -> OptR {
    let kink = |n: &Basic| n.is_function(Function::Abs) || matches!(n.head(), Head::Piecewise);
    let middle: Basic = fresh("m", &[(Predicate::real, true)]);
    let mut inner: Vec<Basic> = known.to_vec();
    inner.push(rl::gt(&middle, left)?);
    inner.push(rl::lt(&middle, right)?);
    // (the bounds of the ends carried to the point, which ask does not chain: s <= left gives s < middle, right
    // <= s gives middle < s)
    for fact in known {
        let (small, big) = match rel_op(fact) {
            Some(RelOp::Le | RelOp::Lt) => (&fact.args()[0], &fact.args()[1]),
            Some(RelOp::Ge | RelOp::Gt) => (&fact.args()[1], &fact.args()[0]),
            _ => continue,
        };
        if big == left && small != right {
            inner.push(rl::lt(small, &middle)?);
        }
        if small == right && big != left {
            inner.push(rl::lt(&middle, big)?);
        }
    }
    let zero: Basic = Basic::zero();
    let mut g: Basic = subs(f, x, &middle)?;
    for _ in 0..MAX_DEPTH * 4 {
        let innermost: Vec<Basic> = unique(
            outside_integrals(&g)
                .into_iter()
                .filter(|node| kink(node) && !outside_integrals(node)[1..].iter().any(kink)),
        );
        if innermost.is_empty() {
            if has_head(&g, &|h| matches!(h, Head::Integral)) {
                return Ok(None);
            }
            return subs(&g, &middle, x).map(Some);
        }
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for node in innermost {
            if node.is_function(Function::Abs) {
                let argument: Basic = node.args()[0].clone();
                if ask(&rl::ge(&argument, &zero)?, &inner, None)? == Some(true) {
                    rule.insert(node, argument);
                } else if ask(&rl::le(&argument, &zero)?, &inner, None)? == Some(true) {
                    rule.insert(node, ng(&argument)?);
                } else if argument.has(&middle) {
                    return Ok(None);
                }
                continue;
            }
            let mut chosen: Option<Basic> = None;
            for (value, condition) in pairs(&node) {
                match decided(&condition, &inner)? {
                    None => return Ok(None),
                    Some(true) => {
                        chosen = Some(value);
                        break;
                    }
                    Some(false) => {}
                }
            }
            let Some(chosen) = chosen else {
                return Ok(None);
            };
            rule.insert(node, chosen);
        }
        if rule.is_empty() {
            // absolute values of the parameters alone, kept
            if has_head(&g, &|h| matches!(h, Head::Piecewise)) {
                return Ok(None);
            }
            return subs(&g, &middle, x).map(Some);
        }
        g = crate::core::function::xreplace_evaluated(&g, &rule)?;
    }
    Ok(None)
}

/// `N(x)/(alpha + beta*x)` over a finite range `(p, q)` with numerical ends,
/// `N` a combination of sines, cosines and exponentials of real multiples of
/// `I*x` free of the parameters, `alpha` and `beta` with parameters: with `c
/// = alpha/beta` and `u = x + c`, each term `exp(I*w*x)/(beta*u)` integrates
/// to `exp(-I*w*c)*(Ci(|w|*u) + I*sign(w)*Si(|w|*u))/beta` (`log(u)` for `w =
/// 0`), whose path `(p + c, q + c)` is horizontal and meets the cut of the
/// logarithm only when `c` is real, where it lies on it (a constant `I*pi`,
/// which cancels) unless `-c` falls in `[p, q]`. There the integral diverges,
/// except at the zeros `x0` of `N` in the range, removable singularities,
/// which are cases of their own, `Eq(alpha + beta*x0, 0)`; `beta = 0` is a
/// case too. The bug: `(exp(I*x) + exp(-I*x) + 1)/(a + b*x)` over `(0, 2*pi)`
/// was left unevaluated (sympy/sympy#30448; SymPy's value was 0 at `a = 1, b
/// = 0`, where the integral is `2*pi`) (`_linear_denominator_cases`).
pub(super) fn linear_denominator_cases(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    use crate::functions::elementary::trigonometric::{cos, sin};
    if !numerical_range(a, b)
        || !yes(a, Predicate::extended_real)
        || !yes(b, Predicate::extended_real)
        || f.free_symbols().iter().all(|s| s == x)
    {
        return Ok(None);
    }
    let factors: Vec<Basic> = mul_args(f);
    let linear: Vec<usize> = (0..factors.len())
        .filter(|i| {
            let e: &Basic = &factors[*i];
            e.is_pow() && e.args()[1] == int(-1) && e.args()[0].has(x) && is_polynomial(&e.args()[0], x)
        })
        .collect();
    let [at] = linear.as_slice() else {
        return Ok(None);
    };
    let denominator: Basic = factors[*at].args()[0].clone();
    let mut others: Vec<Basic> = factors.clone();
    others.remove(*at);
    let numerator: Basic = mul_all(&others)?;
    if numerator.free_symbols().iter().any(|s| s != x) || !numerator.has(x) {
        return Ok(None);
    }
    let Some(line): Option<Poly> = poly_in(&denominator, x)? else {
        return Ok(None);
    };
    if line.degree(0)? != 1 {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = line.all_coeffs()?;
    let (beta, alpha) = (&coefficients[0], &coefficients[1]);
    let zero: Basic = Basic::zero();
    let Some(terms) = frequencies(&numerator, x)? else {
        return Ok(None);
    };
    if terms.iter().all(|(_, w)| *w == zero) {
        return Ok(None);
    }
    let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
    let ci = |e: &Basic| super::apply(Function::Ci, std::slice::from_ref(e));
    let si = |e: &Basic| super::apply(Function::Si, std::slice::from_ref(e));
    let sign_of = |w: &Basic| -> i64 {
        if yes(w, Predicate::positive) {
            1
        } else {
            -1
        }
    };
    let ordered: bool = is_true_b(&rl::lt(a, b)?);
    let (lower, upper) = if ordered { (a, b) } else { (b, a) };
    let c: Basic = d2(alpha, beta)?;
    let (high, low) = (a2(upper, &c)?, a2(lower, &c)?);
    let mut value: Basic = Basic::zero();
    for (k, w) in &terms {
        if *w == zero {
            value = a2(&value, &m2(k, &s2(&log(&high)?, &log(&low)?)?)?)?;
            continue;
        }
        let size: Basic = abs_(w)?;
        let (top, bottom) = (m2(&size, &high)?, m2(&size, &low)?);
        let sines: Basic = mul_all(&[int(sign_of(w)), i_unit.clone(), s2(&si(&top)?, &si(&bottom)?)?])?;
        let found: Basic = a2(&s2(&ci(&top)?, &ci(&bottom)?)?, &sines)?;
        let phase: Basic = exp(&mul_all(&[int(-1), i_unit.clone(), w.clone(), c.clone()])?)?;
        value = a2(&value, &mul_all(&[k.clone(), phase, found])?)?;
    }
    value = d2(&value, beta)?;
    if !ordered {
        value = ng(&value)?;
    }
    let real_c: Basic = and_(&[
        rl::eq(&im(&c)?, &zero)?,
        rl::ge(&re(&c)?, &ng(upper)?)?,
        rl::le(&re(&c)?, &ng(lower)?)?,
    ]);
    let generic: Basic = and_(&[rl::ne(beta, &zero)?, not_(&real_c)]);
    let timeout: Option<f64> = crate::settings::settings().timeout;
    let checks: bool = crate::settings::settings().numerical_checks;
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    if !beta.free_symbols().is_empty() {
        let at_zero: Option<Basic> = crate::timeout::attempt_within(timeout, || {
            definite_integral(&numerator, x, a, b, &[], &Options::default())
        })?;
        let Some(at_zero) = at_zero.filter(|v| !is_unevaluated(v)) else {
            return Ok(None);
        };
        cases.push((d2(&at_zero, alpha)?, rl::eq(beta, &zero)?));
    }
    // (in sines and cosines: the solver found no real zero of exp(I*x) + 1 + exp(-I*x))
    let mut waves: Vec<Basic> = Vec::new();
    for (k, w) in &terms {
        let angle: Basic = m2(w, x)?;
        waves.push(m2(k, &a2(&cos(&angle)?, &m2(&i_unit, &sin(&angle)?)?)?)?);
    }
    let trigonometric: Basic = crate::core::add::add(&waves)?;
    let range: [Basic; 2] = [rl::ge(x, lower)?, rl::le(x, upper)?];
    let reals: Basic = crate::sets::sets::reals();
    let zeros: Option<Basic> = crate::timeout::attempt_within(timeout, || {
        crate::assumptions::solve::solve(
            std::slice::from_ref(&trigonometric),
            Some(std::slice::from_ref(x)),
            &range,
            Some(&reals),
            false,
        )
    })?;
    let points: Vec<Basic> = match zeros {
        Some(s) if matches!(s.head(), Head::FiniteSet) => s.args().to_vec(),
        Some(s) if matches!(s.head(), Head::EmptySet) => Vec::new(),
        _ => return Ok(None),
    };
    for point in points {
        // a removable singularity at x0, c = -x0: the logarithms of the terms cancel, N(x0) being 0, and Ci(z) -
        // log(z) is EulerGamma + log|w| - Cin(z), Cin entire and even
        let mut removed: Basic = Basic::zero();
        for (k, w) in &terms {
            if *w == zero {
                continue;
            }
            let size: Basic = abs_(w)?;
            let regular = |u: &Basic| -> R {
                if *u == zero {
                    return a2(&Basic::atom(Head::EulerGamma), &log(&size)?);
                }
                let far: Basic = abs_(u)?;
                let even: Basic = s2(&ci(&m2(&size, &far)?)?, &log(&far)?)?;
                a2(
                    &even,
                    &mul_all(&[int(sign_of(w)), i_unit.clone(), si(&m2(&size, u)?)?])?,
                )
            };
            let phase: Basic = exp(&mul_all(&[i_unit.clone(), w.clone(), point.clone()])?)?;
            let difference: Basic = s2(&regular(&s2(upper, &point)?)?, &regular(&s2(lower, &point)?)?)?;
            removed = a2(&removed, &mul_all(&[k.clone(), phase, difference])?)?;
        }
        removed = d2(&removed, beta)?;
        if !ordered {
            removed = ng(&removed)?;
        }
        if checks && alpha.is_symbol() {
            let there: Vec<(Basic, Basic)> = vec![(alpha.clone(), mul_all(&[int(-1), beta.clone(), point.clone()])?)];
            let verdict: Option<bool> = verify_numerically(
                &xr(&removed, &there)?,
                &xr(f, &there)?,
                x,
                a,
                b,
                assumptions,
                2,
                std::slice::from_ref(&point),
            )?;
            if verdict == Some(false) {
                return Ok(None);
            }
        }
        let wall: Basic = rl::eq(&a2(alpha, &m2(beta, &point)?)?, &zero)?;
        cases.push((removed, and_(&[rl::ne(beta, &zero)?, wall])));
    }
    if checks {
        let under: Vec<Basic> = with(assumptions, std::slice::from_ref(&generic));
        if verify_numerically(&value, f, x, a, b, &under, 2, &[])? == Some(false) {
            return Ok(None);
        }
    }
    cases.push((value, generic));
    let conditions: Vec<Basic> = cases.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        unevaluated_piecewise(&cases),
        or_(&conditions),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutations_in_the_order_of_itertools() {
        let found: Vec<String> = permutations(&[int(1), int(2), int(3)])
            .iter()
            .map(|p| p.iter().map(|e| e.to_string()).collect::<String>())
            .collect();
        assert_eq!(found, ["123", "132", "213", "231", "312", "321"]);
        assert_eq!(permutations(&[]).len(), 1);
    }
}
