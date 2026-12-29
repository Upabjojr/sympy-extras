//! Port of the methods of `sympy_extras.core.basic.Basic` and
//! `sympy_extras.core.expr.Expr` which the algorithms do not use and the
//! users do: the canonical dummies ([`as_dummy`], [`dummy_eq`]), the queries
//! with patterns ([`find`], [`replace_pattern`]), the coefficients of a
//! noncommutative expression ([`coeff_of_power`]), [`as_terms`], [`invert`],
//! [`integrate`]; and `symbols`, `comp`.

use std::collections::{BTreeSet, HashMap};

use super::add::{add, sub};
use super::assumptions::{is_number, Predicate};
use super::basic::{Basic, Head};
use super::expr::{as_coeff_mul, factors_of, is, is_false, is_true, is_zero_number, terms_of};
use super::mul::{div, mul};
use super::power::pow;
use super::sorting::sort_key;
use super::symbol::{Dummy, Symbol};
use super::traversal::{bound_symbols, rename_bound, scopes};
use crate::error::{not_ported, polys_error, value_error, PolyError, PolyResult, PolysErrorKind};
use crate::numbers::Rat;

// ---------------------------------------------------------------------
// Basic

/// The bound symbols of the node with the canonical dummies `_0`, `_1`, ...
/// (`canonical_variables`).
pub fn canonical_variables(e: &Basic) -> Vec<(Basic, Basic)> {
    bound_symbols(e)
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, Dummy::new(&i.to_string(), &[]).0))
        .collect()
}

/// The tree with its bound symbols renamed to canonical dummies.
pub fn as_dummy(e: &Basic) -> PolyResult<Basic> {
    renamed(e, &|i: usize| Dummy::new(&i.to_string(), &[]).0, 0)
}

/// [`as_dummy`] with the symbols `make(i)`, `outer` of them taken by the
/// nodes around (`_as_dummy`).
fn renamed(e: &Basic, make: &dyn Fn(usize) -> Basic, outer: usize) -> PolyResult<Basic> {
    let mut node: Basic = e.clone();
    let bound: Vec<Basic> = bound_symbols(&node);
    if !bound.is_empty() {
        let rule: HashMap<Basic, Basic> = bound
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), make(outer + i)))
            .collect();
        node = rename_bound(&node, &rule)?;
    }
    if node.args().is_empty() {
        return Ok(node);
    }
    let mut args: Vec<Basic> = Vec::with_capacity(node.args().len());
    for a in node.args() {
        args.push(renamed(a, make, outer + bound.len())?);
    }
    if args.iter().zip(node.args()).all(|(a, b)| a.ptr_eq(b)) {
        return Ok(node);
    }
    Ok(node.rebuild(args))
}

/// Structural equality up to the names of the bound symbols (and of
/// `symbol`, when given, compared with any symbol of `other`).
pub fn dummy_eq(e: &Basic, other: &Basic, symbol: Option<&Basic>) -> PolyResult<bool> {
    let make = |i: usize| Symbol::new(&format!("_dummy_eq_{}", i), &[]).0;
    let a: Basic = renamed(e, &make, 0)?;
    let b: Basic = renamed(other, &make, 0)?;
    if let Some(symbol) = symbol {
        return Ok(other
            .free_symbols()
            .into_iter()
            .any(|s| a == b.xreplace(&HashMap::from([(s, symbol.clone())]))));
    }
    Ok(a == b)
}

/// Whether one of the `patterns` occurs free: its symbols are free symbols
/// of the tree and substituting it changes the tree (`has_free`).
pub fn has_free(e: &Basic, patterns: &[Basic]) -> PolyResult<bool> {
    crate::simplify::radsimp::has_free(e, patterns)
}

/// Whether one of the `patterns` is a free subtree (`has_xfree`).
pub fn has_xfree(e: &Basic, patterns: &[Basic]) -> bool {
    fn within(e: &Basic, patterns: &[Basic], scope: &BTreeSet<Basic>) -> bool {
        if patterns.contains(e) && e.free_symbols().is_disjoint(scope) {
            return true;
        }
        scopes(e).iter().any(|(a, bound)| {
            let inner: BTreeSet<Basic> = scope.union(bound).cloned().collect();
            within(a, patterns, &inner)
        })
    }
    within(e, patterns, &BTreeSet::new())
}

/// The nodes of the tree, parents before children, which match the pattern
/// (`find`, without the repetitions; `count` is the number of all).
pub fn matching_nodes(e: &Basic, pattern: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        if super::matching::match_pattern(&node, pattern, &[], false)?.is_some() {
            found.push(node);
        }
    }
    Ok(found)
}

/// The number of subtrees matching `pattern` (`count`).
pub fn count(e: &Basic, pattern: &Basic) -> PolyResult<usize> {
    Ok(matching_nodes(e, pattern)?.len())
}

/// The different subtrees matching `pattern` (`find`).
pub fn find(e: &Basic, pattern: &Basic) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    for node in matching_nodes(e, pattern)? {
        if !result.contains(&node) {
            result.push(node);
        }
    }
    Ok(result)
}

/// `replace(pattern, value)`: the subtrees matching a pattern with wilds
/// replaced, bottom up, by `value` with the same wilds; the rebuilt nodes
/// are evaluated and a replaced subtree is not examined again. The mapping
/// is that of the replaced subtrees.
pub fn replace_pattern(
    e: &Basic,
    pattern: &Basic,
    value: &Basic,
    exact: bool,
) -> PolyResult<(Basic, Vec<(Basic, Basic)>)> {
    fn step(
        e: &Basic,
        pattern: &Basic,
        value: &Basic,
        exact: bool,
        mapping: &mut Vec<(Basic, Basic)>,
    ) -> PolyResult<Basic> {
        crate::timeout::check()?;
        let mut node: Basic = e.clone();
        if !node.args().is_empty() {
            let mut args: Vec<Basic> = Vec::with_capacity(node.args().len());
            for a in node.args() {
                args.push(step(a, pattern, value, exact, mapping)?);
            }
            if args.iter().zip(node.args()).any(|(a, b)| !a.ptr_eq(b) && a != b) {
                node = super::function::rebuild_evaluated(&node, args)?;
            }
        }
        let Some(bindings) = super::matching::match_pattern(&node, pattern, &[], exact)? else {
            return Ok(node);
        };
        let rule: HashMap<Basic, Basic> = bindings.into_iter().collect();
        let replacement: Basic = super::function::xreplace_evaluated(value, &rule)?;
        match mapping.iter_mut().find(|(k, _)| *k == node) {
            Some(entry) => entry.1 = replacement.clone(),
            None => mapping.push((node, replacement.clone())),
        }
        Ok(replacement)
    }
    let mut mapping: Vec<(Basic, Basic)> = Vec::new();
    let result: Basic = step(e, pattern, value, exact, &mut mapping)?;
    Ok((result, mapping))
}

// ---------------------------------------------------------------------
// Expr

/// The first argument and the rest, for a sum or a product; `(e, e)`
/// otherwise (`as_two_terms`).
pub fn as_two_terms(e: &Basic) -> (Basic, Basic) {
    if !(e.is_add() || e.is_mul()) || e.args().is_empty() {
        return (e.clone(), e.clone());
    }
    let rest: Vec<Basic> = e.args()[1..].to_vec();
    let tail: Basic = match rest.len() {
        0 if e.is_add() => Basic::zero(),
        0 => Basic::one(),
        1 => rest[0].clone(),
        _ => Basic::new(e.head().clone(), rest),
    };
    (e.args()[0].clone(), tail)
}

/// The expression as one fraction (`normal`).
pub fn normal(e: &Basic) -> PolyResult<Basic> {
    let (n, d) = super::expr::as_numer_denom(e)?;
    if d.is_number_class() {
        if d == Basic::one() {
            return Ok(n);
        }
        // a numerical denominator stays outside: (2*x + 1)/2
        return crate::simplify::radsimp::unevaluated_mul(&[n, pow(&d, &Basic::negative_one())?]);
    }
    div(&n, &d)
}

/// `a // b`, the floor of the exact quotient of two numbers (`_floor_div`).
pub fn floor_div(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    if a.is_number_class() && b.is_number_class() && super::parameters::evaluate() {
        if let (Some(x), Some(y)) = (a.exact_value(), b.exact_value()) {
            if !y.is_zero() {
                return Ok(Basic::integer(crate::numbers::rat_floor(&(x / y))));
            }
        }
    }
    crate::functions::elementary::integers::floor(&div(a, b)?)
}

/// The commutative factors of `e` as a set (a negative number other than
/// `-1` split into `-1` and its absolute value) and the noncommutative ones
/// in order (`_args_cnc`).
fn args_cnc(e: &Basic) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    let factors: Vec<Basic> = factors_of(e);
    let split: usize = factors
        .iter()
        .position(|f| !is_true(f, Predicate::commutative))
        .unwrap_or(factors.len());
    let mut c: Vec<Basic> = factors[..split].to_vec();
    let nc: Vec<Basic> = factors[split..].to_vec();
    if let Some(first) = c.first().cloned() {
        if first.is_number_class() && is_true(&first, Predicate::extended_negative) && first != Basic::negative_one() {
            c.splice(0..1, [Basic::negative_one(), super::mul::neg(&first)?]);
        }
    }
    let mut set: Vec<Basic> = Vec::with_capacity(c.len());
    for f in c {
        if !set.contains(&f) {
            set.push(f);
        }
    }
    Ok((set, nc))
}

/// The product of the factors of a set in a fixed order, then `rest`.
fn set_product(factors: &[Basic], rest: &[Basic]) -> PolyResult<Basic> {
    let mut all: Vec<Basic> = factors.to_vec();
    all.sort_by_cached_key(sort_key);
    all.extend_from_slice(rest);
    mul(&all)
}

fn same_set(a: &[Basic], b: &[Basic]) -> bool {
    a.len() == b.len() && a.iter().all(|x| b.contains(x))
}

/// The common beginning of the lists (`_incommon`).
fn common_beginning(lists: &[Vec<Basic>]) -> Vec<Basic> {
    let Some(first) = lists.first() else {
        return Vec::new();
    };
    let mut n: usize = first.len();
    for l in &lists[1..] {
        n = first[..n].iter().zip(l).take_while(|(a, b)| a == b).count();
    }
    first[..n].to_vec()
}

/// Where `sub` appears in `lst`: its first occurrence from the left for
/// `right`, else its last (`_find`).
fn position_of(lst: &[Basic], sub: &[Basic], right: bool) -> Option<usize> {
    if sub.is_empty() || sub.len() > lst.len() {
        return None;
    }
    let mut windows = lst.windows(sub.len());
    if right {
        windows.position(|w| w == sub)
    } else {
        windows.rposition(|w| w == sub)
    }
}

/// The coefficient of `x**n` among the terms of a sum; for `n = 0` the terms
/// free of `x`; for a noncommutative `x` the coefficient on its left, or on
/// its right with `right` (`Expr.coeff`).
pub fn coeff_of_power(e: &Basic, x: &Basic, n: i64, right: bool) -> PolyResult<Basic> {
    coeff_step(e, x, n, right, true)
}

fn coeff_step(e: &Basic, x: &Basic, n: i64, right: bool, first: bool) -> PolyResult<Basic> {
    let (zero, one) = (Basic::zero(), Basic::one());
    if x.is_number_class() && is_true(x, Predicate::zero) {
        return Ok(zero);
    }
    if x == e {
        return Ok(if n == 1 { one } else { zero });
    }
    if x.is_integer_value() && *x == one {
        let co: Vec<Basic> = terms_of(e)
            .into_iter()
            .filter(|a| {
                let c: Basic = as_coeff_mul(a).0;
                c.is_integer_value() && c == one
            })
            .collect();
        return if co.is_empty() { Ok(zero) } else { add(&co) };
    }
    if n == 0 {
        if terms_of(x).len() > 1 && terms_of(e).len() > 1 {
            let c: Basic = coeff_step(e, x, 1, right, true)?;
            if is_zero_number(&c) {
                return Ok(zero);
            }
            let mut parts: Vec<Basic> = Vec::new();
            for a in terms_of(&c) {
                parts.push(if right {
                    mul(&[x.clone(), a])?
                } else {
                    mul(&[a, x.clone()])?
                });
            }
            return sub(e, &add(&parts)?);
        }
        return Ok(super::expr::as_independent(e, x, true)?.0);
    }
    let x: Basic = pow(x, &Basic::int(n))?;
    let args: Vec<Basic> = terms_of(e);
    let e_commutes: bool = is_true(e, Predicate::commutative);
    let x_commutes: bool = is_true(&x, Predicate::commutative);
    if e_commutes && !x_commutes {
        return Ok(zero);
    }
    if first && args.len() > 1 && !e_commutes && !x_commutes {
        let wanted: Vec<Basic> = factors_of(&x);
        let kept: Vec<Basic> = args
            .iter()
            .filter(|t| {
                let factors: Vec<Basic> = factors_of(t);
                wanted.iter().all(|w| factors.contains(w))
            })
            .cloned()
            .collect();
        let rv: Basic = coeff_step(&add(&kept)?, &x, 1, right, false)?;
        if terms_of(&rv).len() == 1 || !right {
            return Ok(rv);
        }
        let mut splits: Vec<(Vec<Basic>, Vec<Basic>)> = Vec::new();
        for t in terms_of(&rv) {
            splits.push(args_cnc(&t)?);
        }
        if splits.iter().any(|s| !same_set(&s.0, &splits[0].0)) {
            return Ok(rv);
        }
        let mut parts: Vec<Basic> = Vec::new();
        for s in &splits {
            parts.push(mul(&s.1)?);
        }
        return add(&parts);
    }
    let one_commutes: bool = e_commutes || x_commutes;
    let (xargs, nx) = args_cnc(&x)?;
    let mut simple: Vec<Basic> = Vec::new();
    let mut co: Vec<(Vec<Basic>, Vec<Basic>)> = Vec::new();
    for a in &args {
        let (margs, nc) = args_cnc(a)?;
        if xargs.len() > margs.len() {
            continue;
        }
        let resid: Vec<Basic> = margs.iter().filter(|m| !xargs.contains(m)).cloned().collect();
        if resid.len() + xargs.len() == margs.len() {
            if one_commutes {
                simple.push(set_product(&resid, &nc)?);
            } else {
                co.push((resid, nc));
            }
        }
    }
    if one_commutes {
        return if simple.is_empty() { Ok(zero) } else { add(&simple) };
    }
    if co.is_empty() {
        return Ok(zero);
    }
    let left_of = |r: &[Basic], nc: &[Basic]| set_product(r, nc);
    if co.iter().all(|(_, nc)| *nc == co[0].1) {
        if let Some(i) = position_of(&co[0].1, &nx, right) {
            if right {
                return mul(&co[0].1[i + nx.len()..]);
            }
            let mut sums: Vec<Basic> = Vec::new();
            for (r, _) in &co {
                sums.push(set_product(r, &[])?);
            }
            return mul(&[add(&sums)?, mul(&co[0].1[..i])?]);
        }
    }
    let beginning: Vec<Basic> = common_beginning(&co.iter().map(|(_, nc)| nc.clone()).collect::<Vec<_>>());
    if let Some(i) = position_of(&beginning, &nx, right) {
        if !right {
            let mut common: Vec<Basic> = co[0].0.clone();
            for (r, _) in &co[1..] {
                common.retain(|c| r.contains(c));
            }
            return left_of(&common, &beginning[..i]);
        }
        let mut parts: Vec<Basic> = Vec::new();
        for (r, nc) in &co {
            parts.push(left_of(r, &nc[i + nx.len()..])?);
        }
        return add(&parts);
    }
    let mut ending: Vec<Basic> = common_beginning(
        &co.iter()
            .map(|(_, nc)| nc.iter().rev().cloned().collect::<Vec<Basic>>())
            .collect::<Vec<_>>(),
    );
    ending.reverse();
    if let Some(i) = position_of(&ending, &nx, right) {
        if right {
            return mul(&ending[i + nx.len()..]);
        }
        let mut parts: Vec<Basic> = Vec::new();
        for (r, nc) in &co {
            // (nc[:-len(end) + ii] of Python: the end is a proper part of nc
            // or i is not 0, otherwise all the nc are equal, treated above)
            parts.push(left_of(r, &nc[..nc.len() - ending.len() + i])?);
        }
        return add(&parts);
    }
    let mut hit: Option<(usize, usize)> = None;
    for (k, (_, nc)) in co.iter().enumerate() {
        if let Some(i) = position_of(nc, &nx, right) {
            if hit.is_some() {
                return Ok(zero);
            }
            hit = Some((i, k));
        }
    }
    match hit {
        Some((i, k)) if right => mul(&co[k].1[i + nx.len()..]),
        Some((i, k)) => left_of(&co[k].0, &co[k].1[..i]),
        None => Ok(zero),
    }
}

/// A term with its complex coefficient, the exponents of the generators and
/// its noncommutative factors (`TermInfo`).
#[derive(Debug, Clone, PartialEq)]
pub struct TermInfo {
    pub term: Basic,
    pub coefficient: (f64, f64),
    pub monomial: Vec<crate::numbers::Int>,
    pub noncommutative: Vec<Basic>,
}

/// The terms of a sum with their description, and the generators
/// (`as_terms`).
pub fn as_terms(e: &Basic) -> PolyResult<(Vec<TermInfo>, Vec<Basic>)> {
    use crate::numbers::Int;
    struct Row {
        term: Basic,
        coefficient: (f64, f64),
        powers: Vec<(Basic, Int)>,
        noncommutative: Vec<Basic>,
    }
    let mut gens: Vec<Basic> = Vec::new();
    let mut rows: Vec<Row> = Vec::new();
    for term in terms_of(e) {
        let mut coefficient: Basic = Basic::one();
        let mut powers: Vec<(Basic, Int)> = Vec::new();
        let mut noncommutative: Vec<Basic> = Vec::new();
        for f in factors_of(&term) {
            if f.is_number_class() || is_number(&f) {
                coefficient = mul(&[coefficient, f])?;
            } else if is_false(&f, Predicate::commutative) {
                noncommutative.push(f);
            } else {
                let (b, n) = super::exprtools::decompose_power_int(&f)?;
                match powers.iter_mut().find(|(k, _)| *k == b) {
                    Some(entry) => entry.1 += n,
                    None => powers.push((b, n)),
                }
            }
        }
        for (b, _) in &powers {
            if !gens.contains(b) {
                gens.push(b.clone());
            }
        }
        rows.push(Row {
            coefficient: super::random::to_complex(&coefficient)?,
            term,
            powers,
            noncommutative,
        });
    }
    gens.sort_by_cached_key(sort_key);
    let infos: Vec<TermInfo> = rows
        .into_iter()
        .map(|row| TermInfo {
            monomial: gens
                .iter()
                .map(|g| {
                    row.powers
                        .iter()
                        .find(|(b, _)| b == g)
                        .map_or(Int::ZERO, |(_, n)| n.clone())
                })
                .collect(),
            term: row.term,
            coefficient: row.coefficient,
            noncommutative: row.noncommutative,
        })
        .collect();
    Ok((infos, gens))
}

/// The inverse of `f` modulo `g` as polynomials in the generators given
/// (`Expr.invert`).
pub fn invert(f: &Basic, g: &Basic, gens: &[Basic]) -> PolyResult<Basic> {
    let only = |x: &Basic| f.free_symbols().iter().chain(g.free_symbols().iter()).all(|s| s == x);
    match gens {
        [] => crate::polys::polytools::invert(f, g),
        [x] if only(x) => crate::polys::polytools::invert(f, g),
        [x] => invert_with_parameters(f, g, x),
        // SymPy's DMP.invert
        _ => Err(value_error("univariate polynomial expected".to_string())),
    }
}

/// The inverse of `f` modulo `g` as polynomials in `x` over the rational
/// functions of the other symbols: the extended Euclidean algorithm with
/// the coefficients cancelled (`_invert_with_parameters`).
fn invert_with_parameters(f: &Basic, g: &Basic, x: &Basic) -> PolyResult<Basic> {
    type P = Vec<Basic>;
    let cancel = |e: &Basic| crate::polys::polytools::cancel(e, &[]);
    let not_invertible = || polys_error(PolysErrorKind::NotInvertible, "zero divisor".to_string());
    let strip = |p: &[Basic]| -> PolyResult<P> {
        let mut q: P = Vec::with_capacity(p.len());
        for c in p {
            q.push(cancel(c)?);
        }
        while q.last().is_some_and(|c| is(c, Predicate::zero) == Some(true)) {
            q.pop();
        }
        Ok(q)
    };
    // the coefficients, the constant one first
    let coefficients = |e: &Basic| -> PolyResult<P> {
        let p = match crate::polys::polytools::Poly::new(e, std::slice::from_ref(x)) {
            Ok(p) => p,
            Err(PolyError::Polys(..)) | Err(PolyError::Value(_)) => {
                return Err(polys_error(
                    PolysErrorKind::PolynomialError,
                    format!("{} is not a polynomial in {}", e, x),
                ))
            }
            Err(error) => return Err(error),
        };
        let mut all: P = p.all_coeffs()?;
        all.reverse();
        strip(&all)
    };
    let subtract = |p: &[Basic], q: &[Basic]| -> PolyResult<P> {
        let zero: Basic = Basic::zero();
        let mut out: P = Vec::new();
        for k in 0..p.len().max(q.len()) {
            out.push(sub(p.get(k).unwrap_or(&zero), q.get(k).unwrap_or(&zero))?);
        }
        strip(&out)
    };
    let multiply = |p: &[Basic], q: &[Basic]| -> PolyResult<P> {
        if p.is_empty() || q.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: P = vec![Basic::zero(); p.len() + q.len() - 1];
        for (i, a) in p.iter().enumerate() {
            for (j, b) in q.iter().enumerate() {
                out[i + j] = add(&[out[i + j].clone(), mul(&[a.clone(), b.clone()])?])?;
            }
        }
        strip(&out)
    };
    let divide = |p: &[Basic], q: &[Basic]| -> PolyResult<(P, P)> {
        let mut r: P = p.to_vec();
        let mut quotient: P = vec![Basic::zero(); (p.len() + 1).saturating_sub(q.len()).max(1)];
        let lead: &Basic = &q[q.len() - 1];
        while !r.is_empty() && r.len() >= q.len() {
            crate::timeout::check()?;
            let c: Basic = cancel(&div(&r[r.len() - 1], lead)?)?;
            let k: usize = r.len() - q.len();
            quotient[k] = c.clone();
            let mut shifted: P = vec![Basic::zero(); k];
            for b in q {
                shifted.push(mul(&[c.clone(), b.clone()])?);
            }
            r = subtract(&r, &shifted)?;
        }
        Ok((strip(&quotient)?, r))
    };
    let (a, b) = (coefficients(f)?, coefficients(g)?);
    if b.is_empty() {
        return Err(not_invertible());
    }
    // the extended Euclidean algorithm: s*f = r (mod g)
    let (mut r0, mut r1): (P, P) = (b.clone(), divide(&a, &b)?.1);
    let (mut s0, mut s1): (P, P) = (Vec::new(), vec![Basic::one()]);
    if r1.is_empty() {
        return Err(not_invertible());
    }
    while r1.len() > 1 {
        let (q, r) = divide(&r0, &r1)?;
        r0 = std::mem::replace(&mut r1, r);
        let s: P = subtract(&s0, &multiply(&q, &s1)?)?;
        s0 = std::mem::replace(&mut s1, s);
        if r1.is_empty() {
            return Err(not_invertible());
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in s1.iter().enumerate() {
        terms.push(mul(&[cancel(&div(c, &r1[0])?)?, pow(x, &Basic::int(k as i64))?])?);
    }
    add(&terms)
}

/// The variable of an integration with its bounds, when it has some
/// (`IntegrationSpec`).
pub type IntegrationSpec = (Basic, Option<(Basic, Basic)>);

/// The integral of a sum of terms `c*x**n` (`c` free of `x`, `n` a rational
/// number), term by term; definite only without the logarithm; `None` for
/// anything else (`_integrate_terms`).
fn integrate_terms(e: &Basic, spec: &IntegrationSpec) -> PolyResult<Option<Basic>> {
    let x: &Basic = &spec.0;
    let expanded: Basic = super::function::expand_default(e)?;
    let mut pieces: Vec<Basic> = Vec::new();
    let mut logarithmic: bool = false;
    let terms: Vec<Basic> = if expanded.is_add() {
        expanded.args().to_vec()
    } else {
        vec![expanded]
    };
    for term in terms {
        let (c, dependent) = super::expr::as_independent(&term, x, false)?;
        let mut n: Rat = Rat::ZERO;
        let factors: Vec<Basic> = if dependent.is_mul() {
            dependent.args().to_vec()
        } else {
            vec![dependent]
        };
        for f in &factors {
            let exponent: Option<&Rat> = if f.is_pow() && f.args()[0] == *x {
                f.args()[1].as_rational()
            } else {
                None
            };
            if f == x {
                n += Rat::ONE;
            } else if let Some(k) = exponent {
                n += k.clone();
            } else if !(f.is_integer_value() && *f == Basic::one()) {
                return Ok(None);
            }
        }
        if n == -Rat::ONE {
            logarithmic = true;
            pieces.push(mul(&[c, crate::functions::elementary::exponential::log(x)?])?);
        } else {
            let m: Basic = Basic::from_rational(n + Rat::ONE);
            pieces.push(div(&mul(&[c, pow(x, &m)?])?, &m)?);
        }
    }
    let antiderivative: Basic = add(&pieces)?;
    let Some((lower, upper)) = &spec.1 else {
        return Ok(Some(antiderivative));
    };
    if logarithmic {
        return Ok(None);
    }
    let at = |point: &Basic| super::subs::subs(&antiderivative, x, point);
    Ok(Some(sub(&at(upper)?, &at(lower)?)?))
}

/// The integrals in the variables in turn (`Expr.integrate`).
pub fn integrate(e: &Basic, specs: &[IntegrationSpec]) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    if let [spec] = specs {
        if let Some(found) = integrate_terms(e, spec)? {
            return Ok(found);
        }
    }
    let mut specs: Vec<IntegrationSpec> = specs.to_vec();
    if specs.is_empty() {
        // SymPy integrates in the only free symbol
        let free: Vec<Basic> = e.free_symbols().into_iter().collect();
        let [x] = free.as_slice() else {
            return Err(value_error(format!("specify integration variables to integrate {}", e)));
        };
        specs.push((x.clone(), None));
    }
    let mut result: Basic = e.clone();
    for (x, bounds) in &specs {
        result = match bounds {
            Some((a, b)) => {
                let options = crate::integrals::definite::Options::default();
                crate::integrals::definite::definite_integral(&result, x, a, b, &[], &options)?
            }
            None => crate::integrals::indefinite::indefinite_integral(&result, x, &[], true)?,
        };
    }
    Ok(result)
}

/// Whether the expression is a hypergeometric term in `k`; `None` with a
/// `Piecewise` (`is_hypergeometric`).
pub fn is_hypergeometric(e: &Basic, k: &Basic) -> PolyResult<Option<bool>> {
    if e.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise)) {
        return Ok(None);
    }
    Ok(Some(crate::concrete::gosper::consecutive_ratio(e, k)?.is_some()))
}

// ---------------------------------------------------------------------
// symbols, comp

/// The largest number of symbols made from one name.
const RANGE_LIMIT: u64 = 10_000_000;

/// The names of `'x y'`, `'x:3'`, `'a1:3'` (`_expand_names`).
fn expand_names(text: &str) -> PolyResult<Vec<String>> {
    let mut names: Vec<String> = Vec::new();
    for part in text
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|p| !p.is_empty())
    {
        // ^(?P<name>[^:]*?)(?P<start>\d*):(?P<end>\d+)$
        let range: Option<(&str, &str)> = part
            .split_once(':')
            .filter(|(_, end)| !end.is_empty() && end.chars().all(|c| c.is_ascii_digit()));
        let Some((head, end)) = range else {
            names.push(part.to_string());
            continue;
        };
        let name: &str = head.trim_end_matches(|c: char| c.is_ascii_digit());
        let digits: &str = &head[name.len()..];
        let huge = |_| not_ported("a huge range of symbols");
        let start: u64 = if digits.is_empty() {
            0
        } else {
            digits.parse().map_err(huge)?
        };
        let end: u64 = end.parse().map_err(huge)?;
        if end.saturating_sub(start) > RANGE_LIMIT {
            return Err(not_ported("a huge range of symbols"));
        }
        names.extend((start..end).map(|i| format!("{}{}", name, i)));
    }
    Ok(names)
}

/// The symbols of the names in a string, and whether Python's `symbols`
/// gives a single symbol instead of a tuple.
pub fn symbols(names: &str, assumptions: &[(Predicate, bool)]) -> PolyResult<(Vec<Basic>, bool)> {
    let expanded: Vec<String> = expand_names(names)?;
    let single: bool = expanded.len() == 1
        && !names
            .trim()
            .contains(|c: char| c.is_whitespace() || c == ',' || c == ':');
    let result: Vec<Basic> = expanded.iter().map(|n| Symbol::new(n, assumptions).0).collect();
    Ok((result, single))
}

/// Whether the numbers agree: within `tol*|z1|` when `tol` is given, else to
/// the precision of the less precise float among them (`comp`).
pub fn comp(z1: &Basic, z2: &Basic, tol: Option<f64>) -> PolyResult<bool> {
    use super::evalf::{numeric_value, parts, real_rat};
    let (Some(a), Some(b)) = (numeric_value(z1, 64), numeric_value(z2, 64)) else {
        return Err(value_error("expecting 2 numbers".to_string()));
    };
    let ((ar, ai), (br, bi)) = (parts(&a), parts(&b));
    // |va - vb|**2 and |va|**2 as real numbers of 64 bits
    let (dr, di) = (ar.clone() - br, ai.clone() - bi);
    let difference = &dr * &dr + &di * &di;
    let zero = real_rat(&Rat::ZERO, 64);
    let bound = match tol {
        Some(tolerance) => {
            let t = match super::sympify::from_f64(tolerance)?.exact_value() {
                Some(t) if !crate::numbers::rat_is_negative(t) => real_rat(t, 64),
                // (a negative tolerance: only a zero z1 and an equal z2 agree)
                Some(_) => return Ok(difference == zero && ar == zero && ai == zero),
                None => return Err(value_error(format!("a tolerance is expected, got {}", tolerance))),
            };
            return Ok(difference <= &t * &t * (&ar * &ar + &ai * &ai));
        }
        None => {
            if difference == zero {
                return Ok(true);
            }
            let digits: i64 = z1
                .preorder()
                .iter()
                .chain(z2.preorder().iter())
                .filter_map(|f| f.float_precision())
                .map(super::float::prec_to_dps)
                .fold(15, i64::min);
            crate::numbers::rat_from_int(&crate::numbers::Int::from(10).pow((digits - 1).unsigned_abs() as usize))
        }
    };
    // difference < 10**(1 - dps)
    let scaled = &difference * real_rat(&(&bound * &bound), 64);
    Ok(scaled < real_rat(&Rat::ONE, 64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym(name: &str) -> Basic {
        Symbol::new(name, &[]).0
    }

    fn nc(name: &str) -> Basic {
        Symbol::new(name, &[(Predicate::commutative, false)]).0
    }

    #[test]
    fn coefficients() {
        let (x, n, m) = (sym("x"), nc("n"), nc("m"));
        // x*n*m + x*m*n
        let e: Basic = add(&[
            mul(&[x.clone(), n.clone(), m.clone()]).unwrap(),
            mul(&[Basic::int(2), n.clone(), x.clone()]).unwrap(),
        ])
        .unwrap();
        let right: Basic = add(&[mul(&[x.clone(), m]).unwrap(), mul(&[Basic::int(2), x.clone()]).unwrap()]).unwrap();
        assert_eq!(coeff_of_power(&e, &n, 1, true).unwrap(), right);
        let p: Basic = add(&[
            mul(&[Basic::int(2), pow(&x, &Basic::int(2)).unwrap()]).unwrap(),
            Basic::int(3),
        ])
        .unwrap();
        assert_eq!(coeff_of_power(&p, &x, 2, false).unwrap(), Basic::int(2));
        assert_eq!(coeff_of_power(&p, &x, 0, false).unwrap(), Basic::int(3));
    }

    #[test]
    fn names() {
        let shown = |text: &str| {
            let (s, single) = symbols(text, &[]).unwrap();
            (s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "), single)
        };
        assert_eq!(shown("x"), ("x".to_string(), true));
        assert_eq!(shown("a1:3, b"), ("a1 a2 b".to_string(), false));
        assert_eq!(shown("x:3"), ("x0 x1 x2".to_string(), false));
    }

    #[test]
    fn inverse_with_a_parameter() {
        let (x, y) = (sym("x"), sym("y"));
        let f: Basic = add(&[x.clone(), y]).unwrap();
        let g: Basic = add(&[pow(&x, &Basic::int(2)).unwrap(), Basic::one()]).unwrap();
        let inverse: Basic = invert(&f, &g, std::slice::from_ref(&x)).unwrap();
        assert_eq!(inverse.to_string(), "-x/(y**2 + 1) + y/(y**2 + 1)");
    }
}
