//! Traversals of the tree and rebuilding helpers, ported from
//! `sympy_extras.core.traversal`: [`postorder_traversal`], [`iterargs`],
//! [`iterfreeargs`], [`bottom_up`], [`use_at`] and the bound symbols of a
//! node ([`bound_symbols`]) with the methods of `Basic` which respect their
//! scope: [`scopes`], [`rename_bound`] and [`without_capture`].

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap, VecDeque};

use super::basic::{Basic, Head};
use crate::error::PolyResult;

/// The symbols bound by a node (`bound_symbols`): the variables of a
/// `Subs`, of a quantifier, of a `Limit`, of a set, of an `IndexedRoot`;
/// empty otherwise.
pub fn bound_symbols(e: &Basic) -> Vec<Basic> {
    match e.head() {
        Head::Subs | Head::ForAll | Head::Exists => {
            let i: usize = if matches!(e.head(), Head::Subs) { 1 } else { 0 };
            e.args()[i].args().to_vec()
        }
        Head::IndexedRoot | Head::TranscendentalRoot => vec![e.args()[1].clone()],
        Head::Sum | Head::Product => crate::concrete::expr_with_limits::bound_symbols(e),
        Head::Integral => crate::integrals::integral::bound_symbols(e),
        Head::IntegralByRanges => e.args()[2].args().to_vec(),
        Head::Limit => vec![e.args()[1].clone()],
        Head::ConditionSet => crate::sets::conditionset::unknowns(&e.args()[0]).unwrap_or_default(),
        Head::ImageSet | Head::Lambda => e.args()[0].args().to_vec(),
        Head::Series(_) => crate::series::nodes::bound_symbols(e),
        Head::RootSum => {
            let (_, var, _, t) = crate::polys::rootoftools::parts(e);
            if var == t {
                vec![t.clone()]
            } else {
                vec![t.clone(), var.clone()]
            }
        }
        _ => Vec::new(),
    }
}

/// The parts of the node with the symbols which it binds in each of them
/// (`_scopes`).
pub fn scopes(e: &Basic) -> Vec<(Basic, BTreeSet<Basic>)> {
    let args: &[Basic] = e.args();
    let none = BTreeSet::<Basic>::new;
    let bound: BTreeSet<Basic> = bound_symbols(e).into_iter().collect();
    match e.head() {
        Head::Sum | Head::Product => crate::concrete::expr_with_limits::scopes(e),
        Head::Integral => {
            // (the bounds are outside of the scope of the variable)
            let mut parts: Vec<(Basic, BTreeSet<Basic>)> =
                vec![(args[0].clone(), bound.clone()), (args[1].clone(), bound)];
            parts.extend(args[2..].iter().map(|a| (a.clone(), none())));
            parts
        }
        Head::Limit => vec![
            (args[0].clone(), bound.clone()),
            (args[1].clone(), bound),
            (args[2].clone(), none()),
        ],
        Head::Subs => {
            // (the points are outside of the scope of the variables)
            let mut parts: Vec<(Basic, BTreeSet<Basic>)> = vec![(args[0].clone(), bound.clone())];
            parts.extend(args[1].args().iter().map(|v| (v.clone(), bound.clone())));
            parts.extend(args[2].args().iter().map(|p| (p.clone(), none())));
            parts
        }
        Head::ConditionSet => vec![
            (args[0].clone(), bound.clone()),
            (args[1].clone(), bound),
            (args[2].clone(), none()),
        ],
        Head::ImageSet => {
            let mut parts: Vec<(Basic, BTreeSet<Basic>)> =
                vec![(args[0].clone(), bound.clone()), (args[1].clone(), bound)];
            parts.extend(args[2..].iter().map(|s| (s.clone(), none())));
            parts
        }
        Head::RootSum => {
            // the function binds its own variable
            let (f, _, _, t) = crate::polys::rootoftools::parts(e);
            vec![(f.clone(), BTreeSet::from([t.clone()]))]
        }
        _ => args.iter().map(|a| (a.clone(), bound.clone())).collect(),
    }
}

/// The node with its bound symbols, the keys of `rule`, renamed; a part of
/// the node which lies outside of their scope (the bounds of an integral,
/// the point of a `Subs`) is kept (`_rename_bound`).
pub fn rename_bound(e: &Basic, rule: &HashMap<Basic, Basic>) -> PolyResult<Basic> {
    use super::function::xreplace_evaluated;
    let args: &[Basic] = e.args();
    let renamed = |v: &Basic| rule.get(v).cloned().unwrap_or_else(|| v.clone());
    let variables = |t: &Basic| Basic::new(Head::Tuple, t.args().iter().map(renamed).collect());
    Ok(match e.head() {
        Head::Sum | Head::Product => crate::concrete::expr_with_limits::rename_bound(e, rule)?,
        Head::Integral if args.len() == 4 => crate::integrals::integral::integral(
            &xreplace_evaluated(&args[0], rule)?,
            &renamed(&args[1]),
            Some((&args[2], &args[3])),
        )?,
        Head::Integral => e.clone(),
        Head::Limit => {
            let direction: String = match args[3].head() {
                Head::Symbol(d) => d.name.clone(),
                _ => args[3].to_string(),
            };
            super::limits::limit_node(
                &xreplace_evaluated(&args[0], rule)?,
                &renamed(&args[1]),
                &args[2],
                &direction,
            )?
        }
        Head::Subs => super::function::subs_node(
            &xreplace_evaluated(&args[0], rule)?,
            args[1].args().iter().map(renamed).collect(),
            args[2].args().to_vec(),
        ),
        Head::ForAll | Head::Exists => crate::assumptions::quantifiers::rebuild_quantifier(
            e.head(),
            &[variables(&args[0]), xreplace_evaluated(&args[1], rule)?],
        )?,
        // (the base set is outside of the scope of the unknown)
        Head::ConditionSet => crate::sets::conditionset::condition_set_node(
            &xreplace_evaluated(&args[0], rule)?,
            &xreplace_evaluated(&args[1], rule)?,
            &args[2],
        ),
        // (the base sets are outside of the scope of the variables)
        Head::ImageSet => crate::sets::fancysets::image_set_node(
            &variables(&args[0]),
            &xreplace_evaluated(&args[1], rule)?,
            &args[2..],
        )?,
        _ => xreplace_evaluated(e, rule)?,
    })
}

/// The node to substitute in, `None` for the node itself: the bound symbols
/// which `new` contains are renamed to dummies when `old` occurs in their
/// scope (`Integral(x*y, (x, 0, 1)).subs(y, x)` was the integral of `x**2`,
/// with the free `x` captured: sympy/sympy#31279, F7; `_without_capture`).
pub fn without_capture(e: &Basic, old: &Basic, new: &Basic) -> PolyResult<Option<Basic>> {
    let bound: Vec<Basic> = bound_symbols(e);
    if bound.is_empty() || bound.contains(old) {
        return Ok(None);
    }
    let old_free: BTreeSet<Basic> = old.free_symbols();
    let captured: BTreeSet<Basic> = new
        .free_symbols()
        .into_iter()
        .filter(|s| bound.contains(s) && !old_free.contains(s))
        .collect();
    if captured.is_empty()
        || !scopes(e)
            .iter()
            .any(|(part, inside)| !inside.is_disjoint(&captured) && part.has(old))
    {
        return Ok(None);
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for s in captured {
        let dummy: Basic = match s.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => super::symbol::Dummy::new(&d.name, &d.given).0,
            _ => super::symbol::Dummy::new(&s.to_string(), &[]).0,
        };
        rule.insert(s, dummy);
    }
    Ok(Some(rename_bound(e, &rule)?))
}

/// The nodes of the tree, children before parents.
pub fn postorder_traversal(node: &Basic) -> Vec<Basic> {
    fn go(node: &Basic, out: &mut Vec<Basic>) {
        for a in node.args() {
            go(a, out);
        }
        out.push(node.clone());
    }
    let mut out: Vec<Basic> = Vec::new();
    go(node, &mut out);
    out
}

/// The nodes of the tree in breadth first order.
pub fn iterargs(node: &Basic) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    let mut queue: VecDeque<Basic> = VecDeque::from([node.clone()]);
    while let Some(current) = queue.pop_front() {
        queue.extend(current.args().iter().cloned());
        out.push(current);
    }
    out
}

/// The nodes in breadth first order, skipping the arguments which contain
/// a symbol bound by their parent (the bounds of an integral are not in the
/// scope of its variable).
pub fn iterfreeargs(node: &Basic) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    let mut queue: VecDeque<Basic> = VecDeque::from([node.clone()]);
    while let Some(current) = queue.pop_front() {
        for (a, bound) in scopes(&current) {
            if !bound.is_empty() {
                let free: BTreeSet<Basic> = a.free_symbols();
                let atoms: Vec<Basic> = a.atoms(None);
                if bound.iter().any(|s| free.contains(s) || atoms.contains(s)) {
                    continue;
                }
            }
            queue.push_back(a);
        }
        out.push(current);
    }
    out
}

/// `f` applied to every node of the tree, children first (the atoms only
/// when `atoms`); the rebuilt nodes are evaluated (`bottom_up`).
pub fn bottom_up(rv: &Basic, f: &dyn Fn(&Basic) -> PolyResult<Basic>, atoms: bool) -> PolyResult<Basic> {
    crate::timeout::check()?;
    if rv.args().is_empty() {
        return if atoms { f(rv) } else { Ok(rv.clone()) };
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in rv.args() {
        args.push(bottom_up(a, f, atoms)?);
    }
    // rebuilt when the arguments are not equal (not merely not identical)
    let rebuilt: Basic = if args.iter().zip(rv.args()).any(|(a, b)| !a.ptr_eq(b) && a != b) {
        super::function::rebuild_evaluated(rv, args)?
    } else {
        rv.clone()
    };
    f(&rebuilt)
}

/// `func` applied to the nodes at depth `level` (the root at level 0); the
/// rebuilt nodes are evaluated (`use`).
pub fn use_at(expr: &Basic, func: &dyn Fn(&Basic) -> PolyResult<Basic>, level: usize) -> PolyResult<Basic> {
    if level == 0 {
        return func(expr);
    }
    if expr.args().is_empty() {
        return Ok(expr.clone());
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in expr.args() {
        args.push(use_at(a, func, level - 1)?);
    }
    // Python compares by identity, and these classes build new argument
    // objects (Tuples, Integers) at every access of `args`: always rebuilt
    let recomputed: bool = matches!(
        expr.head(),
        Head::Subs
            | Head::Dict
            | Head::Lambda
            | Head::AlgebraicNumber
            | Head::Derivative
            | Head::ForAll
            | Head::Exists
            | Head::Hyper
            | Head::MeijerG
            | Head::FoxH
            | Head::ComplexRootOf(_)
    );
    if !recomputed && args.iter().zip(expr.args()).all(|(a, b)| a.ptr_eq(b)) {
        return Ok(expr.clone());
    }
    super::function::rebuild_evaluated(expr, args)
}
