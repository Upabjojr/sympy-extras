//! Port of `sympy_extras/solvers/undefinedpartials.py`: the partial
//! derivatives of undefined functions at compound arguments in one form.
//!
//! The derivative of `f(x + y, x*y)` by `x` is a sum of nodes
//! `Subs(Derivative(f(_xi_1, x*y), _xi_1), _xi_1, x + y)`. A second
//! derivative has nodes in which the variable is also the argument of the
//! other slot: `x f_12(x + y, x*y)` and the derivative in the other order
//! have the same `f_12` inside different nodes, so that equal terms are not
//! collected and an invariance condition which is zero does not look so. Nor
//! can a value be substituted for a variable the node is differentiated by.
//!
//! [`UndefinedPartials`] writes the partial derivative `f^(m)` with the
//! multi-index `m` as an undefined function of its own, applied to the
//! arguments of `f`: the derivatives are computed by the chain rule, `d_v
//! f^(m)(a_1, ..., a_n) = sum_i f^(m + e_i)(a_1, ..., a_n) d_v a_i`, the
//! order of the differentiations does not matter and a substitution acts on
//! the arguments. [`UndefinedPartials::back`] writes the result with
//! `Derivative` and `Subs` again, every partial derivative in one form.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::Arc;

use crate::core::add::add;
use crate::core::basic::{Basic, Head, UndefinedFunction};
use crate::core::function::{
    derivative, derivative_counts, derivative_node, has_symbolic_order, subs_node, xreplace_evaluated,
};
use crate::core::mul::mul;
use crate::core::symbol::Dummy;
use crate::core::traversal::bound_symbols;
use crate::error::PolyResult;

type R = PolyResult<Basic>;

/// The orders of differentiation in the arguments of a function.
type MultiIndex = Vec<u32>;

/// A partial derivative written as a function of its own.
#[derive(Debug, Clone)]
struct Partial {
    function: Arc<UndefinedFunction>,
    orders: MultiIndex,
    written: Arc<UndefinedFunction>,
}

fn replaced(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    xreplace_evaluated(e, rule)
}

/// Whether `e` is a derivative or has bound variables of its own (an
/// integral, a sum, ...).
fn is_binding(e: &Basic) -> bool {
    matches!(e.head(), Head::Derivative) || !bound_symbols(e).is_empty()
}

/// The partial derivatives of undefined functions as functions.
#[derive(Debug, Default)]
pub struct UndefinedPartials {
    partials: RefCell<Vec<Partial>>,
}

impl UndefinedPartials {
    pub fn new() -> UndefinedPartials {
        UndefinedPartials::default()
    }

    // -- to the functions

    /// `e` with the derivatives of undefined functions written as functions.
    /// A derivative or a `Subs` around a node with bound variables (an
    /// integral) is left as it is.
    pub fn forward(&self, e: &Basic) -> R {
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        let mut stack: Vec<Basic> = vec![e.clone()];
        while let Some(node) = stack.pop() {
            if matches!(node.head(), Head::Derivative | Head::Subs) {
                if let Entry::Vacant(place) = rule.entry(node.clone()) {
                    if let Some(converted) = self.converted(&node)? {
                        place.insert(converted);
                    }
                }
            } else if bound_symbols(&node).is_empty() {
                stack.extend(node.args().iter().cloned());
            }
        }
        replaced(e, &rule)
    }

    /// A `Derivative` or a `Subs` carried out on the functions
    /// (`_converted`).
    fn converted(&self, node: &Basic) -> PolyResult<Option<Basic>> {
        if matches!(node.head(), Head::Derivative) {
            if has_symbolic_order(node) {
                return Ok(None);
            }
            let Some(mut inner) = self.plain(&node.args()[0])? else {
                return Ok(None);
            };
            for (v, n) in derivative_counts(node) {
                for _ in 0..n {
                    inner = self.derivative(&inner, &v)?;
                }
            }
            return Ok(Some(inner));
        }
        let Some(inner) = self.plain(&node.args()[0])? else {
            return Ok(None);
        };
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for (v, p) in node.args()[1].args().iter().zip(node.args()[2].args()) {
            rule.insert(v.clone(), self.forward(p)?);
        }
        Ok(Some(replaced(&inner, &rule)?))
    }

    /// `e` written with the functions, `None` when a derivative or a node
    /// with bound variables remains in it (`_plain`).
    fn plain(&self, e: &Basic) -> PolyResult<Option<Basic>> {
        let converted: Basic = self.forward(e)?;
        let binding: bool = converted.preorder().iter().any(is_binding);
        Ok(if binding { None } else { Some(converted) })
    }

    /// The derivative by `v` of an expression written with the functions, by
    /// the chain rule.
    pub fn derivative(&self, e: &Basic, v: &Basic) -> R {
        if !e.free_symbols().contains(v) {
            return Ok(Basic::zero());
        }
        let mut placeholders: HashMap<Basic, Basic> = HashMap::new();
        let mut applied: Vec<(Basic, Basic)> = Vec::new();
        let mut stack: Vec<Basic> = vec![e.clone()];
        while let Some(node) = stack.pop() {
            if matches!(node.head(), Head::Undefined(_)) {
                if !placeholders.contains_key(&node) {
                    let d: Basic = Dummy::new(&format!("f{}", applied.len()), &[]).0;
                    placeholders.insert(node.clone(), d.clone());
                    applied.push((d, node));
                }
            } else {
                stack.extend(node.args().iter().cloned());
            }
        }
        let back: HashMap<Basic, Basic> = applied.iter().cloned().collect();
        let outer: Basic = replaced(e, &placeholders)?;
        let mut terms: Vec<Basic> = vec![replaced(&derivative(&outer, v)?, &back)?];
        for (d, node) in &applied {
            if !node.free_symbols().contains(v) {
                continue;
            }
            let mut chain: Vec<Basic> = Vec::new();
            for (i, a) in node.args().iter().enumerate() {
                chain.push(mul(&[self.partial(node, i)?, self.derivative(a, v)?])?);
            }
            terms.push(mul(&[replaced(&derivative(&outer, d)?, &back)?, add(&chain)?])?);
        }
        add(&terms)
    }

    fn known(&self, function: &Arc<UndefinedFunction>) -> Option<Partial> {
        self.partials.borrow().iter().find(|p| p.written == *function).cloned()
    }

    /// The derivative of a function by its `i`-th argument (`_partial`).
    fn partial(&self, node: &Basic, i: usize) -> R {
        let Head::Undefined(applied) = node.head() else {
            unreachable!("an applied undefined function")
        };
        let (function, mut orders) = match self.known(applied) {
            Some(p) => (p.function, p.orders),
            None => (applied.clone(), vec![0; node.args().len()]),
        };
        orders[i] += 1;
        let mut partials = self.partials.borrow_mut();
        let found: Option<Arc<UndefinedFunction>> = partials
            .iter()
            .find(|p| p.function == function && p.orders == orders)
            .map(|p| p.written.clone());
        let written: Arc<UndefinedFunction> = match found {
            Some(written) => written,
            None => {
                let shown: Vec<String> = orders.iter().map(|m| m.to_string()).collect();
                let name: String = format!("{}^({})#{}", function.name, shown.join(","), partials.len());
                let written: Arc<UndefinedFunction> = Arc::new(UndefinedFunction::new(&name, None, &[]));
                partials.push(Partial {
                    function,
                    orders,
                    written: written.clone(),
                });
                written
            }
        };
        written.apply(node.args().to_vec())
    }

    // -- back to the derivatives

    /// `e` with the functions written as derivatives: `Derivative` by the
    /// arguments which are symbols occurring in no other argument, inside a
    /// `Subs` for the other ones.
    pub fn back(&self, e: &Basic) -> R {
        if self.partials.borrow().is_empty() {
            return Ok(e.clone());
        }
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        let mut stack: Vec<Basic> = vec![e.clone()];
        while let Some(node) = stack.pop() {
            let partial: Option<Partial> = match node.head() {
                Head::Undefined(f) => self.known(f),
                _ => None,
            };
            match partial {
                Some(partial) => {
                    if let Entry::Vacant(place) = rule.entry(node.clone()) {
                        place.insert(self.derivative_of(&node, &partial)?);
                    }
                }
                None => stack.extend(node.args().iter().cloned()),
            }
        }
        replaced(e, &rule)
    }

    fn derivative_of(&self, node: &Basic, partial: &Partial) -> R {
        let args: Vec<Basic> = node.args().iter().map(|a| self.back(a)).collect::<PolyResult<_>>()?;
        let mut inner: Vec<Basic> = args.clone();
        let mut counts: Vec<(Basic, u64)> = Vec::new();
        let (mut variables, mut point): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
        for (i, (a, m)) in args.iter().zip(&partial.orders).enumerate() {
            if *m == 0 {
                continue;
            }
            let alone: bool = a.is_symbol()
                && !args
                    .iter()
                    .enumerate()
                    .any(|(j, b)| j != i && b.free_symbols().contains(a));
            if alone {
                counts.push((a.clone(), u64::from(*m)));
                continue;
            }
            let xi: Basic = Dummy::new(&format!("xi_{}", i + 1), &[]).0;
            inner[i] = xi.clone();
            counts.push((xi.clone(), u64::from(*m)));
            variables.push(xi);
            point.push(a.clone());
        }
        let node: Basic = derivative_node(&partial.function.apply(inner)?, &counts);
        Ok(if variables.is_empty() {
            node
        } else {
            subs_node(&node, variables, point)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::function::{diff, expand_default};
    use crate::core::symbol::Symbol;

    #[test]
    fn mixed_partial_derivatives_are_equal() {
        let (x, y): (Basic, Basic) = (Symbol::new("x", &[]).0, Symbol::new("y", &[]).0);
        let f: Arc<UndefinedFunction> = Arc::new(UndefinedFunction::new("f", None, &[]));
        let at: Basic = f
            .apply(vec![
                add(&[x.clone(), y.clone()]).unwrap(),
                mul(&[x.clone(), y.clone()]).unwrap(),
            ])
            .unwrap();
        let xy: Basic = diff(&at, &[(x.clone(), 1), (y.clone(), 1)]).unwrap();
        let yx: Basic = diff(&at, &[(y.clone(), 1), (x.clone(), 1)]).unwrap();
        let e: Basic = crate::core::add::sub(&xy, &yx).unwrap();
        assert_ne!(e, Basic::zero());
        let partials = UndefinedPartials::new();
        assert_eq!(expand_default(&partials.forward(&e).unwrap()).unwrap(), Basic::zero());
        let one: Basic = derivative(&f.apply(vec![add(&[x.clone(), y]).unwrap()]).unwrap(), &x).unwrap();
        let back: Basic = partials.back(&partials.forward(&one).unwrap()).unwrap();
        assert_eq!(back.to_string(), "Subs(Derivative(f(_xi_1), _xi_1), _xi_1, x + y)");
    }
}
