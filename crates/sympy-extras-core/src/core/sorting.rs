//! Port of `sympy_extras/core/sorting.py`: the `compare` order of SymPy's
//! `Basic.compare`, the order of the arguments of sums and products.
//!
//! The key of a node is `((rank of the class, class name), length of the
//! content, the content)`, compared lexicographically; the content holds
//! the keys of the arguments, the name and the assumptions of a symbol, the
//! numerator and the denominator of a rational, ...

use std::sync::Arc;

use crate::numbers::Int;

/// An element of the content of a node in the `compare` order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompareItem {
    /// The key of an argument.
    Key(CompareKey),
    /// A name.
    Str(String),
    /// An integer (a numerator, a denominator, the index of a dummy).
    Int(Int),
    /// An assumption of a symbol `(name, value)`.
    Fact(String, bool),
    /// The magnitude of a float.
    Rat(crate::numbers::Rat),
}

/// The key of the `compare` order. The name and the content are shared by
/// the copies of a key: the key of a node holds those of its arguments, and
/// a deep copy for every node took the size of the expression times its
/// depth (10 GB for the coefficients of a `RootSum` with two parameters,
/// where Python, whose tuples are shared, takes 300 MB).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompareKey {
    pub rank: usize,
    pub name: Arc<str>,
    pub length: usize,
    pub content: Arc<[CompareItem]>,
}

/// The classes which SymPy's `compare` orders first, in this order; every
/// other class follows, by name.
const CLASS_ORDER: [&str; 30] = [
    "Zero",
    "One",
    "Half",
    "Infinity",
    "NaN",
    "NegativeOne",
    "NegativeInfinity",
    "Integer",
    "Rational",
    "Float",
    "Exp1",
    "Pi",
    "ImaginaryUnit",
    "Symbol",
    "Wild",
    "Pow",
    "Mul",
    "Add",
    "Derivative",
    "Integral",
    "Abs",
    "factorial",
    "Lambda",
    "Order",
    "Equality",
    "Unequality",
    "StrictGreaterThan",
    "StrictLessThan",
    "GreaterThan",
    "LessThan",
];

/// The place of a class (by its SymPy name) in the `compare` order.
pub fn class_rank(name: &str) -> (usize, String) {
    let rank: usize = CLASS_ORDER.iter().position(|n| *n == name).unwrap_or(CLASS_ORDER.len());
    (rank, name.to_string())
}

/// The key of a class name and a content.
pub fn compare_key(name: &str, content: Vec<CompareItem>) -> CompareKey {
    let (rank, name) = class_rank(name);
    CompareKey {
        rank,
        name: name.into(),
        length: content.len(),
        content: content.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctest() {
        assert!(class_rank("Symbol") < class_rank("Pow"));
        assert!(class_rank("Pow") < class_rank("Add"));
        assert!(class_rank("Add") < class_rank("Dummy"));
        assert!(class_rank("Dummy") < class_rank("sin"));
    }

    #[test]
    fn the_keys_of_the_arguments_are_shared() {
        // the bug: a deep copy of the key of each argument in every node
        let x = crate::core::Symbol::new("x", &[]).0;
        let inner = crate::core::add::add(&[x.clone(), crate::core::basic::Basic::int(1)]).unwrap();
        let outer = crate::core::power::pow(&inner, &x).unwrap();
        let CompareItem::Key(key) = &outer.compare_key().content[0] else {
            panic!("the key of the base");
        };
        assert!(Arc::ptr_eq(&key.content, &inner.compare_key().content));
        assert_eq!(key, inner.compare_key());
    }

    #[test]
    fn the_sort_key_is_computed_once_per_node() {
        // the bug: a time exponential in the depth (each level asks several times for the keys of the one below)
        let x = crate::core::Symbol::new("x", &[]).0;
        let y = crate::core::Symbol::new("y", &[]).0;
        let half = crate::core::basic::Basic::from_rational(crate::numbers::rat(1, 2));
        let mut e = x.clone();
        for _ in 0..40 {
            let product = crate::core::mul::mul(&[y.clone(), e.clone()]).unwrap();
            e = crate::core::power::pow(&crate::core::add::add(&[x.clone(), product]).unwrap(), &half).unwrap();
        }
        let key = sort_key(&e);
        assert!(e.known_sort_key() == Some(&key));
        assert!(!e.to_string().is_empty());
    }
}

// ---------------------------------------------------------------------
// the canonical key of `default_sort_key` (`Basic.sort_key`)

/// `(group, subgroup, class name)`: the class part of a sort key (SymPy's
/// `class_key`).
pub type ClassKey = (i64, i64, String);

/// The arguments part of a sort key: their keys, the name of an atom, or
/// the name and index of a dummy (`ArgsKey`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum ArgsItems {
    /// (shared: the key of a node is kept in it, and copied into those of the nodes above it)
    Keys(Arc<[SortKey]>),
    Name(String),
    Dummy(String, u64),
}

/// `(class key, (number of arguments, arguments), exponent key,
/// coefficient)`; the exponent key is empty (`None`) for a number, which
/// orders it first as Python's `()`.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SortKeyParts {
    pub class: ClassKey,
    pub args: (usize, ArgsItems),
    pub exp: Option<SortKey>,
    pub coefficient: crate::numbers::Rat,
}

/// A sort key, shared by its copies: the key of a node is kept in it and in
/// the keys of all the nodes above it (by value, an integral whose
/// antiderivative is a large sum took 1.6 GB instead of 90 MB).
#[derive(Debug, Clone)]
pub struct SortKey(Arc<SortKeyParts>);

impl std::ops::Deref for SortKey {
    type Target = SortKeyParts;

    fn deref(&self) -> &SortKeyParts {
        &self.0
    }
}

impl PartialEq for SortKey {
    fn eq(&self, other: &SortKey) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl Eq for SortKey {}

impl PartialOrd for SortKey {
    fn partial_cmp(&self, other: &SortKey) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SortKey {
    fn cmp(&self, other: &SortKey) -> std::cmp::Ordering {
        if Arc::ptr_eq(&self.0, &other.0) {
            return std::cmp::Ordering::Equal;
        }
        self.0.cmp(&other.0)
    }
}

use super::basic::{Basic, Head};
use super::expr::{as_base_exp, as_coeff_mul, factors_of, is_true};
use crate::numbers::{rat, Rat};

/// The class key of a node (`class_key`).
pub fn class_key(e: &Basic) -> ClassKey {
    let name: String = e.class_name().to_string();
    match e.head() {
        _ if e.is_number_node() => (1, 0, "Number".to_string()),
        Head::Symbol(_) => (2, 0, "Symbol".to_string()),
        Head::Dummy(..) => (2, 0, "Dummy".to_string()),
        Head::Wild(_) => (2, 0, "Wild".to_string()),
        Head::WildFunction(_) => (2, 0, "WildFunction".to_string()),
        Head::Add => (3, 1, name),
        Head::Mul => (3, 0, name),
        Head::Pow => (3, 2, name),
        Head::Function(f) => (4, f.rank(), f.name().to_string()),
        Head::Undefined(u) => (4, 0, u.name.clone()),
        Head::Relational(op) => (5, 0, op.sympy_name().to_string()),
        Head::AccumBounds => (5, 0, "AccumulationBounds".to_string()),
        Head::Piecewise => (4, 10000, "Piecewise".to_string()),
        _ if crate::sets::fancysets::is_named_set(e) => (5, 0, crate::sets::fancysets::set_name(e).to_string()),
        Head::Hyper | Head::MeijerG | Head::FoxH => (4, 10000, "AppliedSymPyFunction".to_string()),
        Head::ExprCondPair => (3, 1, "ExprCondPair".to_string()),
        _ if super::logic::is_boolean(e) || crate::sets::sets::is_set(e) => (5, 0, name),
        _ if e.is_atom() => (2, 0, name),
        _ => (5, 0, name),
    }
}

/// The value which orders the numbers (`sort_value`: `0` for the
/// infinities and `nan`).
fn sort_value(e: &Basic) -> Rat {
    e.exact_value().cloned().unwrap_or(Rat::ZERO)
}

/// The arguments part of the key of an atom (`_sort_atom_args`).
fn sort_atom_args(e: &Basic) -> (usize, ArgsItems) {
    match e.head() {
        Head::Dummy(data, index) => (2, ArgsItems::Dummy(data.name.clone(), *index)),
        _ => (1, ArgsItems::Name(e.to_string())),
    }
}

fn one_key() -> SortKey {
    SortKey(Arc::new(SortKeyParts {
        class: (1, 0, "Number".to_string()),
        args: (0, ArgsItems::Keys(Arc::new([]))),
        exp: None,
        coefficient: rat(1, 1),
    }))
}

/// The canonical key completed by the `compare` key: only equal expressions
/// are tied (`sort_key` does not see the assumptions of a symbol, as
/// SymPy's; `total_key`).
pub fn total_key(e: &Basic) -> (SortKey, CompareKey) {
    (sort_key(e), e.compare_key().clone())
}

/// The canonical key of an expression (`default_sort_key`), computed once per
/// node: the key of a sum or of a product needs those of its arguments for
/// their order and again for itself, which took a time exponential in the
/// depth.
pub fn sort_key(e: &Basic) -> SortKey {
    if let Some(known) = e.known_sort_key() {
        return known.clone();
    }
    let key: SortKey = compute_sort_key(e);
    e.keep_sort_key(&key);
    key
}

/// The sort key of the node, uncached (`_compute_sort_key`).
fn compute_sort_key(e: &Basic) -> SortKey {
    if crate::sets::sets::is_set(e) {
        // Basic._compute_sort_key (a set is not an expression)
        return SortKey(Arc::new(SortKeyParts {
            class: class_key(e),
            args: (e.args().len(), ArgsItems::Keys(e.args().iter().map(sort_key).collect())),
            exp: None,
            coefficient: rat(1, 1),
        }));
    }
    if let Head::Predicate(p) = e.head() {
        // Predicate._compute_sort_key: the class part names the predicate's class
        return SortKey(Arc::new(SortKeyParts {
            class: (5, 0, super::assume::class_name_of(&p.name)),
            args: (0, ArgsItems::Keys(Arc::new([]))),
            exp: None,
            coefficient: rat(1, 1),
        }));
    }
    if super::logic::is_boolean(e) {
        // Basic._compute_sort_key (a boolean is not an expression); true
        // and false: their names (BooleanAtom)
        let args: (usize, ArgsItems) = if e.is_atom() {
            (1, ArgsItems::Name(e.to_string()))
        } else {
            (e.args().len(), ArgsItems::Keys(e.args().iter().map(sort_key).collect()))
        };
        return SortKey(Arc::new(SortKeyParts {
            class: class_key(e),
            args,
            exp: None,
            coefficient: rat(1, 1),
        }));
    }
    if e.is_number_node() {
        return SortKey(Arc::new(SortKeyParts {
            class: class_key(e),
            args: (0, ArgsItems::Keys(Arc::new([]))),
            exp: None,
            coefficient: sort_value(e),
        }));
    }
    if matches!(e.head(), Head::Tuple | Head::Dict | Head::Lambda) {
        // Basic._compute_sort_key (a Tuple, a Dict, a Lambda is not an expression)
        return SortKey(Arc::new(SortKeyParts {
            class: class_key(e),
            args: (e.args().len(), ArgsItems::Keys(e.args().iter().map(sort_key).collect())),
            exp: None,
            coefficient: rat(1, 1),
        }));
    }
    if e.is_atom() {
        return SortKey(Arc::new(SortKeyParts {
            class: class_key(e),
            args: sort_atom_args(e),
            exp: Some(one_key()),
            coefficient: rat(1, 1),
        }));
    }
    let (coeff, rest) = as_coeff_mul(e);
    let (base, exp): (Basic, Option<Basic>) = if rest.is_pow() {
        let (b, x) = as_base_exp(&rest).expect("the decomposition of a power");
        (b, Some(x))
    } else {
        (rest, None)
    };
    let args: (usize, ArgsItems) = if base.is_atom() {
        sort_atom_args(&base)
    } else {
        let ordered: Vec<Basic> = if base.is_add() {
            super::printing::ordered_terms(base.args())
        } else if base.is_mul() {
            as_ordered_factors(&base)
        } else {
            base.args().to_vec()
        };
        (ordered.len(), ArgsItems::Keys(ordered.iter().map(sort_key).collect()))
    };
    SortKey(Arc::new(SortKeyParts {
        class: class_key(&base),
        args,
        exp: Some(match exp {
            None => one_key(),
            Some(x) => sort_key(&x),
        }),
        coefficient: sort_value(&coeff),
    }))
}

/// The factors of a product in canonical order, a negative coefficient
/// other than `-1` split into `-1` and its absolute value
/// (`as_ordered_factors`).
pub fn as_ordered_factors(e: &Basic) -> Vec<Basic> {
    let mut factors: Vec<Basic> = factors_of(e);
    if factors.len() > 1
        && factors[0].is_number_node()
        && is_true(&factors[0], super::assumptions::Predicate::negative)
        && factors[0] != Basic::negative_one()
    {
        let positive: Basic = super::numbers::number_mul(&factors[0], &Basic::negative_one());
        factors.splice(0..1, [Basic::negative_one(), positive]);
    }
    factors.sort_by_cached_key(sort_key);
    factors
}

/// Twice the number of nodes by which SymPy's `ordered` sorts (`_nodes`):
/// the nodes of the tree, a float counting for a half (`_node_count`:
/// `exp(2.5*x)` sorts before `exp(2*x)`), and for a derivative those of the
/// function plus the number of differentiations (`Derivative(f(y), y)`
/// counts 3). Doubled so that the half of a float is an integer.
fn nodes(e: &Basic) -> usize {
    if matches!(e.head(), Head::Derivative) {
        // an integer order counts as itself, a symbolic one by its nodes
        let counts: usize = e.args()[1..]
            .iter()
            .map(|pair| {
                let n: &Basic = &pair.args()[1];
                n.to_string()
                    .parse::<usize>()
                    .map(|k| 2 * k)
                    .unwrap_or_else(|_| nodes(n))
            })
            .sum();
        return nodes(&e.args()[0]) + counts;
    }
    half_nodes(e)
}

/// Twice the number of nodes, a float counting for a half (`_node_count`).
pub fn half_nodes(e: &Basic) -> usize {
    if e.is_float() {
        return 1;
    }
    2 + e.args().iter().map(half_nodes).sum::<usize>()
}

/// SymPy's `ordered` (`core.sorting.ordered`): by the number of nodes, then
/// the canonical key; expressions with the same key (two symbols of the same
/// name, one of them positive) by their `compare` key, where SymPy leaves
/// the order in which they come.
pub fn ordered(items: Vec<Basic>) -> Vec<Basic> {
    let mut items: Vec<Basic> = items;
    items.sort_by_cached_key(|e| (nodes(e), total_key(e)));
    items
}
