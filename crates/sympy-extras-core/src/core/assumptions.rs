//! Port of the rules of `sympy_extras/core/assumptions.py`: the predicates
//! of the assumptions system, their implications and the closure of a set
//! of facts (the structural rules for compound expressions come with the
//! evaluating functions).
//!
//! The predicates are the enum [`Predicate`] (Python's strings), declared in
//! alphabetical order of their names so that sorting them sorts the names,
//! as the Python code sorts the facts.

use std::collections::BTreeMap;
use std::sync::OnceLock;

/// A predicate of the assumptions system.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Predicate {
    algebraic,
    antihermitian,
    commutative,
    complex,
    composite,
    even,
    extended_negative,
    extended_nonnegative,
    extended_nonpositive,
    extended_nonzero,
    extended_positive,
    extended_real,
    finite,
    hermitian,
    imaginary,
    infinite,
    integer,
    irrational,
    negative,
    noninteger,
    nonnegative,
    nonpositive,
    nonzero,
    odd,
    polar,
    positive,
    prime,
    rational,
    real,
    transcendental,
    zero,
}

use Predicate::*;

/// The facts of a node: predicate -> truth value, sorted by name.
pub type Facts = BTreeMap<Predicate, bool>;

/// The predicates in Python's order (`PREDICATES`).
pub const PREDICATES: [Predicate; 31] = [
    commutative,
    complex,
    real,
    extended_real,
    imaginary,
    integer,
    noninteger,
    rational,
    irrational,
    algebraic,
    transcendental,
    positive,
    negative,
    nonnegative,
    nonpositive,
    zero,
    nonzero,
    extended_positive,
    extended_negative,
    extended_nonnegative,
    extended_nonpositive,
    extended_nonzero,
    even,
    odd,
    prime,
    composite,
    finite,
    infinite,
    hermitian,
    antihermitian,
    polar,
];

impl Predicate {
    /// The name (Python's string).
    pub fn name(self) -> &'static str {
        match self {
            algebraic => "algebraic",
            antihermitian => "antihermitian",
            commutative => "commutative",
            complex => "complex",
            composite => "composite",
            even => "even",
            extended_negative => "extended_negative",
            extended_nonnegative => "extended_nonnegative",
            extended_nonpositive => "extended_nonpositive",
            extended_nonzero => "extended_nonzero",
            extended_positive => "extended_positive",
            extended_real => "extended_real",
            finite => "finite",
            hermitian => "hermitian",
            imaginary => "imaginary",
            infinite => "infinite",
            integer => "integer",
            irrational => "irrational",
            negative => "negative",
            noninteger => "noninteger",
            nonnegative => "nonnegative",
            nonpositive => "nonpositive",
            nonzero => "nonzero",
            odd => "odd",
            polar => "polar",
            positive => "positive",
            prime => "prime",
            rational => "rational",
            real => "real",
            transcendental => "transcendental",
            zero => "zero",
        }
    }

    /// The predicate of a name (`None` for an unknown assumption).
    pub fn from_name(name: &str) -> Option<Predicate> {
        PREDICATES.iter().copied().find(|p| p.name() == name)
    }
}

/// Implications `(name, value) -> (name, value)`.
const RULES: &[(Predicate, bool, Predicate, bool)] = &[
    (integer, true, rational, true),
    (integer, true, noninteger, false),
    (rational, true, real, true),
    (rational, true, algebraic, true),
    (irrational, true, real, true),
    (irrational, true, rational, false),
    (real, true, complex, true),
    (real, true, extended_real, true),
    (real, true, imaginary, false),
    (real, true, finite, true),
    (real, true, hermitian, true),
    (imaginary, true, complex, true),
    (imaginary, true, real, false),
    (imaginary, true, extended_real, false),
    (imaginary, true, antihermitian, true),
    (complex, true, finite, true),
    (complex, true, commutative, true),
    (extended_real, true, commutative, true),
    (algebraic, true, complex, true),
    (algebraic, true, transcendental, false),
    (transcendental, true, complex, true),
    (infinite, true, finite, false),
    (finite, false, infinite, true),
    (positive, true, real, true),
    (positive, true, nonnegative, true),
    (positive, true, nonzero, true),
    (positive, true, negative, false),
    (positive, true, nonpositive, false),
    (positive, true, extended_positive, true),
    (negative, true, real, true),
    (negative, true, nonpositive, true),
    (negative, true, nonzero, true),
    (negative, true, positive, false),
    (negative, true, nonnegative, false),
    (negative, true, extended_negative, true),
    (nonnegative, true, real, true),
    (nonnegative, true, negative, false),
    (nonnegative, true, extended_nonnegative, true),
    (nonpositive, true, real, true),
    (nonpositive, true, positive, false),
    (nonpositive, true, extended_nonpositive, true),
    (zero, true, integer, true),
    (zero, true, even, true),
    (zero, true, nonnegative, true),
    (zero, true, nonpositive, true),
    (zero, true, nonzero, false),
    (zero, true, extended_nonzero, false),
    (zero, true, positive, false),
    (zero, true, negative, false),
    (nonzero, true, real, true),
    (nonzero, true, zero, false),
    (nonzero, true, extended_nonzero, true),
    (extended_positive, true, extended_nonnegative, true),
    (extended_positive, true, extended_nonzero, true),
    (extended_positive, true, extended_negative, false),
    (extended_positive, true, extended_nonpositive, false),
    (extended_negative, true, extended_nonpositive, true),
    (extended_negative, true, extended_nonzero, true),
    (extended_negative, true, extended_positive, false),
    (extended_negative, true, extended_nonnegative, false),
    (extended_nonnegative, true, extended_real, true),
    (extended_nonnegative, true, extended_negative, false),
    (extended_nonpositive, true, extended_real, true),
    (extended_nonpositive, true, extended_positive, false),
    (extended_nonzero, true, extended_real, true),
    (extended_nonzero, true, zero, false),
    (noninteger, true, extended_real, true),
    (noninteger, true, integer, false),
    (even, true, integer, true),
    (even, true, odd, false),
    (odd, true, integer, true),
    (odd, true, even, false),
    (prime, true, integer, true),
    (prime, true, positive, true),
    (prime, true, composite, false),
    (composite, true, integer, true),
    (composite, true, positive, true),
    (composite, true, prime, false),
];

/// Implications with two premises: `(a, va, b, vb) -> (c, vc)`.
const PAIR_RULES: &[(Predicate, bool, Predicate, bool, Predicate, bool)] = &[
    (nonnegative, true, nonzero, true, positive, true),
    (nonpositive, true, nonzero, true, negative, true),
    (nonnegative, true, nonpositive, true, zero, true),
    (real, true, negative, false, nonnegative, true),
    (real, true, positive, false, nonpositive, true),
    (real, true, zero, false, nonzero, true),
    (real, true, nonzero, false, zero, true),
    (real, true, rational, false, irrational, true),
    (integer, true, even, false, odd, true),
    (integer, true, odd, false, even, true),
    (
        extended_nonnegative,
        true,
        extended_nonzero,
        true,
        extended_positive,
        true,
    ),
    (
        extended_nonpositive,
        true,
        extended_nonzero,
        true,
        extended_negative,
        true,
    ),
    (extended_nonnegative, true, extended_nonpositive, true, zero, true),
    (
        extended_real,
        true,
        extended_negative,
        false,
        extended_nonnegative,
        true,
    ),
    (
        extended_real,
        true,
        extended_positive,
        false,
        extended_nonpositive,
        true,
    ),
    (extended_real, true, zero, false, extended_nonzero, true),
    (extended_real, true, extended_nonzero, false, zero, true),
    (extended_real, true, integer, false, noninteger, true),
    (extended_real, true, finite, true, real, true),
    (extended_positive, true, finite, true, positive, true),
    (extended_negative, true, finite, true, negative, true),
    (extended_nonnegative, true, finite, true, nonnegative, true),
    (extended_nonpositive, true, finite, true, nonpositive, true),
    (extended_nonzero, true, finite, true, nonzero, true),
    (complex, true, algebraic, false, transcendental, true),
    // (the other direction of the definitions: Symbol('x', real=True,
    // irrational=False) was not known rational)
    (real, true, irrational, false, rational, true),
    (extended_real, true, noninteger, false, integer, true),
    (complex, true, transcendental, false, algebraic, true),
];

/// Every fact which follows from the single fact by the implications and
/// their contrapositives (the fact itself first), in Python's order.
fn implied_from(name: Predicate, value: bool) -> Vec<(Predicate, bool)> {
    let mut found: Vec<(Predicate, bool)> = vec![(name, value)];
    let mut pending: Vec<(Predicate, bool)> = vec![(name, value)];
    let has = |found: &Vec<(Predicate, bool)>, p: Predicate| found.iter().any(|(q, _)| *q == p);
    while let Some((a, va)) = pending.pop() {
        for &(p, vp, q, vq) in RULES {
            if (p, vp) == (a, va) && !has(&found, q) {
                found.push((q, vq));
                pending.push((q, vq));
            }
            if (q, !vq) == (a, va) && !has(&found, p) {
                found.push((p, !vp));
                pending.push((p, !vp));
            }
        }
    }
    found
}

/// The consequences of each single fact, computed once.
fn implied(name: Predicate, value: bool) -> &'static [(Predicate, bool)] {
    static TABLE: OnceLock<BTreeMap<(Predicate, bool), Vec<(Predicate, bool)>>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = BTreeMap::new();
        for p in PREDICATES {
            for v in [true, false] {
                table.insert((p, v), implied_from(p, v));
            }
        }
        table
    });
    &table[&(name, value)]
}

/// The facts completed by the implications and their contrapositives; the
/// given facts are processed in their order, the first value of a fact
/// winning (so that a contradiction among them stays visible).
pub fn closure(facts: &[(Predicate, bool)]) -> Facts {
    let mut known: Facts = Facts::new();
    for &(p, v) in facts {
        known.insert(p, v);
    }
    let mut pending: Vec<(Predicate, bool)> = facts.to_vec();
    while !pending.is_empty() {
        for &(name, value) in &pending {
            if known.get(&name) == Some(&value) {
                for &(b, vb) in implied(name, value) {
                    known.entry(b).or_insert(vb);
                }
            }
        }
        pending.clear();
        for &(a, va, b, vb, c, vc) in PAIR_RULES {
            if !known.contains_key(&c) && known.get(&a) == Some(&va) && known.get(&b) == Some(&vb) {
                known.insert(c, vc);
                pending.push((c, vc));
            }
        }
    }
    known
}

/// Whether no implication is contradicted by the facts.
pub fn is_consistent(facts: &[(Predicate, bool)]) -> bool {
    closed_consistently(&closure(facts))
}

/// [`is_consistent`] for facts which [`closure`] completed
/// (`closed_consistently`).
pub fn closed_consistently(known: &Facts) -> bool {
    for &(a, va, b, vb) in RULES {
        if known.get(&a) == Some(&va) && known.get(&b) == Some(&!vb) {
            return false;
        }
    }
    for &(a, va, b, vb, c, vc) in PAIR_RULES {
        if known.get(&a) == Some(&va) && known.get(&b) == Some(&vb) && known.get(&c) == Some(&!vc) {
            return false;
        }
    }
    true
}

/// The order in which facts are tried as generators of a closed set.
const GENERATOR_ORDER: [Predicate; 31] = [
    positive,
    negative,
    zero,
    prime,
    composite,
    even,
    odd,
    integer,
    rational,
    irrational,
    algebraic,
    transcendental,
    imaginary,
    nonzero,
    nonnegative,
    nonpositive,
    real,
    extended_positive,
    extended_negative,
    extended_nonzero,
    extended_nonnegative,
    extended_nonpositive,
    noninteger,
    extended_real,
    infinite,
    finite,
    complex,
    hermitian,
    antihermitian,
    polar,
    commutative,
];

/// A small set of facts whose closure is the closure of `facts`,
/// `commutative = true` (the default) left out; in the order of the
/// generators.
pub fn minimal_generators(facts: &[(Predicate, bool)]) -> Vec<(Predicate, bool)> {
    let mut target: Facts = closure(facts);
    if target.get(&commutative) == Some(&true) {
        target.remove(&commutative);
    }
    let mut generators: Vec<(Predicate, bool)> = Vec::new();
    for name in GENERATOR_ORDER {
        for value in [true, false] {
            if target.get(&name) == Some(&value) && closure(&generators).get(&name) != Some(&value) {
                generators.push((name, value));
            }
        }
    }
    for (&name, &value) in &target {
        if closure(&generators).get(&name) != Some(&value) {
            generators.push((name, value));
        }
    }
    generators
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctests() {
        let c = closure(&[(positive, true)]);
        assert_eq!(
            (c[&real], c[&nonzero], c[&negative], c[&zero], c[&extended_positive]),
            (true, true, false, false, true)
        );
        assert!(closure(&[(integer, true), (even, false)])[&odd]);
        assert!(is_consistent(&[(positive, true), (integer, true)]));
        assert!(!is_consistent(&[(positive, true), (zero, true)]));
        assert!(!is_consistent(&[(even, true), (odd, true)]));
        assert!(!is_consistent(&[(real, true), (rational, false), (irrational, false)]));
        assert_eq!(
            minimal_generators(
                &closure(&[(positive, true), (integer, true)])
                    .into_iter()
                    .collect::<Vec<_>>()
            ),
            vec![(positive, true), (integer, true)]
        );
        let names: Vec<&str> = PREDICATES.iter().map(|p| p.name()).collect();
        let mut sorted: Vec<&str> = names.clone();
        sorted.sort();
        let mut by_enum: Vec<Predicate> = PREDICATES.to_vec();
        by_enum.sort();
        assert_eq!(by_enum.iter().map(|p| p.name()).collect::<Vec<_>>(), sorted);
    }
}

// ---------------------------------------------------------------------
// the structural rules: the facts of a node from those of its arguments
// (ported from the version of sympy_extras/core/assumptions.py at 2d17798)

use super::basic::{Basic, Head};
use super::evalf::{numeric_value, parts, real_int, Real};
use crate::numbers::{bit, denom, is_negative, numer, Int, Rat};

/// The facts of a node before their closure, in the order they are set
/// (Python's `dict`: setting a known fact keeps its place).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FactList(Vec<(Predicate, bool)>);

impl FactList {
    pub fn new() -> FactList {
        FactList(Vec::new())
    }

    pub fn get(&self, p: Predicate) -> Option<bool> {
        self.0.iter().find(|(q, _)| *q == p).map(|(_, v)| *v)
    }

    pub fn contains(&self, p: Predicate) -> bool {
        self.get(p).is_some()
    }

    /// `facts[p] = v`.
    pub fn set(&mut self, p: Predicate, v: bool) {
        match self.0.iter_mut().find(|(q, _)| *q == p) {
            Some(entry) => entry.1 = v,
            None => self.0.push((p, v)),
        }
    }

    /// `facts.setdefault(p, v)`.
    pub fn set_default(&mut self, p: Predicate, v: bool) {
        if !self.contains(p) {
            self.0.push((p, v));
        }
    }

    pub fn remove(&mut self, p: Predicate) {
        self.0.retain(|(q, _)| *q != p);
    }

    /// `facts.update(...)`.
    pub fn update(&mut self, items: &[(Predicate, bool)]) {
        for &(p, v) in items {
            self.set(p, v);
        }
    }

    pub fn items(&self) -> &[(Predicate, bool)] {
        &self.0
    }
}

/// `facts.get(name) is True` on closed facts.
fn yes(f: &Facts, p: Predicate) -> bool {
    f.get(&p) == Some(&true)
}

/// `facts.get(name) is False` on closed facts.
fn no(f: &Facts, p: Predicate) -> bool {
    f.get(&p) == Some(&false)
}

fn number_facts(n: &Basic) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(commutative, true);
    match n.head() {
        Head::Rational { value, .. } => {
            facts.update(&[(rational, true), (finite, true), (imaginary, false), (algebraic, true)]);
            let p: Int = numer(value);
            facts.set(integer, value.is_int());
            facts.set(zero, p.is_zero());
            facts.set(positive, p > Int::ZERO);
            facts.set(negative, is_negative(&p));
            facts.set(irrational, false);
            if value.is_int() {
                facts.set(even, !bit(&p, 0));
                // Python's n.p % 2 == 1 (floor modulo): odd for every odd integer
                facts.set(odd, bit(&p, 0));
                let is_prime: bool = crate::ntheory::isprime(&p);
                facts.set(prime, is_prime);
                facts.set(composite, p > Int::ONE && !is_prime);
            } else {
                facts.set(prime, false);
                facts.set(composite, false);
            }
        }
        Head::Float { value, .. } => {
            facts.update(&[(real, true), (finite, true), (imaginary, false), (composite, false)]);
            facts.set(zero, value.is_zero());
            facts.set(positive, !value.is_zero() && !crate::numbers::rat_is_negative(value));
            facts.set(negative, crate::numbers::rat_is_negative(value));
            facts.set(noninteger, !value.is_int());
        }
        Head::Infinity => facts.update(&[
            (extended_real, true),
            (real, false),
            (complex, false),
            (finite, false),
            (infinite, true),
            (extended_positive, true),
            (zero, false),
            (negative, false),
            (integer, false),
            (rational, false),
            (imaginary, false),
            (algebraic, false),
            (transcendental, false),
        ]),
        Head::NegativeInfinity => facts.update(&[
            (extended_real, true),
            (real, false),
            (complex, false),
            (finite, false),
            (infinite, true),
            (extended_negative, true),
            (zero, false),
            (positive, false),
            (integer, false),
            (rational, false),
            (imaginary, false),
            (algebraic, false),
            (transcendental, false),
        ]),
        Head::ComplexInfinity => facts.update(&[
            (real, false),
            (extended_real, false),
            (complex, false),
            (finite, false),
            (infinite, true),
            (zero, false),
            (imaginary, false),
            (integer, false),
            (rational, false),
            (algebraic, false),
            (transcendental, false),
            (noninteger, false),
        ]),
        _ => {} // nan: nothing is known
    }
    facts
}

/// The facts of a number or a named constant (`pi`, `E`, `I`, ...), empty
/// for anything else.
pub fn constant_facts(e: &Basic) -> FactList {
    if e.is_number_node() {
        return number_facts(e);
    }
    let mut facts: FactList = FactList::new();
    match e.head() {
        Head::Pi | Head::Exp1 => facts.update(&[
            (commutative, true),
            (real, true),
            (positive, true),
            (irrational, true),
            (integer, false),
            (prime, false),
            (transcendental, true),
            (composite, false),
        ]),
        Head::GoldenRatio | Head::TribonacciConstant => facts.update(&[
            (commutative, true),
            (real, true),
            (positive, true),
            (irrational, true),
            (integer, false),
            (prime, false),
            (algebraic, true),
            (composite, false),
        ]),
        Head::EulerGamma | Head::Catalan => facts.update(&[(commutative, true), (real, true), (positive, true)]),
        Head::ImaginaryUnit => facts.update(&[
            (commutative, true),
            (imaginary, true),
            (real, false),
            (finite, true),
            (zero, false),
            (integer, false),
            (rational, false),
            (extended_real, false),
            (algebraic, true),
        ]),
        _ => {}
    }
    facts
}

/// Whether `e` is built from numbers and constants only.
pub fn is_number(e: &Basic) -> bool {
    // an undefined function, a derivative, and a node with a Tuple argument
    // (not an expression: Subs) are not numbers
    if e.is_symbol()
        || matches!(
            e.head(),
            Head::Undefined(_) | Head::WildFunction(_) | Head::Derivative | Head::Tuple | Head::Dict | Head::Lambda
        )
        || crate::sets::sets::is_set(e)
        || matches!(
            e.head(),
            Head::AccumBounds
                | Head::Piecewise
                | Head::ExprCondPair
                | Head::Hyper
                | Head::MeijerG
                | Head::FoxH
                | Head::ForAll
                | Head::Exists
                | Head::Predicate(_)
                | Head::AppliedPredicate
        )
    {
        return false;
    }
    if matches!(e.head(), Head::ComplexRootOf(_)) {
        // _is_number_node: a number (its variable is bound)
        return true;
    }
    if matches!(e.head(), Head::TranscendentalRoot | Head::AlgebraicNumber) {
        return true;
    }
    if matches!(e.head(), Head::Integral) {
        return crate::integrals::integral::is_number(e);
    }
    if matches!(e.head(), Head::IndexedRoot | Head::RootSum) {
        // _is_number_node: no free symbols (the variable is bound)
        return e.free_symbols().is_empty();
    }
    e.args().iter().all(is_number)
}

/// The sign of a sum from the signs of its terms (`extended` selects the
/// extended predicates).
fn sign_facts(sub: &[&Facts], extended: bool, facts: &mut FactList) {
    let (pos, neg, nonneg, nonpos) = if extended {
        (
            extended_positive,
            extended_negative,
            extended_nonnegative,
            extended_nonpositive,
        )
    } else {
        (positive, negative, nonnegative, nonpositive)
    };
    if sub.iter().all(|s| yes(s, pos)) {
        facts.set(pos, true);
    } else if sub.iter().all(|s| yes(s, nonneg)) {
        facts.set(nonneg, true);
        if sub.iter().any(|s| yes(s, pos)) {
            facts.set(pos, true);
        }
    }
    if sub.iter().all(|s| yes(s, neg)) {
        facts.set(neg, true);
    } else if sub.iter().all(|s| yes(s, nonpos)) {
        facts.set(nonpos, true);
        if sub.iter().any(|s| yes(s, neg)) {
            facts.set(neg, true);
        }
    }
}

/// The facts of a sum from the facts of its terms.
pub fn add_facts(args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    let sub: Vec<&Facts> = args.iter().map(facts_of).collect();
    // SymPy's Add._eval_is_infinite: every term decided, exactly one
    // infinite (two might cancel)
    if sub.iter().all(|s| s.contains_key(&infinite)) && sub.iter().filter(|s| yes(s, infinite)).count() == 1 {
        facts.update(&[(infinite, true), (finite, false)]);
    }
    for name in [
        commutative,
        finite,
        integer,
        rational,
        real,
        complex,
        extended_real,
        hermitian,
        antihermitian,
        algebraic,
    ] {
        if sub.iter().all(|s| yes(s, name)) {
            facts.set(name, true);
        } else if name == commutative && sub.iter().any(|s| no(s, name)) {
            facts.set(name, false);
        }
    }
    for name in [rational, integer, algebraic] {
        let domain: Predicate = if name == algebraic { complex } else { real };
        let falses: usize = sub.iter().filter(|s| no(s, name)).count();
        let trues: usize = sub.iter().filter(|s| yes(s, name)).count();
        if sub.iter().all(|s| yes(s, domain)) && falses == 1 && trues == sub.len() - 1 {
            facts.set(name, false);
        }
    }
    if facts.get(algebraic) == Some(false) && sub.iter().filter(|s| yes(s, transcendental)).count() == 1 {
        facts.set(transcendental, true);
    }
    if facts.get(integer) == Some(false)
        && sub.iter().all(|s| yes(s, extended_real))
        && sub.iter().filter(|s| yes(s, noninteger)).count() == 1
    {
        facts.set(noninteger, true);
    }
    sign_facts(&sub, false, &mut facts);
    sign_facts(&sub, true, &mut facts);
    if sub.iter().all(|s| yes(s, zero)) {
        facts.set(zero, true);
    }
    if facts.get(integer) == Some(true) && sub.iter().all(|s| yes(s, even) || yes(s, odd)) {
        let odds: usize = sub.iter().filter(|s| yes(s, odd)).count();
        facts.set(odd, odds % 2 == 1);
        facts.set(even, odds % 2 == 0);
    }
    // a real part and a nonzero imaginary part: not real, not zero
    let imaginary_terms: Vec<&&Facts> = sub.iter().filter(|s| yes(s, imaginary)).collect();
    if !imaginary_terms.is_empty() && sub.iter().all(|s| yes(s, real) || yes(s, imaginary)) {
        if imaginary_terms.len() == sub.len() {
            // imaginary terms may cancel (2**(1/3)*I - (2**(1/3)*(sqrt(3) +
            // I)/2)**3*...): the sum is imaginary only when the sum of the
            // real numbers term*I is known not to vanish (SymPy's
            // Add._eval_is_imaginary)
            let turned: Option<Basic> = args
                .iter()
                .map(|a| crate::core::mul::mul(&[a.clone(), Basic::imaginary_unit()]).ok())
                .collect::<Option<Vec<Basic>>>()
                .and_then(|terms| crate::core::add::add(&terms).ok());
            if turned.is_some_and(|t| no(facts_of(&t), zero)) {
                facts.set(imaginary, true);
            }
        } else if imaginary_terms.len() == 1 && no(imaginary_terms[0], zero) {
            facts.update(&[(real, false), (zero, false), (extended_real, false)]);
            if sub.iter().all(|s| yes(s, finite)) {
                facts.set(finite, true);
            }
            let reals: Vec<Basic> = args
                .iter()
                .zip(&sub)
                .filter(|(_, s)| yes(s, real))
                .map(|(a, _)| a.clone())
                .collect();
            let real_part: bool = if reals.len() == 1 {
                no(facts_of(&reals[0]), zero)
            } else if sub.iter().any(|s| yes(s, real) && no(s, zero)) && reals.iter().all(is_number) {
                // (the real numbers may cancel: sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6)) + I is I)
                crate::core::add::add(&reals).is_ok_and(|total| no(facts_of(&total), zero))
            } else {
                false
            };
            if real_part {
                facts.set(imaginary, false);
            }
        }
    }
    // a real part and a single term which is not real: not real, not zero
    let non_real: Vec<usize> = (0..sub.len())
        .filter(|&i| no(sub[i], real) && yes(sub[i], complex))
        .collect();
    if non_real.len() == 1 && (0..sub.len()).all(|i| yes(sub[i], real) || i == non_real[0]) {
        facts.update(&[(real, false), (extended_real, false), (zero, false)]);
    }
    if !facts.contains(positive) && !facts.contains(negative) && sub.iter().all(|s| yes(s, real)) {
        let numbers: Vec<Basic> = args.iter().filter(|a| is_number(a)).cloned().collect();
        let others: Vec<&Facts> = args
            .iter()
            .zip(&sub)
            .filter(|(a, _)| !is_number(a))
            .map(|(_, s)| *s)
            .collect();
        let sign: Option<i32> = if numbers.is_empty() {
            None
        } else {
            numeric_sign(&numbers)
        };
        match sign {
            Some(s) if others.is_empty() => facts.update(&[(positive, s > 0), (negative, s < 0), (zero, false)]),
            Some(s) if s > 0 && others.iter().all(|o| yes(o, nonnegative)) => {
                facts.update(&[(positive, true), (zero, false)])
            }
            Some(s) if s < 0 && others.iter().all(|o| yes(o, nonpositive)) => {
                facts.update(&[(negative, true), (zero, false)])
            }
            _ => {}
        }
    }
    // SymPy's _monotonic_sign for an integer term and a rational constant:
    // k + c >= 1 + c for a positive integer k
    if args.len() == 2 && !facts.contains(positive) && !facts.contains(negative) {
        let constants: Vec<usize> = (0..2).filter(|&i| args[i].is_rational_class()).collect();
        if constants.len() == 1 {
            let c: Rat = args[constants[0]].as_rational().expect("a rational").clone();
            let other: &Facts = if constants[0] == 0 { sub[1] } else { sub[0] };
            if yes(other, integer) {
                let low: Option<Rat> = if yes(other, positive) {
                    Some(Rat::ONE)
                } else if yes(other, nonnegative) {
                    Some(Rat::ZERO)
                } else {
                    None
                };
                let high: Option<Rat> = if yes(other, negative) {
                    Some(-Rat::ONE)
                } else if yes(other, nonpositive) {
                    Some(Rat::ZERO)
                } else {
                    None
                };
                if let Some(low) = low {
                    if &low + &c >= Rat::ZERO {
                        facts.update(&[(nonnegative, true), (negative, false), (real, true)]);
                        if &low + &c > Rat::ZERO {
                            facts.update(&[(positive, true), (zero, false), (nonpositive, false)]);
                        }
                    }
                }
                if let Some(high) = high {
                    if &high + &c <= Rat::ZERO {
                        facts.update(&[(nonpositive, true), (positive, false), (real, true)]);
                        if &high + &c < Rat::ZERO {
                            facts.update(&[(negative, true), (zero, false), (nonnegative, false)]);
                        }
                    }
                }
            }
        }
    }
    // not SymPy's: a rational constant and a rational multiple of a node known to lie in an open interval
    // (BoundedDummy: d - 1 < 0 for d in (0, 1)); the interval of the sum on one side of zero is its sign
    if args.len() == 2 && (!facts.contains(positive) && !facts.contains(negative) || !facts.contains(integer)) {
        let ends: Option<(Rat, Rat)> = affine_interval(args);
        if let Some((low, high)) = &ends {
            if !facts.contains(positive) && !facts.contains(negative) {
                if *low >= Rat::ZERO {
                    facts.update(&[(positive, true), (negative, false), (zero, false), (real, true)]);
                } else if *high <= Rat::ZERO {
                    facts.update(&[(negative, true), (positive, false), (zero, false), (real, true)]);
                }
            }
            if !facts.contains(integer)
                && crate::numbers::rat_from_int(&(crate::numbers::rat_floor(low) + Int::ONE)) >= *high
            {
                // (no integer in the interval)
                facts.update(&[(integer, false), (real, true)]);
            }
        }
    }
    // the real terms are numbers: the sum is not imaginary (SymPy answers
    // None when a symbol is among them)
    if facts.get(imaginary) == Some(false)
        && !args
            .iter()
            .zip(&sub)
            .filter(|(_, s)| yes(s, real))
            .all(|(a, _)| is_number(a))
    {
        facts.remove(imaginary);
    }
    facts
}

/// The open interval of `c + k*t` for the two terms `c` (a rational
/// number) and `k*t` (`k` rational, `t` in a known open interval) of a sum
/// (`_affine_interval`).
fn affine_interval(args: &[Basic]) -> Option<(Rat, Rat)> {
    let constant: Vec<&Basic> = args.iter().filter(|a| a.is_rational_class()).collect();
    if args.len() != 2 || constant.len() != 1 {
        return None;
    }
    let other: &Basic = if args[0] == *constant[0] { &args[1] } else { &args[0] };
    let (low, high) = open_interval(other)?;
    let c: &Rat = constant[0].as_rational()?;
    Some((c + &low, c + &high))
}

/// An open interval of rational ends in which the node is known to lie
/// (a real number), `None` when none is known: the sign of `k*node + c`
/// follows from it ([`add_facts`]); the one of a [`crate::core::symbol::BoundedDummy`]
/// (`Expr._open_interval`).
pub fn own_open_interval(e: &Basic) -> Option<(Rat, Rat)> {
    match e.head() {
        Head::Dummy(data, _) => data.interval.clone(),
        _ => None,
    }
}

/// An open interval `(low, high)` of rational ends in which `e` is known
/// to lie, for a node which says so ([`own_open_interval`], a
/// [`crate::core::symbol::BoundedDummy`]) and for `k*t + c` of such a `t`
/// with rational `k != 0` and `c`; `None` otherwise (`open_interval`).
pub fn open_interval(e: &Basic) -> Option<(Rat, Rat)> {
    if let Some(own) = own_open_interval(e) {
        return Some(own);
    }
    if e.is_mul() {
        let (k, term) = super::expr::as_coeff_mul(e);
        let k: &Rat = k.as_rational()?;
        if *k == Rat::ZERO || *k == Rat::ONE {
            return None;
        }
        let (low, high) = open_interval(&term)?;
        let (first, second) = (k * &low, k * &high);
        return Some(if first < second {
            (first, second)
        } else {
            (second, first)
        });
    }
    if e.is_add() {
        return affine_interval(e.args());
    }
    None
}

fn abs_real(x: &Real) -> Real {
    if x < &Real::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

fn sign_of(x: &Real) -> i32 {
    if x > &Real::ZERO {
        1
    } else if x < &Real::ZERO {
        -1
    } else {
        0
    }
}

/// `scale * 2**(-(prec - 20))`, the size below which a value is noise.
fn noise(scale: &Real, prec: usize) -> Real {
    scale / real_int(&Int::from(2u8).pow(prec - 20), prec + 20)
}

/// Whether a value at 53 bits agrees with the value at 160 bits to the
/// accuracy which 53 bits can trust (`_values_agree`): a function of a
/// rounding error has the same sign at both precisions by chance but not
/// the same size.
fn values_agree(low: &(Real, Real), high: &(Real, Real)) -> bool {
    let scale: Real = {
        let (a, b) = (abs_real(&high.0), abs_real(&high.1));
        if a > b {
            a
        } else {
            b
        }
    };
    let bound: Real = noise(&scale, 53);
    let dr: Real = &low.0 - &high.0;
    let di: Real = &low.1 - &high.1;
    &(&dr * &dr) + &(&di * &di) <= &bound * &bound
}

/// The facts of a numerical expression found by evaluating it at two
/// precisions: real or not, its sign, purely imaginary; nothing when the
/// value is too small to be trusted.
pub fn numeric_facts(e: &Basic) -> FactList {
    let mut reals: Vec<i32> = Vec::new();
    let mut imaginaries: Vec<i32> = Vec::new();
    let mut values: Vec<(Real, Real)> = Vec::new();
    for prec in [53usize, 160] {
        let value = match numeric_value(e, prec) {
            Some(v) => v,
            None => return FactList::new(),
        };
        values.push(parts(&value));
        let (re, im) = parts(&value);
        let (are, aim) = (abs_real(&re), abs_real(&im));
        let scale: Real = if are > aim { are.clone() } else { aim.clone() };
        if scale == Real::ZERO {
            return FactList::new();
        }
        let threshold: Real = noise(&scale, prec);
        reals.push(if are <= threshold { 0 } else { sign_of(&re) });
        imaginaries.push(if aim <= threshold { 0 } else { sign_of(&im) });
    }
    let mut facts: FactList = FactList::new();
    if reals[0] != reals[1] || imaginaries[0] != imaginaries[1] {
        return facts;
    }
    if !values_agree(&values[0], &values[1]) {
        // a function of a rounding error (sqrt of a hidden zero is noise of
        // a sign of its own, the same at both precisions): issue #25
        return facts;
    }
    if imaginaries[0] != 0 {
        facts.update(&[(real, false), (zero, false)]);
        if reals[0] == 0 {
            facts.set(imaginary, true);
        }
    } else if reals[0] != 0 {
        facts.update(&[
            (real, true),
            (zero, false),
            (positive, reals[0] > 0),
            (negative, reals[0] < 0),
        ]);
    }
    facts
}

/// The sign of a sum of real numbers found numerically at two precisions,
/// `None` when the sum is too small to be trusted.
fn numeric_sign(args: &[Basic]) -> Option<i32> {
    let mut signs: Vec<i32> = Vec::new();
    let mut totals: Vec<(Real, Real)> = Vec::new();
    for prec in [53usize, 160] {
        let mut total: Real = Real::ZERO;
        let mut scale: Real = Real::ZERO;
        for a in args {
            let (re, im) = parts(&numeric_value(a, prec)?);
            if im != Real::ZERO {
                return None;
            }
            let magnitude: Real = abs_real(&re);
            if magnitude > scale {
                scale = magnitude;
            }
            total = &total + &re;
        }
        if scale == Real::ZERO || abs_real(&total) <= noise(&scale, prec) {
            return None;
        }
        signs.push(sign_of(&total));
        totals.push((total, Real::ZERO));
    }
    if !values_agree(&totals[0], &totals[1]) {
        return None;
    }
    if signs[0] == signs[1] {
        Some(signs[0])
    } else {
        None
    }
}

/// The numerical term and the rest of a canonical sum, structurally.
fn split_constant(e: &Basic) -> (Rat, Vec<Basic>) {
    if let Some(r) = e.as_rational() {
        return (r.clone(), Vec::new());
    }
    if e.is_add() {
        let mut constant: Rat = Rat::ZERO;
        let mut rest: Vec<Basic> = Vec::new();
        for a in e.args() {
            match a.as_rational() {
                Some(r) => constant = &constant + r,
                None => rest.push(a.clone()),
            }
        }
        return (constant, rest);
    }
    (Rat::ZERO, vec![e.clone()])
}

/// Whether two factors differ by an odd integer (`n*(n - 1)` is even).
///
/// Python evaluates `g - f`; for evaluated (canonical) factors the
/// difference is a number exactly when their non-numerical terms agree, so
/// the test is structural here until `add` is ported.
fn consecutive_factors(args: &[Basic]) -> bool {
    for (i, f) in args.iter().enumerate() {
        for g in &args[i + 1..] {
            let (cf, rf) = split_constant(f);
            let (cg, rg) = split_constant(g);
            if rf == rg {
                let d: Rat = cg - cf;
                if d.is_int() && bit(&numer(&d), 0) {
                    return true;
                }
            }
        }
    }
    false
}

/// The facts of a product from the facts of its factors.
pub fn mul_facts(args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    let sub: Vec<&Facts> = args.iter().map(facts_of).collect();
    for name in [
        commutative,
        finite,
        integer,
        rational,
        real,
        complex,
        extended_real,
        algebraic,
    ] {
        if sub.iter().all(|s| yes(s, name)) {
            facts.set(name, true);
        } else if name == commutative && sub.iter().any(|s| no(s, name)) {
            facts.set(name, false);
        }
    }
    if sub.iter().any(|s| yes(s, zero)) && sub.iter().all(|s| !no(s, finite)) {
        facts.set(zero, true);
    }
    if sub.iter().all(|s| yes(s, nonzero)) {
        facts.set(nonzero, true);
    }
    if sub.iter().all(|s| yes(s, extended_nonzero)) {
        facts.set(extended_nonzero, true);
    }
    if sub.iter().all(|s| no(s, zero)) {
        facts.set(zero, false);
        // SymPy's Mul._eval_is_infinite: an infinite factor and no factor
        // which may be zero make an infinite product
        if sub.iter().any(|s| yes(s, infinite)) {
            facts.update(&[(infinite, true), (finite, false)]);
        }
    }
    for extended in [false, true] {
        let (pos, neg, nonneg, nonpos, re) = if extended {
            (
                extended_positive,
                extended_negative,
                extended_nonnegative,
                extended_nonpositive,
                extended_real,
            )
        } else {
            (positive, negative, nonnegative, nonpositive, real)
        };
        if sub.iter().all(|s| yes(s, re)) {
            if sub.iter().all(|s| yes(s, pos) || yes(s, neg)) {
                let negatives: usize = sub.iter().filter(|s| yes(s, neg)).count();
                facts.set(pos, negatives % 2 == 0);
                facts.set(neg, negatives % 2 == 1);
            } else if sub.iter().all(|s| yes(s, nonneg) || yes(s, nonpos)) {
                let negatives: usize = sub.iter().filter(|s| yes(s, nonpos) && !yes(s, nonneg)).count();
                facts.set(if negatives % 2 == 0 { nonneg } else { nonpos }, true);
            }
        }
    }
    if facts.get(integer) == Some(true) {
        if sub.iter().any(|s| yes(s, even)) || consecutive_factors(args) {
            facts.set(even, true);
        } else if sub.iter().all(|s| yes(s, odd)) {
            facts.set(odd, true);
        }
    }
    let irrationals: Vec<usize> = (0..sub.len()).filter(|&i| yes(sub[i], irrational)).collect();
    if irrationals.len() == 1
        && (0..sub.len()).all(|i| i == irrationals[0] || (yes(sub[i], rational) && no(sub[i], zero)))
    {
        facts.update(&[(irrational, true), (rational, false)]);
    } else if args.len() == 2 && args[0].as_rational() == Some(&crate::numbers::rat(1, 2)) {
        // SymPy: an even number halved is an integer, an odd one is not
        if yes(sub[1], even) {
            facts.set(integer, true);
        } else if yes(sub[1], odd) {
            facts.update(&[(integer, false), (rational, true)]);
        }
    }
    let imaginary_factors: usize = sub.iter().filter(|s| yes(s, imaginary)).count();
    if imaginary_factors == 1
        && sub.iter().all(|s| yes(s, real) || yes(s, imaginary))
        && sub.iter().all(|s| no(s, zero))
    {
        facts.update(&[(imaginary, true), (real, false), (zero, false), (extended_real, false)]);
        if sub.iter().all(|s| yes(s, finite)) {
            facts.set(finite, true);
        }
    }
    let transcendentals: usize = sub.iter().filter(|s| yes(s, transcendental)).count();
    if transcendentals == 1
        && sub
            .iter()
            .filter(|s| !yes(s, transcendental))
            .all(|s| yes(s, algebraic) && no(s, zero))
    {
        facts.update(&[(transcendental, true), (algebraic, false)]);
    }
    // SymPy: a product is polar when it has a polar factor and every factor
    // is polar or positive, and not polar otherwise
    facts.set(
        polar,
        sub.iter().any(|s| yes(s, polar)) && sub.iter().all(|s| yes(s, polar) || yes(s, positive)),
    );
    if !facts.contains(real) && args.iter().all(is_number) {
        let product: Basic = Basic::new(Head::Mul, args.to_vec());
        for &(name, known) in numeric_facts(&product).items() {
            facts.set_default(name, known);
        }
    }
    // nonzero real factors and a single factor which is not real: not real
    let non_real: Vec<usize> = (0..sub.len())
        .filter(|&i| no(sub[i], real) && yes(sub[i], complex))
        .collect();
    if non_real.len() == 1 && (0..sub.len()).all(|i| (yes(sub[i], real) && no(sub[i], zero)) || i == non_real[0]) {
        facts.update(&[(real, false), (extended_real, false)]);
        if no(sub[non_real[0]], zero) {
            facts.set(zero, false);
        }
        if no(sub[non_real[0]], imaginary) {
            facts.set(imaginary, false);
        }
    }
    facts
}

/// The facts of a power from the facts of its base and exponent.
pub fn pow_facts(base: &Basic, exp: &Basic) -> FactList {
    let mut facts: FactList = FactList::new();
    let (b, e) = (facts_of(base), facts_of(exp));
    if yes(b, infinite) && yes(e, negative) && yes(b, commutative) {
        // SymPy's Pow._eval_is_zero (1/oo is 0: sympy/sympy#31291, A2 and N6)
        facts.update(&[(commutative, true), (zero, true)]);
        return facts;
    }
    if yes(b, commutative) && yes(e, commutative) {
        facts.set(commutative, true);
    } else if no(b, commutative) || no(e, commutative) {
        facts.set(commutative, false);
    }
    let exp_rational: Option<&Rat> = exp.as_rational();
    if yes(b, integer) && yes(e, integer) && yes(e, nonnegative) {
        facts.set(integer, true);
    }
    if yes(b, rational) && yes(e, integer) && (yes(e, nonnegative) || yes(b, nonzero)) {
        facts.set(rational, true);
    }
    if yes(b, real) && yes(e, integer) && (yes(e, nonnegative) || yes(b, nonzero)) {
        facts.set(real, true);
    }
    if yes(b, extended_real) && yes(e, integer) && yes(e, positive) {
        facts.set(extended_real, true);
    }
    if yes(b, positive) && yes(e, real) {
        facts.update(&[(positive, true), (real, true)]);
    }
    if yes(b, extended_positive) && yes(e, positive) {
        facts.set(extended_positive, true);
    }
    if yes(b, extended_positive) && yes(e, real) {
        facts.set(extended_nonnegative, true);
    }
    if yes(b, nonnegative) && yes(e, positive) {
        facts.update(&[(nonnegative, true), (real, true)]);
    }
    if yes(b, real) && yes(b, nonzero) && yes(e, even) {
        facts.set(positive, true);
    }
    if yes(b, real) && yes(e, even) && (yes(e, nonnegative) || yes(b, nonzero)) {
        facts.set(nonnegative, true); // x**(-2) may be zoo
    }
    if yes(b, negative) && yes(e, odd) {
        facts.set(negative, true);
    }
    // SymPy's Pow._eval_is_extended_real (real base and exponent)
    // (an infinite exponent of a base which may be 1 may give 1**oo, nan:
    // sympy/sympy#30619)
    let no_one_to_infinity: bool = yes(e, finite)
        || yes(b, infinite)
        || (base.is_rational_class() && !base.as_rational().is_some_and(|r| *r == Rat::ONE))
        || matches!(
            base.head(),
            Head::Pi | Head::Exp1 | Head::GoldenRatio | Head::EulerGamma | Head::Catalan | Head::TribonacciConstant
        );
    if yes(b, extended_real) && yes(e, extended_real) {
        if (no_one_to_infinity
            && (yes(b, extended_positive) || (yes(b, extended_nonnegative) && yes(e, extended_nonnegative))))
            || (yes(e, integer) && (yes(b, extended_nonzero) || yes(e, nonnegative)))
        {
            facts.set_default(extended_real, true);
        } else if yes(b, extended_negative) && exp_rational.is_some_and(|r| yes(b, finite) || *r > Rat::ZERO) {
            // (SymPy for a negative exponent too: (-oo)**(-1/2) is 0)
            facts.set_default(extended_real, false);
        }
    }
    // SymPy's Pow._eval_is_extended_negative
    let mut negative_value: Option<bool> = None;
    if exp_rational == Some(&crate::numbers::rat(1, 2)) && (yes(b, complex) || yes(b, extended_real)) {
        // only for a base known to be a number: sqrt(a) of a plain symbol is
        // not known to be non-negative (SymPy's is_extended_negative is None)
        negative_value = Some(false);
    } else if yes(b, extended_negative) {
        if yes(e, odd) && yes(b, finite) {
            negative_value = Some(true);
        } else if yes(e, even) {
            negative_value = Some(false);
        }
    } else if yes(b, extended_positive) {
        if yes(e, extended_real) && no_one_to_infinity {
            negative_value = Some(false);
        }
    } else if yes(b, zero) {
        if yes(e, extended_real) {
            negative_value = Some(false);
        }
    } else if yes(b, extended_nonnegative) {
        if yes(e, extended_nonnegative) && no_one_to_infinity {
            negative_value = Some(false);
        }
    } else if (yes(b, extended_nonpositive) || yes(b, extended_real)) && yes(e, even) {
        negative_value = Some(false);
    }
    if let Some(v) = negative_value {
        facts.set_default(extended_negative, v);
    }
    if yes(b, zero) && yes(e, positive) {
        facts.set(zero, true);
    }
    if yes(b, nonzero) && yes(e, real) && yes(e, finite) {
        facts.set(zero, false);
    }
    if yes(b, finite) && yes(e, negative) && yes(e, finite) {
        facts.set(zero, false); // 1/(p - 4) is never zero
    }
    if yes(b, real) && yes(e, integer) {
        facts.set(imaginary, false);
    }
    let unit_integer: bool = exp_rational.is_some_and(|r| r.is_int() && crate::numbers::abs(&numer(r)).is_one());
    if no(b, real) && yes(b, complex) && unit_integer {
        facts.update(&[(real, false), (extended_real, false)]); // 1/(pi + I)
    }
    if !facts.contains(real) && is_number(base) && is_number(exp) {
        let power: Basic = Basic::new(Head::Pow, vec![base.clone(), exp.clone()]);
        for &(name, known) in numeric_facts(&power).items() {
            facts.set_default(name, known);
        }
    }
    if yes(b, finite) && yes(e, integer) && yes(e, nonnegative) {
        facts.set(finite, true);
    }
    if yes(b, finite) && yes(e, positive) {
        facts.set(finite, true); // sqrt(log(n))
    }
    if yes(b, positive) && yes(b, finite) && yes(e, finite) {
        facts.set(finite, true); // p**I
    }
    if yes(b, finite) && no(b, zero) && yes(e, real) && yes(e, finite) {
        facts.set(finite, true); // 1/sqrt(p + I)
    }
    if let Some(r) = exp_rational {
        if yes(b, algebraic) && (!is_negative(&numer(r)) || no(b, zero)) {
            facts.set(algebraic, true);
        }
        let unit_numerator: bool = crate::numbers::abs(&numer(r)).is_one();
        if no(b, real) && yes(b, complex) && unit_numerator && denom(r) > Int::ONE {
            facts.update(&[(real, false), (extended_real, false)]); // a root of a non-real number is not real
        }
        if yes(b, transcendental) && !numer(r).is_zero() {
            facts.update(&[(transcendental, true), (algebraic, false)]);
        }
    }
    if yes(b, polar) {
        facts.set(polar, true);
    }
    if let (Some(rb), Some(re)) = (base.as_rational(), exp_rational) {
        // a non-integer power of a positive rational which is not a perfect
        // power is irrational (pow keeps the node when it is not)
        if *rb > Rat::ZERO && !re.is_int() && super::power::rational_power_is_kept(rb, re) {
            facts.update(&[(irrational, true), (real, true)]);
        }
    }
    facts
}

/// The facts of the node before their closure (`_eval_facts`).
fn eval_facts(e: &Basic) -> FactList {
    match e.head() {
        Head::Symbol(s) | Head::Dummy(s, _) => {
            let mut facts: FactList = FactList(s.given.clone());
            facts.set_default(commutative, true);
            facts
        }
        Head::Wild(w) => {
            let mut facts: FactList = FactList(w.symbol.given.clone());
            facts.set_default(commutative, true);
            facts
        }
        Head::Add => add_facts(e.args()),
        Head::Mul => mul_facts(e.args()),
        Head::Pow => pow_facts(&e.args()[0], &e.args()[1]),
        Head::Function(f) => {
            let (mut facts, pending) = function_facts(e, *f, true);
            if pending {
                numeric_part(e, &mut facts);
            }
            facts
        }
        Head::Undefined(u) => {
            // AppliedUndef._eval_facts: the given assumptions, commutative
            // from the arguments; then facts_of's rule of the functions
            let mut facts: FactList = FactList(u.assumptions.clone());
            let args: Vec<Option<bool>> = e
                .args()
                .iter()
                .map(|a| facts_of(a).get(&commutative).copied())
                .collect();
            if args.iter().all(|v| *v == Some(true)) {
                facts.set_default(commutative, true);
            } else if args.contains(&Some(false)) {
                facts.set_default(commutative, false);
            }
            if facts.get(commutative) == Some(true) && e.args().iter().any(|a| no(facts_of(a), commutative)) {
                facts.set(commutative, false);
            }
            facts
        }
        Head::Derivative | Head::Subs | Head::Order => {
            let mut facts: FactList = FactList::new();
            if let Some(v) = facts_of(&e.args()[0]).get(&commutative) {
                facts.set(commutative, *v);
            }
            facts
        }
        Head::Tuple | Head::Limit | Head::Dict | Head::Lambda => FactList::new(),
        Head::AlgebraicNumber => super::algebraic_number::facts(e),
        Head::Sum | Head::Product => crate::concrete::expr_with_limits::facts(e),
        Head::Integral => crate::integrals::integral::facts(e),
        Head::IndexedRoot => crate::polys::cad::indexedroot::indexed_root_facts(e),
        Head::TranscendentalRoot => crate::solvers::isolation::root_facts(e),
        Head::ComplexRootOf(_) => crate::polys::complexrootof::root_facts(e),
        // a boolean is not an expression: no facts
        Head::AccumBounds => super::accumbounds::bounds_facts(e),
        Head::Piecewise => crate::functions::elementary::piecewise::piecewise_facts(e),
        Head::ExprCondPair => FactList::new(),
        Head::Series(c) => {
            // SeriesBase._eval_facts; a sequence is not an expression
            let mut facts: FactList = FactList::new();
            if c.is_expr() {
                facts.set(commutative, true);
            }
            facts
        }
        Head::Hyper | Head::MeijerG | Head::FoxH => crate::functions::special::hyper::hyper_facts(e),
        _ if super::logic::is_boolean(e) || crate::sets::sets::is_set(e) => FactList::new(),
        _ => constant_facts(e),
    }
}

/// The facts of an applied function: its class's, then (as Python's
/// `facts_of`) not commutative with a noncommutative argument (the facts of
/// the arguments asked `numeric` or not), and whether the sign of a real
/// numerical value is to be found by evaluating it ([`numeric_part`]).
fn function_facts(e: &Basic, f: super::basic::Function, numeric: bool) -> (FactList, bool) {
    use crate::functions::elementary::exponential::{exp_facts, log_facts};
    let mut facts: FactList = match f {
        super::basic::Function::Exp => exp_facts(&e.args()[0]),
        super::basic::Function::Log => log_facts(&e.args()[0]),
        super::basic::Function::LambertW => crate::functions::elementary::exponential::lambertw_facts(e.args()),
        super::basic::Function::Sin
        | super::basic::Function::Cos
        | super::basic::Function::Tan
        | super::basic::Function::Cot
        | super::basic::Function::Sec
        | super::basic::Function::Csc => {
            crate::functions::elementary::trigonometric::trigonometric_facts(f, &e.args()[0])
        }
        super::basic::Function::Sinc => crate::functions::elementary::trigonometric::sinc_facts(&e.args()[0]),
        super::basic::Function::Sinh
        | super::basic::Function::Cosh
        | super::basic::Function::Tanh
        | super::basic::Function::Coth
        | super::basic::Function::Sech
        | super::basic::Function::Csch => crate::functions::elementary::hyperbolic::hyperbolic_facts(f, &e.args()[0]),
        f if crate::functions::elementary::inverse::is_inverse(f) => {
            crate::functions::elementary::inverse::inverse_facts(f, &e.args()[0])
        }
        g @ (super::basic::Function::Floor | super::basic::Function::Ceiling | super::basic::Function::Frac) => {
            crate::functions::elementary::integers::rounding_facts(g, &e.args()[0])
        }
        g @ (super::basic::Function::Factorial
        | super::basic::Function::Binomial
        | super::basic::Function::RisingFactorial
        | super::basic::Function::FallingFactorial
        | super::basic::Function::Subfactorial
        | super::basic::Function::Factorial2) => {
            crate::functions::combinatorial::factorials::combinatorial_facts(g, e.args())
        }
        g @ (super::basic::Function::Gamma
        | super::basic::Function::LogGamma
        | super::basic::Function::PolyGamma
        | super::basic::Function::DiGamma
        | super::basic::Function::TriGamma) => crate::functions::special::gamma_functions::gamma_facts(g, e.args()),
        g @ (super::basic::Function::Catalan
        | super::basic::Function::Fibonacci
        | super::basic::Function::Lucas
        | super::basic::Function::Harmonic
        | super::basic::Function::Bernoulli
        | super::basic::Function::Euler
        | super::basic::Function::Bell
        | super::basic::Function::Genocchi
        | super::basic::Function::Partition) => crate::functions::combinatorial::numbers::number_facts(g, e.args()),
        g @ (super::basic::Function::Totient
        | super::basic::Function::ReducedTotient
        | super::basic::Function::DivisorSigma
        | super::basic::Function::UDivisorSigma
        | super::basic::Function::PrimeNu
        | super::basic::Function::PrimeOmega
        | super::basic::Function::Mobius
        | super::basic::Function::PrimePi
        | super::basic::Function::LegendreSymbol
        | super::basic::Function::JacobiSymbol
        | super::basic::Function::KroneckerSymbol
        | super::basic::Function::Tribonacci
        | super::basic::Function::Motzkin
        | super::basic::Function::Andre) => {
            crate::functions::combinatorial::numbertheory::number_theoretic_facts(g, e.args())
        }
        g @ (super::basic::Function::Beta
        | super::basic::Function::BetaInc
        | super::basic::Function::BetaIncRegularized) => {
            crate::functions::special::beta_functions::beta_facts(g, e.args())
        }
        g @ (super::basic::Function::Erf
        | super::basic::Function::Erfc
        | super::basic::Function::Erfi
        | super::basic::Function::Erfinv
        | super::basic::Function::Erfcinv
        | super::basic::Function::Erf2
        | super::basic::Function::Erf2inv) => crate::functions::special::error_functions::error_facts(g, e.args()),
        g @ (super::basic::Function::Expint
        | super::basic::Function::Ei
        | super::basic::Function::Si
        | super::basic::Function::Ci
        | super::basic::Function::Shi
        | super::basic::Function::Chi
        | super::basic::Function::LogIntegral
        | super::basic::Function::OffsetLogIntegral
        | super::basic::Function::FresnelS
        | super::basic::Function::FresnelC) => crate::functions::special::error_functions::integral_facts(g, e.args()),
        g @ (super::basic::Function::LowerGamma
        | super::basic::Function::UpperGamma
        | super::basic::Function::MultiGamma) => {
            crate::functions::special::gamma_functions::incomplete_facts(g, e.args())
        }
        super::basic::Function::MathieuS
        | super::basic::Function::MathieuC
        | super::basic::Function::MathieuSPrime
        | super::basic::Function::MathieuCPrime => crate::functions::special::mathieu_functions::mathieu_facts(),
        g @ (super::basic::Function::EllipticK
        | super::basic::Function::EllipticF
        | super::basic::Function::EllipticE
        | super::basic::Function::EllipticPi) => {
            crate::functions::special::elliptic_integrals::elliptic_facts(g, e.args())
        }
        super::basic::Function::Legendre
        | super::basic::Function::ChebyshevT
        | super::basic::Function::ChebyshevU
        | super::basic::Function::Hermite
        | super::basic::Function::Laguerre
        | super::basic::Function::AssocLaguerre
        | super::basic::Function::Jacobi
        | super::basic::Function::Gegenbauer
        | super::basic::Function::AssocLegendre
        | super::basic::Function::HermiteProb => crate::functions::special::polynomials::orthogonal_facts(),
        super::basic::Function::AppellF1 => crate::functions::special::hyper::appellf1_facts(),
        // a DefinedFunction without facts of its own: commutative only
        super::basic::Function::QPochhammer | super::basic::Function::Coeff => {
            crate::functions::special::hyper::appellf1_facts()
        }
        g @ (super::basic::Function::BesselJ
        | super::basic::Function::BesselY
        | super::basic::Function::BesselI
        | super::basic::Function::BesselK
        | super::basic::Function::Hankel1
        | super::basic::Function::Hankel2
        | super::basic::Function::BesselIs
        | super::basic::Function::BesselKs
        | super::basic::Function::SphericalJ
        | super::basic::Function::SphericalY
        | super::basic::Function::SphericalHankel1
        | super::basic::Function::SphericalHankel2) => crate::functions::special::bessel::bessel_facts(g, e.args()),
        super::basic::Function::AiryAi
        | super::basic::Function::AiryBi
        | super::basic::Function::AiryAiPrime
        | super::basic::Function::AiryBiPrime => crate::functions::special::bessel::airy_facts(e.args()),
        super::basic::Function::MarcumQ => crate::functions::special::bessel::marcumq_facts(e.args()),
        g if crate::functions::special::hyperrep::is_hyperrep(g) => {
            crate::functions::special::hyperrep::hyperrep_facts()
        }
        super::basic::Function::Ynm | super::basic::Function::Znm => {
            crate::functions::special::spherical_harmonics::spherical_facts()
        }
        super::basic::Function::SingularityFunction => {
            crate::functions::special::singularity_functions::singularity_facts()
        }
        super::basic::Function::KroneckerDelta | super::basic::Function::LeviCivita => {
            crate::functions::special::tensor_functions::tensor_facts()
        }
        g if crate::functions::special::mb_common::is_mb_function(g) => {
            crate::functions::special::mb_common::mb_facts(g, e.args())
        }
        super::basic::Function::Mod => super::modulo::modulo_facts(e.args()),
        super::basic::Function::Rem => crate::functions::elementary::miscellaneous::rem_facts(),
        super::basic::Function::Transpose | super::basic::Function::Adjoint => {
            crate::functions::elementary::complexes::commutative_like(&e.args()[0])
        }
        // SymPy's helpers of the Gruntz algorithm: commutative only
        super::basic::Function::Erfs
        | super::basic::Function::Eis
        | super::basic::Function::LerchTail
        | super::basic::Function::UpperGammaTail
        | super::basic::Function::IncompleteGammaShifted
        | super::basic::Function::IncompleteGammaTail
        | super::basic::Function::StruveTail
        | super::basic::Function::ConfluentTail
        | super::basic::Function::AiryAis
        | super::basic::Function::AiryBis => crate::functions::special::polynomials::orthogonal_facts(),
        g @ (super::basic::Function::Zeta
        | super::basic::Function::DirichletEta
        | super::basic::Function::PolyLog
        | super::basic::Function::LerchPhi
        | super::basic::Function::RiemannXi
        | super::basic::Function::Stieltjes) => crate::functions::special::zeta_functions::zeta_facts(g, e.args()),
        g @ (super::basic::Function::DiracDelta | super::basic::Function::Heaviside) => {
            crate::functions::special::delta_functions::delta_facts(g, e.args())
        }
        g @ (super::basic::Function::Max | super::basic::Function::Min) => {
            crate::functions::elementary::miscellaneous::minmax_facts(g, e.args())
        }
        g @ (super::basic::Function::ExpPolar
        | super::basic::Function::PolarLift
        | super::basic::Function::PeriodicArgument
        | super::basic::Function::PrincipalBranch) => {
            crate::functions::elementary::polar::polar_facts(g, e.args()).unwrap_or_default()
        }
        g @ (super::basic::Function::Arg | super::basic::Function::Atan2) => {
            crate::functions::elementary::argument::argument_facts(g, e.args())
        }
        other => crate::functions::elementary::complexes::complexes_facts(other, &e.args()[0]),
    };
    if facts.get(commutative) == Some(true) && e.args().iter().any(|a| no(facts_of_numeric(a, numeric), commutative)) {
        facts.set(commutative, false);
    }
    // SymPy decides the sign of a numerical function value by evaluating
    // it (Expr._eval_is_extended_positive_negative): sin(1) > 0
    // (only the sign of a real value: SymPy leaves is_real of gamma(I) open)
    let pending: bool = ![positive, negative, zero].iter().any(|p| facts.contains(*p)) && is_number(e);
    (facts, pending)
}

/// The facts found by evaluating a numerical function, added to `facts`
/// where they say more (the sign of a real value).
fn numeric_part(e: &Basic, facts: &mut FactList) {
    let found: FactList = numeric_facts(e);
    if found.get(real) == Some(true) {
        for (name, known) in found.0.iter() {
            facts.set_default(*name, *known);
        }
    }
}

/// The closed facts of `e`, computed once and cached on the node.
pub fn facts_of(e: &Basic) -> &Facts {
    facts_of_numeric(e, true)
}

/// The closed facts of `e` (`facts_of(e, numeric)`).
///
/// Without `numeric` the sign of the value of a numerical function
/// (`elliptic_pi(2, 1/3)`) is not looked for: the facts are those of the
/// structure, kept apart (Python marks them with `NUMERIC_PENDING` in the
/// cache) until a call with `numeric` completes them. What does not depend
/// on the value asks so: whether the node commutes, which every product
/// asks of every factor (the bug: a substitution into a product evaluated
/// every elliptic integral in it at 160 bits, minutes for one of the third
/// kind next to its cut).
pub fn facts_of_numeric(e: &Basic, numeric: bool) -> &Facts {
    if let Some(cached) = e.known_facts() {
        return cached;
    }
    let Head::Function(f) = e.head() else {
        return e.cached_facts(|| closure(eval_facts(e).items()));
    };
    if let Some(structural) = e.known_pending_facts() {
        if !numeric {
            return structural;
        }
        return e.cached_facts(|| {
            let mut facts: FactList = FactList(structural.iter().map(|(p, v)| (*p, *v)).collect());
            numeric_part(e, &mut facts);
            closure(facts.items())
        });
    }
    let (facts, pending) = function_facts(e, *f, numeric);
    if pending && !numeric {
        return e.cached_pending_facts(|| closure(facts.items()));
    }
    e.cached_facts(|| {
        let mut facts: FactList = facts;
        if pending {
            numeric_part(e, &mut facts);
        }
        closure(facts.items())
    })
}

/// `True`, `False` or `None` for the predicate on `e` (whether the node
/// commutes does not depend on its value: the sign of the value of a
/// numerical function is not looked for then, as Python's `Expr._ask`).
pub fn ask_structural(e: &Basic, name: Predicate) -> Option<bool> {
    facts_of_numeric(e, name != commutative).get(&name).copied()
}

#[cfg(test)]
mod structural_tests {
    use super::*;
    use crate::core::Symbol;

    fn add(args: Vec<Basic>) -> Basic {
        Basic::new(Head::Add, args)
    }

    fn mul(args: Vec<Basic>) -> Basic {
        Basic::new(Head::Mul, args)
    }

    fn pow(b: Basic, e: Basic) -> Basic {
        Basic::new(Head::Pow, vec![b, e])
    }

    #[test]
    fn doctests() {
        let p = Symbol::new("p", &[(positive, true)]).0;
        let n = Symbol::new("n", &[(integer, true)]).0;
        let x = Symbol::new("x", &[]).0;
        let p1 = add(vec![Basic::one(), p.clone()]);
        assert_eq!(
            (ask_structural(&p1, positive), ask_structural(&p1, zero)),
            (Some(true), Some(false))
        );
        // n**2 + 1 > 0, 2*n even, n of unknown sign
        let n2 = add(vec![Basic::one(), pow(n.clone(), Basic::int(2))]);
        assert_eq!(ask_structural(&n2, positive), Some(true));
        assert_eq!(ask_structural(&mul(vec![Basic::int(2), n.clone()]), even), Some(true));
        assert_eq!(ask_structural(&n, positive), None);
        // is_number
        assert!(is_number(&add(vec![Basic::int(2), Basic::pi()])));
        assert!(is_number(&pow(Basic::int(2), Basic::half())));
        assert!(!is_number(&add(vec![Basic::one(), x.clone()])));
        // numeric facts: pi - 3 > 0, (-1 - I)**-2 is imaginary
        let pi3 = add(vec![Basic::int(-3), Basic::pi()]);
        assert_eq!(ask_structural(&pi3, positive), Some(true));
        let z = pow(
            add(vec![Basic::int(-1), mul(vec![Basic::int(-1), Basic::imaginary_unit()])]),
            Basic::int(-2),
        );
        let f = numeric_facts(&z);
        assert_eq!(
            (f.get(real), f.get(zero), f.get(imaginary)),
            (Some(false), Some(false), Some(true))
        );
        // sqrt(2) is irrational, sqrt(4) is not decided by the node
        assert_eq!(
            ask_structural(&pow(Basic::int(2), Basic::half()), irrational),
            Some(true)
        );
        assert_eq!(ask_structural(&pow(Basic::int(4), Basic::half()), irrational), None);
        // sqrt(x) of a plain symbol is not known to be non-negative, sqrt(2) is
        assert_eq!(ask_structural(&pow(x.clone(), Basic::half()), extended_negative), None);
        assert_eq!(
            ask_structural(&pow(Basic::int(2), Basic::half()), extended_negative),
            Some(false)
        );
        // n*(n + 1) is even
        let consecutive = mul(vec![n.clone(), add(vec![Basic::one(), n.clone()])]);
        assert_eq!(ask_structural(&consecutive, even), Some(true));
        // I*p is imaginary, x has nothing
        assert_eq!(
            ask_structural(&mul(vec![Basic::imaginary_unit(), p.clone()]), imaginary),
            Some(true)
        );
        assert_eq!(ask_structural(&x, real), None);
        assert_eq!(ask_structural(&Basic::oo(), extended_positive), Some(true));
        assert_eq!(ask_structural(&Basic::int(7), prime), Some(true));
        assert_eq!(ask_structural(&Basic::int(-3), odd), Some(true));
    }

    #[test]
    fn commutativity_does_not_evaluate() {
        // (the bug of a12f2911: a product asks every factor whether it commutes, and the question filled all the
        // facts of a numerical function, its sign found by evaluating it at 53 and 160 bits)
        let node = Basic::new(Head::Function(super::super::basic::Function::Sin), vec![Basic::one()]);
        assert_eq!(ask_structural(&node, commutative), Some(true));
        assert!(node.known_facts().is_none() && node.known_pending_facts().is_some());
        // the sign is found when it is asked, and the facts are complete then
        assert_eq!(ask_structural(&node, positive), Some(true));
        assert!(node.known_facts().is_some());
        assert_eq!(ask_structural(&node, commutative), Some(true));
        // a symbolic argument has nothing pending
        let symbolic = Basic::new(
            Head::Function(super::super::basic::Function::Sin),
            vec![Symbol::new("x", &[]).0],
        );
        assert_eq!(ask_structural(&symbolic, commutative), Some(true));
        assert!(symbolic.known_facts().is_some() && symbolic.known_pending_facts().is_none());
    }

    #[test]
    fn open_intervals() {
        use crate::core::symbol::BoundedDummy;
        use crate::numbers::rat;
        let d = BoundedDummy::new("d", &rat(1, 1), &rat(2, 1)).unwrap().0;
        assert_eq!(open_interval(&d), Some((rat(1, 1), rat(2, 1))));
        let one_minus = add(vec![Basic::one(), mul(vec![Basic::int(-1), d.clone()])]);
        assert_eq!(open_interval(&one_minus), Some((rat(-1, 1), rat(0, 1))));
        assert_eq!(ask_structural(&one_minus, negative), Some(true));
        assert_eq!(ask_structural(&one_minus, integer), Some(false));
        assert_eq!(open_interval(&Symbol::new("x", &[]).0), None);
        assert!(BoundedDummy::new("d", &rat(1, 1), &rat(1, 1)).is_err());
    }
}

/// The given facts which `expr` does not satisfy, with their values on
/// `expr` (`failing_assumptions`).
pub fn failing_assumptions(expr: &Basic, assume: &[(Predicate, Option<bool>)]) -> Vec<(Predicate, Option<bool>)> {
    let facts = facts_of(expr);
    let mut failing: Vec<(Predicate, Option<bool>)> = Vec::new();
    for (p, value) in assume {
        let actual: Option<bool> = facts.get(p).copied();
        if actual != *value {
            failing.push((*p, actual));
        }
    }
    failing
}

/// Whether `expr` satisfies the given facts: `Some(true)`, `Some(false)`
/// when one fails, `None` when one is unknown (`check_assumptions`).
pub fn check_assumptions(expr: &Basic, assume: &[(Predicate, Option<bool>)]) -> Option<bool> {
    let failing = failing_assumptions(expr, assume);
    if failing.is_empty() {
        return Some(true);
    }
    if failing.iter().any(|(_, v)| v.is_some()) {
        return Some(false);
    }
    None
}

/// [`check_assumptions`] against the known facts of `against`.
pub fn check_against(expr: &Basic, against: &Basic) -> Option<bool> {
    let assume: Vec<(Predicate, Option<bool>)> = facts_of(against).iter().map(|(p, v)| (*p, Some(*v))).collect();
    check_assumptions(expr, &assume)
}

/// The facts of `expr` which are known, or the values of the predicates in
/// `check` (`assumptions`).
pub fn assumptions(expr: &Basic, check: Option<&[Predicate]>) -> Vec<(Predicate, Option<bool>)> {
    let facts = facts_of(expr);
    match check {
        Some(names) => names.iter().map(|p| (*p, facts.get(p).copied())).collect(),
        None => facts.iter().map(|(p, v)| (*p, Some(*v))).collect(),
    }
}

/// The facts with the same known value on all `exprs`, among those in
/// `check` when given (`common_assumptions`).
pub fn common_assumptions(exprs: &[Basic], check: Option<&[Predicate]>) -> Vec<(Predicate, bool)> {
    let Some((first, others)) = exprs.split_first() else {
        return Vec::new();
    };
    check
        .unwrap_or(&PREDICATES)
        .iter()
        .filter_map(|p| {
            let value: bool = *facts_of(first).get(p)?;
            others
                .iter()
                .all(|e| facts_of(e).get(p) == Some(&value))
                .then_some((*p, value))
        })
        .collect()
}
