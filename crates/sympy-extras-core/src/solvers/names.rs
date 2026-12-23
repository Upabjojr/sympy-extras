//! Port of `sympy_extras/solvers/_names.py`: the names of the constants,
//! parameters and functions which a solution introduces, kept apart from the
//! names of the caller.
//!
//! A solver which writes the constants of its solution as `C1, C2, ...` must
//! not meet a symbol of the equation named `C1`: `y' = y**3 + C1*x**(-3/2)`
//! was given the relation `Integral(...) = C1 + C1**(2/3)*log(x)`, where one
//! symbol is the parameter and the constant. The solvers rename such symbols
//! ([`Aside`]), solve, name the constants of the solution with the names
//! which are free and put the symbols of the caller back.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::basic::{Basic, Head};
use crate::core::symbol::{Symbol, SymbolData};
use crate::error::{PolyError, PolyResult};

/// The data of a symbol or a dummy.
fn data_of(s: &Basic) -> Option<&SymbolData> {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => Some(d),
        _ => None,
    }
}

/// The name of a symbol (a dummy's without the underscore of its printed
/// form), `""` for another node.
pub fn name_of(s: &Basic) -> &str {
    data_of(s).map_or("", |d| d.name.as_str())
}

/// Whether `name` is one of `C0, C1, ...`, the names of the constants of the
/// solutions (`is_constant_name`).
pub fn is_constant_name(name: &str) -> bool {
    name.strip_prefix('C')
        .is_some_and(|index| !index.is_empty() && index.chars().all(|c| c.is_ascii_digit()))
}

/// The free symbols of `e` named `C0, C1, ...`, sorted by their names.
pub fn constants_in(e: &Basic) -> Vec<Basic> {
    let mut constants: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .filter(|s| is_constant_name(name_of(s)))
        .collect();
    constants.sort_by_key(|s| name_of(s).to_string());
    constants
}

/// The names of the free symbols and of the undefined functions (`names_in`).
pub fn names_in(expressions: &[Basic]) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = BTreeSet::new();
    for e in expressions {
        names.extend(e.free_symbols().iter().filter_map(data_of).map(|d| d.name.clone()));
        for node in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Undefined(_)))) {
            if let Head::Undefined(function) = node.head() {
                names.insert(function.name.clone());
            }
        }
    }
    names
}

/// `base`, or the first of `base1, base2, ...` not in `taken` (`free_name`).
pub fn free_name(base: &str, taken: &BTreeSet<String>) -> String {
    let mut name: String = base.to_string();
    let mut k: usize = 0;
    while taken.contains(&name) {
        k += 1;
        name = format!("{}{}", base, k);
    }
    name
}

/// The symbols of `expressions` whose names a solution uses -- those of its
/// constants `C0, C1, ...` and the names `others` of its parameters --
/// renamed while an equation is solved (`Aside`).
pub struct Aside {
    taken: BTreeSet<String>,
    others: Vec<String>,
    start: usize,
    renamed: HashMap<Basic, Basic>,
}

impl Aside {
    /// `Aside(expressions, others, start)`: `start` is the index of the first
    /// constant of the solutions.
    pub fn new(expressions: &[Basic], others: &[&str], start: usize) -> Aside {
        let mut aside: Aside = Aside {
            taken: names_in(expressions),
            others: others.iter().map(|s| s.to_string()).collect(),
            start,
            renamed: HashMap::new(),
        };
        let mut clashing: Vec<Basic> = aside.reserved_in(expressions);
        clashing.sort_by_key(|s| name_of(s).to_string());
        let mut names: BTreeSet<String> = aside.taken.clone();
        for s in clashing {
            let name: String = free_name(&format!("k_{}", name_of(&s)), &names);
            names.insert(name.clone());
            let new: Basic = Symbol::new(&name, data_of(&s).map_or(&[], |d| d.given.as_slice())).0;
            aside.renamed.insert(s, new);
        }
        aside
    }

    /// (`_reserved`)
    fn reserved(&self, s: &Basic) -> bool {
        match s.head() {
            Head::Symbol(d) => is_constant_name(&d.name) || self.others.contains(&d.name),
            _ => false,
        }
    }

    /// The free symbols of the expressions whose names are reserved.
    fn reserved_in(&self, expressions: &[Basic]) -> Vec<Basic> {
        let mut found: BTreeSet<Basic> = BTreeSet::new();
        for e in expressions {
            found.extend(e.free_symbols().into_iter().filter(|s| self.reserved(s)));
        }
        found.into_iter().collect()
    }

    /// Whether a symbol had to be renamed (`clashing`).
    pub fn clashing(&self) -> bool {
        !self.renamed.is_empty()
    }

    /// `e` with the symbols renamed (`out`).
    pub fn out(&self, e: &Basic) -> PolyResult<Basic> {
        same_type(e, crate::core::function::xreplace_evaluated(e, &self.renamed)?)
    }

    /// The solutions with the symbols of the caller, the constants and the
    /// parameters of the solutions under names which are free (`back`).
    pub fn back(&self, solutions: &[Basic]) -> PolyResult<Vec<Basic>> {
        let found: Vec<Basic> = self.reserved_in(solutions);
        let mut rule: HashMap<Basic, Basic> = self
            .renamed
            .iter()
            .map(|(old, new)| (new.clone(), old.clone()))
            .collect();
        let (mut constants, parameters): (Vec<Basic>, Vec<Basic>) =
            found.into_iter().partition(|s| is_constant_name(name_of(s)));
        // by the number after the C
        constants.sort_by_key(|s| {
            let digits: String = name_of(s)[1..].trim_start_matches('0').to_string();
            (digits.len(), digits)
        });
        let mut index: usize = self.start;
        for c in constants {
            while self.taken.contains(&format!("C{}", index)) {
                index += 1;
            }
            rule.insert(c, Symbol::new(&format!("C{}", index), &[]).0);
            index += 1;
        }
        for s in parameters {
            let new: Basic = Symbol::new(&free_name(name_of(&s), &self.taken), &[]).0;
            rule.insert(s, new);
        }
        solutions
            .iter()
            .map(|e| same_type(e, crate::core::function::xreplace_evaluated(e, &rule)?))
            .collect()
    }

    /// The one solution of a solver (`None`: none) put back (`solve`).
    pub fn solve(&self, solution: Option<Basic>) -> PolyResult<Option<Basic>> {
        match solution {
            None => Ok(None),
            Some(found) => Ok(self.back(&[found])?.into_iter().next()),
        }
    }
}

fn same_type(e: &Basic, replaced: Basic) -> PolyResult<Basic> {
    if replaced.class_name() == e.class_name() {
        return Ok(replaced);
    }
    Err(PolyError::Type(format!(
        "{} is no {} after the renaming",
        replaced,
        e.class_name()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        Symbol::new(name, &[]).0
    }

    #[test]
    fn names_of_constants() {
        assert!(is_constant_name("C1") && is_constant_name("C10"));
        assert!(!is_constant_name("C") && !is_constant_name("Cd") && !is_constant_name("c1"));
    }

    #[test]
    fn free_names() {
        let taken: BTreeSet<String> = ["z", "z1"].iter().map(|s| s.to_string()).collect();
        assert_eq!(free_name("z", &taken), "z2");
        assert_eq!(free_name("y", &taken), "y");
    }

    #[test]
    fn symbols_put_aside_and_back() {
        let (a, x) = (symbol("C1"), symbol("x"));
        let e: Basic = crate::core::mul::mul(&[a.clone(), x]).unwrap();
        let aside: Aside = Aside::new(std::slice::from_ref(&e), &[], 1);
        assert!(aside.clashing());
        let out: Basic = aside.out(&e).unwrap();
        assert_eq!(out.to_string(), "k_C1*x");
        let solution: Basic = crate::core::add::add(&[out, a]).unwrap();
        assert_eq!(aside.back(&[solution]).unwrap()[0].to_string(), "C1*x + C2");
    }
}
