//! Port of `sympy_extras/core/containers.py`: the immutable mapping
//! [`Head::Dict`], whose arguments are its pairs as `Tuple` nodes in the
//! order of insertion (`Tuple` itself is [`Head::Tuple`], a plain node).

use super::basic::{Basic, Head};
use crate::error::{PolyError, PolyResult};

/// `Dict(*pairs)`: a later value of a key replaces the earlier one, in the
/// place of the key.
pub fn dict_node(pairs: &[(Basic, Basic)]) -> Basic {
    let mut places: std::collections::HashMap<Basic, usize> = std::collections::HashMap::new();
    let mut kept: Vec<(Basic, Basic)> = Vec::new();
    for (k, v) in pairs {
        match places.get(k) {
            Some(i) => kept[*i].1 = v.clone(),
            None => {
                places.insert(k.clone(), kept.len());
                kept.push((k.clone(), v.clone()));
            }
        }
    }
    let args: Vec<Basic> = kept
        .into_iter()
        .map(|(k, v)| Basic::new(Head::Tuple, vec![k, v]))
        .collect();
    Basic::new(Head::Dict, args)
}

/// The mapping of the arguments of a `Dict` (`Dict._rebuild`).
pub fn rebuild_dict(args: &[Basic]) -> PolyResult<Basic> {
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for a in args {
        if !(matches!(a.head(), Head::Tuple) && a.args().len() == 2) {
            return Err(PolyError::Type(format!("a pair is expected, got {}", a)));
        }
        pairs.push((a.args()[0].clone(), a.args()[1].clone()));
    }
    Ok(dict_node(&pairs))
}

/// The pairs of a `Dict` (`items`).
pub fn items(d: &Basic) -> Vec<(Basic, Basic)> {
    d.args()
        .iter()
        .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
        .collect()
}

/// The value of `key` (`get`).
pub fn get(d: &Basic, key: &Basic) -> Option<Basic> {
    d.args()
        .iter()
        .find(|pair| pair.args()[0] == *key)
        .map(|pair| pair.args()[1].clone())
}

/// `{k: v, ...}` (`Dict._sympystr`).
pub fn print(d: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let inside: Vec<String> = d
        .args()
        .iter()
        .map(|pair| format!("{}: {}", doprint(&pair.args()[0]), doprint(&pair.args()[1])))
        .collect();
    format!("{{{}}}", inside.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Symbol;

    #[test]
    fn docstring_examples() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let d: Basic = dict_node(&[(x.clone(), Basic::int(1)), (y.clone(), Basic::int(2))]);
        assert_eq!(d.to_string(), "{x: 1, y: 2}");
        assert_eq!(get(&d, &x), Some(Basic::int(1)));
        assert_eq!(get(&d, &Basic::int(3)), None);
        let merged: Basic = crate::core::subs::subs(&d, &x, &y).unwrap();
        assert_eq!(merged.to_string(), "{y: 2}");
        assert!(rebuild_dict(std::slice::from_ref(&x)).is_err());
    }
}
