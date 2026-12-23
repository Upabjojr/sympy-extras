//! Port of `sympy_extras.core.multidimensional`: a function applied
//! elementwise to the lists given in chosen argument positions. The Python
//! decorator `vectorize` is a call of [`apply`] here.

use crate::error::PolyResult;

/// An argument, or a result: a value or a list (nested) of them
/// (`Vectorized`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vectorized<T> {
    Value(T),
    List(Vec<Vectorized<T>>),
}

/// `vectorize(*argnums)(f)(*args)`: `f` at each element of a list given in
/// one of the positions `argnums`, of all the arguments when there is none
/// (nested lists are mapped recursively, several vectorised arguments give a
/// nested result). `f` gets the lists of the other positions as they are.
pub fn vectorize<T: Clone, R>(
    argnums: &[usize],
    f: &dyn Fn(&[Vectorized<T>]) -> PolyResult<R>,
    args: &[Vectorized<T>],
) -> PolyResult<Vectorized<R>> {
    let positions: Vec<usize> = if argnums.is_empty() {
        (0..args.len()).collect()
    } else {
        argnums.to_vec()
    };
    apply(&positions, f, args, 0)
}

fn apply<T: Clone, R>(
    positions: &[usize],
    f: &dyn Fn(&[Vectorized<T>]) -> PolyResult<R>,
    args: &[Vectorized<T>],
    position: usize,
) -> PolyResult<Vectorized<R>> {
    crate::timeout::check()?;
    for (k, i) in positions.iter().enumerate().skip(position) {
        if let Some(Vectorized::List(values)) = args.get(*i) {
            let mut results: Vec<Vectorized<R>> = Vec::with_capacity(values.len());
            for v in values {
                let mut new_args: Vec<Vectorized<T>> = args.to_vec();
                new_args[*i] = v.clone();
                results.push(apply(positions, f, &new_args, k)?);
            }
            return Ok(Vectorized::List(results));
        }
    }
    Ok(Vectorized::Value(f(args)?))
}

#[cfg(test)]
mod tests {
    use super::{vectorize, Vectorized};
    use crate::error::PolyResult;

    fn list(values: &[i64]) -> Vectorized<i64> {
        Vectorized::List(values.iter().map(|v| Vectorized::Value(*v)).collect())
    }

    fn sum(args: &[Vectorized<i64>]) -> PolyResult<i64> {
        Ok(args
            .iter()
            .map(|a| match a {
                Vectorized::Value(v) => *v,
                Vectorized::List(l) => 100 * l.len() as i64,
            })
            .sum())
    }

    #[test]
    fn nested_results() {
        let args = [list(&[1, 2]), list(&[10, 20])];
        let both = vectorize(&[0, 1], &sum, &args);
        assert_eq!(both, Ok(Vectorized::List(vec![list(&[11, 21]), list(&[12, 22])])));
        assert_eq!(vectorize(&[], &sum, &args), both);
        assert_eq!(vectorize(&[1], &sum, &args), Ok(list(&[210, 220])));
        assert_eq!(vectorize(&[0], &sum, &[Vectorized::Value(4)]), Ok(Vectorized::Value(4)));
    }
}
