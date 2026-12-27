//! Port of `sympy_extras/simplify/multisection.py`: generalised hypergeometric
//! functions as multisections of simpler series: `pFq` whose parameters come in
//! complete sets `x, x + 1/k, ..., x + (k - 1)/k`.
//!
//! By Gauss's multiplication formula (DLMF 5.5.6) a rising factorial of `k*n`
//! splits into `k` rising factorials of `n`,
//!
//! `(alpha)_(k*n) = k**(k*n) * prod((alpha + j)/k)_n, j = 0..k-1)`,
//!
//! so when the upper parameters and the lower ones together with the `1` of
//! `n!` (`(1)_n`) are unions of such sets (after a parameter `c` is added to
//! both sides, which changes nothing: `(c)_n/(c)_n`), the term of `hyper(ap, bq,
//! z)` is `T(k*n)` for the term `T(m) = prod((alpha)_m)/prod((beta)_m)*w**m` of a
//! function of lower order, with `w = k**(G_b - G_a)*z**(1/k)` (`G_a`, `G_b` the
//! numbers of sets above and below). Keeping the terms of `F(w) = sum(T(m))`
//! whose index is a multiple of `k` is the multisection
//!
//! `hyper(ap, bq, z) = 1/k * sum(F(omega**j*w), j = 0..k-1)`, `omega =
//! exp(2*I*pi/k)`,
//!
//! which does not depend on the branch of `z**(1/k)` (another branch permutes
//! the terms). `F = hyper(alphas + [1], betas, w)` is expanded by `hyperexpand`;
//! the sum is the expansion when every term is closed. Examples are `0F2(; 1/3,
//! 2/3; z)`, a sum of three exponentials of `3*z**(1/3)`, and
//! `3F2(a, a + 1/3, a + 2/3; 1/3, 2/3; z)`, the mean of `(1 - omega**j*z**(1/3))**(-3*a)` (Prudnikov,
//! Brychkov and Marichev's reductions 7.2.3.1 and 7.2.3.2, Luke's
//! 'decomposition' of a series with periodic coefficients).
//!
//! References
//! ==========
//!
//! - [DLMF] NIST Digital Library of Mathematical Functions, 5.5.6,
//!   <https://dlmf.nist.gov/5.5>.
//! - [PBM3] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, Integrals and
//!   series, volume 3: more special functions, Gordon and Breach, 1990, section
//!   7.2.3.

use std::collections::HashMap;

use crate::core::add::add;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::is_true;
use crate::core::function::{expand_default, xreplace_evaluated};
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::integrals::expression::ex;
use crate::numbers::{numer, rat};

use super::hyperexpand::{hyperexpand, HyperFunction, Rewrite};

const KS: [i64; 6] = [2, 3, 4, 5, 6, 8];
const MAX_EXTRAS: usize = 4;

/// `hyper(ap, bq, z) = 1/k*sum(F(omega**j*scale*z**(1/k)))` for the function `F`
/// (module documentation).
#[derive(Debug, Clone)]
pub struct Multisection {
    pub k: i64,
    pub scale: Basic,
    pub function: HyperFunction,
}

/// The value of an integer node.
pub(super) fn integer_of(e: &Basic) -> Option<i64> {
    e.as_rational()
        .filter(|v| v.is_int())
        .and_then(|v| i64::try_from(&numer(v)).ok())
}

/// `k*(x - y)` when it is an integer (`_offset`).
fn offset(x: &Basic, y: &Basic, k: i64) -> PolyResult<Option<i64>> {
    Ok(integer_of(&expand_default(&(ex(k) * (ex(x) - y)).get()?)?))
}

/// The sets `{(alpha + j)/k}` covering `values` with the fewest parameters
/// added: their `alpha` and the added parameters. The values fall into chains
/// whose members are `x0 + m/k`; in each, a set starting at the lowest uncovered
/// `m` is the best choice (it covers every element the sets containing that one
/// can) (`_cover`).
fn cover(values: &[Basic], k: i64) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    let mut chains: Vec<(Basic, Vec<i64>)> = Vec::new();
    'values: for v in values {
        for (base, offsets) in chains.iter_mut() {
            if let Some(m) = offset(v, base, k)? {
                offsets.push(m);
                continue 'values;
            }
        }
        chains.push((v.clone(), vec![0]));
    }
    let mut alphas: Vec<Basic> = Vec::new();
    let mut extras: Vec<Basic> = Vec::new();
    for (base, offsets) in chains {
        let mut remaining: Vec<i64> = offsets;
        remaining.sort_unstable();
        while let Some(&start) = remaining.first() {
            for j in 0..k {
                match remaining.iter().position(|m| *m == start + j) {
                    Some(i) => {
                        remaining.remove(i);
                    }
                    None => extras.push(expand_default(
                        &(ex(&base) + Basic::from_rational(rat(start + j, k))).get()?,
                    )?),
                }
            }
            alphas.push(expand_default(&(ex(k) * &base + start).get()?)?);
        }
    }
    Ok((alphas, extras))
}

/// The union of two multisets (the larger count of each element): the
/// parameters added to both sides serve both (`_union`).
fn union(first: &[Basic], second: &[Basic]) -> Vec<Basic> {
    let mut out: Vec<Basic> = first.to_vec();
    let mut rest: Vec<Basic> = first.to_vec();
    for c in second {
        match rest.iter().position(|r| r == c) {
            Some(i) => {
                rest.remove(i);
            }
            None => out.push(c.clone()),
        }
    }
    out
}

/// A parameter which may not be added: `(c)_n` vanishes (`_bad_extra`).
pub(super) fn vanishing(c: &Basic) -> bool {
    is_true(c, Predicate::integer) && is_true(c, Predicate::nonpositive)
}

/// The multisection of `func` (module documentation) with the smallest `k` that
/// has one, `None` when there is none (or only by adding more than four
/// parameters, or a parameter which is a nonpositive integer).
pub fn multisection(func: &HyperFunction) -> PolyResult<Option<Multisection>> {
    let upper: Vec<Basic> = func.ap.clone();
    let mut lower: Vec<Basic> = func.bq.clone();
    lower.push(Basic::one());
    let with = |list: &[Basic], added: &[Basic]| -> Vec<Basic> { list.iter().chain(added).cloned().collect() };
    for k in KS {
        let mut added: Vec<Basic> = Vec::new();
        let mut found: Option<(Vec<Basic>, Vec<Basic>)> = None;
        for _ in 0..=MAX_EXTRAS {
            let top = cover(&with(&upper, &added), k)?;
            let bottom = cover(&with(&lower, &added), k)?;
            let more: Vec<Basic> = union(&top.1, &bottom.1);
            if more.is_empty() {
                found = Some((top.0, bottom.0));
                break;
            }
            added.extend(more);
            if added.len() > MAX_EXTRAS || added.iter().any(vanishing) {
                break;
            }
        }
        let Some((mut alphas, betas)) = found else { continue };
        if alphas.len() + betas.len() >= upper.len() + lower.len() {
            // (nothing gained: the parameters were not in sets of k)
            continue;
        }
        if betas.iter().any(vanishing) {
            continue;
        }
        let scale: Basic = ex(k).pow(betas.len() as i64 - alphas.len() as i64).get()?;
        alphas.push(Basic::one());
        return Ok(Some(Multisection {
            k,
            scale,
            function: HyperFunction::new(&alphas, &betas)?,
        }));
    }
    Ok(None)
}

pub(super) fn has_hyper(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Hyper))
}

/// `hyper(func.ap, func.bq, z)` as the mean of the expansions of the function of
/// its multisection (module documentation), `None` when there is no
/// multisection or a term is not expanded.
pub fn multisection_expansion(func: &HyperFunction, z: &Basic) -> PolyResult<Option<Basic>> {
    let Some(m) = multisection(func)? else {
        return Ok(None);
    };
    let x: Basic = Dummy::new("x", &[]).0;
    let closed: Basic = hyperexpand(&m.function.call(&x)?, false, Rewrite::Default, None)?;
    if has_hyper(&closed) {
        return Ok(None);
    }
    let w: Basic = (ex(&m.scale) * ex(z).pow(Basic::from_rational(rat(1, m.k)))).get()?;
    let mut terms: Vec<Basic> = Vec::new();
    for j in 0..m.k {
        let rotated: Basic = if j == 0 {
            w.clone()
        } else {
            let angle: Basic =
                (ex(2) * Basic::imaginary_unit() * Basic::pi() * Basic::from_rational(rat(j, m.k))).get()?;
            (ex(crate::functions::elementary::exponential::exp(&angle)) * &w).get()?
        };
        terms.push(xreplace_evaluated(&closed, &HashMap::from([(x.clone(), rotated)]))?);
    }
    (ex(add(&terms)) / m.k).get().map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(p: i64, d: i64) -> Basic {
        Basic::from_rational(rat(p, d))
    }

    /// The examples of the docstrings.
    #[test]
    fn complete_sets_of_parameters() {
        let function = |ap: &[Basic], bq: &[Basic]| HyperFunction::new(ap, bq).unwrap();
        let m: Multisection = multisection(&function(&[], &[q(1, 3), q(2, 3)])).unwrap().unwrap();
        let one: Basic = Basic::one();
        assert_eq!((m.k, m.scale.to_string().as_str()), (3, "3"));
        assert_eq!(m.function, function(std::slice::from_ref(&one), std::slice::from_ref(&one)));
        let a: Basic = crate::core::symbol::Symbol::new("a", &[]).0;
        let shifted = |p: i64| (ex(&a) + q(p, 3)).get().unwrap();
        let m: Multisection = multisection(&function(&[a.clone(), shifted(1), shifted(2)], &[q(1, 3), q(2, 3)]))
            .unwrap()
            .unwrap();
        assert_eq!((m.k, m.scale == one), (3, true));
        assert_eq!(
            m.function,
            function(&[(ex(3) * &a).get().unwrap(), one.clone()], &[one])
        );
        assert!(multisection(&function(&[q(1, 2)], &[q(2, 3)])).unwrap().is_none());
    }

    #[test]
    fn a_mean_of_exponentials() {
        let z: Basic = crate::core::symbol::Symbol::new("z", &[]).0;
        let cosh: HyperFunction = HyperFunction::new(&[], &[q(1, 2)]).unwrap();
        assert_eq!(
            multisection_expansion(&cosh, &z).unwrap().unwrap().to_string(),
            "exp(2*sqrt(z))/2 + exp(-2*sqrt(z))/2"
        );
    }
}
