//! Port of `sympy_extras/solvers/radical_equations.py`: equations with
//! radicals of the unknown, a tower of radicals, its elimination, and the
//! values of the radicals at a root.
//!
//! An equation `f = 0` in which the unknown `x` occurs in rational powers of
//! rational functions of `x`, of the parameters and of other such powers
//! (radicals of several bases, nested radicals: `sqrt(x) + sqrt(x + a) = 1`,
//! `sqrt(x + sqrt(x)) = 2`) is written with one variable per radical
//! ([`radical_tower`]): `t_i**q_i = b_i = n_i/d_i`, with `n_i`, `d_i`
//! polynomials in `x`, the parameters and the inner variables `t_0, ...,
//! t_(i-1)`, and `f = F(x, t)/D(x, t)` with `F` and `D` polynomials.
//!
//! The radicals are eliminated from the outermost inwards ([`eliminate`]). At
//! each step the polynomial `F_i`, reduced by `t_i**q_i = n_i/d_i` (times a
//! power of `d_i`) to a degree `m < q_i` in `t_i`, and `T_i = d_i*t_i**q_i -
//! n_i` give their resultant `F_(i-1)`, free of `t_i`, and their first
//! subresultant `S_1 = s_1*t_i + s_0`, which lies in the ideal of `F_i` and
//! `T_i` (\[1\], \[2\]): where the resultant vanishes and neither `d_i` nor
//! `s_1` does, `F_i` and `T_i` have exactly one common root, `t_i =
//! -s_0/s_1`. The last resultant `R(x)` vanishes at every solution. At a root
//! `v` of `R` where no `d_i`, no `s_1` and not `D` vanish, the system `F = 0,
//! t_i**q_i = b_i` has exactly one solution `(t_0, ..., t_(K-1))`, found
//! inwards out ([`radical_values`]), and `v` solves `f = 0` exactly when each
//! `t_i` is the principal root: `t_i = 0` or `-pi/q_i < arg(t_i) <= pi/q_i`.
//! This is an exact condition on the parameters, with no value of them tried:
//! [`super::solvers::solve_equation`] makes it the condition of the root.
//!
//! A step whose reduced polynomial is free of `t_i` leaves `t_i` any of its
//! values: the principal one does, and `t_i` is the principal root at the back
//! substitution.
//!
//! The algorithm is original (the classical isolation of the radicals and
//! raising to powers, as resultants, with the values of the radicals kept).
//!
//! References
//!
//! 1. J. von zur Gathen, J. Gerhard, Modern Computer Algebra, third edition,
//!    Cambridge University Press, 2013, chapter 6 (resultants and
//!    subresultants, the gcd from the subresultants).
//! 2. S. Basu, R. Pollack, M.-F. Roy, Algorithms in Real Algebraic Geometry,
//!    second edition, Springer, 2006, chapter 4 (subresultants and their
//!    specialisation).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};

use crate::core::basic::Basic;
use crate::core::expr::{is_integer_class, polynomial_like, PolynomialKind};
use crate::core::function::{expand_default, xreplace_evaluated};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, lcm, numer, Int};

type R = PolyResult<Basic>;

/// The most radicals of a tower (`MAX_RADICALS`).
pub const MAX_RADICALS: usize = 4;
/// The largest product of the indices of the radicals of a tower
/// (`MAX_BRANCHES`).
pub const MAX_BRANCHES: i64 = 24;

/// The largest size of the determinants of the subresultants (a reduced
/// polynomial of degree `m` and an index `q` give `m + q - 2`) (`_MAX_SIZE`).
const MAX_SIZE: i64 = 6;

/// `f = F(x, t)/D(x, t)` with `t_i**q_i = n_i/d_i`, the `n_i` and `d_i`
/// polynomials in `x`, the parameters and `t_0, ..., t_(i-1)`: `variables`
/// `t_i`, `indices` `q_i`, `numerators` `n_i`, `denominators` `d_i`,
/// `polynomial` `F`, `denominator` `D` (`RadicalTower`).
#[derive(Debug, Clone)]
pub struct RadicalTower {
    pub x: Basic,
    pub variables: Vec<Basic>,
    pub indices: Vec<i64>,
    pub numerators: Vec<Basic>,
    pub denominators: Vec<Basic>,
    pub polynomial: Basic,
    pub denominator: Basic,
}

/// The subresultant `s_1*t + s_0` of a step as `(s_1, s_0)`, `None` for a step
/// which leaves the radical free (its principal value) (`Step`).
pub type Step = Option<(Basic, Basic)>;

/// The eliminant `R(x)` of a tower and, for each radical, the subresultant
/// which gives its value (`Elimination`).
#[derive(Debug, Clone)]
pub struct Elimination {
    pub tower: RadicalTower,
    pub eliminant: Basic,
    pub steps: Vec<Step>,
}

/// The values of the radicals of a tower at a root `v` of its eliminant
/// (`values`), the values of their bases (`bases`), whether each is the
/// principal root of a step which leaves it free (`principal`), and the
/// expressions which must not vanish for the values to be the only solution of
/// the system at `v` (`subresultants`, the `s_1` of the steps) and for `v` to
/// be no pole (`poles`, the `d_i` and `D`) (`RadicalValues`).
#[derive(Debug, Clone)]
pub struct RadicalValues {
    pub values: Vec<Basic>,
    pub bases: Vec<Basic>,
    pub principal: Vec<bool>,
    pub subresultants: Vec<Basic>,
    pub poles: Vec<Basic>,
}

/// A polynomial in one variable: the coefficients which are not zero by
/// degree.
type Coefficients = BTreeMap<i64, Basic>;

fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}

fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}

fn neg(e: &Basic) -> R {
    crate::core::mul::mul(&[Basic::negative_one(), e.clone()])
}

fn pow(b: &Basic, n: i64) -> R {
    crate::core::power::pow(b, &Basic::int(n))
}

/// The value, `None` for `TypeError`, `ValueError` and `ZeroDivisionError`.
fn caught<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Type(_) | PolyError::Value(_) | PolyError::ZeroDivision(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether `node` is a power with an exponent which is a fraction (not an
/// integer) of a base in which a watched symbol occurs (`_is_radical`).
fn is_radical(node: &Basic, watched: &[Basic]) -> bool {
    node.is_pow() && node.args()[1].is_rational_class() && !is_integer_class(&node.args()[1]) && {
        let free = node.args()[0].free_symbols();
        watched.iter().any(|s| free.contains(s))
    }
}

/// The radicals of `e` ([`is_radical`]) with no radical in their base, in the
/// order of a preorder traversal (`_innermost_radicals`).
fn innermost_radicals(e: &Basic, watched: &[Basic]) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        if is_radical(&node, watched)
            && !found.contains(&node)
            && !node.args()[0].preorder().iter().any(|inner| is_radical(inner, watched))
        {
            found.push(node);
        }
    }
    found
}

/// The expanded numerator and denominator of `e` over a common denominator
/// (`_fraction`).
fn fraction(e: &Basic) -> PolyResult<(Basic, Basic)> {
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(e, false, true)?)?;
    Ok((expand_default(&numerator)?, expand_default(&denominator)?))
}

/// The tower of the radicals of `f` in `x` ([`RadicalTower`]), innermost first;
/// `None` when `x` occurs otherwise than in polynomials and radicals, when
/// there is no radical, when one base is under two radicals of different
/// depths, or beyond [`MAX_RADICALS`] radicals and [`MAX_BRANCHES`] branches
/// (`radical_tower`).
pub fn radical_tower(f: &Basic, x: &Basic) -> PolyResult<Option<RadicalTower>> {
    let mut variables: Vec<Basic> = Vec::new();
    let mut indices: Vec<i64> = Vec::new();
    let mut bases: Vec<Basic> = Vec::new();
    let mut watched: Vec<Basic> = vec![x.clone()];
    let mut current: Basic = f.clone();
    loop {
        let nodes: Vec<Basic> = innermost_radicals(&current, &watched);
        if nodes.is_empty() {
            break;
        }
        let mut level: Vec<Basic> = Vec::new();
        let mut level_indices: Vec<i64> = Vec::new();
        for node in &nodes {
            let base: &Basic = &node.args()[0];
            if bases.contains(base) {
                return Ok(None);
            }
            // (an index beyond the integers of the machine has too many branches)
            let index: Option<i64> = node.args()[1]
                .as_rational()
                .and_then(|e| i64::try_from(&denom(e)).ok())
                .filter(|q| *q <= MAX_BRANCHES);
            let Some(q) = index else { return Ok(None) };
            match level.iter().position(|b| b == base) {
                Some(i) => {
                    // (at most the product of two indices within the bound)
                    let common: Option<i64> = i64::try_from(&lcm(&Int::from(level_indices[i]), &Int::from(q))).ok();
                    let Some(common) = common.filter(|common| *common <= MAX_BRANCHES) else {
                        return Ok(None);
                    };
                    level_indices[i] = common;
                }
                None => {
                    level.push(base.clone());
                    level_indices.push(q);
                }
            }
        }
        let first: usize = variables.len();
        for (base, q) in level.iter().zip(&level_indices) {
            let t: Basic = Dummy::new(&format!("t{}", variables.len()), &[]).0;
            variables.push(t.clone());
            indices.push(*q);
            bases.push(base.clone());
            watched.push(t);
        }
        let branches: i64 = indices.iter().fold(1, |product: i64, q| product.saturating_mul(*q));
        if variables.len() > MAX_RADICALS || branches > MAX_BRANCHES {
            return Ok(None);
        }
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for node in &nodes {
            let Some(position) = level.iter().position(|b| *b == node.args()[0]) else {
                return Ok(None);
            };
            let i: usize = first + position;
            let k: Basic = mul(&[node.args()[1].clone(), Basic::int(indices[i])])?;
            if !is_integer_class(&k) {
                return Ok(None);
            }
            rule.insert(node.clone(), crate::core::power::pow(&variables[i], &k)?);
        }
        current = current.xreplace(&rule);
    }
    if variables.is_empty() {
        return Ok(None);
    }
    let mut generators: Vec<Basic> = vec![x.clone()];
    generators.extend(variables.iter().cloned());
    let written = || -> PolyResult<((Basic, Basic), Vec<(Basic, Basic)>)> {
        Ok((
            fraction(&current)?,
            bases.iter().map(fraction).collect::<PolyResult<Vec<_>>>()?,
        ))
    };
    let Some(((polynomial, denominator), parts)) = caught(written())? else {
        return Ok(None);
    };
    let polynomials = [&polynomial, &denominator]
        .into_iter()
        .chain(parts.iter().flat_map(|(n, d)| [n, d]));
    for e in polynomials {
        if polynomial_like(e, &generators, PolynomialKind::Polynomial) != Some(true) {
            return Ok(None);
        }
    }
    if !variables.iter().any(|t| polynomial.has(t)) {
        return Ok(None);
    }
    let (numerators, denominators): (Vec<Basic>, Vec<Basic>) = parts.into_iter().unzip();
    Ok(Some(RadicalTower {
        x: x.clone(),
        variables,
        indices,
        numerators,
        denominators,
        polynomial,
        denominator,
    }))
}

/// The expanded sums of the gathered terms, the zero ones left out.
fn summed(gathered: BTreeMap<i64, Vec<Basic>>) -> PolyResult<Coefficients> {
    let mut result: Coefficients = BTreeMap::new();
    for (degree, terms) in gathered {
        let coefficient: Basic = expand_default(&add(&terms)?)?;
        if coefficient != Basic::zero() {
            result.insert(degree, coefficient);
        }
    }
    Ok(result)
}

/// The coefficients of a polynomial in `t` by degree (the zero ones left out),
/// `None` when `e` is not one (`_coefficients`).
fn coefficients(e: &Basic, t: &Basic) -> PolyResult<Option<Coefficients>> {
    let mut gathered: BTreeMap<i64, Vec<Basic>> = BTreeMap::new();
    let ex: Basic = expand_default(e)?;
    let terms: Vec<Basic> = if ex.is_add() { ex.args().to_vec() } else { vec![ex] };
    for term in &terms {
        let (c, k) = super::solvers::as_coeff_exponent(term, t)?;
        if c.has(t) || !is_integer_class(&k) {
            return Ok(None);
        }
        let degree: Option<i64> = k.as_rational().and_then(|v| i64::try_from(&numer(v)).ok());
        let Some(degree) = degree.filter(|degree| *degree >= 0) else {
            return Ok(None);
        };
        gathered.entry(degree).or_default().push(c);
    }
    summed(gathered).map(Some)
}

/// The coefficients of `d**k*F` reduced by `t**q = n/d` to a degree below `q`
/// in `t` (`k` the least power which keeps it a polynomial) (`_reduced`).
fn reduced(polynomial: &Basic, t: &Basic, q: i64, n: &Basic, d: &Basic) -> PolyResult<Option<Coefficients>> {
    let Some(cs) = coefficients(polynomial, t)? else {
        return Ok(None);
    };
    let top: i64 = cs.keys().map(|j| j / q).max().unwrap_or(0);
    let mut gathered: BTreeMap<i64, Vec<Basic>> = BTreeMap::new();
    for (j, c) in &cs {
        let term: Basic = mul(&[c.clone(), pow(n, j / q)?, pow(d, top - j / q)?])?;
        gathered.entry(j % q).or_default().push(term);
    }
    summed(gathered).map(Some)
}

/// The determinant of a small square matrix, by cofactors (`_determinant`).
fn determinant(rows: &[Vec<Basic>]) -> R {
    if rows.len() == 1 {
        return Ok(rows[0][0].clone());
    }
    let mut total: Vec<Basic> = Vec::new();
    for (j, entry) in rows[0].iter().enumerate() {
        if *entry == Basic::zero() {
            continue;
        }
        let minor: Vec<Vec<Basic>> = rows[1..]
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(i, _)| *i != j)
                    .map(|(_, e)| e.clone())
                    .collect()
            })
            .collect();
        let sign: Basic = Basic::int(if j % 2 == 0 { 1 } else { -1 });
        total.push(mul(&[sign, entry.clone(), determinant(&minor)?])?);
    }
    expand_default(&add(&total)?)
}

/// The coefficients `(s_1, s_0)` of the first subresultant of `f` of degree
/// `m` and `g` of degree `n` (`2 <= m < n`), by its determinantal formula: the
/// rows of `t**(n - 2)*f, ..., f, t**(m - 2)*g, ..., g` on the columns of
/// `t**(m + n - 2), ..., t**2` and of `t**k`, for `k = 1, 0`
/// (`_first_subresultant`).
fn first_subresultant(f: &Coefficients, g: &Coefficients, m: i64, n: i64) -> PolyResult<Step> {
    let top: i64 = m + n - 2;
    if top > MAX_SIZE {
        return Ok(None);
    }
    let row = |p: &Coefficients, shift: i64, columns: &[i64]| -> Vec<Basic> {
        columns
            .iter()
            .map(|c| p.get(&(c - shift)).cloned().unwrap_or_else(Basic::zero))
            .collect()
    };
    let minor = |k: i64| -> R {
        let columns: Vec<i64> = (2..=top).rev().chain([k]).collect();
        let rows: Vec<Vec<Basic>> = (0..=n - 2)
            .rev()
            .map(|shift| row(f, shift, &columns))
            .chain((0..=m - 2).rev().map(|shift| row(g, shift, &columns)))
            .collect();
        determinant(&rows)
    };
    Ok(Some((minor(1)?, minor(0)?)))
}

/// The value, `None` for the errors of the polynomials (`BasePolynomialError`),
/// `NotImplementedError`, `ValueError` and `TypeError`.
fn caught_polynomial<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::Type(_) | PolyError::Value(_)) => Ok(None),
        Err(error) if crate::polys::rootoftools::is_failure(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The elimination of the radicals of a tower from the outermost inwards (see
/// the module): `None` when a step leaves nothing (the polynomial is zero
/// modulo the definition of a radical, so that every branch solves it), when a
/// resultant or a subresultant is not computed (coefficients of no domain of
/// the native resultant, determinants beyond [`MAX_SIZE`]), and when the
/// eliminant is zero (`eliminate`).
pub fn eliminate(tower: &RadicalTower) -> PolyResult<Option<Elimination>> {
    let mut current: Basic = tower.polynomial.clone();
    let mut steps: Vec<Step> = vec![None; tower.variables.len()];
    for k in (0..tower.variables.len()).rev() {
        let (t, q) = (&tower.variables[k], tower.indices[k]);
        let (n, d) = (&tower.numerators[k], &tower.denominators[k]);
        let Some(cs) = reduced(&current, t, q, n, d)? else {
            return Ok(None);
        };
        let Some(m) = cs.keys().next_back().copied() else {
            return Ok(None);
        };
        if m == 0 {
            current = cs[&0].clone();
            continue;
        }
        if m == 1 {
            let (c1, c0) = (cs[&1].clone(), cs.get(&0).cloned().unwrap_or_else(Basic::zero));
            current = expand_default(&add(&[
                mul(&[d.clone(), pow(&neg(&c0)?, q)?])?,
                mul(&[Basic::negative_one(), n.clone(), pow(&c1, q)?])?,
            ])?)?;
            steps[k] = Some((c1, c0));
        } else {
            let binomial: Coefficients = BTreeMap::from([(q, d.clone()), (0, neg(n)?)]);
            let Some(sub) = first_subresultant(&cs, &binomial, m, q)? else {
                return Ok(None);
            };
            steps[k] = Some(sub);
            let terms: Vec<Basic> = cs
                .iter()
                .map(|(j, c)| mul(&[c.clone(), pow(t, *j)?]))
                .collect::<PolyResult<_>>()?;
            let polynomial: Basic = add(&terms)?;
            let defining: Basic = add(&[mul(&[d.clone(), pow(t, q)?])?, neg(n)?])?;
            let found = caught_polynomial(crate::timeout::attempt_within(
                crate::settings::settings().timeout,
                || crate::polys::polytools::resultant_expr(&polynomial, &defining, std::slice::from_ref(t)),
            ))?;
            let Some(Some(found)) = found else { return Ok(None) };
            current = expand_default(&found)?;
        }
        if current == Basic::zero() {
            return Ok(None);
        }
    }
    Ok(Some(Elimination {
        tower: tower.clone(),
        eliminant: current,
        steps,
    }))
}

/// `e` cancelled, or itself when it is not within the time limit (`_tidied`).
fn tidied(e: &Basic) -> R {
    let found = caught(crate::timeout::attempt_within(
        crate::settings::settings().timeout,
        || crate::polys::polytools::cancel(e, &[]),
    ))?;
    Ok(found.flatten().unwrap_or_else(|| e.clone()))
}

/// The values of the radicals at a root `v` of the eliminant, inwards out:
/// `-s_0/s_1` of each step at `v` and the values found before, the principal
/// root for a step which leaves the radical free (`principal`); `None` when a
/// substitution fails (`radical_values`).
pub fn radical_values(elimination: &Elimination, v: &Basic) -> PolyResult<Option<RadicalValues>> {
    caught(values_at(elimination, v))
}

fn values_at(elimination: &Elimination, v: &Basic) -> PolyResult<RadicalValues> {
    let tower: &RadicalTower = &elimination.tower;
    let mut rule: HashMap<Basic, Basic> = HashMap::from([(tower.x.clone(), v.clone())]);
    let mut found = RadicalValues {
        values: Vec::new(),
        bases: Vec::new(),
        principal: Vec::new(),
        subresultants: Vec::new(),
        poles: Vec::new(),
    };
    for (k, step) in elimination.steps.iter().enumerate() {
        let n: Basic = xreplace_evaluated(&tower.numerators[k], &rule)?;
        let d: Basic = xreplace_evaluated(&tower.denominators[k], &rule)?;
        found.poles.push(d.clone());
        let base: Basic = tidied(&mul(&[n, pow(&d, -1)?])?)?;
        found.bases.push(base.clone());
        let value: Basic = match step {
            None => {
                found.principal.push(true);
                crate::core::power::pow(&base, &Basic::rational(Int::ONE, Int::from(tower.indices[k]))?)?
            }
            Some((s1, s0)) => {
                let s1: Basic = tidied(&xreplace_evaluated(s1, &rule)?)?;
                let s0: Basic = xreplace_evaluated(s0, &rule)?;
                found.subresultants.push(s1.clone());
                found.principal.push(false);
                tidied(&mul(&[Basic::negative_one(), s0, pow(&s1, -1)?])?)?
            }
        };
        found.values.push(value.clone());
        rule.insert(tower.variables[k].clone(), value);
    }
    found.poles.push(xreplace_evaluated(&tower.denominator, &rule)?);
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    fn sqrt(e: &Basic) -> Basic {
        crate::core::power::pow(e, &Basic::half()).unwrap()
    }

    #[test]
    fn a_nested_radical_is_a_tower_of_two() {
        let (x, a) = (symbol("x"), symbol("a"));
        let f: Basic = add(&[sqrt(&add(&[x.clone(), sqrt(&x)]).unwrap()), neg(&a).unwrap()]).unwrap();
        let tower: RadicalTower = radical_tower(&f, &x).unwrap().unwrap();
        let (t0, t1) = (&tower.variables[0], &tower.variables[1]);
        assert_eq!(tower.indices, vec![2, 2]);
        assert_eq!(
            tower.numerators,
            vec![x.clone(), add(&[x.clone(), t0.clone()]).unwrap()]
        );
        assert_eq!(tower.polynomial, add(&[t1.clone(), neg(&a).unwrap()]).unwrap());
    }

    #[test]
    fn two_square_roots_are_eliminated() {
        // sqrt(x) + sqrt(x + a) = 1: a**2 - 2*a - 4*x + 1, and sqrt(x) = (1 - a)/2, sqrt(x + a) = (a + 1)/2
        let (x, a) = (symbol("x"), symbol("a"));
        let sum: Basic = add(&[x.clone(), a.clone()]).unwrap();
        let f: Basic = add(&[sqrt(&x), sqrt(&sum), Basic::negative_one()]).unwrap();
        let tower: RadicalTower = radical_tower(&f, &x).unwrap().unwrap();
        let elimination: Elimination = eliminate(&tower).unwrap().unwrap();
        let wanted: Basic = add(&[
            pow(&a, 2).unwrap(),
            mul(&[Basic::int(-2), a.clone()]).unwrap(),
            mul(&[Basic::int(-4), x.clone()]).unwrap(),
            Basic::one(),
        ])
        .unwrap();
        assert_eq!(elimination.eliminant.to_string(), wanted.to_string());
        let difference: Basic = add(&[a.clone(), Basic::negative_one()]).unwrap();
        let quarter: Basic = Basic::rational(Int::ONE, Int::from(4)).unwrap();
        let root: Basic = mul(&[quarter, pow(&difference, 2).unwrap()]).unwrap();
        let found: RadicalValues = radical_values(&elimination, &root).unwrap().unwrap();
        let written: Vec<String> = found.values.iter().map(|v| v.to_string()).collect();
        assert_eq!(written, vec!["1/2 - a/2", "a/2 + 1/2"]);
    }
}
