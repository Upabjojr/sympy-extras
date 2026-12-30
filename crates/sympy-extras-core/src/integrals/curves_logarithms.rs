//! The logarithmic part of an integral on a general curve written per root
//! of the residues: Trager's form `sum_{T(alpha) = 0} alpha log v(alpha)`
//! instead of a sum over a basis of the span of the residues, ported from
//! `sympy_extras.integrals.curves_logarithms`.
//!
//! [`super::curves::integrate_on_curve`] finds the logarithmic part of `omega
//! = h dz` as `sum_j beta_j/(n_j m_j) log u_j`, `beta_j` a basis over the
//! rationals of the span `V` of the residues, `u_j` functions over the
//! splitting field `K` of the residues. That basis is not stable under the
//! Galois group, so the functions `u_j` have their coefficients in `K` (a
//! field of degree up to 24) and the answer, written as the mean over the
//! conjugates of a generator of `K`, repeats every logarithm `[K : Q]` times.
//! This module writes the same integral in the form of the
//! Lazard-Rioboo-Trager algorithm and of Trager's thesis, chapter 6,
//!
//! `sum_i sum_{T_i(alpha) = 0} alpha/(n_i m_i) log v_i(alpha)`,
//!
//! `T_i` irreducible over the rationals and `v_i(t)` a function of the curve
//! whose coefficients are polynomials in `t` with rational coefficients: one
//! function per class of conjugate residues, over the field `Q(alpha_i)` of
//! one root.
//!
//! **The decomposition.** The residue divisor `Res = sum_P rho_P P` is
//! equivariant: `rho_{sigma P} = sigma(rho_P)` for every automorphism `sigma`
//! of the algebraic numbers. The distinct residues fall into whole orbits,
//! the roots of irreducible polynomials `T`; orbits are chosen (by increasing
//! degree) until their roots `g_1, ..., g_N` span `V`. Let `pi: Q^N -> V`, `e_k
//! -> g_k`, and `P` the orthogonal projection of `Q^N` onto the orthogonal
//! complement of `ker pi` (the relations between the roots). The Galois group
//! permutes the `e_k`, an orthogonal map, and keeps `ker pi`: so `P` commutes
//! with it (Maschke's argument), and `s = P o pi^-1`, a section of `pi`, is
//! equivariant. With `lambda_k(v)` the `k`-th coordinate of `s(v)`,
//!
//! `Res = sum_P rho_P P = sum_k g_k Delta_k`, `Delta_k = sum_P
//! lambda_k(rho_P) P`,
//!
//! each `Delta_k` has degree zero (`lambda_k` is linear and the residues add
//! up to zero), `Delta_{sigma k} = sigma(Delta_k)`, and `Delta_k` is defined
//! over `Q(g_k)`. Every `Delta_k` is a rational combination of the divisors
//! `delta_j` of the basis `beta_j` (`Delta_k = sum_j lambda_k(beta_j)
//! delta_j`), so when the integral is elementary (every `delta_j` torsion,
//! `n_j delta_j` principal) the multiple `M Delta_k` is principal for `M` the
//! common denominator of the `lambda_k(beta_j)/n_j`: the function `v_k` of
//! divisor `n m_k Delta_k` (`m_k` the common denominator of its coefficients,
//! `n` the least divisor of `M` which works) is found by the linear algebra of
//! [`super::curves::function_with_divisor`] over `K`, made unique by a leading
//! coefficient one, and then its coefficients lie in `Q(g_k)`: they are
//! written as polynomials in `g_k`.
//!
//! **The check.** The sum `sum_i Tr_{Q(alpha_i)/Q}(alpha_i/(n_i m_i)
//! v_i'/v_i)` is computed exactly by the traces of
//! [`super::curves::mean_over_conjugates`] and compared with the reduced
//! integrand `h`; any difference (which the argument above excludes) and any
//! step which fails leaves the integral in its former form.
//!
//! **The form of each class** ([`orbit_expression`]): a rational residue
//! gives the logarithms of the factors of `v`; the roots of a polynomial which
//! [`written_explicitly`] writes explicitly give one logarithm per root,
//! written with the closed forms of the roots (one root of each pair
//! `+-alpha` with twice the coefficient when `v(-t) v(t)` is a constant), the
//! conjugate pairs in real form ([`real_logarithm`]) when every radical is
//! real and positive at some real point; the others a `RootSum(T, Lambda(t,
//! t*log(v(t))/(n*m)))`. The coefficients of `v` are made the shortest by a
//! constant factor (a constant of integration), and the logarithms of the
//! classes with opposite coefficients are put together
//! ([`combined_logarithms`]). The search takes at most half of the time left
//! by an enclosing time limit, and the writing half of what is left then; the
//! former form is kept otherwise.

// References: M. Bronstein, Symbolic Integration I, 2nd ed., Springer, 2005, sections 2.5 and 2.6;
// Symbolic integration tutorial, ISSAC 1998, section 2; B. M. Trager, Integration of algebraic
// functions, PhD thesis, MIT, 1984, chapters 5 and 6; J.-P. Serre, Linear representations of finite
// groups, Springer, 1977, section 1.3 (an invariant complement by an invariant scalar product).

// the matrix loops index as the Python ones do
#![allow(clippy::needless_range_loop)]
#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::curves::{
    combination, function_with_divisor, int, mean_over_conjugates, name_of, normal_basis, number_expr, orders_needed,
    places_of, poly_expr, rank, rational_coordinates, CurveIntegral, FactorKey, Fraction, KPoly, LogTerm, Place,
    Reduced, Transformed,
};
use super::logsums::{
    expression_sum, normal_radicals, real_logarithm, root_field, rootsum_choice, written_explicitly, RealRadical,
    RealRadicals,
};
use crate::core::add::add;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, terms_of};
use crate::core::function::expand_default;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::printing::could_extract_minus_sign;
use crate::core::symbol::Dummy;
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::elementary::exponential::log;
use crate::ntheory::factor_::factorint;
use crate::numbers::{gcd, lcm, Int, Rat};
use crate::numeric::reliable_complex;
use crate::polys::domains::{AlgebraicField, Domain, FracElement, FractionField, PolynomialRing, QQ};
use crate::polys::functionfields::{Element, FunctionField};
use crate::polys::polyroots::roots_list;
use crate::polys::puiseux::{in_subfield, minimal_polynomial_of, rationals, Embedding, Number};
use crate::timeout::{attempt_within, remaining_time};

type Field = FunctionField<AlgebraicField>;
type FieldElement = Element<AlgebraicField>;

/// The logarithms of the residues which are the roots of the monic
/// irreducible `polynomial` `T`: `sum_{T(r) = 0} scale r log v(r)`, `v =
/// numerator/denominator` a function of the curve in `z` over `field` `=
/// Q[t]/(T)` (the rationals when `T` is linear, `root` its root).
/// `antisymmetric`: `T` is even and `v(-t) v(t)` is a constant, so that the
/// logarithms of `r` and `-r` are opposite up to a constant
/// (`OrbitLogarithm`).
#[derive(Debug, Clone)]
pub struct OrbitLogarithm {
    pub polynomial: Vec<Rat>,
    pub field: AlgebraicField,
    pub root: Option<Rat>,
    pub scale: Rat,
    pub numerator: FieldElement,
    pub denominator: KPoly,
    pub antisymmetric: bool,
}

/// `Ok(None)` for a `ValueError`.
fn unless_value<T>(result: PolyResult<T>) -> PolyResult<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(other) => Err(other),
    }
}

fn denominator_of(q: &Rat) -> Int {
    Int::from(q.denominator().clone())
}

/// The integer `q` as a machine integer.
fn small(q: &Rat) -> PolyResult<i64> {
    i64::try_from(q.numerator()).map_err(|_| value_error("a large divisor".to_string()))
}

// ---------------------------------------------------------------------
// The equivariant decomposition of the residue divisor

/// The generators `g_k` (whole orbits of residues, elements of `K`) and the
/// projection `P` orthogonal to their relations: the coordinate `lambda_k(v)`
/// of the equivariant section `s(v) = P a`, `a` any coordinates of `v` in the
/// generators (`_Split`).
struct Split {
    k: AlgebraicField,
    vectors: Vec<Vec<Rat>>,
    projection: Vec<Vec<Rat>>,
    sections: RefCell<HashMap<Number, Option<Vec<Rat>>>>,
}

fn dot(u: &[Rat], v: &[Rat]) -> Rat {
    u.iter()
        .zip(v)
        .filter(|(a, b)| !a.is_zero() && !b.is_zero())
        .fold(Rat::ZERO, |total, (a, b)| total + a * b)
}

fn identity(n: usize) -> Vec<Vec<Rat>> {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { Rat::ONE } else { Rat::ZERO }).collect())
        .collect()
}

impl Split {
    fn new(generators: &[Number], k: &AlgebraicField) -> PolyResult<Split> {
        let vectors: Vec<Vec<Rat>> = generators.iter().map(|g| rational_coordinates(g, k)).collect();
        let n: usize = generators.len();
        // the relations: a with sum_k a_k g_k = 0
        let rows: Vec<Vec<Rat>> = (0..k.degree)
            .map(|i| (0..n).map(|j| vectors[j][i].clone()).collect())
            .collect();
        let relations: Vec<Vec<Rat>> = if n > 0 { QQ.nullspace(&rows, n)? } else { Vec::new() };
        let mut projection: Vec<Vec<Rat>> = identity(n);
        if !relations.is_empty() {
            // P = I - B (B^T B)^(-1) B^T, the rows of B^T the relations
            let gram: Vec<Vec<Rat>> = relations
                .iter()
                .map(|u| relations.iter().map(|v| dot(u, v)).collect())
                .collect();
            let inverse: Vec<Vec<Rat>> = inverse_of(&gram);
            // C = (B^T B)^(-1) B^T
            let columns: Vec<Vec<Rat>> = (0..n)
                .map(|j| relations.iter().map(|relation| relation[j].clone()).collect())
                .collect();
            for (j, column) in columns.iter().enumerate() {
                let c: Vec<Rat> = inverse.iter().map(|row| dot(row, column)).collect();
                for i in 0..n {
                    let entry: Rat = &projection[i][j] - dot(&columns[i], &c);
                    projection[i][j] = entry;
                }
            }
        }
        Ok(Split {
            k: k.clone(),
            vectors,
            projection,
            sections: RefCell::new(HashMap::new()),
        })
    }

    /// `s(v)`, `None` when `v` is not in the span of the generators
    /// (`section`).
    fn section(&self, value: &Number) -> Option<Vec<Rat>> {
        if let Some(known) = self.sections.borrow().get(value) {
            return known.clone();
        }
        let result: Option<Vec<Rat>> = self.computed_section(value);
        self.sections.borrow_mut().insert(value.clone(), result.clone());
        result
    }

    fn computed_section(&self, value: &Number) -> Option<Vec<Rat>> {
        let n: usize = self.vectors.len();
        let target: Vec<Rat> = rational_coordinates(value, &self.k);
        let mut equations: Vec<BTreeMap<usize, Rat>> = Vec::new();
        for i in 0..self.k.degree {
            let mut row: BTreeMap<usize, Rat> = (0..n)
                .filter(|j| !self.vectors[*j][i].is_zero())
                .map(|j| (j, self.vectors[j][i].clone()))
                .collect();
            if !target[i].is_zero() {
                row.insert(n, target[i].clone());
            }
            if !row.is_empty() {
                equations.push(row);
            }
        }
        let mut a: Vec<Rat> = vec![Rat::ZERO; n];
        for row in QQ.sparse_echelon(&equations) {
            let pivot: usize = *row.keys().next().expect("a nonzero row");
            if pivot == n {
                return None;
            }
            a[pivot] = row.get(&n).cloned().unwrap_or(Rat::ZERO);
        }
        Some(self.projection.iter().map(|line| dot(line, &a)).collect())
    }

    /// `lambda_k(v)` (`coefficient`).
    fn coefficient(&self, k: usize, value: &Number) -> Option<Rat> {
        if value.is_empty() {
            return Some(Rat::ZERO);
        }
        self.section(value).map(|s| s[k].clone())
    }

    /// `lambda_k` of every value, `None` when one is not in the span.
    fn coefficients(&self, k: usize, values: &[Number]) -> Option<Vec<Rat>> {
        values.iter().map(|value| self.coefficient(k, value)).collect()
    }
}

/// The inverse of the invertible square matrix `a` (Gauss-Jordan)
/// (`_inverse`).
fn inverse_of(a: &[Vec<Rat>]) -> Vec<Vec<Rat>> {
    let n: usize = a.len();
    let mut m: Vec<Vec<Rat>> = a
        .iter()
        .zip(identity(n))
        .map(|(row, unit)| row.iter().cloned().chain(unit).collect())
        .collect();
    for c in 0..n {
        let p: usize = (c..n).find(|r| !m[*r][c].is_zero()).expect("an invertible matrix");
        m.swap(c, p);
        let pivot: Rat = m[c][c].clone();
        for entry in m[c].iter_mut() {
            *entry = &*entry / &pivot;
        }
        let line: Vec<Rat> = m[c].clone();
        for r in 0..n {
            if r != c && !m[r][c].is_zero() {
                let factor: Rat = m[r][c].clone();
                for (entry, b) in m[r].iter_mut().zip(&line) {
                    *entry = &*entry - &factor * b;
                }
            }
        }
    }
    m.into_iter().map(|row| row[n..].to_vec()).collect()
}

/// The generators and, for each orbit kept, its minimal polynomial and the
/// position of its first root among the generators.
type Orbits = (Vec<Number>, Vec<(Vec<Rat>, usize)>);

fn absolute(q: &Rat) -> Rat {
    if *q < Rat::ZERO {
        -q.clone()
    } else {
        q.clone()
    }
}

/// The generators (whole orbits of distinct nonzero residues, by increasing
/// degree of their minimal polynomials, each orbit kept when it is not in the
/// span of those before) and, for each orbit kept, its minimal polynomial and
/// the position of its first root among the generators; `None` when an orbit
/// is not complete (the residues at the places are not closed under
/// conjugation) (`_orbits`).
fn orbits(residues: &[Number], k: &AlgebraicField) -> Option<Orbits> {
    let mut groups: BTreeMap<Vec<Rat>, Vec<Number>> = BTreeMap::new();
    let mut seen: BTreeSet<Number> = BTreeSet::new();
    for value in residues {
        if value.is_empty() || !seen.insert(value.clone()) {
            continue;
        }
        groups
            .entry(minimal_polynomial_of(value, k))
            .or_default()
            .push(value.clone());
    }
    if groups
        .iter()
        .any(|(polynomial, members)| members.len() + 1 != polynomial.len())
    {
        return None;
    }
    let mut order: Vec<(Vec<Rat>, Vec<Number>)> = groups.into_iter().collect();
    order.sort_by_cached_key(|(p, _)| (p.len(), p.iter().map(absolute).collect::<Vec<Rat>>(), p.clone()));
    let mut generators: Vec<Number> = Vec::new();
    let mut vectors: Vec<Vec<Rat>> = Vec::new();
    let mut chosen: Vec<(Vec<Rat>, usize)> = Vec::new();
    let mut known: usize = 0;
    for (polynomial, members) in order {
        let mut candidate: Vec<Vec<Rat>> = vectors.clone();
        candidate.push(rational_coordinates(&members[0], k));
        if rank(&candidate) > known {
            chosen.push((polynomial, generators.len()));
            for value in members {
                vectors.push(rational_coordinates(&value, k));
                generators.push(value);
            }
            known = rank(&vectors);
        }
    }
    Some((generators, chosen))
}

/// The divisors of `m` in increasing order (`_divisors_of`).
fn divisors_of(m: &Int) -> Vec<Int> {
    let mut divisors: Vec<Int> = vec![Int::ONE];
    for (prime, exponent) in factorint(m, None) {
        divisors = divisors
            .iter()
            .flat_map(|d| (0..=exponent).map(|e| d * prime.pow(e as usize)).collect::<Vec<Int>>())
            .collect();
    }
    divisors.sort();
    divisors
}

/// The places and their residues, `None` for a `ValueError`.
fn places_and_residues(
    t: &Transformed,
    basis: &[FieldElement],
    reduced: &Reduced,
    k: &AlgebraicField,
    precision: &HashMap<FactorKey, i64>,
) -> PolyResult<Option<(Vec<Place>, Vec<Number>)>> {
    unless_value((|| {
        let places: Vec<Place> = places_of(t, basis, reduced, k, precision)?;
        let residues: Vec<Number> = places.iter().map(Place::residue_in).collect::<PolyResult<_>>()?;
        Ok((places, residues))
    })())
}

/// The logarithmic part of the reduced integrand per class of conjugate
/// residues (see the module documentation), from the complete logarithmic
/// part `logs` over the splitting field `k` of the residues found by
/// [`super::curves::integrate_on_curve`], or `None` when a step fails or the
/// exact check does not hold (`per_root_logarithms`).
pub fn per_root_logarithms(
    t: &Transformed,
    reduced: &Reduced,
    logs: &[LogTerm],
    k: &AlgebraicField,
) -> PolyResult<Option<Vec<OrbitLogarithm>>> {
    let e: &Field = &t.field;
    let (basis, orders) = normal_basis(e)?;
    let mut precision: HashMap<FactorKey, i64> = HashMap::new();
    let Some((mut places, mut residues)) = places_and_residues(t, &basis, reduced, k, &precision)? else {
        return Ok(None);
    };
    let Some((generators, chosen)) = orbits(&residues, k) else {
        return Ok(None);
    };
    let split: Split = Split::new(&generators, k)?;
    let e_k: Field = FunctionField::new(&e.curve, &e.x, &e.y, k.clone())?;
    let mut terms: Vec<OrbitLogarithm> = Vec::new();
    for (polynomial, index) in chosen {
        let Some(mut values) = split.coefficients(index, &residues) else {
            return Ok(None);
        };
        let m: Int = values.iter().fold(Int::ONE, |m, q| lcm(&m, &denominator_of(q)));
        let m_rat: Rat = Rat::from(m.clone());
        // a multiple of the order of the divisor in the Jacobian, from the
        // functions of the divisors of the basis
        let mut bound: Int = Int::ONE;
        let mut exponents: Vec<Rat> = Vec::new();
        for term in logs {
            let Some(q) = split.coefficient(index, &term.beta) else {
                return Ok(None);
            };
            let exponent: Rat = q / Rat::from(Int::from(term.m) * Int::from(term.n));
            bound = lcm(&bound, &denominator_of(&exponent));
            exponents.push(exponent);
        }
        let mut function: Option<(FieldElement, KPoly)> = None;
        let mut n: Int = Int::ONE;
        if bound == m {
            // the least multiple with integral coefficients is principal: its
            // function is the product of the powers of the functions of the
            // basis, without the linear algebra
            let scale: Rat = Rat::from(bound.clone());
            let powers: Vec<i64> = exponents
                .iter()
                .map(|e| small(&(e * &scale)))
                .collect::<PolyResult<_>>()?;
            function = product(logs, &powers, &e_k)?;
        }
        if function.is_none() {
            for divisor in divisors_of(&bound) {
                n = divisor;
                let multiple: i64 = small(&Rat::from(n.clone()))?;
                let integral =
                    |values: &[Rat]| -> PolyResult<Vec<i64>> { values.iter().map(|q| small(&(q * &m_rat))).collect() };
                let mut coefficients: Vec<i64> = integral(&values)?;
                let needed: HashMap<FactorKey, i64> = orders_needed(e, &basis, &places, &coefficients, multiple, k)?;
                if needed
                    .iter()
                    .any(|(g, order)| *order > precision.get(g).copied().unwrap_or(0))
                {
                    for (g, order) in &needed {
                        let entry = precision.entry(g.clone()).or_insert(0);
                        *entry = (*entry).max(*order);
                    }
                    let Some(found) = places_and_residues(t, &basis, reduced, k, &precision)? else {
                        return Ok(None);
                    };
                    (places, residues) = found;
                    let Some(again) = split.coefficients(index, &residues) else {
                        return Ok(None);
                    };
                    values = again;
                    coefficients = integral(&values)?;
                }
                let found = function_with_divisor(t, &basis, &orders, &places, &coefficients, multiple, k, &e_k);
                function = match unless_value(found)? {
                    Some(function) => function,
                    None => return Ok(None),
                };
                if function.is_some() {
                    break;
                }
            }
        }
        let Some((numerator, den)) = function else {
            return Ok(None);
        };
        let Some((numerator, denominator, field)) =
            in_root_field(&numerator, &den, &polynomial, &generators[index], &e_k)?
        else {
            return Ok(None);
        };
        let mut antisymmetric: bool = false;
        if polynomial.len() >= 3 && polynomial.iter().skip(1).step_by(2).all(|c| c.is_zero()) {
            let opposite: Number = k.neg(&generators[index]);
            if let Some(j) = generators.iter().position(|g| *g == opposite) {
                antisymmetric = residues
                    .iter()
                    .zip(&values)
                    .all(|(value, q)| split.coefficient(j, value).is_some_and(|c| c == -q.clone()));
            }
        }
        let root: Option<Rat> = if polynomial.len() == 2 {
            Some(-polynomial[1].clone())
        } else {
            None
        };
        terms.push(OrbitLogarithm {
            polynomial,
            field,
            root,
            scale: Rat::ONE / Rat::from(&n * &m),
            numerator,
            denominator,
            antisymmetric,
        });
    }
    if !checked(&terms, &combination(e, &reduced.numerators, &reduced.d, &basis)?, e)? {
        return Ok(None);
    }
    Ok(Some(terms))
}

/// `prod_j u_j^(e_j)` for the functions `u_j = N_j/den_j` of `logs` (elements
/// of the field `e_k`) and the integers `exponents` `e_j`, as a function and
/// the denominator one; `None` when an inverse does not exist (`_product`).
fn product(logs: &[LogTerm], exponents: &[i64], e_k: &Field) -> PolyResult<Option<(FieldElement, KPoly)>> {
    let kz = &e_k.kx;
    let mut result: Option<FieldElement> = None;
    for (term, e) in logs.iter().zip(exponents) {
        if *e == 0 {
            continue;
        }
        let mut u: FieldElement = e_k.scaled(&term.numerator, &kz.invert(&kz.from_ring(&term.den))?);
        if *e < 0 {
            u = match e_k.invert(&u) {
                Ok(inverse) => inverse,
                Err(PolyError::Value(_) | PolyError::ZeroDivision(_)) => return Ok(None),
                Err(other) => return Err(other),
            };
        }
        let power: FieldElement = e_k.power(&u, e.unsigned_abs());
        result = Some(match result {
            None => power,
            Some(before) => e_k.mul(&before, &power),
        });
    }
    Ok(result.map(|function| (function, vec![e_k.k.one()])))
}

/// The function `numerator/den` over the field `K` of `e_k`, made unique by a
/// leading coefficient one, with its coefficients written in the field
/// `Q[t]/(T)` of the root `alpha` (`None` when one is not in it)
/// (`_in_root_field`).
fn in_root_field(
    numerator: &FieldElement,
    den: &KPoly,
    polynomial: &[Rat],
    alpha: &Number,
    e_k: &Field,
) -> PolyResult<Option<(FieldElement, KPoly, AlgebraicField)>> {
    let k: &AlgebraicField = &e_k.k;
    let Some(lead) = numerator.coefficients.iter().find_map(|c| c.numer.first()) else {
        return Ok(None);
    };
    let normal: FieldElement = e_k.scaled(numerator, &e_k.kx.from_ring(&[k.invert(lead)?]));
    let (l, into) = if polynomial.len() == 2 {
        (rationals(), Embedding::new(rationals(), k.clone(), None)?)
    } else {
        let l: AlgebraicField = root_field(polynomial, &Dummy::new("t", &[]).0)?;
        let into: Embedding = Embedding::new(l.clone(), k.clone(), Some(alpha.clone()))?;
        (l, into)
    };
    let converted = |p: &KPoly| -> Option<KPoly> { p.iter().map(|c| in_subfield(c, k, &into)).collect() };
    let mut coefficients: Vec<Fraction> = Vec::new();
    for c in &normal.coefficients {
        let (Some(numer), Some(denom)) = (converted(&c.numer), converted(&c.denom)) else {
            return Ok(None);
        };
        coefficients.push(FracElement { numer, denom });
    }
    Ok(converted(den).map(|den_l| (Element { coefficients }, den_l, l)))
}

/// Whether the logarithmic derivatives of the terms, summed over the roots by
/// the traces, add up to the reduced integrand `h` of the field `e` exactly
/// (`_checked`).
fn checked(terms: &[OrbitLogarithm], h: &FieldElement, e: &Field) -> PolyResult<bool> {
    let mut total: FieldElement = e.zero();
    for term in terms {
        let l: &AlgebraicField = &term.field;
        let e_l: Field = FunctionField::new(&e.curve, &e.x, &e.y, l.clone())?;
        let lz = &e_l.kx;
        let v: FieldElement = e_l.scaled(&term.numerator, &lz.invert(&lz.from_ring(&term.denominator))?);
        if e_l.is_zero(&v) {
            return Ok(false);
        }
        let dlog: FieldElement = e_l.mul(&e_l.derivative(&v)?, &e_l.invert(&v)?);
        if l.degree == 1 {
            let root: Rat = term.root.clone().unwrap_or(Rat::ZERO);
            let scale: Number = l.from_rational(&(root * &term.scale));
            if !scale.is_empty() {
                total = e.add(&total, &e.scaled(&dlog, &e.kx.from_ring(&[scale])));
            }
        } else {
            let scale: Number = l.mul(&l.alpha(), &l.from_rational(&term.scale));
            let mean: FieldElement = mean_over_conjugates(&e_l.scaled(&dlog, &lz.from_ring(&[scale])), l, e)?;
            total = e.add(&total, &e.scaled(&mean, &e.kx.from_int(l.degree as i64)));
        }
    }
    Ok(e.is_zero(&e.sub(&total, h)))
}

// ---------------------------------------------------------------------
// The expressions

/// The real symbols standing for `x` and the radicals of the integrand
/// ([`RealRadicals`]) (`real_radicals`).
pub fn real_radicals(t: &Transformed) -> RealRadicals {
    let integrand = t.integrand;
    let real = |name: &str| -> Basic { Dummy::new(name, &[(Predicate::real, true)]).0 };
    let real_x: Basic = real("x");
    let mut symbols: HashMap<Basic, Basic> = HashMap::from([(integrand.x.clone(), real_x.clone())]);
    let mut radicals: Vec<RealRadical> = Vec::new();
    for g in &integrand.generators {
        let w: Basic = real("w");
        radicals.push(RealRadical {
            symbol: w.clone(),
            base: g.base.xreplace(&symbols),
            q: g.q,
            original: g.original.clone(),
        });
        symbols.insert(g.symbol.clone(), w);
    }
    RealRadicals::new(integrand.x.clone(), real_x, radicals)
}

/// `(U, V)` with `U/V` the function `numerator/denominator` (in `z`,
/// coefficients in `l`) in `x` and the radicals, written with the real
/// symbols of `real` and with `theta` for the generator of `l`: `U` a
/// polynomial in `x` and the radicals, `V` in `x` (the coordinates in the
/// monomials of the radicals over a common denominator, as
/// [`super::curves::AlgebraicIntegrand::radicals_expr`] writes them)
/// (`logarithm_parts`).
pub fn logarithm_parts(
    t: &Transformed,
    numerator: &FieldElement,
    denominator: &KPoly,
    l: &AlgebraicField,
    theta: &Basic,
    real: &RealRadicals,
) -> PolyResult<(Basic, Basic)> {
    let lz: FractionField<AlgebraicField> = FractionField::new(PolynomialRing::new(l.clone(), &name_of(&t.field.x)));
    let inverse: Fraction = lz.invert(&lz.from_ring(denominator))?;
    let unit: Fraction = lz.from_ring(&t.field.unit);
    let integrand = t.integrand;
    let r: PolynomialRing<AlgebraicField> = PolynomialRing::new(l.clone(), &name_of(&integrand.x));
    let lx: FractionField<AlgebraicField> = FractionField::new(r.clone());
    let mut coordinates: Vec<Fraction> = Vec::new();
    let mut scale: Fraction = lz.one();
    for c in &numerator.coefficients {
        // the coefficient of y^i: c_i a_z^i, in x
        coordinates.push(t.to_x(&lz.mul(&lz.mul(c, &inverse), &scale), l)?);
        scale = lz.mul(&scale, &unit);
    }
    let mut totals: Vec<Fraction> = Vec::new();
    for j in 0..integrand.algebra.monomials.len() {
        let mut total: Fraction = lx.zero();
        for (i, c) in coordinates.iter().enumerate() {
            let p: &Fraction = &integrand.power_matrix[i][j];
            if !c.numer.is_empty() && !p.numer.is_empty() {
                total = lx.add(&total, &lx.mul(c, p));
            }
        }
        totals.push(total);
    }
    let mut common: KPoly = r.one();
    for c in &totals {
        if !c.numer.is_empty() {
            common = r.lcm(&common, &c.denom);
        }
    }
    let mut monomials: Vec<&Vec<u32>> = Vec::new();
    let mut coefficients: Vec<KPoly> = Vec::new();
    for (monomial, c) in integrand.algebra.monomials.iter().zip(&totals) {
        if !c.numer.is_empty() {
            monomials.push(monomial);
            coefficients.push(r.exquo(&r.mul(&c.numer, &common), &c.denom)?);
        }
    }
    // (the logarithm is defined up to a constant factor of the numerator and
    // of the denominator: the shortest coefficients)
    let coefficients: Vec<KPoly> = shortest(coefficients, l)?;
    let common: KPoly = shortest(vec![common], l)?.remove(0);
    let mut parts: Vec<Basic> = Vec::new();
    for (monomial, coefficient) in monomials.into_iter().zip(&coefficients) {
        let mut factors: Vec<Basic> = Vec::new();
        for (radical, e) in real.radicals.iter().zip(monomial) {
            factors.push(pow(&radical.symbol, &int(i64::from(*e)))?);
        }
        let product: Basic = mul(&factors)?;
        parts.push(mul(&[poly_expr(coefficient, &real.real_x, l, theta)?, product])?);
    }
    Ok((add(&parts)?, poly_expr(&common, &real.real_x, l, theta)?))
}

/// The nonzero coordinates of the coefficients.
fn coordinates_of(polys: &[KPoly]) -> impl Iterator<Item = &Rat> {
    polys.iter().flatten().flatten().filter(|a| !a.is_zero())
}

/// The number of digits of the coefficients (`_size`).
fn size(polys: &[KPoly]) -> usize {
    coordinates_of(polys)
        .map(|a| a.numerator().to_string().len() + a.denominator().to_string().len() + 1)
        .sum()
}

/// `polys` times the positive rational which makes the coordinates of their
/// coefficients coprime integers (`_primitive`).
fn primitive(polys: Vec<KPoly>) -> Vec<KPoly> {
    let mut denominator: Int = Int::ONE;
    let mut numerator: Int = Int::ZERO;
    for a in coordinates_of(&polys) {
        denominator = lcm(&denominator, &denominator_of(a));
        numerator = gcd(&numerator, a.numerator());
    }
    if numerator == Int::ZERO {
        return polys;
    }
    let scale: Rat = Rat::from(denominator) / Rat::from(numerator);
    if scale == Rat::ONE {
        return polys;
    }
    polys
        .into_iter()
        .map(|p| {
            p.into_iter()
                .map(|c| c.into_iter().map(|a| a * &scale).collect())
                .collect()
        })
        .collect()
}

/// `polys` times the constant of `l` among one and the inverses of their
/// leading and trailing coefficients which gives the shortest coefficients,
/// made coprime integers (`_shortest`).
fn shortest(polys: Vec<KPoly>, l: &AlgebraicField) -> PolyResult<Vec<KPoly>> {
    let mut candidates: Vec<Number> = Vec::new();
    for p in &polys {
        for c in p.first().into_iter().chain(p.last()) {
            if !c.is_empty() && !l.is_one(c) && !candidates.contains(c) {
                candidates.push(c.clone());
            }
        }
    }
    let mut best: Vec<KPoly> = primitive(polys.clone());
    let mut best_size: usize = size(&best);
    for c in &candidates {
        let inverse: Number = l.invert(c)?;
        let candidate: Vec<KPoly> = primitive(
            polys
                .iter()
                .map(|p| p.iter().map(|a| l.mul(a, &inverse)).collect())
                .collect(),
        );
        let candidate_size: usize = size(&candidate);
        if candidate_size < best_size {
            (best, best_size) = (candidate, candidate_size);
        }
    }
    Ok(best)
}

/// The roots of the monic irreducible `polynomial` in closed form, or `None`
/// when they are not all found (`_closed_roots`).
fn closed_roots(polynomial: &[Rat]) -> PolyResult<Option<Vec<Basic>>> {
    let t: Basic = Dummy::new("t", &[]).0;
    let d: usize = polynomial.len() - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in polynomial.iter().enumerate() {
        if !c.is_zero() {
            terms.push(mul(&[Basic::from_rational(c.clone()), pow(&t, &int((d - i) as i64))?])?);
        }
    }
    let found: Vec<Basic> = roots_list(&add(&terms)?, std::slice::from_ref(&t), true, true, None)?;
    if found.len() != d || found.iter().any(|r| r.has(&t)) {
        return Ok(None);
    }
    Ok(Some(found))
}

/// [`logarithm_parts`] of the class at the root `theta`, expanded, the powers
/// of integers written alike ([`normal_radicals`]) (`_expanded_parts`).
fn expanded_parts(
    t: &Transformed,
    term: &OrbitLogarithm,
    theta: &Basic,
    real: &RealRadicals,
) -> PolyResult<(Basic, Basic)> {
    let (u, v) = logarithm_parts(t, &term.numerator, &term.denominator, &term.field, theta, real)?;
    Ok((
        normal_radicals(&expand_default(&u)?)?,
        normal_radicals(&expand_default(&v)?)?,
    ))
}

/// `coefficient` distributed over the logarithms of the factors of `u` less
/// those of `v`, in `x` and the radicals.
fn split_logarithms(coefficient: &Basic, u: &Basic, v: &Basic, real: &RealRadicals) -> PolyResult<Basic> {
    let difference: Basic = add(&[real.log_of_factors(u)?, mul(&[int(-1), real.log_of_factors(v)?])?])?;
    distributed(coefficient, &real.back(&difference)?)
}

/// The logarithms of `term` as an expression in `x` and the radicals: one
/// logarithm for a rational residue; a `RootSum` when [`written_explicitly`]
/// (with the option `choice`) does not write the roots explicitly; otherwise
/// one logarithm per root in closed form (per pair `+-r` of an antisymmetric
/// class), in real form when `real_form` and the root is not real; `None`
/// when the roots have no closed form (`orbit_expression`).
pub fn orbit_expression(
    term: &OrbitLogarithm,
    t: &Transformed,
    choice: Option<bool>,
    real: &RealRadicals,
    real_form: bool,
) -> PolyResult<Option<Basic>> {
    let polynomial: &[Rat] = &term.polynomial;
    let scale: Basic = Basic::from_rational(term.scale.clone());
    if let Some(root) = &term.root {
        let (u, v) = logarithm_parts(t, &term.numerator, &term.denominator, &term.field, &Basic::zero(), real)?;
        let coefficient: Basic = Basic::from_rational(root * &term.scale);
        // the logarithms of the factors of the numerator and the denominator
        // (constants of integration apart), so that they cancel with those
        // of the other classes
        return Ok(Some(split_logarithms(&coefficient, &u, &v, real)?));
    }
    if !written_explicitly(polynomial, choice) {
        let variable: &Basic = &term.field.alpha_expr;
        if !variable.is_symbol() {
            return Ok(None);
        }
        let (u, v) = expanded_parts(t, term, variable, real)?;
        let logarithm: Basic = log(&real.back(&quotient(&u, &v)?)?)?;
        let body: Basic = mul(&[scale, variable.clone(), logarithm])?;
        return Ok(Some(expression_sum(polynomial, variable, &body)?));
    }
    let Some(closed) = closed_roots(polynomial)? else {
        return Ok(None);
    };
    let mut values: Vec<(f64, f64)> = Vec::new();
    for root in &closed {
        let Some(value) = reliable_complex(root, 20, &[]) else {
            return Ok(None);
        };
        values.push(value);
    }
    let mut selected: Vec<usize> = (0..closed.len()).collect();
    let mut weight: Basic = scale.clone();
    if term.antisymmetric {
        // one root of each pair +-r: the positive real part, or the positive
        // imaginary part on the imaginary axis
        selected.retain(|i| {
            let (re, im) = values[*i];
            re > 1e-12 || (re.abs() <= 1e-12 && im > 0.0)
        });
        if 2 * selected.len() == closed.len() {
            weight = mul(&[int(2), scale])?;
        } else {
            selected = (0..closed.len()).collect();
        }
    }
    let mut done: BTreeSet<usize> = BTreeSet::new();
    let mut total: Vec<Basic> = Vec::new();
    for &i in &selected {
        if !done.insert(i) {
            continue;
        }
        let (r, (re, im)) = (&closed[i], values[i]);
        let (u, v) = expanded_parts(t, term, r, real)?;
        if real_form && im.abs() > 1e-12 {
            let conjugate: Option<usize> = selected
                .iter()
                .copied()
                .find(|j| !done.contains(j) && (values[*j].0 - re).hypot(values[*j].1 + im) < 1e-9);
            let mut multiplier: Basic = weight.clone();
            if let Some(j) = conjugate {
                done.insert(j);
                multiplier = mul(&[int(2), weight.clone()])?;
            }
            if let Some(found) = real_logarithm(&mul(&[multiplier, r.clone()])?, &u, &v, real)? {
                total.push(found);
                continue;
            }
            if let Some(j) = conjugate {
                done.remove(&j);
            }
        }
        total.push(split_logarithms(&mul(&[weight.clone(), r.clone()])?, &u, &v, real)?);
    }
    Ok(Some(normal_radicals(&add(&total)?)?))
}

/// `c*e` with `c` distributed over the terms of the sum `e`
/// (`_distributed`).
fn distributed(c: &Basic, e: &Basic) -> PolyResult<Basic> {
    let mut terms: Vec<Basic> = Vec::new();
    for term in terms_of(e) {
        terms.push(mul(&[c.clone(), term])?);
    }
    add(&terms)
}

/// `u/v` (coprime: the coordinates over their least common denominator)
/// (`_quotient`).
fn quotient(u: &Basic, v: &Basic) -> PolyResult<Basic> {
    if *v == Basic::one() {
        return Ok(u.clone());
    }
    mul(&[u.clone(), pow(v, &int(-1))?])
}

/// The logarithmic part of the integral `integral` (found, nothing left) per
/// class of conjugate residues, each class written by [`orbit_expression`]
/// with the option of [`super::logsums::rootsum_form`]; `None` when that form
/// is not found or a class has no form (no closed form of its roots with the
/// explicit form forced) (`per_root_expression`).
pub fn per_root_expression(integral: &CurveIntegral) -> PolyResult<Option<Basic>> {
    let t: &Transformed = &integral.hermite.transformed;
    if integral.classes.get().is_none() {
        // a form of the answer already found: half of the time left at most,
        // the former form otherwise
        let found: Option<Vec<OrbitLogarithm>> = attempt_within(share(), || {
            per_root_logarithms(t, &integral.hermite.reduced, &integral.logs, &integral.residue_field)
        })?
        .flatten();
        integral.classes.get_or_init(|| found);
    }
    let Some(Some(terms)) = integral.classes.get() else {
        return Ok(None);
    };
    let choice: Option<bool> = rootsum_choice();
    let written = || -> PolyResult<Option<Basic>> {
        let real: RealRadicals = real_radicals(t);
        let mut parts: Vec<Basic> = Vec::new();
        for term in terms {
            match orbit_expression(term, t, choice, &real, true)? {
                Some(found) => parts.push(found),
                None => return Ok(None),
            }
        }
        Ok(Some(combined_logarithms(&add(&parts)?)?))
    };
    Ok(attempt_within(share(), written)?.flatten())
}

/// The arguments of the logarithms of one coefficient and of its opposite.
struct Group {
    coefficient: Basic,
    positive: Vec<Basic>,
    negative: Vec<Basic>,
}

/// The coefficient, a constant, and the argument of `term = c*log(a)`, `None`
/// for a term of another form.
fn coefficient_of_logarithm(term: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (logarithms, others): (Vec<Basic>, Vec<Basic>) = factors_of(term)
        .into_iter()
        .partition(|f| matches!(f.head(), Head::Function(Function::Log)));
    if logarithms.len() != 1 {
        return Ok(None);
    }
    let coefficient: Basic = mul(&others)?;
    if !coefficient.free_symbols().is_empty() {
        return Ok(None);
    }
    Ok(Some((coefficient, logarithms[0].args()[0].clone())))
}

/// The sum `e` with the logarithms of the same coefficient and opposite signs
/// written as the logarithm of a quotient, `c*log(A) - c*log(B)` as
/// `c*log(A/B)` (the same derivative: they differ by a constant on each
/// interval where neither crosses a branch cut); the other terms as they are
/// (`combined_logarithms`).
pub fn combined_logarithms(e: &Basic) -> PolyResult<Basic> {
    let mut groups: Vec<Group> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for term in terms_of(e) {
        let Some((coefficient, argument)) = coefficient_of_logarithm(&term)? else {
            others.push(term);
            continue;
        };
        let negated: Basic = mul(&[int(-1), coefficient.clone()])?;
        if let Some(group) = groups.iter_mut().find(|g| g.coefficient == negated) {
            group.negative.push(argument);
        } else if let Some(group) = groups.iter_mut().find(|g| g.coefficient == coefficient) {
            group.positive.push(argument);
        } else {
            groups.push(Group {
                coefficient,
                positive: vec![argument],
                negative: Vec::new(),
            });
        }
    }
    for group in groups {
        let (mut coefficient, mut positive, mut negative) = (group.coefficient, group.positive, group.negative);
        if !positive.is_empty() && !negative.is_empty() {
            if could_extract_minus_sign(&coefficient) {
                coefficient = mul(&[int(-1), coefficient])?;
                std::mem::swap(&mut positive, &mut negative);
            }
            positive.push(pow(&mul(&negative)?, &int(-1))?);
            others.push(mul(&[coefficient, log(&mul(&positive)?)?])?);
        } else {
            for a in &positive {
                others.push(mul(&[coefficient.clone(), log(a)?])?);
            }
            for a in &negative {
                others.push(mul(&[int(-1), coefficient.clone(), log(a)?])?);
            }
        }
    }
    add(&others)
}

/// Half of the time left by the enclosing time limit (none without)
/// (`_share`).
fn share() -> Option<f64> {
    remaining_time().map(|left| left / 2.0)
}

/// The real part of the logarithms `logs` over the basis of the span of the
/// residues (`sum_j beta_j/(n_j m_j) log u_j`, the generator of `k` written
/// `theta`) where the integrand is real ([`real_logarithm`], term by term), or
/// `None` when one is not separated or no real domain is found
/// (`real_logarithms`).
pub fn real_logarithms(
    t: &Transformed,
    logs: &[LogTerm],
    k: &AlgebraicField,
    theta: &Basic,
) -> PolyResult<Option<Basic>> {
    let real: RealRadicals = real_radicals(t);
    let mut parts: Vec<Basic> = Vec::new();
    for term in logs {
        let inverse: Rat = Rat::ONE / Rat::from(Int::from(term.n) * Int::from(term.m));
        let c: Basic = mul(&[number_expr(&term.beta, theta)?, Basic::from_rational(inverse)])?;
        let (u, v) = logarithm_parts(t, &term.numerator, &term.den, k, theta, &real)?;
        let Some(found) = real_logarithm(&c, &u, &v, &real)? else {
            return Ok(None);
        };
        parts.push(found);
    }
    Ok(Some(add(&parts)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Symbol;
    use crate::numbers::rat;

    #[test]
    fn logarithms_of_opposite_coefficients() -> PolyResult<()> {
        let x: Basic = Symbol::new("x", &[]).0;
        let c: Basic = mul(&[Basic::from_rational(rat(1, 4)), pow(&int(6), &Basic::half())?])?;
        let plus: Basic = log(&add(&[x.clone(), int(1)])?)?;
        let minus: Basic = log(&add(&[x.clone(), int(-1)])?)?;
        let e: Basic = add(&[mul(&[c.clone(), plus])?, mul(&[int(-1), c, minus])?, log(&x)?])?;
        assert_eq!(
            combined_logarithms(&e)?.to_string(),
            "log(x) + sqrt(6)*log((x + 1)/(x - 1))/4"
        );
        Ok(())
    }

    #[test]
    fn inverses_and_divisors() {
        let q = |rows: &[&[i64]]| -> Vec<Vec<Rat>> {
            rows.iter()
                .map(|row| row.iter().map(|v| rat(*v, 1)).collect())
                .collect()
        };
        assert_eq!(inverse_of(&q(&[&[0, 1], &[1, 2]])), q(&[&[-2, 1], &[1, 0]]));
        let divisors: Vec<Int> = [1, 2, 3, 4, 6, 12].map(Int::from).to_vec();
        assert_eq!(divisors_of(&Int::from(12)), divisors);
    }

    #[test]
    fn residues_in_three_classes() -> PolyResult<()> {
        let x: Basic = Symbol::new("x", &[]).0;
        let radical: Basic = pow(&add(&[pow(&x, &int(3))?, int(1)])?, &Basic::from_rational(rat(-1, 3)))?;
        let f: Basic = mul(&[pow(&x, &int(-1))?, radical])?;
        assert_eq!(
            crate::integrals::curves::curve_antiderivative(&f, &x)?.map(|e| e.to_string()),
            Some(
                "log((x**3 + 1)**(1/3) - 1)/3 - log((x**3 + 1)**(2/3) + (x**3 + 1)**(1/3) + 1)/6 + \
                 sqrt(3)*atan(sqrt(3)*(x**3 + 1)**(1/3)/((x**3 + 1)**(1/3) + 2))/3"
                    .to_string()
            )
        );
        Ok(())
    }
}
