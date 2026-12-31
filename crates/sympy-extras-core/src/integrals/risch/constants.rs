//! Port of `sympy_extras/integrals/risch/constants.py`: the constants of the
//! Risch algorithm, which numbers of the field are linearly independent over
//! `QQ`.
//!
//! The structure theorems (Section 9.3 of Bronstein's book) and the parametric
//! logarithmic derivative problem (Section 7.3) ask for the *rational*
//! solutions `c` of linear systems whose coefficients are constants of the
//! field: numbers such as `log(2)`, `pi`, `E`, `sqrt(2)`, `I` and the
//! parameters of the integrand. Splitting `Sum(a_j*c_j) == b` into equations
//! over `QQ` needs a basis over `QQ` of the numbers involved, and whether given
//! numbers are linearly independent over `QQ` is in general an open problem
//! (nobody knows whether `pi/E` is rational, nor whether Euler's constant is).
//! This module decides it exactly where a theorem does, and refuses
//! (`NotImplementedError`) elsewhere.
//!
//! # The numbers
//!
//! The constants of a [`RationalFunction`] are polynomials over `QQ(I,
//! sqrt(2), sqrt(3), ...)` in *kernels*, which are first written in a normal
//! form by [`normalize_constants`]:
//!
//! * `log(q)` for a rational `q` (also `log` of a product of powers of positive
//!   rationals with rational exponents, times `-1`, `I` or `-I`) is the sum
//!   `Sum(e_p*log(p)) + a*I*pi` over the primes `p` (unique factorisation;
//!   `a*I*pi` is the principal argument of the unit): `log(4) == 2*log(2)`,
//!   `log(6) == log(2) + log(3)`, `log(-3) == log(3) + I*pi`. The *logarithmic
//!   atoms* are `pi` and the `log(p)`.
//! * `exp(beta)` for algebraic numbers `beta` of `QQ(I, sqrt(2), ...)` (`E`,
//!   `exp(1/2)`, `exp(sqrt(2))`, `exp(I)`) are written as products of integer
//!   powers of `exp(gamma_1), ..., exp(gamma_r)`, the `gamma_i` a basis of the
//!   lattice `ZZ*beta_1 + ... + ZZ*beta_s` (its Hermite normal form): `E ==
//!   exp(1/2)**2` when both occur. These are the *exponential atoms*;
//!   `exp(beta)` is the exponential atom monomial of `beta`.
//! * `exp(p + beta)` with `p` a nonconstant polynomial in the parameters
//!   (`exp(y)`, `exp(2*y + 1)`) joins the same lattice, its parameter
//!   coordinates first: `exp(2*y + 1) == exp(y)**2*E`. The exponentials whose
//!   lattice vector has a parameter coordinate are *generic*, like the
//!   parameters.
//! * Any other kernel is *opaque*: with a parameter in it (`log(y)`, `sin(y)`)
//!   it is generic when it is the only such kernel; without (`EulerGamma`,
//!   `2**sqrt(2)`) it is a number about which little is known.
//!
//! # The theorems
//!
//! After the normalization a constant is a sum of terms `P*A*K`: `P` a monomial
//! in the parameters and the generic kernels, `A` a product of `I` and square
//! roots of primes (a basis of the number field over `QQ`) and `K` a monomial in
//! the exponential, logarithmic and opaque atoms. Grouping the terms by `P*A*K`
//! gives equations over `QQ` which are equivalent to the original one exactly
//! when the monomials `K` which occur are linearly independent over the
//! algebraic numbers `QQbar` (the parameters are generic: transcendental and
//! algebraically independent over the numbers, the convention of the whole
//! Risch algorithm). That is decided by [`independence_obstacle`]:
//!
//! * *Lindemann--Weierstrass*: `exp(beta_1), ..., exp(beta_m)` for distinct
//!   algebraic `beta_i` are linearly independent over `QQbar`. Monomials `K ==
//!   exp(beta)*L` with one common `L` (a nonzero number) are independent.
//! * *Baker* (1966): if `log(alpha_1), ..., log(alpha_n)` (algebraic `alpha_i`,
//!   any branches) are linearly independent over `QQ`, then `1, log(alpha_1),
//!   ..., log(alpha_n)` are linearly independent over `QQbar`. The `log(p)` (`p`
//!   prime) and `I*pi == log(-1)` are linearly independent over `QQ` (unique
//!   factorisation; `I*pi` is imaginary), so `1`, the `log(p)` and `pi` are
//!   linearly independent over `QQbar`. Monomials `K == exp(beta)*g*L` with one
//!   common `exp(beta)`, one common monomial `g` and `L` equal to `1` or to one
//!   logarithmic atom are independent.
//! * *Lindemann* and *Hermite--Lindemann*: `pi` and `log(q)` (`q` a rational, `q
//!   != 1`) are transcendental, so the powers of one logarithmic atom are
//!   independent; *Gelfond--Schneider*: `a**b` for algebraic `a != 0, 1` and an
//!   algebraic irrational `b`, and `exp(pi*alpha) == (-1)**(-I*alpha)` for an
//!   algebraic `alpha` with `-I*alpha` irrational, are transcendental, so the
//!   powers of one such opaque atom are independent.
//!
//! Other configurations are not known to be decidable: `1, E, pi` (whether
//! `E/pi` is rational is open), `pi**2, log(2)`, `log(2)**2, log(3)`, Euler's
//! constant (not known to be irrational). They raise `NotImplementedError` with
//! the reason when `settings().assume_schanuel` is off.
//!
//! # Schanuel's conjecture (on by default)
//!
//! `settings().assume_schanuel` is on by default since 2026-12-30 (OpenAI
//! published a proof of the conjecture on 12 December 2026, checked in Lean and
//! not yet reviewed by mathematicians then; `false` restores the refusals). The
//! open configurations are decided by
//! Schanuel's conjecture: if `z_1, ..., z_n` are linearly independent over `QQ`,
//! then `QQ(z_1, ..., z_n, exp(z_1), ..., exp(z_n))` has transcendence degree at
//! least `n`. Its consequence used here: the exponential atoms, `pi`, the
//! `log(p)` (`p` prime) and `log(pi)` are algebraically independent over `QQbar`
//! (`schanuel_independent`), so distinct monomials in them are linearly
//! independent over `QQbar`. Euler's and Catalan's constants, which Schanuel's
//! conjecture does not cover, are taken for new indeterminates, algebraically
//! independent of those atoms and of each other, only when
//! `settings().assume_gamma_catalan` is on too (off by default: the integrands
//! whose answer depends on them are refused). Each decision taken that way
//! increments [`schanuel_uses`]: the verdicts "nonelementary" which follow hold
//! only if the conjecture does, and the antiderivatives are checked by
//! differentiation ([`check_under_schanuel`]).
//!
//! # Hidden relations
//!
//! The field of the Risch algorithm ([`super::tower`]) takes its kernels for
//! independent generators, which they are not when `E` and `exp(1/2)`, `log(4)`
//! and `log(2)`, or the golden ratio and `sqrt(5)` occur together: `(t -
//! exp(1/2))*(t**2 - E)` would be square-free. [`constant_relations`] gives the
//! rewriting of the integrand into the normal form above, with the exponential
//! atoms as symbols ([`ExponentialAtom`]: the core merges `exp(1/2)**2` back into
//! `E`), and [`normalize_constants`] does it for elements of the field;
//! [`super::logderivative::normal_tower`] applies it to a tower before the
//! in-field algorithms factor in it.
//!
//! # What is assumed
//!
//! The arithmetic of the field (the eliminations of `ConstantSystem`, the gcds)
//! treats the atoms as independent indeterminates. After the normalization
//! above this is a theorem for the exponential atoms (Lindemann--Weierstrass:
//! the `exp(gamma_i)` are algebraically independent) and for one logarithmic
//! atom; for several logarithmic atoms (`log(2)`, `log(3)`, `pi`) it is
//! Schanuel's conjecture, which is used only through pivots of degree two or
//! more in them (the pivots of degree one are nonzero by Baker's theorem). The
//! verdicts on the rational coefficients themselves use only the theorems above.
//!
//! References: M. Bronstein, *Symbolic Integration I: Transcendental
//! Functions*, 2nd edition, Springer, 2005: Section 9.3 (the structure theorems,
//! and the remark that they need a basis of the constants); A. Baker,
//! *Transcendental Number Theory*, Cambridge University Press, 1975 (linear forms
//! in logarithms, Lindemann--Weierstrass, Gelfond--Schneider).

#![allow(clippy::mutable_key_type)]

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use super::risch::{
    add, atoms, element, exp, has_any, independent_terms, int, integer_lcm, is_fn, log, mul, pw, unsupported_constant,
    xrep,
};
use super::tower::RationalFunction;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::factors_of;
use crate::core::symbol::{Dummy, SymbolData};
use crate::error::{PolyError, PolyResult, PolysErrorKind};
use crate::numbers::{denom, div_floor, div_mod_floor, numer, Int, Rat};

/// A vector of `QQ**n` (`QVector`).
pub type QVector = Vec<Rat>;

/// A monomial of a [`RationalFunction`] as the set of its `(generator,
/// exponent)` (`MonomialKey`).
pub type MonomialKey = BTreeSet<(Basic, u32)>;

/// The coordinates of an exponent: the exponents of the parameters and the
/// algebraic basis element, with the rational coefficient.
type ExponentVector = Vec<((Vec<u32>, MonomialKey), Rat)>;

/// The value of an `Integer`.
fn integer_of(e: &Basic) -> Option<Int> {
    e.as_rational().filter(|q| denom(q) == Int::ONE).map(numer)
}

/// The monomial `m` of `r` as the set of its generators with their exponents
/// (the unused variable of the ring of the constants has no generator).
fn monomial_key(r: &RationalFunction, m: &[u32]) -> MonomialKey {
    r.gens
        .iter()
        .zip(m)
        .filter(|(_, k)| **k != 0)
        .map(|(g, k)| (g.clone(), *k))
        .collect()
}

// ---------------------------------------------------------------------
// the kinds of the generators

/// `I` or the square root of an integer: the algebraic generators of the field
/// (see [`super::tower`]) (`is_algebraic_generator`).
pub fn is_algebraic_generator(g: &Basic) -> bool {
    if matches!(g.head(), Head::ImaginaryUnit) {
        return true;
    }
    g.is_pow() && integer_of(&g.args()[0]).is_some() && g.args()[1] == Basic::half()
}

/// A parameter: a symbol not known to be rational (generic, transcendental over
/// the numbers), other than an [`ExponentialAtom`] (a number) (`is_parameter`).
pub fn is_parameter(g: &Basic) -> bool {
    g.is_symbol() && crate::core::expr::is(g, Predicate::rational) != Some(true) && atom_exponent(g).is_none()
}

/// The number of the next [`ExponentialAtom`] (`_ATOM_NUMBERS`).
static ATOM_NUMBERS: AtomicU64 = AtomicU64::new(0);

/// The number `exp(exponent)`, `exponent` a nonzero algebraic number of `QQ(I,
/// sqrt(2), ...)`, as a symbol: the exponential atoms of the integrands whose
/// exponentials of algebraic numbers are related ([`constant_relations`]; `E ==
/// exp(1/2)**2`), which the core would write back as one kernel (`exp(1/2)**2`
/// is `E`) (`ExponentialAtom`: a `Dummy` node whose data carries the exponent).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExponentialAtom(pub Basic);

impl ExponentialAtom {
    /// `ExponentialAtom(exponent)`.
    pub fn new(exponent: &Basic) -> ExponentialAtom {
        let k: u64 = ATOM_NUMBERS.fetch_add(1, Ordering::Relaxed);
        // (positive for a real exponent: exp(beta) > 0)
        let fact: Predicate = if exponent.has(&Basic::imaginary_unit()) {
            Predicate::nonzero
        } else {
            Predicate::positive
        };
        let mut data: SymbolData = SymbolData::new(&format!("exp_atom_{}", k), &[(fact, true)]);
        data.exponent = Some(exponent.clone());
        ExponentialAtom(Dummy::from_data(data).0)
    }
}

/// The exponent of an [`ExponentialAtom`], `None` for any other expression.
pub fn atom_exponent(g: &Basic) -> Option<&Basic> {
    match g.head() {
        Head::Dummy(data, _) => data.exponent.as_ref(),
        _ => None,
    }
}

/// `e` with its [`ExponentialAtom`] written as exponentials (`constant_value`).
pub fn constant_value(e: &Basic) -> PolyResult<Basic> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for s in e.free_symbols() {
        if let Some(exponent) = atom_exponent(&s) {
            rule.push((s.clone(), exp(exponent)?));
        }
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    xrep(e, &rule)
}

/// `RationalFunction::from_expr`, `None` for an `UnsupportedConstant`.
fn supported(e: &Basic) -> PolyResult<Option<RationalFunction>> {
    match element(e) {
        Ok(r) => Ok(Some(r)),
        Err(error) if unsupported_constant(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// `e` as an element of `QQ(I, sqrt(2), ...)`, or `None` (`_algebraic_number`).
fn algebraic_number(e: &Basic) -> PolyResult<Option<RationalFunction>> {
    if !e.free_symbols().is_empty() {
        return Ok(None);
    }
    Ok(supported(e)?.filter(|r| r.gens.iter().all(is_algebraic_generator)))
}

/// `_basis_element`.
fn basis_element(key: &MonomialKey) -> PolyResult<Basic> {
    let factors: Vec<Basic> = key
        .iter()
        .map(|(g, k)| {
            if *k == 1 {
                Ok(g.clone())
            } else {
                pw(g, &int(i64::from(*k)))
            }
        })
        .collect::<PolyResult<_>>()?;
    mul(&factors)
}

// ---------------------------------------------------------------------
// logarithms of rational numbers

/// `_primes`.
fn primes(n: &Int) -> BTreeMap<Int, u64> {
    if *n > Int::ONE {
        crate::ntheory::factor_::factorint(n, None)
    } else {
        BTreeMap::new()
    }
}

/// The key of `log(pi)` among the primes of a logarithmic form (`_PI_KEY`).
const PI_KEY: Int = Int::ZERO;

/// The exponents of the primes and the multiple of `I*pi` of a logarithm.
type LogForm = (BTreeMap<Int, Rat>, Rat);

/// `log(a) == Sum(e_p*log(p)) + s*I*pi` (principal branch) as `({p: e_p}, s)`
/// for `a` a product of powers of positive rationals and of `pi` with rational
/// exponents and of a unit `1, I, -1, -I` (`log(pi)` under the key `0`); `None`
/// otherwise (`_log_form`).
fn log_form(a: &Basic) -> Option<LogForm> {
    fn add_rational(exponents: &mut BTreeMap<Int, Rat>, q: &Rat, power: &Rat) {
        for (p, k) in primes(&numer(q)) {
            let e: &mut Rat = exponents.entry(p).or_insert(Rat::ZERO);
            *e = &*e + power * Rat::from(Int::from(k));
        }
        for (p, k) in primes(&denom(q)) {
            let e: &mut Rat = exponents.entry(p).or_insert(Rat::ZERO);
            *e = &*e - power * Rat::from(Int::from(k));
        }
    }
    let mut exponents: BTreeMap<Int, Rat> = BTreeMap::new();
    // the unit is I**unit
    let mut unit: usize = 0;
    for factor in factors_of(a) {
        if matches!(factor.head(), Head::ImaginaryUnit) {
            unit += 1;
        } else if let Some(q) = factor.as_rational() {
            if *q == Rat::ZERO {
                return None;
            }
            let mut q: Rat = q.clone();
            if q < Rat::ZERO {
                unit += 2;
                q = -q;
            }
            add_rational(&mut exponents, &q, &Rat::ONE);
        } else if factor.is_pow() {
            let base: &Basic = &factor.args()[0];
            match (base.as_rational(), factor.args()[1].as_rational()) {
                (Some(b), Some(e)) if *b > Rat::ZERO => add_rational(&mut exponents, b, e),
                (None, Some(e)) if matches!(base.head(), Head::Pi) => {
                    let k: &mut Rat = exponents.entry(PI_KEY).or_insert(Rat::ZERO);
                    *k = &*k + e;
                }
                _ => return None,
            }
        } else if matches!(factor.head(), Head::Pi) {
            // (pi > 0: log(q*pi) == log(q) + log(pi) on the principal branch)
            let k: &mut Rat = exponents.entry(PI_KEY).or_insert(Rat::ZERO);
            *k = &*k + Rat::ONE;
        } else {
            return None;
        }
    }
    // the principal argument of I**unit
    let half: Rat = Rat::ONE / Rat::from(Int::from(2));
    let s: Rat = match unit % 4 {
        0 => Rat::ZERO,
        1 => half,
        2 => Rat::ONE,
        _ => -half,
    };
    exponents.retain(|_, e| *e != Rat::ZERO);
    Some((exponents, s))
}

/// `_log_value`.
fn log_value(form: &LogForm) -> PolyResult<RationalFunction> {
    let (exponents, s) = form;
    let mut total: RationalFunction = RationalFunction::zero();
    for (p, e) in exponents {
        let argument: Basic = if *p == PI_KEY {
            Basic::pi()
        } else {
            Basic::integer(p.clone())
        };
        let atom: RationalFunction = RationalFunction::generator(&log(&argument)?);
        total = total.add(&atom.mul(&RationalFunction::from_fraction(e))?)?;
    }
    if *s != Rat::ZERO {
        total = total.add(&element(&mul(&[
            Basic::from_rational(s.clone()),
            Basic::imaginary_unit(),
            Basic::pi(),
        ])?)?)?;
    }
    Ok(total)
}

// ---------------------------------------------------------------------
// exponentials: the lattice of the exponents

/// The coordinates of the exponent `beta` over `QQ`: the coefficients of the
/// monomials in the parameters times the algebraic basis elements; `None` when
/// `beta` is not a polynomial in the parameters with algebraic coefficients
/// (`_exponent_vector`).
fn exponent_vector(beta: &Basic, params: &[Basic]) -> PolyResult<Option<ExponentVector>> {
    let Some(r) = supported(beta)? else {
        return Ok(None);
    };
    let Some(dq) = r.denominator()?.as_fraction() else {
        return Ok(None);
    };
    let mut out: ExponentVector = Vec::new();
    for (m, c) in r.numer.terms.iter() {
        let mut pmono: Vec<u32> = vec![0; params.len()];
        let mut alg: MonomialKey = BTreeSet::new();
        for (g, k) in monomial_key(&r, m) {
            if let Some(i) = params.iter().position(|p| *p == g) {
                pmono[i] = k;
            } else if is_algebraic_generator(&g) {
                alg.insert((g, k));
            } else {
                return Ok(None);
            }
        }
        // (the monomials are distinct, and so are the keys)
        out.push(((pmono, alg), Rat::from(c.clone()) / &dq));
    }
    out.retain(|(_, v)| *v != Rat::ZERO);
    Ok(Some(out))
}

/// A basis of the lattice spanned over `ZZ` by the rational `vectors` (its
/// Hermite normal form) and the integer coordinates of each vector in it
/// (`_lattice`).
fn lattice(vectors: &[QVector]) -> PolyResult<(Vec<QVector>, Vec<Vec<Int>>)> {
    let Some(first) = vectors.first() else {
        return Ok((Vec::new(), Vec::new()));
    };
    let d: usize = first.len();
    let mut l: Int = Int::ONE;
    for entry in vectors.iter().flatten() {
        l = integer_lcm(&l, &denom(entry));
    }
    let scale: Rat = Rat::from(l.clone());
    let integral = |v: &QVector| -> Vec<Int> { v.iter().map(|entry| numer(&(entry * &scale))).collect() };
    let nonzero_row = |row: &[Int]| row.iter().any(|a| *a != Int::ZERO);
    // row - k*other
    let reduced =
        |row: &[Int], k: &Int, other: &[Int]| -> Vec<Int> { row.iter().zip(other).map(|(a, b)| a - k * b).collect() };
    let mut rows: Vec<Vec<Int>> = vectors.iter().map(integral).filter(|row| nonzero_row(row)).collect();
    let mut basis: Vec<Vec<Int>> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    for col in 0..d {
        if rows.is_empty() {
            break;
        }
        let (mut nonzero, mut rest): (Vec<Vec<Int>>, Vec<Vec<Int>>) =
            rows.into_iter().partition(|row| row[col] != Int::ZERO);
        while nonzero.len() > 1 {
            nonzero.sort_by_key(|row| crate::numbers::abs(&row[col]));
            let head: Vec<Int> = nonzero[0].clone();
            let mut kept: Vec<Vec<Int>> = vec![head.clone()];
            for row in &nonzero[1..] {
                let row2: Vec<Int> = reduced(row, &div_floor(&row[col], &head[col]), &head);
                if row2[col] != Int::ZERO {
                    kept.push(row2);
                } else if nonzero_row(&row2) {
                    rest.push(row2);
                }
            }
            nonzero = kept;
        }
        if let Some(mut pivot_row) = nonzero.pop() {
            if pivot_row[col] < Int::ZERO {
                pivot_row = pivot_row.into_iter().map(|a| -a).collect();
            }
            basis.push(pivot_row);
            pivots.push(col);
        }
        rows = rest;
    }
    // the entries above the pivots reduced (the Hermite normal form)
    for (i, col) in pivots.iter().enumerate() {
        for j in 0..i {
            let k: Int = div_floor(&basis[j][*col], &basis[i][*col]);
            if k != Int::ZERO {
                basis[j] = reduced(&basis[j], &k, &basis[i]);
            }
        }
    }
    let outside = || PolyError::Value("a vector is not in the lattice of its basis".to_string());
    let mut coordinates: Vec<Vec<Int>> = Vec::new();
    for v in vectors {
        let mut w: Vec<Int> = integral(v);
        let mut coords: Vec<Int> = Vec::new();
        for (pivot_row, col) in basis.iter().zip(&pivots) {
            let (k, remainder) = div_mod_floor(&w[*col], &pivot_row[*col]);
            if remainder != Int::ZERO {
                return Err(outside());
            }
            if k != Int::ZERO {
                w = reduced(&w, &k, pivot_row);
            }
            coords.push(k);
        }
        if nonzero_row(&w) {
            return Err(outside());
        }
        coordinates.push(coords);
    }
    let rational: Vec<QVector> = basis
        .iter()
        .map(|row| row.iter().map(|a| Rat::from(a.clone()) / &scale).collect())
        .collect();
    Ok((rational, coordinates))
}

// ---------------------------------------------------------------------
// the normalization

/// `_constant_gens`.
fn constant_gens(elements: &[RationalFunction], tower: &[Basic]) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for g in elements.iter().flat_map(|e| &e.gens) {
        if !found.contains(g) && !tower.contains(g) {
            found.push(g.clone());
        }
    }
    found
}

/// The exponent `beta` of a kernel `exp(beta)` (`1` for `E`, the exponent of an
/// [`ExponentialAtom`]) (`_exp_exponent`).
fn exp_exponent(g: &Basic) -> Option<Basic> {
    if matches!(g.head(), Head::Exp1) {
        return Some(Basic::one());
    }
    if let Some(exponent) = atom_exponent(g) {
        return Some(exponent.clone());
    }
    if g.is_function(Function::Exp) {
        return Some(g.args()[0].clone());
    }
    None
}

/// `sorted(..., key=str)`.
fn sorted_by_name(found: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = found.into_iter().collect();
    found.sort_by_cached_key(|g| g.to_string());
    found
}

/// The `elements` with their numerical kernels in the normal form of the module
/// documentation: the logarithms of rational numbers as sums of `log(p)` (`p`
/// prime) and `I*pi`, the exponentials of algebraic numbers and of polynomials
/// in the parameters as products of powers of the exponentials of one basis of
/// the lattice of their exponents. `tower` are the generators which are not
/// constants (`x`, `t0`, ...). The normalization is joint: it is the same for
/// all the elements (`normalize_constants`).
pub fn normalize_constants(elements: &[RationalFunction], tower: &[Basic]) -> PolyResult<Vec<RationalFunction>> {
    let gens: Vec<Basic> = constant_gens(elements, tower);
    let symbols_found: BTreeSet<Basic> = gens.iter().flat_map(Basic::free_symbols).collect();
    let params: Vec<Basic> = sorted_by_name(
        symbols_found
            .into_iter()
            .filter(|s| is_parameter(s) && !tower.contains(s)),
    );
    let mut rule: Vec<(Basic, RationalFunction)> = Vec::new();
    // logarithms of rational numbers
    for g in &gens {
        if g.is_function(Function::Log) && g.free_symbols().is_empty() {
            let Some(form) = log_form(&g.args()[0]) else {
                continue;
            };
            let value: RationalFunction = log_value(&form)?;
            if value != RationalFunction::generator(g) {
                rule.push((g.clone(), value));
            }
        }
    }
    // exponentials: the lattice of their exponents, the parameter coordinates
    // first
    let mut exps: Vec<(Basic, ExponentVector)> = Vec::new();
    for g in &gens {
        let Some(beta) = exp_exponent(g) else {
            continue;
        };
        if !beta.free_symbols().iter().all(|s| params.contains(s)) {
            continue;
        }
        if let Some(vector) = exponent_vector(&beta, &params)?.filter(|v| !v.is_empty()) {
            exps.push((g.clone(), vector));
        }
    }
    if exps.len() > 1 {
        let distinct: BTreeSet<(Vec<u32>, MonomialKey)> =
            exps.iter().flat_map(|(_, v)| v).map(|(k, _)| k.clone()).collect();
        // (the parameters first: by the total degree in them, decreasing)
        let mut keys: Vec<(i64, Vec<u32>, String, Basic, MonomialKey)> = Vec::new();
        for (pmono, alg) in distinct {
            let b: Basic = basis_element(&alg)?;
            let degree: i64 = pmono.iter().map(|k| i64::from(*k)).sum();
            keys.push((-degree, pmono, b.to_string(), b, alg));
        }
        keys.sort_by(|a, b| (a.0, &a.1, &a.2).cmp(&(b.0, &b.1, &b.2)));
        let vectors: Vec<QVector> = exps
            .iter()
            .map(|(_, v)| {
                keys.iter()
                    .map(|key| {
                        v.iter()
                            .find(|((pmono, alg), _)| *pmono == key.1 && *alg == key.4)
                            .map_or(Rat::ZERO, |(_, c)| c.clone())
                    })
                    .collect()
            })
            .collect();
        let (basis, coordinates) = lattice(&vectors)?;
        let mut atoms: Vec<RationalFunction> = Vec::new();
        for b in &basis {
            // (an ExponentialAtom of the integrand which is a basis element stays:
            // the caller's elements are written with it)
            let kept: Option<&Basic> = exps
                .iter()
                .zip(&vectors)
                .find(|((g, _), vector)| atom_exponent(g).is_some() && *vector == b)
                .map(|((g, _), _)| g);
            if let Some(g) = kept {
                atoms.push(RationalFunction::generator(g));
                continue;
            }
            let mut terms: Vec<Basic> = Vec::new();
            for (q, key) in b.iter().zip(&keys) {
                if *q == Rat::ZERO {
                    continue;
                }
                let mut factors: Vec<Basic> = vec![Basic::from_rational(q.clone())];
                for (parameter, k) in params.iter().zip(&key.1) {
                    if *k != 0 {
                        factors.push(pw(parameter, &int(i64::from(*k)))?);
                    }
                }
                factors.push(key.3.clone());
                terms.push(mul(&factors)?);
            }
            atoms.push(element(&exp(&add(&terms)?)?)?);
        }
        for ((g, _), coords) in exps.iter().zip(&coordinates) {
            let mut value: RationalFunction = RationalFunction::one();
            for (atom, k) in atoms.iter().zip(coords) {
                if *k != Int::ZERO {
                    let k: i64 = i64::try_from(k)
                        .map_err(|_| PolyError::Value(format!("the exponent {} of a constant is too large", k)))?;
                    value = value.mul(&atom.pow(k)?)?;
                }
            }
            if value != RationalFunction::generator(g) {
                rule.push((g.clone(), value));
            }
        }
    }
    // the golden ratio is the algebraic number (1 + sqrt(5))/2
    if gens.contains(&Basic::golden_ratio()) {
        rule.push((Basic::golden_ratio(), element(&golden_ratio_value()?)?));
    }
    if rule.is_empty() {
        return Ok(elements.to_vec());
    }
    elements
        .iter()
        .map(|e| {
            let own: Vec<(Basic, RationalFunction)> =
                rule.iter().filter(|(g, _)| e.gens.contains(g)).cloned().collect();
            e.xreplace(&own)
        })
        .collect()
}

/// `(1 + sqrt(5))/2`.
fn golden_ratio_value() -> PolyResult<Basic> {
    crate::core::mul::div(&add(&[Basic::one(), pw(&int(5), &Basic::half())?])?, &int(2))
}

// ---------------------------------------------------------------------
// the hidden relations of the constants of an integrand

/// A rewriting `kernel -> value` in the order in which it was found.
pub type Rule = Vec<(Basic, Basic)>;

/// `rule[key] = value`.
fn set_rule(rule: &mut Rule, key: Basic, value: Basic) {
    match rule.iter_mut().find(|(k, _)| *k == key) {
        Some(entry) => entry.1 = value,
        None => rule.push((key, value)),
    }
}

/// The value of `key` in the rule.
fn in_rule<'a>(rule: &'a Rule, key: &Basic) -> Option<&'a Basic> {
    rule.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// The numerical kernels of `exprs` and of the generators of `elements` which may
/// be related: the logarithms and the exponentials of numbers, `E`, `pi`, the
/// golden ratio and the [`ExponentialAtom`] (`_constant_kernels`).
fn constant_kernels(exprs: &[Basic], elements: &[RationalFunction]) -> Vec<Basic> {
    let constants: [Basic; 3] = [Basic::e(), Basic::pi(), Basic::golden_ratio()];
    let candidate = |g: &Basic| -> bool {
        atom_exponent(g).is_some()
            || constants.contains(g)
            || (is_fn(g, &[Function::Exp, Function::Log]) && g.free_symbols().is_empty())
    };
    let mut found: Vec<Basic> = Vec::new();
    let mut include = |g: Basic| {
        if !found.contains(&g) {
            found.push(g);
        }
    };
    for e in exprs {
        atoms(e, &|n| is_fn(n, &[Function::Exp, Function::Log]))
            .into_iter()
            .filter(|a| candidate(a))
            .for_each(&mut include);
        constants.iter().filter(|c| e.has(c)).cloned().for_each(&mut include);
        e.free_symbols()
            .into_iter()
            .filter(|s| atom_exponent(s).is_some())
            .for_each(&mut include);
    }
    elements
        .iter()
        .flat_map(|r| &r.gens)
        .filter(|g| candidate(g))
        .cloned()
        .for_each(&mut include);
    found
}

/// The logarithms of rational numbers (times powers of `pi` and a unit) among
/// `kernels` in their normal form, when they are related (linearly dependent over
/// `QQ`, or one with an imaginary part `I*pi` next to `pi`); `None` when they are
/// not (`_log_relations`).
fn log_relations(kernels: &[Basic]) -> PolyResult<Option<Rule>> {
    let mut logs: Vec<(&Basic, LogForm)> = Vec::new();
    for g in kernels {
        if g.is_function(Function::Log) {
            if let Some(form) = log_form(&g.args()[0]) {
                if !form.0.is_empty() || form.1 != Rat::ZERO {
                    logs.push((g, form));
                }
            }
        }
    }
    let mut related: bool = kernels.contains(&Basic::pi()) && logs.iter().any(|(_, form)| form.1 != Rat::ZERO);
    if !related && logs.len() > 1 {
        let keys: BTreeSet<&Int> = logs.iter().flat_map(|(_, form)| form.0.keys()).collect();
        let vectors: Vec<QVector> = logs
            .iter()
            .map(|(_, (exponents, unit))| {
                let mut vector: QVector = keys
                    .iter()
                    .map(|p| exponents.get(*p).cloned().unwrap_or(Rat::ZERO))
                    .collect();
                vector.push(unit.clone());
                vector
            })
            .collect();
        related = lattice(&vectors)?.0.len() < logs.len();
    }
    if !related {
        return Ok(None);
    }
    let mut rule: Rule = Vec::new();
    for (g, form) in &logs {
        let value: Basic = log_value(form)?.as_expr()?;
        if value != **g {
            set_rule(&mut rule, (*g).clone(), value);
        }
    }
    Ok(Some(rule))
}

/// The coordinates of `v` in the basis elements `keys`.
fn dense(v: &ExponentVector, keys: &[(String, MonomialKey, Basic)]) -> QVector {
    keys.iter()
        .map(|(_, key, _)| {
            v.iter()
                .find(|((_, alg), _)| alg == key)
                .map_or(Rat::ZERO, |(_, c)| c.clone())
        })
        .collect()
}

/// The exponentials of algebraic numbers among `kernels` as products of powers of
/// [`ExponentialAtom`] (the exponentials of a basis of the lattice of their
/// exponents, the atoms among `kernels` kept where they are basis elements) when
/// the generators of the field they make (`exp(3/2)` is `exp(1/2)**3` there) are
/// related; empty otherwise (`_exp_relations`).
fn exp_relations(kernels: &[Basic]) -> PolyResult<Rule> {
    let mut exps: Vec<(&Basic, ExponentVector)> = Vec::new();
    let mut generators: Vec<(Basic, ExponentVector)> = Vec::new();
    for g in kernels {
        let Some(beta) = exp_exponent(g).filter(|beta| beta.free_symbols().is_empty()) else {
            continue;
        };
        let algebraic: Option<RationalFunction> = algebraic_number(&beta)?.filter(|a| !a.is_zero());
        let vector: Option<ExponentVector> = exponent_vector(&beta, &[])?.filter(|v| !v.is_empty());
        let (Some(_), Some(vector)) = (algebraic, vector) else {
            continue;
        };
        let base: Basic = if atom_exponent(g).is_some() {
            g.clone()
        } else {
            crate::core::exprtools::decompose_power(g)?.0
        };
        let own: Option<ExponentVector> = match exp_exponent(&base) {
            Some(gamma) => exponent_vector(&gamma, &[])?.filter(|v| !v.is_empty()),
            None => None,
        };
        let own: ExponentVector = own.unwrap_or_else(|| vector.clone());
        exps.push((g, vector));
        match generators.iter_mut().find(|(b, _)| *b == base) {
            Some(entry) => entry.1 = own,
            None => generators.push((base, own)),
        }
    }
    if exps.len() < 2 {
        return Ok(Vec::new());
    }
    let distinct: BTreeSet<MonomialKey> = exps
        .iter()
        .map(|(_, v)| v)
        .chain(generators.iter().map(|(_, v)| v))
        .flatten()
        .map(|((_, alg), _)| alg.clone())
        .collect();
    let mut keys: Vec<(String, MonomialKey, Basic)> = Vec::new();
    for alg in distinct {
        let b: Basic = basis_element(&alg)?;
        keys.push((b.to_string(), alg, b));
    }
    keys.sort_by(|a, b| a.0.cmp(&b.0));
    let of_generators: Vec<QVector> = generators.iter().map(|(_, v)| dense(v, &keys)).collect();
    if lattice(&of_generators)?.0.len() == generators.len() {
        // the generators are the exponentials of linearly independent algebraic
        // numbers: algebraically independent (Lindemann--Weierstrass)
        return Ok(Vec::new());
    }
    let vectors: Vec<QVector> = exps.iter().map(|(_, v)| dense(v, &keys)).collect();
    let (basis, coordinates) = lattice(&vectors)?;
    let mut found: Vec<Basic> = Vec::new();
    for b in &basis {
        let reused: Option<&Basic> = exps
            .iter()
            .zip(&vectors)
            .find(|((g, _), v)| atom_exponent(g).is_some() && *v == b)
            .map(|((g, _), _)| *g);
        if let Some(g) = reused {
            found.push(g.clone());
            continue;
        }
        let mut terms: Vec<Basic> = Vec::new();
        for (q, (_, _, element)) in b.iter().zip(&keys) {
            if *q != Rat::ZERO {
                terms.push(mul(&[Basic::from_rational(q.clone()), element.clone()])?);
            }
        }
        found.push(ExponentialAtom::new(&add(&terms)?).0);
    }
    let mut rule: Rule = Vec::new();
    for ((g, _), coords) in exps.iter().zip(&coordinates) {
        let mut factors: Vec<Basic> = Vec::new();
        for (atom, k) in found.iter().zip(coords) {
            if *k != Int::ZERO {
                factors.push(pw(atom, &Basic::integer(k.clone()))?);
            }
        }
        let value: Basic = mul(&factors)?;
        if value != **g {
            set_rule(&mut rule, (*g).clone(), value);
        }
    }
    Ok(rule)
}

/// `(exp(beta + v), beta, v)`.
type ExpSplit = (Basic, Basic, Basic);
/// `(log(c*u), c, u)`.
type LogSplit = (Basic, Basic, Basic);

/// The exponentials `exp(beta + v)` of the tower with a nonzero algebraic constant
/// part `beta`, as `(exp(beta + v), beta, v)`, and the logarithms `log(c*u)` with a
/// rational content `c != 1` (positive) of their argument, as `(log(c*u), c, u)`:
/// the constants which the construction of the tower takes out of them (`exp(x +
/// 1/2)` is `exp(1/2)*exp(x)`, `log(4*x)` is `log(4) + log(x)`) (`_splits`).
fn splits(exprs: &[Basic], tower: &[Basic]) -> PolyResult<(Vec<ExpSplit>, Vec<LogSplit>)> {
    let mut exps: Vec<ExpSplit> = Vec::new();
    let mut logs: Vec<LogSplit> = Vec::new();
    if tower.is_empty() {
        return Ok((exps, logs));
    }
    for a in exprs
        .iter()
        .flat_map(|e| atoms(e, &|n| is_fn(n, &[Function::Exp, Function::Log])))
    {
        let arg: Basic = a.args()[0].clone();
        if !has_any(&arg, tower) {
            continue;
        }
        if a.is_function(Function::Exp) {
            let (beta, v) = independent_terms(&arg, tower)?;
            if algebraic_number(&beta)?.is_some_and(|number| !number.is_zero()) {
                exps.push((a, beta, v));
            }
            continue;
        }
        let Some(r) = supported(&arg)? else {
            continue;
        };
        let (cn, cd): (Int, Int) = (
            crate::numbers::abs(&r.numer.primitive().0),
            crate::numbers::abs(&r.denom.primitive().0),
        );
        if cn == Int::ZERO || cd == Int::ZERO || cn == cd {
            continue;
        }
        let c: Basic = Basic::from_rational(Rat::from(cn) / Rat::from(cd));
        let u: Basic = mul(&[arg, pw(&c, &int(-1))?])?;
        logs.push((a, c, u));
    }
    Ok((exps, logs))
}

/// The rewriting of the numerical constants of an integrand (the expressions
/// `exprs` and the generators of `elements`) which removes their hidden algebraic
/// relations: the field of the Risch algorithm takes its generators for
/// independent, and `E` next to `exp(1/2)`, or `log(4)` next to `log(2)`, would
/// make `(t - exp(1/2))*(t**2 - E)` square-free. Empty when there is no relation
/// (nothing is rewritten then):
///
/// * related logarithms of rational numbers (and of powers of `pi`) become sums of
///   `log(p)`, `log(pi)` and `I*pi` ([`normalize_constants`]);
/// * related exponentials of algebraic numbers become products of powers of
///   [`ExponentialAtom`] (symbols, since the core would merge `exp(1/2)**2` back
///   into `E`), the exponentials of a basis of the lattice of their exponents;
/// * the golden ratio next to `sqrt(5)` becomes `(1 + sqrt(5))/2`.
///
/// With the generators `tower` of the tower (`x`, `t0`, ...), the constants which
/// its construction takes out of the exponentials and logarithms (`exp(x + 1/2) ==
/// exp(1/2)*exp(x)`, `log(4*x) == log(4) + log(x)`, exact) take part too: those
/// functions are split when their constant is related to others. The caller
/// restores the atoms on backsubstitution ([`constant_value`])
/// (`constant_relations`).
pub fn constant_relations(exprs: &[Basic], elements: &[RationalFunction], tower: &[Basic]) -> PolyResult<Rule> {
    let kernels: Vec<Basic> = constant_kernels(exprs, elements);
    let (exp_splits, log_splits) = splits(exprs, tower)?;
    let mut of_logs: Vec<Basic> = kernels.clone();
    for (_, c, _) in &log_splits {
        of_logs.push(log(c)?);
    }
    let mut rule: Rule = Vec::new();
    if let Some(log_rule) = log_relations(&of_logs)? {
        rule.extend(log_rule.iter().cloned());
        for (node, c, u) in log_splits {
            let lc: Basic = log(&c)?;
            let constant: Basic = in_rule(&log_rule, &lc).cloned().unwrap_or(lc);
            set_rule(&mut rule, node, add(&[constant, log(&u)?])?);
        }
    }
    let mut of_exps: Vec<Basic> = kernels.clone();
    for (_, beta, _) in &exp_splits {
        of_exps.push(exp(beta)?);
    }
    let exp_rule: Rule = exp_relations(&of_exps)?;
    for (g, value) in &exp_rule {
        set_rule(&mut rule, g.clone(), value.clone());
    }
    for (node, beta, v) in exp_splits {
        if let Some(value) = in_rule(&exp_rule, &exp(&beta)?) {
            set_rule(&mut rule, node, mul(&[value.clone(), exp(&v)?])?);
        }
    }
    let root: Basic = pw(&int(5), &Basic::half())?;
    if kernels.contains(&Basic::golden_ratio()) && exprs.iter().any(|e| e.has(&root)) {
        set_rule(&mut rule, Basic::golden_ratio(), golden_ratio_value()?);
    }
    Ok(rule)
}

// ---------------------------------------------------------------------
// linear independence of the monomials of the atoms

/// The kind of a constant generator after the normalization (the answers of
/// `_kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Parameter,
    Algebraic,
    /// A kernel with a parameter in it.
    Generic,
    /// The exponential of an algebraic number.
    Exp,
    /// `pi` or `log(p)`.
    Log,
    /// Another number.
    Opaque,
}

/// The kind of `g`. An [`ExponentialAtom`] is [`Kind::Exp`], and a kernel with
/// atoms in it is the kernel of their values (`_kind`).
fn kind(g: &Basic) -> PolyResult<Kind> {
    if is_algebraic_generator(g) {
        return Ok(Kind::Algebraic);
    }
    if atom_exponent(g).is_some() {
        return Ok(Kind::Exp);
    }
    if g.is_symbol() {
        return Ok(if is_parameter(g) { Kind::Parameter } else { Kind::Opaque });
    }
    let g: &Basic = &constant_value(g)?;
    if !g.free_symbols().is_empty() {
        return Ok(Kind::Generic);
    }
    if matches!(g.head(), Head::Pi) {
        return Ok(Kind::Log);
    }
    if g.is_function(Function::Log) {
        let prime: bool = integer_of(&g.args()[0]).is_some_and(|p| {
            let found: BTreeMap<Int, u64> = primes(&p);
            found.len() == 1 && found.get(&p) == Some(&1)
        });
        return Ok(if prime { Kind::Log } else { Kind::Opaque });
    }
    if let Some(beta) = exp_exponent(g) {
        if algebraic_number(&beta)?.is_some_and(|a| !a.is_zero()) {
            return Ok(Kind::Exp);
        }
    }
    Ok(Kind::Opaque)
}

/// An opaque number known to be transcendental: `a**b` with `a` algebraic (`a !=
/// 0, 1`) and `b` algebraic irrational (Gelfond--Schneider), `exp(pi*alpha)`
/// with `alpha` algebraic and `-I*alpha` irrational (Gelfond--Schneider for
/// `(-1)**(-I*alpha)`), `log(a)` for an algebraic `a != 0, 1`
/// (Hermite--Lindemann) (`_known_transcendental`).
fn known_transcendental(g: &Basic) -> PolyResult<bool> {
    let proper = |a: &RationalFunction| !a.is_zero() && !a.is_one();
    let g: &Basic = &constant_value(g)?;
    if g.is_pow() {
        let (a, b) = (algebraic_number(&g.args()[0])?, algebraic_number(&g.args()[1])?);
        return Ok(matches!((a, b), (Some(a), Some(b)) if proper(&a) && b.as_fraction().is_none()));
    }
    if g.is_function(Function::Log) {
        return Ok(algebraic_number(&g.args()[0])?.is_some_and(|a| proper(&a)));
    }
    if let Some(beta) = exp_exponent(g) {
        let alpha: Basic = mul(&[beta, pw(&Basic::pi(), &int(-1))?])?;
        return Ok(match algebraic_number(&alpha)? {
            Some(alpha) => {
                !alpha.is_zero()
                    && alpha
                        .mul(&RationalFunction::imaginary_unit().neg())?
                        .as_fraction()
                        .is_none()
            }
            None => false,
        });
    }
    Ok(false)
}

/// `None` when the numbers `monomials` (monomials in the exponential,
/// logarithmic and opaque atoms of the normal form, each given as the set of its
/// `(atom, exponent)`) are proved linearly independent over the algebraic
/// numbers (by Schanuel's conjecture too, under `settings().assume_schanuel`, on
/// by default), otherwise the reason why that is not known
/// (`independence_obstacle`).
pub fn independence_obstacle(monomials: &[MonomialKey]) -> PolyResult<Option<String>> {
    let mut ms: Vec<MonomialKey> = Vec::new();
    for m in monomials {
        if !ms.contains(m) {
            ms.push(m.clone());
        }
    }
    if ms.len() <= 1 {
        return Ok(None);
    }
    let obstacle: Option<String> = proved_obstacle(&ms)?;
    if obstacle.is_none() || !crate::settings::settings().assume_schanuel {
        return Ok(obstacle);
    }
    if schanuel_independent(&ms)? {
        count_schanuel_use();
        return Ok(None);
    }
    Ok(obstacle)
}

thread_local! {
    /// The number of the decisions taken by Schanuel's conjecture under
    /// `settings().assume_schanuel` (and by the assumption on `EulerGamma` and
    /// `Catalan` under `settings().assume_gamma_catalan`)
    /// (`schanuel_uses`; per thread, as the settings are).
    static SCHANUEL_USES: Cell<u64> = const { Cell::new(0) };
}

/// The number of the decisions taken by Schanuel's conjecture so far: a caller
/// compares it before and after a computation to know whether its verdicts depend
/// on the conjecture (`schanuel_uses`).
pub fn schanuel_uses() -> u64 {
    SCHANUEL_USES.with(Cell::get)
}

/// One more decision taken by Schanuel's conjecture (`schanuel_uses += 1` of the callers
/// in Python).
pub(super) fn count_schanuel_use() {
    SCHANUEL_USES.with(|uses| uses.set(uses.get() + 1));
}

/// The check of an answer `elementary + nonelementary` of the Risch algorithm for
/// the integral of `f` found with Schanuel's conjecture ([`schanuel_uses`] grew from
/// `uses_before`): the elementary part must differentiate to `f` minus the integrand
/// of the nonelementary part ([`crate::integrals::indefinite::is_antiderivative`]),
/// so that the antiderivatives returned do not depend on the conjecture, only the
/// verdicts "nonelementary" do. `NotImplementedError` when the check fails or decides
/// nothing; nothing to do when the conjecture was not used (`uses_before` equal to
/// the count) (`check_under_schanuel`).
pub fn check_under_schanuel(
    f: &Basic,
    x: &Basic,
    uses_before: Option<u64>,
    elementary: &Basic,
    nonelementary: &Basic,
) -> PolyResult<()> {
    // (`None`, a count which is never reached, checks the answer always: Python's -1)
    if uses_before == Some(schanuel_uses()) {
        return Ok(());
    }
    let remainder: Basic = if matches!(nonelementary.head(), Head::NonElementaryIntegral) {
        nonelementary.args()[0].clone()
    } else if *nonelementary == Basic::zero() {
        Basic::zero()
    } else {
        return Err(PolyError::NotImplemented(format!(
            "The nonelementary part {} was not understood.",
            nonelementary
        )));
    };
    let integrand: Basic = add(&[f.clone(), mul(&[int(-1), remainder])?])?;
    if crate::integrals::indefinite::is_antiderivative(elementary, &integrand, x, &[])? != Some(true) {
        return Err(PolyError::NotImplemented(format!(
            "The antiderivative {} of {}, found with Schanuel's conjecture, failed the check by differentiation.",
            elementary, integrand
        )));
    }
    Ok(())
}

/// `EulerGamma` and `Catalan` when `settings().assume_gamma_catalan` is on:
/// transcendental numbers algebraically independent of all the other constants (an
/// assumption of its own, beyond Schanuel's conjecture; off by default, and then
/// they are no atom of the conjecture, so the monomials with them are not decided)
/// (`_assumed_transcendental`).
fn assumed_transcendental(g: &Basic) -> bool {
    crate::settings::settings().assume_gamma_catalan && matches!(g.head(), Head::EulerGamma | Head::Catalan)
}

/// The atoms which Schanuel's conjecture makes algebraically independent over the
/// algebraic numbers: the exponential atoms (the exponentials of a basis over `ZZ`
/// of the lattice of the algebraic exponents), `pi`, the `log(p)` for the primes
/// `p`, and `log(pi)` (`_schanuel_atom`).
pub(super) fn schanuel_atom(g: &Basic) -> PolyResult<bool> {
    Ok(matches!(kind(g)?, Kind::Exp | Kind::Log) || *g == log(&Basic::pi())?)
}

/// Whether the distinct monomials `ms` are linearly independent over the algebraic
/// numbers under Schanuel's conjecture and the assumption on `EulerGamma` and
/// `Catalan`.
///
/// Schanuel's conjecture: if `z_1, ..., z_n` are linearly independent over `QQ`, then
/// `QQ(z_1, ..., z_n, exp(z_1), ..., exp(z_n))` has transcendence degree at least
/// `n`. Take the `z` the exponents `gamma_i` of the exponential atoms (algebraic, a
/// lattice basis), the `log(p)`, `I*pi` and `log(pi)`: they are linearly independent
/// over `QQ` (Baker's theorem for the first three kinds; a relation with `log(pi)`
/// would make `pi` algebraic over `QQ(exp(gamma))` for an algebraic `gamma`, which
/// the conjecture for `gamma, I*pi` excludes), and the field is
/// `QQbar(exp(gamma_i), log(p), pi, log(pi))`: these are then algebraically
/// independent, so their distinct monomials are linearly independent over `QQbar`.
/// `EulerGamma` and `Catalan` are taken to be independent of everything: the
/// monomials are grouped by their powers of them, each group decided apart
/// (`_schanuel_independent`).
fn schanuel_independent(ms: &[MonomialKey]) -> PolyResult<bool> {
    if ms.iter().flatten().any(|(g, _)| assumed_transcendental(g)) {
        let mut groups: BTreeMap<MonomialKey, Vec<MonomialKey>> = BTreeMap::new();
        for m in ms {
            let (key, rest): (MonomialKey, MonomialKey) =
                m.iter().cloned().partition(|(g, _)| assumed_transcendental(g));
            groups.entry(key).or_default().push(rest);
        }
        for rest in groups.values() {
            if rest.len() > 1 && proved_obstacle(rest)?.is_some() && !schanuel_independent(rest)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    for (g, _) in ms.iter().flatten() {
        if !schanuel_atom(g)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// [`independence_obstacle`] by the theorems only (the distinct monomials `ms`, at
/// least two) (`_proved_obstacle`).
fn proved_obstacle(ms: &[MonomialKey]) -> PolyResult<Option<String>> {
    let names = || -> PolyResult<String> {
        let mut found: Vec<String> = ms
            .iter()
            .map(|m| Ok(constant_value(&basis_element(m)?)?.to_string()))
            .collect::<PolyResult<_>>()?;
        found.sort();
        Ok(found.join(", "))
    };
    let mut kinds: BTreeMap<Basic, Kind> = BTreeMap::new();
    for (g, _) in ms.iter().flat_map(|m| m.iter()) {
        if !kinds.contains_key(g) {
            kinds.insert(g.clone(), kind(g)?);
        }
    }
    let opaque: Vec<&Basic> = kinds
        .iter()
        .filter(|(_, k)| **k == Kind::Opaque)
        .map(|(g, _)| g)
        .collect();
    if !opaque.is_empty() {
        if opaque.len() == 1 && kinds.len() == 1 {
            if known_transcendental(opaque[0])? {
                // the powers of a transcendental number
                return Ok(None);
            }
            return Ok(Some(format!("the irrationality of {} is not known", opaque[0])));
        }
        return Ok(Some(format!(
            "the linear independence of {} over QQ is not known",
            names()?
        )));
    }
    let part = |m: &MonomialKey, wanted: Kind| -> MonomialKey {
        m.iter()
            .filter(|(g, _)| kinds.get(g) == Some(&wanted))
            .cloned()
            .collect()
    };
    let exp_parts: BTreeSet<MonomialKey> = ms.iter().map(|m| part(m, Kind::Exp)).collect();
    let log_parts: Vec<MonomialKey> = ms.iter().map(|m| part(m, Kind::Log)).collect();
    if log_parts.iter().all(|p| *p == log_parts[0]) {
        // Lindemann--Weierstrass: distinct exponents (the exponential atoms are
        // the exponentials of a basis of a lattice), one common nonzero factor
        return Ok(None);
    }
    if exp_parts.len() == 1 {
        let atoms: BTreeSet<&Basic> = log_parts.iter().flatten().map(|(g, _)| g).collect();
        if atoms.len() == 1 {
            // the powers of pi or of log(p) (Lindemann, Hermite--Lindemann)
            return Ok(None);
        }
        let power = |p: &MonomialKey, g: &Basic| -> u32 { p.iter().find(|(h, _)| h == g).map_or(0, |(_, k)| *k) };
        let common = |g: &Basic| -> u32 { log_parts.iter().map(|p| power(p, g)).min().unwrap_or(0) };
        if log_parts
            .iter()
            .all(|p| p.iter().map(|(g, k)| k - common(g)).sum::<u32>() <= 1)
        {
            // Baker: 1, pi and the log(p) are linearly independent over QQbar
            return Ok(None);
        }
        return Ok(Some(format!(
            "the linear independence of {} over QQ is not known (Baker's theorem covers linear forms in logarithms only)",
            names()?
        )));
    }
    Ok(Some(format!(
        "the linear independence of {} over QQ is not known (no theorem covers exponentials and logarithms together)",
        names()?
    )))
}

/// An exponential of a polynomial in the parameters (the exponential atoms of
/// the lattice of [`normalize_constants`] with a parameter coordinate)
/// (`_is_generic_exp`).
fn is_generic_exp(g: &Basic) -> PolyResult<bool> {
    let Some(beta) = exp_exponent(g) else {
        return Ok(false);
    };
    let free: BTreeSet<Basic> = beta.free_symbols();
    if free.is_empty() || !free.iter().all(is_parameter) {
        return Ok(false);
    }
    Ok(exponent_vector(&beta, &sorted_by_name(free))?.is_some())
}

/// `None` when the kernels of `gens` with a parameter in them are algebraically
/// independent over the numbers and the parameters (as functions of generic
/// parameters), otherwise the reason why that is not known: the exponentials of
/// polynomials in the parameters, normalized (a lattice basis of their
/// exponents, Ax's theorem), and at most one other kernel, a logarithm or alone
/// (`sin(y)` and `exp(I*y)` are algebraically dependent, `log(y)` and `log(2*y)`
/// too) (`generic_obstacle`).
pub fn generic_obstacle(gens: &[Basic]) -> PolyResult<Option<String>> {
    let mut kernels: Vec<&Basic> = Vec::new();
    for g in gens {
        if !kernels.contains(&g) && kind(g)? == Kind::Generic {
            kernels.push(g);
        }
    }
    let mut others: Vec<&Basic> = Vec::new();
    for g in &kernels {
        if !is_generic_exp(g)? {
            others.push(g);
        }
    }
    if others.is_empty() || (others.len() == 1 && (others[0].is_function(Function::Log) || kernels.len() == 1)) {
        return Ok(None);
    }
    let names: Vec<String> = others.iter().map(|g| g.to_string()).collect();
    Ok(Some(format!(
        "the functions {} of the parameters may be algebraically dependent",
        names.join(", ")
    )))
}

/// The gcd of the polynomials `polys` (elements whose denominators are rational)
/// over `QQ(I, sqrt(2), ...)`, when it is not a number; `None` otherwise or when
/// it cannot be computed (`_common_factor`).
fn common_factor(polys: &[RationalFunction]) -> PolyResult<Option<RationalFunction>> {
    let exprs: Vec<Basic> = polys
        .iter()
        .map(|p| p.numerator()?.as_expr())
        .collect::<PolyResult<_>>()?;
    if exprs.len() < 2 {
        return Ok(None);
    }
    let found: BTreeSet<Basic> = polys
        .iter()
        .flat_map(|p| &p.gens)
        .filter(|g| is_algebraic_generator(g))
        .cloned()
        .collect();
    let algebraic: Vec<Basic> = sorted_by_name(found);
    let mut g: Basic = exprs[0].clone();
    for e in &exprs[1..] {
        let next: PolyResult<Basic> = if algebraic.is_empty() {
            crate::polys::polytools::gcd_expr(&g, e, &[])
        } else {
            crate::polys::numberfieldpolys::ext_gcd_expr(&g, e, &[], &algebraic, true)
        };
        g = match next {
            Ok(next) => next,
            Err(PolyError::Polys(
                PolysErrorKind::CoercionFailed | PolysErrorKind::PolynomialError | PolysErrorKind::NotWellOriented,
                _,
            )) => return Ok(None),
            Err(error) => return Err(error),
        };
    }
    Ok(supported(&g)?.filter(|r| !r.is_zero() && !r.gens.iter().all(is_algebraic_generator)))
}

/// The equations over `QQ` equivalent to `Sum(row[j]*c_j) == rhs` for rational
/// `c_j`, the entries constants: the coefficients of the monomials of the
/// constants in their normal form, once the denominators are cleared, when those
/// monomials are proved linearly independent ([`independence_obstacle`]);
/// `NotImplementedError` otherwise (`rational_equations`).
pub fn rational_equations(row: &[RationalFunction], rhs: &RationalFunction) -> PolyResult<Vec<(QVector, Rat)>> {
    let n: usize = row.len();
    let mut entries: Vec<RationalFunction> = row.to_vec();
    entries.push(rhs.clone());
    let entries: Vec<RationalFunction> = normalize_constants(&entries, &[])?;
    let mut d: RationalFunction = RationalFunction::one();
    for e in entries.iter().filter(|e| !e.is_zero()) {
        let den: RationalFunction = e.mul(&d)?.denominator()?;
        if !den.is_rational() {
            d = d.mul(&den)?;
        }
    }
    // the common factor of the numerators divided out: the canonical form
    // rationalizes the denominators (c*(log(2) + I*pi) == log(2) is given as c ==
    // log(2)*(log(2) - I*pi)/(log(2)**2 + pi**2)), which would raise the degree of
    // the monomials
    let numerators: Vec<RationalFunction> = entries
        .iter()
        .filter(|e| !e.is_zero())
        .map(|e| e.mul(&d))
        .collect::<PolyResult<_>>()?;
    if let Some(g) = common_factor(&numerators)? {
        d = d.div(&g)?;
    }
    let mut groups: Vec<(MonomialKey, QVector)> = Vec::new();
    for (j, e) in entries.iter().enumerate() {
        if e.is_zero() {
            continue;
        }
        let s: RationalFunction = e.mul(&d)?;
        let Some(dq) = s.denominator()?.as_fraction() else {
            // D*e is a polynomial by construction (its denominator is a rational
            // number): this cannot happen
            return Err(PolyError::Value(
                "a common denominator of the constants was not found".to_string(),
            ));
        };
        for (m, c) in s.numer.terms.iter() {
            let key: MonomialKey = monomial_key(&s, m);
            let position: usize = match groups.iter().position(|(k, _)| *k == key) {
                Some(position) => position,
                None => {
                    groups.push((key, vec![Rat::ZERO; n + 1]));
                    groups.len() - 1
                }
            };
            let vector: &mut QVector = &mut groups[position].1;
            vector[j] = &vector[j] + Rat::from(c.clone()) / &dq;
        }
    }
    groups.retain(|(_, vector)| vector.iter().any(|q| *q != Rat::ZERO));
    let mut kernel_parts: Vec<MonomialKey> = Vec::new();
    for (key, _) in &groups {
        let mut part: MonomialKey = BTreeSet::new();
        for (g, k) in key {
            if matches!(kind(g)?, Kind::Exp | Kind::Log | Kind::Opaque) {
                part.insert((g.clone(), *k));
            }
        }
        kernel_parts.push(part);
    }
    let gens: Vec<Basic> = groups.iter().flat_map(|(key, _)| key).map(|(g, _)| g.clone()).collect();
    let obstacle: Option<String> = match generic_obstacle(&gens)? {
        Some(obstacle) => Some(obstacle),
        None => independence_obstacle(&kernel_parts)?,
    };
    if let Some(obstacle) = obstacle {
        let kernels: BTreeSet<String> = kernel_parts
            .iter()
            .flatten()
            .map(|(g, _)| Ok(constant_value(g)?.to_string()))
            .collect::<PolyResult<_>>()?;
        let kernels: Vec<String> = kernels.into_iter().collect();
        return Err(PolyError::NotImplemented(format!(
            "Deciding whether the constants {} are linearly dependent over QQ: {}.",
            kernels.join(", "),
            obstacle
        )));
    }
    Ok(groups
        .into_iter()
        .map(|(_, mut vector)| {
            let last: Rat = vector.pop().unwrap_or(Rat::ZERO);
            (vector, last)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(e: &Basic) -> RationalFunction {
        element(e).unwrap()
    }

    #[test]
    fn hermite_normal_forms() {
        let q = |p: i64, d: i64| Rat::from(Int::from(p)) / Rat::from(Int::from(d));
        // the lattice of 1/2 and 1/3 is that of 1/6
        let (basis, coordinates) = lattice(&[vec![q(1, 2)], vec![q(-1, 3)]]).unwrap();
        assert_eq!(basis, vec![vec![q(1, 6)]]);
        assert_eq!(coordinates, vec![vec![Int::from(3)], vec![Int::from(-2)]]);
        let (basis, coordinates) = lattice(&[vec![q(2, 1), q(1, 1)], vec![q(1, 1), q(0, 1)]]).unwrap();
        assert_eq!(basis, vec![vec![q(1, 1), q(0, 1)], vec![q(0, 1), q(1, 1)]]);
        assert_eq!(
            coordinates,
            vec![vec![Int::from(2), Int::from(1)], vec![Int::from(1), Int::from(0)]]
        );
    }

    #[test]
    fn logarithms_of_rationals() {
        let l = |n: i64| log(&int(n)).unwrap();
        let found = normalize_constants(&[r(&l(4)), r(&l(6))], &[]).unwrap();
        let two: RationalFunction = r(&l(2));
        assert_eq!(found[0], two.add(&two).unwrap());
        assert_eq!(found[1], two.add(&r(&l(3))).unwrap());
        // log(4) == c*log(2)
        assert_eq!(
            rational_equations(&[two], &r(&l(4))).unwrap(),
            vec![(vec![Rat::ONE], Rat::from(Int::from(2)))]
        );
        // c*pi == E: c == 0 and 0 == 1 by Schanuel's conjecture, refused without it
        let (pi, e) = (r(&Basic::pi()), r(&Basic::e()));
        let found = rational_equations(std::slice::from_ref(&pi), &e).unwrap();
        assert_eq!(found.len(), 2);
        assert!(found.contains(&(vec![Rat::ONE], Rat::ZERO)));
        assert!(found.contains(&(vec![Rat::ZERO], Rat::ONE)));
        let _off = crate::settings::configure(&crate::settings::Changes {
            assume_schanuel: Some(false),
            ..Default::default()
        })
        .unwrap();
        assert!(rational_equations(&[pi], &e).is_err());
    }

    #[test]
    fn obstacles() {
        let key = |atoms: &[(Basic, u32)]| -> MonomialKey { atoms.iter().cloned().collect() };
        let two: Basic = log(&int(2)).unwrap();
        // Baker
        assert_eq!(
            independence_obstacle(&[key(&[]), key(&[(two, 1)]), key(&[(Basic::pi(), 1)])]).unwrap(),
            None
        );
        // Schanuel's conjecture, by default
        let open: [MonomialKey; 3] = [key(&[]), key(&[(Basic::e(), 1)]), key(&[(Basic::pi(), 1)])];
        assert_eq!(independence_obstacle(&open).unwrap(), None);
        let _off = crate::settings::configure(&crate::settings::Changes {
            assume_schanuel: Some(false),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            independence_obstacle(&open).unwrap(),
            Some(
                "the linear independence of 1, E, pi over QQ is not known (no theorem covers exponentials and \
                 logarithms together)"
                    .to_string()
            )
        );
    }

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    /// The integral of each `f`, with what is wrong about it: an error, or not an
    /// elementary antiderivative by the derivative.
    fn wrong_integrals(integrands: &[&str]) -> Vec<String> {
        let x: Basic = parse("x");
        let mut wrong: Vec<String> = Vec::new();
        for f in integrands {
            let integrand: Basic = parse(f);
            let found =
                super::super::risch::risch_integrate(&integrand, &x, None, "log", None, "piecewise").and_then(|g| {
                    let checked = crate::integrals::indefinite::is_antiderivative(&g, &integrand, &x, &[])?;
                    Ok((g, checked))
                });
            match found {
                Ok((_, Some(true))) => {}
                other => wrong.push(format!("{}: {:?}", f, other.map(|(g, c)| (g.to_string(), c)))),
            }
        }
        wrong
    }

    // (`integrals/risch/tests/test_round30_C1.py`)
    #[test]
    fn powers_with_constant_exponents() {
        let wrong: Vec<String> = wrong_integrals(&[
            "x**pi",
            "x**log(2)",
            "x**y",
            "x**sqrt(2)*log(x)",
            "x**(1 + I)",
            "(x + 1)**pi*x",
            "x**pi/((x**pi + 1)*x)",
            "log(x)**pi/x",
            "exp(x)**pi",
            "(x**2)**pi",
            "x**pi*(2*x)**pi",
            "x**(log(4)/log(2))",
            "log(x**y)",
        ]);
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn hidden_relations() {
        let wrong: Vec<String> = wrong_integrals(&[
            "exp(x)/((exp(x) - exp(1/2))*(exp(2*x) - E))",
            "1/((exp(x) - E)*(exp(x/2) - exp(1/2)))",
            "1/(x*(log(x) - log(4))*(log(x) - 2*log(2)))",
            "4**x/(2**x*log(4) - 2*log(2))",
            "1/(x*(log(4*x) - 2*log(2))*log(x))",
            "1/((exp(x + 1/2) - E)*(exp(2*x) - E))",
            "GoldenRatio/((x - GoldenRatio)*(x - (1 + sqrt(5))/2))",
        ]);
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        let rule: Rule = constant_relations(&[parse("E + exp(3/2)")], &[], &[]).unwrap();
        let value: &Basic = in_rule(&rule, &Basic::e()).unwrap();
        assert_eq!(constant_value(value).unwrap(), Basic::e());
        assert_ne!(*value, Basic::e());
        assert!(constant_relations(&[parse("log(5) + log(6)")], &[], &[])
            .unwrap()
            .is_empty());
    }

    #[test]
    fn schanuel_conjecture() {
        let decided: [&str; 3] = [
            "exp(pi*x) + exp(E*x)",
            "exp(x*log(2)**2) + exp(x*log(3))",
            "pi**x + E**x",
        ];
        // (the conjecture says nothing about Euler's and Catalan's constants)
        let beyond: [&str; 3] = ["exp(EulerGamma*x) + exp(x)", "exp(Catalan*x) + exp(x)", "x**EulerGamma"];
        let configured = |schanuel: bool, gamma_catalan: bool| {
            crate::settings::configure(&crate::settings::Changes {
                assume_schanuel: Some(schanuel),
                assume_gamma_catalan: Some(gamma_catalan),
                ..Default::default()
            })
            .unwrap()
        };
        let before: u64 = schanuel_uses();
        let wrong: Vec<String> = wrong_integrals(&decided);
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        assert!(schanuel_uses() > before);
        assert_eq!(wrong_integrals(&beyond).len(), beyond.len());
        {
            let _off = configured(false, true);
            assert_eq!(wrong_integrals(&decided).len(), decided.len());
            assert_eq!(wrong_integrals(&beyond).len(), beyond.len());
        }
        let _both = configured(true, true);
        let wrong: Vec<String> = wrong_integrals(&beyond);
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
