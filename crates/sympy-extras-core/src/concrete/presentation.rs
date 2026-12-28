//! Port of `sympy_extras/concrete/presentation.py`: the closed forms of sums
//! written with factorials and binomials (not in SymPy).
//!
//! The hypergeometric method of summation gives its values as quotients of gamma
//! functions (Gauss's theorem and its relatives): the sum of `binomial(n, k)**2`
//! from 0 to `n` comes out as `gamma(2*n + 1)/gamma(n + 1)**2`.
//! [`combinatorial_form`] writes such a value with factorials and binomials where
//! their arguments are integers, `binomial(2*n, n)`, without changing it
//! anywhere.
//!
//! In each product of the expression (the terms of a sum, the branches of a
//! `Piecewise` one by one; not inside the arguments of other functions):
//!
//! - `gamma(u)` with `u - 1` a nonnegative integer is `factorial(u - 1)`;
//! - `gamma(m + 1/2)` with `m` an integer of known sign is
//!   `factorial(2*m)*sqrt(pi)/(4**m*factorial(m))` for `m >= 0` and
//!   `(-4)**j*factorial(j)*sqrt(pi)/factorial(2*j)` for `m = -j <= 0` (the
//!   duplication formula at the half-integers, DLMF 5.5.5, 5.5.6);
//! - `binomial(a, b)` with `a`, `b` and `a - b` nonnegative integers is
//!   `factorial(a)/(factorial(b)*factorial(a - b))`;
//! - `RisingFactorial(x, j)`, `j` a nonnegative integer, is `(x + j - 1)!/(x -
//!   1)!` for an integer `x >= 1`, `(-1)**j*(-x)!/(-x - j)!` for an integer `x <=
//!   1 - j` (all its factors at most 0) and `gamma(x + j)/gamma(x)` by the rule
//!   above for a half-integer `x` (the rising factorials of the Chu-Vandermonde
//!   identity);
//! - the factorials are then gathered into binomials: `A!/(B!*C!)` with `A = B +
//!   C` is `binomial(A, B)`, a factorial `(C + j)!` of the denominator first
//!   written `C!*(C + 1)*...*(C + j)` where `C` is needed (`j` an integer, `|j| <=
//!   3`).
//!
//! The rewritten product is kept when it has no more gamma functions,
//! factorials, binomials and rising factorials (counted once per argument) than
//! the product with only the first rule applied; otherwise that one is kept
//! (`gamma(n + 1/2)` alone stays, `gamma(n + 1/2)/(sqrt(pi)*gamma(n + 1))` is
//! `binomial(2*n, n)/4**n`).
//!
//! Not SymPy's: SymPy leaves the gamma functions; its `combsimp` gives the same
//! forms where they are defined, but cancels the poles too (`gamma(n)/gamma(n)`
//! is 1 for every `n`), which can make a closed form defined where it is not the
//! sum.
//!
//! **Why the values do not change.** Every factorial written or combined has an
//! argument known to be a nonnegative integer, from the assumptions of its
//! symbols: it is a finite nonzero number, the identities above hold exactly, and
//! no pole is removed or added (a `gamma` whose argument may be a nonpositive
//! integer stays, so that the cases of the isolated values of the parameters are
//! found as before). Within a branch of a `Piecewise` its condition adds facts: a
//! conjunct `L >= c` (or `L > c`, `L <= c`, `L < c`) with `L` linear in symbols
//! which are integers, integer coefficients, is used by writing a symbol `s` of
//! `L` with coefficient `1` or `-1` as the solution of `L = c + d`, `d` a new
//! nonnegative integer, and `d` as `L - c` afterwards: in the branch of the sum of
//! `binomial(n, k)**2` for an integer `n` whose condition is `n >= 0` the value is
//! `binomial(2*n, n)`.

#![allow(clippy::mutable_key_type)]

use std::collections::{HashMap, HashSet};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_base_exp, as_coeff_mul, factors_of, is_true, terms_of};
use crate::core::function::{expand_method as expand, xreplace_evaluated};
use crate::core::sorting::sort_key;
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::combinatorial::factorials::{binomial, factorial};
use crate::integrals::expression::ex;
use crate::numbers::Int;

type R = PolyResult<Basic>;

/// The factorials of a product: the arguments with their exponents, in the
/// order in which they are found (`dict[Expr, int]`).
type Atoms = Vec<(Basic, i64)>;

/// The largest shift `j` of a factorial `(C + j)!` written as `C!` times a
/// polynomial to complete a binomial (`_SHIFT`).
const SHIFT: i64 = 3;

fn product_of(factors: &[Basic]) -> R {
    crate::core::mul::mul(factors)
}

/// The value of an integer (`Integer.p`), `None` for another expression and an
/// integer out of the range of the exponents.
fn small_integer(e: &Basic) -> Option<i64> {
    let value = e.as_rational().filter(|v| v.is_int())?;
    i64::try_from(&crate::numbers::numer(value)).ok()
}

/// `e` with its quotients of gamma functions at integers written with factorials
/// and binomials, without changing its value (see the module documentation for
/// the rules and why they are exact); the branches of a `Piecewise` are
/// rewritten each under the facts of its condition (`combinatorial_form`).
pub fn combinatorial_form(e: &Basic) -> R {
    if !matches!(e.head(), Head::Piecewise) {
        return present(e);
    }
    let pairs: Vec<(Basic, Basic)> = e
        .args()
        .iter()
        .map(|pair| {
            let (value, condition) = (&pair.args()[0], &pair.args()[1]);
            Ok((under_condition(value, condition)?, condition.clone()))
        })
        .collect::<PolyResult<_>>()?;
    crate::functions::elementary::piecewise::piecewise(&pairs)
}

/// The rules in the products of `e`: its terms, its factors (`_present`).
fn present(e: &Basic) -> R {
    if matches!(e.head(), Head::Piecewise) {
        return combinatorial_form(e);
    }
    if e.is_add() {
        let terms: Vec<Basic> = e.args().iter().map(present).collect::<PolyResult<_>>()?;
        return crate::core::add::add(&terms);
    }
    if e.is_mul() || e.is_pow() || is_combinatorial(e) {
        return product(e);
    }
    Ok(e.clone())
}

/// `_is_combinatorial`.
fn is_combinatorial(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(Function::Gamma | Function::Factorial | Function::Binomial | Function::RisingFactorial)
    )
}

/// The number of different gamma functions, factorials and binomials in the
/// product `e` (`_cost`).
fn cost(e: &Basic) -> PolyResult<usize> {
    let mut bases: HashSet<Basic> = HashSet::new();
    for factor in factors_of(e) {
        let (base, _) = as_base_exp(&factor)?;
        if is_combinatorial(&base) {
            bases.insert(base);
        }
    }
    Ok(bases.len())
}

/// Whether `e` is known to be a nonnegative integer: by its facts, or as an
/// integer plus a combination with positive integer coefficients of symbols
/// which are nonnegative (or positive) integers (`m + n - 1` for positive `n`
/// and nonnegative `m`) (`_known_nonnegative`).
fn known_nonnegative(e: &Basic) -> PolyResult<bool> {
    if !is_true(e, Predicate::integer) {
        return Ok(false);
    }
    if is_true(e, Predicate::nonnegative) {
        return Ok(true);
    }
    let integer = |c: &Basic| -> Option<Int> { c.as_rational().filter(|v| v.is_int()).map(crate::numbers::numer) };
    let mut low: Int = Int::ZERO;
    for term in terms_of(&expand(e)?) {
        if let Some(value) = integer(&term) {
            low += value;
            continue;
        }
        let (coefficient, rest) = as_coeff_mul(&term);
        let Some(coefficient) = integer(&coefficient).filter(|c| *c > Int::ZERO) else {
            return Ok(false);
        };
        if !rest.is_symbol() || !is_true(&rest, Predicate::integer) {
            return Ok(false);
        }
        if is_true(&rest, Predicate::positive) {
            low += coefficient;
        } else if !is_true(&rest, Predicate::nonnegative) {
            return Ok(false);
        }
    }
    Ok(low >= Int::ZERO)
}

/// A combinatorial function as `(-1)**sign` times `factor` times the product of
/// the factorials `atoms`.
struct Factorials {
    factor: Basic,
    sign: Basic,
    atoms: Atoms,
}

impl Factorials {
    fn of(atoms: Atoms) -> Factorials {
        Factorials {
            factor: Basic::one(),
            sign: Basic::zero(),
            atoms,
        }
    }
}

/// `base` (a gamma function, a factorial or a binomial) as `(-1)**s` times a
/// factor free of them times a product of factorials of nonnegative integers;
/// `None` when no rule applies. The sign is apart: `(-1)**s` is its own inverse
/// for an integer `s`, and `(-1)**j*4**j` would be `(-4)**j`, which does not
/// cancel with `4**j` (`_as_factorials`).
fn as_factorials(base: &Basic) -> PolyResult<Option<Factorials>> {
    if !is_combinatorial(base) {
        return Ok(None);
    }
    let args: &[Basic] = base.args();
    if base.is_function(Function::Factorial) {
        let u: Basic = expand(&args[0])?;
        return Ok(known_nonnegative(&u)?.then(|| Factorials::of(vec![(u, 1)])));
    }
    if base.is_function(Function::Gamma) {
        let u: &Basic = &args[0];
        let v: Basic = expand(&(ex(u) - 1).get()?)?;
        if known_nonnegative(&v)? {
            return Ok(Some(Factorials::of(vec![(v, 1)])));
        }
        let m: Basic = expand(&(ex(u) - Basic::half()).get()?)?;
        if !is_true(&m, Predicate::integer) {
            return Ok(None);
        }
        let root = || ex(Basic::pi()).pow(Basic::half());
        if known_nonnegative(&m)? {
            // gamma(m + 1/2) = (2*m)!*sqrt(pi)/(4**m*m!)
            return Ok(Some(Factorials {
                factor: (root() / ex(4).pow(&m)).get()?,
                sign: Basic::zero(),
                atoms: counted(vec![(expand(&(ex(2) * &m).get()?)?, 1), (m, -1)]),
            }));
        }
        let j: Basic = expand(&(-ex(&m)).get()?)?;
        if known_nonnegative(&j)? {
            // gamma(1/2 - j) = (-1)**j*4**j*j!*sqrt(pi)/(2*j)!
            return Ok(Some(Factorials {
                factor: (ex(4).pow(&j) * root()).get()?,
                sign: j.clone(),
                atoms: counted(vec![(j.clone(), 1), (expand(&(ex(2) * &j).get()?)?, -1)]),
            }));
        }
        return Ok(None);
    }
    let (a, b): (Basic, Basic) = (expand(&args[0])?, expand(&args[1])?);
    if base.is_function(Function::RisingFactorial) {
        return rising_as_factorials(&a, &b);
    }
    let c: Basic = expand(&(ex(&a) - &b).get()?)?;
    if known_nonnegative(&a)? && known_nonnegative(&b)? && known_nonnegative(&c)? {
        return Ok(Some(Factorials::of(counted(vec![(a, 1), (b, -1), (c, -1)]))));
    }
    Ok(None)
}

/// `RisingFactorial(x, j)`, `j` a nonnegative integer, by [`as_factorials`]:
/// `(x + j - 1)!/(x - 1)!` for `x >= 1`, `(-1)**j*(-x)!/(-x - j)!` when every
/// factor is at most 0 (`x + j <= 1`: `rf(-n, n) = (-1)**n*n!`), `gamma(x +
/// j)/gamma(x)` for a half-integer `x` (`_rising_as_factorials`).
fn rising_as_factorials(x: &Basic, j: &Basic) -> PolyResult<Option<Factorials>> {
    let whole: Option<bool> = crate::core::expr::is(x, Predicate::integer);
    if !known_nonnegative(j)? || whole.is_none() {
        return Ok(None);
    }
    if whole == Some(true) {
        let before: Basic = expand(&(ex(x) - 1).get()?)?;
        if known_nonnegative(&before)? {
            let last: Basic = expand(&(ex(x) + j - 1).get()?)?;
            return Ok(Some(Factorials::of(counted(vec![(last, 1), (before, -1)]))));
        }
        if known_nonnegative(&expand(&(ex(1) - x - j).get()?)?)? {
            let opposite: Basic = expand(&(-ex(x)).get()?)?;
            let rest: Basic = expand(&(-ex(x) - j).get()?)?;
            return Ok(Some(Factorials {
                factor: Basic::one(),
                sign: j.clone(),
                atoms: counted(vec![(opposite, 1), (rest, -1)]),
            }));
        }
        return Ok(None);
    }
    let gamma_node = |u: Basic| Basic::new(Head::Function(Function::Gamma), vec![u]);
    let top: Option<Factorials> = as_factorials(&gamma_node(expand(&(ex(x) + j).get()?)?))?;
    let bottom: Option<Factorials> = as_factorials(&gamma_node(x.clone()))?;
    let (Some(top), Some(bottom)) = (top, bottom) else {
        return Ok(None);
    };
    let mut atoms: Atoms = top.atoms;
    for (u, k) in &bottom.atoms {
        count(&mut atoms, u, -k);
    }
    Ok(Some(Factorials {
        factor: (ex(&top.factor) / &bottom.factor).get()?,
        sign: expand(&(ex(&top.sign) + &bottom.sign).get()?)?,
        atoms,
    }))
}

/// `atoms[u] = atoms.get(u, 0) + k`.
fn count(atoms: &mut Atoms, u: &Basic, k: i64) {
    match atoms.iter_mut().find(|(v, _)| v == u) {
        Some((_, n)) => *n += k,
        None => atoms.push((u.clone(), k)),
    }
}

/// The exponent of `u` among the `atoms` (`atoms[u]`).
fn exponent_of(atoms: &Atoms, u: &Basic) -> i64 {
    atoms.iter().find(|(v, _)| v == u).map_or(0, |(_, k)| *k)
}

/// The arguments of the `atoms` in the canonical order.
fn arguments_in_order(atoms: &Atoms) -> Vec<Basic> {
    let mut found: Vec<Basic> = atoms.iter().map(|(u, _)| u.clone()).collect();
    found.sort_by_cached_key(sort_key);
    found
}

/// `_counted`.
fn counted(pairs: Vec<(Basic, i64)>) -> Atoms {
    let mut found: Atoms = Vec::new();
    for (u, k) in &pairs {
        count(&mut found, u, *k);
    }
    found
}

/// The product `e` with only `gamma(u) = factorial(u - 1)` applied (`_plain`).
fn plain_product(e: &Basic) -> R {
    let mut factors: Vec<Basic> = Vec::new();
    for factor in factors_of(e) {
        let (base, exponent) = as_base_exp(&factor)?;
        if base.is_function(Function::Gamma) {
            let v: Basic = expand(&(ex(&base.args()[0]) - 1).get()?)?;
            if known_nonnegative(&v)? {
                factors.push(ex(factorial(&v)).pow(&exponent).get()?);
                continue;
            }
        }
        factors.push(factor);
    }
    product_of(&factors)
}

/// The rules in the product `e` (`_product`).
fn product(e: &Basic) -> R {
    let mut inner: Vec<Basic> = Vec::new();
    for factor in factors_of(e) {
        let (base, exponent) = as_base_exp(&factor)?;
        inner.push(if base.is_add() || matches!(base.head(), Head::Piecewise) {
            ex(present(&base)).pow(&exponent).get()?
        } else {
            factor
        });
    }
    let e: Basic = product_of(&inner)?;
    let mut others: Vec<Basic> = Vec::new();
    let mut atoms: Atoms = Vec::new();
    let mut sign: Basic = Basic::zero();
    for factor in factors_of(&e) {
        let (base, exponent) = as_base_exp(&factor)?;
        let power: Option<i64> = small_integer(&exponent);
        let converted: Option<Factorials> = if power.is_some() { as_factorials(&base)? } else { None };
        let (Some(converted), Some(power)) = (converted, power) else {
            others.push(factor);
            continue;
        };
        others.push(ex(&converted.factor).pow(&exponent).get()?);
        sign = (ex(&sign) + ex(&converted.sign) * power.abs()).get()?;
        for (u, k) in &converted.atoms {
            count(&mut atoms, u, k * power);
        }
    }
    others.push(ex(-1).pow(&sign).get()?);
    let plain: Basic = plain_product(&e)?;
    if atoms.is_empty() {
        return Ok(plain);
    }
    let binomials: Vec<Basic> = gather_binomials(&mut atoms, &mut others)?;
    gather_quotients(&mut atoms, &mut others)?;
    let mut factors: Vec<Basic> = others;
    for u in arguments_in_order(&atoms) {
        let k: i64 = exponent_of(&atoms, &u);
        if k != 0 {
            factors.push(ex(factorial(&u)).pow(k).get()?);
        }
    }
    factors.extend(binomials);
    let rewritten: Basic = product_of(&factors)?;
    Ok(if cost(&rewritten)? <= cost(&plain)? {
        rewritten
    } else {
        plain
    })
}

/// `(start + 1)*...*(start + j)` to the power `exponent`.
fn consecutive(start: &Basic, j: i64, exponent: i64) -> R {
    let factors: Vec<Basic> = (1..=j).map(|t| (ex(start) + t).get()).collect::<PolyResult<_>>()?;
    ex(product_of(&factors)).pow(exponent).get()
}

/// A binomial `(A!/(B!*D!))**sign`, `D! = (C + shift)!` with `C = A - B`, found
/// by [`gather_binomials`].
struct Gathered {
    score: (i64, usize),
    sign: i64,
    a: Basic,
    b: Basic,
    c: Basic,
    d: Basic,
    shift: i64,
}

/// The binomials gathered from the factorials `atoms` (arguments to exponents,
/// changed in place), the polynomial factors of the shifts appended to `others`:
/// `A!/(B!*C!)` is `binomial(A, B)` and `B!*C!/A!` is `1/binomial(A, B)`
/// (`_binomials`).
fn gather_binomials(atoms: &mut Atoms, others: &mut Vec<Basic>) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    loop {
        let mut best: Option<Gathered> = None;
        let ordered: Vec<Basic> = arguments_in_order(atoms);
        let mut rank: usize = 0;
        for sign in [1, -1] {
            let of_sign = |wanted: i64| -> Vec<Basic> {
                ordered
                    .iter()
                    .filter(|u| wanted * sign * exponent_of(atoms, u) > 0)
                    .cloned()
                    .collect()
            };
            let (tops, bottoms): (Vec<Basic>, Vec<Basic>) = (of_sign(1), of_sign(-1));
            for a in &tops {
                for b in &bottoms {
                    rank += 1;
                    let c: Basic = expand(&(ex(a) - b).get()?)?;
                    for d in &bottoms {
                        if d == b && sign * exponent_of(atoms, b) > -2 {
                            continue;
                        }
                        let shift: Basic = expand(&(ex(d) - &c).get()?)?;
                        let Some(shift) = small_integer(&shift).filter(|j| (-SHIFT..=SHIFT).contains(j)) else {
                            continue;
                        };
                        // (C! must be finite: C is D, or a nonnegative integer whose factorial divides or is divided
                        // by D!)
                        if shift != 0 && !known_nonnegative(&c)? {
                            continue;
                        }
                        let score: (i64, usize) = (shift.abs(), rank);
                        if best.as_ref().map_or(true, |known| score < known.score) {
                            best = Some(Gathered {
                                score,
                                sign,
                                a: a.clone(),
                                b: b.clone(),
                                c: c.clone(),
                                d: d.clone(),
                                shift,
                            });
                        }
                    }
                }
            }
        }
        let Some(Gathered {
            sign,
            a,
            b,
            c,
            d,
            shift,
            ..
        }) = best
        else {
            return Ok(found);
        };
        count(atoms, &a, -sign);
        count(atoms, &b, sign);
        count(atoms, &d, sign);
        if shift > 0 {
            // D! = C!*(C + 1)*...*(C + j), D! to the power -sign
            others.push(consecutive(&c, shift, -sign)?);
        } else if shift < 0 {
            // D! = C!/((D + 1)*...*C)
            others.push(consecutive(&d, -shift, sign)?);
        }
        found.push(ex(binomial(&a, &second(&b, &c)?)).pow(sign).get()?);
    }
}

/// The quotients `(u + j)!/u!` of the factorials `atoms` left (`j` a positive
/// integer, at most [`SHIFT`]) as the polynomials `(u + 1)*...*(u + j)`, appended
/// to `others`: `factorial(n)**2/factorial(n - 1)**2` is `n**2` (`_quotients`).
fn gather_quotients(atoms: &mut Atoms, others: &mut Vec<Basic>) -> PolyResult<()> {
    loop {
        let mut best: Option<(i64, Basic, Basic)> = None;
        let ordered: Vec<Basic> = arguments_in_order(atoms);
        for top in &ordered {
            for bottom in &ordered {
                let (above, below): (i64, i64) = (exponent_of(atoms, top), exponent_of(atoms, bottom));
                if above == 0 || below == 0 || (above > 0) == (below > 0) {
                    continue;
                }
                let shift: Basic = expand(&(ex(top) - bottom).get()?)?;
                let Some(shift) = small_integer(&shift).filter(|j| (1..=SHIFT).contains(j)) else {
                    continue;
                };
                if best.as_ref().map_or(true, |known| shift < known.0) {
                    best = Some((shift, top.clone(), bottom.clone()));
                }
            }
        }
        let Some((j, top, bottom)) = best else {
            return Ok(());
        };
        // top = bottom + j, both nonnegative: top!/bottom! = (bottom + 1)*...*(bottom + j), to the power of the
        // exponent of top
        let (above, below): (i64, i64) = (exponent_of(atoms, &top), exponent_of(atoms, &bottom));
        let power: i64 = above.abs().min(below.abs()) * above.signum();
        count(atoms, &top, -power);
        count(atoms, &bottom, power);
        others.push(consecutive(&bottom, j, power)?);
    }
}

/// The lower argument of `binomial(B + C, .)`: the smaller of `B` and `C` where
/// their difference has a known sign, else the later one in the canonical order
/// (`binomial(m + n, n)`) (`_second`).
fn second(b: &Basic, c: &Basic) -> R {
    let difference: Basic = expand(&(ex(c) - b).get()?)?;
    if is_true(&difference, Predicate::nonnegative) || known_nonnegative(&difference)? {
        return Ok(b.clone());
    }
    if is_true(&difference, Predicate::nonpositive) || known_nonnegative(&expand(&(-ex(&difference)).get()?)?)? {
        return Ok(c.clone());
    }
    Ok(if sort_key(c) > sort_key(b) {
        c.clone()
    } else {
        b.clone()
    })
}

/// `(L, c)` with `relation` equivalent to `L >= c` for `L` a linear form with
/// integer coefficients in symbols which are integers and `c` an integer; `None`
/// for other conditions (`_bound`).
fn bound(relation: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    use crate::functions::elementary::integers::{ceiling, floor};
    let Head::Relational(op) = relation.head() else {
        return Ok(None);
    };
    let (lhs, rhs): (&Basic, &Basic) = (&relation.args()[0], &relation.args()[1]);
    let (larger, smaller, strict): (&Basic, &Basic, bool) = match op {
        RelOp::Ge => (lhs, rhs, false),
        RelOp::Gt => (lhs, rhs, true),
        RelOp::Le => (rhs, lhs, false),
        RelOp::Lt => (rhs, lhs, true),
        _ => return Ok(None),
    };
    let difference: Basic = expand(&(ex(larger) - smaller).get()?)?;
    let mut constant: Basic = Basic::zero();
    let mut linear: Vec<Basic> = Vec::new();
    for term in terms_of(&difference) {
        if term.is_rational_class() {
            constant = (ex(&constant) + &term).get()?;
            continue;
        }
        let (coefficient, rest) = as_coeff_mul(&term);
        if !coefficient.is_integer_value() || !rest.is_symbol() || !is_true(&rest, Predicate::integer) {
            return Ok(None);
        }
        linear.push(term);
    }
    if linear.is_empty() || !constant.is_rational_class() {
        return Ok(None);
    }
    // L + constant >= 0 (> 0): L >= ceiling(-constant) (L >= floor(-constant) + 1)
    let opposite: Basic = (-ex(&constant)).get()?;
    let c: Basic = if strict {
        (ex(floor(&opposite)) + 1).get()?
    } else {
        ceiling(&opposite)?
    };
    if !c.is_integer_value() {
        return Ok(None);
    }
    Ok(Some((crate::core::add::add(&linear)?, c)))
}

/// `e` rewritten where `condition` holds: each bound `L >= c` of the condition
/// with a symbol `s` of coefficient `1` or `-1` in `L` is a new nonnegative
/// integer `d = L - c` with `s` solved for, and `d` is `L - c` again in the
/// result (`_under_condition`).
fn under_condition(e: &Basic, condition: &Basic) -> R {
    let conjuncts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut backward: Vec<(Basic, Basic)> = Vec::new();
    let mut created: HashSet<Basic> = HashSet::new();
    for conjunct in &conjuncts {
        let Some((form, c)) = bound(conjunct)? else {
            continue;
        };
        let current: Basic = expand(&xreplace_evaluated(&form, &forward)?)?;
        let mut terms: Vec<Basic> = terms_of(&current);
        terms.sort_by_cached_key(sort_key);
        let chosen: Option<(Basic, Basic)> = terms.iter().map(as_coeff_mul).find(|(unit, rest)| {
            rest.is_symbol()
                && (!matches!(rest.head(), Head::Dummy(..)) || created.contains(rest))
                && (*unit == Basic::one() || *unit == Basic::negative_one())
        });
        let Some((coefficient, s)) = chosen else {
            continue;
        };
        let d: Basic = Dummy::new("d", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
        created.insert(d.clone());
        // current = coefficient*s + others = c + d
        let others = ex(&current) - ex(&coefficient) * &s;
        let value: Basic = expand(&((ex(&c) + &d - others) / &coefficient).get()?)?;
        let step: HashMap<Basic, Basic> = HashMap::from([(s.clone(), value.clone())]);
        for old in forward.values_mut() {
            *old = xreplace_evaluated(old, &step)?;
        }
        forward.insert(s, value);
        backward.push((d, expand(&(ex(&form) - &c).get()?)?));
    }
    if forward.is_empty() {
        return present(e);
    }
    let mut rewritten: Basic = present(&xreplace_evaluated(e, &forward)?)?;
    // (the new symbols in the reverse order: a later one was written in the earlier ones)
    for (d, value) in backward.into_iter().rev() {
        rewritten = xreplace_evaluated(&rewritten, &HashMap::from([(d, value)]))?;
    }
    Ok(rewritten)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    fn gamma(u: &Basic) -> R {
        crate::functions::special::gamma_functions::gamma(u)
    }

    #[test]
    fn quotients_of_gamma_functions_are_binomials() {
        let natural = |name: &str| Symbol::new(name, &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
        let (m, n): (Basic, Basic) = (natural("m"), natural("n"));
        let of = |e: crate::integrals::expression::E| gamma(&e.get().unwrap());
        let central = (ex(of(ex(&n) * 2 + 1)) / ex(of(ex(&n) + 1)).pow(2)).get().unwrap();
        assert_eq!(combinatorial_form(&central).unwrap().to_string(), "binomial(2*n, n)");
        let vandermonde = (ex(of(ex(&m) + &n + 1)) / (ex(of(ex(&m) + 1)) * of(ex(&n) + 1)))
            .get()
            .unwrap();
        assert_eq!(
            combinatorial_form(&vandermonde).unwrap().to_string(),
            "binomial(m + n, n)"
        );
        let alone = of(ex(&n) + Basic::half()).unwrap();
        assert_eq!(combinatorial_form(&alone).unwrap(), alone);
    }

    #[test]
    fn a_gamma_function_which_may_have_a_pole_stays() {
        let j: Basic = Symbol::new("j", &[(Predicate::integer, true)]).0;
        let of = |e: crate::integrals::expression::E| gamma(&e.get().unwrap());
        let e = (ex(of(ex(&j) * 2 + 1)) / ex(of(ex(&j) + 1)).pow(2)).get().unwrap();
        assert_eq!(combinatorial_form(&e).unwrap(), e);
        let condition = crate::core::relational::ge(&j, &Basic::zero()).unwrap();
        assert_eq!(under_condition(&e, &condition).unwrap().to_string(), "binomial(2*j, j)");
    }
}
