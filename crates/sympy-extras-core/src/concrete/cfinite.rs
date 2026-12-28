//! Port of `sympy_extras/concrete/cfinite.py`.
//!
//! Sums of C-finite sequences: Fibonacci and Lucas numbers, tribonacci
//! numbers, Fibonacci and tribonacci polynomials, Chebyshev polynomials of
//! the index, their products and powers, times polynomials and geometric
//! terms of the index (not in SymPy).
//!
//! A sequence is *C-finite* when it satisfies a linear recurrence with
//! constant coefficients. The functions `fibonacci(m)`, `lucas(m)`,
//! `tribonacci(m)`, `fibonacci(m, x)`, `tribonacci(m, x)`,
//! `chebyshevt(m, x)` and `chebyshevu(m, x)` are C-finite in `m`, so
//! the terms
//!
//! `f(k) = \sum_t p_t(k)\, c_t^k \prod_i A_i(\alpha_i k + \beta_i)^{e_i}`
//!
//! (polynomials `p_t`, constants `c_t`, integers `alpha_i != 0` and
//! `beta_i`) are C-finite in `k` and so are their partial sums (1).
//!
//! # Method
//!
//! For a function `A` of order `d` (`A(m + d)` a combination of `A(m),
//! ..., A(m + d - 1)`) and a step `alpha`, the functions `A(alpha*n +
//! beta)` of every offset `beta` lie in the space `V` spanned by
//! `A(alpha*n + lo + j)`, `j < d`, which the shift `n -> n + 1` maps
//! into itself. A term of the sum lies in `c**n` times the products of
//! degree `e_i` of these spaces (their symmetric powers), times a
//! polynomial of degree `m` in `n`; the shift is invertible on that
//! space `W`, and `Delta = E - 1` too when it has no eigenvalue 1. An
//! antidifference `G` (`G(n) - G(n - 1) = f(n)`) is therefore a
//! combination of `n**i*c**n*mu(n)` for the monomials `mu` of the
//! symmetric powers and `i <= m` (`i <= m + 1` when `W` has the
//! eigenvalue 1, tried second): its coefficients solve a linear system over
//! the rational functions of the parameters, written at two more integers
//! than there are unknowns. The space `U` of the ansatz is invariant under
//! the shift and contains `f`, so `G(n) - G(n - 1) - f(n)` satisfies a
//! linear recurrence of order at most `dim U` with an invertible trailing
//! coefficient: it vanishes everywhere once it vanishes at `dim U`
//! consecutive integers, which the solution of the system makes it do. The
//! sum from `a` to `b` is `G(b) - G(a - 1)` (Karr's convention for the
//! reversed ranges follows).
//!
//! An infinite sum is `-G(a - 1)` where every root of the recurrence of
//! the terms has a modulus below 1: the roots are `c` times the products
//! of the roots of the functions, the largest ones `GoldenRatio` for the
//! Fibonacci and Lucas numbers and `TribonacciConstant` for the
//! tribonacci numbers, so that the condition is `|c| < 1/rho` with `rho`
//! the product of their powers (a geometric term of a parameter gets the
//! condition, a numeric one is decided; for a term whose largest root
//! cancels the condition is stronger than needed, the sum then staying
//! unevaluated outside it).
//!
//! The result is written with the functions themselves: in a form of degree
//! 2 in a function of order 2 the multiple of Cassini's form `A(m + 1)**2 -
//! A(m)*A(m + 2) = D*(-r_0)**m` which leaves the fewest products is taken
//! out (`-(-1)**n/2 + fibonacci(n + 1)**2 - 1/2` for the sum of
//! `fibonacci(k)*fibonacci(k + 1)`), the polynomial in the functions is
//! factored and each linear factor which is a multiple of one function,
//! `A(alpha*n + s)` or its sibling (Lucas numbers for Fibonacci numbers and
//! conversely), is written so: `fibonacci(n)*fibonacci(n + 1)` for the sum
//! of the squares, `n*fibonacci(n + 2) - fibonacci(n + 3) + 2` for the sum
//! of `k*fibonacci(k)`.
//!
//! Constants which are no rational functions of the parameters are taken
//! exactly in a quadratic field when the sum has no parameter and they are
//! all in `QQ(sqrt(D))` (the sum of `fibonacci(k)*(sqrt(5)/2 - 1/2)**k`,
//! whose ratio is a root of the recurrence: its terms do not tend to 0);
//! otherwise they are generic symbols in the linear algebra (`sqrt(2)` as
//! a factor, as the ratio of a geometric term or as the argument of a
//! Chebyshev polynomial), and the value is kept only when no denominator of
//! its coefficients vanishes at their values. The isolated values of the
//! parameters at which the closed form is undefined get their cases
//! afterwards in [`eval_sum`](super::summations::eval_sum).
//!
//! # References
//!
//! (1) M. Kauers, P. Paule, *The Concrete Tetrahedron*, Springer, 2011,
//! chapter 4 (C-finite sequences, their closure properties and sums).
//! (2) R. L. Graham, D. E. Knuth, O. Patashnik, *Concrete Mathematics*,
//! 2nd ed., Addison-Wesley, 1994, sections 6.6 and 7.3.
//! (3) R. P. Stanley, *Enumerative Combinatorics*, vol. 1, 2nd ed.,
//! Cambridge University Press, 2012, theorem 4.1.1.
//!

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, is, is_integer_class, polynomial_like, terms_of, PolynomialKind};
use crate::core::function::{diff, expand_default, xreplace_evaluated};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::polys::domains::algebraicfield::AlgebraicField;
use crate::polys::domains::domain::Domain;
use crate::polys::domains::rationalfield::{RationalField, QQ};
use crate::polys::domains::sparsefractionfield::{SparseFracElement, SparseFractionField};
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

/// The families of C-finite functions, in the order of their names in the
/// Python.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Family {
    ChebyshevT,
    ChebyshevU,
    Fibonacci,
    FibonacciPolynomial,
    Lucas,
    Tribonacci,
    TribonacciPolynomial,
}

impl Family {
    /// The order of the recurrence, in its index (`_ORDERS`).
    fn order(self) -> usize {
        match self {
            Family::Tribonacci | Family::TribonacciPolynomial => 3,
            _ => 2,
        }
    }

    /// The least index at which the function is defined (`None`: every
    /// integer) (`_LOWEST`).
    fn lowest(self) -> Option<i64> {
        match self {
            Family::FibonacciPolynomial => Some(1),
            Family::Tribonacci | Family::TribonacciPolynomial => Some(0),
            _ => None,
        }
    }

    /// The exponents of `GoldenRatio` and `TribonacciConstant` in the largest
    /// modulus of the roots of the recurrence (`_DOMINANT`).
    fn dominant(self) -> Option<(i64, i64)> {
        match self {
            Family::Fibonacci | Family::Lucas => Some((1, 0)),
            Family::Tribonacci => Some((0, 1)),
            _ => None,
        }
    }

    /// The sibling family whose functions are combinations of the shifts of
    /// these (`_SIBLINGS`).
    fn sibling(self) -> Option<Family> {
        match self {
            Family::Fibonacci => Some(Family::Lucas),
            Family::Lucas => Some(Family::Fibonacci),
            _ => None,
        }
    }
}

/// The shifts tried below the window of the basis (and twice as many above it)
/// when a combination is written as one function (`_SHIFTS`).
const SHIFTS: i64 = 4;
/// The most unknowns of the linear system (`_MAX_UNKNOWNS`).
const MAX_UNKNOWNS: usize = 60;
const FACTOR_SECONDS: f64 = 5.0;
/// The logarithms of `GoldenRatio` and `TribonacciConstant`, to compare the
/// moduli of the roots (`_LOG_GOLDEN`, `_LOG_TRIBONACCI`).
const LOG_GOLDEN: f64 = 0.481_211_825_059_603_4;
const LOG_TRIBONACCI: f64 = 0.609_377_863_436_006_2;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn mul_all(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn sqrt(e: &Basic) -> R {
    pw(e, &Basic::rational(Int::ONE, Int::from(2))?)
}
fn as_int(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
fn has_undefined(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
}
/// The derivative of `e` in the symbol `x`.
fn derivative(e: &Basic, x: &Basic) -> R {
    diff(e, &[(x.clone(), 1)])
}
/// `a*x + b`.
fn affine(a: i64, x: &Basic, b: i64) -> R {
    a2(&m2(&int(a), x)?, &int(b))
}

/// The functions `family(step*k + offset, *extra)` of every offset (`_Key`).
#[derive(Debug, Clone, PartialEq)]
struct Key {
    family: Family,
    extra: Option<Basic>,
    step: i64,
}

impl Key {
    fn sort_key(&self) -> (Family, String, i64) {
        (
            self.family,
            self.extra.as_ref().map(|x| x.to_string()).unwrap_or_default(),
            self.step,
        )
    }

    /// `A(m)` for an index `m`, evaluated.
    fn at(&self, m: &Basic) -> R {
        atom(self.family, m, self.extra.as_ref())
    }

    fn recurrence(&self) -> PolyResult<Vec<Basic>> {
        recurrence(self.family, self.extra.as_ref())
    }
}

/// `coefficient*polynomial*base**k*prod(atom**exponent)`, the polynomial in
/// `k`, the coefficient and the base free of it; an atom is its key, its offset
/// and its exponent (`_Term`).
#[derive(Debug, Clone)]
struct Term {
    coefficient: Basic,
    polynomial: Basic,
    base: Basic,
    atoms: Vec<(Key, i64, u64)>,
}

impl Term {
    fn kind(&self) -> Kind {
        let mut degrees: Vec<(Key, usize)> = Vec::new();
        for (key, _, exponent) in &self.atoms {
            match degrees.iter_mut().find(|(known, _)| known == key) {
                Some((_, total)) => *total += *exponent as usize,
                None => degrees.push((key.clone(), *exponent as usize)),
            }
        }
        degrees.sort_by_cached_key(|(key, _)| key.sort_key());
        Kind {
            base: self.base.clone(),
            degrees,
        }
    }
}

/// The terms `base**k` times a product of functions with these degrees in each
/// key (the keys sorted) (`_Type`).
#[derive(Debug, Clone, PartialEq)]
struct Kind {
    base: Basic,
    degrees: Vec<(Key, usize)>,
}

/// A monomial of a symmetric power: the (index of the key, shift) of each
/// factor.
type Monomial = Vec<(usize, usize)>;

/// The coefficient of `n**level*base**n*monomial` in the antidifference
/// (`_Unknown`).
#[derive(Debug, Clone)]
struct Unknown {
    type_index: usize,
    level: usize,
    monomial: Monomial,
}

/// `family(m, *extra)`, evaluated (`_atom`).
fn atom(family: Family, m: &Basic, extra: Option<&Basic>) -> R {
    use crate::functions::combinatorial::numbers::{fibonacci, lucas};
    use crate::functions::special::polynomials::{chebyshevt, chebyshevu};
    match family {
        Family::Fibonacci | Family::FibonacciPolynomial => fibonacci(m, extra),
        Family::Lucas => lucas(m),
        Family::Tribonacci | Family::TribonacciPolynomial => {
            let mut args: Vec<Basic> = vec![m.clone()];
            args.extend(extra.cloned());
            crate::functions::combinatorial::numbertheory::number_theoretic(Function::Tribonacci, &args)
        }
        Family::ChebyshevT => chebyshevt(m, extra.expect("the argument")),
        Family::ChebyshevU => chebyshevu(m, extra.expect("the argument")),
    }
}

/// `r_0, ..., r_{d-1}` with `A(m + d) = r_0*A(m) + ... + r_{d-1}*A(m + d - 1)`
/// (`_recurrence`).
fn recurrence(family: Family, extra: Option<&Basic>) -> PolyResult<Vec<Basic>> {
    let one: Basic = int(1);
    let x = || extra.expect("the argument").clone();
    Ok(match family {
        Family::Fibonacci | Family::Lucas => vec![one.clone(), one],
        Family::Tribonacci => vec![one.clone(), one.clone(), one],
        Family::FibonacciPolynomial => vec![one, x()],
        Family::TribonacciPolynomial => vec![one, x(), pw(&x(), &int(2))?],
        Family::ChebyshevT | Family::ChebyshevU => vec![int(-1), m2(&int(2), &x())?],
    })
}

/// The family of an applied function, `None` for the others (`_family_of`).
fn family_of(node: &Basic) -> Option<Family> {
    let Head::Function(f) = node.head() else {
        return None;
    };
    let number: bool = node.args().len() == 1;
    match f {
        Function::Fibonacci if number => Some(Family::Fibonacci),
        Function::Fibonacci => Some(Family::FibonacciPolynomial),
        Function::Lucas => Some(Family::Lucas),
        Function::Tribonacci if number => Some(Family::Tribonacci),
        Function::Tribonacci => Some(Family::TribonacciPolynomial),
        Function::ChebyshevT => Some(Family::ChebyshevT),
        Function::ChebyshevU => Some(Family::ChebyshevU),
        _ => None,
    }
}

fn has_atoms(f: &Basic) -> bool {
    f.preorder().iter().any(|n| family_of(n).is_some())
}

/// `(slope, rest)` with `e = slope*k + rest`, both free of `k` (`_linear`).
fn linear(e: &Basic, k: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let slope: Basic = derivative(e, k)?;
    if slope.has(k) {
        return Ok(None);
    }
    let rest: Basic = expand_default(&s2(e, &m2(&slope, k)?)?)?;
    Ok(if rest.has(k) { None } else { Some((slope, rest)) })
}

/// The key and the offset of a C-finite function of `k` (`_atom_of`).
fn atom_of(node: &Basic, k: &Basic) -> PolyResult<Option<(Key, i64)>> {
    let Some(family) = family_of(node) else {
        return Ok(None);
    };
    let extra: Option<Basic> = node.args().get(1).cloned();
    if extra.as_ref().is_some_and(|e| e.has(k)) {
        return Ok(None);
    }
    let Some((step, offset)) = linear(&node.args()[0], k)? else {
        return Ok(None);
    };
    Ok(match (as_int(&step), as_int(&offset)) {
        (Some(step), Some(offset)) if step != 0 => Some((Key { family, extra, step }, offset)),
        _ => None,
    })
}

/// The term as a [`Term`], `None` when it is not of that form (`_parse`).
fn parse(term: &Basic, k: &Basic) -> PolyResult<Option<Term>> {
    use crate::functions::elementary::exponential::exp;
    let mut coefficient: Vec<Basic> = Vec::new();
    let mut polynomial: Vec<Basic> = Vec::new();
    let mut bases: Vec<Basic> = Vec::new();
    let mut atoms: Vec<(Key, i64, u64)> = Vec::new();
    for factor in factors_of(term) {
        if !factor.has(k) {
            coefficient.push(factor);
            continue;
        }
        if polynomial_like(&factor, std::slice::from_ref(k), PolynomialKind::Polynomial) == Some(true) {
            polynomial.push(factor);
            continue;
        }
        let (base, exponent) = if factor.is_pow() {
            (factor.args()[0].clone(), factor.args()[1].clone())
        } else {
            (factor.clone(), int(1))
        };
        if let Some((key, offset)) = atom_of(&base, k)? {
            let Some(exponent) = as_int(&exponent).filter(|p| *p > 0) else {
                return Ok(None);
            };
            atoms.push((key, offset, exponent as u64));
            continue;
        }
        if factor.is_pow() && !base.has(k) {
            let Some((slope, rest)) = linear(&exponent, k)? else {
                return Ok(None);
            };
            bases.push(pw(&base, &slope)?);
            coefficient.push(pw(&base, &rest)?);
            continue;
        }
        if factor.is_function(Function::Exp) {
            let Some((slope, rest)) = linear(&factor.args()[0], k)? else {
                return Ok(None);
            };
            bases.push(exp(&slope)?);
            coefficient.push(exp(&rest)?);
            continue;
        }
        return Ok(None);
    }
    Ok(Some(Term {
        coefficient: mul_all(&coefficient)?,
        polynomial: mul_all(&polynomial)?,
        base: mul_all(&bases)?,
        atoms,
    }))
}

/// Whether `e` is a rational function of its symbols with rational coefficients
/// (`_rational`).
fn rational(e: &Basic) -> bool {
    if e.is_rational_class() || e.is_symbol() {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(rational);
    }
    e.is_pow() && is_integer_class(&e.args()[1]) && rational(&e.args()[0])
}

/// The parsed terms: their keys with the lowest offset of each (the window of
/// the basis), their types with the degree of the polynomials of each
/// (`_Problem`).
struct Problem {
    k: Basic,
    keys: Vec<Key>,
    lows: Vec<i64>,
    types: Vec<Kind>,
    levels: Vec<usize>,
    terms: Vec<Term>,
}

impl Problem {
    fn new(terms: Vec<Term>, k: &Basic) -> PolyResult<Problem> {
        let mut windows: Vec<(Key, i64)> = Vec::new();
        for (key, offset, _) in terms.iter().flat_map(|t| &t.atoms) {
            match windows.iter_mut().find(|(known, _)| known == key) {
                Some((_, low)) => *low = (*low).min(*offset),
                None => windows.push((key.clone(), *offset)),
            }
        }
        windows.sort_by_cached_key(|(key, _)| key.sort_key());
        let mut types: Vec<(Kind, usize)> = Vec::new();
        for term in &terms {
            let kind: Kind = term.kind();
            let degree: i64 = crate::concrete::gosper::UPoly::of(&term.polynomial, k)?.degree();
            let degree: usize = degree.max(0) as usize;
            match types.iter_mut().find(|(known, _)| *known == kind) {
                Some((_, level)) => *level = (*level).max(degree),
                None => types.push((kind, degree)),
            }
        }
        let (keys, lows) = windows.into_iter().unzip();
        let (types, levels) = types.into_iter().unzip();
        Ok(Problem {
            k: k.clone(),
            keys,
            lows,
            types,
            levels,
            terms,
        })
    }

    fn index_of(&self, key: &Key) -> usize {
        self.keys.iter().position(|known| known == key).expect("a known key")
    }

    /// The monomials of the products of the symmetric powers of the spaces of
    /// the keys of `kind`.
    fn monomials(&self, kind: &Kind) -> Vec<Monomial> {
        let mut found: Vec<Monomial> = vec![Vec::new()];
        for (key, degree) in &kind.degrees {
            let index: usize = self.index_of(key);
            let choices: Vec<Vec<usize>> = with_replacement(key.family.order(), *degree);
            found = found
                .iter()
                .flat_map(|monomial| {
                    choices.iter().map(move |choice| {
                        let mut longer: Monomial = monomial.clone();
                        longer.extend(choice.iter().map(|j| (index, *j)));
                        longer
                    })
                })
                .collect();
        }
        found
    }
}

/// The nondecreasing sequences of `degree` numbers below `count`, in
/// lexicographic order (`itertools.combinations_with_replacement`).
fn with_replacement(count: usize, degree: usize) -> Vec<Vec<usize>> {
    let mut found: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..degree {
        found = found
            .iter()
            .flat_map(|choice| {
                (choice.last().copied().unwrap_or(0)..count).map(move |j| {
                    let mut longer: Vec<usize> = choice.clone();
                    longer.push(j);
                    longer
                })
            })
            .collect();
    }
    found
}

/// The unknowns and the coefficients of an antidifference.
type Solved<T> = (Vec<Unknown>, Vec<T>);
/// The conversion of the expressions into a field.
type Convert<'a, T> = Box<dyn Fn(&Basic) -> PolyResult<T> + 'a>;

/// The values of the functions, of the basis and of the terms at integers, in a
/// field `K` (`convert` takes the expressions there) (`_Values`).
struct Values<'a, K: Domain> {
    field: &'a K,
    convert: Convert<'a, K::Elem>,
    problem: &'a Problem,
    /// The values of each function on an interval of its indices: the first
    /// index and the values.
    atoms: RefCell<Vec<(i64, std::collections::VecDeque<K::Elem>)>>,
    recurrences: Vec<Vec<K::Elem>>,
    bases: Vec<K::Elem>,
    powers: RefCell<HashMap<(usize, i64), K::Elem>>,
}

impl<'a, K: Domain> Values<'a, K> {
    fn new(problem: &'a Problem, field: &'a K, convert: Convert<'a, K::Elem>) -> PolyResult<Values<'a, K>> {
        let mut recurrences: Vec<Vec<K::Elem>> = Vec::new();
        for key in &problem.keys {
            recurrences.push(key.recurrence()?.iter().map(&convert).collect::<PolyResult<_>>()?);
        }
        let bases: Vec<K::Elem> = problem
            .types
            .iter()
            .map(|t| convert(&t.base))
            .collect::<PolyResult<_>>()?;
        Ok(Values {
            field,
            convert,
            problem,
            atoms: RefCell::new(vec![(0, std::collections::VecDeque::new()); problem.keys.len()]),
            recurrences,
            bases,
            powers: RefCell::new(HashMap::new()),
        })
    }

    /// `A(m)` for the function of the key `index`: from the function at `m` and
    /// the `d - 1` indices after it, then by the recurrence.
    fn atom(&self, index: usize, m: i64) -> PolyResult<K::Elem> {
        let key: &Key = &self.problem.keys[index];
        let d: usize = key.family.order();
        let k: &K = self.field;
        let mut tables = self.atoms.borrow_mut();
        let (low, table) = &mut tables[index];
        if table.is_empty() {
            *low = m;
            for j in 0..d {
                table.push_back((self.convert)(&key.at(&int(m + j as i64))?)?);
            }
        }
        let r: &[K::Elem] = &self.recurrences[index];
        while m >= *low + table.len() as i64 {
            let at: usize = table.len() - d;
            let mut total: K::Elem = k.zero();
            for i in 0..d {
                total = k.add(&total, &k.mul(&r[i], &table[at + i]));
            }
            table.push_back(total);
        }
        while m < *low {
            // A(low) = (A(low + d) - sum r_i A(low + i), i >= 1)/r_0
            let mut total: K::Elem = table[d - 1].clone();
            for i in 1..d {
                total = k.sub(&total, &k.mul(&r[i], &table[i - 1]));
            }
            table.push_front(k.quo(&total, &r[0])?);
            *low -= 1;
        }
        Ok(table[(m - *low) as usize].clone())
    }

    fn power(&self, type_index: usize, n: i64) -> PolyResult<K::Elem> {
        if let Some(found) = self.powers.borrow().get(&(type_index, n)) {
            return Ok(found.clone());
        }
        let k: &K = self.field;
        let base: &K::Elem = &self.bases[type_index];
        let value: K::Elem = if n >= 0 {
            k.pow(base, n as u64)
        } else {
            k.pow(&k.invert(base)?, n.unsigned_abs())
        };
        self.powers.borrow_mut().insert((type_index, n), value.clone());
        Ok(value)
    }

    /// `n**level*base**n*monomial(n)`.
    fn basis(&self, unknown: &Unknown, n: i64) -> PolyResult<K::Elem> {
        let k: &K = self.field;
        let mut value: K::Elem = k.mul(
            &k.pow(&k.from_int(n), unknown.level as u64),
            &self.power(unknown.type_index, n)?,
        );
        for (index, j) in &unknown.monomial {
            let at: i64 = self.problem.keys[*index].step * n + self.problem.lows[*index] + *j as i64;
            value = k.mul(&value, &self.atom(*index, at)?);
        }
        Ok(value)
    }

    /// The sum of the terms at `k = n`.
    fn term(&self, n: i64) -> PolyResult<K::Elem> {
        let k: &K = self.field;
        let problem: &Problem = self.problem;
        let mut total: K::Elem = k.zero();
        for term in &problem.terms {
            let polynomial: Basic = subs(&term.polynomial, &problem.k, &int(n))?;
            let mut value: K::Elem = k.mul(&(self.convert)(&term.coefficient)?, &(self.convert)(&polynomial)?);
            let kind: Kind = term.kind();
            let type_index: usize = problem.types.iter().position(|t| *t == kind).expect("a known type");
            value = k.mul(&value, &self.power(type_index, n)?);
            for (key, offset, exponent) in &term.atoms {
                let a: K::Elem = self.atom(problem.index_of(key), key.step * n + offset)?;
                value = k.mul(&value, &k.pow(&a, *exponent));
            }
            total = k.add(&total, &value);
        }
        Ok(total)
    }

    /// The coefficients of an antidifference: `G(n) - G(n - 1) = f(n)` at
    /// `len(unknowns) + 2` consecutive integers after `start` (the free unknowns
    /// zero), `None` when there is none.
    fn solve(&self, unknowns: &[Unknown], start: i64) -> PolyResult<Option<Vec<K::Elem>>> {
        let k: &K = self.field;
        let count: usize = unknowns.len();
        let mut rows: Vec<Vec<K::Elem>> = Vec::new();
        for n in start + 1..start + count as i64 + 3 {
            crate::timeout::check()?;
            let mut row: Vec<K::Elem> = Vec::with_capacity(count + 1);
            for u in unknowns {
                row.push(k.sub(&self.basis(u, n)?, &self.basis(u, n - 1)?));
            }
            row.push(k.neg(&self.term(n)?));
            rows.push(row);
        }
        for vector in k.nullspace(&rows, count + 1)? {
            if !k.is_zero(&vector[count]) {
                let scale: K::Elem = k.invert(&vector[count])?;
                return Ok(Some(vector[..count].iter().map(|v| k.mul(v, &scale)).collect()));
            }
        }
        Ok(None)
    }

    /// The unknowns and the coefficients of an antidifference, the level `m +
    /// 1` tried when `m` has none.
    fn antidifference(&self, start: i64) -> PolyResult<Option<Solved<K::Elem>>> {
        let problem: &Problem = self.problem;
        for extra_level in 0..2 {
            let mut unknowns: Vec<Unknown> = Vec::new();
            for (type_index, kind) in problem.types.iter().enumerate() {
                let monomials: Vec<Monomial> = problem.monomials(kind);
                for level in 0..=problem.levels[type_index] + extra_level {
                    // (more than the system may have: the rest is not listed)
                    if unknowns.len() + monomials.len() > MAX_UNKNOWNS {
                        return Ok(None);
                    }
                    unknowns.extend(monomials.iter().map(|monomial| Unknown {
                        type_index,
                        level,
                        monomial: monomial.clone(),
                    }));
                }
            }
            if let Some(solution) = self.solve(&unknowns, start)? {
                return Ok(Some((unknowns, solution)));
            }
        }
        Ok(None)
    }

    /// The antidifference at `n`.
    fn at(&self, unknowns: &[Unknown], solution: &[K::Elem], n: i64) -> PolyResult<K::Elem> {
        let k: &K = self.field;
        let mut total: K::Elem = k.zero();
        for (unknown, u) in unknowns.iter().zip(solution) {
            total = k.add(&total, &k.mul(u, &self.basis(unknown, n)?));
        }
        Ok(total)
    }
}

/// The coefficients of `A(m + s)` in `A(m), ..., A(m + d - 1)` by the
/// recurrence `r` (`_coordinates`).
fn coordinates(r: &[Basic], s: i64) -> PolyResult<Vec<Basic>> {
    let d: usize = r.len();
    if (0..d as i64).contains(&s) {
        return Ok((0..d).map(|j| int(i64::from(j as i64 == s))).collect());
    }
    if s >= d as i64 {
        let shifted: Vec<Vec<Basic>> = (0..d as i64)
            .map(|i| coordinates(r, s - d as i64 + i))
            .collect::<PolyResult<_>>()?;
        return (0..d)
            .map(|j| {
                let terms: Vec<Basic> = (0..d).map(|i| m2(&r[i], &shifted[i][j])).collect::<PolyResult<_>>()?;
                cancel(&add_all(&terms)?)
            })
            .collect();
    }
    // A(m + s) = (A(m + s + d) - sum r_i A(m + s + i), i >= 1)/r_0
    let above: Vec<Vec<Basic>> = (1..=d as i64)
        .map(|i| coordinates(r, s + i))
        .collect::<PolyResult<_>>()?;
    (0..d)
        .map(|j| {
            let terms: Vec<Basic> = (1..d)
                .map(|i| m2(&r[i], &above[i - 1][j]))
                .collect::<PolyResult<_>>()?;
            cancel(&d2(&s2(&above[d - 1][j], &add_all(&terms)?)?, &r[0])?)
        })
        .collect()
}

/// The coefficients of the sibling `B(m + s)` in `A(m), ..., A(m + d - 1)`:
/// `L(m) = F(m - 1) + F(m + 1)`, `F(m) = (L(m - 1) + L(m + 1))/5`
/// (`_sibling_coordinates`).
fn sibling_coordinates(sibling: Family, r: &[Basic], s: i64) -> PolyResult<Vec<Basic>> {
    let (below, above) = (coordinates(r, s - 1)?, coordinates(r, s + 1)?);
    let scale: Basic = if sibling == Family::Lucas {
        int(1)
    } else {
        Basic::rational(Int::ONE, Int::from(5))?
    };
    below
        .iter()
        .zip(&above)
        .map(|(u, v)| m2(&scale, &a2(u, v)?))
        .collect()
}

/// `lambda` with `w = lambda*v`, `None` when there is none (`_proportional`).
fn proportional(w: &[Basic], v: &[Basic]) -> R2 {
    let zero: Basic = int(0);
    let Some(j) = v.iter().position(|c| *c != zero) else {
        return Ok(None);
    };
    let ratio: Basic = cancel(&d2(&w[j], &v[j])?)?;
    if ratio == zero {
        return Ok(None);
    }
    for (wi, vi) in w.iter().zip(v) {
        if cancel(&s2(wi, &m2(&ratio, vi)?)?)? != zero {
            return Ok(None);
        }
    }
    Ok(Some(ratio))
}

/// `sum(w_j*A(step*n + low + j))` as `lambda*A(step*n + s)` or as a multiple of
/// the sibling, `None` when it is no multiple of one function (`least`: the
/// least offset allowed) (`_one_function`).
fn one_function(key: &Key, low: i64, least: Option<i64>, w: &[Basic], n: &Basic) -> R2 {
    let d: i64 = key.family.order() as i64;
    let r: Vec<Basic> = key.recurrence()?;
    for s in -SHIFTS..d + 2 * SHIFTS {
        if least.is_some_and(|least| low + s < least) {
            continue;
        }
        if let Some(ratio) = proportional(w, &coordinates(&r, s)?)? {
            return m2(&ratio, &key.at(&affine(key.step, n, low + s)?)?).map(Some);
        }
    }
    if let Some(sibling) = key.family.sibling() {
        for s in -SHIFTS..d + 2 * SHIFTS {
            if let Some(ratio) = proportional(w, &sibling_coordinates(sibling, &r, s)?)? {
                let m: Basic = affine(key.step, n, low + s)?;
                return m2(&ratio, &atom(sibling, &m, key.extra.as_ref())?).map(Some);
            }
        }
    }
    Ok(None)
}

/// The monomials of a form with their coefficients.
type FormTerms = Vec<(Monomial, Basic)>;

/// A form of degree 2 in one function `A` of order 2 (`A(m + 2) = r_1*A(m + 1)
/// + r_0*A(m)`, `m = step*n + low`) less the multiple `lambda` of Cassini's
/// form `A(m + 1)**2 - r_1*A(m)*A(m + 1) - r_0*A(m)**2`, which is
/// `D*(-r_0)**(m - m_0)`, that leaves the fewest products (none taken out on a
/// tie): the new form and `lambda*D*(-r_0)**(m - m_0)` (`_cassini`).
fn cassini(problem: &Problem, terms: FormTerms, n: &Basic) -> PolyResult<(FormTerms, Basic)> {
    let zero: Basic = int(0);
    let indices: BTreeSet<usize> = terms
        .iter()
        .flat_map(|(monomial, _)| monomial.iter().map(|(index, _)| *index))
        .collect();
    let (Some(index), 1) = (indices.first().copied(), indices.len()) else {
        return Ok((terms, zero));
    };
    let key: &Key = &problem.keys[index];
    if terms.iter().any(|(monomial, _)| monomial.len() != 2) || key.family.order() != 2 {
        return Ok((terms, zero));
    }
    let r: Vec<Basic> = key.recurrence()?;
    let squares: [Monomial; 3] = [
        vec![(index, 0), (index, 0)],
        vec![(index, 0), (index, 1)],
        vec![(index, 1), (index, 1)],
    ];
    let given: Vec<Basic> = squares
        .iter()
        .map(|square| {
            terms
                .iter()
                .find(|(monomial, _)| monomial == square)
                .map_or_else(|| zero.clone(), |(_, c)| c.clone())
        })
        .collect();
    let form: [Basic; 3] = [neg(&r[0])?, neg(&r[1])?, int(1)];
    let products = |form: &[Basic]| form.iter().filter(|c| **c != zero).count();
    let mut best: Vec<Basic> = given.clone();
    let mut best_lambda: Basic = zero.clone();
    for j in 0..3 {
        if form[j] == zero {
            continue;
        }
        let ratio: Basic = cancel(&d2(&given[j], &form[j])?)?;
        let candidate: Vec<Basic> = given
            .iter()
            .zip(&form)
            .map(|(g, c)| cancel(&s2(g, &m2(&ratio, c)?)?))
            .collect::<PolyResult<_>>()?;
        if products(&candidate) < products(&best) {
            best = candidate;
            best_lambda = ratio;
        }
    }
    if best_lambda == zero {
        return Ok((terms, zero));
    }
    let m0: i64 = key.family.lowest().unwrap_or(0);
    let first: Vec<Basic> = (0..3).map(|j| key.at(&int(m0 + j))).collect::<PolyResult<_>>()?;
    let discriminant: Basic = cancel(&s2(&pw(&first[1], &int(2))?, &m2(&first[0], &first[2])?)?)?;
    let reduced: FormTerms = squares.into_iter().zip(best).filter(|(_, c)| *c != zero).collect();
    let power: Basic = pw(&neg(&r[0])?, &affine(key.step, n, problem.lows[index] - m0)?)?;
    Ok((reduced, m2(&cancel(&m2(&best_lambda, &discriminant)?)?, &power)?))
}

/// `sum(c*monomial(n))`, Cassini's form taken out, factored, its linear factors
/// in one key written as one function where they are multiples of one
/// (`_form`).
fn form(problem: &Problem, terms: FormTerms, n: &Basic, least: &[Option<i64>]) -> R {
    let zero: Basic = int(0);
    let (terms, taken) = cassini(problem, terms, n)?;
    let mut variables: Vec<((usize, usize), Basic)> = Vec::new();
    for pair in terms.iter().flat_map(|(monomial, _)| monomial) {
        if !variables.iter().any(|(known, _)| known == pair) {
            variables.push((*pair, crate::core::Dummy::new("X", &[]).0));
        }
    }
    let variable = |pair: (usize, usize)| -> Option<&Basic> {
        variables.iter().find(|(known, _)| *known == pair).map(|(_, x)| x)
    };
    let mut products: Vec<Basic> = Vec::new();
    for (monomial, c) in &terms {
        let factors: Vec<Basic> = monomial.iter().filter_map(|pair| variable(*pair).cloned()).collect();
        products.push(m2(c, &mul_all(&factors)?)?);
    }
    let polynomial: Basic = add_all(&products)?;
    let factored: Basic = crate::timeout::attempt_within(Some(FACTOR_SECONDS), || {
        crate::polys::polytools::factor(&polynomial, &[], false, true)
    })?
    .unwrap_or(polynomial);
    let mut images: HashMap<Basic, Basic> = HashMap::new();
    for ((index, j), x) in &variables {
        let key: &Key = &problem.keys[*index];
        images.insert(
            x.clone(),
            key.at(&affine(key.step, n, problem.lows[*index] + *j as i64)?)?,
        );
    }
    let mut pieces: Vec<Basic> = Vec::new();
    for piece in factors_of(&factored) {
        let (base, exponent) = if piece.is_pow() {
            (piece.args()[0].clone(), piece.args()[1].clone())
        } else {
            (piece, int(1))
        };
        let indices: BTreeSet<usize> = variables
            .iter()
            .filter(|(_, x)| base.has(x))
            .map(|((index, _), _)| *index)
            .collect();
        let mut written: Option<Basic> = None;
        if let (Some(index), 1) = (indices.first().copied(), indices.len()) {
            let key: &Key = &problem.keys[index];
            let mut w: Vec<Basic> = Vec::new();
            let mut linear_part: Vec<Basic> = Vec::new();
            for j in 0..key.family.order() {
                match variable((index, j)) {
                    Some(x) => {
                        let c: Basic = derivative(&base, x)?;
                        linear_part.push(m2(&c, x)?);
                        w.push(c);
                    }
                    None => w.push(zero.clone()),
                }
            }
            let constant: bool = !w.iter().any(|c| variables.iter().any(|(_, x)| c.has(x)));
            if constant && expand_default(&s2(&base, &add_all(&linear_part)?)?)? == zero {
                written = one_function(key, problem.lows[index], least[index], &w, n)?;
            }
        }
        let written: Basic = match written {
            Some(written) => written,
            None => xreplace_evaluated(&base, &images)?,
        };
        pieces.push(pw(&written, &exponent)?);
    }
    a2(&mul_all(&pieces)?, &taken)
}

/// The value of `e` to 30 digits when it is a real number (`reliable_value` and
/// `is_comparable`).
fn real_value(e: &Basic, point: &[(Basic, Basic)]) -> Option<f64> {
    let z = crate::numeric::reliable_value(e, 30, point)?;
    let (re, im) = crate::core::evalf::parts(&z);
    if im != crate::core::evalf::Real::ZERO {
        return None;
    }
    Some(re.to_f64().value())
}

/// Whether `e` is known not to be identically zero: it does not expand to 0 and
/// its numerical value at a point of its symbols is a reliable number away from
/// 0 (`evalf` gives noise like `1e-88` for a hidden zero) (`_nonzero`).
fn nonzero(e: &Basic) -> PolyResult<bool> {
    if expand_default(e)? == int(0) {
        return Ok(false);
    }
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().filter(Basic::is_symbol).collect();
    symbols.sort_by_key(super::common_zeros::symbol_name);
    let mut point: Vec<(Basic, Basic)> = Vec::new();
    for (i, s) in symbols.into_iter().enumerate() {
        let i: i64 = i as i64;
        point.push((s, Basic::rational(Int::from(2 * i + 3), Int::from(7 + i))?));
    }
    let size: Basic = crate::functions::elementary::complexes::abs_(e)?;
    Ok(real_value(&size, &point).is_some_and(|v| v > 1e-15))
}

/// `1/(GoldenRatio**p*TribonacciConstant**q)`, the powers of the golden ratio
/// as `(-1)**p*(lucas(p) - sqrt(5)*fibonacci(p))/2` (`_inverse_dominant`).
fn inverse_dominant(p: i64, q: i64) -> R {
    use crate::functions::combinatorial::numbers::{fibonacci, lucas};
    let golden: Basic = if p != 0 {
        let conjugate: Basic = s2(&lucas(&int(p))?, &m2(&sqrt(&int(5))?, &fibonacci(&int(p), None)?)?)?;
        let sign: Basic = int(if p % 2 == 0 { 1 } else { -1 });
        d2(&m2(&sign, &conjugate)?, &int(2))?
    } else {
        int(1)
    };
    m2(&golden, &pw(&Basic::tribonacci_constant(), &int(-q))?)
}

/// The condition on the ratios of the geometric terms under which the infinite
/// sum converges (`true` when it is decided), `None` when it diverges or is not
/// decided (`_convergence`).
fn convergence(problem: &Problem) -> R2 {
    use crate::functions::elementary::complexes::abs_;
    let mut largest: Vec<(Basic, (i64, i64))> = Vec::new();
    let size = |(p, q): (i64, i64)| p as f64 * LOG_GOLDEN + q as f64 * LOG_TRIBONACCI;
    for kind in &problem.types {
        let (mut p, mut q): (i64, i64) = (0, 0);
        for (key, degree) in &kind.degrees {
            let Some((golden, tribonacci)) = key.family.dominant().filter(|_| key.step >= 0) else {
                return Ok(None);
            };
            p += key.step * *degree as i64 * golden;
            q += key.step * *degree as i64 * tribonacci;
        }
        match largest.iter_mut().find(|(base, _)| *base == kind.base) {
            Some((_, known)) => {
                if size((p, q)) >= size(*known) {
                    *known = (p, q);
                }
            }
            None => largest.push((kind.base.clone(), (p, q))),
        }
    }
    let mut conditions: Vec<Basic> = Vec::new();
    for (base, (p, q)) in largest {
        let bound: Basic = inverse_dominant(p, q)?;
        if base.free_symbols().is_empty() {
            if !real_value(&s2(&abs_(&base)?, &bound)?, &[]).is_some_and(|v| v < -1e-15) {
                return Ok(None);
            }
            continue;
        }
        conditions.push(crate::core::relational::lt(&abs_(&base)?, &bound)?);
    }
    Ok(Some(if conditions.is_empty() {
        crate::core::logic::true_()
    } else {
        crate::core::logic::and_(&conditions)
    }))
}

/// `sqrt(D)` or `I` when the constants (free of symbols) are rational functions
/// of it and of rational numbers, `None` otherwise (no radical, or several)
/// (`_quadratic_field`).
fn quadratic_field(constants: &[Basic]) -> R2 {
    let mut found: Vec<Basic> = Vec::new();
    for c in constants {
        if !c.free_symbols().is_empty() {
            return Ok(None);
        }
        for node in c.preorder() {
            let radical: Option<Basic> = if matches!(node.head(), Head::ImaginaryUnit) {
                Some(node)
            } else if node.is_pow() && node.args()[1].is_rational_class() && !is_integer_class(&node.args()[1]) {
                let (base, exponent) = (&node.args()[0], &node.args()[1]);
                let half: bool = exponent
                    .as_rational()
                    .is_some_and(|q| crate::numbers::denom(q) == Int::from(2));
                let above_one: bool = is_integer_class(base) && base.as_rational().is_some_and(|b| *b > Rat::ONE);
                if !half || !above_one {
                    return Ok(None);
                }
                Some(sqrt(base)?)
            } else if !(node.is_rational_class() || node.is_add() || node.is_mul() || node.is_pow()) {
                return Ok(None);
            } else {
                None
            };
            if let Some(radical) = radical.filter(|r| !found.contains(r)) {
                found.push(radical);
            }
        }
    }
    Ok(if found.len() == 1 { found.pop() } else { None })
}

/// `e` with `GoldenRatio` as `(1 + sqrt(5))/2` (`_golden_as_radicals`).
fn golden_as_radicals(e: &Basic) -> R {
    let golden: Basic = Basic::golden_ratio();
    if !e.has(&golden) {
        return Ok(e.clone());
    }
    let radical: Basic = d2(&a2(&int(1), &sqrt(&int(5))?)?, &int(2))?;
    xreplace_evaluated(e, &[(golden, radical)].into_iter().collect())
}

/// The constants which are no rational functions, as generic symbols (those of
/// the factors enter no denominator).
struct Opaque {
    symbols: Vec<(Basic, Basic)>,
    checked: bool,
}

impl Opaque {
    fn generic(&mut self, e: &Basic, entering: bool) -> Basic {
        if rational(e) {
            return e.clone();
        }
        self.checked = self.checked || entering;
        if let Some((_, known)) = self.symbols.iter().find(|(known, _)| known == e) {
            return known.clone();
        }
        let symbol: Basic = crate::core::Dummy::new("c", &[]).0;
        self.symbols.push((e.clone(), symbol.clone()));
        symbol
    }
}

/// The unknowns with their coefficients, and the antidifference at `a - 1` for
/// an integer `a`.
type Solution = (Vec<Unknown>, Vec<Basic>, Option<Basic>);

/// The antidifference over the quadratic field of `alpha`.
fn algebraic_solution(problem: &Problem, alpha: &Basic, start: i64, numeric: bool) -> PolyResult<Option<Solution>> {
    let square: Basic = pw(alpha, &int(2))?;
    let Some(square) = square.as_rational().filter(|_| is_integer_class(&square)) else {
        return Err(PolyError::Arithmetic("the square of a quadratic radical".to_string()));
    };
    let field: AlgebraicField = AlgebraicField::new(vec![Rat::ONE, Rat::ZERO, -square.clone()], alpha.clone())?;
    let values = Values::new(problem, &field, Box::new(|e: &Basic| field.from_expr(e)))?;
    let Some((unknowns, solution)) = values.antidifference(start)? else {
        return Ok(None);
    };
    let coefficients: Vec<Basic> = solution
        .iter()
        .map(|u| field.to_expr(u))
        .collect::<PolyResult<_>>()?;
    let at_start: Option<Basic> = if numeric {
        Some(field.to_expr(&values.at(&unknowns, &solution, start)?)?)
    } else {
        None
    };
    Ok(Some((unknowns, coefficients, at_start)))
}

/// The antidifference over the rational functions of the parameters and of the
/// generic symbols of `back`; `None` also when a denominator may vanish at
/// their values (`checked`).
fn rational_solution(
    problem: &Problem,
    back: &HashMap<Basic, Basic>,
    checked: bool,
    start: i64,
    numeric: bool,
) -> PolyResult<Option<Solution>> {
    let mut symbols: BTreeSet<Basic> = BTreeSet::new();
    for term in &problem.terms {
        symbols.extend(term.coefficient.free_symbols());
        symbols.extend(term.polynomial.free_symbols());
        symbols.extend(term.base.free_symbols());
        for x in term.atoms.iter().filter_map(|(key, _, _)| key.extra.as_ref()) {
            symbols.extend(x.free_symbols());
        }
    }
    symbols.remove(&problem.k);
    let mut ordered: Vec<Basic> = symbols.into_iter().collect();
    ordered.sort_by_cached_key(|s| s.to_string());
    let mut names: Vec<String> = (0..ordered.len()).map(|i| format!("_cf{}", i)).collect();
    let mut renamed: HashMap<Basic, Basic> = HashMap::new();
    let mut restored: HashMap<Basic, Basic> = HashMap::new();
    for (s, name) in ordered.iter().zip(&names) {
        let v: Basic = crate::core::Symbol::new(name, &[]).0;
        renamed.insert(s.clone(), v.clone());
        restored.insert(v, s.clone());
    }
    if names.is_empty() {
        names.push("_cf".to_string());
    }
    let field: SparseFractionField<RationalField> =
        SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names));
    let values = Values::new(
        problem,
        &field,
        Box::new(|e: &Basic| field.from_expr(&xreplace_evaluated(e, &renamed)?)),
    )?;
    let Some((unknowns, solution)) = values.antidifference(start)? else {
        return Ok(None);
    };
    let restore = |e: &Basic| -> R { xreplace_evaluated(&xreplace_evaluated(e, &restored)?, back) };
    if checked {
        for u in &solution {
            if !nonzero(&restore(&field.ring.to_expr(&u.denom)?)?)? {
                return Ok(None);
            }
        }
    }
    let coefficients: Vec<Basic> = solution
        .iter()
        .map(|u: &SparseFracElement<RationalField>| xreplace_evaluated(&field.to_expr(u)?, &restored))
        .collect::<PolyResult<_>>()?;
    let at_start: Option<Basic> = if numeric {
        Some(restore(&field.to_expr(&values.at(&unknowns, &solution, start)?)?)?)
    } else {
        None
    };
    Ok(Some((unknowns, coefficients, at_start)))
}

/// The sum of `f` over `k` from `a` to `b` (`_sum`).
fn evaluated(f: &Basic, k: &Basic, a: &Basic, b: &Basic) -> R2 {
    let unbounded = |e: &Basic| {
        matches!(e.head(), Head::NaN | Head::ComplexInfinity) || is(e, Predicate::infinite) == Some(true)
    };
    if matches!(a.head(), Head::Infinity) || unbounded(a) {
        return Ok(None);
    }
    let infinite: bool = matches!(b.head(), Head::Infinity);
    if !infinite && unbounded(b) {
        return Ok(None);
    }
    let mut parsed: Vec<Term> = Vec::new();
    for summand in terms_of(&expand_default(f)?) {
        let Some(found) = parse(&summand, k)? else {
            return Ok(None);
        };
        parsed.push(Term {
            coefficient: golden_as_radicals(&found.coefficient)?,
            base: golden_as_radicals(&found.base)?,
            ..found
        });
    }
    if parsed.iter().all(|term| term.atoms.is_empty()) {
        return Ok(None);
    }
    let first: Option<i64> = as_int(a);
    if is_integer_class(a) && first.is_none() {
        // (a lower limit which does not fit)
        return Ok(None);
    }
    for (key, offset, _) in parsed.iter().flat_map(|term| &term.atoms) {
        if let Some(lowest) = key.family.lowest() {
            let Some(first) = first.filter(|_| key.step >= 0) else {
                return Ok(None);
            };
            if key.step * first + offset < lowest {
                // (a term undefined in the range)
                return Ok(None);
            }
        }
    }
    let mut constants: Vec<Basic> = Vec::new();
    for term in &parsed {
        constants.extend([term.coefficient.clone(), term.base.clone()]);
        constants.extend(term.atoms.iter().filter_map(|(key, _, _)| key.extra.clone()));
    }
    let has_parameters = |part: &Basic| part.free_symbols().iter().any(|s| s != k);
    let parameters: bool = constants.iter().any(has_parameters) || parsed.iter().any(|t| has_parameters(&t.polynomial));
    // (a quadratic field only without parameters: the polynomial ring over it is not implemented here)
    let irrational: Vec<Basic> = constants.into_iter().filter(|c| !rational(c)).collect();
    let alpha: Option<Basic> = if parameters || irrational.is_empty() {
        None
    } else {
        quadratic_field(&irrational)?
    };
    // without a quadratic field, the constants which are no rational functions: generic symbols (those of the
    // factors enter no denominator)
    let mut opaque: Opaque = Opaque {
        symbols: Vec::new(),
        checked: false,
    };
    let terms: Vec<Term> = if alpha.is_some() {
        parsed
    } else {
        parsed
            .into_iter()
            .map(|term| Term {
                atoms: term
                    .atoms
                    .into_iter()
                    .map(|(key, offset, exponent)| {
                        let extra: Option<Basic> = key.extra.as_ref().map(|x| opaque.generic(x, true));
                        (Key { extra, ..key }, offset, exponent)
                    })
                    .collect(),
                coefficient: opaque.generic(&term.coefficient, false),
                polynomial: term.polynomial,
                base: opaque.generic(&term.base, true),
            })
            .collect()
    };
    let checked: bool = opaque.checked;
    let mut problem: Problem = Problem::new(terms, k)?;
    let mut least: Vec<Option<i64>> = Vec::new();
    for (index, key) in problem.keys.iter().enumerate() {
        least.push(match (key.family.lowest(), first) {
            (Some(lowest), Some(first)) => {
                // (the basis defined at n = a - 1, the empty sum)
                let offset: i64 = lowest - key.step * (first - 1);
                problem.lows[index] = problem.lows[index].max(offset);
                Some(offset)
            }
            _ => None,
        });
    }
    let problem: Problem = problem;
    let numeric: bool = first.is_some();
    let start: i64 = first.map_or(0, |first| first - 1);
    let back: HashMap<Basic, Basic> = opaque.symbols.into_iter().map(|(e, d)| (d, e)).collect();
    let solved: Option<Solution> = match &alpha {
        Some(alpha) => algebraic_solution(&problem, alpha, start, numeric)?,
        None => rational_solution(&problem, &back, checked, start, numeric)?,
    };
    let Some((unknowns, coefficients, at_start)) = solved else {
        return Ok(None);
    };
    let n: Basic = crate::core::Dummy::new("n", &[(Predicate::integer, true)]).0;
    let mut groups: Vec<((usize, usize), FormTerms)> = Vec::new();
    for (unknown, c) in unknowns.into_iter().zip(coefficients) {
        if c == int(0) {
            continue;
        }
        let place: (usize, usize) = (unknown.type_index, unknown.level);
        match groups.iter_mut().find(|(known, _)| *known == place) {
            Some((_, group)) => group.push((unknown.monomial, c)),
            None => groups.push((place, vec![(unknown.monomial, c)])),
        }
    }
    let mut pieces: Vec<Basic> = Vec::new();
    for ((type_index, level), group) in groups {
        let geometric: Basic = m2(&pw(&n, &int(level as i64))?, &pw(&problem.types[type_index].base, &n)?)?;
        pieces.push(m2(&geometric, &form(&problem, group, &n, &least)?)?);
    }
    let g: Basic = xreplace_evaluated(&add_all(&pieces)?, &back)?;
    let at_start: Basic = match at_start {
        Some(at_start) => at_start,
        None => subs(&g, &n, &s2(a, &int(1))?)?,
    };
    if infinite {
        let mut originals: Vec<Term> = Vec::new();
        for term in &problem.terms {
            originals.push(Term {
                base: xreplace_evaluated(&term.base, &back)?,
                ..term.clone()
            });
        }
        let Some(condition) = convergence(&Problem::new(originals, k)?)? else {
            return Ok(None);
        };
        let value: Basic = neg(&at_start)?;
        let always: Basic = crate::core::logic::true_();
        if condition == always {
            return Ok(Some(value));
        }
        let limits: Basic = Basic::new(Head::Tuple, vec![k.clone(), a.clone(), b.clone()]);
        let unevaluated: Basic = crate::concrete::expr_with_limits::sum_(f, &[limits])?;
        return crate::functions::elementary::piecewise::piecewise(&[(value, condition), (unevaluated, always)])
            .map(Some);
    }
    let value: Basic = crate::simplify::powsimp::powsimp_default(&s2(&subs(&g, &n, b)?, &at_start)?)?;
    if checked && has_undefined(&value) {
        return Ok(None);
    }
    Ok(Some(value))
}

/// The sum of `f`, a C-finite term of `k`, from `a` to `b` (`b` may be `oo`),
/// `None` when `f` is not of the form of this module or no closed form is
/// found.
///
/// The terms are sums of products of polynomials of `k`, geometric terms
/// `c**k` and powers of `fibonacci`, `lucas`, `tribonacci` (numbers and
/// polynomials) and `chebyshevt`, `chebyshevu` of `alpha*k + beta` (integers
/// `alpha != 0` and `beta`). The value of an infinite sum carries its condition
/// of convergence on the ratios of the geometric terms (`Piecewise` with the
/// sum itself otherwise); a sum which diverges is `None`. The value holds for
/// every integer upper limit, below the lower one by Karr's convention; the
/// isolated values of the parameters at which it is undefined are not cases
/// here ([`eval_sum`](super::summations::eval_sum) adds them). The functions
/// defined from an index on (`tribonacci` from 0, `fibonacci(m, x)` from 1)
/// need an integer lower limit, and the result is written with them at indices
/// where they are defined for the empty sum (`cfinite_sum`).
pub fn cfinite_sum(f: &Basic, k: &Basic, a: &Basic, b: &Basic) -> R2 {
    if !has_atoms(f) {
        return Ok(None);
    }
    Ok(crate::timeout::attempt_within(crate::settings::settings().timeout, || evaluated(f, k, a, b))?.flatten())
}

/// The method of [`super::sum_methods`]: the sums of C-finite terms (a cheap
/// test first: the term has one of the functions). The functions defined from
/// an index on (`tribonacci`, `fibonacci(m, x)`) are taken in infinite sums
/// only: the cases of [`eval_sum`](super::summations::eval_sum) evaluate a
/// finite sum below its range (Karr's convention), where they raise
/// `ValueError`; [`cfinite_sum`] sums them (`cfinite_sum_method`).
pub fn cfinite_sum_method(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R2 {
    if !has_atoms(f) {
        return Ok(None);
    }
    let bounded_below = |node: &Basic| family_of(node).is_some_and(|family| family.lowest().is_some());
    if !matches!(b.head(), Head::Infinity) && f.preorder().iter().any(bounded_below) {
        return Ok(None);
    }
    cfinite_sum(f, i, a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::printing::sstr;
    use crate::functions::combinatorial::numbers::fibonacci;

    fn symbols() -> (Basic, Basic) {
        let integer = [(Predicate::integer, true)];
        (
            crate::core::Symbol::new("k", &integer).0,
            crate::core::Symbol::new("n", &integer).0,
        )
    }

    fn shown(f: &Basic, k: &Basic, a: i64, b: &Basic) -> String {
        sstr(&cfinite_sum(f, k, &int(a), b).unwrap().unwrap())
    }

    #[test]
    fn choices_in_lexicographic_order() {
        assert_eq!(with_replacement(2, 2), vec![vec![0, 0], vec![0, 1], vec![1, 1]]);
        assert_eq!(with_replacement(3, 0), vec![Vec::<usize>::new()]);
        assert_eq!(with_replacement(3, 3).len(), 10);
    }

    #[test]
    fn logarithms_of_the_roots() {
        assert!((((1.0 + 5f64.sqrt()) / 2.0).ln() - LOG_GOLDEN).abs() < 1e-15);
        assert!((1.839_286_755_214_161_2_f64.ln() - LOG_TRIBONACCI).abs() < 1e-15);
    }

    /// The doctests of the module and of `cfinite_sum`.
    #[test]
    fn doctests() {
        let (k, n) = symbols();
        let fk: Basic = fibonacci(&k, None).unwrap();
        assert_eq!(shown(&fk, &k, 0, &n), "fibonacci(n + 2) - 1");
        let square: Basic = pw(&fk, &int(2)).unwrap();
        assert_eq!(shown(&square, &k, 0, &n), "fibonacci(n)*fibonacci(n + 1)");
        let halved: Basic = d2(&fk, &pw(&int(2), &k).unwrap()).unwrap();
        assert_eq!(shown(&halved, &k, 0, &Basic::oo()), "2");
        let weighted: Basic = m2(&k, &fk).unwrap();
        assert_eq!(
            shown(&weighted, &k, 0, &n),
            "n*fibonacci(n + 2) - fibonacci(n + 3) + 2"
        );
        let next: Basic = fibonacci(&a2(&k, &int(1)).unwrap(), None).unwrap();
        assert_eq!(
            shown(&m2(&fk, &next).unwrap(), &k, 0, &n),
            "-(-1)**n/2 + fibonacci(n + 1)**2 - 1/2"
        );
        let x: Basic = crate::core::Symbol::new("x", &[]).0;
        let generating: Basic = m2(&fk, &pw(&x, &k).unwrap()).unwrap();
        assert_eq!(
            shown(&generating, &k, 0, &Basic::oo()),
            "Piecewise((-x/(x**2 + x - 1), Abs(x) < -1/2 + sqrt(5)/2), (Sum(x**k*fibonacci(k), (k, 0, oo)), True))"
        );
        let tribonacci: Basic = atom(Family::Tribonacci, &k, None).unwrap();
        assert_eq!(
            shown(&tribonacci, &k, 0, &n),
            "-tribonacci(n + 1)/2 + tribonacci(n + 3)/2 - 1/2"
        );
    }
}
