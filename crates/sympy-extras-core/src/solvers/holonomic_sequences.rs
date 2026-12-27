//! Port of `sympy_extras/solvers/holonomic_sequences.py`, whose documentation follows.
//!
//! Holonomic (P-recursive) sequences: guessing, closure properties,
//! generating functions and asymptotics.
//!
//! A sequence `a(0), a(1), \ldots` of rational numbers is *holonomic* (or
//! *P-recursive*) when it satisfies a linear recurrence with polynomial
//! coefficients,
//!
//! `p_r(n)\, a(n + r) + \cdots + p_1(n)\, a(n + 1) + p_0(n)\, a(n) = 0.`
//!
//! A `HolonomicSequence` is such a recurrence over `\mathbb{Q}[n]`
//! together with its *start* `s`, the first `n` from which it holds, and the
//! initial values `a(0), \ldots, a(m - 1)`: as many as are needed for the
//! recurrence to determine every later value, that is up to beyond the last
//! integer zero `n \ge s` of the leading coefficient `p_r`. The values before
//! `s` are free (the recurrence says nothing about them), so that a
//! recurrence which holds only from some index on, as the closure
//! properties and the conversions from differential equations produce them,
//! needs no artificial factor. The representation is exact: every later
//! term is computed by the recurrence over `\mathbb{Q}`.
//!
//! # The algorithms
//!
//! * **Guessing** (`guess_holonomic_sequence`): the recurrence of
//!   least size is searched among the first terms only (Hermite–Padé
//!   linear algebra, `guess_recurrence`,
//!   [Kauers2009]) and accepted only when it also holds on the terms held
//!   back, which the search has not seen. `find_linear_recurrence` does
//!   the same for constant coefficients with the Berlekamp–Massey algorithm.
//!   A guess is a conjecture; `minimized` proves the
//!   guess of a smaller recurrence for a sequence which is already holonomic.
//! * **Closure properties** (`__add__`, the
//!   termwise product `__mul__`,
//!   `partial_sums`,
//!   `apply_operator`): for `n \ge b` (`b` past the
//!   start and the zeros of the leading coefficient) the recurrence writes
//!   every shift `a(n + k)` as a combination
//!   `\sum_{j < r} c_{k,j}(n)\, a(n + j)` with rational functions
//!   `c_{k,j} \in \mathbb{Q}(n)`; the shifts of a sum, a product or a partial
//!   sum are vectors in the space spanned by the products of these bases, and
//!   the first linear dependency among them over `\mathbb{Q}(n)` is a
//!   recurrence of the result which holds for `n \ge b` exactly (the
//!   identity of rational functions holds wherever they are defined)
//!   [SalvyZimmermann1994], [KauersPaule2011], Section 7. The Cauchy product
//!   (`cauchy_product`) is the product of the
//!   generating functions: the same linear algebra over `\mathbb{Q}(x)` on
//!   the derivatives `f^{(i)} g^{(j)}`, an identity of formal power series.
//!   The dependency is found by evaluating the vectors at a point (vectors
//!   independent there are independent), then computed exactly by Cramer's
//!   rule with minors interpolated from their values below a degree bound,
//!   and checked on every coordinate.
//!   `minimized` guesses a smaller recurrence from
//!   the terms and proves it: the guessed operator applied to the sequence is
//!   a holonomic sequence whose first terms, enough to determine it, vanish.
//! * **Generating functions**: with `\theta = x\, d/dx`, the recurrence
//!   holding for `n \ge s` gives
//!   `\sum_i x^{r-i} p_i(\theta - i)\, f(x) = g(x)` for
//!   `f = \sum a(n) x^n`, a polynomial `g` of degree below `s + r` computed
//!   from the first terms (`differential_equation`,
//!   gfun's `rectodiffeq` [SalvyZimmermann1994]); `g D - g'` applied to
//!   both sides makes the equation homogeneous. Conversely, the coefficient
//!   of `x^N` in `\sum_k Q_k(x) f^{(k)}(x) = g(x)` is a recurrence for the
//!   Taylor coefficients (`HolonomicFunction`, `diffeqtorec`) which
//!   holds from `N` past the degree of `g` on, the relations below being
//!   conditions on the initial values, checked.
//! * **Asymptotics**: the Newton polygon of the recurrence (the upper convex
//!   hull of the points `(i, \deg p_i)`) gives the leading terms of its
//!   formal solutions in the sense of Birkhoff and Trjitzinsky
//!   [Birkhoff1930], [WimpZeilberger1985]: an edge of slope `-\mu` and a
//!   root `\rho` of its characteristic polynomial give the growth
//!   `n!^\mu \rho^n n^\alpha`, `\alpha` from the next order when `\rho` is
//!   simple and `\mu` an integer (`formal_solutions`).
//!   `asymptotic_estimate` proves the leading term of
//!   the sequence itself in two cases: a recurrence of order one, where the
//!   sequence is a product of gamma functions and the constant is exact; and
//!   a recurrence whose Newton polygon is a single edge of integer slope with
//!   distinct roots, one of them real and of largest modulus (or a recurrence
//!   of order two with two such edges, [WongLi1992]), where the
//!   theorem of Birkhoff and Adams [Birkhoff1911], [Adams1928] gives a basis
//!   of solutions `y_j(n) \sim n!^\mu \rho_j^n n^{\alpha_j}` and an exact
//!   certificate shows that the sequence has a nonzero component on the
//!   dominant one: a cone of vectors `x` with `L x_i \le x_{i+1} \le U x_i`,
//!   `L` above the modulus of every other root, mapped into itself by the
//!   recurrence for every `n \ge N` (polynomial inequalities in `n`, decided
//!   by exact real root isolation), which contains the state of the sequence
//!   at some `n \ge N`. The constant is then known by its sign only.
//!
//! Behaviour decisions (also in `docs/conventions.md`):
//!
//! * a recurrence holds from its start `s` on, the values before are free;
//!   the representation keeps the least number of initial values which
//!   determine the sequence, and the constructor checks the given values
//!   against the recurrence;
//! * the growth is written `factorial(n)**mu*rho**n*n**alpha` (not with
//!   `gamma(n)`);
//! * the differential equation of the generating function is inhomogeneous
//!   unless `homogeneous=True` is asked;
//! * `asymptotic_estimate` returns `None` when the
//!   leading term cannot be proved, never a conjecture.
//!
//! # References
//!
//! * [SalvyZimmermann1994] B. Salvy, P. Zimmermann, *GFUN: a Maple package
//!   for the manipulation of generating and holonomic functions in one
//!   variable*, ACM Transactions on Mathematical Software 20 (1994),
//!   163-177.
//! * [Kauers2009] M. Kauers, *Guessing handbook*, RISC Report 09-07,
//!   Johannes Kepler Universität Linz, 2009.
//! * [KauersPaule2011] M. Kauers, P. Paule, *The Concrete Tetrahedron*,
//!   Springer, 2011, Sections 7.1-7.3.
//! * [Stanley1980] R. P. Stanley, *Differentiably finite power series*,
//!   European Journal of Combinatorics 1 (1980), 175-188.
//! * [Birkhoff1911] G. D. Birkhoff, *General theory of linear difference
//!   equations*, Transactions of the AMS 12 (1911), 243-284.
//! * [Adams1928] C. R. Adams, *On the irregular cases of the linear ordinary
//!   difference equation*, Transactions of the AMS 30 (1928), 507-541.
//! * [Birkhoff1930] G. D. Birkhoff, *Formal theory of irregular linear
//!   difference equations*, Acta Mathematica 54 (1930), 205-246.
//! * [WimpZeilberger1985] J. Wimp, D. Zeilberger, *Resurrecting the
//!   asymptotics of linear recurrences*, Journal of Mathematical Analysis
//!   and Applications 111 (1985), 162-176.
//! * [CharGeddesGonnet1989] B. W. Char, K. O. Geddes, G. H. Gonnet, *GCDHEU:
//!   heuristic polynomial GCD algorithm based on integer GCD computation*,
//!   Journal of Symbolic Computation 7 (1989), 31-48.
//! * [WongLi1992] R. Wong, H. Li, *Asymptotic expansions for second-order
//!   linear difference equations*, Journal of Computational and Applied
//!   Mathematics 41 (1992), 65-94.
//! * [Elaydi2005] S. Elaydi, *An Introduction to Difference Equations*, 3rd
//!   ed., Springer, 2005, Chapter 8 (Poincaré, Perron, Birkhoff–Adams).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;

use crate::core::basic::{Basic, Head, UndefinedFunction};
use crate::core::function::{derivative_counts, diff, expand_default as expand};
use crate::core::subs::subs;
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::combinatorial::factorials::factorial;
use crate::functions::special::gamma_functions::gamma;
use crate::numbers::{denom, gcd, lcm, numer, rat, rat_ceil, rat_floor, rat_from_parts, recip, Int, Rat};
use crate::polys::complexrootof::rootof;
use crate::polys::densearith::{dup_add, dup_mul, dup_mul_ground, dup_neg, dup_quo, dup_rem, dup_sub};
use crate::polys::densetools::{dup_clear_denoms, dup_diff, dup_eval, dup_monic, dup_shift};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::fractionfield::{FracElement, FractionField};
use crate::polys::domains::polynomialring::PolynomialRing;
use crate::polys::domains::rationalfield::{RationalField, QQ};
use crate::polys::domains::{IntegerRing, ZZ};
use crate::polys::euclidtools::{dup_invert, dup_lcm, dup_qq_gcd};
use crate::polys::factortools::dup_qq_factor;
use crate::polys::heuristicgcd::heugcd;
use crate::polys::polytools::Poly;
use crate::polys::rings::{MonomialOrder, PolyElement, PolyRing, Terms};
use crate::polys::rootisolation::{dup_count_real_roots, dup_isolate_real_roots, dup_refine_real_root};
use crate::simplify::radsimp::{denom_of, numer_of};
use crate::solvers::recurr::{applications, integer_value};
use crate::solvers::recurrence_systems::{difference, function_of, index_of, linear_combination};

type R = PolyResult<Basic>;

/// A dense polynomial over `QQ`, highest degree first.
pub type Polynomial = Vec<Rat>;

/// The coefficients `p_0, ..., p_r` of a recurrence, or `Q_0, ..., Q_d` of a
/// differential equation.
pub type Operator = Vec<Polynomial>;

/// A rational function of `QQ(n)` (or `QQ(x)`).
type RationalFunction = FracElement<Rat>;

/// The default share of the terms held back to check a guess (`_HELD_BACK`).
const HELD_BACK: usize = 5;

/// How far past the bound of the cone certificate the state of the sequence is
/// searched for (`_CERTIFICATE_SEARCH`).
const CERTIFICATE_SEARCH: i64 = 400;

/// The largest order for which the cone certificate (`2**(r - 1)` rays) is
/// tried (`_CERTIFICATE_ORDER`).
const CERTIFICATE_ORDER: usize = 8;

// ---------------------------------------------------------------------------
// dense polynomials over QQ

fn integer(n: i64) -> Rat {
    rat(n, 1)
}
fn one() -> Polynomial {
    vec![Rat::ONE]
}
fn plus(p: &[Rat], q: &[Rat]) -> Polynomial {
    dup_add(p, q, &QQ)
}
fn times(p: &[Rat], q: &[Rat]) -> Polynomial {
    dup_mul(p, q, &QQ)
}
fn scaled(p: &[Rat], c: &Rat) -> Polynomial {
    dup_mul_ground(p, c, &QQ)
}

/// An integer as a machine integer: the indices of a sequence.
fn index(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| value_error(format!("the index {} is too large", n)))
}

/// A value as a fraction; `Value` for a value which is not a rational number
/// (`_fraction`).
pub fn fraction(value: &Basic) -> PolyResult<Rat> {
    value
        .as_rational()
        .cloned()
        .ok_or_else(|| value_error(format!("{} is not a rational number", value)))
}

/// The polynomial without its leading zeros (`_polynomial`).
fn polynomial(coefficients: &[Rat]) -> Polynomial {
    coefficients.iter().skip_while(|c| **c == Rat::ZERO).cloned().collect()
}

fn value(p: &[Rat], at: i64) -> Rat {
    dup_eval(p, &integer(at), &QQ)
}

/// `p(n + h)` (`_shifted`).
fn shifted(p: &[Rat], h: i64) -> Polynomial {
    dup_shift(p, &integer(h), &QQ)
}

/// The coefficient of `n**k` (`_coefficient`).
fn coefficient(p: &[Rat], k: i64) -> Rat {
    let index: i64 = p.len() as i64 - 1 - k;
    match usize::try_from(index) {
        Ok(index) => p.get(index).cloned().unwrap_or(Rat::ZERO),
        Err(_) => Rat::ZERO,
    }
}

/// `prod (n - root)` (`_linear_product`).
fn linear_product(roots: impl Iterator<Item = i64>) -> Polynomial {
    roots.fold(one(), |result, root| times(&result, &[Rat::ONE, integer(-root)]))
}

/// The integer roots of `p`, increasing (the real roots isolated in intervals
/// narrower than one, the integers in them tested exactly) (`_integer_roots`).
fn integer_roots(p: &[Rat]) -> PolyResult<Vec<i64>> {
    if p.len() <= 1 {
        return Ok(Vec::new());
    }
    let mut roots: Vec<i64> = Vec::new();
    for ((lo, hi), _) in dup_isolate_real_roots(p, Some(&rat(1, 2))) {
        let last: Int = rat_floor(&hi);
        let mut candidate: Int = rat_ceil(&lo);
        while candidate <= last {
            if dup_eval(p, &Rat::from(candidate.clone()), &QQ) == Rat::ZERO {
                roots.push(index(&candidate)?);
            }
            candidate += Int::ONE;
        }
    }
    roots.sort_unstable();
    roots.dedup();
    Ok(roots)
}

/// The first `n >= start` from which the leading coefficient has no more
/// integer zeros (`_first_regular`).
fn first_regular(operator: &[Polynomial], start: i64) -> PolyResult<i64> {
    let mut first: i64 = start;
    for root in integer_roots(&operator[operator.len() - 1])? {
        if root >= first {
            first = root + 1;
        }
    }
    Ok(first)
}

/// The polynomials times one rational number: integer coefficients without
/// common factor, the leading coefficient of the last nonzero polynomial
/// positive (`_primitive`).
fn primitive(operator: &[Polynomial]) -> Operator {
    let mut common: Int = Int::ONE;
    let mut content: Int = Int::ZERO;
    for c in operator.iter().flatten() {
        common = lcm(&common, &denom(c));
    }
    let whole: Rat = Rat::from(common.clone());
    for c in operator.iter().flatten() {
        content = gcd(&content, &numer(&(c * &whole)));
    }
    if content.is_zero() {
        return operator.to_vec();
    }
    let mut factor: Rat = rat_from_parts(common, content);
    if operator
        .iter()
        .rev()
        .find(|p| !p.is_empty())
        .is_some_and(|p| p[0] < Rat::ZERO)
    {
        factor = -factor;
    }
    operator
        .iter()
        .map(|p| p.iter().map(|c| c * &factor).collect())
        .collect()
}

/// The monic gcd over `QQ`: the heuristic gcd over `ZZ` (by evaluation at a
/// large integer, [CharGeddesGonnet1989]), the subresultants when it fails
/// (`_fast_gcd`).
fn fast_gcd(f: &[Rat], g: &[Rat]) -> PolyResult<Polynomial> {
    let ring: Arc<PolyRing<IntegerRing>> = PolyRing::new(ZZ, vec!["x".to_string()], MonomialOrder::Lex)?;
    let element = |p: &[Rat]| -> PolyElement<IntegerRing> {
        let cleared: Polynomial = dup_clear_denoms(p, &QQ).1;
        let mut terms: Terms<Int> = Terms::new();
        for (i, c) in cleared.iter().enumerate() {
            terms.insert(vec![(cleared.len() - 1 - i) as u32], numer(c));
        }
        ring.from_dict(terms)
    };
    let h: PolyElement<IntegerRing> = match heugcd(&element(f), &element(g)) {
        Ok((h, _, _)) => h,
        Err(PolyError::HeuristicGCDFailed(_)) => return Ok(dup_qq_gcd(f, g)),
        Err(error) => return Err(error),
    };
    let degree: usize = h.degree().max(0) as usize;
    let mut dense: Polynomial = vec![Rat::ZERO; degree + 1];
    for (monomial, c) in &h.terms {
        dense[degree - monomial[0] as usize] = Rat::from(c.clone());
    }
    dup_monic(&dense, &QQ)
}

/// The monic gcd of the nonzero polynomials (`_gcd_content`).
///
/// With more than two, the gcd `g` of two linear combinations of them first:
/// the gcd of all divides `g`, and when `g` divides each of them it is the gcd
/// (one gcd instead of one per polynomial).
fn gcd_content(polynomials: &[Polynomial]) -> PolyResult<Polynomial> {
    let nonzero: Vec<&Polynomial> = polynomials.iter().filter(|p| !p.is_empty()).collect();
    if nonzero.len() > 2 {
        let mut first: Polynomial = Vec::new();
        let mut second: Polynomial = Vec::new();
        for (i, p) in nonzero.iter().enumerate() {
            let k: i64 = i as i64;
            first = plus(&first, &scaled(p, &integer(k + 1)));
            let sign: i64 = if i % 2 == 0 { 1 } else { -1 };
            second = plus(&second, &scaled(p, &integer((k + 2) * (k + 2) + sign)));
        }
        if !first.is_empty() && !second.is_empty() {
            let g: Polynomial = fast_gcd(&first, &second)?;
            let mut divides: bool = true;
            for p in &nonzero {
                divides = divides && dup_rem(p, &g, &QQ)?.is_empty();
            }
            if divides {
                return Ok(g);
            }
        }
    }
    let mut result: Polynomial = Vec::new();
    for p in nonzero {
        result = if result.is_empty() {
            p.clone()
        } else {
            fast_gcd(&result, p)?
        };
    }
    Ok(if result.is_empty() { one() } else { result })
}

/// The polynomials divided by their common divisor (`_divided`).
fn divided(polynomials: &[Polynomial], g: &[Rat]) -> PolyResult<Operator> {
    if g.len() <= 1 {
        return Ok(polynomials.to_vec());
    }
    polynomials.iter().map(|p| dup_quo(p, g, &QQ)).collect()
}

/// `(n + start)(n + start + 1)...(n + start + count - 1)` (`_rising`).
fn rising(start: i64, count: i64) -> Polynomial {
    linear_product((0..count).map(|j| -(start + j)))
}

/// `(n + shift)(n + shift - 1)...(n + shift - count + 1)` (`_falling_at`).
fn falling_at(shift: i64, count: i64) -> Polynomial {
    linear_product((0..count).map(|j| -(shift - j)))
}

fn sum2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn product2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn power(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}

/// The polynomial as an expression in `x` (`_polynomial_expr`).
fn polynomial_expr(p: &[Rat], x: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in p.iter().enumerate().filter(|(_, c)| **c != Rat::ZERO) {
        let monomial: Basic = power(x, &Basic::int((p.len() - 1 - k) as i64))?;
        terms.push(product2(&Basic::from_rational(c.clone()), &monomial)?);
    }
    crate::core::add::add(&terms)
}

fn format_number(value: &Rat) -> String {
    if value.is_int() {
        return numer(value).to_string();
    }
    format!("Fraction({}, {})", numer(value), denom(value))
}

fn format_numbers(values: &[Rat]) -> String {
    values.iter().map(format_number).collect::<Vec<String>>().join(", ")
}

fn format_polynomials(operator: &[Polynomial]) -> String {
    let shown: Vec<String> = operator.iter().map(|p| format!("[{}]", format_numbers(p))).collect();
    format!("[{}]", shown.join(", "))
}

// ---------------------------------------------------------------------------
// rational functions

fn field() -> FractionField<RationalField> {
    FractionField::new(PolynomialRing::new(QQ, "n"))
}

/// `a(n + h)`: shifts keep the fraction reduced and the denominator monic
/// (`_rf_shift`).
fn rf_shift(a: &RationalFunction, h: i64) -> RationalFunction {
    if a.numer.is_empty() {
        return a.clone();
    }
    FracElement {
        numer: shifted(&a.numer, h),
        denom: shifted(&a.denom, h),
    }
}

/// A vector of rational functions: polynomials over a common denominator.
#[derive(Clone)]
struct Column {
    entries: Vec<Polynomial>,
    denominator: Polynomial,
}

impl Column {
    /// The vector over the common denominator of its entries (`_cleared`).
    fn cleared(vector: &[RationalFunction]) -> PolyResult<Column> {
        let mut d: Polynomial = one();
        for c in vector.iter().filter(|c| !c.numer.is_empty()) {
            d = dup_lcm(&d, &c.denom, &QQ);
        }
        let mut entries: Vec<Polynomial> = Vec::new();
        for c in vector {
            entries.push(if c.numer.is_empty() {
                Vec::new()
            } else {
                times(&c.numer, &dup_quo(&d, &c.denom, &QQ)?)
            });
        }
        Ok(Column {
            entries,
            denominator: d,
        })
    }

    fn has_pole(&self, at: &Rat) -> bool {
        dup_eval(&self.denominator, at, &QQ) == Rat::ZERO
    }

    /// The values of the entries (`_column_value`).
    fn value(&self, at: &Rat) -> Vec<Rat> {
        let d: Rat = dup_eval(&self.denominator, at, &QQ);
        self.entries.iter().map(|p| dup_eval(p, at, &QQ) / &d).collect()
    }
}

/// The polynomials `l_0, ..., l_K` (`l_K` nonzero, `K` least) of the first
/// linear dependency `sum l_k v_k = 0` over `QQ(n)` of the vectors `v_0, v_1,
/// ...` of length `dimension` (`_dependency`).
///
/// The vectors are evaluated at a point which is no pole of theirs: while they
/// are independent there they are independent over `QQ(n)` (a dependency over
/// `QQ(n)` specialises). At the first dependency there, `K` rows on which `v_0,
/// ..., v_(K-1)` are independent are chosen, and the kernel of these rows
/// (one-dimensional) is computed by Cramer's rule, its minors interpolated from
/// their values at as many points as their degree bound needs; the vector is
/// then checked exactly on all the rows (a dependency at the point only is
/// rejected: then the vectors are independent and the search goes on).
fn dependency(vectors: &mut dyn FnMut(usize) -> PolyResult<Column>, dimension: usize) -> PolyResult<Operator> {
    let mut columns: Vec<Column> = Vec::new();
    let mut point: Rat = rat(1009, 13);
    let mut values: Vec<Vec<Rat>> = Vec::new();
    for size in 0..=dimension {
        crate::timeout::check()?;
        columns.push(vectors(size)?);
        let mut moved: bool = false;
        while columns.iter().any(|column| column.has_pole(&point)) {
            point += Rat::ONE;
            moved = true;
        }
        if moved {
            values = columns[..size].iter().map(|column| column.value(&point)).collect();
        }
        values.push(columns[size].value(&point));
        let rows = |width: usize| -> Vec<Vec<Rat>> {
            (0..dimension)
                .map(|i| values[..width].iter().map(|v| v[i].clone()).collect())
                .collect()
        };
        if QQ.nullspace(&rows(size + 1), size + 1)?.is_empty() {
            continue;
        }
        if let Some(found) = cramer_dependency(&columns, &rows(size))? {
            return Ok(found);
        }
        point += Rat::ONE;
        while columns.iter().any(|column| column.has_pole(&point)) {
            point += Rat::ONE;
        }
        values = columns.iter().map(|column| column.value(&point)).collect();
    }
    // (Python raises RuntimeError: more vectors than their dimension are
    // dependent)
    Err(PolyError::Arithmetic(format!(
        "no linear dependency among {} vectors of length {}",
        dimension + 1,
        dimension
    )))
}

/// Indices of `count` rows of the matrix of rank `count`, linearly independent
/// (`_independent_rows`).
fn independent_rows(matrix: &[Vec<Rat>], count: usize) -> Vec<usize> {
    let mut basis: Vec<(usize, Vec<Rat>)> = Vec::new();
    let mut chosen: Vec<usize> = Vec::new();
    for (index, row) in matrix.iter().enumerate() {
        if chosen.len() == count {
            break;
        }
        let mut r: Vec<Rat> = row.clone();
        for (pivot, b) in &basis {
            if r[*pivot] != Rat::ZERO {
                let factor: Rat = r[*pivot].clone();
                r = r.iter().zip(b).map(|(x, y)| x - &factor * y).collect();
            }
        }
        if let Some(p) = r.iter().position(|x| *x != Rat::ZERO) {
            let lead: Rat = r[p].clone();
            basis.push((p, r.iter().map(|x| x / &lead).collect()));
            chosen.push(index);
        }
    }
    chosen
}

/// `det A` and the solution of `A x = b`, or `None` when `A` is singular
/// (`_solved`).
fn solved(matrix: Vec<Vec<Rat>>, rhs: Vec<Rat>) -> Option<(Rat, Vec<Rat>)> {
    let size: usize = matrix.len();
    let mut rows: Vec<Vec<Rat>> = matrix;
    for (row, b) in rows.iter_mut().zip(rhs) {
        row.push(b);
    }
    let mut det: Rat = Rat::ONE;
    for j in 0..size {
        let pivot: usize = (j..size).find(|i| rows[*i][j] != Rat::ZERO)?;
        if pivot != j {
            rows.swap(j, pivot);
            det = -det;
        }
        let p: Rat = rows[j][j].clone();
        det *= &p;
        let normal: Vec<Rat> = rows[j].iter().map(|x| x / &p).collect();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != j && row[j] != Rat::ZERO {
                let factor: Rat = row[j].clone();
                *row = row.iter().zip(&normal).map(|(x, y)| x - &factor * y).collect();
            }
        }
        rows[j] = normal;
    }
    Some((det, rows.iter().map(|row| row[size].clone()).collect()))
}

/// The polynomial of degree below `len(points)` with these values (Newton's
/// divided differences) (`_interpolated`).
fn interpolated(points: &[Rat], values: &[Rat]) -> Polynomial {
    let mut coefficients: Vec<Rat> = values.to_vec();
    let count: usize = points.len();
    for level in 1..count {
        for i in (level..count).rev() {
            let step: Rat = &points[i] - &points[i - level];
            coefficients[i] = (&coefficients[i] - &coefficients[i - 1]) / step;
        }
    }
    let mut result: Polynomial = Vec::new();
    for i in (0..count).rev() {
        let constant: Polynomial = polynomial(std::slice::from_ref(&coefficients[i]));
        result = plus(&times(&result, &[Rat::ONE, -points[i].clone()]), &constant);
    }
    result
}

/// The dependency of the last of these vectors on the others, `K` of them
/// independent (`sample`: their values at a point), or `None` when there is none
/// (`_cramer_dependency`).
fn cramer_dependency(columns: &[Column], sample: &[Vec<Rat>]) -> PolyResult<Option<Operator>> {
    let size: usize = columns.len() - 1;
    let dimension: usize = columns[0].entries.len();
    // each column times its denominator: polynomial entries
    let rows: Vec<usize> = independent_rows(sample, size);
    let degree = |k: usize, i: usize| -> i64 { columns[k].entries[i].len() as i64 - 1 };
    let by_columns: i64 = if size > 0 {
        let tops: Vec<i64> = (0..=size)
            .map(|k| rows.iter().map(|i| degree(k, *i)).max().unwrap_or(-1))
            .collect();
        tops.iter().sum::<i64>() - tops.iter().min().copied().unwrap_or(0)
    } else {
        0
    };
    let by_rows: i64 = rows
        .iter()
        .map(|i| (0..=size).map(|k| degree(k, *i)).max().unwrap_or(-1))
        .sum();
    let bound: i64 = by_columns.min(by_rows).max(0);
    let mut points: Vec<Rat> = Vec::new();
    let mut minors: Vec<Vec<Rat>> = vec![Vec::new(); size + 1];
    let mut t: Rat = Rat::ZERO;
    while points.len() as i64 <= bound {
        crate::timeout::check()?;
        t += Rat::ONE;
        let entry = |k: usize, i: usize| dup_eval(&columns[k].entries[i], &t, &QQ);
        let matrix: Vec<Vec<Rat>> = rows.iter().map(|i| (0..size).map(|k| entry(k, *i)).collect()).collect();
        let rhs: Vec<Rat> = rows.iter().map(|i| entry(size, *i)).collect();
        let Some((det, solution)) = solved(matrix, rhs) else {
            continue;
        };
        points.push(t.clone());
        for (minor, x) in minors.iter_mut().zip(&solution) {
            minor.push(-(&det * x));
        }
        minors[size].push(det);
    }
    let kernel: Vec<Polynomial> = minors.iter().map(|m| interpolated(&points, m)).collect();
    // the check on every row: sum_k m_k(n) entries_k(n) = 0
    for i in 0..dimension {
        let mut total: Polynomial = Vec::new();
        for (m, column) in kernel.iter().zip(columns) {
            total = plus(&total, &times(m, &column.entries[i]));
        }
        if !total.is_empty() {
            return Ok(None);
        }
    }
    // sum_k m_k entries_k = sum_k (m_k d_k) v_k
    Ok(Some(
        kernel
            .iter()
            .zip(columns)
            .map(|(m, c)| times(m, &c.denominator))
            .collect(),
    ))
}

// ---------------------------------------------------------------------------
// holonomic sequences

/// The operator without zero polynomials at either end (a zero `p_0` shifts the
/// recurrence down and its start up) and primitive (`_normalized`).
fn normalized(operator: &[Polynomial], start: i64) -> PolyResult<(Operator, i64)> {
    let mut operator: Operator = operator.to_vec();
    let mut start: i64 = start;
    while operator.last().is_some_and(|p| p.is_empty()) {
        operator.pop();
    }
    if operator.is_empty() {
        return Err(value_error("the recurrence is zero".to_string()));
    }
    while operator[0].is_empty() {
        // sum_{i >= 1} p_i(n) a(n + i) = 0 for n >= s is
        // sum_j p_{j+1}(m - 1) a(m + j) = 0 for m >= s + 1
        operator = operator[1..].iter().map(|p| shifted(p, -1)).collect();
        start += 1;
    }
    Ok((primitive(&operator), start))
}

/// The number of values which determine a solution of the normalised operator.
fn needed_values(operator: &[Polynomial], start: i64) -> PolyResult<i64> {
    Ok(first_regular(operator, start)? + operator.len() as i64 - 1)
}

/// `sum_i p_i(n) a(n + i)`, `n >= 0` (`_relation`).
fn relation(integers: &[Vec<Int>], values: &[Rat], n: i64) -> Rat {
    let mut total: Rat = Rat::ZERO;
    for (p, value) in integers.iter().zip(&values[n as usize..]) {
        if !p.is_empty() && *value != Rat::ZERO {
            total += Rat::from(integer_value_at(p, n)) * value;
        }
    }
    total
}

/// `_integer_value`.
fn integer_value_at(p: &[Int], at: i64) -> Int {
    let at: Int = Int::from(at);
    p.iter().fold(Int::ZERO, |value, c| value * &at + c)
}

/// A sequence of rational numbers with a linear recurrence with polynomial
/// coefficients (`HolonomicSequence`).
///
/// The recurrence `sum_i p_i(n) a(n + i) = 0` holds for `n >= start`;
/// `coefficients` are the polynomials `p_0, ..., p_r` (dense lists, highest
/// degree first, integer coefficients without common factor), `initial` the
/// values `a(0), ..., a(m - 1)` which determine the sequence: `m - r` is past
/// `start` and past the integer zeros of the leading coefficient `p_r`. More
/// initial values may be given: they are checked against the recurrence (`Value`
/// when they do not satisfy it) and only the necessary ones are kept. A zero
/// `p_0` shifts the recurrence down and its start up.
#[derive(Debug, Clone)]
pub struct HolonomicSequence {
    /// the polynomials `p_0, ..., p_r`
    pub coefficients: Operator,
    /// the first `n` at which the recurrence holds
    pub start: i64,
    /// the values which determine the sequence
    pub initial: Vec<Rat>,
    /// the first `n` from which the recurrence determines `a(n + r)`
    pub base: i64,
    integers: Vec<Vec<Int>>,
    /// the terms computed so far (a cache)
    terms: RefCell<Vec<Rat>>,
}

impl HolonomicSequence {
    /// The sequence with the recurrence of these polynomials `p_0, ..., p_r`
    /// (highest degree first), holding from `start` on, and these first values.
    pub fn new(coefficients: &[Polynomial], initial: &[Rat], start: i64) -> PolyResult<HolonomicSequence> {
        if start < 0 {
            return Err(value_error(
                "the start of a recurrence must not be negative".to_string(),
            ));
        }
        let stripped: Operator = coefficients.iter().map(|p| polynomial(p)).collect();
        let (operator, start) = normalized(&stripped, start)?;
        let r: i64 = operator.len() as i64 - 1;
        let first: i64 = first_regular(&operator, start)?;
        let needed: i64 = first + r;
        if (initial.len() as i64) < needed {
            return Err(value_error(format!(
                "{} initial values are needed, a(0), ..., a({})",
                needed,
                needed - 1
            )));
        }
        let integers: Vec<Vec<Int>> = operator.iter().map(|p| p.iter().map(numer).collect()).collect();
        for n in start..initial.len() as i64 - r {
            if relation(&integers, initial, n) != Rat::ZERO {
                return Err(value_error(format!(
                    "the values do not satisfy the recurrence at n = {}",
                    n
                )));
            }
        }
        Ok(HolonomicSequence {
            coefficients: operator,
            start,
            initial: initial[..needed as usize].to_vec(),
            base: first,
            integers,
            terms: RefCell::new(initial.to_vec()),
        })
    }

    fn zero() -> PolyResult<HolonomicSequence> {
        HolonomicSequence::new(&[one()], &[], 0)
    }

    fn constant(c: &Rat) -> PolyResult<HolonomicSequence> {
        if *c == Rat::ZERO {
            return HolonomicSequence::zero();
        }
        HolonomicSequence::new(&[vec![integer(-1)], one()], std::slice::from_ref(c), 0)
    }

    // -- the sequence

    /// The order `r` of the recurrence.
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// The largest degree of the coefficients.
    pub fn degree(&self) -> i64 {
        self.coefficients.iter().map(|p| p.len() as i64 - 1).max().unwrap_or(-1)
    }

    /// The values `a(0), ..., a(count - 1)`.
    pub fn terms(&self, count: i64) -> Vec<Rat> {
        let count: usize = count.max(0) as usize;
        let mut a = self.terms.borrow_mut();
        let r: usize = self.order();
        while a.len() < count {
            let n: usize = a.len() - r;
            let mut rest: Rat = Rat::ZERO;
            for (p, value) in self.integers[..r].iter().zip(&a[n..]) {
                if !p.is_empty() && *value != Rat::ZERO {
                    rest += Rat::from(integer_value_at(p, n as i64)) * value;
                }
            }
            a.push(-rest / Rat::from(integer_value_at(&self.integers[r], n as i64)));
        }
        a[..count].to_vec()
    }

    /// The value `a(k)`, `k >= 0`.
    pub fn term(&self, k: i64) -> Rat {
        self.terms(k + 1).pop().unwrap_or(Rat::ZERO)
    }

    /// The left-hand side `sum_i p_i(n) a(n + i)` of the recurrence.
    pub fn recurrence(&self, a: &Arc<UndefinedFunction>, n: &Basic) -> R {
        recurrence_expr(&self.coefficients, a, n)
    }

    /// Whether every term is zero.
    pub fn is_zero(&self) -> bool {
        self.initial.iter().all(|v| *v == Rat::ZERO)
    }

    /// The least `k` with `a(n) = 0` for every `n >= k`, or `None` when the
    /// sequence is not eventually zero.
    ///
    /// A window of `r` zeros at `n >= base` stays zero; going down, the
    /// recurrence determines `a(n)` from the window where `p_0(n)` does not
    /// vanish, so that the last nonzero term of an eventually zero sequence is
    /// below the base or at an integer zero of `p_0`.
    pub fn zero_from(&self) -> PolyResult<Option<i64>> {
        let r: i64 = self.order() as i64;
        let mut top: i64 = self.base;
        for root in integer_roots(&self.coefficients[0])? {
            top = top.max(root + 1);
        }
        let values: Vec<Rat> = self.terms(top + r);
        if values[top as usize..].iter().any(|v| *v != Rat::ZERO) {
            return Ok(None);
        }
        Ok(Some(
            values.iter().rposition(|v| *v != Rat::ZERO).map_or(0, |k| k as i64 + 1),
        ))
    }

    /// Whether the two sequences are equal (their difference is zero), decided
    /// exactly.
    pub fn equals(&self, other: &HolonomicSequence) -> PolyResult<bool> {
        Ok(self.sub(other)?.is_zero())
    }

    // -- the closure properties

    /// The sequence `c*a(n)`.
    pub fn scaled(&self, c: &Rat) -> PolyResult<HolonomicSequence> {
        if *c == Rat::ZERO {
            return HolonomicSequence::zero();
        }
        let initial: Vec<Rat> = self.initial.iter().map(|v| v * c).collect();
        HolonomicSequence::new(&self.coefficients, &initial, self.start)
    }

    /// The sequence `a(n + k)`, `k >= 0`.
    pub fn shifted(&self, k: i64) -> PolyResult<HolonomicSequence> {
        if k < 0 {
            return Err(value_error("a shift must not be negative".to_string()));
        }
        let operator: Operator = self.coefficients.iter().map(|p| shifted(p, k)).collect();
        let start: i64 = (self.start - k).max(0);
        let count: i64 = needed_values(&operator, start)?;
        HolonomicSequence::new(&operator, &self.terms(count + k)[k as usize..], start)
    }

    /// The sequence `-a(n)` (`__neg__`).
    pub fn neg(&self) -> PolyResult<HolonomicSequence> {
        self.scaled(&integer(-1))
    }

    /// The termwise sum (`__add__`).
    pub fn add(&self, other: &HolonomicSequence) -> PolyResult<HolonomicSequence> {
        if self.is_zero() {
            return Ok(other.clone());
        }
        if other.is_zero() {
            return Ok(self.clone());
        }
        let (mut ra, mut rb) = (Reduction::new(self)?, Reduction::new(other)?);
        let mut vectors = |k: usize| -> PolyResult<Column> {
            let mut row: Vec<RationalFunction> = ra.row(k);
            row.extend(rb.row(k));
            Column::cleared(&row)
        };
        let found: Operator = dependency(&mut vectors, self.order() + other.order())?;
        from_dependency(&found, self.base.max(other.base), &|count| {
            let pairs = self.terms(count).into_iter().zip(other.terms(count));
            pairs.map(|(x, y)| x + y).collect()
        })
    }

    /// The sum with a constant sequence.
    pub fn add_number(&self, c: &Rat) -> PolyResult<HolonomicSequence> {
        self.add(&HolonomicSequence::constant(c)?)
    }

    /// The termwise difference (`__sub__`).
    pub fn sub(&self, other: &HolonomicSequence) -> PolyResult<HolonomicSequence> {
        self.add(&other.neg()?)
    }

    /// The termwise (Hadamard) product (`__mul__`, `_hadamard`).
    pub fn mul(&self, other: &HolonomicSequence) -> PolyResult<HolonomicSequence> {
        if self.is_zero() || other.is_zero() {
            return HolonomicSequence::zero();
        }
        let k0: FractionField<RationalField> = field();
        let (mut ra, mut rb) = (Reduction::new(self)?, Reduction::new(other)?);
        let mut vectors = |k: usize| -> PolyResult<Column> {
            let (left, right) = (ra.row(k), rb.row(k));
            let mut row: Vec<RationalFunction> = Vec::new();
            for u in &left {
                row.extend(right.iter().map(|v| k0.mul(u, v)));
            }
            Column::cleared(&row)
        };
        let found: Operator = dependency(&mut vectors, self.order() * other.order())?;
        from_dependency(&found, self.base.max(other.base), &|count| {
            let pairs = self.terms(count).into_iter().zip(other.terms(count));
            pairs.map(|(x, y)| x * y).collect()
        })
    }

    /// The sequence `s(n) = a(0) + ... + a(n)` (`_partial_sums`).
    pub fn partial_sums(&self) -> PolyResult<HolonomicSequence> {
        let k0: FractionField<RationalField> = field();
        let mut ra: Reduction = Reduction::new(self)?;
        let mut sums: Vec<Vec<RationalFunction>> = vec![vec![k0.zero(); self.order()]];
        let mut vectors = |k: usize| -> PolyResult<Column> {
            // s(n + k) = s(n) + a(n + 1) + ... + a(n + k)
            while sums.len() <= k {
                let next: Vec<RationalFunction> = added(&k0, &sums[sums.len() - 1], &ra.row(sums.len()));
                sums.push(next);
            }
            let mut row: Vec<RationalFunction> = vec![k0.one()];
            row.extend(sums[k].iter().cloned());
            Column::cleared(&row)
        };
        let found: Operator = dependency(&mut vectors, self.order() + 1)?;
        from_dependency(&found, self.base, &|count| {
            let mut total: Rat = Rat::ZERO;
            let mut result: Vec<Rat> = Vec::new();
            for v in self.terms(count) {
                total += v;
                result.push(total.clone());
            }
            result
        })
    }

    /// The sequence `d(n) = sum_i l_i(n) a(n + i)` for the polynomials `l_0,
    /// l_1, ...` (highest degree first) (`_applied`).
    pub fn apply_operator(&self, coefficients: &[Polynomial]) -> PolyResult<HolonomicSequence> {
        let mut operator: Operator = coefficients.iter().map(|p| polynomial(p)).collect();
        while operator.last().is_some_and(|p| p.is_empty()) {
            operator.pop();
        }
        if operator.is_empty() || self.is_zero() {
            return HolonomicSequence::zero();
        }
        let k0: FractionField<RationalField> = field();
        let mut ra: Reduction = Reduction::new(self)?;
        let mut vectors = |k: usize| -> PolyResult<Column> {
            // d(n + k) = sum_i l_i(n + k) a(n + k + i)
            let mut total: Vec<RationalFunction> = vec![k0.zero(); self.order()];
            for (i, p) in operator.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
                let factor: RationalFunction = k0.from_ring(&shifted(p, k as i64));
                let term: Vec<RationalFunction> = ra.row(k + i).iter().map(|c| k0.mul(&factor, c)).collect();
                total = added(&k0, &total, &term);
            }
            Column::cleared(&total)
        };
        let found: Operator = dependency(&mut vectors, self.order())?;
        from_dependency(&found, self.base, &|count| {
            let terms: Vec<Rat> = self.terms(count + operator.len() as i64 - 1);
            (0..count).map(|n| applied_at(&operator, &terms, n)).collect()
        })
    }

    /// The convolution `c(n) = sum_{k=0}^{n} a(k) b(n - k)`: the coefficients of
    /// the product of the generating functions.
    pub fn cauchy_product(&self, other: &HolonomicSequence) -> PolyResult<HolonomicSequence> {
        cauchy(self, other)
    }

    /// The sequence with a recurrence of smaller order when one is found by
    /// guessing from `terms` terms (by default enough for the order and degree
    /// at hand) and proved: the guessed operator applied to the sequence
    /// vanishes ([`HolonomicSequence::apply_operator`],
    /// [`HolonomicSequence::zero_from`]). The sequence itself otherwise
    /// (`_minimized`).
    pub fn minimized(&self, terms: Option<i64>) -> PolyResult<HolonomicSequence> {
        let r: i64 = self.order() as i64;
        if r <= 1 {
            return Ok(self.clone());
        }
        let count: i64 = terms.unwrap_or_else(|| (3 * (r + 1) * (self.degree() + 2) + self.base + 10).max(40));
        let guessed = guess(&self.terms(count), Some(r as usize - 1), None)?;
        let Some(mut candidate) = guessed else {
            return Ok(self.clone());
        };
        while candidate.last().is_some_and(|p| p.is_empty()) {
            candidate.pop();
        }
        if candidate.len() < 2 {
            return Ok(self.clone());
        }
        // the proof: the candidate applied to the sequence is eventually zero
        let Some(start) = self.apply_operator(&candidate)?.zero_from()? else {
            return Ok(self.clone());
        };
        let (operator, start) = normalized(&candidate, start)?;
        let needed: i64 = needed_values(&operator, start)?;
        HolonomicSequence::new(&operator, &self.terms(needed), start)
    }

    // -- generating functions

    /// The left-hand side of the linear differential equation of the generating
    /// function `f(x) = sum a(n) x**n` (inhomogeneous, its right-hand side moved
    /// to the left, unless `homogeneous`).
    pub fn differential_equation(&self, f: &Arc<UndefinedFunction>, x: &Basic, homogeneous: bool) -> R {
        self.generating_function(homogeneous)?.as_expr(f, x)
    }

    /// The generating function `sum a(n) x**n` as the solution of a differential
    /// equation ([`HolonomicFunction`]).
    pub fn generating_function(&self, homogeneous: bool) -> PolyResult<HolonomicFunction> {
        let (mut coefficients, mut inhomogeneous) = sequence_ode(self)?;
        if homogeneous {
            coefficients = homogenized(&coefficients, &inhomogeneous)?;
            inhomogeneous = Vec::new();
        }
        HolonomicFunction::new(&coefficients, &self.initial, &inhomogeneous)
    }

    // -- asymptotics

    /// The leading terms of the formal solutions of the recurrence
    /// (Birkhoff–Trjitzinsky): for each edge of the Newton polygon and each root
    /// of its characteristic polynomial, `factorial(n)**mu*rho**n*n**alpha`,
    /// `alpha` when the root is simple and `mu` an integer (`None` otherwise:
    /// such a solution may carry `exp(c*n**(1/q))` factors and logarithms).
    pub fn formal_solutions(&self) -> PolyResult<Vec<FormalSolution>> {
        formal_solutions(&self.coefficients)
    }

    /// The leading term of the sequence as `n` tends to infinity, when it can be
    /// proved from the recurrence, `None` otherwise (see the module
    /// documentation: a recurrence of order one, or a single edge of the Newton
    /// polygon with distinct roots and a certificate of dominance).
    pub fn asymptotic_estimate(&self) -> PolyResult<Option<AsymptoticEstimate>> {
        if self.zero_from()?.is_some() {
            return Ok(Some(AsymptoticEstimate {
                constant: Some(Basic::zero()),
                sign: 0,
                factorial_power: Rat::ZERO,
                base: Basic::zero(),
                power: Basic::zero(),
                method: Proof::Zero,
            }));
        }
        if self.order() == 1 {
            return product_estimate(self).map(Some);
        }
        poincare_estimate(self)
    }
}

impl fmt::Display for HolonomicSequence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HolonomicSequence({}, [{}]",
            format_polynomials(&self.coefficients),
            format_numbers(&self.initial)
        )?;
        if self.start != 0 {
            write!(f, ", start={}", self.start)?;
        }
        write!(f, ")")
    }
}

/// `sum_i p_i(n) a(n + i)`.
fn recurrence_expr(operator: &[Polynomial], a: &Arc<UndefinedFunction>, n: &Basic) -> R {
    let mut result: Basic = Basic::zero();
    for (i, p) in operator.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        let ahead: Basic = a.apply(vec![sum2(n, &Basic::int(i as i64))?])?;
        result = sum2(&result, &product2(&polynomial_expr(p, n)?, &ahead)?)?;
    }
    Ok(result)
}

/// `sum_i l_i(n) terms[n + i]`.
fn applied_at(operator: &[Polynomial], terms: &[Rat], n: i64) -> Rat {
    let mut total: Rat = Rat::ZERO;
    for (i, p) in operator.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        total += value(p, n) * &terms[n as usize + i];
    }
    total
}

/// The sum of two vectors of rational functions (`_add_vectors`).
fn added(k0: &FractionField<RationalField>, u: &[RationalFunction], v: &[RationalFunction]) -> Vec<RationalFunction> {
    u.iter().zip(v).map(|(a, b)| k0.add(a, b)).collect()
}

/// The shifts `a(n + k) = sum_{j < r} c_{k,j}(n) a(n + j)` of a sequence, for `n
/// >= base` (`_Reduction`).
struct Reduction {
    field: FractionField<RationalField>,
    order: usize,
    tail: Vec<RationalFunction>,
    rows: Vec<Vec<RationalFunction>>,
}

impl Reduction {
    fn new(sequence: &HolonomicSequence) -> PolyResult<Reduction> {
        let field: FractionField<RationalField> = field();
        let order: usize = sequence.order();
        let lead: &Polynomial = &sequence.coefficients[order];
        let tail: Vec<RationalFunction> = sequence.coefficients[..order]
            .iter()
            .map(|p| field.new_element(dup_neg(p, &QQ), lead.clone()))
            .collect::<PolyResult<_>>()?;
        let unit = |k: usize| {
            (0..order)
                .map(|i| if i == k { field.one() } else { field.zero() })
                .collect()
        };
        let rows: Vec<Vec<RationalFunction>> = (0..order).map(unit).collect();
        Ok(Reduction {
            field,
            order,
            tail,
            rows,
        })
    }

    fn row(&mut self, k: usize) -> Vec<RationalFunction> {
        let r: usize = self.order;
        if r == 0 {
            return Vec::new();
        }
        while self.rows.len() <= k {
            let last: Vec<RationalFunction> = self.rows[self.rows.len() - 1].iter().map(|c| rf_shift(c, 1)).collect();
            let mut new: Vec<RationalFunction> = self.tail.iter().map(|t| self.field.mul(&last[r - 1], t)).collect();
            for i in 1..r {
                new[i] = self.field.add(&new[i], &last[i - 1]);
            }
            self.rows.push(new);
        }
        self.rows[k].clone()
    }
}

/// The sequence of a dependency which holds from `base` on, its first values
/// given by `values(count)` (`_from_dependency`).
fn from_dependency(
    polynomials: &[Polynomial],
    base: i64,
    values: &dyn Fn(i64) -> Vec<Rat>,
) -> PolyResult<HolonomicSequence> {
    let (operator, start) = normalized(polynomials, base)?;
    let count: i64 = needed_values(&operator, start)?;
    without_content(HolonomicSequence::new(&operator, &values(count), start)?)
}

/// The recurrence divided by the gcd `c(n)` of its coefficients. `c(n) sum p_i(n)
/// a(n + i) = 0` gives `sum p_i(n) a(n + i) = 0` where `c(n)` does not vanish; at
/// the integer zeros of `c` from the start on the quotient is checked on the
/// terms, and the start moves past those where it fails (`_without_content`).
fn without_content(a: HolonomicSequence) -> PolyResult<HolonomicSequence> {
    let common: Polynomial = gcd_content(&a.coefficients)?;
    if common.len() <= 1 {
        return Ok(a);
    }
    let operator: Operator = primitive(&divided(&a.coefficients, &common)?);
    let r: i64 = a.order() as i64;
    let mut start: i64 = a.start;
    for root in integer_roots(&common)? {
        if root >= start && applied_at(&operator, &a.terms(root + r + 1), root) != Rat::ZERO {
            start = root + 1;
        }
    }
    let (reduced, reduced_start) = normalized(&operator, start)?;
    let count: i64 = needed_values(&reduced, reduced_start)?;
    HolonomicSequence::new(&operator, &a.terms(count), start)
}

// ---------------------------------------------------------------------------
// generating functions

/// `S[j][k]`, the Stirling numbers of the second kind for `j, k <= top`
/// (`theta**j = sum_k S[j][k] x**k D**k`) (`_stirling2`).
fn stirling2(top: usize) -> Vec<Vec<Int>> {
    let mut table: Vec<Vec<Int>> = vec![vec![Int::ZERO; top + 1]; top + 1];
    table[0][0] = Int::ONE;
    for j in 1..=top {
        for k in 1..=j {
            table[j][k] = Int::from(k) * &table[j - 1][k] + &table[j - 1][k - 1];
        }
    }
    table
}

/// The coefficients of a polynomial by their exponents.
type Powers = BTreeMap<i64, Rat>;

fn add_power(powers: &mut Powers, exponent: i64, c: Rat) {
    *powers.entry(exponent).or_insert(Rat::ZERO) += c;
}

/// `_from_powers`.
fn from_powers(powers: &Powers) -> Polynomial {
    let Some(top) = powers.keys().next_back() else {
        return Vec::new();
    };
    let dense: Vec<Rat> = (0..=*top)
        .rev()
        .map(|j| powers.get(&j).cloned().unwrap_or(Rat::ZERO))
        .collect();
    polynomial(&dense)
}

/// `Q_0, ..., Q_d` of `sum_i x**(r - i) p_i(theta - i)`, `theta = x D`,
/// `theta**j = sum_k S(j, k) x**k D**k` (`_ode_operator`).
fn ode_operator(operator: &[Polynomial]) -> Operator {
    let r: usize = operator.len() - 1;
    let top: usize = operator.iter().map(Vec::len).max().unwrap_or(1).max(1) - 1;
    let stirling: Vec<Vec<Int>> = stirling2(top);
    let mut powers: Vec<Powers> = vec![Powers::new(); top + 1];
    for (i, p) in operator.iter().enumerate() {
        let mut ascending: Polynomial = shifted(p, -(i as i64));
        ascending.reverse();
        for k in 0..ascending.len() {
            let mut e: Rat = Rat::ZERO;
            for (j, c) in ascending.iter().enumerate().skip(k) {
                e += c * Rat::from(stirling[j][k].clone());
            }
            if e != Rat::ZERO {
                add_power(&mut powers[k], (k + r - i) as i64, e);
            }
        }
    }
    powers.iter().map(from_powers).collect()
}

/// `(Q_0, ..., Q_d), g` with `sum_k Q_k(x) f^(k)(x) = g(x)` for the generating
/// function: `sum_i x**(r - i) p_i(theta - i) f = g`, the coefficient of `x**N`
/// of the left-hand side being `sum_i p_i(N - r) a(N - r + i)`, zero for `N >=
/// start + r` (`_sequence_ode`).
fn sequence_ode(a: &HolonomicSequence) -> PolyResult<(Operator, Polynomial)> {
    let operator: &Operator = &a.coefficients;
    let r: i64 = a.order() as i64;
    let count: i64 = a.start + r;
    let values: Vec<Rat> = a.terms(count);
    let mut g_powers: Powers = Powers::new();
    for m in 0..count {
        let mut total: Rat = Rat::ZERO;
        for (i, p) in operator.iter().enumerate() {
            let k: i64 = m - r + i as i64;
            if k >= 0 && !p.is_empty() {
                total += value(p, m - r) * &values[k as usize];
            }
        }
        if total != Rat::ZERO {
            g_powers.insert(m, total);
        }
    }
    simplified_ode(ode_operator(operator), from_powers(&g_powers))
}

/// The equation divided by the gcd of its coefficients and right-hand side,
/// primitive with integer coefficients (`_simplified_ode`).
fn simplified_ode(coefficients: Operator, inhomogeneous: Polynomial) -> PolyResult<(Operator, Polynomial)> {
    let mut whole: Operator = coefficients;
    while whole.last().is_some_and(|p| p.is_empty()) {
        whole.pop();
    }
    whole.push(inhomogeneous);
    let common: Polynomial = gcd_content(&whole)?;
    let mut whole: Operator = primitive(&divided(&whole, &common)?);
    let mut g: Polynomial = whole.pop().unwrap_or_default();
    // the primitive normalisation makes the last nonzero polynomial positive;
    // the sign is chosen on the leading coefficient instead
    if whole
        .iter()
        .rev()
        .find(|p| !p.is_empty())
        .is_some_and(|p| p[0] < Rat::ZERO)
    {
        whole = whole.iter().map(|p| dup_neg(p, &QQ)).collect();
        g = dup_neg(&g, &QQ);
    }
    Ok((whole, g))
}

/// `(g D - g') L` for `L f = g` (`_homogenized`).
fn homogenized(coefficients: &[Polynomial], g: &[Rat]) -> PolyResult<Operator> {
    if g.is_empty() {
        return Ok(coefficients.to_vec());
    }
    let g1: Polynomial = dup_diff(g, 1, &QQ);
    let mut result: Operator = vec![Vec::new(); coefficients.len() + 1];
    for (k, q) in coefficients.iter().enumerate() {
        let below: Polynomial = dup_sub(&times(g, &dup_diff(q, 1, &QQ)), &times(&g1, q), &QQ);
        result[k] = plus(&result[k], &below);
        result[k + 1] = plus(&result[k + 1], &times(g, q));
    }
    Ok(simplified_ode(result, Vec::new())?.0)
}

/// The recurrence `sum_i R_i(n) a(n + i) = g(n - lowest)` of the Taylor
/// coefficients of a solution of `sum_k Q_k f^(k) = g` (the coefficient of
/// `x**(n - lowest)`), which holds for every `n` with the values at negative
/// indices zero; homogeneous from `start` on (`_OdeRecurrence`).
struct OdeRecurrence {
    operator: Operator,
    lowest: i64,
    inhomogeneous: Polynomial,
    start: i64,
}

impl OdeRecurrence {
    fn new(coefficients: &[Polynomial], inhomogeneous: &[Rat]) -> PolyResult<OdeRecurrence> {
        let mut terms: Vec<(i64, i64, Rat)> = Vec::new();
        for (k, q) in coefficients.iter().enumerate() {
            for (position, c) in q.iter().enumerate().filter(|(_, c)| **c != Rat::ZERO) {
                terms.push((k as i64, (q.len() - 1 - position) as i64, c.clone()));
            }
        }
        let lowest: Option<i64> = terms.iter().map(|(k, j, _)| k - j).min();
        let highest: Option<i64> = terms.iter().map(|(k, j, _)| k - j).max();
        let (Some(lowest), Some(highest)) = (lowest, highest) else {
            return Err(value_error("the differential equation is zero".to_string()));
        };
        let mut operator: Operator = vec![Vec::new(); (highest - lowest + 1) as usize];
        for (k, j, c) in &terms {
            let i: i64 = k - j - lowest;
            // the coefficient of x**N in x**j f^(k): (N + k - j)_k falling
            // a(N + k - j), N = n - lowest
            let term: Polynomial = scaled(&falling_at(i, *k), c);
            operator[i as usize] = plus(&operator[i as usize], &term);
        }
        Ok(OdeRecurrence {
            operator,
            lowest,
            inhomogeneous: inhomogeneous.to_vec(),
            start: if inhomogeneous.is_empty() {
                0
            } else {
                (lowest + inhomogeneous.len() as i64).max(0)
            },
        })
    }

    /// The number of values which determine the sequence (`R_0` and `R_r` are not
    /// zero: the terms of each have different degrees).
    fn needed(&self) -> PolyResult<i64> {
        needed_values(&self.operator, self.start)
    }

    fn rhs(&self, n: i64) -> Rat {
        coefficient(&self.inhomogeneous, n - self.lowest)
    }

    /// The left-hand side at `n`, the values not given zero.
    fn lhs(&self, values: &[Rat], n: i64) -> Rat {
        let mut total: Rat = Rat::ZERO;
        for (i, p) in self.operator.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            let known: Option<&Rat> = usize::try_from(n + i as i64).ok().and_then(|k| values.get(k));
            if let Some(v) = known.filter(|v| **v != Rat::ZERO) {
                total += value(p, n) * v;
            }
        }
        total
    }

    /// The sequence of the Taylor coefficients with these first values, the
    /// undetermined ones computed; `Value` when a needed value is missing or the
    /// values are no solution.
    fn sequence(&self, initial: &[Rat]) -> PolyResult<HolonomicSequence> {
        let r: i64 = self.operator.len() as i64 - 1;
        let mut values: Vec<Rat> = initial.to_vec();
        let needed: i64 = self.needed()?;
        while (values.len() as i64) < needed {
            let m: i64 = values.len() as i64;
            let n: i64 = m - r;
            let lead: Rat = if n >= self.lowest {
                value(&self.operator[r as usize], n)
            } else {
                Rat::ZERO
            };
            if lead == Rat::ZERO {
                return Err(value_error(format!(
                    "the coefficient of x**{} is not determined by the equation: {} initial values are needed",
                    m,
                    m + 1
                )));
            }
            values.push((self.rhs(n) - self.lhs(&values, n)) / lead);
        }
        for n in self.lowest..values.len() as i64 - r {
            if self.lhs(&values, n) != self.rhs(n) {
                return Err(value_error(format!(
                    "the initial values are not the coefficients of a solution (the coefficient of x**{})",
                    n - self.lowest
                )));
            }
        }
        HolonomicSequence::new(&self.operator, &values, self.start)
    }
}

/// A power series `f = sum a(n) x**n` which satisfies a linear differential
/// equation with polynomial coefficients, `sum_k Q_k(x) f^(k)(x) = g(x)`, given
/// with its first Taylor coefficients (`HolonomicFunction`).
///
/// `coefficients` are `Q_0, ..., Q_d` (dense lists, highest degree first),
/// `inhomogeneous` the polynomial `g`; `initial` must give the Taylor
/// coefficients which the equation leaves free (those of `x**N` with `N` below
/// the order at an ordinary point; more at a singular point); the others are
/// computed and every given value is checked against the equation (`Value`).
#[derive(Debug, Clone)]
pub struct HolonomicFunction {
    /// the polynomials `Q_0, ..., Q_d`
    pub coefficients: Operator,
    /// the right-hand side `g`
    pub inhomogeneous: Polynomial,
    /// the Taylor coefficients which determine the series
    pub initial: Vec<Rat>,
    sequence: HolonomicSequence,
}

impl HolonomicFunction {
    pub fn new(coefficients: &[Polynomial], initial: &[Rat], inhomogeneous: &[Rat]) -> PolyResult<HolonomicFunction> {
        let mut whole: Operator = coefficients.iter().map(|q| polynomial(q)).collect();
        while whole.last().is_some_and(|p| p.is_empty()) {
            whole.pop();
        }
        if whole.is_empty() {
            return Err(value_error("the differential equation is zero".to_string()));
        }
        whole.push(polynomial(inhomogeneous));
        let mut operator: Operator = primitive(&whole);
        let mut g: Polynomial = operator.pop().unwrap_or_default();
        if operator[operator.len() - 1][0] < Rat::ZERO {
            operator = operator.iter().map(|q| dup_neg(q, &QQ)).collect();
            g = dup_neg(&g, &QQ);
        }
        let sequence: HolonomicSequence = OdeRecurrence::new(&operator, &g)?.sequence(initial)?;
        Ok(HolonomicFunction {
            coefficients: operator,
            inhomogeneous: g,
            initial: sequence.initial.clone(),
            sequence,
        })
    }

    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// The sequence of the Taylor coefficients at `0`.
    pub fn sequence(&self) -> &HolonomicSequence {
        &self.sequence
    }

    /// The first `count` Taylor coefficients.
    pub fn series(&self, count: i64) -> Vec<Rat> {
        self.sequence.terms(count)
    }

    /// `sum_k Q_k(x) f^(k)(x) - g(x)`.
    pub fn as_expr(&self, f: &Arc<UndefinedFunction>, x: &Basic) -> R {
        let applied: Basic = f.apply(vec![x.clone()])?;
        let mut result: Basic = crate::core::mul::neg(&polynomial_expr(&self.inhomogeneous, x)?)?;
        for (k, q) in self.coefficients.iter().enumerate().filter(|(_, q)| !q.is_empty()) {
            let term: Basic = product2(&polynomial_expr(q, x)?, &derivative_of_order(&applied, x, k)?)?;
            result = sum2(&result, &term)?;
        }
        Ok(result)
    }

    /// The same series with a homogeneous equation: `(g D - g')` applied to both
    /// sides.
    pub fn homogeneous(&self) -> PolyResult<HolonomicFunction> {
        HolonomicFunction::new(
            &homogenized(&self.coefficients, &self.inhomogeneous)?,
            &self.initial,
            &[],
        )
    }
}

impl fmt::Display for HolonomicFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HolonomicFunction({}, [{}]",
            format_polynomials(&self.coefficients),
            format_numbers(&self.initial)
        )?;
        if !self.inhomogeneous.is_empty() {
            write!(f, ", [{}]", format_numbers(&self.inhomogeneous))?;
        }
        write!(f, ")")
    }
}

/// The `k`-th derivative of `f(x)`.
fn derivative_of_order(applied: &Basic, x: &Basic, k: usize) -> R {
    if k == 0 {
        return Ok(applied.clone());
    }
    diff(applied, &[(x.clone(), k as u64)])
}

/// `_factor_product`.
fn factor_product(factors: &[Polynomial], exponents: &[usize]) -> Polynomial {
    let mut result: Polynomial = one();
    for (f, e) in factors.iter().zip(exponents) {
        for _ in 0..*e {
            result = times(&result, f);
        }
    }
    result
}

/// The positive gcd of the numerators over the lcm of the denominators (one when
/// all are zero) (`_gcd_numbers`).
fn gcd_numbers<'a>(values: impl Iterator<Item = &'a Rat>) -> Rat {
    let mut numerator: Int = Int::ZERO;
    let mut denominator: Int = Int::ONE;
    for c in values {
        numerator = gcd(&numerator, &numer(c));
        denominator = lcm(&denominator, &denom(c));
    }
    if numerator.is_zero() {
        Rat::ONE
    } else {
        rat_from_parts(numerator, denominator)
    }
}

/// A derivative of `f g` as `scale*entries/prod f_i**exponents[i]`, the entries
/// the coordinates on `f^(k) g^(l)`.
struct ProductDerivative {
    entries: Vec<Polynomial>,
    exponents: Vec<usize>,
    scale: Rat,
}

/// The differential equations of `f` and `g` with what the derivatives of `f g`
/// need of them.
///
/// `f^(k) g^(l)` for `k < rf`, `l < rg`; the vector of the `m`-th derivative of
/// `f g` over the denominator `L**m`, `L = P_rf Q_rg`, divided by the irreducible
/// factors of `L` which divide all its entries (the reduced form, without gcds).
struct Product {
    rf: usize,
    rg: usize,
    /// `L = unit*prod f_i**m_i`
    lead: Polynomial,
    unit: Rat,
    factors: Vec<Polynomial>,
    multiplicities: Vec<usize>,
    tail_f: Vec<Polynomial>,
    tail_g: Vec<Polynomial>,
}

impl Product {
    fn new(p: &[Polynomial], q: &[Polynomial]) -> PolyResult<Product> {
        let (rf, rg): (usize, usize) = (p.len() - 1, q.len() - 1);
        let lead: Polynomial = times(&p[rf], &q[rg]);
        let (unit, factorisation) = dup_qq_factor(&lead, &QQ)?;
        let (factors, multiplicities): (Vec<Polynomial>, Vec<usize>) = factorisation.into_iter().unzip();
        Ok(Product {
            rf,
            rg,
            unit,
            factors,
            multiplicities,
            tail_f: p[..rf].iter().map(|c| dup_neg(&times(c, &q[rg]), &QQ)).collect(),
            tail_g: q[..rg].iter().map(|c| dup_neg(&times(c, &p[rf]), &QQ)).collect(),
            lead,
        })
    }

    fn dimension(&self) -> usize {
        self.rf * self.rg
    }

    /// The product `f g` itself.
    fn first(&self) -> ProductDerivative {
        let mut entries: Vec<Polynomial> = vec![Vec::new(); self.dimension()];
        if let Some(e) = entries.first_mut() {
            *e = one();
        }
        ProductDerivative {
            entries,
            exponents: vec![0; self.factors.len()],
            scale: Rat::ONE,
        }
    }

    fn derivative(&self, of: &ProductDerivative) -> PolyResult<ProductDerivative> {
        // v/D, D = prod f_i**e_i: (v/D)' = (v' L - v D' L/D)/(D L), D' L/D a
        // polynomial since every f_i divides L; the tails over D L too
        let (rf, rg): (usize, usize) = (self.rf, self.rg);
        let d: Polynomial = factor_product(&self.factors, &of.exponents);
        let quotient: Polynomial = dup_quo(&times(&dup_diff(&d, 1, &QQ), &self.lead), &d, &QQ)?;
        let mut w: Vec<Polynomial> = of
            .entries
            .iter()
            .map(|c| dup_sub(&times(&dup_diff(c, 1, &QQ), &self.lead), &times(c, &quotient), &QQ))
            .collect();
        for i in 0..rf {
            for j in 0..rg {
                let c: &Polynomial = &of.entries[i * rg + j];
                if c.is_empty() {
                    continue;
                }
                let mut put = |at: usize, factor: &Polynomial| w[at] = plus(&w[at], &times(c, factor));
                if i + 1 < rf {
                    put((i + 1) * rg + j, &self.lead);
                } else {
                    self.tail_f.iter().enumerate().for_each(|(t, p)| put(t * rg + j, p));
                }
                if j + 1 < rg {
                    put(i * rg + j + 1, &self.lead);
                } else {
                    self.tail_g.iter().enumerate().for_each(|(t, p)| put(i * rg + t, p));
                }
            }
        }
        let mut exponents: Vec<usize> = of
            .exponents
            .iter()
            .zip(&self.multiplicities)
            .map(|(e, m)| e + m)
            .collect();
        for (f, exponent) in self.factors.iter().zip(exponents.iter_mut()) {
            'reduce: while *exponent > 0 {
                for c in &w {
                    if !dup_rem(c, f, &QQ)?.is_empty() {
                        break 'reduce;
                    }
                }
                w = w.iter().map(|c| dup_quo(c, f, &QQ)).collect::<PolyResult<_>>()?;
                *exponent -= 1;
            }
        }
        let content: Rat = gcd_numbers(w.iter().flatten());
        Ok(ProductDerivative {
            entries: w.iter().map(|p| p.iter().map(|c| c / &content).collect()).collect(),
            exponents,
            scale: &of.scale * &content / &self.unit,
        })
    }
}

/// `_cauchy`.
fn cauchy(a: &HolonomicSequence, b: &HolonomicSequence) -> PolyResult<HolonomicSequence> {
    if a.is_zero() || b.is_zero() {
        return HolonomicSequence::zero();
    }
    let product: Product = Product::new(
        &a.generating_function(true)?.coefficients,
        &b.generating_function(true)?.coefficients,
    )?;
    let mut derivatives: Vec<ProductDerivative> = vec![product.first()];
    let mut vectors = |k: usize| -> PolyResult<Column> {
        while derivatives.len() <= k {
            let next: ProductDerivative = product.derivative(&derivatives[derivatives.len() - 1])?;
            derivatives.push(next);
        }
        let of: &ProductDerivative = &derivatives[k];
        Ok(Column {
            entries: of.entries.clone(),
            denominator: scaled(&factor_product(&product.factors, &of.exponents), &recip(&of.scale)),
        })
    };
    let found: Operator = dependency(&mut vectors, product.dimension())?;
    let (ode, _) = simplified_ode(found, Vec::new())?;
    let recurrence: OdeRecurrence = OdeRecurrence::new(&ode, &[])?;
    let count: i64 = recurrence.needed()?;
    let (u, v): (Vec<Rat>, Vec<Rat>) = (a.terms(count), b.terms(count));
    let mut values: Vec<Rat> = Vec::new();
    for m in 0..count as usize {
        let mut total: Rat = Rat::ZERO;
        for k in 0..=m {
            total += &u[k] * &v[m - k];
        }
        values.push(total);
    }
    without_content(recurrence.sequence(&values)?)
}

// ---------------------------------------------------------------------------
// asymptotics

/// The leading term `factorial(n)**mu*rho**n*n**alpha` of a formal solution of a
/// recurrence (`FormalSolution`).
#[derive(Debug, Clone)]
pub struct FormalSolution {
    /// `mu`
    pub factorial_power: Rat,
    /// `rho`
    pub base: Basic,
    /// the multiplicity of `rho` as a root of the characteristic polynomial of
    /// its edge
    pub multiplicity: usize,
    /// `alpha`, `None` when it is not determined by the two leading orders (a
    /// multiple root or a fractional `mu`)
    pub power: Option<Basic>,
}

impl FormalSolution {
    /// `factorial(n)**mu*rho**n*n**alpha` (without `n**alpha` when `alpha` is
    /// not known).
    pub fn as_expr(&self, n: &Basic) -> R {
        let mut result: Basic = power(&self.base, n)?;
        if self.factorial_power != Rat::ZERO {
            result = product2(&result, &factorial_growth(&self.factorial_power, n)?)?;
        }
        if let Some(alpha) = &self.power {
            result = product2(&result, &power(n, alpha)?)?;
        }
        Ok(result)
    }

    /// Python's `repr`.
    pub fn text(&self) -> PolyResult<String> {
        let mut text: String = format!("FormalSolution({}", self.as_expr(&Symbol::new("n", &[]).0)?);
        if self.power.is_none() {
            text.push_str(", power unknown");
        }
        if self.multiplicity > 1 {
            text.push_str(&format!(", multiplicity {}", self.multiplicity));
        }
        text.push(')');
        Ok(text)
    }
}

/// `factorial(n)**mu`.
fn factorial_growth(mu: &Rat, n: &Basic) -> R {
    power(&factorial(n)?, &Basic::from_rational(mu.clone()))
}

/// The proof of an [`AsymptoticEstimate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proof {
    /// the sequence is eventually zero
    Zero,
    /// a recurrence of order one: an exact product of gamma functions
    Product,
    /// the theorem of Birkhoff and Adams, with a certificate of dominance
    BirkhoffAdams,
    /// a recurrence of order two with two edges, with the certificate
    WongLi,
}

impl Proof {
    pub fn name(self) -> &'static str {
        match self {
            Proof::Zero => "zero",
            Proof::Product => "product",
            Proof::BirkhoffAdams => "Birkhoff-Adams",
            Proof::WongLi => "Wong-Li",
        }
    }
}

/// A proved leading term `a(n) ~ C*factorial(n)**mu*rho**n*n**alpha` as `n` tends
/// to infinity (the quotient tends to one) (`AsymptoticEstimate`).
#[derive(Debug, Clone)]
pub struct AsymptoticEstimate {
    /// `C` when it is known exactly
    pub constant: Option<Basic>,
    /// the sign of `C` (`0` for a sequence which is eventually zero, with no
    /// growth)
    pub sign: i32,
    /// `mu`
    pub factorial_power: Rat,
    /// `rho`
    pub base: Basic,
    /// `alpha`
    pub power: Basic,
    pub method: Proof,
}

impl AsymptoticEstimate {
    /// `factorial(n)**mu*rho**n*n**alpha` (`0` for an eventually zero sequence).
    pub fn growth(&self, n: &Basic) -> R {
        if self.sign == 0 {
            return Ok(Basic::zero());
        }
        let result: Basic = product2(&power(&self.base, n)?, &power(n, &self.power)?)?;
        if self.factorial_power == Rat::ZERO {
            return Ok(result);
        }
        product2(&result, &factorial_growth(&self.factorial_power, n)?)
    }

    /// The leading term, with the constant `C` when it is known, the given one
    /// (by default the symbol `C`) otherwise.
    pub fn as_expr(&self, n: &Basic, constant: Option<&Basic>) -> R {
        if self.sign == 0 {
            return Ok(Basic::zero());
        }
        let c: Basic = match self.constant.as_ref().or(constant) {
            Some(c) => c.clone(),
            None => Symbol::new("C", &[]).0,
        };
        product2(&c, &self.growth(n)?)
    }

    /// Python's `repr`.
    pub fn text(&self) -> PolyResult<String> {
        let n: Basic = Symbol::new("n", &[]).0;
        if self.sign == 0 {
            return Ok("AsymptoticEstimate(0)".to_string());
        }
        if self.constant.is_some() {
            return Ok(format!("AsymptoticEstimate({})", self.as_expr(&n, None)?));
        }
        let sign: &str = if self.sign > 0 { "positive" } else { "negative" };
        Ok(format!("AsymptoticEstimate({}, constant {})", self.growth(&n)?, sign))
    }
}

/// The vertices of the upper convex hull, from left to right (`_upper_hull`).
fn upper_hull(points: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut points: Vec<(i64, i64)> = points.to_vec();
    points.sort_unstable();
    let mut hull: Vec<(i64, i64)> = Vec::new();
    for point in points {
        while let [.., (x1, y1), (x2, y2)] = hull.as_slice() {
            // remove the middle point when it is not strictly above the chord
            if (y2 - y1) * (point.0 - x1) <= (point.1 - y1) * (x2 - x1) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(point);
    }
    hull
}

/// An edge of the Newton polygon: the growth `factorial(n)**mu`, the points on it
/// and the characteristic polynomial (dense, highest degree first, in `z`: `sum
/// lc(p_i) z**(i - left)`) (`_Edge`).
struct Edge {
    mu: Rat,
    left: usize,
    level: Rat,
    characteristic: Polynomial,
}

/// `deg p + mu*i`.
fn height(p: &[Rat], mu: &Rat, i: usize) -> Rat {
    integer(p.len() as i64 - 1) + mu * integer(i as i64)
}

impl Edge {
    fn new(operator: &[Polynomial], left: usize, right: usize, mu: Rat) -> Edge {
        let level: Rat = height(&operator[left], &mu, left);
        let mut powers: Powers = Powers::new();
        for (i, p) in operator.iter().enumerate().take(right + 1).skip(left) {
            if !p.is_empty() && height(p, &mu, i) == level {
                powers.insert((i - left) as i64, p[0].clone());
            }
        }
        Edge {
            mu,
            left,
            level,
            characteristic: from_powers(&powers),
        }
    }

    /// `mu` when it is an integer.
    fn integral(&self) -> PolyResult<Option<i64>> {
        if self.mu.is_int() {
            index(&numer(&self.mu)).map(Some)
        } else {
            Ok(None)
        }
    }

    /// `(N, D)` with `alpha = -N(rho)/D(rho)` for a simple root `rho` of the
    /// characteristic polynomial of an edge of integer slope, in the convention
    /// `a(n) ~ factorial(n)**mu*rho**n*n**alpha`: `a(n + i)/a(n) =
    /// n**(mu*i)*rho**i*(1 + (mu*i*(i + 1)/2 + alpha*i)/n + O(1/n**2))` in the
    /// recurrence, the terms of order `n**(level - 1)` must cancel
    /// (`_alpha_polynomials`).
    fn alpha_polynomials(&self, operator: &[Polynomial]) -> (Polynomial, Polynomial) {
        let mut numerator: Powers = Powers::new();
        let mut denominator: Powers = Powers::new();
        for (i, p) in operator.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            let k: i64 = i as i64;
            let at: Rat = height(p, &self.mu, i);
            if at == self.level {
                let second: Rat = p.get(1).cloned().unwrap_or(Rat::ZERO);
                add_power(&mut numerator, k, second + &p[0] * &self.mu * rat(k * (k + 1), 2));
                add_power(&mut denominator, k, integer(k) * &p[0]);
            } else if at == &self.level - Rat::ONE {
                add_power(&mut numerator, k, p[0].clone());
            }
        }
        (from_powers(&numerator), from_powers(&denominator))
    }

    /// `alpha` as an element of `QQ[z]/(f)`, `f` the irreducible factor of the
    /// characteristic polynomial with the root `rho`: `-N/D` modulo `f`
    /// (`_in_number_field`).
    fn alpha(&self, operator: &[Polynomial], f: &[Rat]) -> PolyResult<Polynomial> {
        let (numerator, denominator) = self.alpha_polynomials(operator);
        let residue = |p: &[Rat]| dup_rem(p, f, &QQ);
        let inverse: Polynomial = dup_invert(&residue(&denominator)?, f, &QQ)?;
        residue(&dup_neg(&times(&residue(&numerator)?, &inverse), &QQ))
    }
}

/// The edges of the Newton polygon (`_edges`).
fn edges(operator: &[Polynomial]) -> Vec<Edge> {
    let points: Vec<(i64, i64)> = operator
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_empty())
        .map(|(i, p)| (i as i64, p.len() as i64 - 1))
        .collect();
    let hull: Vec<(i64, i64)> = upper_hull(&points);
    hull.windows(2)
        .map(|pair| {
            let ((i0, d0), (i1, d1)) = (pair[0], pair[1]);
            Edge::new(operator, i0 as usize, i1 as usize, rat(d0 - d1, i1 - i0))
        })
        .collect()
}

/// `h(root)`, expanded (`_element_expr`).
fn element_expr(h: &[Rat], root: &Basic) -> R {
    expand(&polynomial_expr(h, root)?)
}

/// The irreducible factors of positive degree with their multiplicities and
/// their roots (radicals for the quadratic factors).
fn factors_with_roots(p: &[Rat]) -> PolyResult<Vec<(Polynomial, usize, Vec<Basic>)>> {
    let z: Basic = Dummy::new("z", &[]).0;
    let (_, factors) = dup_qq_factor(p, &QQ)?;
    let mut found: Vec<(Polynomial, usize, Vec<Basic>)> = Vec::new();
    for (f, multiplicity) in factors.into_iter().filter(|(f, _)| f.len() >= 2) {
        let fexpr: Basic = polynomial_expr(&f, &z)?;
        let roots: Vec<Basic> = (0..f.len() as i64 - 1)
            .map(|index| rootof(&fexpr, index, Some(&z), true))
            .collect::<PolyResult<_>>()?;
        found.push((f, multiplicity, roots));
    }
    Ok(found)
}

/// `_formal_solutions`.
fn formal_solutions(operator: &[Polynomial]) -> PolyResult<Vec<FormalSolution>> {
    let mut solutions: Vec<FormalSolution> = Vec::new();
    for edge in edges(operator) {
        for (f, multiplicity, roots) in factors_with_roots(&edge.characteristic)? {
            let alpha: Option<Polynomial> = if edge.mu.is_int() && multiplicity == 1 {
                Some(edge.alpha(operator, &f)?)
            } else {
                None
            };
            for root in roots {
                let power: Option<Basic> = match &alpha {
                    Some(h) => Some(element_expr(h, &root)?),
                    None => None,
                };
                solutions.push(FormalSolution {
                    factorial_power: edge.mu.clone(),
                    base: root,
                    multiplicity,
                    power,
                });
            }
        }
    }
    Ok(solutions)
}

/// `a(n) = a(b) prod_{k=b}^{n-1} rho (k - beta_1)...(k - gamma_1)^-1...  = a(b)
/// rho**(n - b) prod gamma(n - beta)/gamma(b - beta) prod gamma(b -
/// gamma)/gamma(n - gamma)` for `n >= b`, and `gamma(n - beta)/gamma(n) ~
/// n**(-beta)` (`_product_estimate`).
fn product_estimate(a: &HolonomicSequence) -> PolyResult<AsymptoticEstimate> {
    let (p0, p1): (&Polynomial, &Polynomial) = (&a.coefficients[0], &a.coefficients[1]);
    let b: i64 = a.base;
    let rho: Rat = -(&p0[0] / &p1[0]);
    let mu: i64 = p0.len() as i64 - p1.len() as i64;
    let sum_of_roots = |p: &Polynomial| p.get(1).map_or(Rat::ZERO, |c| -(c / &p[0]));
    let alpha: Rat = sum_of_roots(p1) - sum_of_roots(p0) - integer(mu);
    let ratio: Basic = Basic::from_rational(rho.clone());
    let mut constant: Basic = product2(&Basic::from_rational(a.term(b)), &power(&ratio, &Basic::int(-b))?)?;
    let gamma_at = |root: &Basic| -> R { gamma(&crate::core::add::sub(&Basic::int(b), root)?) };
    for (_, multiplicity, roots) in factors_with_roots(p1)? {
        for root in &roots {
            for _ in 0..multiplicity {
                constant = product2(&constant, &gamma_at(root)?)?;
            }
        }
    }
    for (_, multiplicity, roots) in factors_with_roots(p0)? {
        for root in &roots {
            for _ in 0..multiplicity {
                constant = crate::core::mul::div(&constant, &gamma_at(root)?)?;
            }
        }
    }
    // past the real roots of p_0 p_1 the ratio a(n + 1)/a(n) has the sign of rho
    let mut product: Polynomial = times(p0, p1);
    if product[0] < Rat::ZERO {
        product = dup_neg(&product, &QQ);
    }
    let m: i64 = largest_root_above(&product, &integer(b))?.map_or(b, |beyond| beyond.max(b));
    let positive: bool = a.term(m) > Rat::ZERO;
    let kept: bool = rho > Rat::ZERO || m % 2 == 0;
    Ok(AsymptoticEstimate {
        constant: Some(constant),
        sign: if positive == kept { 1 } else { -1 },
        factorial_power: integer(mu),
        base: ratio,
        power: Basic::from_rational(alpha),
        method: Proof::Product,
    })
}

/// The least integer `N` above every real root of `p` and above `threshold`,
/// when `p` has a positive leading coefficient (`p(n) > 0` for `n >= N`); `None`
/// otherwise (`_largest_root_above`).
fn largest_root_above(p: &[Rat], threshold: &Rat) -> PolyResult<Option<i64>> {
    let mut top: Rat = threshold.clone();
    // (for p = 0 the condition holds with equality)
    if let Some(lead) = p.first() {
        if *lead <= Rat::ZERO {
            return Ok(None);
        }
        for ((_, hi), _) in dup_isolate_real_roots(p, None) {
            if hi > top {
                top = hi;
            }
        }
    }
    if top < Rat::ZERO {
        return Ok(Some(0));
    }
    Ok(Some(index(&rat_floor(&top))? + 1))
}

/// The recurrence of `b(n) = a(n)/factorial(n)**mu` (`_normalized_by_factorial`).
fn normalized_by_factorial(operator: &[Polynomial], mu: i64) -> Operator {
    let r: i64 = operator.len() as i64 - 1;
    let mut result: Operator = Vec::new();
    for (i, p) in operator.iter().enumerate() {
        let i: i64 = i as i64;
        let factor: Polynomial = if mu >= 0 { rising(1, i) } else { rising(i + 1, r - i) };
        let mut q: Polynomial = p.clone();
        for _ in 0..mu.abs() {
            q = times(&q, &factor);
        }
        result.push(q);
    }
    result
}

/// The irreducible factor of `chi` with the root isolated in `[lo, hi]` (a
/// rational root when `lo == hi`) (`_root_factor`).
fn root_factor(chi: &[Rat], lo: &Rat, hi: &Rat) -> PolyResult<Polynomial> {
    let (_, factors) = dup_qq_factor(chi, &QQ)?;
    for (f, _) in factors.into_iter().filter(|(f, _)| f.len() >= 2) {
        let found: bool = if lo == hi {
            dup_eval(&f, lo, &QQ) == Rat::ZERO
        } else {
            dup_count_real_roots(&f, Some(lo), Some(hi)) == 1
        };
        if found {
            return Ok(f);
        }
    }
    // (RuntimeError in Python: the root is one of chi)
    Err(PolyError::Arithmetic("no factor has the root".to_string()))
}

/// A basis of solutions `y(n) ~ factorial(n)**mu*rho**n*n**alpha` known to exist:
/// a single edge of the Newton polygon, of integer slope, with distinct roots
/// (Birkhoff 1911, Adams 1928), or a recurrence of order two with two edges (Wong
/// and Li 1992); a real root of largest modulus on the edge of the largest `mu`,
/// alone with that modulus; and the cone certificate that the sequence has a
/// component on its solution (`_poincare_estimate`).
fn poincare_estimate(a: &HolonomicSequence) -> PolyResult<Option<AsymptoticEstimate>> {
    let operator: &Operator = &a.coefficients;
    let r: usize = a.order();
    if r > CERTIFICATE_ORDER {
        return Ok(None);
    }
    let polygon: Vec<Edge> = edges(operator);
    if polygon.len() > 1 && r > 2 {
        // the existence of the solutions rests on the general theorem of
        // Birkhoff and Trjitzinsky there
        return Ok(None);
    }
    for edge in &polygon {
        if !edge.mu.is_int() || !crate::polys::sqfreetools::dup_sqf_p(&edge.characteristic, &QQ) {
            return Ok(None);
        }
    }
    let Some(top) = polygon.last() else {
        return Ok(None);
    };
    let Some(mu) = top.integral()? else {
        return Ok(None);
    };
    let q: Operator = normalized_by_factorial(operator, mu);
    // the recurrence of b(n) = a(n)/factorial(n)**mu: its top edge is
    // horizontal, at the indices top.left, ..., r
    let degree: i64 = q[r].len() as i64 - 1;
    let width: i64 = (r - top.left) as i64;
    for sigma in [1i64, -1] {
        let mut qs: Operator = q
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if sigma < 0 && i % 2 == 1 {
                    dup_neg(p, &QQ)
                } else {
                    p.clone()
                }
            })
            .collect();
        if qs[r][0] < Rat::ZERO {
            qs = qs.iter().map(|p| dup_neg(p, &QQ)).collect();
        }
        let mut powers: Powers = Powers::new();
        for (i, p) in qs.iter().enumerate().skip(top.left) {
            let c: Rat = coefficient(p, degree);
            if c != Rat::ZERO {
                powers.insert((i - top.left) as i64, c);
            }
        }
        let chis: Polynomial = from_powers(&powers);
        let Some(((mut lo, mut hi), _)) = dup_isolate_real_roots(&chis, None).pop() else {
            continue;
        };
        while lo <= Rat::ZERO && Rat::ZERO < hi {
            // chi(0) is not zero: the root is away from 0
            let eps: Rat = (&hi - &lo) / integer(4);
            (lo, hi) = dup_refine_real_root(&chis, lo, hi, &eps);
        }
        if hi <= Rat::ZERO {
            continue;
        }
        let mut found: Option<i32> = None;
        for size in [4i64, 8, 16, 64, 256, 1024] {
            let eps: Rat = rat(1, size);
            if lo < hi {
                let width: Rat = &lo * &eps / integer(4);
                (lo, hi) = dup_refine_real_root(&chis, lo, hi, &width);
            }
            let (lower, upper): (Rat, Rat) = (&lo * (Rat::ONE - &eps), &hi * (Rat::ONE + &eps));
            let centre: (Rat, Rat) = (Rat::ZERO, Rat::ZERO);
            let inside: i64 = match crate::polys::complexroots::dup_count_roots_in_disc(&chis, &centre, &lower) {
                Ok(inside) => inside,
                Err(PolyError::Value(_)) => continue,
                Err(error) => return Err(error),
            };
            if inside != width - 1 {
                continue;
            }
            let Some(bound) = cone_bound(&qs, &lower, &upper, a.base)? else {
                continue;
            };
            found = state_in_cone(a, mu, sigma, &lower, &upper, bound);
            if found.is_some() {
                break;
            }
        }
        let Some(sign) = found else {
            continue;
        };
        // the root, and the exponent in QQ(rho)
        let f: Polynomial = root_factor(&chis, &lo, &hi)?;
        let z: Basic = Dummy::new("z", &[]).0;
        let last: i64 = dup_count_real_roots(&f, None, None) - 1;
        let rho: Basic = rootof(&polynomial_expr(&f, &z)?, last, Some(&z), true)?;
        let Some(edge) = edges(&qs).pop() else {
            return Ok(None);
        };
        return Ok(Some(AsymptoticEstimate {
            constant: None,
            sign,
            factorial_power: integer(mu),
            base: expand(&product2(&Basic::int(sigma), &rho)?)?,
            power: element_expr(&edge.alpha(&qs, &f)?, &rho)?,
            method: if polygon.len() == 1 {
                Proof::BirkhoffAdams
            } else {
                Proof::WongLi
            },
        }));
    }
    Ok(None)
}

/// The least `N >= base` from which the recurrence maps the cone `{x_0 >= 0, L
/// x_i <= x_(i+1) <= U x_i}` into itself, when the conditions hold for large `n`;
/// `None` otherwise. On the rays `(1, t_1, t_1 t_2, ...)`, `t_i` in `{L, U}`, the
/// next value `x_r = -sum q_i(n) x_i/q_r(n)` must lie between `L x_(r-1)` and `U
/// x_(r-1)`: polynomial inequalities in `n` (`_cone_bound`).
fn cone_bound(q: &[Polynomial], lower: &Rat, upper: &Rat, base: i64) -> PolyResult<Option<i64>> {
    let r: usize = q.len() - 1;
    let Some(mut bound) = largest_root_above(&q[r], &integer(base))? else {
        return Ok(None);
    };
    for choice in 0u32..1 << (r - 1) {
        crate::timeout::check()?;
        let mut ray: Vec<Rat> = vec![Rat::ONE];
        for i in (0..r - 1).rev() {
            let t: &Rat = if choice >> i & 1 == 0 { lower } else { upper };
            ray.push(&ray[ray.len() - 1] * t);
        }
        let mut combination: Polynomial = Vec::new();
        for (p, x) in q[..r].iter().zip(&ray) {
            combination = plus(&combination, &scaled(p, x));
        }
        let last: &Rat = &ray[r - 1];
        let low: Polynomial = dup_sub(&dup_neg(&combination, &QQ), &scaled(&q[r], &(lower * last)), &QQ);
        let high: Polynomial = plus(&scaled(&q[r], &(upper * last)), &combination);
        for condition in [low, high] {
            match largest_root_above(&condition, &integer(bound))? {
                Some(next) => bound = bound.max(next),
                None => return Ok(None),
            }
        }
    }
    Ok(Some(bound))
}

/// The sign `s` of `b(m) = sigma**m a(m)/factorial(m)**mu` at the first `m` in
/// `[N, N + CERTIFICATE_SEARCH)` at which `s*(b(m), ..., b(m + r - 1))` is in the
/// cone, or `None` (`_state_in_cone`).
fn state_in_cone(a: &HolonomicSequence, mu: i64, sigma: i64, lower: &Rat, upper: &Rat, bound: i64) -> Option<i32> {
    let r: usize = a.order();
    let count: i64 = CERTIFICATE_SEARCH + r as i64;
    let values: Vec<Rat> = a.terms(bound + count);
    let mut factorial_m: Int = (1..=bound).fold(Int::ONE, |f, k| f * Int::from(k));
    let mut b: Vec<Rat> = Vec::new();
    for m in bound..bound + count {
        if m > bound {
            factorial_m *= Int::from(m);
        }
        let power: Rat = Rat::from(factorial_m.pow(mu.unsigned_abs() as usize));
        let v: &Rat = &values[m as usize];
        let quotient: Rat = if mu >= 0 { v / power } else { v * power };
        b.push(if sigma < 0 && m % 2 != 0 { -quotient } else { quotient });
    }
    let in_cone = |pair: &[Rat]| {
        if pair[0] == Rat::ZERO {
            return false;
        }
        let ratio: Rat = &pair[1] / &pair[0];
        *lower <= ratio && ratio <= *upper
    };
    b.windows(r)
        .take(CERTIFICATE_SEARCH as usize)
        .find(|window| window[0] != Rat::ZERO && window.windows(2).all(in_cone))
        .map(|window| if window[0] > Rat::ZERO { 1 } else { -1 })
}

// ---------------------------------------------------------------------------
// guessing

/// The operator of `guess_recurrence`, over `QQ`.
fn guess(terms: &[Rat], max_order: Option<usize>, max_degree: Option<usize>) -> PolyResult<Option<Operator>> {
    use crate::concrete::guess::{guess_recurrence, MARGIN};
    let guessed = guess_recurrence(terms, max_order, max_degree, MARGIN)?;
    Ok(guessed.map(|g| {
        let rational = |p: &Vec<Int>| p.iter().map(|c| Rat::from(c.clone())).collect();
        g.coefficients.iter().map(rational).collect()
    }))
}

/// The number of terms the search sees, the others held back.
fn used_terms(count: usize, check: Option<usize>) -> PolyResult<usize> {
    let held: usize = check.unwrap_or_else(|| (count / HELD_BACK).max(2));
    if held < 1 || held >= count {
        return Err(value_error(
            "the number of terms held back must be positive and below the number of terms".to_string(),
        ));
    }
    Ok(count - held)
}

/// The sequence with these values, `None` when they do not satisfy the
/// recurrence.
fn accepted(operator: &[Polynomial], values: &[Rat]) -> PolyResult<Option<HolonomicSequence>> {
    match HolonomicSequence::new(operator, values, 0) {
        Ok(sequence) => Ok(Some(sequence)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// A holonomic sequence with these first terms, or `None`: the recurrence of
/// least size ([`crate::concrete::guess::guess_recurrence`]) is searched among
/// the first terms and accepted only when it holds on the last `check` terms too
/// (by default a fifth of them, at least two), which the search has not seen. The
/// recurrence is a conjecture beyond the terms given
/// (`guess_holonomic_sequence`).
pub fn guess_holonomic_sequence(
    terms: &[Rat],
    max_order: Option<usize>,
    max_degree: Option<usize>,
    check: Option<usize>,
) -> PolyResult<Option<HolonomicSequence>> {
    let used: usize = used_terms(terms.len(), check)?;
    match guess(&terms[..used], max_order, max_degree)? {
        Some(operator) => accepted(&operator, terms),
        None => Ok(None),
    }
}

/// A linear recurrence with constant coefficients of least order for the terms
/// (Berlekamp–Massey, [`crate::polys::berlekampmassey::berlekamp_massey`]), found
/// from all but the last `check` terms (by default a fifth, at least two), from
/// at least twice the order of them, and checked on the others; `None` when there
/// is none of order at most `max_order` that the terms establish
/// (`find_linear_recurrence`).
pub fn find_linear_recurrence(
    terms: &[Rat],
    max_order: Option<usize>,
    check: Option<usize>,
) -> PolyResult<Option<HolonomicSequence>> {
    let used: usize = used_terms(terms.len(), check)?;
    let found: Polynomial = crate::polys::berlekampmassey::berlekamp_massey(&terms[..used], &QQ)?;
    let order: usize = found.len() - 1;
    if 2 * order > used || max_order.is_some_and(|most| order > most) {
        return Ok(None);
    }
    // x**L + c_1 x**(L - 1) + ... + c_L: a(n + L) + c_1 a(n + L - 1) + ... +
    // c_L a(n) = 0
    let operator: Operator = found
        .iter()
        .rev()
        .map(|c| polynomial(std::slice::from_ref(c)))
        .collect();
    accepted(&operator, terms)
}

// ---------------------------------------------------------------------------
// expressions

/// A polynomial in `x` with rational coefficients as a dense list
/// (`_rational_polynomial`).
fn rational_polynomial(e: &Basic, x: &Basic) -> PolyResult<Polynomial> {
    if *e == Basic::zero() {
        return Ok(Vec::new());
    }
    if !e.free_symbols().contains(x) {
        return Ok(vec![fraction(e)?]);
    }
    let coefficients: Vec<Basic> = Poly::new(e, std::slice::from_ref(x))?.all_coeffs()?;
    let dense: Option<Vec<Rat>> = coefficients.iter().map(|c| c.as_rational().cloned()).collect();
    match dense {
        Some(dense) => Ok(polynomial(&dense)),
        None => Err(value_error(format!(
            "{} is not a polynomial in {} with rational coefficients",
            e, x
        ))),
    }
}

/// The polynomial coefficients of the unknowns in `expr` and minus its part free
/// of them (the right-hand side) (`_linear_parts`).
fn linear_parts(expr: &Basic, unknowns: &[Basic], x: &Basic) -> PolyResult<(Operator, Polynomial)> {
    let not_linear = || value_error("the equation is not linear".to_string());
    let whole: Basic = crate::polys::rationaltools::together(expr, false, true)?;
    let denominator: Basic = denom_of(&whole)?;
    if unknowns.iter().any(|u| denominator.has(u)) {
        return Err(not_linear());
    }
    let (parts, free) = linear_combination(&expand(&numer_of(&whole)?)?, unknowns)?.ok_or_else(not_linear)?;
    let operator: Operator = parts
        .iter()
        .map(|c| rational_polynomial(&expand(c)?, x))
        .collect::<PolyResult<_>>()?;
    let rhs: Basic = expand(&crate::core::mul::neg(&free)?)?;
    Ok((operator, rational_polynomial(&rhs, x)?))
}

/// A linear recurrence `sum p_i(n) y(n + i) = rhs(n)` for `n >= start`.
struct ParsedRecurrence {
    operator: Operator,
    rhs: Polynomial,
    start: i64,
}

/// The parts of a linear recurrence in the shifts `y(n + i)`: it holds for `n >=
/// 0` as it is written; a negative least shift moves the index up, a positive one
/// leaves the first values free (`_parsed_recurrence`).
fn parsed_recurrence(equation: &Basic, y: &Basic) -> PolyResult<ParsedRecurrence> {
    let n: Basic = index_of(y)?;
    let expr: Basic = difference(equation)?;
    let mut shifts: BTreeMap<i64, Basic> = BTreeMap::new();
    for t in applications(&expr, y) {
        let offset: Option<i64> = match t.args() {
            [point] => integer_value(&crate::core::add::sub(point, &n)?),
            _ => None,
        };
        let Some(offset) = offset else {
            return Err(value_error(format!("{} is not a shift of {} by an integer", t, y)));
        };
        shifts.insert(offset, t);
    }
    let (Some(least), Some(most)) = (shifts.keys().next().copied(), shifts.keys().next_back().copied()) else {
        return Err(value_error(format!("no {} in the equation", y)));
    };
    let unknowns: Vec<Basic> = (0..=most - least)
        .map(|k| Dummy::new(&format!("y{}", k), &[]).0)
        .collect();
    #[allow(clippy::mutable_key_type)]
    let rule: HashMap<Basic, Basic> = shifts
        .into_iter()
        .map(|(k, t)| (t, unknowns[(k - least) as usize].clone()))
        .collect();
    let mut replaced: Basic = expr.xreplace(&rule);
    // the equation holds for n >= max(0, -least); with m = n + least it holds
    // for m >= max(least, 0)
    if least != 0 {
        replaced = subs(&replaced, &n, &sum2(&n, &Basic::int(-least))?)?;
    }
    let (operator, rhs) = linear_parts(&replaced, &unknowns, &n)?;
    Ok(ParsedRecurrence {
        operator,
        rhs,
        start: least.max(0),
    })
}

/// The solution of a linear recurrence with polynomial coefficients in `y(n + i)`
/// with these first values `y(0), y(1), ...` (`holonomic_sequence`).
///
/// The recurrence holds for `n >= 0` as it is written (a negative least shift
/// `y(n - 1)` moves the index up, a least shift above `y(n)` leaves the first
/// values free, as [`crate::solvers::recurr::rsolve_linear`] reads it). A
/// right-hand side polynomial in `n` of degree `d` is removed by applying `(S -
/// 1)**(d + 1)` (`S` the shift), the extra initial values computed by the given
/// recurrence.
pub fn holonomic_sequence(equation: &Basic, y: &Basic, initial: &[Rat]) -> PolyResult<HolonomicSequence> {
    let parsed: ParsedRecurrence = parsed_recurrence(equation, y)?;
    if parsed.rhs.is_empty() {
        return HolonomicSequence::new(&parsed.operator, initial, parsed.start);
    }
    // (S - 1)**(d + 1) L: sum_k binomial(d + 1, k) (-1)**(d + 1 - k) (L y)(n + k)
    let top: usize = parsed.rhs.len();
    let mut composed: Operator = vec![Vec::new(); parsed.operator.len() + top];
    let mut c: Rat = if top % 2 == 0 { Rat::ONE } else { integer(-1) };
    for k in 0..=top {
        for (i, p) in parsed.operator.iter().enumerate() {
            composed[i + k] = plus(&composed[i + k], &scaled(&shifted(p, k as i64), &c));
        }
        c = -c * rat((top - k) as i64, k as i64 + 1);
    }
    let (operator, start) = normalized(&composed, parsed.start)?;
    let needed: i64 = needed_values(&operator, start)?;
    let values: Vec<Rat> = parsed.extend(initial, needed)?;
    HolonomicSequence::new(&composed, &values, parsed.start)
}

impl ParsedRecurrence {
    /// The values continued by the inhomogeneous recurrence `sum p_i(n) y(n + i)
    /// = rhs(n)` (`n >= start`) up to `needed` values, all checked; `Value` when
    /// one is not determined (`_extend_inhomogeneous`).
    fn extend(&self, initial: &[Rat], needed: i64) -> PolyResult<Vec<Rat>> {
        let mut values: Vec<Rat> = initial.to_vec();
        let r: usize = self.operator.len() - 1;
        while (values.len() as i64) < needed {
            let n: i64 = values.len() as i64 - r as i64;
            let lead: Rat = if n >= self.start {
                value(&self.operator[r], n)
            } else {
                Rat::ZERO
            };
            if lead == Rat::ZERO {
                return Err(value_error(format!("{} initial values are needed", values.len() + 1)));
            }
            let rest: Rat = applied_at(&self.operator[..r], &values, n);
            values.push((value(&self.rhs, n) - rest) / lead);
        }
        for n in self.start..values.len() as i64 - r as i64 {
            if applied_at(&self.operator, &values, n) != value(&self.rhs, n) {
                return Err(value_error(format!(
                    "the values do not satisfy the recurrence at n = {}",
                    n
                )));
            }
        }
        Ok(values)
    }
}

/// `(Q_0, ..., Q_d), g, x` of a linear differential equation in `f(x)`
/// (`_parsed_ode`).
fn parsed_ode(equation: &Basic, f: &Basic) -> PolyResult<(Operator, Polynomial, Basic)> {
    let x: Basic = index_of(f)?;
    let function: Arc<UndefinedFunction> = function_of(f)?;
    let expr: Basic = difference(equation)?;
    let mut orders: BTreeMap<u64, Basic> = BTreeMap::from([(0, f.clone())]);
    for d in expr.atoms(Some(&|e: &Basic| matches!(e.head(), Head::Derivative))) {
        if d.args()[0] == *f {
            match derivative_counts(&d).as_slice() {
                [(variable, count)] if *variable == x => {
                    orders.insert(*count, d);
                }
                _ => return Err(value_error(format!("{} is not a derivative in {}", d, x))),
            }
        } else if !applications(&d, f).is_empty() {
            return Err(value_error(format!("{} is not a derivative of {}", d, f)));
        }
    }
    let top: u64 = orders.keys().next_back().copied().unwrap_or(0);
    let unknowns: Vec<Basic> = (0..=top).map(|k| Dummy::new(&format!("f{}", k), &[]).0).collect();
    #[allow(clippy::mutable_key_type)]
    let rule: HashMap<Basic, Basic> = orders
        .into_iter()
        .map(|(k, d)| (d, unknowns[k as usize].clone()))
        .collect();
    let replaced: Basic = expr.xreplace(&rule);
    if !applications(&replaced, f).is_empty() {
        return Err(value_error(format!(
            "{} appears other than in its derivatives",
            function.name
        )));
    }
    let (operator, rhs) = linear_parts(&replaced, &unknowns, &x)?;
    Ok((operator, rhs, x))
}

/// The power series solution at `0` of a linear differential equation with
/// polynomial (or rational) coefficients and a polynomial right-hand side, with
/// these first Taylor coefficients (`holonomic_function`).
pub fn holonomic_function(equation: &Basic, f: &Basic, initial: &[Rat]) -> PolyResult<HolonomicFunction> {
    let (operator, rhs, _) = parsed_ode(equation, f)?;
    HolonomicFunction::new(&operator, initial, &rhs)
}

/// The linear differential equation (its left-hand side, the right-hand side
/// moved over) of the generating function `f(x) = sum y(n) x**n` of the solutions
/// of a homogeneous recurrence in `y(n + i)`. The polynomial part depends on the
/// first values: those given in `initial` (the equation then divided by the
/// common factors of its coefficients, as
/// [`HolonomicSequence::differential_equation`] does), the values `y(0), y(1),
/// ...` themselves otherwise (`recurrence_to_differential_equation`).
pub fn recurrence_to_differential_equation(equation: &Basic, y: &Basic, f: &Basic, initial: Option<&[Rat]>) -> R {
    let parsed: ParsedRecurrence = parsed_recurrence(equation, y)?;
    if !parsed.rhs.is_empty() {
        return Err(value_error("the recurrence must be homogeneous".to_string()));
    }
    let x: Basic = index_of(f)?;
    if let Some(initial) = initial {
        return holonomic_sequence(equation, y, initial)?.differential_equation(&function_of(f)?, &x, false);
    }
    let (operator, start) = normalized(&parsed.operator, parsed.start)?;
    let r: i64 = operator.len() as i64 - 1;
    let coefficients: Operator = ode_operator(&operator);
    let sign: Basic = Basic::int(if coefficients[coefficients.len() - 1][0] < Rat::ZERO {
        -1
    } else {
        1
    });
    let mut lhs: Basic = Basic::zero();
    for (k, q) in coefficients.iter().enumerate().filter(|(_, q)| !q.is_empty()) {
        let signed: Basic = product2(&sign, &polynomial_expr(q, &x)?)?;
        lhs = sum2(&lhs, &product2(&signed, &derivative_of_order(f, &x, k)?)?)?;
    }
    let head: Arc<UndefinedFunction> = function_of(y)?;
    let mut g: Basic = Basic::zero();
    for m in 0..start + r {
        for (i, p) in operator.iter().enumerate() {
            let k: i64 = m - r + i as i64;
            if k >= 0 && !p.is_empty() {
                let first: Basic = head.apply(vec![Basic::int(k)])?;
                let scaled: Basic = product2(&Basic::from_rational(value(p, m - r)), &first)?;
                g = sum2(&g, &product2(&scaled, &power(&x, &Basic::int(m))?)?)?;
            }
        }
    }
    crate::core::add::sub(&lhs, &product2(&sign, &g)?)
}

/// The recurrence `sum R_i(n) y(n + i)` (its left-hand side) of the Taylor
/// coefficients `y(n)` at `0` of the solutions of a linear differential equation
/// with polynomial coefficients and a polynomial right-hand side, with the first
/// `n` from which it holds (below it, the coefficients satisfy the relations with
/// the right-hand side) (`differential_equation_to_recurrence`).
pub fn differential_equation_to_recurrence(equation: &Basic, f: &Basic, y: &Basic) -> PolyResult<(Basic, i64)> {
    let (operator, rhs, _) = parsed_ode(equation, f)?;
    let n: Basic = index_of(y)?;
    let recurrence: OdeRecurrence = OdeRecurrence::new(&operator, &rhs)?;
    let shown: Basic = recurrence_expr(&primitive(&recurrence.operator), &function_of(y)?, &n)?;
    Ok((shown, recurrence.start))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Basic {
        crate::core::parsing::parse(text, true).unwrap()
    }

    fn sequence(coefficients: &[&[i64]], initial: &[i64], start: i64) -> HolonomicSequence {
        let operator: Operator = coefficients.iter().map(|p| rationals(p)).collect();
        HolonomicSequence::new(&operator, &rationals(initial), start).unwrap()
    }

    fn rationals(values: &[i64]) -> Vec<Rat> {
        values.iter().map(|v| integer(*v)).collect()
    }

    fn catalan() -> HolonomicSequence {
        sequence(&[&[-4, -2], &[1, 2]], &[1], 0)
    }

    fn fibonacci() -> HolonomicSequence {
        sequence(&[&[-1], &[-1], &[1]], &[0, 1], 0)
    }

    #[test]
    fn terms_and_closure_properties() {
        let c: HolonomicSequence = catalan();
        assert_eq!(c.terms(8), rationals(&[1, 1, 2, 5, 14, 42, 132, 429]));
        assert_eq!(c.mul(&c).unwrap().terms(5), rationals(&[1, 1, 4, 25, 196]));
        assert_eq!(c.partial_sums().unwrap().terms(5), rationals(&[1, 2, 4, 9, 23]));
        let square: HolonomicSequence = c.cauchy_product(&c).unwrap();
        assert_eq!(square.to_string(), "HolonomicSequence([[-4, -6], [1, 3]], [1])");
        assert_eq!(square.terms(5), rationals(&[1, 2, 5, 14, 42]));
        // Cassini's identity
        let f: HolonomicSequence = fibonacci();
        let (f1, f2) = (f.shifted(1).unwrap(), f.shifted(2).unwrap());
        let cassini: HolonomicSequence = f1.mul(&f1).unwrap().sub(&f.mul(&f2).unwrap()).unwrap();
        assert_eq!(cassini.order(), 3);
        assert_eq!(
            cassini.minimized(None).unwrap().to_string(),
            "HolonomicSequence([[1], [1]], [1])"
        );
        let harmonic: HolonomicSequence = sequence(&[&[1, 0], &[-1, -1]], &[0, 1], 1).partial_sums().unwrap();
        assert_eq!(
            harmonic.to_string(),
            "HolonomicSequence([[1, 1], [-2, -3], [1, 2]], [0, 1, Fraction(3, 2)], start=1)"
        );
    }

    #[test]
    fn eventually_zero_and_refused_sequences() {
        assert_eq!(sequence(&[&[-1, 5], &[1]], &[1], 0).zero_from().unwrap(), Some(6));
        assert_eq!(catalan().zero_from().unwrap(), None);
        let operator: Operator = vec![rationals(&[-1]), rationals(&[-1]), rationals(&[1])];
        assert!(HolonomicSequence::new(&operator, &rationals(&[0]), 0).is_err());
        assert!(HolonomicSequence::new(&operator, &rationals(&[0, 1, 1, 3]), 0).is_err());
    }

    #[test]
    fn guessed_recurrences() {
        let motzkin: Vec<Rat> = rationals(&[1, 1, 2, 4, 9, 21, 51, 127, 323, 835, 2188, 5798, 15511, 41835, 113634]);
        let found: HolonomicSequence = guess_holonomic_sequence(&motzkin, None, None, None).unwrap().unwrap();
        let a: Arc<UndefinedFunction> = function_of(&read("a(n)")).unwrap();
        assert_eq!(
            found.recurrence(&a, &read("n")).unwrap(),
            read("(-3*n - 3)*a(n) + (-2*n - 5)*a(n + 1) + (n + 4)*a(n + 2)")
        );
        assert_eq!(
            found.asymptotic_estimate().unwrap().unwrap().text().unwrap(),
            "AsymptoticEstimate(3**n/n**(3/2), constant positive)"
        );
        let terms: Vec<Rat> = rationals(&[0, 1, 1, 2, 3, 5, 8, 13, 21, 34]);
        let found: HolonomicSequence = find_linear_recurrence(&terms, None, None).unwrap().unwrap();
        assert_eq!(found.coefficients, fibonacci().coefficients);
    }

    #[test]
    fn asymptotic_estimates() {
        let text = |s: &HolonomicSequence| s.asymptotic_estimate().unwrap().map(|e| e.text().unwrap());
        assert_eq!(
            text(&catalan()).as_deref(),
            Some("AsymptoticEstimate(4**n/(sqrt(pi)*n**(3/2)))")
        );
        let apery: HolonomicSequence = sequence(&[&[1, 3, 3, 1], &[-34, -153, -231, -117], &[1, 6, 12, 8]], &[1, 5], 0);
        assert_eq!(
            text(&apery).as_deref(),
            Some("AsymptoticEstimate((12*sqrt(2) + 17)**n/n**(3/2), constant positive)")
        );
        let derangements: HolonomicSequence = sequence(&[&[-1, -1], &[-1, -1], &[1]], &[1, 0], 0);
        assert_eq!(
            text(&derangements).as_deref(),
            Some("AsymptoticEstimate(factorial(n), constant positive)")
        );
        let formal: Vec<String> = derangements
            .formal_solutions()
            .unwrap()
            .iter()
            .map(|s| s.text().unwrap())
            .collect();
        assert_eq!(formal, ["FormalSolution((-1)**n/n)", "FormalSolution(factorial(n))"]);
        // two roots of the same modulus: nothing is proved
        assert_eq!(text(&sequence(&[&[-4], &[0], &[1]], &[2, 0], 0)), None);
    }

    #[test]
    fn differential_equations() {
        let f: Arc<UndefinedFunction> = function_of(&read("f(x)")).unwrap();
        assert_eq!(
            catalan()
                .differential_equation(&f, &read("x"), false)
                .unwrap()
                .to_string(),
            "(2*x - 1)*f(x) + (4*x**2 - x)*Derivative(f(x), x) + 1"
        );
        let equation: Basic = read("y(n + 2) - y(n + 1) - y(n)");
        let found: Basic = recurrence_to_differential_equation(&equation, &read("y(n)"), &read("f(x)"), None).unwrap();
        assert_eq!(found, read("-x*y(0) + x*y(1) + (x**2 + x - 1)*f(x) + y(0)"));
        // f' = f + 1
        let slope: Basic = derivative_of_order(&read("f(x)"), &read("x"), 1).unwrap();
        let equation: Basic = crate::core::add::sub(&slope, &read("f(x) + 1")).unwrap();
        let (found, start) = differential_equation_to_recurrence(&equation, &read("f(x)"), &read("y(n)")).unwrap();
        assert_eq!((found, start), (read("(n + 1)*y(n + 1) - y(n)"), 1));
        let series: HolonomicFunction = holonomic_function(&equation, &read("f(x)"), &[Rat::ZERO]).unwrap();
        assert_eq!(series.series(4), vec![Rat::ZERO, Rat::ONE, rat(1, 2), rat(1, 6)]);
        // the triangular numbers
        let sums = holonomic_sequence(&read("y(n + 1) - y(n) - n"), &read("y(n)"), &[Rat::ZERO]).unwrap();
        assert_eq!(sums.terms(6), rationals(&[0, 0, 1, 3, 6, 10]));
    }
}
