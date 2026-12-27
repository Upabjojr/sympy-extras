//! Port of `sympy_extras/solvers/qrecurr.py`, whose documentation follows.
//!
//! Linear recurrences whose coefficients are rational functions of `c^n`,
//! or of `n` and `c^n` together.
//!
//! A recurrence
//!
//! p_d(n, c^n)\, y(n + d) + \cdots + p_0(n, c^n)\, y(n) = f(n),
//!
//! with `p_i` rational functions of `n` and of `Q = c^n` (`c` free of `n`:
//! a symbol, a number or an expression in the parameters) is solved here.
//! With `y(n) = Y(n, Q)` the shift `n \to n + 1` acts on the rational
//! functions of `n` and `Q` as `\sigma: (n, Q) \to (n + 1, cQ)`: when `c`
//! is neither `0` nor a root of unity (the base is *regular*), `K(n, Q)` is
//! a `\Pi\Sigma`-field in Karr's sense [Karr] (`K` the rational functions
//! of the parameters), `Q` a `\Pi`-monomial (`\sigma Q = cQ`) and `n` a
//! `\Sigma`-monomial (`\sigma n = n + 1`); an equation whose coefficients are
//! free of `n` (the *pure* case) is a linear `q`-difference equation for `q
//! = c`.
//!
//! # The algorithms
//!
//! The exact tools (no search bound): the *q-logarithm*, the integer `m`
//! with `v = c^m` (an approximation at a sample point of the parameters gives
//! `m`, and `v - c^m` is then proved zero), and the *orbits*: two irreducible
//! polynomials `f, g` of `K[n, Q]` (not `Q`) with `g = \lambda\, \sigma^h f`,
//! whose shift `h` is read off two coefficients (a q-logarithm of a quotient
//! of two coefficients of the highest power of `n`, or the second highest
//! power of `n`, linear in `h`) and checked.
//!
//! * **Rational solutions** (`rsolve_q_rational`, used by
//!   `q_polynomial_solutions`), `y = P(n, Q)/(Q^\mu U(n, Q))`:
//!
//!   1. `U` is Abramov's universal denominator [Abramov] over `K[n, Q]`:
//!      with `A = \sigma^{-d} p_d` and `B = p_0` (the powers of `Q` removed),
//!      the dispersion set `H = \{h \ge 0 : \gcd(A, \sigma^h B) \ne 1\}` is
//!      read off the orbits of their irreducible factors (exactly), and `g =
//!      \gcd(A, \sigma^h B)` for `h` in `H` from the largest gives `U
//!      \leftarrow U \prod_{i=0}^{h} \sigma^{-i} g`, `A \leftarrow A/g`, `B
//!      \leftarrow B/\sigma^{-h} g`. The argument of Abramov holds in the
//!      factorial ring `K[n, Q]` because the orbits of its irreducible
//!      polynomials other than `Q` are infinite (`n` is a
//!      `\Sigma`-monomial, the base no root of unity);
//!   2. with `P` written `\sum_\mu P_\mu(n) Q^\mu` and the equation
//!      `\sum_i b_i \sigma^i P = F` for `P`, the lowest power `\mu` of `Q` in
//!      `P` makes the lowest terms `\sum_i \beta_i(n) c^{i\mu} P_\mu(n + i)`
//!      vanish, `\beta_i` the coefficients of the lowest power of `Q` in the
//!      `b_i`: a polynomial `P_\mu` exists only when `c^\mu` is a root of
//!      `\sum_i \mathrm{lc}_n(\beta_i) X^i` (the terms of the highest degree
//!      in `n`), a root in `K`: the linear factors of that polynomial, whose
//!      roots give `\mu` by the q-logarithm, or the right-hand side gives it;
//!      the highest power likewise. In the pure case these are the indicial
//!      equations of Abramov's `q`-analogue [Abramov];
//!   3. the degree in `n`: the highest powers of `n` in the equation,
//!      `M(P_E) = \sum_i \mathrm{lc}_n(b_i) \sigma^i P_E` (the `b_i` of the
//!      highest degree `D` in `n`), vanish unless the right-hand side has
//!      degree `D + E` in `n`; when `M` has no nonzero solution in the
//!      Laurent polynomials of step 2, `E \le \deg_n F - D` (Karr, Schneider
//!      [Schneider]). Otherwise, in the pure case, `E \le \deg_n F + d`
//!      (Karr [Karr]); in the mixed case the same number is a search bound
//!      only (Schneider's bound for this case is not implemented): a solution
//!      of a higher degree is not found;
//!   4. the coefficients solve a linear system over `K`: a particular
//!      solution and a basis of the solutions of the homogeneous equation.
//!
//! * **q-hypergeometric solutions** (`rsolve_q_hypergeometric`, pure
//!   case), the algorithm qHyper of Abramov, Paule and Petkovšek [APP]: a
//!   solution with `y(n + 1)/y(n) = r(Q)` has `r = Z Q^k A(Q) C(cQ)/(B(Q)
//!   C(Q))`, `A, B, C` monic with nonzero constant terms, `A` dividing the
//!   trailing coefficient and `B(c^{d-1} Q)` the leading one (both without
//!   their powers of `Q`), `-\mathrm{ord}_Q p_d \le k \le \mathrm{ord}_Q
//!   p_0`; with `P_i = c^{k i(i-1)/2} Q^{ki} p_i \prod_{j<i} A(c^j Q)
//!   \prod_{i \le j < d} B(c^j Q)` the equation is `\sum_i Z^i P_i(Q) C(c^i
//!   Q) = 0`: `Z` is a root of the polynomial of the lowest coefficients of
//!   the `P_i`, `Z c^{\deg C}` one of the polynomial of their leading
//!   coefficients (which bounds `\deg C` by a q-logarithm), and `C` solves a
//!   linear system. The monic divisors are those of the irreducible factors
//!   over `K`, and the roots `Z` those found in radicals: a solution whose
//!   `A` or `B` splits a factor irreducible over `K` (a root of an
//!   irreducible factor of degree three or more not in radicals) is not
//!   found. The solutions are grouped into a basis of their span (their
//!   values at `d` consecutive indices after the integer zeros of the
//!   leading coefficient).
//!
//! * **d'Alembertian solutions** (`rsolve_q_dalembertian`), the
//!   `q`-analogue of Abramov and Petkovšek [AP]: a solution `h` with a
//!   rational ratio `r = \sigma h/h` (q-hypergeometric in the pure case,
//!   rational, or a product in the first order case) gives `L = L' \circ
//!   (\Delta) \circ h^{-1}`: with `y = h z`, `w = \Delta z`, the equation
//!   becomes `\sum_{j<d} q_j w(n + j) = f/h` with `q_j = \sum_{i>j} p_i
//!   \prod_{l<i} \sigma^l r`, of order `d - 1`, solved recursively; then `y
//!   = h \sum_{k<n} w(k)`. The right-hand side of the reduced equations is
//!   any expression (the sums stay unevaluated when no closed form is
//!   found), so that an inhomogeneous equation whose operator factors into
//!   first order factors is solved whatever its right-hand side. In the
//!   mixed case the first order right factors are those of the rational
//!   solutions only (the `\Pi\Sigma`-hypergeometric solutions of order two
//!   and more are not searched).
//!
//! * **First order**: `y(n) = h(n) (C + \sum_{k=s}^{n-1} f(k)/(p_1(k)
//!   h(k + 1)))` with `h(n) = \prod_{j=s}^{n-1} r(j)`, `r = -p_0/p_1`, `s`
//!   after the integer zeros of `p_0` and `p_1`: the irreducible factors of
//!   `r` grouped by orbits, each orbit written as the product of one of its
//!   members (`RisingFactorial` for a linear polynomial in `n`,
//!   `QPochhammer` for a linear one in `Q`, `Product` otherwise) and a
//!   rational function (the telescoped quotients), the powers of `Q` as
//!   `c^{k n(n-1)/2}`. Any base works here, `(-1)^n` too.
//!
//! `q_generic_solution` is the solver of
//! `rsolve_linear` for these equations
//! (the base read off the coefficients; the right-hand side is any
//! expression, `c**(n*(n + 1)/2)` too): the rational solutions first
//! (closed forms), then in the pure case the q-hypergeometric ones, and the
//! d'Alembertian ones when these do not span the solutions, every solution
//! checked by iterating the equation exactly at six indices (the powers
//! `c**(k - m)` with a symbolic `m` written with a new symbol for
//! `c**m`, so that the check stays a computation with rational
//! functions);
//! the parameters at which the leading coefficient vanishes at one of the
//! indices `0, ..., d` (`n + c**n` at `n = 1` for `c = -1`) are
//! candidates of the cases of the isolated values (in the mixed case such
//! values form an infinite family, `c**m = -m`: those of the later indices
//! get no case, and the general formula, with a zero factor in a
//! denominator there, is undefined at them, see `docs/conventions.md`).
//!
//! # References
//!
//! * [Abramov] S. A. Abramov, Rational solutions of linear difference and
//!   q-difference equations with polynomial coefficients, ISSAC 1995,
//!   285–289.
//! * [APP] S. A. Abramov, P. Paule, M. Petkovšek, q-Hypergeometric solutions
//!   of q-difference equations, Discrete Mathematics 180 (1998) 3–22.
//! * [AP] S. A. Abramov, M. Petkovšek, D'Alembertian solutions of linear
//!   differential and difference equations, ISSAC '94, 169–174.
//! * [Karr] M. Karr, Summation in finite terms, J. ACM 28 (1981) 305-350.
//! * [Schneider] C. Schneider, Degree bounds to find polynomial solutions of
//!   parameterized linear difference equations in ΠΣ-fields, Applicable
//!   Algebra in Engineering, Communication and Computing 16 (2005) 1–32.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{parts, Complex, Real};
use crate::core::expr::{
    as_coeff_add, as_coeff_mul, as_numer_denom, as_powers_dict, factors_of, is_integer_class, polynomial_like,
    terms_of, PolynomialKind,
};
use crate::core::function::{derivative, expand_default as expand};
use crate::core::subs::{subs, subs_mapping};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult};
use crate::polys::polytools::{factor, factor_list, gcd_expr, ExprFactors, Poly};
use crate::solvers::recurr::{
    general_from, genuine_not_implemented, is_zero as proved_zero, normal, not_finite, pairs_of, piecewise,
    symbol_name, value, Generic, Points, Solution, MAX_HEAD,
};

type R = PolyResult<Basic>;

/// Numbers for the names of the dummies (the typed polynomials identify their
/// symbols by name; `_COUNTER`).
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// The most pairs of divisors (with the powers of `Q`) tried by qHyper for one
/// operator (`_MAX_PAIRS`).
const MAX_PAIRS: u64 = 400;

/// The names of the indices of the sums and the products, in order
/// (`_INDEX_NAMES`).
const INDEX_NAMES: [&str; 5] = ["k", "j", "i", "l", "m"];

/// The sample values of the symbols at which a q-logarithm is approximated
/// (`_SAMPLES`).
const SAMPLES: [(i64, i64); 10] = [
    (13, 7),
    (17, 11),
    (19, 5),
    (23, 13),
    (29, 17),
    (31, 19),
    (37, 23),
    (41, 29),
    (43, 31),
    (47, 37),
];

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn mul2(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pow(b: &Basic, k: i64) -> R {
    crate::core::power::pow(b, &int(k))
}
fn power(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn gcd(a: &Basic, b: &Basic) -> R {
    gcd_expr(a, b, &[])
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn is_one(e: &Basic) -> bool {
    *e == Basic::one()
}
fn dummy(name: &str) -> Basic {
    Dummy::new(name, &[]).0
}
fn small(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    as_numer_denom(&cancel(e)?)
}
fn is_free_of(e: &Basic, x: &Basic) -> bool {
    !e.free_symbols().contains(x)
}
fn rational_in(e: &Basic, q: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(q), PolynomialKind::Rational) == Some(true)
}
fn is_sum(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum)
}
fn has_head(e: &Basic, pattern: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(pattern)
}
/// An error which the polynomials raise for an expression they do not take
/// (`BasePolynomialError`, `ValueError`, `TypeError`).
fn not_a_polynomial(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_))
}

/// A recurrence `sum coefficients[i] y(n + i) = rhs` with `c**(j*n + k)`
/// written `Q**j*c**k`: `coefficients` rational in `Q` (free of `n`), `rhs`
/// polynomial in `n` and rational in `Q` (`QForm`).
#[derive(Debug, Clone)]
pub struct QForm {
    pub base: Basic,
    pub q: Basic,
    pub coefficients: Vec<Basic>,
    pub rhs: Basic,
}

/// `(j, k)` with `e = j*n + k`, `j != 0` an integer and `k` free of `n`
/// (`_linear_exponent`).
fn linear_exponent(e: &Basic, n: &Basic) -> PolyResult<Option<(i64, Basic)>> {
    let slope: Basic = derivative(&expand(e)?, n)?;
    let rest: Basic = expand(&sub(e, &mul2(&slope, n)?)?)?;
    Ok(match small(&slope) {
        Some(j) if j != 0 && is_free_of(&rest, n) => Some((j, rest)),
        _ => None,
    })
}

/// `(c, Q, exprs)` with the powers `c**(j*n + k)` of the one base `c` (free of
/// `n`) written `Q**j*c**k`; `None` when there is no such power, or there are
/// several bases, or a power of `n` of another form (`_written`).
fn written_in_q(exprs: &[Basic], n: &Basic) -> PolyResult<Option<(Basic, Basic, Vec<Basic>)>> {
    let mut base: Option<Basic> = None;
    for e in exprs {
        for node in e.atoms(Some(&|e: &Basic| e.is_pow() && !is_free_of(&e.args()[1], n))) {
            let (b, exponent) = (&node.args()[0], &node.args()[1]);
            if !is_free_of(b, n) || linear_exponent(exponent, n)?.is_none() {
                return Ok(None);
            }
            if base.as_ref().is_some_and(|known| known != b) {
                return Ok(None);
            }
            base = Some(b.clone());
        }
    }
    let Some(base) = base.filter(|b| !is_zero(b)) else {
        return Ok(None);
    };
    let q: Basic = dummy(&format!("Q_q{}", COUNTER.fetch_add(1, Ordering::Relaxed)));
    let rewritten: Vec<Basic> = exprs
        .iter()
        .map(|e| rewritten(e, n, &base, &q))
        .collect::<PolyResult<_>>()?;
    Ok(Some((base, q, rewritten)))
}

/// `e` with its powers `base**(j*n + k)` written `q**j*base**k` (the other
/// powers as they are) (`_rewritten`).
fn rewritten(e: &Basic, n: &Basic, base: &Basic, q: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|e: &Basic| {
        e.is_pow() && e.args()[0] == *base && !is_free_of(&e.args()[1], n)
    })) {
        if let Some((j, k)) = linear_exponent(&node.args()[1], n)? {
            let value: Basic = mul2(&pow(q, j)?, &power(base, &k)?)?;
            rule.insert(node, value);
        }
    }
    Ok(if rule.is_empty() { e.clone() } else { e.xreplace(&rule) })
}

/// The recurrence as a [`QForm`] when its coefficients contain powers `c**(j*n
/// + k)` of one base `c` free of `n` (`j` an integer, `k` free of `n`) and no
/// other `n` once they are written `Q**j*c**k`, and its right-hand side is
/// polynomial in `n` and rational in `Q`; `None` otherwise (and for the bases
/// `0`, `1` and `-1`). With `mixed`, the coefficients may be rational in `n`
/// too (an expression to rewrite, not a recurrence to solve) (`q_form`).
pub fn q_form(coefficients: &[Basic], rhs: &Basic, n: &Basic, mixed: bool) -> PolyResult<Option<QForm>> {
    let mut exprs: Vec<Basic> = coefficients.to_vec();
    exprs.push(rhs.clone());
    let Some((base, q, rewritten)) = written_in_q(&exprs, n)? else {
        return Ok(None);
    };
    if [int(1), int(-1)].contains(&base) {
        return Ok(None);
    }
    let mut written: Vec<Basic> = rewritten.iter().map(cancel).collect::<PolyResult<_>>()?;
    let right: Basic = written.pop().unwrap_or_else(Basic::zero);
    if written
        .iter()
        .any(|c| (!is_free_of(c, n) && !mixed) || !rational_in(c, &q))
    {
        return Ok(None);
    }
    let (numerator, denominator) = as_numer_denom(&right)?;
    if !is_free_of(&denominator, n)
        || polynomial_like(&numerator, std::slice::from_ref(n), PolynomialKind::Polynomial) != Some(true)
        || !rational_in(&right, &q)
    {
        return Ok(None);
    }
    Ok(Some(QForm {
        base,
        q,
        coefficients: written,
        rhs: right,
    }))
}

// ---------------------------------------------------------------------------
// the field K(n, Q) and its shift

/// The index `n`, the dummy `q` standing for `c**n`, the base `c`, whether the
/// base is regular (no root of unity, not `0`), and the names of the indices
/// taken (`_Context`).
struct Context {
    n: Basic,
    q: Basic,
    c: Basic,
    regular: bool,
    taken: RefCell<BTreeSet<String>>,
}

impl Context {
    fn new(n: &Basic, q: Basic, c: Basic, avoid: &BTreeSet<Basic>) -> Context {
        let regular: bool = regular(&c);
        Context {
            n: n.clone(),
            q,
            c,
            regular,
            taken: RefCell::new(avoid.iter().map(symbol_name).collect()),
        }
    }

    /// A new index for a sum or a product.
    fn index(&self) -> R {
        let numbered = (1..100).flat_map(|i| INDEX_NAMES.iter().map(move |name| format!("{}{}", name, i)));
        for name in INDEX_NAMES.iter().map(|name| name.to_string()).chain(numbered) {
            if self.taken.borrow_mut().insert(name.clone()) {
                return Ok(Symbol::new(&name, &[(Predicate::integer, true)]).0);
            }
        }
        Err(value_error("no index left".to_string()))
    }

    /// `e(n + h, c**h*Q)`.
    fn sigma(&self, e: &Basic, h: i64) -> R {
        if h == 0 {
            return Ok(e.clone());
        }
        let rule: [(Basic, Basic); 2] = [
            (self.n.clone(), add(&[self.n.clone(), int(h)])?),
            (self.q.clone(), mul2(&pow(&self.c, h)?, &self.q)?),
        ];
        subs_mapping(e, &rule)
    }

    /// `e` (in `n` and `Q`) at the index `k`: `n = k`, `Q = c**k`.
    fn at_index(&self, e: &Basic, k: &Basic) -> R {
        // Q first would let the substitution of n reach the exponent of c**k
        // when k contains n: n first, then Q
        subs(&subs(e, &self.n, k)?, &self.q, &power(&self.c, k)?)
    }

    /// `e` with `Q` written `c**n`.
    fn in_n(&self, e: &Basic) -> R {
        subs(e, &self.q, &power(&self.c, &self.n)?)
    }

    /// Whether `n` or `Q` is in `e`.
    fn in_field(&self, e: &Basic) -> bool {
        e.has(&self.n) || e.has(&self.q)
    }

    /// `n + h`.
    fn shifted_index(&self, h: i64) -> R {
        add(&[self.n.clone(), int(h)])
    }
}

/// The square of the modulus of a finite value.
fn modulus_squared(z: &Complex) -> Option<Real> {
    let (re, im) = parts(z);
    (re.repr().is_finite() && im.repr().is_finite()).then(|| &re * &re + &im * &im)
}

/// Whether `c` is not `0` and no root of unity: a number of modulus other than
/// 1, or an expression in symbols (`_regular`).
fn regular(c: &Basic) -> bool {
    if !c.free_symbols().is_empty() {
        return true;
    }
    crate::core::evalf::numeric_value(c, 64)
        .and_then(|z| modulus_squared(&z))
        .is_some_and(|m| {
            let modulus: f64 = m.to_f64().value().sqrt();
            m != Real::ZERO && (modulus - 1.0).abs() > 1e-12
        })
}

/// `log |e|` at a sample point of the symbols, `None` when it has no value
/// there or is zero.
fn log_modulus(e: &Basic, symbols: &[Basic], offset: usize) -> PolyResult<Option<Option<f64>>> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (i, s) in symbols.iter().enumerate() {
        let (p, q) = SAMPLES[(i + offset) % SAMPLES.len()];
        rule.push((
            s.clone(),
            Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(q))?,
        ));
    }
    let Some(z) = crate::core::evalf::numeric_value(&subs_mapping(e, &rule)?, 160) else {
        return Ok(None);
    };
    Ok(modulus_squared(&z).map(|m| (m != Real::ZERO).then(|| m.ln().to_f64().value() / 2.0)))
}

/// The integer `m` with `value == c**m` exactly, `None` when there is none
/// (`c` regular): `m` from the moduli at a sample point of the symbols, then
/// `value - c**m` proved zero (`_q_log`).
fn q_log(value: &Basic, c: &Basic) -> PolyResult<Option<i64>> {
    let v: Basic = normal(value)?;
    if is_one(&v) {
        return Ok(Some(0));
    }
    if is_zero(&v) {
        return Ok(None);
    }
    let mut free: BTreeSet<Basic> = v.free_symbols();
    free.extend(c.free_symbols());
    let mut symbols: Vec<Basic> = free.into_iter().collect();
    symbols.sort_by_cached_key(symbol_name);
    for offset in [0, 3] {
        let (Some(at_c), Some(at_v)) = (log_modulus(c, &symbols, offset)?, log_modulus(&v, &symbols, offset)?) else {
            continue;
        };
        let (Some(ac), Some(av)) = (at_c, at_v) else {
            continue;
        };
        if ac.abs() < 1e-20 {
            continue;
        }
        let estimate: f64 = av / ac;
        let m: f64 = estimate.round();
        if estimate.is_nan() || (estimate - m).abs() > 1e-8 || m.abs() > 1e15 {
            // far from an integer: no exact check needed (they are slow on
            // symbolic exponents)
            return Ok(None);
        }
        let m: i64 = m as i64;
        return Ok(vanishes_generically(&sub(&v, &pow(c, m)?)?)?.then_some(m));
    }
    Ok(None)
}

/// The new symbols of [`generic_powers`] by base and primitive exponent.
type PowerSymbols = HashMap<(Basic, Basic), Basic>;

/// `e` with each power `b**(k + s)`, `k` an integer and `s` a nonnumerical
/// part of the exponent, written `b**k*T**j` with a new symbol `T` for
/// `b**s0`, `s = j*s0`: the products `c*c**(1 - m)`, which the core writes
/// `c**(2 - m)`, become polynomials in `c` and `T`, which `cancel` reduces. A
/// rational function of the bases and of such powers vanishes exactly when the
/// rewritten one does, the powers `b**s0` being algebraically independent of
/// the rest for symbolic exponents (when they are not, a nonzero result is no
/// proof: the callers treat it as "not shown zero"). `symbols` shares the new
/// symbols between calls (`_generic_powers`).
fn generic_powers(e: &Basic, symbols: &mut PowerSymbols) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&|e: &Basic| e.is_pow() && !e.args()[1].free_symbols().is_empty())) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        let (mut constant, mut rest) = as_coeff_add(exponent);
        if !is_integer_class(&constant) {
            (constant, rest) = (Basic::zero(), exponent.clone());
        }
        let (mut j, mut primitive) = as_coeff_mul(&rest);
        if !is_integer_class(&j) {
            (j, primitive) = (Basic::one(), rest);
        }
        let generic: Basic = symbols
            .entry((base.clone(), primitive))
            .or_insert_with(|| dummy("T"))
            .clone();
        let value: Basic = mul2(&power(base, &constant)?, &power(&generic, &j)?)?;
        rule.insert(node, value);
    }
    Ok(if rule.is_empty() { e.clone() } else { e.xreplace(&rule) })
}

/// Whether `e` is zero ([`vanishes`] on the powers with symbolic exponents
/// made generic) (`_zero`).
fn vanishes_generically(e: &Basic) -> PolyResult<bool> {
    vanishes(&generic_powers(e, &mut PowerSymbols::new())?)
}

/// Whether `e` is built from rational numbers and symbols by sums, products
/// and integer powers: a rational function over `QQ`, whose normal form by
/// `cancel` is `0` exactly when it is zero (`_plain`).
fn plain(e: &Basic) -> bool {
    if e.is_rational_class() || e.is_symbol() {
        return true;
    }
    if e.is_pow() {
        return is_integer_class(&e.args()[1]) && plain(&e.args()[0]);
    }
    (e.is_add() || e.is_mul()) && e.args().iter().all(plain)
}

/// Whether `e` is zero, proved ([`crate::solvers::recurr::is_zero`]), without
/// its simplification when the normal form is a nonzero rational function over
/// `QQ` (pivots in the linear systems) (`_vanishes`).
fn vanishes(e: &Basic) -> PolyResult<bool> {
    if is_zero(e) {
        return Ok(true);
    }
    let normal: Basic = normal(e)?;
    if is_zero(&normal) {
        return Ok(true);
    }
    if plain(&normal) {
        return Ok(false);
    }
    proved_zero(&normal)
}

/// The reduced row echelon form of a matrix of expressions and its pivot
/// columns, the pivots decided by [`vanishes`] (as
/// [`crate::solvers::recurr::row_reduce`]) (`_q_row_reduce`).
fn q_row_reduce(rows: &[Vec<Basic>]) -> PolyResult<(Vec<Vec<Basic>>, Vec<usize>)> {
    let mut matrix: Vec<Vec<Basic>> = rows
        .iter()
        .map(|row| row.iter().map(normal).collect::<PolyResult<Vec<Basic>>>())
        .collect::<PolyResult<_>>()?;
    let mut pivots: Vec<usize> = Vec::new();
    let columns: usize = matrix.first().map_or(0, Vec::len);
    let mut r: usize = 0;
    for col in 0..columns {
        if r == matrix.len() {
            break;
        }
        crate::timeout::check()?;
        let mut p: Option<usize> = None;
        for (i, row) in matrix.iter().enumerate().skip(r) {
            if !vanishes(&row[col])? {
                p = Some(i);
                break;
            }
        }
        let Some(p) = p else {
            continue;
        };
        matrix.swap(r, p);
        let pivot: Basic = matrix[r][col].clone();
        for (j, entry) in matrix[r].iter_mut().enumerate() {
            *entry = if j == col {
                Basic::one()
            } else {
                normal(&div(entry, &pivot)?)?
            };
        }
        let pivot_row: Vec<Basic> = matrix[r].clone();
        for (i, row) in matrix.iter_mut().enumerate() {
            if i == r || vanishes(&row[col])? {
                continue;
            }
            let factor: Basic = row[col].clone();
            for (j, (entry, above)) in row.iter_mut().zip(&pivot_row).enumerate() {
                *entry = if j == col {
                    Basic::zero()
                } else {
                    normal(&sub(entry, &mul2(&factor, above)?)?)?
                };
            }
        }
        pivots.push(col);
        r += 1;
    }
    Ok((matrix, pivots))
}

/// Whether `solution` satisfies `sum coefficients[i] y(n + i) = rhs` at `n =
/// start, ..., start + count - 1`, exactly (each value brought to one fraction
/// first, the powers with symbolic exponents generic) (`_verified`).
fn verified(
    coefficients: &[Basic],
    n: &Basic,
    solution: &Basic,
    rhs: &Basic,
    start: i64,
    count: i64,
) -> PolyResult<bool> {
    let mut symbols: PowerSymbols = PowerSymbols::new();
    let mut values: BTreeMap<i64, Basic> = BTreeMap::new();
    let mut reduced = |e: &Basic| -> R {
        let generic: Basic = generic_powers(e, &mut symbols)?;
        match cancel(&generic) {
            Ok(e) => Ok(e),
            Err(e) if not_a_polynomial(&e) => Ok(generic),
            Err(e) => Err(e),
        }
    };
    for at in start..start + count {
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in coefficients.iter().enumerate() {
            let point: i64 = at + i as i64;
            let c: Basic = reduced(&value(c, n, at)?)?;
            let here: Basic = match values.get(&point) {
                Some(known) => known.clone(),
                None => {
                    let found: Basic = reduced(&value(solution, n, point)?)?;
                    values.insert(point, found.clone());
                    found
                }
            };
            terms.push(mul2(&c, &here)?);
        }
        let total: Basic = sub(&add(&terms)?, &reduced(&value(rhs, n, at)?)?)?;
        if not_finite(&total) || !(is_zero(&reduced(&total)?) || vanishes(&total)?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The coefficients of a polynomial in `n` and `Q` by exponents `(i, j)` of
/// `n**i*Q**j`, in the order of the polynomial.
type Terms = Vec<((i64, i64), Basic)>;

/// The coefficients of `e`, a polynomial in `n` and `q`; `None` otherwise
/// (`_terms`).
fn terms_in(e: &Basic, n: &Basic, q: &Basic) -> PolyResult<Option<Terms>> {
    if is_zero(e) {
        return Ok(Some(Terms::new()));
    }
    let p: Poly = match Poly::new(e, &[n.clone(), q.clone()]) {
        Ok(p) => p,
        // coefficients in a domain the polynomials do not have (sqrt(7)*I:
        // "the domain ZZ_I ... is not ported yet"): the terms one by one
        Err(e_) if not_a_polynomial(&e_) => return terms_of_sum(e, n, q),
        Err(e_) => return Err(e_),
    };
    Ok(Some(
        p.terms()?
            .into_iter()
            .filter(|(_, c)| !is_zero(c))
            .map(|(m, c)| ((i64::from(m[0]), i64::from(m[1])), c))
            .collect(),
    ))
}

/// The factors of a term free of `symbols` and the others
/// (`as_independent(*symbols, as_Add=False)`).
fn split(term: &Basic, symbols: &[&Basic]) -> PolyResult<(Basic, Basic)> {
    if is_zero(term) {
        return Ok((term.clone(), term.clone()));
    }
    let depends = |e: &Basic| {
        let free = e.free_symbols();
        symbols.iter().any(|s| free.contains(s))
    };
    let (dependent, free): (Vec<Basic>, Vec<Basic>) = factors_of(term).into_iter().partition(depends);
    Ok((mul(&free)?, mul(&dependent)?))
}

/// [`terms_in`] read off the terms of the expanded `e` (`_terms_of_sum`).
fn terms_of_sum(e: &Basic, n: &Basic, q: &Basic) -> PolyResult<Option<Terms>> {
    let mut found: Terms = Terms::new();
    for term in terms_of(&expand(e)?) {
        let (coefficient, monomial) = split(&term, &[n, q])?;
        let mut key: (i64, i64) = (0, 0);
        for (b, exponent) in as_powers_dict(&monomial)? {
            if is_one(&b) {
                continue;
            }
            let Some(k) = small(&exponent).filter(|k| *k >= 0 && (b == *n || b == *q)) else {
                return Ok(None);
            };
            if b == *n {
                key.0 += k;
            } else {
                key.1 += k;
            }
        }
        match found.iter().position(|(known, _)| *known == key) {
            Some(at) => found[at].1 = add(&[found[at].1.clone(), coefficient])?,
            None => found.push((key, coefficient)),
        }
    }
    let mut kept: Terms = Terms::new();
    for (key, value) in found {
        if !vanishes(&value)? {
            kept.push((key, value));
        }
    }
    Ok(Some(kept))
}

/// The coefficient of `n**i*Q**j`, zero when it is not there.
fn term_at(terms: &Terms, key: (i64, i64)) -> Basic {
    terms
        .iter()
        .find(|(known, _)| *known == key)
        .map_or_else(Basic::zero, |(_, v)| v.clone())
}

/// The coefficients of `e`, a polynomial in `x`, from the constant term;
/// `None` otherwise (`_coefficients`).
fn coefficients_in(e: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if is_zero(e) {
        return Ok(Some(Vec::new()));
    }
    if is_free_of(e, x) {
        return Ok(Some(vec![e.clone()]));
    }
    match Poly::new(e, std::slice::from_ref(x)) {
        Ok(p) => {
            let mut values: Vec<Basic> = p.all_coeffs()?;
            values.reverse();
            Ok(Some(values))
        }
        Err(error) if not_a_polynomial(&error) => {
            // a domain the polynomials do not have (as in terms_in): term by
            // term
            let mut found: BTreeMap<i64, Basic> = BTreeMap::new();
            for term in terms_of(&expand(e)?) {
                let (coefficient, monomial) = split(&term, &[x])?;
                let exponent: Basic = if is_one(&monomial) {
                    Basic::zero()
                } else {
                    as_powers_dict(&monomial)?
                        .into_iter()
                        .find(|(b, _)| b == x)
                        .map_or_else(Basic::zero, |(_, k)| k)
                };
                if !is_one(&monomial) && monomial != power(x, &exponent)? {
                    return Ok(None);
                }
                let Some(k) = small(&exponent).filter(|k| *k >= 0) else {
                    return Ok(None);
                };
                let known: Basic = found.remove(&k).unwrap_or_else(Basic::zero);
                found.insert(k, add(&[known, coefficient])?);
            }
            let mut values: Vec<Basic> = Vec::new();
            for (k, v) in found {
                if !vanishes(&v)? {
                    values.resize(k as usize, Basic::zero());
                    values.push(v);
                }
            }
            Ok(Some(values))
        }
        Err(error) => Err(error),
    }
}

/// The valuation in `x` of a nonzero polynomial (`_order`).
fn order_in(e: &Basic, x: &Basic) -> PolyResult<usize> {
    coefficients_in(e, x)?
        .and_then(|found| found.iter().position(|v| !is_zero(v)))
        .ok_or_else(|| value_error(format!("{} is not a nonzero polynomial in {}", e, x)))
}

/// The degree in `x` (`_degree`).
fn degree_in(e: &Basic, x: &Basic) -> PolyResult<i64> {
    match coefficients_in(e, x)? {
        Some(found) => Ok(found.len() as i64 - 1),
        None => Err(value_error(format!("{} is not a polynomial in {}", e, x))),
    }
}

/// The factorisation of an expanded polynomial, `None` when the polynomials do
/// not take it.
fn factorisation(e: &Basic) -> PolyResult<Option<(Basic, ExprFactors)>> {
    match factor_list(&expand(e)?, &[]) {
        Ok(found) => Ok(Some(found)),
        Err(error) if not_a_polynomial(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// A factor with its multiplicity (negative in a denominator).
type Factor = (Basic, i64);

/// The factor of `e` (a polynomial in `n` and `q`) free of them, and its
/// irreducible factors in them with their multiplicities: the powers of `n`
/// and `q` dividing it and its content first (so that they are found when the
/// factorisation of the rest fails, over `I` or radicals: the rest is then one
/// factor) (`_factors`).
fn factors_in(e: &Basic, ctx: &Context) -> PolyResult<(Basic, Vec<Factor>)> {
    let terms: Terms = terms_in(e, &ctx.n, &ctx.q)?.unwrap_or_default();
    let Some((_, content)) = terms.iter().max_by_key(|(key, _)| *key) else {
        return Ok((e.clone(), Vec::new()));
    };
    let low_n: i64 = terms.iter().map(|((i, _), _)| *i).min().unwrap_or(0);
    let low_q: i64 = terms.iter().map(|((_, j), _)| *j).min().unwrap_or(0);
    let mut pieces: Vec<Factor> = Vec::new();
    if low_n != 0 {
        pieces.push((ctx.n.clone(), low_n));
    }
    if low_q != 0 {
        pieces.push((ctx.q.clone(), low_q));
    }
    let parts: Vec<Basic> = terms
        .iter()
        .map(|((i, j), v)| mul(&[div(v, content)?, pow(&ctx.n, i - low_n)?, pow(&ctx.q, j - low_q)?]))
        .collect::<PolyResult<_>>()?;
    let rest: Basic = expand(&add(&parts)?)?;
    if !ctx.in_field(&rest) {
        return Ok((cancel(&mul2(content, &rest)?)?, pieces));
    }
    let (rest_numerator, rest_denominator) = numer_denom(&rest)?;
    let mut constant: Basic = cancel(&div(content, &rest_denominator)?)?;
    let Some((found_constant, found)) = factorisation(&rest_numerator)? else {
        pieces.push((rest_numerator, 1));
        return Ok((constant, pieces));
    };
    constant = mul2(&constant, &found_constant)?;
    for (f, m) in found {
        let multiplicity: i64 = small(&m).unwrap_or(1);
        if is_free_of(&f, &ctx.n) && is_free_of(&f, &ctx.q) {
            constant = mul2(&constant, &pow(&f, multiplicity)?)?;
        } else {
            pieces.push((f, multiplicity));
        }
    }
    Ok((constant, pieces))
}

/// `(h, lam)` with `f = lam*sigma**h(r)`, `lam` free of `n` and `q`, for
/// irreducible `r` and `f` other than `q`; `None` when they are in different
/// orbits (or the base is not regular) (`_orbit_shift`).
fn orbit_shift(r: &Basic, f: &Basic, ctx: &Context) -> PolyResult<Option<(i64, Basic)>> {
    if !ctx.regular {
        let quotient: Basic = cancel(&div(f, r)?)?;
        return Ok((!ctx.in_field(&quotient)).then_some((0, quotient)));
    }
    let (Some(tr), Some(tf)) = (terms_in(r, &ctx.n, &ctx.q)?, terms_in(f, &ctx.n, &ctx.q)?) else {
        return Ok(None);
    };
    let degree = |t: &Terms| t.iter().map(|((i, _), _)| *i).max();
    let (Some(e), Some(degree_f)) = (degree(&tr), degree(&tf)) else {
        return Ok(None);
    };
    if e != degree_f {
        return Ok(None);
    }
    let top = |t: &Terms| -> BTreeMap<i64, Basic> {
        t.iter()
            .filter(|((i, _), _)| *i == e)
            .map(|((_, j), v)| (*j, v.clone()))
            .collect()
    };
    let (top_r, top_f) = (top(&tr), top(&tf));
    if !top_r.keys().eq(top_f.keys()) {
        return Ok(None);
    }
    let (j2, j1): (i64, i64) = (
        *top_r.keys().next().expect("a term"),
        *top_r.keys().next_back().expect("a term"),
    );
    let h: i64 = if top_r.len() >= 2 {
        let quotient: Basic = div(&mul2(&top_f[&j1], &top_r[&j2])?, &mul2(&top_f[&j2], &top_r[&j1])?)?;
        match q_log(&cancel(&quotient)?, &ctx.c)? {
            Some(m) if m % (j1 - j2) == 0 => m / (j1 - j2),
            _ => return Ok(None),
        }
    } else {
        if e == 0 {
            return Ok(None);
        }
        let shift_f: Basic = div(&term_at(&tf, (e - 1, j1)), &top_f[&j1])?;
        let shift_r: Basic = div(&term_at(&tr, (e - 1, j1)), &top_r[&j1])?;
        match small(&cancel(&div(&sub(&shift_f, &shift_r)?, &int(e))?)?) {
            Some(h) => h,
            None => return Ok(None),
        }
    };
    let quotient: Basic = cancel(&div(f, &ctx.sigma(r, h)?)?)?;
    Ok((!ctx.in_field(&quotient) && !is_zero(&quotient)).then_some((h, quotient)))
}

/// The integers `m >= 0` with `e(m, c**m) = 0` for every value of the
/// parameters, `e` a polynomial in `n` and `q`: the integer roots of its
/// factors in `n` alone, the q-logarithms of the roots in `K` of its factors in
/// `q` alone, and for a factor in both, the indices up to the bound beyond
/// which its terms in different powers of `q` have no power of `c` in common
/// when `c` is a symbol (up to `limit` otherwise). For a base which is not
/// regular, the indices below `limit` (`_integer_zeros`).
fn integer_zeros(e: &Basic, ctx: &Context, limit: i64) -> PolyResult<Vec<i64>> {
    if !ctx.in_field(e) {
        return Ok(Vec::new());
    }
    let mut zeros: BTreeSet<i64> = BTreeSet::new();
    let mut search = |f: &Basic, top: i64| -> PolyResult<()> {
        for m in 0..top {
            if vanishes_generically(&ctx.at_index(f, &int(m))?)? {
                zeros.insert(m);
            }
        }
        Ok(())
    };
    if !ctx.regular {
        search(e, limit)?;
        return Ok(zeros.into_iter().collect());
    }
    let mut single: Vec<i64> = Vec::new();
    for (f, _) in factors_in(e, ctx)?.1 {
        if f == ctx.q {
            continue;
        }
        let (in_n, in_q) = (!is_free_of(&f, &ctx.n), !is_free_of(&f, &ctx.q));
        if in_n && in_q {
            let bound: Option<i64> = mixed_bound(&f, ctx)?;
            search(&f, bound.map_or(limit, |b| b + 1))?;
            continue;
        }
        let x: &Basic = if in_n { &ctx.n } else { &ctx.q };
        let Some([c0, c1]) = linear_coefficients(&f, x)? else {
            continue;
        };
        let root: Basic = cancel(&neg(&div(&c0, &c1)?)?)?;
        let index: Option<i64> = if in_n { small(&root) } else { q_log(&root, &ctx.c)? };
        single.extend(index.filter(|m| *m >= 0));
    }
    zeros.extend(single);
    Ok(zeros.into_iter().collect())
}

/// The coefficients `[c0, c1]` of a linear polynomial in `x`, `None` for
/// another one.
fn linear_coefficients(f: &Basic, x: &Basic) -> PolyResult<Option<[Basic; 2]>> {
    Ok(coefficients_in(f, x)?.and_then(|cs| <[Basic; 2]>::try_from(cs).ok()))
}

/// For a factor in both `n` and `q` and a symbol `c`: the index beyond which
/// the terms of `f(m, c**m)` in different powers of `q` have no power of `c` in
/// common, so that `f(m, c**m) = 0` would make each vanish, a common root of
/// the coefficients of the powers of `q`, which an irreducible `f` does not
/// have (`_mixed_bound`).
fn mixed_bound(f: &Basic, ctx: &Context) -> PolyResult<Option<i64>> {
    if !ctx.c.is_symbol() {
        return Ok(None);
    }
    let Some(by_power) = coefficients_in(f, &ctx.q)? else {
        return Ok(None);
    };
    let mut spans: Vec<(i64, i64, i64)> = Vec::new();
    for (j, g) in by_power.iter().enumerate() {
        if is_zero(g) {
            continue;
        }
        let Some(in_c) = coefficients_in(&expand(g)?, &ctx.c)? else {
            return Ok(None);
        };
        let nonzero: Vec<i64> = (0..in_c.len())
            .filter(|i| !is_zero(&in_c[*i]))
            .map(|i| i as i64)
            .collect();
        let (Some(low), Some(high)) = (nonzero.first(), nonzero.last()) else {
            return Err(value_error("a coefficient without terms".to_string()));
        };
        spans.push((j as i64, *low, *high));
    }
    let mut bound: i64 = 0;
    for (j, _, hi) in &spans {
        for (k, lo, _) in spans.iter().filter(|(k, _, _)| k > j) {
            bound = bound.max((hi - lo).div_euclid(k - j) + 1);
        }
    }
    Ok(Some(bound))
}

// ---------------------------------------------------------------------------
// products of a ratio

/// The factors of a ratio in one orbit: `(h, lam, e)` for each factor
/// `lam*sigma**h(representative)` with its exponent `e` (`_Orbit`).
struct Orbit {
    representative: Basic,
    members: Vec<(i64, Basic, i64)>,
}

/// `prod_{j=start}^{n-1} ratio(j, c**j)` (`ratio` rational in `n` and `q`): the
/// factors of an orbit written with one of them and the quotients of the others
/// telescoped, a linear factor in `n` alone as a `RisingFactorial`, a linear
/// one in `q` alone as a `QPochhammer`, another as a `Product`, the powers of
/// `q` as `c**(k*n*(n - 1)/2)`. The ratio must have no pole and no zero at the
/// integers from `start` on (for every value of the parameters) (`_product`).
fn product_of_ratio(ratio: &Basic, ctx: &Context, start: i64) -> R {
    let c: &Basic = &ctx.c;
    let (numerator, denominator) = numer_denom(ratio)?;
    let (top, top_factors) = factors_in(&numerator, ctx)?;
    let (bottom, bottom_factors) = factors_in(&denominator, ctx)?;
    let mut constant: Basic = cancel(&div(&top, &bottom)?)?;
    let mut q_power: i64 = 0;
    let mut orbits: Vec<Orbit> = Vec::new();
    let signed = top_factors
        .into_iter()
        .chain(bottom_factors.into_iter().map(|(f, m)| (f, -m)));
    for (f, e) in signed {
        if f == ctx.q {
            q_power += e;
            continue;
        }
        let mut placed: bool = false;
        for orbit in &mut orbits {
            if let Some((h, lam)) = orbit_shift(&orbit.representative, &f, ctx)? {
                orbit.members.push((h, lam, e));
                placed = true;
                break;
            }
        }
        if !placed {
            orbits.push(Orbit {
                representative: f,
                members: vec![(0, Basic::one(), e)],
            });
        }
    }
    let length: Basic = ctx.shifted_index(-start)?;
    let mut factors: Vec<Basic> = Vec::new();
    if q_power != 0 {
        let twice: Basic = mul(&[int(q_power), length.clone(), ctx.shifted_index(start - 1)?])?;
        factors.push(power(c, &div(&twice, &int(2))?)?);
    }
    for orbit in &orbits {
        let r: &Basic = &orbit.representative;
        // the product of the representative at the indices given
        let along = |points: Vec<Basic>| -> R {
            let values: Vec<Basic> = points.iter().map(|k| ctx.at_index(r, k)).collect::<PolyResult<_>>()?;
            mul(&values)
        };
        let from_n = |h: i64, count: i64| -> R {
            along(
                (0..count)
                    .map(|i| ctx.shifted_index(h + i))
                    .collect::<PolyResult<_>>()?,
            )
        };
        let from_start = |h: i64, count: i64| -> R { along((0..count).map(|i| int(start + h + i)).collect()) };
        let mut total: i64 = 0;
        for (h, lam, e) in &orbit.members {
            total += e;
            constant = mul2(&constant, &pow(lam, *e)?)?;
            if *h > 0 {
                factors.push(pow(&div(&from_n(0, *h)?, &from_start(0, *h)?)?, *e)?);
            } else if *h < 0 {
                factors.push(pow(&div(&from_start(*h, -h)?, &from_n(*h, -h)?)?, *e)?);
            }
        }
        if total != 0 {
            let (base, written) = basic_product(r, ctx, start)?;
            constant = mul2(&constant, &pow(&base, total)?)?;
            factors.push(pow(&written, total)?);
        }
    }
    let constant: Basic = cancel(&constant)?;
    if constant.is_pow() && is_integer_class(&constant.args()[1]) {
        // c**(30*n), not (c**30)**n
        factors.insert(0, power(&constant.args()[0], &mul2(&constant.args()[1], &length)?)?);
    } else if !is_one(&constant) {
        factors.insert(0, power(&constant, &length)?);
    }
    mul(&factors)
}

/// `(b, p)` with `prod_{j=start}^{n-1} r(j, c**j) = b**(n - start)*p` for an
/// irreducible `r` (`_basic_product`).
fn basic_product(r: &Basic, ctx: &Context, start: i64) -> PolyResult<(Basic, Basic)> {
    let (n, q, c): (&Basic, &Basic, &Basic) = (&ctx.n, &ctx.q, &ctx.c);
    let length: Basic = ctx.shifted_index(-start)?;
    let (in_n, in_q) = (!is_free_of(r, n), !is_free_of(r, q));
    if in_n && !in_q {
        if let Some([c0, c1]) = linear_coefficients(r, n)? {
            let first: Basic = cancel(&add(&[int(start), div(&c0, &c1)?])?)?;
            let rising: Basic = Basic::new(Head::Function(Function::RisingFactorial), vec![first, length]);
            return Ok((c1, rising));
        }
    }
    if in_q && !in_n {
        if let Some([c0, c1]) = linear_coefficients(r, q)? {
            let first: Basic = cancel(&div(&neg(&mul2(&c1, &pow(c, start)?)?)?, &c0)?)?;
            return Ok((c0, crate::concrete::qhyper::qpochhammer_node(&first, c, &length)));
        }
    }
    let k: Basic = ctx.index()?;
    let limits: [(Basic, Basic, Basic); 1] = [(k.clone(), int(start), ctx.shifted_index(-1)?)];
    let node: Basic = crate::concrete::expr_with_limits::node(Head::Product, &ctx.at_index(r, &k)?, &limits)?;
    Ok((Basic::one(), node))
}

// ---------------------------------------------------------------------------
// operators

/// The least common multiple of the denominators of the (cancelled) `exprs`.
fn common_denominator(exprs: &[Basic]) -> R {
    let mut common: Basic = Basic::one();
    for e in exprs {
        let den: Basic = as_numer_denom(e)?.1;
        common = cancel(&div(&mul2(&common, &den)?, &gcd(&common, &den)?)?)?;
    }
    Ok(common)
}

/// The rational functions of `n` and `q` times their common denominator:
/// polynomials; `None` when one is not rational in them (`_cleared`).
fn cleared(exprs: &[Basic], ctx: &Context) -> PolyResult<Option<Vec<Basic>>> {
    let cancelled: Vec<Basic> = exprs.iter().map(cancel).collect::<PolyResult<_>>()?;
    let common: Basic = common_denominator(&cancelled)?;
    let polys: Vec<Basic> = cancelled
        .iter()
        .map(|e| cancel(&mul2(e, &common)?))
        .collect::<PolyResult<_>>()?;
    for p in &polys {
        if terms_in(p, &ctx.n, &ctx.q)?.is_none() {
            return Ok(None);
        }
    }
    Ok(Some(polys))
}

/// The index after the integer zeros of the numerators and the denominators of
/// the `exprs` (`_start_after`).
fn start_after(exprs: &[Basic], ctx: &Context) -> PolyResult<i64> {
    let mut start: i64 = 0;
    for e in exprs {
        let (num, den) = numer_denom(e)?;
        for part in [num, den] {
            if let Some(last) = integer_zeros(&part, ctx, MAX_HEAD)?.last() {
                start = start.max(last + 1);
            }
        }
    }
    Ok(start)
}

// ---------------------------------------------------------------------------
// rational solutions

/// Abramov's universal denominator over `K[n, q]` (the module documentation,
/// step 1) as its blocks `(g, h)`: it is the product of `sigma**(-i)(g)` over
/// the blocks and `i = 0, ..., h` (`_universal_denominator`).
fn universal_denominator(a: &[Basic], ctx: &Context) -> PolyResult<Vec<(Basic, i64)>> {
    let d: usize = a.len() - 1;
    let mut big_a: Basic = without_q(&ctx.sigma(&a[d], -(d as i64))?, ctx)?;
    let mut big_b: Basic = without_q(&a[0], ctx)?;
    let (_, factors_a) = factors_in(&big_a, ctx)?;
    let (_, factors_b) = factors_in(&big_b, ctx)?;
    let mut dispersions: BTreeSet<i64> = BTreeSet::new();
    for (f, _) in factors_a.iter().filter(|(f, _)| *f != ctx.q) {
        for (g, _) in factors_b.iter().filter(|(g, _)| *g != ctx.q) {
            if let Some((h, _)) = orbit_shift(g, f, ctx)?.filter(|(h, _)| *h >= 0) {
                dispersions.insert(h);
            }
        }
    }
    let mut blocks: Vec<(Basic, i64)> = Vec::new();
    for h in dispersions.into_iter().rev() {
        let g: Basic = gcd(&big_a, &ctx.sigma(&big_b, h)?)?;
        if !ctx.in_field(&g) {
            continue;
        }
        big_a = cancel(&div(&big_a, &g)?)?;
        big_b = cancel(&div(&big_b, &ctx.sigma(&g, -h)?)?)?;
        blocks.push((g, h));
    }
    Ok(blocks)
}

/// `e` divided by the largest power of `q` dividing it (`_without_q`).
fn without_q(e: &Basic, ctx: &Context) -> R {
    let terms: Terms = terms_in(e, &ctx.n, &ctx.q)?.unwrap_or_default();
    match terms.iter().map(|((_, j), _)| *j).min() {
        Some(low) if low != 0 => cancel(&div(e, &pow(&ctx.q, low)?)?),
        _ => Ok(e.clone()),
    }
}

/// The integers `mu` with `c**mu` a root of `sum_i polys[i]*X**i` (a root in
/// `K`: from its linear factors) (`_indicial_exponents`).
fn indicial_exponents(polys: &[Basic], ctx: &Context) -> PolyResult<Vec<i64>> {
    let x: Basic = dummy("X");
    let poly: Basic = polynomial_in(polys, &x)?;
    if is_zero(&poly) {
        return Ok(Vec::new());
    }
    let Some((_, found)) = factorisation(&poly)? else {
        return Ok(Vec::new());
    };
    let mut exponents: BTreeSet<i64> = BTreeSet::new();
    for (f, _) in &found {
        if let Some([c0, c1]) = linear_coefficients(f, &x)?.filter(|cs| !is_zero(&cs[0])) {
            exponents.extend(q_log(&cancel(&neg(&div(&c0, &c1)?)?)?, &ctx.c)?);
        }
    }
    Ok(exponents.into_iter().collect())
}

/// `sum_i coefficients[i]*x**i`.
fn polynomial_in(coefficients: &[Basic], x: &Basic) -> R {
    let parts: Vec<Basic> = coefficients
        .iter()
        .enumerate()
        .map(|(i, p)| mul2(p, &pow(x, i as i64)?))
        .collect::<PolyResult<_>>()?;
    add(&parts)
}

/// The lowest (highest) power `v` of `q` in the `b_i` and the leading
/// coefficients in `n` of the coefficients of `q**v` of those of the highest
/// degree in `n` (zero for the others) (`_extreme_part`).
fn extreme_part(b: &[Basic], ctx: &Context, lowest: bool) -> PolyResult<(i64, Vec<Basic>)> {
    let terms: Vec<Terms> = b
        .iter()
        .map(|p| Ok(terms_in(p, &ctx.n, &ctx.q)?.unwrap_or_default()))
        .collect::<PolyResult<_>>()?;
    let powers = terms.iter().flatten().map(|((_, j), _)| *j);
    let v: i64 = if lowest { powers.min() } else { powers.max() }
        .ok_or_else(|| value_error("the equation has no nonzero coefficient".to_string()))?;
    let degrees: Vec<i64> = terms
        .iter()
        .map(|t| {
            t.iter()
                .filter(|((_, j), _)| *j == v)
                .map(|((i, _), _)| *i)
                .max()
                .unwrap_or(-1)
        })
        .collect();
    let top: i64 = degrees.iter().copied().max().unwrap_or(-1);
    let leading: Vec<Basic> = terms
        .iter()
        .zip(&degrees)
        .map(|(t, degree)| {
            if *degree == top {
                term_at(t, (top, v))
            } else {
                Basic::zero()
            }
        })
        .collect();
    Ok((v, leading))
}

/// The rows of a sparse linear system by key, in the order in which the keys
/// are met.
struct Rows<K: PartialEq + Copy> {
    keys: Vec<K>,
    entries: Vec<BTreeMap<usize, Basic>>,
}

impl<K: PartialEq + Copy> Rows<K> {
    fn new() -> Rows<K> {
        Rows {
            keys: Vec::new(),
            entries: Vec::new(),
        }
    }

    fn row(&mut self, key: K) -> &mut BTreeMap<usize, Basic> {
        let at: usize = match self.keys.iter().position(|k| *k == key) {
            Some(at) => at,
            None => {
                self.keys.push(key);
                self.entries.push(BTreeMap::new());
                self.keys.len() - 1
            }
        };
        &mut self.entries[at]
    }

    fn dense(&self, columns: usize) -> Vec<Vec<Basic>> {
        self.entries
            .iter()
            .map(|row| {
                (0..columns)
                    .map(|j| row.get(&j).cloned().unwrap_or_else(Basic::zero))
                    .collect()
            })
            .collect()
    }
}

/// The dimension of the solutions of `sum_i m[i](q)*P(c**i*q) = 0` among the
/// Laurent polynomials with powers of `q` in `[lo, hi]` (`_laurent_kernel`).
fn laurent_kernel(m: &[Basic], lo: i64, hi: i64, ctx: &Context) -> PolyResult<usize> {
    if hi < lo {
        return Ok(0);
    }
    let mut rows: Rows<i64> = Rows::new();
    for (column, mu) in (lo..=hi).enumerate() {
        let image: Basic = expand(&polynomial_in(m, &pow(&ctx.c, mu)?)?)?;
        for (j, v) in coefficients_in(&image, &ctx.q)?
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            if !is_zero(&v) {
                // the image of q**mu is image*q**mu
                rows.row(j as i64 + mu).insert(column, v);
            }
        }
    }
    let width: usize = (hi - lo + 1) as usize;
    let matrix: Vec<Vec<Basic>> = rows.dense(width);
    if matrix.is_empty() {
        return Ok(width);
    }
    Ok(width - q_row_reduce(&matrix)?.1.len())
}

/// The solutions rational in `n` and `q` of an equation, written in them.
struct RationalSolutions {
    /// `None` when a right-hand side is given and there is none
    particular: Option<Basic>,
    basis: Vec<Basic>,
    /// the index from which they satisfy the equation
    start: i64,
    /// whether the degree bound in `n` is proven (module documentation, step
    /// 3)
    #[allow(dead_code)]
    proven: bool,
}

/// The solutions of `sum a[i]*y(n + i) = f` (`a` polynomials in `n` and `q`,
/// `f` rational in them or `None` for the homogeneous equation) rational in `n`
/// and `q`. `None` when the base is not regular (`_rational_solutions`).
fn rational_solutions(a: &[Basic], f: Option<&Basic>, ctx: &Context) -> PolyResult<Option<RationalSolutions>> {
    if !ctx.regular {
        return Ok(None);
    }
    let (n, q, c): (&Basic, &Basic, &Basic) = (&ctx.n, &ctx.q, &ctx.c);
    let d: i64 = a.len() as i64 - 1;
    let blocks: Vec<(Basic, i64)> = universal_denominator(a, ctx)?;
    // U = prod sigma**(-i)(g), i = 0..h, over the blocks; sigma**j(U) for j =
    // 0..d divides W = prod sigma**(-i)(g), i = -d..h, and W/sigma**j(U) is
    // the product over i = -d..-j-1 and h-j+1..h
    let mut u_factors: Vec<Basic> = Vec::new();
    let mut w_factors: Vec<Basic> = Vec::new();
    for (g, h) in &blocks {
        for i in -d..=*h {
            let factor: Basic = ctx.sigma(g, -i)?;
            if i >= 0 {
                u_factors.push(factor.clone());
            }
            w_factors.push(factor);
        }
    }
    let w: Basic = mul(&w_factors)?;
    let mut b: Vec<Basic> = Vec::new();
    for (j, a_j) in a.iter().enumerate() {
        let j: i64 = j as i64;
        let mut factors: Vec<Basic> = Vec::new();
        for (g, h) in &blocks {
            for i in (-d..-j).chain(h - j + 1..=*h) {
                factors.push(ctx.sigma(g, -i)?);
            }
        }
        b.push(expand(&mul2(a_j, &mul(&factors)?)?)?);
    }
    let f: Option<&Basic> = f.filter(|f| !is_zero(f));
    // the right-hand side F = top/(q**t*g): the equation multiplied by g when
    // g depends on n or q, F written as a Laurent polynomial in q
    let right: Basic = match f {
        None => Basic::zero(),
        Some(f) => cancel(&mul2(f, &w)?)?,
    };
    let (mut top, bottom) = as_numer_denom(&right)?;
    let q_low: i64 = if is_free_of(&bottom, q) {
        0
    } else {
        order_in(&bottom, q)? as i64
    };
    let rest: Basic = cancel(&div(&bottom, &pow(q, q_low)?)?)?;
    let mut multiplier: Basic = Basic::one();
    if ctx.in_field(&rest) {
        b = b.iter().map(|p| cancel(&mul2(p, &rest)?)).collect::<PolyResult<_>>()?;
        multiplier = rest;
    } else {
        top = cancel(&div(&top, &rest)?)?;
    }
    let Some(f_terms) = terms_in(&top, n, q)? else {
        return Ok(None);
    };
    let nothing = |proven: bool| RationalSolutions {
        particular: if f.is_some() { None } else { Some(Basic::zero()) },
        basis: Vec::new(),
        start: 0,
        proven,
    };
    // the powers of q
    let (v0, low_lead) = extreme_part(&b, ctx, true)?;
    let (v1, high_lead) = extreme_part(&b, ctx, false)?;
    let mut lows: Vec<i64> = indicial_exponents(&low_lead, ctx)?;
    let mut highs: Vec<i64> = indicial_exponents(&high_lead, ctx)?;
    let f_powers: Vec<i64> = f_terms.iter().map(|((_, j), _)| *j).collect();
    lows.extend(f_powers.iter().min().map(|j| j - q_low - v0));
    highs.extend(f_powers.iter().max().map(|j| j - q_low - v1));
    let (Some(lo), Some(hi)) = (lows.iter().min().copied(), highs.iter().max().copied()) else {
        return Ok(Some(nothing(true)));
    };
    // the degree in n
    let mut degrees_n: Vec<i64> = Vec::new();
    for p in &b {
        let terms: Terms = terms_in(p, n, q)?.unwrap_or_default();
        degrees_n.push(terms.iter().map(|((i, _), _)| *i).max().unwrap_or(-1));
    }
    let degree: i64 = degrees_n.iter().copied().max().unwrap_or(-1);
    let m_part: Vec<Basic> = if degree > 0 {
        b.iter()
            .zip(&degrees_n)
            .map(|(p, degree_p)| {
                if *degree_p == degree {
                    Ok(Poly::new(p, std::slice::from_ref(n))?.all_coeffs()?.swap_remove(0))
                } else {
                    Ok(Basic::zero())
                }
            })
            .collect::<PolyResult<_>>()?
    } else {
        b.clone()
    };
    let rhs_degree: i64 = f_terms.iter().map(|((i, _), _)| *i).max().unwrap_or(-1);
    let (e_max, proven): (i64, bool) = if laurent_kernel(&m_part, lo, hi, ctx)? == 0 {
        (rhs_degree - degree, true)
    } else {
        ((rhs_degree - degree).max(0) + d, degree == 0)
    };
    if hi < lo || e_max < 0 {
        return Ok(Some(nothing(proven)));
    }
    let monomials: Vec<(i64, i64)> = (0..=e_max).flat_map(|e| (lo..=hi).map(move |mu| (e, mu))).collect();
    let columns: usize = monomials.len();
    let mut rows: Rows<(i64, i64)> = Rows::new();
    for (column, (e, mu)) in monomials.iter().enumerate() {
        let mut parts: Vec<Basic> = Vec::new();
        for (i, p) in b.iter().enumerate() {
            let i: i64 = i as i64;
            parts.push(mul(&[p.clone(), pow(&ctx.shifted_index(i)?, *e)?, pow(c, i * mu)?])?);
        }
        let image: Basic = expand(&mul2(&add(&parts)?, &pow(q, mu - lo)?)?)?;
        for (key, v) in terms_in(&image, n, q)?.unwrap_or_default() {
            rows.row(key).insert(column, v);
        }
    }
    for ((i, j), v) in f_terms {
        let key: (i64, i64) = (i, j - q_low - lo);
        if key.1 < 0 {
            return Ok(None);
        }
        rows.row(key).insert(columns, v);
    }
    let matrix: Vec<Vec<Basic>> = rows.dense(columns + 1);
    let (reduced, pivots) = if matrix.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        q_row_reduce(&matrix)?
    };
    // the factors of U and W have their last integer zero (at most) in
    // sigma**(-h)(g): the zeros of g moved up by h
    let mut start: i64 = start_after(&[multiplier], ctx)?;
    for (g, h) in &blocks {
        start = start.max(start_after(&[ctx.sigma(g, -h)?], ctx)?);
    }
    let written = |vector: &[(usize, Basic)], monic: bool| -> R {
        let parts: Vec<Basic> = vector
            .iter()
            .map(|(i, v)| mul(&[v.clone(), pow(n, monomials[*i].0)?, pow(q, monomials[*i].1)?]))
            .collect::<PolyResult<_>>()?;
        let mut p: Basic = expand(&add(&parts)?)?;
        if monic {
            // the basis elements with the leading coefficient 1 (2**n + 1, not
            // (2**n + 1)/2)
            let terms: Terms = terms_in(&p, n, q)?.unwrap_or_default();
            if let Some((_, lead)) = terms.iter().max_by_key(|(key, _)| *key) {
                p = expand(&div(&p, lead)?)?;
            }
        }
        over(&p, &u_factors)
    };
    let mut particular: Option<Basic> = None;
    if !pivots.contains(&columns) {
        let vector: Vec<(usize, Basic)> = pivots
            .iter()
            .enumerate()
            .map(|(at, column)| (*column, reduced[at][columns].clone()))
            .collect();
        particular = Some(written(&vector, false)?);
    }
    let mut basis: Vec<Basic> = Vec::new();
    for col in (0..columns).filter(|col| !pivots.contains(col)) {
        let mut vector: Vec<(usize, Basic)> = vec![(col, Basic::one())];
        for (at, column) in pivots.iter().enumerate().filter(|(_, column)| **column != columns) {
            vector.push((*column, neg(&reduced[at][col])?));
        }
        basis.push(written(&vector, true)?);
    }
    Ok(Some(RationalSolutions {
        particular,
        basis,
        start,
        proven,
    }))
}

/// `p` over the product of the `factors`, those which divide `p` cancelled:
/// the denominator stays a product (`_over`).
fn over(p: &Basic, factors: &[Basic]) -> R {
    let mut numerator: Basic = p.clone();
    let mut kept: Vec<Basic> = Vec::new();
    for g in factors {
        let quotient: Basic = cancel(&div(&numerator, g)?)?;
        let free: BTreeSet<Basic> = g.free_symbols();
        let remains: bool = free.iter().any(|s| quotient.has(s))
            && as_numer_denom(&quotient)?
                .1
                .free_symbols()
                .iter()
                .any(|s| free.contains(s));
        if remains {
            kept.push(g.clone());
        } else {
            numerator = quotient;
        }
    }
    div(&numerator, &mul(&kept)?)
}

/// Whether the numerator and the denominator of `e` are polynomials in `n` and
/// `q`.
fn is_rational_in_field(e: &Basic, n: &Basic, q: &Basic) -> PolyResult<bool> {
    let (numerator, denominator) = as_numer_denom(e)?;
    Ok(terms_in(&numerator, n, q)?.is_some() && terms_in(&denominator, n, q)?.is_some())
}

/// The solutions of `sum coefficients[i]*y(n + i) = rhs` which are rational
/// functions of `n` and `c**n`, the coefficients rational in `n` and in the
/// powers `c**(j*n + k)` of one base `c` (no root of unity), the right-hand
/// side too: `(particular, basis)`, a particular solution (`None` when there is
/// none) and a basis of the rational solutions of the homogeneous equation;
/// `None` when the equation is not of this form. Complete in the pure case
/// (coefficients free of `n`) and in the mixed case when the degree bound in
/// `n` is proven (see the module documentation); the solutions satisfy the
/// equation from the index after the integer zeros of their denominators on
/// (`rsolve_q_rational`): `(0, [1/(c**n + n)])` for `(n + 1 + c**(n+1))*y(n+1)
/// = (n + c**n)*y(n)`.
#[allow(clippy::type_complexity)]
pub fn rsolve_q_rational(
    coefficients: &[Basic],
    n: &Basic,
    rhs: &Basic,
) -> PolyResult<Option<(Option<Basic>, Vec<Basic>)>> {
    let mut exprs: Vec<Basic> = coefficients.to_vec();
    exprs.push(rhs.clone());
    let Some((base, q, mut written)) = written_in_q(&exprs, n)? else {
        return Ok(None);
    };
    let ctx: Context = Context::new(n, q, base, &BTreeSet::new());
    let right: Basic = written.pop().unwrap_or_else(Basic::zero);
    let Some(polys) = cleared(&written, &ctx)? else {
        return Ok(None);
    };
    if !ctx.regular || polys.len() < 2 || is_zero(&polys[0]) || polys.last().is_some_and(is_zero) {
        return Ok(None);
    }
    let f: Basic = cancel(&div(&mul2(&right, &polys[0])?, &written[0])?)?;
    if !is_rational_in_field(&f, n, &ctx.q)? {
        return Ok(None);
    }
    let Some(solved) = rational_solutions(&polys, Some(&f), &ctx)? else {
        return Ok(None);
    };
    let particular: Option<Basic> = solved.particular.map(|p| ctx.in_n(&p)).transpose()?;
    let basis: Vec<Basic> = solved.basis.iter().map(|b| ctx.in_n(b)).collect::<PolyResult<_>>()?;
    Ok(Some((particular, basis)))
}

/// `(particular, basis)`: a solution of the recurrence and a basis of the
/// solutions of its homogeneous part, polynomials in `n` with coefficients
/// rational in `Q` (module documentation), written with `c**n`; `None` when
/// the equation has no such particular solution (`q_polynomial_solutions`):
/// `(c**n*n/c, [c**n])` for `y(n + 1) = c*y(n) + c**n`, `None` for `y(n + 1) =
/// c**n*y(n) + 1`.
pub fn q_polynomial_solutions(form: &QForm, n: &Basic) -> PolyResult<Option<(Basic, Vec<Basic>)>> {
    let ctx: Context = Context::new(n, form.q.clone(), form.base.clone(), &BTreeSet::new());
    if !ctx.regular {
        return Ok(None);
    }
    let Some(mut polys) = cleared(&form.coefficients, &ctx)? else {
        return Ok(None);
    };
    let Some(at) = form.coefficients.iter().position(|p| !is_zero(p)) else {
        return Ok(None);
    };
    let common: Basic = cancel(&div(&polys[at], &form.coefficients[at])?)?;
    while polys.last().is_some_and(is_zero) {
        polys.pop();
    }
    if polys.len() < 2 || is_zero(&polys[0]) {
        return Ok(None);
    }
    let f: Basic = cancel(&mul2(&form.rhs, &common)?)?;
    let Some(solved) = rational_solutions(&polys, Some(&f), &ctx)? else {
        return Ok(None);
    };
    let Some(particular) = solved.particular else {
        return Ok(None);
    };
    let back: HashMap<Basic, Basic> = HashMap::from([(form.q.clone(), power(&form.base, n)?)]);
    let basis: Vec<Basic> = solved.basis.iter().map(|b| b.xreplace(&back)).collect();
    Ok(Some((particular.xreplace(&back), basis)))
}

// ---------------------------------------------------------------------------
// q-hypergeometric solutions (qHyper)

/// The irreducible factors of `e` (a polynomial in `q` over `K`) other than
/// `q`, monic in `q`, with their multiplicities (`_monic_factors`).
fn monic_factors(e: &Basic, ctx: &Context) -> PolyResult<Vec<Factor>> {
    let mut found: Vec<Factor> = Vec::new();
    for (f, m) in factors_in(e, ctx)?.1 {
        if f == ctx.q {
            continue;
        }
        if let Some(lead) = coefficients_in(&f, &ctx.q)?.and_then(|cs| cs.last().cloned()) {
            found.push((cancel(&div(&f, &lead)?)?, m));
        }
    }
    Ok(found)
}

/// The nonzero roots of a polynomial in `X` over `K` with the degree of their
/// minimal polynomial over `K` (those found in radicals) (`_roots_of`).
fn roots_of(poly: &Basic, x: &Basic) -> PolyResult<Vec<(Basic, usize)>> {
    let Some((_, found)) = factorisation(poly)? else {
        return Ok(Vec::new());
    };
    let mut result: Vec<(Basic, usize)> = Vec::new();
    for (f, _) in found {
        let Some(cs) = coefficients_in(&f, x)?.filter(|cs| cs.len() >= 2) else {
            continue;
        };
        if cs.len() == 2 {
            if !is_zero(&cs[0]) {
                result.push((cancel(&neg(&div(&cs[0], &cs[1])?)?)?, 1));
            }
            continue;
        }
        match crate::polys::polyroots::roots(&f, std::slice::from_ref(x), true, true, None) {
            Ok(listed) => result.extend(
                listed
                    .keys()
                    .filter(|root| !is_zero(root))
                    .map(|root| (root.clone(), cs.len() - 1)),
            ),
            Err(e) if not_a_polynomial(&e) || genuine_not_implemented(&e) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(result)
}

/// A first order right factor: the ratio `y(n + 1)/y(n)` (rational in `n` and
/// `q`) and the index from which the solution is a product of it
/// (`_HyperTerm`).
#[derive(Clone)]
struct HyperTerm {
    ratio: Basic,
    start: i64,
}

impl HyperTerm {
    /// The term as a product.
    fn product(&self, ctx: &Context) -> PolyResult<Solution> {
        Ok((product_of_ratio(&self.ratio, ctx, self.start)?, self.start))
    }
}

/// The products of the powers of the `factors` up to their multiplicities, in
/// the order of the exponents (the last one runs first), at most `limit` of
/// them.
fn divisors(factors: &[Factor], limit: usize) -> PolyResult<Vec<Basic>> {
    let mut exponents: Vec<i64> = vec![0; factors.len()];
    let mut found: Vec<Basic> = Vec::new();
    loop {
        let powers: Vec<Basic> = factors
            .iter()
            .zip(&exponents)
            .map(|((f, _), e)| pow(f, *e))
            .collect::<PolyResult<_>>()?;
        found.push(mul(&powers)?);
        if found.len() >= limit {
            return Ok(found);
        }
        let Some(at) = (0..factors.len()).rev().find(|i| exponents[*i] < factors[*i].1) else {
            return Ok(found);
        };
        exponents[at] += 1;
        for e in &mut exponents[at + 1..] {
            *e = 0;
        }
    }
}

/// The q-hypergeometric solutions of `sum a[i](q)*y(n + i) = 0` (qHyper,
/// module documentation): a basis of their span (`_q_hyper`).
fn q_hyper(a: &[Basic], ctx: &Context) -> PolyResult<Vec<HyperTerm>> {
    let (q, c): (&Basic, &Basic) = (&ctx.q, &ctx.c);
    let d: i64 = a.len() as i64 - 1;
    let last: &Basic = &a[a.len() - 1];
    let (v0, vd): (i64, i64) = (order_in(&a[0], q)? as i64, order_in(last, q)? as i64);
    let trailing: Basic = cancel(&div(&a[0], &pow(q, v0)?)?)?;
    let leading: Basic = cancel(&ctx.sigma(&cancel(&div(last, &pow(q, vd)?)?)?, 1 - d)?)?;
    // (more divisors than pairs are never tried)
    let limit: usize = MAX_PAIRS as usize + 1;
    let choices_0: Vec<Basic> = divisors(&monic_factors(&trailing, ctx)?, limit)?;
    let choices_d: Vec<Basic> = divisors(&monic_factors(&leading, ctx)?, limit)?;
    let mut candidates: Vec<HyperTerm> = Vec::new();
    let mut tried: u64 = 0;
    'pairs: for k in -vd..=v0 {
        for big_a in &choices_0 {
            for big_b in &choices_d {
                tried += 1;
                if tried > MAX_PAIRS {
                    break 'pairs;
                }
                if !is_one(big_a) && !is_one(big_b) && gcd(big_a, big_b)?.has(q) {
                    continue;
                }
                let low: i64 = (k * d).min(0);
                let mut p: Vec<Basic> = Vec::new();
                for (i, a_i) in a.iter().enumerate() {
                    let i: i64 = i as i64;
                    let mut factors: Vec<Basic> = vec![pow(c, k * i * (i - 1) / 2)?, pow(q, k * i - low)?, a_i.clone()];
                    for j in 0..d {
                        factors.push(ctx.sigma(if j < i { big_a } else { big_b }, j)?);
                    }
                    p.push(expand(&mul(&factors)?)?);
                }
                candidates.extend(q_hyper_pair(&p, big_a, big_b, k, ctx)?);
            }
        }
    }
    independent_terms(a, candidates, ctx)
}

/// The solutions of qHyper for one choice of `A`, `B` and `k`
/// (`_q_hyper_pair`).
fn q_hyper_pair(p: &[Basic], big_a: &Basic, big_b: &Basic, k: i64, ctx: &Context) -> PolyResult<Vec<HyperTerm>> {
    let (q, c): (&Basic, &Basic) = (&ctx.q, &ctx.c);
    let x: Basic = dummy("X");
    let mut extremes: Vec<(usize, i64, i64, Vec<Basic>)> = Vec::new();
    for (i, p_i) in p.iter().enumerate().filter(|(_, p)| !is_zero(p)) {
        let coefficients: Vec<Basic> = coefficients_in(p_i, q)?.unwrap_or_else(|| vec![Basic::zero()]);
        extremes.push((i, order_in(p_i, q)? as i64, degree_in(p_i, q)?, coefficients));
    }
    let v: i64 = extremes.iter().map(|t| t.1).min().unwrap_or(0);
    let degree: i64 = extremes.iter().map(|t| t.2).max().unwrap_or(0);
    let extreme = |at: i64, reached: &dyn Fn(&(usize, i64, i64, Vec<Basic>)) -> bool| -> R {
        let parts: Vec<Basic> = extremes
            .iter()
            .filter(|t| reached(t))
            .map(|t| mul2(&t.3[at as usize], &pow(&x, t.0 as i64)?))
            .collect::<PolyResult<_>>()?;
        add(&parts)
    };
    let low: Basic = extreme(v, &|t| t.1 == v)?;
    let high: Basic = extreme(degree, &|t| t.2 == degree)?;
    let mut found: Vec<HyperTerm> = Vec::new();
    let low_roots: Vec<(Basic, usize)> = roots_of(&low, &x)?;
    if low_roots.is_empty() {
        return Ok(found);
    }
    let high_roots: Vec<(Basic, usize)> = roots_of(&high, &x)?;
    for (z, z_degree) in low_roots {
        let mut top: Option<i64> = None;
        for (rho, _) in high_roots.iter().filter(|(_, rho_degree)| *rho_degree == z_degree) {
            if let Some(m) = q_log(&cancel(&div(rho, &z)?)?, c)?.filter(|m| *m >= 0) {
                top = Some(top.map_or(m, |known| known.max(m)));
            }
        }
        let Some(top) = top else {
            continue;
        };
        let columns: usize = top as usize + 1;
        let gammas: Vec<Basic> = (0..columns).map(|i| dummy(&format!("g{}", i))).collect();
        let big_c: Basic = polynomial_in(&gammas, q)?;
        let mut parts: Vec<Basic> = Vec::new();
        for (i, p_i) in p.iter().enumerate() {
            parts.push(mul(&[pow(&z, i as i64)?, p_i.clone(), ctx.sigma(&big_c, i as i64)?])?);
        }
        let total: Basic = expand(&add(&parts)?)?;
        let mut rows: Rows<usize> = Rows::new();
        for (j, g) in gammas.iter().enumerate() {
            let by_power: Vec<Basic> = coefficients_in(&expand(&derivative(&total, g)?)?, q)?.unwrap_or_default();
            for (exponent, value) in by_power.into_iter().enumerate() {
                if !is_zero(&value) {
                    rows.row(exponent).insert(j, value);
                }
            }
        }
        let matrix: Vec<Vec<Basic>> = rows.dense(columns);
        let (reduced, pivots) = if matrix.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            q_row_reduce(&matrix)?
        };
        for free in (0..columns).filter(|col| !pivots.contains(col)) {
            let mut vector: Vec<Basic> = vec![Basic::zero(); columns];
            vector[free] = Basic::one();
            for (at, column) in pivots.iter().enumerate() {
                vector[*column] = neg(&reduced[at][free])?;
            }
            let cv: Basic = polynomial_in(&vector, q)?;
            let ratio: Basic = cancel(&div(
                &mul(&[z.clone(), pow(q, k)?, big_a.clone(), ctx.sigma(&cv, 1)?])?,
                &mul2(big_b, &cv)?,
            )?)?;
            let start: i64 = start_after(std::slice::from_ref(&ratio), ctx)?;
            found.push(HyperTerm { ratio, start });
        }
    }
    Ok(found)
}

/// A subset of the `terms` whose solutions are linearly independent and span
/// those of all: their values at `d` consecutive indices after their starts and
/// the integer zeros of the leading coefficient (which determine a solution
/// from there on) (`_independent_terms`).
fn independent_terms(a: &[Basic], terms: Vec<HyperTerm>, ctx: &Context) -> PolyResult<Vec<HyperTerm>> {
    if terms.is_empty() {
        return Ok(Vec::new());
    }
    let d: usize = a.len() - 1;
    let after: i64 = integer_zeros(&a[d], ctx, MAX_HEAD)?.last().map_or(0, |z| z + 1);
    let at: i64 = terms.iter().map(|t| t.start).fold(after, i64::max);
    let mut chosen: Vec<HyperTerm> = Vec::new();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    let mut symbols: PowerSymbols = PowerSymbols::new();
    for t in terms {
        let expr: Basic = t.product(ctx)?.0;
        let mut row: Vec<Basic> = Vec::new();
        for i in 0..d as i64 {
            row.push(normal(&generic_powers(&value(&expr, &ctx.n, at + i)?, &mut symbols)?)?);
        }
        let mut nonzero: bool = false;
        for v in &row {
            nonzero = nonzero || !vanishes(v)?;
        }
        if !nonzero {
            continue;
        }
        let mut extended: Vec<Vec<Basic>> = rows.clone();
        extended.push(row.clone());
        if q_row_reduce(&extended)?.1.len() > rows.len() {
            rows.push(row);
            chosen.push(t);
        }
    }
    Ok(chosen)
}

/// First order right factors of the operator: for the first order the ratio
/// itself, otherwise the q-hypergeometric solutions (pure case) or the rational
/// ones (mixed case) (`_right_factors`).
fn right_factors(a: &[Basic], ctx: &Context) -> PolyResult<Vec<HyperTerm>> {
    if a.len() == 2 {
        let ratio: Basic = cancel(&neg(&div(&a[0], &a[1])?)?)?;
        let start: i64 = start_after(std::slice::from_ref(&ratio), ctx)?;
        return Ok(vec![HyperTerm { ratio, start }]);
    }
    if !ctx.regular {
        return Ok(Vec::new());
    }
    if a.iter().all(|p| is_free_of(p, &ctx.n)) {
        return q_hyper(a, ctx);
    }
    let Some(solved) = rational_solutions(a, None, ctx)? else {
        return Ok(Vec::new());
    };
    let mut terms: Vec<HyperTerm> = Vec::new();
    for b in &solved.basis {
        let ratio: Basic = cancel(&div(&ctx.sigma(b, 1)?, b)?)?;
        let start: i64 = solved.start.max(start_after(std::slice::from_ref(&ratio), ctx)?);
        terms.push(HyperTerm { ratio, start });
    }
    Ok(terms)
}

// ---------------------------------------------------------------------------
// d'Alembertian solutions

/// The coefficients (polynomials) of the operator of order `d - 1` for `w =
/// Delta(y/h)`, `h` a solution with the ratio, and the denominator they were
/// multiplied by (`_reduced`).
fn reduced_operator(a: &[Basic], ratio: &Basic, ctx: &Context) -> PolyResult<(Vec<Basic>, Basic)> {
    let d: usize = a.len() - 1;
    let mut products: Vec<Basic> = vec![Basic::one()];
    for i in 1..=d {
        products.push(cancel(&mul2(&products[i - 1], &ctx.sigma(ratio, i as i64 - 1)?)?)?);
    }
    let mut reduced: Vec<Basic> = Vec::new();
    for j in 0..d {
        let parts: Vec<Basic> = (j + 1..=d)
            .map(|i| mul2(&a[i], &products[i]))
            .collect::<PolyResult<_>>()?;
        reduced.push(cancel(&add(&parts)?)?);
    }
    let common: Basic = common_denominator(&reduced)?;
    let polys: Vec<Basic> = reduced
        .iter()
        .map(|e| cancel(&mul2(e, &common)?))
        .collect::<PolyResult<_>>()?;
    Ok((polys, common))
}

/// `h*Sum(w(k), (k, lower, n - 1))`.
fn summed(h: &Basic, summand: &Basic, k: &Basic, lower: i64, ctx: &Context) -> R {
    let limits: [(Basic, Basic, Basic); 1] = [(k.clone(), int(lower), ctx.shifted_index(-1)?)];
    mul2(
        h,
        &crate::concrete::expr_with_limits::node(Head::Sum, summand, &limits)?,
    )
}

/// A particular solution of `sum a[i]*y(n + i) = rhs` (`rhs` an expression in
/// `n`; `None` for none asked or none found) and the d'Alembertian solutions of
/// the homogeneous equation found by the reductions of order (module
/// documentation), the first right factor among `factors` when they are given
/// (`_dalembertian`).
fn dalembertian(
    a: &[Basic],
    rhs: Option<&Basic>,
    ctx: &Context,
    factors: Option<Vec<HyperTerm>>,
) -> PolyResult<(Option<Solution>, Vec<Solution>)> {
    let n: &Basic = &ctx.n;
    let d: usize = a.len() - 1;
    if d == 0 {
        let Some(rhs) = rhs else {
            return Ok((None, Vec::new()));
        };
        let start: i64 = start_after(&a[..1], ctx)?;
        return Ok((Some((div(rhs, &ctx.in_n(&a[0])?)?, start)), Vec::new()));
    }
    let factors: Vec<HyperTerm> = match factors {
        Some(factors) => factors,
        None => right_factors(a, ctx)?,
    };
    let Some(term) = factors.first() else {
        return Ok((None, Vec::new()));
    };
    let h: Basic = term.product(ctx)?.0;
    let mut homogeneous: Vec<Solution> = vec![(h.clone(), term.start)];
    if d == 1 {
        // y = h(n)*Sum(rhs(k)/(a1(k)*h(k + 1)), (k, s, n - 1))
        let Some(rhs) = rhs else {
            return Ok((None, homogeneous));
        };
        let k: Basic = ctx.index()?;
        let following: Basic = subs(&h, n, &add(&[k.clone(), int(1)])?)?;
        let quotient: Basic = div(&subs(rhs, n, &k)?, &mul2(&ctx.at_index(&a[1], &k)?, &following)?)?;
        let sum: Basic = summed(&h, &combined_powers(&quotient)?, &k, term.start, ctx)?;
        return Ok((Some((sum, term.start)), homogeneous));
    }
    let (reduced, common) = reduced_operator(a, &term.ratio, ctx)?;
    let singular: [Basic; 3] = [common.clone(), reduced[0].clone(), reduced[reduced.len() - 1].clone()];
    let start: i64 = term.start.max(start_after(&singular, ctx)?);
    let g: Option<Basic> = match rhs {
        None => None,
        Some(rhs) => Some(div(&mul2(&ctx.in_n(&common)?, rhs)?, &h)?),
    };
    let (inner_particular, inner) = dalembertian(&reduced, g.as_ref(), ctx, None)?;
    let brought_up = |(w, s): &Solution| -> PolyResult<Solution> {
        let k: Basic = ctx.index()?;
        let lower: i64 = start.max(*s);
        Ok((summed(&h, &subs(w, n, &k)?, &k, lower, ctx)?, lower))
    };
    for solution in &inner {
        homogeneous.push(brought_up(solution)?);
    }
    let particular: Option<Solution> = inner_particular.as_ref().map(brought_up).transpose()?;
    Ok((particular, homogeneous))
}

/// `e` with the powers of one base combined and their exponents expanded:
/// `c**(k**2/2 + k/2)/c**(k*(k + 1)/2)` is `1` (`_combined_powers`).
fn combined_powers(e: &Basic) -> R {
    let combined: Basic = crate::simplify::powsimp::powsimp_default(e)?;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in combined.atoms(Some(&|e: &Basic| e.is_pow() && !e.args()[1].free_symbols().is_empty())) {
        let exponent: Basic = expand(&node.args()[1])?;
        if exponent != node.args()[1] {
            let value: Basic = power(&node.args()[0], &exponent)?;
            rule.insert(node, value);
        }
    }
    Ok(if rule.is_empty() {
        combined
    } else {
        combined.xreplace(&rule)
    })
}

/// `expr` with the innermost sums which the summation writes without sums or
/// products in closed form (the generic branch of a `Piecewise` in the
/// parameters), within the time limit of the settings (`_closed_sums`).
fn closed_sums(expr: &Basic) -> R {
    let mut sums: Vec<Basic> = expr.atoms(Some(&|e: &Basic| is_sum(e) && !has_head(&e.args()[0], &is_sum)));
    sums.sort_by_cached_key(|s| s.to_string());
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for s in sums {
        let limits: Vec<(Basic, Basic, Basic)> = crate::concrete::expr_with_limits::limits(&s);
        let inner: Basic =
            crate::concrete::expr_with_limits::node(Head::Sum, &combined_powers(&s.args()[0])?, &limits)?;
        // (Python catches a KeyError here, of its summation at summands like
        // c**(k**2/2 + k/2)/c**(k*(k + 1)/2), a match without the base: the sum
        // stays; the matches of this library are typed)
        let limit: Option<f64> = crate::settings::settings().timeout;
        let Some(mut found) = crate::timeout::attempt_within(limit, || crate::core::function::doit(&inner))? else {
            continue;
        };
        if let Some(pairs) = pairs_of(&found) {
            let on_index = |c: &Basic| limits.iter().any(|(k, _, _)| c.has(k));
            if let Some((generic, condition)) = pairs.last() {
                if *condition == crate::core::logic::true_() && !pairs.iter().any(|(_, c)| on_index(c)) {
                    found = generic.clone();
                }
            }
        }
        let open = |e: &Basic| matches!(e.head(), Head::Sum | Head::Product | Head::Piecewise);
        if !has_head(&found, &open) {
            rule.insert(s, found);
        }
    }
    Ok(if rule.is_empty() {
        expr.clone()
    } else {
        expr.xreplace(&rule)
    })
}

/// The symbols of the expressions and `n`.
fn symbols_of(exprs: &[Basic], n: &Basic) -> BTreeSet<Basic> {
    let mut found: BTreeSet<Basic> = BTreeSet::from([n.clone()]);
    for e in exprs {
        found.extend(e.free_symbols());
    }
    found
}

/// The operator of the coefficients, polynomials in `n` and `Q` (`_operator`).
fn operator(coefficients: &[Basic], n: &Basic) -> PolyResult<Option<(Vec<Basic>, Context)>> {
    let Some((base, q, written)) = written_in_q(coefficients, n)? else {
        return Ok(None);
    };
    let ctx: Context = Context::new(n, q, base, &symbols_of(coefficients, n));
    let Some(mut polys) = cleared(&written, &ctx)? else {
        return Ok(None);
    };
    while polys.last().is_some_and(is_zero) {
        polys.pop();
    }
    if polys.len() < 2 || is_zero(&polys[0]) {
        return Ok(None);
    }
    Ok(Some((polys, ctx)))
}

/// A basis of the span of the q-hypergeometric solutions of `sum
/// coefficients[i]*y(n + i) = 0`, the coefficients rational in the powers
/// `c**(j*n + k)` of one base (qHyper, see the module documentation); each
/// solution satisfies the equation from the index after the integer zeros of
/// the numerator and the denominator of its ratio. `Value` for other
/// coefficients (`rsolve_q_hypergeometric`): `[QPochhammer(c, c, n)]` for `y(n
/// + 1) = (1 - c**(n + 1))*y(n)`.
pub fn rsolve_q_hypergeometric(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let found = operator(coefficients, n)?.filter(|(a, ctx)| ctx.regular && a.iter().all(|p| is_free_of(p, n)));
    let Some((a, ctx)) = found else {
        return Err(value_error(
            "the coefficients must be rational in the powers c**(j*n + k) of one base".to_string(),
        ));
    };
    let terms: Vec<HyperTerm> = if a.len() == 2 {
        right_factors(&a, &ctx)?
    } else {
        q_hyper(&a, &ctx)?
    };
    terms.iter().map(|t| Ok(t.product(&ctx)?.0)).collect()
}

/// The d'Alembertian solutions of `sum coefficients[i]*y(n + i) = 0`, nested
/// indefinite sums of products, the coefficients rational in `n` and in the
/// powers `c**(j*n + k)` of one base (module documentation; in the mixed case,
/// those reached through rational solutions); `Value` for other coefficients
/// (`rsolve_q_dalembertian`): `[1, Sum(c**(k*(k - 1)/2), (k, 0, n - 1))]` for
/// `y(n+2) - y(n+1) = c**n*(y(n+1) - y(n))`.
pub fn rsolve_q_dalembertian(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let Some((a, ctx)) = operator(coefficients, n)? else {
        return Err(value_error(
            "the coefficients must be rational in n and the powers c**(j*n + k) of one base".to_string(),
        ));
    };
    let (_, homogeneous) = dalembertian(&a, None, &ctx, None)?;
    homogeneous.iter().map(|(e, _)| closed_sums(e)).collect()
}

// ---------------------------------------------------------------------------
// the solver of rsolve_linear

/// The general solution of `sum coefficients[i]*y(n + i) = rhs` for
/// [`crate::solvers::recurr::rsolve_linear`]: the coefficients rational in `n`
/// and in the powers `c**(j*n + k)` of one base, the right-hand side any
/// expression; the rational solutions when they span the solutions (and give a
/// particular one), the d'Alembertian ones otherwise, all checked by
/// substitution. The divisors have the leading coefficient at the indices `0,
/// ..., d` among them; `None` when the solutions found do not span the
/// solutions (`q_generic_solution`).
pub(crate) fn q_generic_solution(
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
) -> PolyResult<Option<Generic>> {
    let Some((base, q, written)) = written_in_q(coefficients, n)? else {
        return Ok(None);
    };
    let mut with_rhs: Vec<Basic> = coefficients.to_vec();
    with_rhs.push(rhs.clone());
    let ctx: Context = Context::new(n, q, base, &symbols_of(&with_rhs, n));
    let Some(polys) = cleared(&written, &ctx)? else {
        return Ok(None);
    };
    let order: usize = polys.len() - 1;
    if order < 1 || is_zero(&polys[0]) || is_zero(&polys[order]) {
        return Ok(None);
    }
    let common: Basic = cancel(&div(&polys[0], &written[0])?)?;
    let homogeneous_equation: bool = is_zero(rhs);
    let rhs_q: Basic = if homogeneous_equation {
        Basic::zero()
    } else {
        cancel(&mul2(&rewritten(rhs, n, &ctx.c, &ctx.q)?, &common)?)?
    };
    let rational_rhs: bool = is_zero(&rhs_q) || is_rational_in_field(&rhs_q, n, &ctx.q)?;
    let mut homogeneous: Vec<Solution> = Vec::new();
    let mut particular: Option<Solution> = homogeneous_equation.then(|| (Basic::zero(), 0));
    let wanted: Option<&Basic> = (rational_rhs && !homogeneous_equation).then_some(&rhs_q);
    let mut factors: Option<Vec<HyperTerm>> = None;
    if let Some(rational) = rational_solutions(&polys, wanted, &ctx)? {
        let start: i64 = rational.start;
        for b in &rational.basis {
            homogeneous.push((ctx.in_n(b)?, start));
        }
        if let Some(part) = rational.particular.filter(|_| wanted.is_some()) {
            particular = Some((ctx.in_n(&part)?, start));
        }
        if !rational.basis.is_empty() && order > 1 {
            let mut terms: Vec<HyperTerm> = Vec::new();
            for b in &rational.basis {
                terms.push(HyperTerm {
                    ratio: cancel(&div(&ctx.sigma(b, 1)?, b)?)?,
                    start: start.max(start_after(std::slice::from_ref(b), &ctx)?),
                });
            }
            factors = Some(terms);
        }
    }
    if homogeneous.len() < order && order > 1 && ctx.regular && polys.iter().all(|p| is_free_of(p, n)) {
        // the q-hypergeometric solutions (qHyper)
        let terms: Vec<HyperTerm> = q_hyper(&polys, &ctx)?;
        if terms.len() == order {
            homogeneous = terms.iter().map(|t| t.product(&ctx)).collect::<PolyResult<_>>()?;
        }
        if !terms.is_empty() {
            factors = Some(terms);
        }
    }
    if homogeneous.len() < order || particular.is_none() {
        let wanted: Option<Basic> = match &particular {
            Some(_) => None,
            None => Some(mul2(rhs, &ctx.in_n(&common)?)?),
        };
        let (inner_particular, inner) = dalembertian(&polys, wanted.as_ref(), &ctx, factors)?;
        if homogeneous.len() < order {
            homogeneous = inner
                .iter()
                .map(|(e, s)| Ok((closed_sums(e)?, *s)))
                .collect::<PolyResult<_>>()?;
        }
        if let (None, Some((e, s))) = (&particular, &inner_particular) {
            particular = Some((closed_sums(e)?, *s));
        }
    }
    let Some((particular, particular_start)) = particular.filter(|_| homogeneous.len() == order) else {
        return Ok(None);
    };
    let valid: i64 = homogeneous.iter().map(|(_, s)| *s).fold(particular_start, i64::max);
    for (h, _) in &homogeneous {
        if !verified(coefficients, n, h, &Basic::zero(), valid, 6)? {
            return Ok(None);
        }
    }
    if !verified(coefficients, n, &particular, rhs, valid, 6)? {
        return Ok(None);
    }
    let constants: Vec<Basic> = (0..order).map(|i| Symbol::new(&format!("C{}", i), &[]).0).collect();
    let mut parts: Vec<Basic> = vec![particular];
    for (c, (h, _)) in constants.iter().zip(&homogeneous) {
        parts.push(mul2(c, h)?);
    }
    let Some(result) = general_from(coefficients, rhs, n, points, add(&parts)?, constants, valid)? else {
        return Ok(None);
    };
    let solution: Basic = match pairs_of(&result.value) {
        Some(pairs) => {
            let cases: Vec<(Basic, Basic)> = pairs
                .into_iter()
                .map(|(e, c)| Ok((tidy(&e, n)?, c)))
                .collect::<PolyResult<_>>()?;
            piecewise(&cases)
        }
        None => tidy(&result.value, n)?,
    };
    let mut divisors: Vec<Basic> = result.divisors;
    let known: usize = divisors.len();
    for m in 0..=order as i64 {
        let leading: Basic = normal(&value(&coefficients[order], n, m)?)?;
        let on_parameters: bool = leading.free_symbols().iter().any(|s| s != n);
        if on_parameters && !divisors[..known].contains(&leading) {
            divisors.push(leading);
        }
    }
    Ok(Some(Generic {
        value: solution,
        divisors,
        ..result
    }))
}

/// A rational function of `n` and `c**n` as one factored fraction in `c**n`;
/// other expressions as they are (`_tidy`).
fn tidy(e: &Basic, n: &Basic) -> R {
    let special = |e: &Basic| {
        matches!(
            e.head(),
            Head::Sum | Head::Product | Head::Function(Function::QPochhammer | Function::RisingFactorial)
        )
    };
    if has_head(e, &special) {
        return Ok(e.clone());
    }
    q_normalized(e, n)
}

/// The denominator of `e` written as one fraction (`together_denominator`).
pub fn together_denominator(e: &Basic) -> R {
    Ok(numer_denom(e)?.1)
}

/// `e`, a rational function of `n` and of the powers `c**(j*n + k)` of one
/// base, as one factored fraction in `c**n` (`e` as it is otherwise)
/// (`q_normalized`).
pub fn q_normalized(e: &Basic, n: &Basic) -> R {
    let Some(form) = q_form(std::slice::from_ref(e), &Basic::zero(), n, true)? else {
        return Ok(e.clone());
    };
    let back: HashMap<Basic, Basic> = HashMap::from([(form.q.clone(), power(&form.base, n)?)]);
    match factor(&form.coefficients[0], &[], false, true) {
        Ok(factored) => Ok(factored.xreplace(&back)),
        Err(error) if not_a_polynomial(&error) => Ok(e.clone()),
        Err(error) => Err(error),
    }
}

/// The integers `0 <= m < limit` at which `e`, a rational function of `n` and
/// of powers `c**(j*n + k)` of one base (any base, `-1` too), has a zero of its
/// numerator for every value of the parameters; `None` when `e` is not of that
/// form (`q_integer_zeros`).
pub fn q_integer_zeros(e: &Basic, n: &Basic, limit: i64) -> PolyResult<Option<Vec<i64>>> {
    if is_free_of(e, n) {
        return Ok(Some(Vec::new()));
    }
    let Some((base, q, written)) = written_in_q(std::slice::from_ref(e), n)? else {
        return Ok(None);
    };
    let ctx: Context = Context::new(n, q, base, &BTreeSet::new());
    let numerator: Basic = numer_denom(&written[0])?.0;
    if terms_in(&numerator, n, &ctx.q)?.is_none() {
        return Ok(None);
    }
    let mut zeros: Vec<i64> = integer_zeros(&numerator, &ctx, limit)?;
    zeros.retain(|m| *m < limit);
    Ok(Some(zeros))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    fn symbol(name: &str) -> Basic {
        Symbol::new(name, &[]).0
    }

    #[test]
    fn solutions_polynomial_in_n_and_rational_in_the_power() {
        let (n, c): (Basic, Basic) = (symbol("n"), symbol("c"));
        let power: Basic = crate::core::power::pow(&c, &n).unwrap();
        let one: Basic = Basic::one();
        // y(n + 1) = c**n*y(n) + 1
        let negative = |e: &Basic| crate::core::mul::neg(e).unwrap();
        let form = q_form(&[negative(&power), one.clone()], &one, &n, false)
            .unwrap()
            .unwrap();
        assert!(q_polynomial_solutions(&form, &n).unwrap().is_none());
        // y(n + 1) = c*y(n) + c**n, without a coefficient in c**n
        let form = q_form(&[negative(&c), one], &power, &n, false).unwrap().unwrap();
        let (particular, basis) = q_polynomial_solutions(&form, &n).unwrap().unwrap();
        assert_eq!(particular.to_string(), "c**n*n/c");
        assert_eq!(basis, vec![power]);
    }

    #[test]
    fn integer_zeros_of_a_polynomial_in_the_power() {
        let (n, c): (Basic, Basic) = (symbol("n"), symbol("c"));
        let shifted: Basic = add(&[n.clone(), int(-2)]).unwrap();
        let e: Basic = add(&[crate::core::power::pow(&c, &shifted).unwrap(), int(-1)]).unwrap();
        assert_eq!(q_integer_zeros(&e, &n, 10).unwrap(), Some(vec![2]));
        assert_eq!(q_integer_zeros(&n, &n, 10).unwrap(), None);
    }

    #[test]
    fn q_hypergeometric_solutions() {
        let read = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        let equation: Basic = read("y(n + 1) - (1 - c**(n + 1))*y(n)");
        let found = crate::solvers::recurr::rsolve_linear(&equation, &read("y(n)"), None).unwrap();
        assert_eq!(found.map(|s| s.to_string()).as_deref(), Some("C0*QPochhammer(c, c, n)"));
        let coefficients: Vec<Basic> = vec![read("c**n"), read("-1 - c**n"), int(1)];
        assert_eq!(rsolve_q_dalembertian(&coefficients, &read("n")).unwrap().len(), 2);
    }

    #[test]
    fn mixed_and_q_recurrences_are_solved() {
        let read = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        // (each solution is checked by the solver on the recurrence)
        for equation in [
            "y(n + 2) - c*(c + 1)*c**n*y(n + 1) + c**(2*n + 2)*y(n)",
            "y(n + 2) - (c + 1)*c**n*y(n + 1) + c**(2*n + 1)*y(n)",
            "y(n + 2) - 3*2**n*y(n + 1) + 2**(2*n + 1)*y(n)",
            "y(n + 2) - (1 + c**n)*y(n + 1) + c**n*y(n)",
            "y(n + 2) - 2*c*c**n*y(n + 1) + c*c**(2*n)*y(n)",
            "y(n + 1) - (1 - c**(n + 1))*y(n) - 1",
            "y(n + 1) - c**n*y(n) - c**(n*(n + 1)/2)",
            "(1 - c**(n + 1 - m))*y(n + 1) - (1 - c**(n + 1))*y(n)",
            "y(n + 2) - (c**30 + c**n)*y(n + 1) + c**30*c**n*y(n)",
            "(n + c**n)*y(n + 1) - y(n)",
            "(n + 1 + c**(n + 1))*y(n + 1) - (n + c**n)*y(n)",
            "y(n + 1) - (n + c**n)*y(n) - 1",
            "(n + (-1)**n)*y(n + 1) - y(n)",
        ] {
            let found = crate::solvers::recurr::rsolve_linear(&read(equation), &read("y(n)"), None).unwrap();
            assert!(found.is_some(), "{}", equation);
        }
        let refused: Basic = read("y(n + 1) - 2**n*3**(n*n)*y(n)");
        let found = crate::solvers::recurr::rsolve_linear(&refused, &read("y(n)"), None).unwrap();
        assert!(found.is_none());
        // the denominator (c**n - 1)...(c**(n + 30) - 1), q-dispersion 30
        let coefficients: Vec<Basic> = vec![read("1 - c**n"), read("c**(n + 31) - 1")];
        let found = rsolve_q_rational(&coefficients, &read("n"), &Basic::zero())
            .unwrap()
            .unwrap();
        assert_eq!(found.1.len(), 1);
    }
}
