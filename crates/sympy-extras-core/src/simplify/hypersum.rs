//! Port of `sympy_extras/simplify/hypersum.py`: closed forms of generalised
//! hypergeometric functions at special arguments: the classical summation
//! theorems and their contiguous versions.
//!
//! A summation theorem gives the value of a family of functions `hyper(ap, bq,
//! z0)` at one argument `z0` in closed form:
//!
//! - Gauss (DLMF 15.4.20), `2F1(a, b; c; 1)`;
//! - Kummer (DLMF 15.4.26), `2F1(a, b; 1 + a - b; -1)`;
//! - Gauss's second theorem (DLMF 15.4.28), `2F1(a, b; (a + b + 1)/2; 1/2)`, its
//!   contiguous companion (DLMF 15.4.29) and Bailey's theorem (DLMF 15.4.30),
//!   `2F1(a, 1 - a; c; 1/2)`;
//! - the values at `-1/3` and `1/9` of the cubic transformations (DLMF 15.4.31,
//!   15.4.32) and those at `exp(I*pi/3)` (DLMF 15.4.33, 15.4.34);
//! - Pfaff-Saalschuetz (DLMF 16.4.3), Dixon (16.4.4, its terminating form
//!   16.4.5), Watson (16.4.6), Whipple (16.4.7, its terminating form Dzrbasjan's
//!   16.4.8) for `3F2` at 1, and Rogers-Dougall (16.4.9) for the very well-poised
//!   `5F4` at 1.
//!
//! For `2F1` the transformations of Euler and Pfaff (DLMF 15.8.1) carry a
//! function at `z0` to one at `z0` or `z0/(z0 - 1)` (`-1` and `1/2` are
//! exchanged, `-1/3` goes to `1/4` and `1/9` to `-1/8`), whose parameters may fit
//! another theorem.
//!
//! **Contiguous versions.** A function whose parameters differ by integers from
//! those of a theorem (`2F1(a, b; 2 + a - b; -1)`, Dixon's `3F2` with a lower
//! parameter raised by one) is reached by the shift operators of
//! [`super::hyperexpand`]: with `r = max(p, q + 1)` the order of the differential
//! equation, every function of the lattice of the parameters is `C(z)*B` for the
//! basis `B = (F, theta*F, ..., theta**(r - 1)*F)` of a point `F` of the lattice,
//! `C` a row of rational functions of `z`. Writing the target and `r` points of
//! the theorem in the lattice (the origin among them) in this basis, the target
//! is `w(z)*(F_1, ..., F_r)` with `w = C_target*K**(-1)`, `K` the matrix of the
//! rows of the points, and its value at `z0` is `w(z0)*(V_1, ..., V_r)` with the
//! values `V_i` of the theorem. At `z0 = 1`, a singular point of the equation of
//! `3F2`, the identity holds inside the unit disc and the value is its limit at
//! 1 (Abel's theorem): the points are taken with an excess `sum(bq) - sum(ap)` at
//! least that of the target, so that their series converge where the target's
//! does, and `w` must be finite at 1.
//!
//! **Special values.** A few `3F2` at 1 with half-integer parameters have values
//! which are not products of gamma functions (Catalan's constant, `log(2)`);
//! they are a table of their own ([`special_constants`]), matched as they are (no
//! contiguous versions):
//!
//! - `3F2(1/2, 1/2, 1/2; 1, 3/2; 1) = 4*Catalan/pi`, the integral of the complete
//!   elliptic integral `K(k)` of modulus `k` over `(0, 1)`, which is `2*Catalan`
//!   \[GR\] 6.141.1, termwise;
//! - `3F2(1/2, 1, 1; 3/2, 3/2; 1) = 2*Catalan`, its image by Thomae's
//!   transformation (DLMF 16.4.11) and the integral of `x/sin(x)` over `(0,
//!   pi/2)` \[GR\] 3.747.1;
//! - `3F2(1/2, 1/2, 1/2; 3/2, 3/2; 1) = pi*log(2)/2`, the integral of
//!   `asin(x)/x` over `(0, 1)` \[GR\] 4.521.1, termwise.
//!
//! Every value returned is the value of the series where it converges and its
//! analytic continuation (the principal branch, cut along `[1, oo)`) elsewhere;
//! for symbolic parameters the closed form is the generic one, as Gauss's
//! formula is (at the isolated values of the parameters where a gamma function
//! of the formula has a pole while the function is finite, the formula is
//! undefined and `hyper` stays).
//!
//! References
//! ==========
//!
//! - [DLMF] NIST Digital Library of Mathematical Functions, sections 15.4, 15.8
//!   and 16.4, <https://dlmf.nist.gov/15.4>, <https://dlmf.nist.gov/16.4>.
//! - [Bailey] W. N. Bailey, Generalized hypergeometric series, Cambridge
//!   University Press, 1935, chapters 2 and 3.
//! - \[GR\] I. S. Gradshteyn, I. M. Ryzhik, Table of Integrals, Series, and
//!   Products, 7th edition, Academic Press, 2007.
//! - [Wilson] J. A. Wilson, Three-term contiguous relations and some new
//!   orthogonal polynomials, in Pade and rational approximation, Academic Press,
//!   1977 (the contiguity of `3F2(1)`).

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::core::add::add;
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::expr::{as_numer_denom, is_true, polynomial_like, PolynomialKind};
use crate::core::function::{diff, expand_default, xreplace_evaluated};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::complexes::re;
use crate::functions::special::struve::{gamma_of, pi, q, sqrt_of};
use crate::functions::special::whittaker::exp_of;
use crate::integrals::expression::{ex, E};
use crate::matrices::dense::ExprMatrix;
use crate::polys::polytools::{cancel, Poly};

use super::hyperexpand::{derivative_operator, devise_plan, hyperexpand, make_simp, HyperFunction, Rewrite};
use super::multisection::{integer_of, vanishing};

type R = PolyResult<Basic>;
type Rule = HashMap<Basic, Basic>;

/// A closed form `value` of `hyper(ap, bq, z0)`, the parameters written in
/// `symbols`. `pins` are the indices, in `ap + bq`, of parameters which are
/// linear in one symbol each (in the order of the symbols): they fix the symbols
/// for a given function. The symbols of `fixed` (the `n` of a terminating
/// series, a nonnegative integer) are not shifted to find contiguous points.
pub struct Theorem {
    pub name: &'static str,
    pub z0: Basic,
    symbols: Vec<Basic>,
    ap: Vec<Basic>,
    bq: Vec<Basic>,
    value: Basic,
    pins: Vec<usize>,
    fixed: Vec<Basic>,
}

impl Theorem {
    fn slots(&self) -> Vec<Basic> {
        self.ap.iter().chain(&self.bq).cloned().collect()
    }
}

thread_local! {
    static THEOREMS: RefCell<Option<Rc<Vec<Theorem>>>> = const { RefCell::new(None) };
}

/// The table of the summation theorems (DLMF 15.4, 16.4), built once.
pub fn summation_theorems() -> PolyResult<Rc<Vec<Theorem>>> {
    if let Some(found) = THEOREMS.with(|t| t.borrow().clone()) {
        return Ok(found);
    }
    let built: Rc<Vec<Theorem>> = Rc::new(build_theorems()?);
    THEOREMS.with(|t| *t.borrow_mut() = Some(built.clone()));
    Ok(built)
}

fn build_theorems() -> PolyResult<Vec<Theorem>> {
    use crate::functions::combinatorial::factorials::rf;
    let symbol = |name: &str| -> Basic { Dummy::new(name, &[]).0 };
    let (sa, sb, sc, sd): (Basic, Basic, Basic, Basic) = (symbol("a"), symbol("b"), symbol("c"), symbol("d"));
    let nn: Basic = Dummy::new("n", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    let (a, b, c, d, n) = (|| ex(&sa), || ex(&sb), || ex(&sc), || ex(&sd), || ex(&nn));
    let half = || ex(q(1, 2));
    let third = || ex(q(1, 3));
    let g = gamma_of;
    let rising = |x: E, k: E| -> E { ex(x.get().and_then(|x| rf(&x, &k.get()?))) };
    let sixth_turn: Basic = exp_of(ex(Basic::imaginary_unit()) * pi() / 3).get()?;
    let mut t: Vec<Theorem> = Vec::new();
    let mut put = |name: &'static str,
                   z0: Basic,
                   symbols: &[&Basic],
                   ap: Vec<E>,
                   bq: Vec<E>,
                   value: E,
                   pins: &[usize],
                   fixed: &[&Basic]|
     -> PolyResult<()> {
        let list = |v: Vec<E>| -> PolyResult<Vec<Basic>> { v.into_iter().map(E::get).collect() };
        t.push(Theorem {
            name,
            z0,
            symbols: symbols.iter().map(|s| (*s).clone()).collect(),
            ap: list(ap)?,
            bq: list(bq)?,
            value: value.get()?,
            pins: pins.to_vec(),
            fixed: fixed.iter().map(|s| (*s).clone()).collect(),
        });
        Ok(())
    };
    let one: Basic = Basic::one();
    let minus: Basic = Basic::negative_one();
    // DLMF 15.4.20
    put(
        "Gauss",
        one.clone(),
        &[&sa, &sb, &sc],
        vec![a(), b()],
        vec![c()],
        g(c()) * g(c() - a() - b()) / (g(c() - a()) * g(c() - b())),
        &[0, 1, 2],
        &[],
    )?;
    // DLMF 15.4.26
    put(
        "Kummer",
        minus.clone(),
        &[&sa, &sb],
        vec![a(), b()],
        vec![ex(1) + a() - b()],
        g(ex(1) + a() - b()) * g(a() / 2 + 1) / (g(a() + 1) * g(a() / 2 - b() + 1)),
        &[0, 1],
        &[],
    )?;
    // DLMF 15.4.28
    put(
        "Gauss second",
        q(1, 2),
        &[&sa, &sb],
        vec![a(), b()],
        vec![(a() + b() + 1) / 2],
        sqrt_of(pi()) * g((a() + b() + 1) / 2) / (g((a() + 1) / 2) * g((b() + 1) / 2)),
        &[0, 1],
        &[],
    )?;
    // DLMF 15.4.29
    put(
        "Gauss second contiguous",
        q(1, 2),
        &[&sa, &sb],
        vec![a(), b()],
        vec![(a() + b()) / 2 + 1],
        ex(2) * sqrt_of(pi()) * g((a() + b()) / 2 + 1) / (a() - b())
            * (ex(1) / (g(a() / 2) * g((b() + 1) / 2)) - ex(1) / (g((a() + 1) / 2) * g(b() / 2))),
        &[0, 1],
        &[],
    )?;
    // DLMF 15.4.30
    put(
        "Bailey",
        q(1, 2),
        &[&sa, &sc],
        vec![a(), ex(1) - a()],
        vec![c()],
        ex(2).pow(ex(1) - c()) * sqrt_of(pi()) * g(c()) / (g((a() + c()) / 2) * g((c() - a() + 1) / 2)),
        &[0, 2],
        &[],
    )?;
    // DLMF 15.4.30 after Pfaff's transformation 15.8.1 (z/(z - 1) = 1/2 at z = -1)
    put(
        "Bailey-Pfaff",
        minus,
        &[&sa, &sc],
        vec![a(), c() + a() - 1],
        vec![c()],
        ex(2).pow(ex(1) - a() - c()) * sqrt_of(pi()) * g(c()) / (g((a() + c()) / 2) * g((c() - a() + 1) / 2)),
        &[0, 2],
        &[],
    )?;
    // DLMF 15.4.31
    put(
        "cubic -1/3",
        q(-1, 3),
        &[&sa],
        vec![a(), a() + half()],
        vec![ex(q(3, 2)) - ex(2) * a()],
        ex(q(8, 9)).pow(ex(-2) * a()) * g(ex(q(4, 3))) * g(ex(q(3, 2)) - ex(2) * a())
            / (g(ex(q(3, 2))) * g(ex(q(4, 3)) - ex(2) * a())),
        &[0],
        &[],
    )?;
    // DLMF 15.4.32
    put(
        "cubic 1/9",
        q(1, 9),
        &[&sa],
        vec![a(), a() + half()],
        vec![ex(q(5, 6)) + ex(2) * a() / 3],
        sqrt_of(pi()) * ex(q(3, 4)).pow(a()) * g(ex(q(5, 6)) + ex(2) * a() / 3)
            / (g(half() + a() / 3) * g(ex(q(5, 6)) + a() / 3)),
        &[0],
        &[],
    )?;
    let quarter_turns = || exp_of(ex(Basic::imaginary_unit()) * pi() * a() / 2);
    // DLMF 15.4.33
    put(
        "cubic exp(I*pi/3)",
        sixth_turn.clone(),
        &[&sa],
        vec![ex(3) * a(), third() + a()],
        vec![ex(q(2, 3)) + ex(2) * a()],
        sqrt_of(pi()) * quarter_turns() * ex(q(16, 27)).pow((ex(3) * a() + 1) / 6) * g(ex(q(5, 6)) + a())
            / (g(ex(q(2, 3)) + a()) * g(ex(q(2, 3)))),
        &[1],
        &[],
    )?;
    // DLMF 15.4.34
    put(
        "cubic exp(I*pi/3) second",
        sixth_turn,
        &[&sa],
        vec![ex(3) * a(), a()],
        vec![ex(2) * a()],
        sqrt_of(pi()) * quarter_turns() * ex(2).pow(ex(2) * a()) * g(half() + a()) / ex(3).pow((ex(3) * a() + 1) / 2)
            * (ex(1) / (g(third() + a()) * g(ex(q(2, 3)))) + ex(1) / (g(ex(q(2, 3)) + a()) * g(third()))),
        &[1],
        &[],
    )?;
    // DLMF 16.4.4
    put(
        "Dixon",
        one.clone(),
        &[&sa, &sb, &sc],
        vec![a(), b(), c()],
        vec![a() - b() + 1, a() - c() + 1],
        g(a() / 2 + 1) * g(a() - b() + 1) * g(a() - c() + 1) * g(a() / 2 - b() - c() + 1)
            / (g(a() + 1) * g(a() / 2 - b() + 1) * g(a() / 2 - c() + 1) * g(a() - b() - c() + 1)),
        &[0, 1, 2],
        &[],
    )?;
    // DLMF 16.4.6, and again, b fixed by the lower parameter (a + b + 1)/2 (noon round, task SF): a function whose
    // a + b is shifted by an odd integer from a point of the first lattice, 3F2(a, b, c; (a + b)/2 + 1, 2*c; 1), is
    // in the second one (hyper((-7/6, 3/2, 9/4), (1/6, 9/2), 1), b + 1 from Watson's b = 1/2, stayed)
    for pins in [[0, 1, 2], [0, 3, 2]] {
        put(
            "Watson",
            one.clone(),
            &[&sa, &sb, &sc],
            vec![a(), b(), c()],
            vec![(a() + b() + 1) / 2, ex(2) * c()],
            sqrt_of(pi()) * g(c() + half()) * g((a() + b() + 1) / 2) * g(c() + (ex(1) - a() - b()) / 2)
                / (g((a() + 1) / 2) * g((b() + 1) / 2) * g(c() + (ex(1) - a()) / 2) * g(c() + (ex(1) - b()) / 2)),
            &pins,
            &[],
        )?;
    }
    // DLMF 16.4.7
    put(
        "Whipple",
        one.clone(),
        &[&sa, &sc, &sd],
        vec![a(), ex(1) - a(), c()],
        vec![d(), ex(2) * c() - d() + 1],
        pi() * g(d()) * g(ex(2) * c() - d() + 1) * ex(2).pow(ex(1) - ex(2) * c())
            / (g(c() + (a() - d() + 1) / 2)
                * g(c() + 1 - (a() + d()) / 2)
                * g((a() + d()) / 2)
                * g((d() - a() + 1) / 2)),
        &[0, 2, 3],
        &[],
    )?;
    // DLMF 16.4.3
    put(
        "Pfaff-Saalschutz",
        one.clone(),
        &[&nn, &sa, &sb, &sc],
        vec![-n(), a(), b()],
        vec![c(), ex(1) + a() + b() - c() - n()],
        rising(c() - a(), n()) * rising(c() - b(), n()) / (rising(c(), n()) * rising(c() - a() - b(), n())),
        &[0, 1, 2, 3],
        &[&nn],
    )?;
    // DLMF 16.4.8
    put(
        "Dzrbasjan",
        one.clone(),
        &[&nn, &sa, &sd],
        vec![-n(), a(), ex(1) - a()],
        vec![d(), ex(1) - d() - ex(2) * n()],
        rising((a() + d()) / 2, n()) * rising((d() - a() + 1) / 2, n())
            / (rising(d() / 2, n()) * rising((d() + 1) / 2, n())),
        &[0, 1, 3],
        &[&nn],
    )?;
    // DLMF 16.4.9
    put(
        "Rogers-Dougall",
        one,
        &[&sa, &sb, &sc, &sd],
        vec![a(), a() / 2 + 1, b(), c(), d()],
        vec![a() / 2, a() - b() + 1, a() - c() + 1, a() - d() + 1],
        g(a() - b() + 1) * g(a() - c() + 1) * g(a() - d() + 1) * g(a() - b() - c() - d() + 1)
            / (g(a() + 1) * g(a() - b() - c() + 1) * g(a() - b() - d() + 1) * g(a() - c() - d() + 1)),
        &[0, 2, 3, 4],
        &[],
    )?;
    Ok(t)
}

/// The table of the special values at 1 which are not products of gamma
/// functions (module documentation): the upper and lower parameters, sorted, and
/// the value (`special_constants`).
pub fn special_constants() -> PolyResult<Vec<(Vec<Basic>, Vec<Basic>, Basic)>> {
    use crate::core::sorting::ordered;
    use crate::functions::elementary::exponential::log;
    let (one, half, three_halves): (Basic, Basic, Basic) = (
        Basic::one(),
        Basic::half(),
        Basic::from_rational(crate::numbers::rat(3, 2)),
    );
    let catalan: Basic = Basic::catalan();
    let halves = || vec![half.clone(), half.clone(), half.clone()];
    Ok(vec![
        // [GR] 6.141.1: the integral of K(k) over (0, 1) is 2*Catalan
        (
            ordered(halves()),
            ordered(vec![one.clone(), three_halves.clone()]),
            (ex(4) * &catalan / Basic::pi()).get()?,
        ),
        // [GR] 3.747.1 (Thomae's transformation of the first)
        (
            ordered(vec![half.clone(), one.clone(), one]),
            ordered(vec![three_halves.clone(), three_halves.clone()]),
            (ex(2) * &catalan).get()?,
        ),
        // [GR] 4.521.1: the integral of asin(x)/x over (0, 1)
        (
            ordered(halves()),
            ordered(vec![three_halves.clone(), three_halves]),
            (ex(Basic::pi()) * log(&Basic::int(2)) / 2).get()?,
        ),
    ])
}

fn is_infinite(e: &Basic) -> bool {
    e.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::ComplexInfinity | Head::NaN | Head::Infinity | Head::NegativeInfinity
        )
    })
}

fn integer(e: E) -> PolyResult<Option<i64>> {
    Ok(integer_of(&expand_default(&e.get()?)?))
}

/// The value of `symbol` for which `slot` (linear in it) is `target`
/// (`_solve_pin`).
fn solve_pin(slot: &Basic, symbol: &Basic, target: &Basic) -> PolyResult<Option<Basic>> {
    let slot: Basic = expand_default(slot)?;
    let coefficient: Basic = expand_default(&diff(&slot, &[(symbol.clone(), 1)])?)?;
    let zero: Basic = Basic::zero();
    if coefficient == zero || coefficient.has(symbol) {
        return Ok(None);
    }
    let constant: Basic = expand_default(&xreplace_evaluated(&slot, &HashMap::from([(symbol.clone(), zero)]))?)?;
    expand_default(&((ex(target) - constant) / coefficient).get()?).map(Some)
}

/// The values of the symbols of a theorem for a target, the slots of the target
/// in the order of the theorem's and their integer offsets from the theorem's
/// point.
struct Match {
    index: usize,
    values: Rule,
    target: Vec<Basic>,
    offsets: Vec<i64>,
}

/// The permutations of `0..n` in lexicographic order (`itertools.permutations`).
fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![vec![]];
    for _ in 0..n {
        out = out
            .into_iter()
            .flat_map(|head| {
                (0..n)
                    .filter(|i| !head.contains(i))
                    .map(|i| {
                        let mut longer: Vec<usize> = head.clone();
                        longer.push(i);
                        longer
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    out
}

/// The increasing lists of `size` of the numbers `1..n` in lexicographic order
/// (`itertools.combinations(range(1, n), size)`).
fn combinations(n: usize, size: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![vec![]];
    for _ in 0..size {
        out = out
            .into_iter()
            .flat_map(|head| {
                let from: usize = head.last().map_or(1, |l| l + 1);
                (from..n)
                    .map(|i| {
                        let mut longer: Vec<usize> = head.clone();
                        longer.push(i);
                        longer
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    out
}

/// The lists of `count` shifts from `-radius` to `radius`
/// (`itertools.product`).
fn shifts_within(radius: i64, count: usize) -> Vec<Vec<i64>> {
    let mut out: Vec<Vec<i64>> = vec![vec![]];
    for _ in 0..count {
        out = out
            .into_iter()
            .flat_map(|head| {
                (-radius..=radius)
                    .map(|i| {
                        let mut longer: Vec<i64> = head.clone();
                        longer.push(i);
                        longer
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    out
}

/// The match of `theorem` with the slots in the order `target`, if it fits.
fn match_target(index: usize, theorem: &Theorem, slots: &[Basic], target: Vec<Basic>) -> PolyResult<Option<Match>> {
    let mut values: Rule = Rule::new();
    for (symbol, pin) in theorem.symbols.iter().zip(&theorem.pins) {
        let slot: Basic = xreplace_evaluated(&slots[*pin], &values)?;
        let Some(v) = solve_pin(&slot, symbol, &target[*pin])? else {
            return Ok(None);
        };
        values.insert(symbol.clone(), v);
    }
    let admissible = |v: &Basic| is_true(v, Predicate::integer) && is_true(v, Predicate::nonnegative);
    if theorem.fixed.iter().any(|s| !values.get(s).is_some_and(admissible)) {
        return Ok(None);
    }
    let mut offsets: Vec<i64> = Vec::new();
    for (slot, t) in slots.iter().zip(&target) {
        let Some(k) = integer(ex(t) - xreplace_evaluated(slot, &values))? else {
            return Ok(None);
        };
        offsets.push(k);
    }
    Ok(Some(Match {
        index,
        values,
        target,
        offsets,
    }))
}

/// The ways the parameters fit the lattice of `theorem`: for each order of `ap`
/// and `bq`, the symbols fixed by the pinned slots, the other slots at integer
/// offsets (`_matches`).
fn matches(index: usize, theorem: &Theorem, ap: &[Basic], bq: &[Basic]) -> PolyResult<Vec<Match>> {
    if ap.len() != theorem.ap.len() || bq.len() != theorem.bq.len() {
        return Ok(Vec::new());
    }
    let mut found: Vec<Match> = Vec::new();
    let mut seen: Vec<Vec<Basic>> = Vec::new();
    let slots: Vec<Basic> = theorem.slots();
    let lower_orders: Vec<Vec<usize>> = permutations(bq.len());
    for pa in permutations(ap.len()) {
        for pb in &lower_orders {
            crate::timeout::check()?;
            let target: Vec<Basic> = pa
                .iter()
                .map(|i| ap[*i].clone())
                .chain(pb.iter().map(|i| bq[*i].clone()))
                .collect();
            if seen.contains(&target) {
                continue;
            }
            seen.push(target.clone());
            found.extend(match_target(index, theorem, &slots, target)?);
        }
    }
    Ok(found)
}

/// A function of the theorem's family in the lattice of the target: its slots
/// (in the order of the theorem's) and its value.
struct Point {
    slots: Vec<Basic>,
    value: Basic,
    distance: i64,
}

fn excess(ap: &[Basic], bq: &[Basic]) -> R {
    expand_default(&(ex(add(bq)) - add(ap)).get()?)
}

fn terminates(ap: &[Basic]) -> bool {
    ap.iter().any(vanishing)
}

/// The sum of the distances of the slots from the target's; `None` where one is
/// not an integer (a shift of a symbol which moves a parameter by a fraction:
/// Gauss's second theorem with `a + 1` has `c + 1/2`).
fn distance(slots: &[Basic], target: &[Basic]) -> PolyResult<Option<i64>> {
    let mut total: i64 = 0;
    for (x, y) in slots.iter().zip(target) {
        match integer(ex(x) - y)? {
            Some(k) => total += k.abs(),
            None => return Ok(None),
        }
    }
    Ok(Some(total))
}

/// The points of the theorem's family within `radius` shifts of its symbols,
/// valid where the target is: finite values, no lower parameter a nonpositive
/// integer, no upper one zero and, at 1, an excess at least the target's (or a
/// terminating series); nearest first (`_points`).
fn points(theorem: &Theorem, found: &Match, radius: i64) -> PolyResult<Vec<Point>> {
    let p: usize = theorem.ap.len();
    let movable: Vec<&Basic> = theorem.symbols.iter().filter(|s| !theorem.fixed.contains(s)).collect();
    let target_excess: Basic = excess(&found.target[..p], &found.target[p..])?;
    let at_one: bool = theorem.z0 == Basic::one();
    let slots_of: Vec<Basic> = theorem.slots();
    let mut points: Vec<Point> = Vec::new();
    for shifts in shifts_within(radius, movable.len()) {
        crate::timeout::check()?;
        let mut rule: Rule = found.values.clone();
        for (s, shift) in movable.iter().zip(shifts) {
            rule.insert((*s).clone(), (ex(&found.values[*s]) + shift).get()?);
        }
        let slots: Vec<Basic> = slots_of
            .iter()
            .map(|slot| expand_default(&xreplace_evaluated(slot, &rule)?))
            .collect::<PolyResult<_>>()?;
        let Some(distance) = distance(&slots, &found.target)? else {
            continue;
        };
        let (ap, bq) = slots.split_at(p);
        if bq.iter().any(vanishing) || ap.contains(&Basic::zero()) {
            continue;
        }
        if at_one && !terminates(ap) {
            let own: Basic = excess(ap, bq)?;
            let Some(gain) = integer(ex(&own) - &target_excess)? else {
                continue;
            };
            if gain < 0 && !(is_number(&own) && is_true(&re(&own)?, Predicate::positive)) {
                continue;
            }
        }
        let value: Basic = xreplace_evaluated(&theorem.value, &rule)?;
        if is_infinite(&value) {
            continue;
        }
        points.push(Point { slots, value, distance });
    }
    points.sort_by_key(|point| point.distance);
    Ok(points)
}

/// The matrix `M` of `theta*B = M*B` for `B = (F, theta*F, ...)` and `F =
/// hyper(ap, bq, z)` (the companion matrix of the hypergeometric equation, as
/// `Formula::from_closed_form` builds it) (`_companion`).
fn companion(ap: &[Basic], bq: &[Basic], z: &Basic) -> PolyResult<ExprMatrix> {
    let x: Basic = Dummy::new("x", &[]).0;
    let lower: Vec<Basic> = bq.iter().map(|b| (ex(&x) + b - 1).get()).collect::<PolyResult<_>>()?;
    let upper: Vec<Basic> = ap.iter().map(|a| (ex(&x) + a).get()).collect::<PolyResult<_>>()?;
    let product = crate::core::mul::mul;
    let equation: Basic = (ex(&x) * product(&lower) - ex(z) * product(&upper)).get()?;
    let poly: Poly = Poly::new(&equation, std::slice::from_ref(&x))?;
    let n: usize = (poly.degree(0)? - 1) as usize;
    let m: ExprMatrix = ExprMatrix::eye(n).col_insert(0, &ExprMatrix::zeros(n, 1))?;
    let coeffs: Vec<Basic> = poly.all_coeffs()?;
    let last: Vec<Basic> = coeffs[1..].iter().rev().cloned().collect();
    m.row_insert(n, &ExprMatrix::from_rows(&[last])?.neg()?.div(&coeffs[0])?)
}

/// The row `C` of rational functions of `z` with `F_target = C*B`, `B` the basis
/// of the origin; `None` when the shift operators fail (a parameter which
/// cancels) (`_row`).
fn row(target: &[Basic], origin: &[Basic], p: usize, z: &Basic, m: &ExprMatrix) -> PolyResult<Option<ExprMatrix>> {
    let mut first: Vec<Basic> = vec![Basic::zero(); m.rows];
    first[0] = Basic::one();
    let start: ExprMatrix = ExprMatrix::from_rows(&[first])?;
    if target == origin {
        return Ok(Some(start));
    }
    let shifted = || -> PolyResult<ExprMatrix> {
        let ops = devise_plan(
            &HyperFunction::new(&target[..p], &target[p..])?,
            &HyperFunction::new(&origin[..p], &origin[p..])?,
            z,
        )?;
        let derivative = derivative_operator(m, z);
        let simp = make_simp(z);
        let mut row: ExprMatrix = start.clone();
        for op in ops.iter().rev() {
            crate::timeout::check()?;
            // (each step in lowest terms: the rows of hyperexpand's plans, cancelled only inside the derivatives, grew
            // to minutes)
            row = op.apply_matrix(&row, &derivative)?.applyfunc(&|e| simp(e))?;
        }
        Ok(row)
    };
    match shifted() {
        Ok(row) => Ok(Some(row)),
        Err(PolyError::Value(_) | PolyError::ZeroDivision(_) | PolyError::Type(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The value at `z0` of the rational function `e` of `z` in lowest terms; `None`
/// at a pole (`_value_at`).
fn value_at(e: &Basic, z: &Basic, z0: &Basic) -> PolyResult<Option<Basic>> {
    let (numer, denom): (Basic, Basic) = as_numer_denom(&cancel(e, &[])?)?;
    let rule: Rule = HashMap::from([(z.clone(), z0.clone())]);
    let d0: Basic = expand_default(&xreplace_evaluated(&denom, &rule)?)?;
    if d0 == Basic::zero() || is_infinite(&d0) {
        return Ok(None);
    }
    (ex(xreplace_evaluated(&numer, &rule)) / d0).get().map(Some)
}

/// The value of the target of `found` from `r` points of the theorem's lattice
/// (module documentation) (`_contiguous`).
fn contiguous(theorem: &Theorem, found: &Match, radius: i64, reach: i64) -> PolyResult<Option<Basic>> {
    const TRIES: usize = 12;
    let p: usize = theorem.ap.len();
    let points: Vec<Point> = points(theorem, found, radius)?
        .into_iter()
        .filter(|point| point.distance <= reach)
        .collect();
    let Some(origin) = points.first() else {
        return Ok(None);
    };
    if origin.distance == 0 {
        return Ok(Some(origin.value.clone()));
    }
    let z: Basic = Dummy::new("z", &[]).0;
    let m: ExprMatrix = companion(&origin.slots[..p], &origin.slots[p..], &z)?.applyfunc(&|e| cancel(e, &[]))?;
    let r: usize = m.rows;
    let Some(target_row) = row(&found.target, &origin.slots, p, &z, &m)? else {
        return Ok(None);
    };
    let mut rows: HashMap<usize, Option<ExprMatrix>> = HashMap::new();
    'choices: for others in combinations(points.len().min(8), r - 1).into_iter().take(TRIES) {
        let mut chosen: Vec<usize> = vec![0];
        chosen.extend(others);
        let mut matrix_rows: Vec<Vec<Basic>> = Vec::new();
        for i in &chosen {
            if !rows.contains_key(i) {
                rows.insert(*i, row(&points[*i].slots, &origin.slots, p, &z, &m)?);
            }
            match &rows[i] {
                Some(own) => matrix_rows.push(own.row(0).to_vec()),
                None => continue 'choices,
            }
        }
        let k: ExprMatrix = ExprMatrix::from_rows(&matrix_rows)?;
        let det: Basic = cancel(&crate::matrices::linalg::det(&k)?, &[])?;
        if det == Basic::zero() {
            continue;
        }
        let adj: ExprMatrix = crate::matrices::linalg::adjugate(&k)?;
        let mut total: Basic = Basic::zero();
        for (j, i) in chosen.iter().enumerate() {
            let terms: Vec<Basic> = (0..r)
                .map(|k| (ex(target_row.at(0, k)) * adj.at(k, j)).get())
                .collect::<PolyResult<_>>()?;
            let w: Basic = (ex(add(&terms)) / &det).get()?;
            let Some(w0) = value_at(&w, &z, &theorem.z0)? else {
                continue 'choices;
            };
            total = (ex(total) + ex(w0) * &points[*i].value).get()?;
        }
        if !is_infinite(&total) {
            return Ok(Some(total));
        }
    }
    Ok(None)
}

/// A form of a function by a transformation: the factor, the parameters and the
/// argument.
type Transformed = (Basic, Vec<Basic>, Vec<Basic>, Basic);

/// The function itself and, for `2F1`, its forms by Euler's and Pfaff's
/// transformations (DLMF 15.8.1): prefactor, parameters and argument
/// (`_transforms`).
fn transforms(ap: &[Basic], bq: &[Basic], z0: &Basic) -> PolyResult<Vec<Transformed>> {
    let mut out: Vec<Transformed> = vec![(Basic::one(), ap.to_vec(), bq.to_vec(), z0.clone())];
    if let ([a, b], [c]) = (ap, bq) {
        if *z0 != Basic::one() {
            let expanded = |e: E| -> R { expand_default(&e.get()?) };
            let w: Basic = expanded(ex(z0) / (ex(z0) - 1))?;
            let base = || ex(1) - z0;
            let (ca, cb): (Basic, Basic) = (expanded(ex(c) - a)?, expanded(ex(c) - b)?);
            let lower: Vec<Basic> = vec![c.clone()];
            out.push((
                base().pow(-ex(a)).get()?,
                vec![a.clone(), cb.clone()],
                lower.clone(),
                w.clone(),
            ));
            out.push((base().pow(-ex(b)).get()?, vec![ca.clone(), b.clone()], lower.clone(), w));
            let exponent: Basic = expanded(ex(c) - a - b)?;
            out.push((base().pow(exponent).get()?, vec![ca, cb], lower, z0.clone()));
        }
    }
    Ok(out)
}

/// The value of `hyper(ap, bq, z)` at a special argument `z` by a summation
/// theorem or a contiguous version of one (module documentation); `None` when
/// none applies.
///
/// With symbolic parameters the closed form is the generic one; it may divide by
/// a polynomial in the parameters, and its zeros, where the generic form is
/// undefined, are `Piecewise` cases with the value there (by this function
/// again, or `hyperexpand`, or the function itself). The poles of gamma
/// functions are not cases: the closed form is undefined there (`nan`), as
/// Gauss's theorem itself (`docs/conventions.md`).
///
/// The theorems themselves are tried first; the contiguous versions, which need
/// the rational functions of the shift operators, have a sixth of the time limit
/// of the settings, and are not tried for a `3F2` with symbolic parameters (its
/// rows over the field of the parameters take minutes). At `z = 1` a function
/// with numerical parameters whose series diverges has no value (`None`).
pub fn special_value(ap: &[Basic], bq: &[Basic], z: &Basic) -> PolyResult<Option<Basic>> {
    special_value_at(ap, bq, z, 0)
}

fn special_value_at(ap: &[Basic], bq: &[Basic], z: &Basic, depth: usize) -> PolyResult<Option<Basic>> {
    let expanded = |list: &[Basic]| -> PolyResult<Vec<Basic>> { list.iter().map(expand_default).collect() };
    let (aps, bqs): (Vec<Basic>, Vec<Basic>) = (expanded(ap)?, expanded(bq)?);
    let z0: Basic = crate::functions::elementary::polar::unpolarify(z, false)?;
    if !z0.free_symbols().is_empty() {
        return Ok(None);
    }
    let (p, q) = (aps.len(), bqs.len());
    let at_one: bool = z0 == Basic::one();
    if !((p == 2 && q == 1) || (p == q + 1 && at_one && p >= 3)) {
        return Ok(None);
    }
    if at_one && !terminates(&aps) {
        let excess: Basic = excess(&aps, &bqs)?;
        if is_number(&excess) && !is_true(&re(&excess)?, Predicate::positive) {
            return Ok(None);
        }
    }
    let symbolic: bool = aps.iter().chain(&bqs).any(|e| !e.free_symbols().is_empty());
    if at_one && !symbolic {
        let ordered = |list: &[Basic]| crate::core::sorting::ordered(list.to_vec());
        let (upper, lower): (Vec<Basic>, Vec<Basic>) = (ordered(&aps), ordered(&bqs));
        if let Some((_, _, constant)) = special_constants()?
            .into_iter()
            .find(|(known_upper, known_lower, _)| *known_upper == upper && *known_lower == lower)
        {
            return Ok(Some(constant));
        }
    }
    let theorems: Rc<Vec<Theorem>> = summation_theorems()?;
    let mut found: Vec<(Basic, Match)> = Vec::new();
    for (prefactor, tap, tbq, w) in transforms(&aps, &bqs, &z0)? {
        for (index, theorem) in theorems.iter().enumerate() {
            if theorem.ap.len() != p || theorem.bq.len() != q {
                continue;
            }
            if expand_default(&(ex(&theorem.z0) - &w).get()?)? != Basic::zero() {
                continue;
            }
            for own in matches(index, theorem, &tap, &tbq)? {
                if own.offsets.iter().all(|k| *k == 0) {
                    let value: Basic = xreplace_evaluated(&theorem.value, &own.values)?;
                    if !is_infinite(&value) {
                        let tidied: Basic = tidy(&(ex(&prefactor) * value).get()?)?;
                        if symbolic {
                            return with_cases(&tidied, &aps, &bqs, &z0, depth);
                        }
                        return Ok(Some(tidied));
                    }
                }
                found.push((prefactor.clone(), own));
            }
        }
    }
    if found.is_empty() || (symbolic && p >= 3) {
        // (the rows of the shift operators of 3F2 over a field of symbolic parameters took a minute each: only the
        // theorems themselves)
        return Ok(None);
    }
    let (radius, reach): (i64, i64) = if symbolic { (1, 3) } else { (2, 6) };
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 6.0);
    let result: Option<Basic> = crate::timeout::attempt_within(budget, || {
        for (prefactor, own) in &found {
            if let Some(value) = contiguous(&theorems[own.index], own, radius, reach)? {
                return tidy(&(ex(prefactor) * value).get()?).map(Some);
            }
        }
        Ok(None)
    })?
    .flatten();
    match result {
        Some(value) if symbolic => with_cases(&value, &aps, &bqs, &z0, depth),
        other => Ok(other),
    }
}

/// The free symbols in the order of their names.
fn sorted_symbols(e: &Basic) -> Vec<Basic> {
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().collect();
    symbols.sort_by_key(|s| s.to_string());
    symbols
}

/// `value` with `Piecewise` cases at the zeros of the polynomial factors of its
/// denominator ([`special_value`]); `None` when a factor is not linear with a
/// constant coefficient in one of its symbols (`_with_cases`).
fn with_cases(value: &Basic, ap: &[Basic], bq: &[Basic], z0: &Basic, depth: usize) -> PolyResult<Option<Basic>> {
    let (_, denom): (Basic, Basic) = as_numer_denom(value)?;
    let mut factors: Vec<Basic> = Vec::new();
    let parts: Vec<Basic> = if denom.is_mul() {
        denom.args().to_vec()
    } else {
        vec![denom]
    };
    for f in parts {
        let base: Basic = if f.is_pow() && integer_exponent(&f.args()[1]) {
            f.args()[0].clone()
        } else {
            f
        };
        let symbols: Vec<Basic> = sorted_symbols(&base);
        if symbols.is_empty() || polynomial_like(&base, &symbols, PolynomialKind::Polynomial) != Some(true) {
            continue;
        }
        for (g, _) in crate::polys::polytools::factor_list(&base, &[])?.1 {
            if !g.free_symbols().is_empty() && !factors.contains(&g) {
                factors.push(g);
            }
        }
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for g in factors {
        let mut solved: Option<(Basic, Basic)> = None;
        for symbol in sorted_symbols(&g) {
            let poly: Poly = Poly::new(&g, std::slice::from_ref(&symbol))?;
            if poly.degree(0)? == 1 {
                let leading: Basic = poly.nth(&[1])?;
                if leading.free_symbols().is_empty() {
                    let root: Basic = expand_default(&(-ex(poly.nth(&[0])) / leading).get()?)?;
                    solved = Some((symbol, root));
                    break;
                }
            }
        }
        let Some((symbol, root)) = solved else {
            return Ok(None);
        };
        let rule: Rule = HashMap::from([(symbol.clone(), root.clone())]);
        let there_of = |list: &[Basic]| -> PolyResult<Vec<Basic>> {
            list.iter()
                .map(|a| expand_default(&xreplace_evaluated(a, &rule)?))
                .collect()
        };
        let (sap, sbq): (Vec<Basic>, Vec<Basic>) = (there_of(ap)?, there_of(bq)?);
        if sbq.iter().any(vanishing) {
            continue;
        }
        let known: Option<Basic> = if depth < 2 {
            special_value_at(&sap, &sbq, z0, depth + 1)?
        } else {
            None
        };
        let there: Basic = match known {
            Some(there) => there,
            // (one symbol fewer: hyperexpand comes back here at most once per symbol)
            None => hyperexpand(
                &crate::functions::special::hyper::hyper(&sap, &sbq, z0)?,
                false,
                Rewrite::Default,
                None,
            )?,
        };
        cases.push((there, crate::core::relational::eq(&symbol, &root)?));
    }
    if cases.is_empty() {
        return Ok(Some(value.clone()));
    }
    cases.push((value.clone(), crate::core::logic::true_()));
    crate::functions::elementary::piecewise::piecewise(&cases).map(Some)
}

fn integer_exponent(e: &Basic) -> bool {
    e.as_rational().is_some_and(|r| r.is_int())
}

fn tidy(e: &Basic) -> R {
    let r: Basic = match super::gammasimp::gammasimp(e) {
        Ok(r) => r,
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_)) => return Ok(e.clone()),
        Err(err) => return Err(err),
    };
    if is_infinite(&r) {
        return Ok(e.clone());
    }
    super::powsimp::powsimp_default(&r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_orders_of_itertools() {
        assert_eq!(permutations(3)[..4], [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0]]);
        assert_eq!(combinations(4, 2), [[1, 2], [1, 3], [2, 3]]);
        assert_eq!(shifts_within(1, 2)[..4], [[-1, -1], [-1, 0], [-1, 1], [0, -1]]);
    }

    /// The examples of the docstrings: Kummer, Dixon, Bailey, a contiguous
    /// version of Kummer's.
    #[test]
    fn special_values() {
        let symbol = |n: &str| crate::core::symbol::Symbol::new(n, &[]).0;
        let (a, b): (Basic, Basic) = (symbol("a"), symbol("b"));
        let of = |ap: &[Basic], bq: &[Basic], z: Basic| special_value(ap, bq, &z).unwrap().unwrap().to_string();
        let lower: Basic = (ex(1) + &a - &b).get().unwrap();
        assert_eq!(
            of(&[a.clone(), b.clone()], &[lower], q(-1, 1)),
            "sqrt(pi)*gamma(a - b + 1)/(2**a*gamma(a/2 + 1/2)*gamma(a/2 - b + 1))"
        );
        assert_eq!(
            of(&[q(1, 2), q(1, 3), q(1, 4)], &[q(7, 6), q(5, 4)], q(1, 1)),
            "2**(2/3)*gamma(1/4)**2*gamma(1/3)/(48*gamma(11/12)**2)"
        );
        let other: Basic = (ex(1) - &a).get().unwrap();
        assert_eq!(
            of(&[a, other], &[q(3, 2)], q(1, 2)),
            "Piecewise((sqrt(2)*pi/4, Eq(a, 1/2)), ((sin(pi*a/2) - cos(pi*a/2))/(2*a - 1), True))"
        );
    }
}
