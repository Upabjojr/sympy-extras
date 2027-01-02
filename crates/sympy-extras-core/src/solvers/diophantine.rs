//! Port of `sympy_extras/solvers/diophantine.py`: polynomial Diophantine equations: the integer solutions of `f = 0`.
//!
//! The solver is a port of SymPy's `sympy/solvers/diophantine/diophantine.py`
//! (SymPy 1.14), typed and running on `core`, extended
//! where SymPy gives up or answers wrongly. `diophantine` factors the
//! polynomial, solves each factor according to its type
//! (`classify_diop`) and merges the solutions:
//!
//! * `linear`: `a1*x1 + ... + an*xn = c`, the general solution in the
//!   parameters `t_0, t_1, ...` (SymPy's reduction to equations in two
//!   unknowns);
//! * `univariate`: the integer roots;
//! * `binary_quadratic`: `A*x**2 + B*x*y + C*y**2 + D*x + E*y + F = 0`,
//!   all of its solutions: the hyperbolic and parabolic cases, a square
//!   discriminant by the factorisation `U*V = N` of the form (finitely
//!   many divisors, or the two lines when `N = 0`), and otherwise the
//!   reduction to `X**2 - D*Y**2 = N` (Lagrange, Matthews' and Robertson's
//!   algorithms: `diop_DN`, `cornacchia`, `PQa`), whose
//!   solutions are finitely many for `D < 0` and families
//!   `((r + s*sqrt(D))*(T + U*sqrt(D))**t + ...)/2` for `D > 0`;
//! * `homogeneous_ternary_quadratic` (and its `normal` form):
//!   `Q(x, y, z) = 0`, *every* solution, as the union of the families
//!   `k*(X(p, q), Y(p, q), Z(p, q))` of
//!   `cone_families` over all the integers
//!   `k, p, q` (SymPy returns one family, which misses solutions: `(3, 4,
//!   5)` of `x**2 + y**2 = z**2`); a form of determinant 0 (irreducible,
//!   so anisotropic on a plane) has the multiples of its kernel only;
//! * `general_pythagorean`: `a1**2*x1**2 + ... = an**2*xn**2`: in four
//!   unknowns the complete families of the quaternary cones of
//!   `diophantine_quadratic`; in five or more `NotImplementedError` (SymPy's
//!   family, still given by `diop_general_pythagorean`, covers every solution
//!   up to a rational factor only: `(1, 2, 2, 3)` is not one of its values);
//! * `general_sum_of_squares` and `general_sum_of_even_powers`: the
//!   representations of `k` by nonnegative values in increasing order, the
//!   others by `permute=True` (with the zeros, which SymPy forgets for the
//!   even powers: `x**4 + y**4 = 16`);
//! * `cubic_thue` and `binary_form` (new): `F(x, y) = m` for a binary
//!   form of degree `n >= 3`, solved by
//!   `thue` on an irreducible
//!   factor of degree at least 3, by a linear factor `G = d` (`d` a
//!   divisor of `m`) and the integer roots of `F - m` on that line, or by
//!   a definite quadratic factor; SymPy raises `NotImplementedError`.
//!
//! The inhomogeneous ternary and general quadratics, and the equations of
//! degree 3 or more in more than two unknowns (or not a form plus a constant
//! in two), raise `NotImplementedError`, as in SymPy.
//!
//! Behaviour decisions (also in `docs/conventions.md`):
//!
//! * the solutions are a `set` of tuples in the order of the unknowns
//!   sorted by `default_sort_key`, or of
//!   `syms` (all of them: SymPy put a reordering by a cycle of three
//!   unknowns in the wrong places);
//! * the parameters are integers named as in SymPy (`t`, `t_0, t_1,
//!   ...`, `n1, n2, ...` for the unknowns missing from a factor) and
//!   `k, p, q` for the cones; a name already taken by an unknown (of the
//!   whole equation, not only of the factor) gets an underscore appended;
//! * `permute=True` applies the changes of sign under which the
//!   polynomial is invariant (computed from its monomials: SymPy guessed them
//!   from the coefficients and permuted the sign of `x` in `x**2 + y**2 +
//!   x - 6`, so that `(-2, 0)` came out), and, for the sums of squares and
//!   of even powers, every signed permutation; both for each factor (on its
//!   own unknowns) and for the whole polynomial (SymPy looked at the
//!   unfactored polynomial only: `(x**4 + y**4 - 17)**2` lost `(2, 1)`);
//! * the assumptions on the unknowns (positive, odd, ...) remove the points
//!   which contradict them, also the images of `permute`; a sum of like
//!   powers is represented by an image of its sorted representative which
//!   keeps them (`x` odd in `x**4 + y**4 = 97`: `(3, 2)`, where SymPy
//!   found nothing); a family is removed only when one of its values
//!   contradicts them for every value of the parameters (its sign), and is
//!   otherwise kept whole: it may have instances which do not satisfy them
//!   (the families of a cone have a free sign: `d < 0` in `a**2 + b**2 +
//!   c**2 = d**2` keeps them);
//! * an equation without unknowns (`x - x`, an unevaluated `Eq(x, x)`)
//!   has the empty set, as in SymPy; a Boolean (`eq(x, x)`, which is
//!   `True`) or an inequality raises `TypeError`;
//! * `diop_solve` and the solvers of a type always return a set of
//!   tuples (SymPy returns a tuple for some types and a set for others);
//! * [`PQa`] gives the partial quotients of `(P + sqrt(D))/Q` also for
//!   `Q < 0` (SymPy's are wrong when `Q` divides `P + isqrt(D)`), while
//!   [`diop_DN`] keeps SymPy's recurrence, and so SymPy's fundamental
//!   solutions (the other choice gives the negatives of some of them);
//!   [`transformation_to_DN`] raises `ValueError` for a parabola with a
//!   linear term, which has no form `X**2 - D*Y**2 = N`;
//! * a denominator: the solutions of the numerator at which it is zero are
//!   dropped; the families are kept when it is not zero on all of them
//!   (values of the parameters where it vanishes are not excluded).
//!
//! The results are ordered sets ([`Solutions`]) where Python has sets; the
//! generators (`power_representation`, `partition`) call a function with each
//! tuple, which returns whether to go on.
//!
//! References
//! ==========
//!
//! 1. SymPy Development Team, `sympy/solvers/diophantine/diophantine.py`
//!    (SymPy 1.14) and the references of its docstrings.
//! 2. J. P. Robertson, *Solving the generalized Pell equation x**2 -
//!    D*y**2 = N*, 2004.
//! 3. K. Matthews, *Solving the Diophantine equation ax**2 + bxy + cy**2 +
//!    dx + ey + f = 0*, 2000.
//! 4. D. E. Knuth, *The Art of Computer Programming*, vol. 2, 4.5.3
//!    (continued fractions); G. Cornacchia, *Su di un metodo per la
//!    risoluzione in numeri interi dell'equazione ...*, 1908.

// ---------------------------------------------------------------------
// PORTED FROM SYMPY (through sympy_extras/solvers/diophantine.py):
// sympy/solvers/diophantine/diophantine.py (SymPy 1.14.0)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.
// Changes: strict typing, equations analysed into integer coefficient
// dictionaries, sets of tuples everywhere, complete cone families,
// a square discriminant by U*V = N, binary forms by Thue, fixed permute.
// ---------------------------------------------------------------------

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head, RelOp};
use crate::core::expr::{is, is_integer_class};
use crate::core::intfunc::{igcdex, integer_nthroot};
use crate::core::sorting::sort_key;
use crate::error::{value_error, PolyError, PolyResult};
use crate::ntheory::factor_::{divisors, factorint, perfect_power};
use crate::ntheory::generate::nextprime;
use crate::ntheory::primetest::{is_square, isprime, jacobi_symbol, powmod};
use crate::ntheory::quadratic_forms::pell_fundamental_solutions;
use crate::ntheory::residue_ntheory::{inverse_mod, sqrt_mod_all};
use crate::numbers::*;
use crate::orderedmap::OrderedMap;
use crate::polys::polytools::{factor_list, Poly};
use crate::solvers::conics::{cone_families, TernaryForm};
use crate::solvers::diophantine_exponential::{diop_exponential, has_exponential};
use crate::solvers::diophantine_quadratic;
use crate::solvers::diophantine_systems::solve_unsupported_equation;
use crate::solvers::thue_equation::thue;

type R = PolyResult<Basic>;

/// The exponents of the unknowns in a monomial.
pub type Exponents = Vec<u32>;
/// One value for each unknown.
pub type Solution = Vec<Basic>;
/// A set of solutions.
pub type Solutions = BTreeSet<Solution>;
/// The type of an equation: one of the constants of [`DIOP_KNOWN`].
pub type Kind = &'static str;

pub const LINEAR: Kind = "linear";
pub const UNIVARIATE: Kind = "univariate";
pub const BINARY_QUADRATIC: Kind = "binary_quadratic";
pub const INHOMOGENEOUS_TERNARY_QUADRATIC: Kind = "inhomogeneous_ternary_quadratic";
pub const HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL: Kind = "homogeneous_ternary_quadratic_normal";
pub const HOMOGENEOUS_TERNARY_QUADRATIC: Kind = "homogeneous_ternary_quadratic";
pub const INHOMOGENEOUS_GENERAL_QUADRATIC: Kind = "inhomogeneous_general_quadratic";
pub const HOMOGENEOUS_GENERAL_QUADRATIC: Kind = "homogeneous_general_quadratic";
pub const GENERAL_SUM_OF_SQUARES: Kind = "general_sum_of_squares";
pub const GENERAL_PYTHAGOREAN: Kind = "general_pythagorean";
pub const CUBIC_THUE: Kind = "cubic_thue";
pub const GENERAL_SUM_OF_EVEN_POWERS: Kind = "general_sum_of_even_powers";
pub const BINARY_FORM: Kind = "binary_form";

/// The types which are recognised, not all of them solved (`diop_known`).
pub const DIOP_KNOWN: [Kind; 13] = [
    LINEAR,
    UNIVARIATE,
    BINARY_QUADRATIC,
    INHOMOGENEOUS_TERNARY_QUADRATIC,
    HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL,
    HOMOGENEOUS_TERNARY_QUADRATIC,
    INHOMOGENEOUS_GENERAL_QUADRATIC,
    HOMOGENEOUS_GENERAL_QUADRATIC,
    GENERAL_SUM_OF_SQUARES,
    GENERAL_PYTHAGOREAN,
    CUBIC_THUE,
    GENERAL_SUM_OF_EVEN_POWERS,
    BINARY_FORM,
];

/// The bound of the search of units and elements of [`thue`] (its default in
/// Python).
const THUE_BOUND: i64 = 64;

/// The integer of an `Integer` node (`isinstance(e, Integer)` and `e.p`).
pub(crate) fn integer_of(e: &Basic) -> Option<Int> {
    if !is_integer_class(e) {
        return None;
    }
    e.as_rational().map(numer)
}

/// An integer symbol (`Symbol(name, integer=True)`).
pub(crate) fn integer_symbol(name: &str) -> Basic {
    crate::core::symbol::Symbol::new(name, &[(Predicate::integer, true)]).0
}

/// The name of a symbol.
pub(crate) fn name_of(s: &Basic) -> String {
    crate::core::symbol::Symbol(s.clone()).name().to_string()
}

/// `NotImplementedError(message)`.
pub(crate) fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}

/// An integer parameter named `name`, with underscores appended while an
/// unknown of the equation has the name (`_parameter`).
pub(crate) fn parameter(name: &str, avoid: &[Basic]) -> Basic {
    let taken: BTreeSet<String> = avoid.iter().map(name_of).collect();
    let mut name: String = name.to_string();
    while taken.contains(&name) {
        name.push('_');
    }
    integer_symbol(&name)
}

pub(crate) fn sign(a: &Int) -> i64 {
    if a.is_zero() {
        0
    } else if is_negative(a) {
        -1
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// the equation

/// A polynomial equation `f = 0` with integer coefficients analysed for its
/// type: the unknowns (sorted, or as given), the coefficients by the
/// exponents of the monomials, the total degree and the type (`kind`, one of
/// [`DIOP_KNOWN`], or `None`).
#[derive(Debug, Clone)]
pub struct DiophantineEquation {
    pub equation: Basic,
    pub symbols: Vec<Basic>,
    pub coefficients: OrderedMap<Exponents, Int>,
    pub dimension: usize,
    pub total_degree: u32,
    /// no constant term
    pub homogeneous: bool,
    /// no term of degree 1
    pub homogeneous_order: bool,
    pub kind: Option<Kind>,
}

/// The degree of a monomial.
pub(crate) fn degree_of(m: &[u32]) -> u32 {
    m.iter().sum()
}

impl DiophantineEquation {
    /// `DiophantineEquation(equation, symbols)`: `Value` for an equation
    /// without unknowns, `Type` for one which is not a polynomial with
    /// integer coefficients.
    pub fn new(equation: &Basic, symbols: Option<&[Basic]>) -> PolyResult<DiophantineEquation> {
        let expr: Basic = crate::core::function::expand_default(equation)?;
        let unknowns: Vec<Basic> = match symbols {
            Some(s) => s.to_vec(),
            None => sorted_unknowns(&expr),
        };
        if unknowns.is_empty() {
            return Err(value_error("equation should have 1 or more free symbols".to_string()));
        }
        let poly: Poly = match Poly::new(&expr, &unknowns) {
            Ok(p) => p,
            Err(PolyError::Polys(..)) => {
                return Err(PolyError::Type(
                    "Equation should be a polynomial with Rational coefficients.".to_string(),
                ))
            }
            Err(e) => return Err(e),
        };
        let mut coefficients: OrderedMap<Exponents, Int> = OrderedMap::new();
        for (monomial, c) in poly.terms()? {
            match integer_of(&c) {
                Some(p) => coefficients.insert(monomial, p),
                None => return Err(PolyError::Type("Coefficients should be Integers".to_string())),
            }
        }
        let n: usize = unknowns.len();
        let homogeneous_order: bool = !coefficients.keys().any(|m| degree_of(m) == 1);
        let mut result = DiophantineEquation {
            equation: expr,
            symbols: unknowns,
            dimension: n,
            total_degree: coefficients.keys().map(|m| degree_of(m)).max().unwrap_or(0),
            homogeneous: !coefficients.contains_key(&vec![0; n]),
            homogeneous_order,
            coefficients,
            kind: None,
        };
        result.kind = result.find_kind();
        Ok(result)
    }

    /// The exponents of `symbols[i]**e` (`_unit`).
    fn unit(&self, i: usize, e: u32) -> Exponents {
        (0..self.dimension).map(|j| if j == i { e } else { 0 }).collect()
    }

    /// The coefficient of the monomial with these exponents.
    pub fn coeff(&self, exponents: &[u32]) -> Int {
        self.coefficients.get(&exponents.to_vec()).cloned().unwrap_or(Int::ZERO)
    }

    /// The coefficient of `symbols[i]`.
    pub fn linear(&self, i: usize) -> Int {
        self.coeff(&self.unit(i, 1))
    }

    /// The coefficient of `symbols[i]**2`.
    pub fn square(&self, i: usize) -> Int {
        self.coeff(&self.unit(i, 2))
    }

    /// The coefficient of `symbols[i]*symbols[j]`, `i != j`.
    pub fn product(&self, i: usize, j: usize) -> Int {
        let exponents: Exponents = (0..self.dimension).map(|k| u32::from(k == i || k == j)).collect();
        self.coeff(&exponents)
    }

    /// The constant term.
    pub fn constant(&self) -> Int {
        self.coeff(&vec![0; self.dimension])
    }

    /// `_kind`.
    fn find_kind(&self) -> Option<Kind> {
        // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:classify_diop (the matches methods)
        let (d, n) = (self.total_degree, self.dimension);
        let nonconstant: Vec<&Exponents> = self.coefficients.keys().filter(|m| degree_of(m) != 0).collect();
        let largest = |m: &Exponents| m.iter().copied().max().unwrap_or(0);
        let is_one = |m: &Exponents| self.coefficients.get(m).is_some_and(|c| c.is_one());
        let cross: bool = nonconstant.iter().any(|m| m.iter().filter(|e| **e > 0).count() > 1);
        if d == 1 {
            return Some(LINEAR);
        }
        if n == 1 {
            return Some(UNIVARIATE);
        }
        if d == 2 && n == 2 {
            return Some(BINARY_QUADRATIC);
        }
        if d == 2 && n == 3 && self.homogeneous {
            if !self.homogeneous_order {
                return Some(INHOMOGENEOUS_TERNARY_QUADRATIC);
            }
            let squares: bool = nonconstant.iter().all(|m| largest(m) == 2);
            if nonconstant.len() == 3 && squares {
                return Some(HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL);
            }
            return Some(HOMOGENEOUS_TERNARY_QUADRATIC);
        }
        if d == 2 && n >= 3 {
            if !self.homogeneous_order || (cross && !self.homogeneous) {
                return Some(INHOMOGENEOUS_GENERAL_QUADRATIC);
            }
            if cross {
                return Some(HOMOGENEOUS_GENERAL_QUADRATIC);
            }
            if nonconstant.iter().all(|m| is_one(m)) {
                return Some(GENERAL_SUM_OF_SQUARES);
            }
            let total: i64 = self.coefficients.values().map(sign).sum();
            if self.coefficients.values().all(|c| is_square(&abs(c))) && total.unsigned_abs() as usize == n - 2 {
                return Some(GENERAL_PYTHAGOREAN);
            }
            return None;
        }
        if d == 3 && n == 2 {
            return Some(CUBIC_THUE);
        }
        if d > 3 && d % 2 == 0 && nonconstant.iter().all(|m| largest(m) == d && is_one(m)) {
            return Some(GENERAL_SUM_OF_EVEN_POWERS);
        }
        if n == 2 && d > 3 && nonconstant.iter().all(|m| degree_of(m) == d) {
            return Some(BINARY_FORM);
        }
        None
    }
}

/// The free symbols sorted by `default_sort_key`.
pub(crate) fn sorted_unknowns(e: &Basic) -> Vec<Basic> {
    let mut unknowns: Vec<Basic> = e.free_symbols().into_iter().collect();
    unknowns.sort_by_cached_key(sort_key);
    unknowns
}

/// The unknowns, the coefficients (by monomial, `1` for the constant) and
/// the type of `eq = 0`; `NotImplemented` for an equation of no known type.
pub fn classify_diop(eq: &Basic) -> PolyResult<(Vec<Basic>, Vec<(Basic, Int)>, Kind)> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:classify_diop
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    let kind: Kind = equation.kind.ok_or_else(unrecognized)?;
    let mut items: Vec<(&Exponents, &Int)> = equation.coefficients.iter().collect();
    items.sort_by_key(|(m, _)| (degree_of(m), m.iter().map(|e| -i64::from(*e)).collect::<Vec<i64>>()));
    let mut coefficients: Vec<(Basic, Int)> = Vec::new();
    for (m, c) in items {
        coefficients.push((monomial_expr(&equation.symbols, m)?, c.clone()));
    }
    Ok((equation.symbols.clone(), coefficients, kind))
}

fn unrecognized() -> PolyError {
    not_implemented(
        "This equation is not yet recognized or else has not been simplified sufficiently to put it in a form \
         recognized by diop_classify()."
            .to_string(),
    )
}

/// The product of the powers of the unknowns with these exponents.
pub(crate) fn monomial_expr(symbols: &[Basic], m: &[u32]) -> R {
    let mut factors: Vec<Basic> = Vec::new();
    for (s, e) in symbols.iter().zip(m) {
        if *e > 0 {
            factors.push(power(s, i64::from(*e))?);
        }
    }
    mul(&factors)
}

// ---------------------------------------------------------------------------
// small helpers

fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn power(b: &Basic, e: i64) -> R {
    crate::core::power::pow(b, &Basic::int(e))
}
fn integer(n: &Int) -> Basic {
    Basic::integer(n.clone())
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn is_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e)
}
fn is_even(n: &Int) -> bool {
    !bit(n, 0)
}
/// Whether `d` divides `n` (`n % d == 0`).
fn divides(d: &Int, n: &Int) -> bool {
    mod_floor(n, d).is_zero()
}
/// `n % m` for a small modulus.
fn residue(n: &Int, m: i64) -> i64 {
    i64::try_from(&mod_floor(n, &int(m))).expect("a small residue")
}
/// The positive divisors of `n` and their negatives, positive ones first.
fn signed_divisors(n: &Int) -> PolyResult<Vec<Int>> {
    let mut result: Vec<Int> = divisors(n)?;
    let negatives: Vec<Int> = result.iter().map(|d| -d).collect();
    result.extend(negatives);
    Ok(result)
}
fn nthroot(n: &Int, p: u64) -> PolyResult<(Int, bool)> {
    integer_nthroot(n, &Int::from(p))
}

/// The numbers divided by their greatest common divisor (`_remove_gcd`).
fn remove_gcd<const N: usize>(x: [Int; N]) -> [Int; N] {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_remove_gcd
    let g: Int = x.iter().fold(Int::ZERO, |g, i| gcd(&g, i));
    if g.is_zero() || g.is_one() {
        return x;
    }
    x.map(|i| div_floor(&i, &g))
}

/// `_rational_pq`.
fn rational_pq(a: &Int, b: &Int) -> (Int, Int) {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_rational_pq
    let [p, q] = remove_gcd([int(sign(b)) * a, abs(b)]);
    (p, q)
}

/// The largest `f` with `f**2` dividing `a` (`a != 0`).
pub fn square_factor(a: &Int) -> Int {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:square_factor
    let mut f: Int = Int::ONE;
    for (p, e) in factorint(&abs(a), None) {
        f *= p.pow((e / 2) as usize);
    }
    f
}

/// The residue of `a` modulo `m` in `(-m/2, m/2]` (`_symmetric_residue`).
fn symmetric_residue(a: &Int, m: &Int) -> Int {
    let a: Int = mod_floor(a, m);
    if a <= div_floor(m, &int(2)) {
        a
    } else {
        a - m
    }
}

/// No `-s` for a parameter `s` unless `s` is also a value (`(-t, 3*t)` is
/// written `(t, -3*t)`) (`_canonical_signs`).
pub(crate) fn canonical_signs(solution: Solution) -> PolyResult<Solution> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:DiophantineSolutionSet.add
    let mut values: Solution = solution;
    for i in 0..values.len() {
        let negated: Basic = crate::core::mul::neg(&values[i])?;
        if negated.is_symbol() && !values.contains(&negated) {
            let opposite: Basic = crate::core::mul::neg(&negated)?;
            values = values
                .iter()
                .map(|v| crate::core::subs::subs(v, &negated, &opposite))
                .collect::<PolyResult<Solution>>()?;
        }
    }
    Ok(values)
}

fn rational_expr(n: &Rat) -> R {
    Basic::rational(numer(n), denom(n))
}

// ---------------------------------------------------------------------------
// linear equations

/// The general solution `(x, y)` of `a*x + b*y = c` in the parameter `t` (a
/// particular solution without it), or `None`.
pub fn base_solution_linear(c: &Int, a: &Int, b: &Int, t: Option<&Basic>) -> PolyResult<Option<(Basic, Basic)>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:base_solution_linear
    let [x0, y0, hx, hy] = match base_solution(c, a, b) {
        Some(base) => base,
        None => return Ok(None),
    };
    Ok(Some(match t {
        None => (integer(&x0), integer(&y0)),
        Some(t) => (
            add(&[integer(&x0), mul(&[integer(&hx), t.clone()])?])?,
            add(&[integer(&y0), mul(&[integer(&hy), t.clone()])?])?,
        ),
    }))
}

/// `(x0, y0, hx, hy)` with the solutions `(x0 + hx*t, y0 + hy*t)` of `a*x +
/// b*y = c`, as SymPy writes them, or `None` (`_base_solution`).
fn base_solution(c: &Int, a: &Int, b: &Int) -> Option<[Int; 4]> {
    let [a, b, c] = remove_gcd([a.clone(), b.clone(), c.clone()]);
    let (mut x0, mut y0): (Int, Int) = (Int::ZERO, Int::ZERO);
    if !c.is_zero() {
        let (x, y, d) = igcdex(&abs(&a), &abs(&b));
        if !divides(&d, &c) {
            return None;
        }
        x0 = &c * x * int(sign(&a));
        y0 = &c * y * int(sign(&b));
    }
    let s: Int = if is_negative(&b) { -Int::ONE } else { Int::ONE };
    Some([x0, y0, &b * &s, -a * s])
}

/// An integer linear combination `constant + sum c_i*params[i]`
/// (`_Combination`).
#[derive(Debug, Clone)]
struct Combination {
    constant: Int,
    coefficients: BTreeMap<usize, Int>,
}

impl Combination {
    fn new(constant: Int, coefficients: &[(usize, Int)]) -> Combination {
        Combination {
            constant,
            coefficients: coefficients.iter().filter(|(_, c)| !c.is_zero()).cloned().collect(),
        }
    }

    fn plus(&self, other: &Combination) -> Combination {
        let mut coefficients: BTreeMap<usize, Int> = self.coefficients.clone();
        for (i, c) in &other.coefficients {
            *coefficients.entry(*i).or_insert(Int::ZERO) += c;
        }
        coefficients.retain(|_, c| !c.is_zero());
        Combination {
            constant: &self.constant + &other.constant,
            coefficients,
        }
    }

    /// `(coefficient, index)` of the terms as SymPy's `Add.make_args` lists
    /// them: the constant (`index` `None`) unless it is `0` and there are
    /// parameters, then the parameters.
    fn terms(&self) -> Vec<(Int, Option<usize>)> {
        let mut terms: Vec<(Int, Option<usize>)> = Vec::new();
        if !self.constant.is_zero() || self.coefficients.is_empty() {
            terms.push((self.constant.clone(), None));
        }
        terms.extend(self.coefficients.iter().map(|(i, c)| (c.clone(), Some(*i))));
        terms
    }

    fn expr(&self, params: &[Basic]) -> R {
        let mut terms: Vec<Basic> = vec![integer(&self.constant)];
        for (i, c) in &self.coefficients {
            terms.push(mul(&[integer(c), params[*i].clone()])?);
        }
        add(&terms)
    }
}

/// The general solution of `a[0]*x0 + ... + a[n-1]*x[n-1] = c` in the
/// parameters, or `None` (`_linear_solution`).
pub(crate) fn linear_solution(a: &[Int], c: &Int, params: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:Linear.solve
    let mut a: Vec<Int> = a.to_vec();
    let n: usize = a.len();
    if n == 1 {
        if a[0].is_zero() {
            return Err(crate::error::zero_division("integer division or modulo by zero"));
        }
        let (q, r) = div_mod_floor(c, &a[0]);
        return Ok(if r.is_zero() { Some(vec![integer(&q)]) } else { None });
    }
    let mut b: Vec<Int> = Vec::new();
    if n > 2 {
        b.push(gcd(&a[n - 2], &a[n - 1]));
        a[n - 2] = div_floor(&a[n - 2], &b[0]);
        a[n - 1] = div_floor(&a[n - 1], &b[0]);
        for i in (1..n - 2).rev() {
            let g: Int = gcd(&b[0], &a[i]);
            b[0] = div_floor(&b[0], &g);
            a[i] = div_floor(&a[i], &g);
            b.insert(0, g);
        }
    }
    b.push(a[n - 1].clone());
    let mut solutions: Vec<Combination> = Vec::new();
    let mut rest: Combination = Combination::new(c.clone(), &[]);
    for (ai, bi) in a.iter().zip(&b) {
        let mut tot_x: Combination = Combination::new(Int::ZERO, &[]);
        let mut tot_y: Combination = Combination::new(Int::ZERO, &[]);
        for (k, j) in rest.terms() {
            let [x0, y0, hx, hy] = match base_solution(&k, ai, bi) {
                Some(base) => base,
                None => return Ok(None),
            };
            match j {
                None => {
                    tot_x = tot_x.plus(&Combination::new(x0, &[(0, hx)]));
                    tot_y = tot_y.plus(&Combination::new(y0, &[(0, hy)]));
                }
                Some(j) => {
                    tot_x = tot_x.plus(&Combination::new(Int::ZERO, &[(j, x0), (j + 1, hx)]));
                    tot_y = tot_y.plus(&Combination::new(Int::ZERO, &[(j, y0), (j + 1, hy)]));
                }
            }
        }
        solutions.push(tot_x);
        rest = tot_y;
    }
    solutions.push(rest);
    solutions
        .iter()
        .map(|s| s.expr(params))
        .collect::<PolyResult<Vec<Basic>>>()
        .map(Some)
}

/// `_linear_parameters`.
fn linear_parameters(param: &Basic, count: usize, avoid: &[Basic]) -> Vec<Basic> {
    let name: String = name_of(param);
    (0..count)
        .map(|i| parameter(&format!("{}_{}", name, i), avoid))
        .collect()
}

/// `_solve_linear`.
fn solve_linear(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    let params: Vec<Basic> = linear_parameters(param, eq.dimension, &eq.symbols);
    let a: Vec<Int> = (0..eq.dimension).map(|i| eq.linear(i)).collect();
    let mut result: Solutions = Solutions::new();
    if let Some(values) = linear_solution(&a, &-eq.constant(), &params)? {
        result.insert(canonical_signs(values)?);
    }
    Ok(result)
}

/// `param`, or the integer symbol `t`.
pub(crate) fn parameter_or_t(param: Option<&Basic>) -> Basic {
    param.cloned().unwrap_or_else(|| integer_symbol("t"))
}

/// The general solution of a linear Diophantine equation in the parameters
/// `t_0, t_1, ...` (from `param`), or `None`.
pub fn diop_linear(eq: &Basic, param: Option<&Basic>) -> PolyResult<Option<Solution>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_linear
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    if equation.kind != Some(LINEAR) {
        return Err(value_error(format!("not a linear equation: {}", printed(eq))));
    }
    Ok(solve_linear(&equation, &parameter_or_t(param))?.into_iter().next())
}

/// The printed form of an expression in a message (`str`).
pub(crate) fn printed(e: &Basic) -> String {
    crate::core::printing::sstr(e)
}

// ---------------------------------------------------------------------------
// univariate equations

/// The integer roots of a polynomial in `x` with integer coefficients, from
/// its linear factors (`_integer_roots`).
pub(crate) fn integer_roots(expr: &Basic, x: &Basic) -> PolyResult<Vec<Int>> {
    let mut roots: Vec<Int> = Vec::new();
    let gens: [Basic; 1] = [x.clone()];
    for (factor, _) in factor_list(expr, &gens)?.1 {
        let coeffs: Vec<Basic> = Poly::new(&factor, &gens)?.all_coeffs()?;
        if coeffs.len() == 2 {
            if let (Some(a), Some(b)) = (integer_of(&coeffs[0]), integer_of(&coeffs[1])) {
                if divides(&a, &b) {
                    roots.push(div_floor(&-b, &a));
                }
            }
        }
    }
    roots.sort();
    Ok(roots)
}

/// `_solve_univariate`.
fn solve_univariate(eq: &DiophantineEquation) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:Univariate.solve
    let roots: Vec<Int> = integer_roots(&eq.equation, &eq.symbols[0])?;
    Ok(roots.iter().map(|r| vec![integer(r)]).collect())
}

// ---------------------------------------------------------------------------
// the generalised Pell equation x**2 - D*y**2 = N

/// The continued fraction of `(P_0 + sqrt(D))/Q_0`: the tuples `(P_i, Q_i,
/// a_i, A_i, B_i, G_i)` of the PQa algorithm (an infinite iterator); `Q_0`
/// must divide `D - P_0**2`.
///
/// The partial quotient `a_i` is the floor of `(P_i + sqrt(D))/Q_i` also for a
/// negative `Q_i` (SymPy takes that of `(P_i + isqrt(D))/Q_i`, which is one
/// more when `Q_i < 0` divides `P_i + isqrt(D)`: `PQa(3, 7, 2)` gave the
/// quotients `0, 2, -2, ...` instead of `0, 1, 1, 1, 2, 2, ...`,
/// sympy/sympy#32025 BQ4).
#[derive(Debug, Clone)]
pub struct PQa {
    /// `sqrt(D)` is irrational unless `D` is a square: then the floor of
    /// `(P + sqrt(D))/Q` for `Q < 0` is `floor((-P - sqrt(D))/|Q|) =
    /// floor((-P - isqrt(D) - 1)/|Q|)`.
    irrational: bool,
    root: Int,
    d: Int,
    p: Int,
    q: Int,
    a: [Int; 2],
    b: [Int; 2],
    g: [Int; 2],
}

impl PQa {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:PQa
    pub fn new(p_0: &Int, q_0: &Int, d: &Int) -> PQa {
        PQa::with_quotients(p_0, q_0, d, true)
    }

    /// [`PQa::new`]; with `exact` false the partial quotients are SymPy's
    /// `(P_i + isqrt(D))//Q_i`, which [`diop_DN_int`] keeps so that its
    /// fundamental solutions are SymPy's (the identity `G_i**2 - D*B_i**2 =
    /// (-1)**(i+1)*Q_(i+1)*Q_0` holds for any integer quotients, and the norms
    /// are checked there) (`_pqa`).
    fn with_quotients(p_0: &Int, q_0: &Int, d: &Int, exact: bool) -> PQa {
        let root: Int = isqrt(d);
        PQa {
            irrational: exact && &root * &root != *d,
            root,
            d: d.clone(),
            p: p_0.clone(),
            q: q_0.clone(),
            a: [Int::ONE, Int::ZERO],
            b: [Int::ZERO, Int::ONE],
            g: [q_0.clone(), -p_0],
        }
    }

    /// The next tuple (the iterator never ends).
    fn step(&mut self) -> PolyResult<[Int; 6]> {
        crate::timeout::check()?;
        if self.q.is_zero() {
            return Err(crate::error::zero_division("integer division or modulo by zero"));
        }
        let a_i: Int = if self.irrational && is_negative(&self.q) {
            div_floor(&(-&self.p - &self.root - Int::ONE), &-&self.q)
        } else {
            div_floor(&(&self.p + &self.root), &self.q)
        };
        for pair in [&mut self.a, &mut self.b, &mut self.g] {
            let next: Int = &a_i * &pair[0] + &pair[1];
            pair[1] = std::mem::replace(&mut pair[0], next);
        }
        let item: [Int; 6] = [
            self.p.clone(),
            self.q.clone(),
            a_i.clone(),
            self.a[0].clone(),
            self.b[0].clone(),
            self.g[0].clone(),
        ];
        self.p = &a_i * &self.q - &self.p;
        self.q = div_floor(&(&self.d - &self.p * &self.p), &self.q);
        Ok(item)
    }
}

impl Iterator for PQa {
    type Item = PolyResult<[Int; 6]>;

    fn next(&mut self) -> Option<PolyResult<[Int; 6]>> {
        Some(self.step())
    }
}

/// The number of terms of the continued fraction of `(p + sqrt(d))/q`, `d`
/// not a square: those before the period and one period (`len` of SymPy's
/// `continued_fraction_periodic` with the period counted term by term)
/// (`_continued_fraction_length`).
fn continued_fraction_length(p: &Int, q: &Int, d: &Int) -> PolyResult<usize> {
    let (mut p, mut q, mut d): (Int, Int, Int) = (p.clone(), q.clone(), d.clone());
    let mut positive: bool = true;
    if is_negative(&q) {
        p = -p;
        q = -q;
        positive = false;
    }
    if !divides(&q, &(&d - &p * &p)) {
        d *= &q * &q;
        p *= &q;
        q = &q * &q;
    }
    let root: Int = isqrt(&d);
    let mut seen: HashSet<(Int, Int)> = HashSet::new();
    while seen.insert((p.clone(), q.clone())) {
        crate::timeout::check()?;
        // the floor of (p + s*sqrt(d))/q for q > 0 and d not a square
        let a: Int = if positive {
            div_floor(&(&p + &root), &q)
        } else {
            div_floor(&(&p - &root - Int::ONE), &q)
        };
        p = a * &q - p;
        q = div_floor(&(&d - &p * &p), &q);
    }
    Ok(seen.len())
}

/// `_special_diop_DN`.
#[allow(non_snake_case)]
fn special_diop_DN(D: &Int, N: &Int) -> PolyResult<Vec<(Int, Int)>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_special_diop_DN
    let sqrt_d: Int = isqrt(D);
    let found: BTreeMap<Int, Int> = divisors(&square_factor(&abs(N)))?
        .into_iter()
        .map(|f| (div_floor(N, &(&f * &f)), f))
        .collect();
    let (mut p, mut q): (Int, Int) = (Int::ZERO, Int::ONE);
    let (mut g0, mut g1): (Int, Int) = (Int::ZERO, Int::ONE);
    let (mut b0, mut b1): (Int, Int) = (Int::ONE, Int::ZERO);
    let mut solutions: Vec<(Int, Int)> = Vec::new();
    loop {
        crate::timeout::check()?;
        for _ in 0..2 {
            let a: Int = div_floor(&(&p + &sqrt_d), &q);
            p = &a * &q - p;
            q = div_floor(&(D - &p * &p), &q);
            let g2: Int = &a * &g1 + g0;
            g0 = std::mem::replace(&mut g1, g2);
            let b2: Int = &a * &b1 + b0;
            b0 = std::mem::replace(&mut b1, b2);
            let s: Int = &g1 * &g1 - D * &b1 * &b1;
            if let Some(f) = found.get(&s) {
                solutions.push((f * &g1, f * &b1));
            }
        }
        if q.is_one() {
            break;
        }
    }
    Ok(solutions)
}

/// The fundamental solutions of `x**2 - D*y**2 = N` as integers (all of them
/// for `D < 0` or `D` a positive square), except for the equations with
/// infinitely many solutions not given by Pell's equation (`D = 0` or `D` a
/// square with `N = 0`) (`_diop_DN`).
#[allow(non_snake_case)]
pub(crate) fn diop_DN_int(D: &Int, N: &Int) -> PolyResult<Vec<(Int, Int)>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_DN
    let mut sol: Vec<(Int, Int)> = Vec::new();
    if is_negative(D) {
        if N.is_zero() {
            return Ok(vec![(Int::ZERO, Int::ZERO)]);
        }
        if is_negative(N) {
            return Ok(sol);
        }
        for d in divisors(&square_factor(N))? {
            for (x, y) in cornacchia(&Int::ONE, &-D, &div_floor(N, &(&d * &d)))? {
                sol.push((&d * &x, &d * &y));
                if *D == -Int::ONE {
                    sol.push((&d * &y, &d * &x));
                }
            }
        }
        return Ok(sol);
    }
    if D.is_zero() {
        return Err(value_error("x**2 = N has its own solutions".to_string()));
    }
    let (root, exact) = nthroot(D, 2)?;
    if exact {
        if N.is_zero() {
            return Err(value_error(
                "a square D and N = 0 have infinitely many solutions".to_string(),
            ));
        }
        // (x - root*y)*(x + root*y) = N: the factors differ by 2*root*y and their product is N, so 2*root*y <= |N| - 1
        // for N > 0 and <= |N| + 1 for N < 0 (the solutions with N < 0 were lost, sympy/sympy#32025 BQ3)
        let end: Int = div_floor(&(abs(N) - int(sign(N))), &(int(2) * &root)) + Int::ONE;
        let mut y: Int = Int::ZERO;
        while y < end {
            crate::timeout::check()?;
            let value: Int = D * &y * &y + N;
            if !is_negative(&value) {
                let (sq, ok) = nthroot(&value, 2)?;
                if ok {
                    sol.push((sq, y.clone()));
                }
            }
            y += Int::ONE;
        }
        return Ok(sol);
    }
    // task DA: a large D walks the period of sqrt(D) once (ntheory/quadratic_forms.py)
    if *D > int(1_000_000) && !N.is_zero() {
        return pell_fundamental_solutions(D, N);
    }
    let square: Int = N * N;
    if Int::ONE < square && square < *D {
        return special_diop_DN(D, N);
    }
    if N.is_zero() {
        return Ok(vec![(Int::ZERO, Int::ZERO)]);
    }
    if abs(N).is_one() {
        let mut pqa: PQa = PQa::with_quotients(&Int::ZERO, &Int::ONE, D, false);
        let [_, _, _, _, mut prev_b, mut prev_g] = pqa.step()?;
        let mut j: usize = 0;
        let mut last: (Int, Int) = loop {
            let [_, _, a, _, b, g] = pqa.step()?;
            if a == int(2) * &root {
                break (g, b);
            }
            prev_b = b;
            prev_g = g;
            j += 1;
        };
        if j % 2 == 1 {
            if N.is_one() {
                sol.push((prev_g, prev_b));
            }
            return Ok(sol);
        }
        if !N.is_one() {
            return Ok(vec![(prev_g, prev_b)]);
        }
        for _ in 0..j {
            let [_, _, _, _, b, g] = pqa.step()?;
            last = (g, b);
        }
        return Ok(vec![last]);
    }
    for f in divisors(&square_factor(N))? {
        let m: Int = div_floor(N, &(&f * &f));
        let am: Int = abs(&m);
        for sqm in sqrt_mod_all(D, &am)? {
            let z: Int = symmetric_residue(&sqm, &am);
            let mut pqa: PQa = PQa::with_quotients(&z, &am, D, false);
            let [_, _, _, _, mut prev_b, mut prev_g] = pqa.step()?;
            for _ in 1..continued_fraction_length(&z, &am, D)? {
                let [_, q, _, _, b, g] = pqa.step()?;
                if abs(&q).is_one() {
                    if &prev_g * &prev_g - D * &prev_b * &prev_b == m {
                        sol.push((&f * &prev_g, &f * &prev_b));
                    } else if let Some((s, t)) = diop_DN_int(D, &-Int::ONE)?.first() {
                        sol.push((&f * (&prev_g * s + &prev_b * D * t), &f * (&prev_g * t + &prev_b * s)));
                    }
                    break;
                }
                prev_b = b;
                prev_g = g;
            }
        }
    }
    Ok(sol)
}

/// The fundamental solutions of `x**2 - D*y**2 = N`: every solution for `D <
/// 0`, one of each class for `D > 0` not a square (the others are their
/// products with the powers of the least solution of `x**2 - D*y**2 = 1`),
/// and the families in `t` when there are infinitely many solutions
/// otherwise (`D = 0` or `N = 0` with `D` a square).
#[allow(non_snake_case)]
pub fn diop_DN(D: &Int, N: &Int, t: Option<&Basic>) -> PolyResult<Vec<(Basic, Basic)>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_DN
    let parameter: Basic = parameter_or_t(t);
    if D.is_zero() {
        if is_negative(N) {
            return Ok(Vec::new());
        }
        if N.is_zero() {
            return Ok(vec![(Basic::zero(), parameter)]);
        }
        let (root, exact) = nthroot(N, 2)?;
        return Ok(if exact {
            vec![(integer(&root), parameter)]
        } else {
            Vec::new()
        });
    }
    if *D > Int::ZERO && N.is_zero() && is_square(D) {
        return Ok(vec![(mul(&[integer(&isqrt(D)), parameter.clone()])?, parameter)]);
    }
    Ok(diop_DN_int(D, N)?
        .iter()
        .map(|(x, y)| (integer(x), integer(y)))
        .collect())
}

/// The solutions of `a*x**2 + b*y**2 = m` in positive integers... or with a
/// zero, `x, y` coprime (Cornacchia's algorithm); `a, b > 0`.
pub fn cornacchia(a: &Int, b: &Int, m: &Int) -> PolyResult<BTreeSet<(Int, Int)>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:cornacchia
    let mut sols: BTreeSet<(Int, Int)> = BTreeSet::new();
    if a + b > *m {
        if a.is_one() {
            let (s, exact) = nthroot(m, 2)?;
            if exact {
                sols.insert((s, Int::ZERO));
            }
            if a == b {
                return Ok(sols);
            }
        }
        if divides(b, m) {
            let (s, exact) = nthroot(&div_floor(m, b), 2)?;
            if exact {
                sols.insert((Int::ZERO, s));
            }
        }
        return Ok(sols);
    }
    if !gcd(a, m).is_one() {
        return Ok(sols);
    }
    let half: Int = div_floor(m, &int(2));
    for t in sqrt_mod_all(&(-b * inverse_mod(a, m)), m)? {
        if t < half {
            continue;
        }
        let (mut u, mut r): (Int, Int) = (m.clone(), t);
        let m1: Int = loop {
            let m1: Int = m - a * &r * &r;
            if m1 > Int::ZERO {
                break m1;
            }
            let next: Int = mod_floor(&u, &r);
            u = std::mem::replace(&mut r, next);
        };
        let (m1, rest) = div_mod_floor(&m1, b);
        if !rest.is_zero() {
            continue;
        }
        let (s, exact) = nthroot(&m1, 2)?;
        if exact {
            sols.insert(if a == b && r < s { (s, r) } else { (r, s) });
        }
    }
    Ok(sols)
}

/// The fundamental solutions of `x**2 - D*y**2 = N` by the brute force search
/// of Lagrange's bounds (one of each class), `D > 0` not a square.
#[allow(non_snake_case)]
pub fn diop_bf_DN(D: &Int, N: &Int, t: Option<&Basic>) -> PolyResult<Vec<(Basic, Basic)>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_bf_DN
    if *D <= Int::ZERO || is_square(D) || N.is_zero() || abs(N).is_one() {
        return diop_DN(D, N, t);
    }
    let u: Int = diop_DN_int(D, &Int::ONE)?
        .into_iter()
        .next()
        .ok_or_else(|| crate::error::arithmetic_error("no unit".to_string()))?
        .0;
    let two_d: Int = int(2) * D;
    let (first, end): (Int, Int) = if *N > Int::ONE {
        let top: Int = div_floor(&(N * (&u - Int::ONE)), &two_d);
        (Int::ZERO, nthroot(&top, 2)?.0 + Int::ONE)
    } else {
        let (mut low, exact) = nthroot(&div_floor(&-N, D), 2)?;
        if (!exact || !divides(D, N)) && &low * &low * D < -N {
            low += Int::ONE;
        }
        let top: Int = div_floor(&(-N * (&u + Int::ONE)), &two_d);
        (low, nthroot(&top, 2)?.0 + Int::ONE)
    };
    let mut sol: Vec<(Basic, Basic)> = Vec::new();
    let mut y: Int = first;
    while y < end {
        crate::timeout::check()?;
        let value: Int = N + D * &y * &y;
        if !is_negative(&value) {
            let (x, exact) = nthroot(&value, 2)?;
            if exact {
                sol.push((integer(&x), integer(&y)));
                if !equivalent(&x, &y, &-&x, &y, D, N) {
                    sol.push((integer(&-&x), integer(&y)));
                }
            }
        }
        y += Int::ONE;
    }
    Ok(sol)
}

/// `_equivalent`.
#[allow(non_snake_case)]
fn equivalent(u: &Int, v: &Int, r: &Int, s: &Int, D: &Int, N: &Int) -> bool {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:equivalent
    divides(N, &(u * r - D * v * s)) && divides(N, &(u * s - v * r))
}

// ---------------------------------------------------------------------------
// binary quadratic equations

type RatVector = [Rat; 2];
type RatMatrix = [[Rat; 2]; 2];

/// `_matmul`.
fn matmul(m: &RatMatrix, n: &RatMatrix) -> RatMatrix {
    std::array::from_fn(|i| std::array::from_fn(|j| &m[i][0] * &n[0][j] + &m[i][1] * &n[1][j]))
}

/// `_matvec`.
fn matvec(m: &RatMatrix, v: &RatVector) -> RatVector {
    std::array::from_fn(|i| &m[i][0] * &v[0] + &m[i][1] * &v[1])
}

/// `(P, Q)` with `(x, y) = P*(X, Y) + Q` taking `a*x**2 + b*x*y + c*y**2 +
/// d*x + e*y + f = 0` to `X**2 - D*Y**2 = N` (times a constant)
/// (`_transformation_to_DN`).
#[allow(non_snake_case)]
fn transformation_to_DN_int(coefficients: [Int; 6]) -> PolyResult<(RatMatrix, RatVector)> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_transformation_to_DN
    let [a, b, c, d, e, f] = remove_gcd(coefficients);
    let (one, zero): (Rat, Rat) = (Rat::ONE, Rat::ZERO);
    let zi: Int = Int::ZERO;
    if a.is_zero() {
        // SymPy divided by zero (sympy/sympy#32025 BQ5): x and y exchanged for c != 0, and x = u + v, y = u - v
        // for b*x*y + d*x + e*y + f, which is b*u**2 - b*v**2 + (d + e)*u + (d - e)*v + f
        if !c.is_zero() {
            let ([p0, p1], [q0, q1]) = transformation_to_DN_int([c, b, a, e, d, f])?;
            return Ok(([p1, p0], [q1, q0]));
        }
        if b.is_zero() {
            return Err(value_error("not a binary quadratic equation".to_string()));
        }
        let (P_1, Q_1) = transformation_to_DN_int([b.clone(), zi, -b, &d + &e, d - e, f])?;
        let rotation: RatMatrix = [[one.clone(), one.clone()], [one.clone(), -one]];
        return Ok((matmul(&rotation, &P_1), matvec(&rotation, &Q_1)));
    }
    if !b.is_zero() {
        let (B, C) = rational_pq(&(int(2) * &a), &b);
        let (A, T) = rational_pq(&a, &(&B * &B));
        let (A_0, B_0) = transformation_to_DN_int([
            &A * &B,
            zi,
            &B * (&c * &T - &A * &C * &C),
            &d * &T,
            &B * &e * &T - &d * &T * &C,
            &f * &T * &B,
        ])?;
        let M: RatMatrix = [
            [rat_from_parts(Int::ONE, B.clone()), rat_from_parts(-&C, B)],
            [zero, one],
        ];
        return Ok((matmul(&M, &A_0), matvec(&M, &B_0)));
    }
    if !d.is_zero() {
        let (B, C) = rational_pq(&(int(2) * &a), &d);
        let (A, T) = rational_pq(&a, &(&B * &B));
        let (A_0, B_0) =
            transformation_to_DN_int([A.clone(), zi.clone(), &c * &T, zi, &e * &T, &f * &T - &A * &C * &C])?;
        let M: RatMatrix = [[rat_from_parts(Int::ONE, B.clone()), zero.clone()], [zero, one]];
        let [v0, v1] = matvec(&M, &B_0);
        return Ok((matmul(&M, &A_0), [v0 - rat_from_parts(C, B), v1]));
    }
    if !e.is_zero() {
        if c.is_zero() {
            // a*x**2 + e*y + f: a parabola, no X**2 - D*Y**2 = N form (SymPy divided by zero)
            return Err(value_error(
                "a parabolic equation with a linear term has no form X**2 - D*Y**2 = N".to_string(),
            ));
        }
        let (B, C) = rational_pq(&(int(2) * &c), &e);
        let (A, T) = rational_pq(&c, &(&B * &B));
        let (A_0, B_0) =
            transformation_to_DN_int([&a * &T, zi.clone(), A.clone(), zi.clone(), zi, &f * &T - &A * &C * &C])?;
        let M: RatMatrix = [[one, zero.clone()], [zero, rat_from_parts(Int::ONE, B.clone())]];
        let [v0, v1] = matvec(&M, &B_0);
        return Ok((matmul(&M, &A_0), [v0, v1 - rat_from_parts(C, B)]));
    }
    Ok((
        [[rat_from_parts(Int::ONE, a), zero.clone()], [zero.clone(), one]],
        [zero.clone(), zero],
    ))
}

/// `(D, N)` of the equation `X**2 - D*Y**2 = N` to which
/// [`transformation_to_DN_int`] takes the quadratic (`_find_DN`).
#[allow(non_snake_case)]
fn find_DN_int(coefficients: &[Int; 6]) -> PolyResult<(Int, Int)> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_find_DN
    let ([[p11, p12], [p21, p22]], [q1, q2]) = transformation_to_DN_int(coefficients.clone())?;
    let [a, b, c, d, e, f]: [Rat; 6] = std::array::from_fn(|i| rat_from_int(&coefficients[i]));
    let form = |x: &Rat, y: &Rat| -> Rat { &a * x * x + &b * x * y + &c * y * y };
    let c_x2: Rat = form(&p11, &p21);
    let c_y2: Rat = form(&p12, &p22);
    let c1: Rat = form(&q1, &q2) + d * &q1 + e * &q2 + f;
    let (D, N): (Rat, Rat) = (-c_y2 / &c_x2, -c1 / c_x2);
    if !D.is_int() || !N.is_int() {
        return Err(value_error("the reduction to x**2 - D*y**2 = N failed".to_string()));
    }
    Ok((numer(&D), numer(&N)))
}

/// `_binary_coefficients`.
pub(crate) fn binary_coefficients(eq: &DiophantineEquation) -> [Int; 6] {
    [
        eq.coeff(&[2, 0]),
        eq.coeff(&[1, 1]),
        eq.coeff(&[0, 2]),
        eq.coeff(&[1, 0]),
        eq.coeff(&[0, 1]),
        eq.coeff(&[0, 0]),
    ]
}

/// The equation analysed; `Value` unless it is a binary quadratic one.
fn binary_quadratic_equation(eq: &Basic) -> PolyResult<DiophantineEquation> {
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    if equation.kind != Some(BINARY_QUADRATIC) {
        return Err(value_error(format!("not a binary quadratic equation: {}", printed(eq))));
    }
    Ok(equation)
}

/// The matrix `P` and the vector `Q` with `(x, y) = P*(X, Y) + Q` taking a
/// binary quadratic equation to `X**2 - D*Y**2 = N`.
///
/// Without `x**2` the unknowns are exchanged, and `b*x*y + d*x + e*y + f` is
/// first written in `x = u + v`, `y = u - v` (SymPy divided by zero). A
/// parabolic equation (`b**2 = 4*a*c`) whose linear part is not a multiple of
/// the square's has no such form: `Value`.
#[allow(non_snake_case)]
pub fn transformation_to_DN(eq: &Basic) -> PolyResult<(Vec<Vec<Basic>>, Vec<Basic>)> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:transformation_to_DN
    let equation: DiophantineEquation = binary_quadratic_equation(eq)?;
    let (P, Q) = transformation_to_DN_int(binary_coefficients(&equation))?;
    let row = |r: &RatVector| r.iter().map(rational_expr).collect::<PolyResult<Vec<Basic>>>();
    Ok((vec![row(&P[0])?, row(&P[1])?], row(&Q)?))
}

/// `(D, N)` of the equation `X**2 - D*Y**2 = N` equivalent to a binary
/// quadratic equation (see [`transformation_to_DN`]).
#[allow(non_snake_case)]
pub fn find_DN(eq: &Basic) -> PolyResult<(Int, Int)> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:find_DN
    find_DN_int(&binary_coefficients(&binary_quadratic_equation(eq)?))
}

/// The integer roots of `a*z**2 + b*z + c`, `a != 0`
/// (`_quadratic_integer_roots`).
fn quadratic_integer_roots(a: &Int, b: &Int, c: &Int) -> Vec<Int> {
    let disc: Int = b * b - int(4) * a * c;
    if !is_square(&disc) {
        return Vec::new();
    }
    let r: Int = isqrt(&disc);
    let double: Int = int(2) * a;
    let roots: BTreeSet<Int> = [-b + &r, -b - &r]
        .iter()
        .filter(|n| divides(&double, n))
        .map(|n| div_floor(n, &double))
        .collect();
    roots.into_iter().collect()
}

/// Pairs of values.
type Pairs = BTreeSet<(Basic, Basic)>;

/// Every solution of `A*x**2 + B*x*y + C*y**2 + D*x + E*y + F = 0` (degree
/// 2), with the parameter `t` for the families (`_binary_quadratic`).
#[allow(non_snake_case)]
pub(crate) fn binary_quadratic(coefficients: [Int; 6], t: &Basic) -> PolyResult<Pairs> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:BinaryQuadratic.solve
    let coefficients: [Int; 6] = remove_gcd(coefficients);
    let [A, B, C, D, E, F] = coefficients.clone();
    let swapped = || -> PolyResult<Pairs> {
        let other: [Int; 6] = [C.clone(), B.clone(), A.clone(), E.clone(), D.clone(), F.clone()];
        Ok(binary_quadratic(other, t)?.into_iter().map(|(u, v)| (v, u)).collect())
    };
    let mut result: Pairs = Pairs::new();
    let discr: Int = &B * &B - int(4) * &A * &C;
    if A.is_zero() && C.is_zero() && !B.is_zero() {
        let n: Int = &D * &E - &B * &F;
        if n.is_zero() {
            let (q, r) = div_mod_floor(&E, &B);
            if r.is_zero() {
                result.insert((integer(&-q), t.clone()));
            }
            let (q, r) = div_mod_floor(&D, &B);
            if r.is_zero() {
                result.insert((t.clone(), integer(&-q)));
            }
        } else {
            for d in signed_divisors(&n)? {
                let (x0, r) = div_mod_floor(&(&d - &E), &B);
                if !r.is_zero() {
                    continue;
                }
                let (q, r) = div_mod_floor(&n, &d);
                if !r.is_zero() {
                    continue;
                }
                let (y0, r) = div_mod_floor(&(q - &D), &B);
                if r.is_zero() {
                    result.insert((integer(&x0), integer(&y0)));
                }
            }
        }
    } else if discr.is_zero() {
        if A.is_zero() {
            return swapped();
        }
        let g: Int = int(sign(&A)) * gcd(&A, &C);
        let a: Int = div_floor(&A, &g);
        let c: Int = div_floor(&C, &g);
        let e: Int = int(sign(&B) * sign(&A));
        let sqa: Int = isqrt(&a);
        let sqc: Int = isqrt(&c);
        let k: Int = &e * &sqc * &D - &sqa * &E;
        let es: Int = &e * &sqc;
        if k.is_zero() {
            let t0: [Basic; 1] = [integer_symbol("t_0")];
            for root in quadratic_integer_roots(&(&sqa * &g), &D, &(&sqa * &F)) {
                if let Some(line) = linear_solution(&[sqa.clone(), es.clone()], &root, &t0)? {
                    result.insert((line[0].clone(), line[1].clone()));
                }
            }
        } else {
            let end: Int = abs(&k);
            let t2: Basic = power(t, 2)?;
            let mut z0: Int = Int::ZERO;
            while z0 < end {
                crate::timeout::check()?;
                let first: Int = &sqa * &g * &z0 * &z0 + &D * &z0 + &sqa * &F;
                let second: Int = &es * &g * &z0 * &z0 + &E * &z0 + &es * &F;
                if divides(&k, &first) && divides(&k, &second) {
                    let x: Basic = add(&[
                        mul(&[integer(&-(&es * &g * &k)), t2.clone()])?,
                        mul(&[integer(&-(&E + int(2) * &es * &g * &z0)), t.clone()])?,
                        integer(&-div_floor(&second, &k)),
                    ])?;
                    let y: Basic = add(&[
                        mul(&[integer(&(&sqa * &g * &k)), t2.clone()])?,
                        mul(&[integer(&(&D + int(2) * &sqa * &g * &z0)), t.clone()])?,
                        integer(&div_floor(&first, &k)),
                    ])?;
                    result.insert((x, y));
                }
                z0 += Int::ONE;
            }
        }
    } else if is_square(&discr) {
        if A.is_zero() {
            return swapped();
        }
        // 4*A*r**2*f = U*V - N with u = 2*A*x + (B + r)*y, v = 2*A*x + (B - r)*y,
        // U = r*u + b1, V = r*v + a1 (the form is the product of two linear factors)
        let r: Int = isqrt(&discr);
        let two_a: Int = int(2) * &A;
        let a1: Int = &D * (&r - &B) + &two_a * &E;
        let b1: Int = &D * (&B + &r) - &two_a * &E;
        let N: Int = &a1 * &b1 - &r * int(4) * &A * &F * &r;
        if !N.is_zero() {
            for U in signed_divisors(&N)? {
                let V: Int = div_floor(&N, &U);
                if !divides(&r, &(&U - &b1)) || !divides(&r, &(&V - &a1)) {
                    continue;
                }
                let (u, v): (Int, Int) = (div_floor(&(U - &b1), &r), div_floor(&(V - &a1), &r));
                let xn: Int = &u * (&r - &B) + &v * (&B + &r);
                let yn: Int = u - v;
                let (dx, dy): (Int, Int) = (int(4) * &A * &r, int(2) * &r);
                if divides(&dx, &xn) && divides(&dy, &yn) {
                    result.insert((integer(&div_floor(&xn, &dx)), integer(&div_floor(&yn, &dy))));
                }
            }
        } else {
            for (value, slope) in [(-&b1, &B + &r), (-&a1, &B - &r)] {
                if !divides(&r, &value) {
                    continue;
                }
                let target: Int = div_floor(&value, &r);
                if let Some(line) = linear_solution(&[two_a.clone(), slope], &target, std::slice::from_ref(t))? {
                    result.insert(canonical_line(line)?);
                }
            }
        }
    } else {
        let (P, Q) = transformation_to_DN_int(coefficients.clone())?;
        let (DD, N) = find_DN_int(&coefficients)?;
        let pell: Vec<(Int, Int)> = diop_DN_int(&DD, &N)?;
        let image = |x: &Int, y: &Int| -> RatVector {
            let [s0, s1] = matvec(&P, &[rat_from_int(x), rat_from_int(y)]);
            [s0 + &Q[0], s1 + &Q[1]]
        };
        if is_negative(&DD) {
            for (x0, y0) in &pell {
                for x in [-x0, x0.clone()] {
                    for y in [-y0, y0.clone()] {
                        let s: RatVector = image(&x, &y);
                        if s[0].is_int() && s[1].is_int() {
                            result.insert((integer(&numer(&s[0])), integer(&numer(&s[1]))));
                        }
                    }
                }
            }
        } else {
            let mut solutions: BTreeSet<(Int, Int)> = pell.iter().map(|(x, y)| (-x, -y)).collect();
            solutions.extend(pell);
            let (T, U) = diop_DN_int(&DD, &Int::ONE)?
                .into_iter()
                .next()
                .ok_or_else(|| crate::error::arithmetic_error("no unit".to_string()))?;
            let entries: [&Rat; 6] = [&P[0][0], &P[0][1], &P[1][0], &P[1][1], &Q[0], &Q[1]];
            if entries.iter().all(|v| v.is_int()) {
                for (X, Y) in &solutions {
                    result.insert(pell_family(&P, &Q, &DD, [X, Y], [&T, &U], t)?);
                }
            } else {
                let L: Int = entries.iter().fold(Int::ONE, |l, v| lcm(&l, &denom(v)));
                let mut k: usize = 1;
                let (mut T_k, mut U_k): (Int, Int) = (T.clone(), U.clone());
                while !divides(&L, &(&T_k - Int::ONE)) || !divides(&L, &U_k) {
                    crate::timeout::check()?;
                    let next: (Int, Int) = (&T_k * &T + &DD * &U_k * &U, &T_k * &U + &U_k * &T);
                    (T_k, U_k) = next;
                    k += 1;
                }
                for (X, Y) in solutions {
                    let (mut X, mut Y): (Int, Int) = (X, Y);
                    for _ in 0..k {
                        crate::timeout::check()?;
                        let s: RatVector = image(&X, &Y);
                        if s[0].is_int() && s[1].is_int() {
                            result.insert(pell_family(&P, &Q, &DD, [&X, &Y], [&T_k, &U_k], t)?);
                        }
                        let next: (Int, Int) = (&X * &T + &DD * &U * &Y, &X * &U + &Y * &T);
                        (X, Y) = next;
                    }
                }
            }
        }
    }
    Ok(result)
}

/// The points of a line with the signs of [`canonical_signs`] (`_line`).
fn canonical_line(line: Vec<Basic>) -> PolyResult<(Basic, Basic)> {
    let values: Solution = canonical_signs(line)?;
    Ok((values[0].clone(), values[1].clone()))
}

/// `P*(X_t, Y_t) + Q` for the solutions `X_t + Y_t*sqrt(D) = (X +
/// Y*sqrt(D))*(T + U*sqrt(D))**t` of `X**2 - D*Y**2 = N` (`_pell_family`).
#[allow(non_snake_case)]
fn pell_family(
    P: &RatMatrix,
    Q: &RatVector,
    D: &Int,
    point: [&Int; 2],
    unit: [&Int; 2],
    t: &Basic,
) -> PolyResult<(Basic, Basic)> {
    // X_t = ((X + Y*r)*u**t + (X - Y*r)*v**t)/2, Y_t = ((X + Y*r)*u**t -
    // (X - Y*r)*v**t)/(2*r) with r = sqrt(D), v the conjugate of u: each
    // coordinate is (a + b*r)*u**t + (a - b*r)*v**t + c, written expanded
    // without expanding the products (which is slow for long periods)
    let [X, Y] = point;
    let [T, U] = unit;
    let root: Basic = crate::core::power::pow(&integer(D), &Basic::rational(Int::ONE, int(2))?)?;
    let conjugate = |c: &Int| -> R {
        let base: Basic = add(&[integer(T), mul(&[integer(c), root.clone()])?])?;
        crate::core::power::pow(&base, t)
    };
    let u: Basic = conjugate(U)?;
    let v: Basic = conjugate(&-U)?;
    let half = |n: &Int, d: i64| rat_from_parts(n.clone(), int(d));
    let coordinate = |i: usize| -> R {
        let a: Rat = &P[i][0] * half(X, 2) + &P[i][1] * half(Y, 2);
        let b: Rat = &P[i][0] * half(Y, 2) + &P[i][1] * rat_from_parts(X.clone(), int(2) * D);
        let a_expr: Basic = rational_expr(&a)?;
        add(&[
            mul(&[a_expr.clone(), u.clone()])?,
            mul(&[rational_expr(&b)?, root.clone(), u.clone()])?,
            mul(&[a_expr, v.clone()])?,
            mul(&[rational_expr(&-b)?, root.clone(), v.clone()])?,
            rational_expr(&Q[i])?,
        ])
    };
    Ok((coordinate(0)?, coordinate(1)?))
}

/// `{(x, y) for x, y in pairs}` as solutions.
fn as_solutions(pairs: Pairs) -> Solutions {
    pairs.into_iter().map(|(x, y)| vec![x, y]).collect()
}

/// `_solve_binary_quadratic`.
fn solve_binary_quadratic(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    let t: Basic = parameter(&name_of(param), &eq.symbols);
    Ok(as_solutions(binary_quadratic(binary_coefficients(eq), &t)?))
}

/// Every solution of a binary quadratic equation, with the parameter `param`
/// (`t`) in the families.
pub fn diop_quadratic(eq: &Basic, param: Option<&Basic>) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_quadratic
    solve_binary_quadratic(&binary_quadratic_equation(eq)?, &parameter_or_t(param))
}

// ---------------------------------------------------------------------------
// homogeneous ternary quadratics

/// `_ternary_form`.
pub(crate) fn ternary_form(eq: &DiophantineEquation) -> TernaryForm {
    [
        eq.square(0),
        eq.square(1),
        eq.square(2),
        eq.product(0, 1),
        eq.product(0, 2),
        eq.product(1, 2),
    ]
}

/// A primitive integer vector spanning the kernel of the matrix of a form of
/// rank 2, or `None` for a form of another rank (`_kernel`).
fn kernel(form: &TernaryForm) -> Option<[Int; 3]> {
    let [a, b, c, d, e, f] = form;
    let two: Int = int(2);
    let rows: [[Int; 3]; 3] = [
        [&two * a, d.clone(), e.clone()],
        [d.clone(), &two * b, f.clone()],
        [e.clone(), f.clone(), &two * c],
    ];
    for i in 0..3 {
        for j in i + 1..3 {
            let (u, v): (&[Int; 3], &[Int; 3]) = (&rows[i], &rows[j]);
            let w: [Int; 3] = [
                &u[1] * &v[2] - &u[2] * &v[1],
                &u[2] * &v[0] - &u[0] * &v[2],
                &u[0] * &v[1] - &u[1] * &v[0],
            ];
            if w.iter().any(|x| !x.is_zero()) {
                let k: [Int; 3] = remove_gcd(w);
                let zero: bool = rows
                    .iter()
                    .all(|r| (&r[0] * &k[0] + &r[1] * &k[1] + &r[2] * &k[2]).is_zero());
                return if zero { Some(k) } else { None };
            }
        }
    }
    None
}

fn large_cone(eq: &Basic) -> PolyError {
    not_implemented(format!("the cone {} = 0 is too large or degenerate", printed(eq)))
}

/// A primitive zero of a form of rank 1, `c*L**2` (a vector orthogonal to a
/// row of its matrix), or `None` for another rank (`_plane_point`).
fn plane_point(form: &TernaryForm) -> Option<[Int; 3]> {
    let [a, b, c, d, e, f] = form;
    let two: Int = int(2);
    let rows: [[Int; 3]; 3] = [
        [&two * a, d.clone(), e.clone()],
        [d.clone(), &two * b, f.clone()],
        [e.clone(), f.clone(), &two * c],
    ];
    let r: &[Int; 3] = rows.iter().find(|r| r.iter().any(|x| !x.is_zero()))?;
    for s in &rows {
        for i in 0..3 {
            for j in 0..3 {
                if &r[i] * &s[j] != &r[j] * &s[i] {
                    return None;
                }
            }
        }
    }
    Some(if !r[0].is_zero() || !r[1].is_zero() {
        remove_gcd([r[1].clone(), -&r[0], Int::ZERO])
    } else {
        [1, 0, 0].map(int)
    })
}

/// The solutions of a quadratic form which is a product of rational linear
/// forms (or a multiple of the square of one), as the union of those of the
/// linear factors, the unknowns which a factor does not contain free; `None`
/// for an irreducible form (`_reducible_solutions`).
fn reducible_solutions(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Option<Solutions>> {
    let factors = factor_list(&eq.equation, &eq.symbols)?.1;
    // (fewer than two factors, counted with their multiplicities)
    if factors.len() < 2 && factors.iter().all(|(_, e)| *e == Basic::one()) {
        return Ok(None);
    }
    let mut result: Solutions = Solutions::new();
    for (factor, _) in &factors {
        let own: Vec<Basic> = eq.symbols.iter().filter(|v| factor.has(v)).cloned().collect();
        for solution in &solve_linear(&DiophantineEquation::new(factor, Some(&own))?, param)? {
            result.extend(merge(&eq.symbols, &own, solution));
        }
    }
    Ok(Some(result))
}

/// `_solve_ternary_quadratic`.
pub(crate) fn solve_ternary_quadratic(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    let form: TernaryForm = ternary_form(eq);
    let [k, p, q]: [Basic; 3] = ["k", "p", "q"].map(|name| parameter(name, &eq.symbols));
    let mut result: Solutions = Solutions::new();
    let families = match cone_families(&form) {
        Some(families) => families,
        None => {
            // a form of determinant 0 may be a pair of rational planes (x*y + x*z): their points, which the kernel
            // alone missed (diop_solve; diophantine factors first; found with sympy/sympy#32025 TQ7)
            if let Some(reducible) = reducible_solutions(eq, param)? {
                return Ok(reducible);
            }
            let kernel: [Int; 3] = kernel(&form).ok_or_else(|| large_cone(&eq.equation))?;
            // an irreducible form of rank 2 is anisotropic on a plane: its zeros are its kernel
            let line: Solution = kernel
                .iter()
                .map(|c| mul(&[integer(c), k.clone()]))
                .collect::<PolyResult<Solution>>()?;
            result.insert(line);
            return Ok(result);
        }
    };
    if families.is_empty() {
        result.insert(vec![Basic::zero(); 3]);
        return Ok(result);
    }
    for family in families {
        let mut values: Solution = Vec::new();
        for g in &family {
            let form_value: Basic = add(&[
                mul(&[integer(&g[0]), power(&p, 2)?])?,
                mul(&[integer(&g[1]), p.clone(), q.clone()])?,
                mul(&[integer(&g[2]), power(&q, 2)?])?,
            ])?;
            values.push(expand(&mul(&[k.clone(), form_value])?)?);
        }
        result.insert(values);
    }
    Ok(result)
}

/// A primitive solution other than `(0, 0, 0)` of a homogeneous ternary
/// quadratic equation, or `None` when there is none (all integers: SymPy
/// returned a free symbol for `x*y + x*z`).
pub fn diop_ternary_quadratic(eq: &Basic) -> PolyResult<Option<[Int; 3]>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_ternary_quadratic
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    if equation.kind != Some(HOMOGENEOUS_TERNARY_QUADRATIC)
        && equation.kind != Some(HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL)
    {
        return Err(value_error(format!(
            "not a homogeneous ternary quadratic equation: {}",
            printed(eq)
        )));
    }
    let form: TernaryForm = ternary_form(&equation);
    let families = match cone_families(&form) {
        Some(families) => families,
        None => {
            return kernel(&form)
                .or_else(|| plane_point(&form))
                .ok_or_else(|| large_cone(eq))
                .map(Some)
        }
    };
    for family in families {
        for (p, q) in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2)] {
            let v: [Int; 3] = std::array::from_fn(|i| {
                let g: &[Int; 3] = &family[i];
                &g[0] * int(p * p) + &g[1] * int(p * q) + &g[2] * int(q * q)
            });
            if v.iter().any(|x| !x.is_zero()) {
                // primitive, as SymPy's Holzer-reduced base solutions
                return Ok(Some(remove_gcd(v)));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// the general Pythagorean equation

/// `_solve_general_pythagorean`.
fn solve_general_pythagorean(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:GeneralPythagorean.solve
    let n: usize = eq.dimension;
    let mut coeff: Vec<Int> = (0..n).map(|i| eq.square(i)).collect();
    if sign(&coeff[0]) + sign(&coeff[1]) + sign(&coeff[2]) < 0 {
        coeff = coeff.iter().map(|c| -c).collect();
    }
    let index: usize = coeff.iter().rposition(is_negative).unwrap_or(0);
    let name: String = name_of(param);
    let m: Vec<Basic> = (1..n)
        .map(|i| parameter(&format!("{}{}", name, i), &eq.symbols))
        .collect();
    let squares: Vec<Basic> = m.iter().map(|m_i| power(m_i, 2)).collect::<PolyResult<Vec<Basic>>>()?;
    let ith: Basic = add(&squares)?;
    let last: &Basic = &m[n - 2];
    let mut sol: Vec<Basic> = vec![add(&[ith.clone(), mul(&[Basic::int(-2), power(last, 2)?])?])?];
    for m_i in m.iter().take(n - 2) {
        sol.push(mul(&[Basic::int(2), m_i.clone(), last.clone()])?);
    }
    sol.insert(index, ith);
    let mut ell: Int = Int::ONE;
    for (i, c) in coeff.iter().enumerate() {
        let s: Int = isqrt(&abs(c));
        let halved: bool = !(i == index || (index > 0 && i == 0) || (index == 0 && i == 1)) && is_even(&s);
        ell = lcm(&ell, &if halved { div_floor(&s, &int(2)) } else { s });
    }
    let mut values: Solution = Vec::new();
    for (v, c) in sol.iter().zip(&coeff) {
        let scale: Basic = Basic::rational(ell.clone(), isqrt(&abs(c)))?;
        values.push(expand(&mul(&[scale, v.clone()])?)?);
    }
    Ok([values].into_iter().collect())
}

/// SymPy's family of solutions of `a1**2*x1**2 + ... + a(n-1)**2*x(n-1)**2 =
/// an**2*xn**2` in the parameters `m1, m2, ...`; it covers every solution up
/// to a rational factor only (not `(1, 2, 2, 3)` of `a**2 + b**2 + c**2 =
/// d**2`, whose values `2*m1*m3, 2*m2*m3` are even), so that [`diophantine`]
/// does not return it: see [`crate::solvers::diophantine_quadratic`] for the
/// complete families in four unknowns.
pub fn diop_general_pythagorean(eq: &Basic, param: Option<&Basic>) -> PolyResult<Solution> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_general_pythagorean
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    if equation.kind != Some(GENERAL_PYTHAGOREAN) {
        return Err(value_error(format!(
            "not a general Pythagorean equation: {}",
            printed(eq)
        )));
    }
    let m: Basic = param
        .cloned()
        .unwrap_or_else(|| crate::core::symbol::Symbol::new("m", &[]).0);
    let solutions: Solutions = solve_general_pythagorean(&equation, &m)?;
    Ok(solutions.into_iter().next().expect("one family"))
}

// ---------------------------------------------------------------------------
// sums of squares and of powers

/// `(a, b)` with `a**2 + b**2 = p`, `a < b`, for a prime `p = 1` modulo 4;
/// `None` for another `p = 3` modulo 4 or even.
pub fn prime_as_sum_of_two_squares(p: &Int) -> PolyResult<Option<(Int, Int)>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:prime_as_sum_of_two_squares
    if residue(p, 4) != 1 {
        return Ok(None);
    }
    if !isprime(p) {
        return Err(value_error("p should be a prime number".to_string()));
    }
    let mut b: Int = if residue(p, 8) == 5 {
        int(2)
    } else if residue(p, 12) == 5 {
        int(3)
    } else if matches!(residue(p, 5), 2 | 3) {
        int(5)
    } else {
        let mut b: Int = int(7);
        while jacobi_symbol(&b, p)? == 1 {
            b = nextprime(&b);
        }
        b
    };
    b = powmod(&b, &div_floor(p, &int(4)), p);
    let mut a: Int = p.clone();
    while &b * &b > *p {
        let r: Int = mod_floor(&a, &b);
        a = std::mem::replace(&mut b, r);
    }
    Ok(Some((mod_floor(&a, &b), b)))
}

/// `(m, v)` with `n = m*d**v` and `d` not dividing `m` (`_remove`).
fn remove(n: &Int, d: i64) -> (Int, usize) {
    let d: Int = int(d);
    let mut n: Int = n.clone();
    let mut v: usize = 0;
    while !n.is_zero() && divides(&d, &n) {
        n = div_floor(&n, &d);
        v += 1;
    }
    (n, v)
}

fn no_representation(n: &Int) -> PolyError {
    crate::error::arithmetic_error(format!("no representation of {} found", n))
}

/// `(a, b, c)` with `a**2 + b**2 + c**2 = n`, `0 <= a <= b <= c`; `None` when
/// `n = 4**k*(8*m + 7)`.
pub fn sum_of_three_squares(n: &Int) -> PolyResult<Option<[Int; 3]>> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:sum_of_three_squares
    const SPECIAL: [(i64, [i64; 3]); 18] = [
        (1, [0, 0, 1]),
        (2, [0, 1, 1]),
        (3, [1, 1, 1]),
        (10, [0, 1, 3]),
        (34, [3, 3, 4]),
        (58, [0, 3, 7]),
        (85, [0, 6, 7]),
        (130, [0, 3, 11]),
        (214, [3, 6, 13]),
        (226, [8, 9, 9]),
        (370, [8, 9, 15]),
        (526, [6, 7, 21]),
        (706, [15, 15, 16]),
        (730, [0, 1, 27]),
        (1414, [6, 17, 33]),
        (1906, [13, 21, 36]),
        (2986, [21, 32, 39]),
        (9634, [56, 57, 57]),
    ];
    if is_negative(n) {
        return Err(value_error("n should be a non-negative integer".to_string()));
    }
    if n.is_zero() {
        return Ok(Some([Int::ZERO, Int::ZERO, Int::ZERO]));
    }
    let (n, e) = remove(n, 4);
    let v: Int = Int::ONE << e;
    if residue(&n, 8) == 7 {
        return Ok(None);
    }
    if let Some((_, values)) = SPECIAL.iter().find(|(k, _)| int(*k) == n) {
        return Ok(Some(values.map(|a| &v * int(a))));
    }
    let (mut s, exact) = nthroot(&n, 2)?;
    if exact {
        return Ok(Some([Int::ZERO, Int::ZERO, v * s]));
    }
    let three: bool = residue(&n, 8) == 3;
    if three {
        if is_even(&s) {
            s -= Int::ONE;
        }
    } else if is_even(&n) == is_even(&s) {
        s -= Int::ONE;
    }
    let mut x: Int = s;
    while !is_negative(&x) {
        crate::timeout::check()?;
        let mut rest: Int = &n - &x * &x;
        if three {
            rest = div_floor(&rest, &int(2));
        }
        if isprime(&rest) {
            if let Some((y, z)) = prime_as_sum_of_two_squares(&rest)? {
                let mut result: [Int; 3] = if three {
                    [&v * &x, &v * (&y + &z), &v * abs(&(&y - &z))]
                } else {
                    [&v * &x, &v * y, &v * z]
                };
                result.sort();
                return Ok(Some(result));
            }
        }
        x -= int(2);
    }
    Err(no_representation(&n))
}

/// `(a, b, c, d)` with `a**2 + b**2 + c**2 + d**2 = n`, sorted.
pub fn sum_of_four_squares(n: &Int) -> PolyResult<[Int; 4]> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:sum_of_four_squares
    if is_negative(n) {
        return Err(value_error("n should be a non-negative integer".to_string()));
    }
    if n.is_zero() {
        return Ok([Int::ZERO, Int::ZERO, Int::ZERO, Int::ZERO]);
    }
    let (n, e) = remove(n, 4);
    let v: Int = Int::ONE << e;
    let d: i64 = match residue(&n, 8) {
        7 => 2,
        2 | 6 => 1,
        _ => 0,
    };
    let n: Int = n - int(d * d);
    let [x, y, z] = sum_of_three_squares(&n)?.ok_or_else(|| no_representation(&n))?;
    let mut result: [Int; 4] = [&v * int(d), &v * x, &v * y, &v * z];
    result.sort();
    Ok(result)
}

/// The function called with each tuple of a generator: whether to go on.
pub type Visit<'a> = &'a mut dyn FnMut(Vec<Int>) -> PolyResult<bool>;

/// The partitions of `n` into `m` parts (any number when `m` is `None`) of at
/// least `least`, in increasing order, after `prefix`
/// (`_ordered_partitions`).
fn ordered_partitions(n: &Int, m: Option<usize>, least: &Int, prefix: &mut Vec<Int>, visit: Visit) -> PolyResult<bool> {
    crate::timeout::check()?;
    let last: Int = match m {
        None if n.is_zero() => return visit(prefix.clone()),
        Some(0) => return if n.is_zero() { visit(prefix.clone()) } else { Ok(true) },
        None => n.clone(),
        Some(m) => div_floor(n, &Int::from(m)),
    };
    let mut first: Int = least.clone();
    while first <= last {
        prefix.push(first.clone());
        let go_on: bool = ordered_partitions(&(n - &first), m.map(|m| m - 1), &first, prefix, visit)?;
        prefix.pop();
        if !go_on {
            return Ok(false);
        }
        first += Int::ONE;
    }
    Ok(true)
}

/// The partitions of `n` into `k` positive parts (any number when `k` is
/// `None`) in increasing order; with `zeros`, into at most `k` parts padded
/// with zeros.
pub fn partition(n: &Int, k: Option<usize>, zeros: bool, visit: Visit) -> PolyResult<bool> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:partition
    let k: usize = match k {
        Some(k) if zeros => k,
        _ => return ordered_partitions(n, k, &Int::ONE, &mut Vec::new(), visit),
    };
    for m in 1..=k {
        if !ordered_partitions(n, Some(m), &Int::ONE, &mut vec![Int::ZERO; k - m], visit)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `_can_do_sum_of_squares`.
fn can_do_sum_of_squares(n: &Int, k: usize) -> bool {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_can_do_sum_of_squares
    if k < 1 || is_negative(n) {
        return false;
    }
    if n.is_zero() {
        return true;
    }
    match k {
        1 => is_square(n),
        2 => factorint(n, None).iter().all(|(p, e)| residue(p, 4) != 3 || e % 2 == 0),
        3 => residue(&remove(n, 4).0, 8) != 7,
        _ => true,
    }
}

/// Whether `n` is one of the numbers.
fn is_one_of(n: &Int, values: &[i64]) -> bool {
    values.iter().any(|v| *n == int(*v))
}

/// The `k`-tuples of positive integers in increasing order whose `p`-th
/// powers add up to `n`; with `zeros`, also those with zeros (in front).
pub fn power_representation(n: &Int, p: u64, k: usize, zeros: bool, visit: Visit) -> PolyResult<bool> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:power_representation
    if is_negative(n) {
        if p % 2 == 1 {
            return power_representation(&-n, p, k, zeros, &mut |t| visit(t.iter().map(|i| -i).collect()));
        }
        return Ok(true);
    }
    if p < 1 || k < 1 {
        return Err(value_error(format!(
            "Expecting positive integers for `(p, k)`, but got `({}, {})`",
            p, k
        )));
    }
    if n.is_zero() {
        return if zeros { visit(vec![Int::ZERO; k]) } else { Ok(true) };
    }
    if k == 1 {
        if p == 1 || n.is_one() {
            return visit(vec![n.clone()]);
        }
        return match perfect_power(n) {
            Some((b, e)) if e % p == 0 => visit(vec![b.pow((e / p) as usize)]),
            _ => Ok(true),
        };
    }
    if p == 1 {
        return partition(n, Some(k), zeros, visit);
    }
    if p == 2 {
        if k == 3 {
            let (rest, e) = remove(n, 4);
            if e > 0 {
                let v: Int = Int::ONE << e;
                return power_representation(&rest, p, k, zeros, &mut |t| visit(t.iter().map(|i| i * &v).collect()));
            }
        }
        if !can_do_sum_of_squares(n, k) {
            return Ok(true);
        }
        if !zeros {
            let count: Int = Int::from(k);
            if *n > int(33) && k >= 5 && count <= *n && is_one_of(&(n - count), &[13, 10, 7, 5, 4, 2, 1]) {
                // Todd G. Will, "When Is n^2 a Sum of k Squares?"
                return Ok(true);
            }
            if k == 4 && (is_one_of(n, &[1, 3, 5, 9, 11, 17, 29, 41]) || is_one_of(&remove(n, 4).0, &[2, 6, 14])) {
                return Ok(true);
            }
            if k == 3 && is_one_of(n, &[1, 2, 5, 10, 13, 25, 37, 58, 85, 130]) {
                return Ok(true);
            }
        }
        if k == 2 && *n > int(2) && isprime(n) {
            return match prime_as_sum_of_two_squares(n)? {
                Some((a, b)) => visit(vec![a, b]),
                None => Ok(true),
            };
        }
    }
    if k == 2 && p > 2 {
        if let Some((b, e)) = perfect_power(n) {
            if e % p == 0 {
                // Fermat's last theorem: only the representations with a zero
                return if zeros {
                    visit(vec![Int::ZERO, b.pow((e / p) as usize)])
                } else {
                    Ok(true)
                };
            }
        }
    }
    if *n >= Int::from(k) {
        let a: Int = nthroot(&(n - Int::from(k - 1)), p)?.0;
        let mut reversed = |t: &[Int]| visit(t.iter().rev().cloned().collect());
        if !pow_rep_recursive(&a, k, n, &mut Vec::new(), p, &mut reversed)? {
            return Ok(false);
        }
    }
    if zeros {
        let a: Int = nthroot(n, p)?.0;
        for i in 1..k {
            let mut padded = |t: &[Int]| {
                let mut values: Vec<Int> = vec![Int::ZERO; k - i];
                values.extend(t.iter().rev().cloned());
                visit(values)
            };
            if !pow_rep_recursive(&a, i, n, &mut Vec::new(), p, &mut padded)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// `_pow_rep_recursive`.
fn pow_rep_recursive(
    n_i: &Int,
    k: usize,
    n_remaining: &Int,
    terms: &mut Vec<Int>,
    p: u64,
    visit: &mut dyn FnMut(&[Int]) -> PolyResult<bool>,
) -> PolyResult<bool> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:pow_rep_recursive
    if *n_i <= Int::ZERO || k == 0 || *n_remaining < Int::from(k) {
        return Ok(true);
    }
    if Int::from(k) * n_i.pow(p as usize) < *n_remaining {
        return Ok(true);
    }
    crate::timeout::check()?;
    if k == 1 {
        let (next_term, exact) = nthroot(n_remaining, p)?;
        if exact && next_term <= *n_i {
            terms.push(next_term);
            let go_on: PolyResult<bool> = visit(terms);
            terms.pop();
            return go_on;
        }
        return Ok(true);
    }
    let mut next_term: Int = Int::ONE;
    while next_term <= *n_i {
        let residual: Int = n_remaining - next_term.pow(p as usize);
        if is_negative(&residual) {
            break;
        }
        terms.push(next_term.clone());
        let go_on: bool = pow_rep_recursive(&next_term, k - 1, &residual, terms, p, visit)?;
        terms.pop();
        if !go_on {
            return Ok(false);
        }
        next_term += Int::ONE;
    }
    Ok(true)
}

/// The representations of `n` as a sum of `k` squares of positive integers
/// (and of zeros with `zeros`), each in increasing order.
pub fn sum_of_squares(n: &Int, k: usize, zeros: bool, visit: Visit) -> PolyResult<bool> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:sum_of_squares
    power_representation(n, 2, k, zeros, visit)
}

/// `_solve_sum_of_powers`.
fn solve_sum_of_powers(eq: &DiophantineEquation, p: u64, limit: Option<usize>) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:GeneralSumOfSquares.solve
    let n: Int = -eq.constant();
    let mut result: Solutions = Solutions::new();
    if is_negative(&n) || limit == Some(0) {
        return Ok(result);
    }
    let negative: Vec<bool> = eq
        .symbols
        .iter()
        .map(|s| is(s, Predicate::nonpositive) == Some(true))
        .collect();
    power_representation(&n, p, eq.dimension, true, &mut |t| {
        let values = t.iter().zip(&negative);
        result.insert(
            values
                .map(|(j, s)| if *s { integer(&-j) } else { integer(j) })
                .collect(),
        );
        Ok(limit.map_or(true, |l| result.len() < l))
    })?;
    Ok(result)
}

/// At most `limit` (all with `None`) of the solutions of `x1**2 + ... +
/// xn**2 = k` in nonnegative values in increasing order.
pub fn diop_general_sum_of_squares(eq: &Basic, limit: Option<usize>) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_general_sum_of_squares
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    if equation.kind != Some(GENERAL_SUM_OF_SQUARES) {
        return Err(value_error(format!("not a sum of squares: {}", printed(eq))));
    }
    solve_sum_of_powers(&equation, 2, limit)
}

/// At most `limit` (all with `None`) of the solutions of `x1**e + ... + xn**e
/// = k`, `e` even, in nonnegative values in increasing order, zeros included
/// (SymPy leaves out the solutions with a zero).
pub fn diop_general_sum_of_even_powers(eq: &Basic, limit: Option<usize>) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_general_sum_of_even_powers
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    if equation.kind != Some(GENERAL_SUM_OF_EVEN_POWERS) {
        return Err(value_error(format!("not a sum of even powers: {}", printed(eq))));
    }
    solve_sum_of_powers(&equation, u64::from(equation.total_degree), limit)
}

// ---------------------------------------------------------------------------
// binary forms F(x, y) = m of degree 3 or more

/// The type of an equation as Python prints it (`None` without one).
pub(crate) fn kind_name(eq: &DiophantineEquation) -> &'static str {
    eq.kind.unwrap_or("None")
}

/// `(F, m)` for `F(x, y) - m = 0`; `NotImplemented` when the terms which are
/// not constant do not all have the same degree (`_form_and_constant`).
fn form_and_constant(eq: &DiophantineEquation) -> PolyResult<(Basic, Int)> {
    let degrees: BTreeSet<u32> = eq
        .coefficients
        .keys()
        .map(|m| degree_of(m))
        .filter(|d| *d > 0)
        .collect();
    if degrees.len() != 1 {
        return Err(not_implemented(format!(
            "No solver has been written for {} with terms of degrees {:?}.",
            kind_name(eq),
            degrees.iter().collect::<Vec<&u32>>()
        )));
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (m, c) in eq.coefficients.iter() {
        if degree_of(m) > 0 {
            terms.push(mul(&[integer(c), monomial_expr(&eq.symbols, m)?])?);
        }
    }
    Ok((add(&terms)?, -eq.constant()))
}

/// The value of an expression in two unknowns at a point.
pub(crate) fn at_point(form: &Basic, symbols: &[Basic], point: (&Basic, &Basic)) -> R {
    crate::core::subs::subs_mapping(
        form,
        &[
            (symbols[0].clone(), point.0.clone()),
            (symbols[1].clone(), point.1.clone()),
        ],
    )
}

/// The solutions of `F(x, y) = m` with `a*x + b*y = d`
/// (`_integer_points_on_line`).
fn integer_points_on_line(
    form: &Basic,
    m: &Int,
    symbols: &[Basic],
    line: &[Int; 2],
    d: &Int,
    t: &Basic,
) -> PolyResult<Pairs> {
    let mut points: Pairs = Pairs::new();
    let line: Vec<Basic> = match linear_solution(line, d, std::slice::from_ref(t))? {
        Some(line) => line,
        None => return Ok(points),
    };
    let restricted: Basic = expand(&add(&[at_point(form, symbols, (&line[0], &line[1]))?, integer(&-m)])?)?;
    if restricted == Basic::zero() {
        points.insert(canonical_line(line)?);
        return Ok(points);
    }
    if !restricted.has(t) {
        return Ok(points);
    }
    for root in integer_roots(&restricted, t)? {
        let value: Basic = integer(&root);
        points.insert((
            crate::core::subs::subs(&line[0], t, &value)?,
            crate::core::subs::subs(&line[1], t, &value)?,
        ));
    }
    Ok(points)
}

/// `_check_point`.
fn check_point(form: &Basic, m: &Int, symbols: &[Basic], point: &(Basic, Basic)) -> PolyResult<bool> {
    let value: Basic = at_point(form, symbols, (&point.0, &point.1))?;
    Ok(expand(&add(&[value, integer(&-m)])?)? == Basic::zero())
}

/// The integer coefficient of a monomial of a form in two variables
/// (`_form_coefficient`).
fn form_coefficient(poly: &Poly, monomial: [u32; 2]) -> PolyResult<Int> {
    match integer_of(&poly.nth(&monomial)?) {
        Some(c) => Ok(c),
        None => Err(not_implemented(format!(
            "the form {} has coefficients which are not integers",
            printed(&poly.as_expr()?)
        ))),
    }
}

/// The coefficients of `x**2, x*y, y**2` of a quadratic form.
fn quadratic_coefficients(poly: &Poly) -> PolyResult<[Int; 3]> {
    Ok([
        form_coefficient(poly, [2, 0])?,
        form_coefficient(poly, [1, 1])?,
        form_coefficient(poly, [0, 2])?,
    ])
}

/// The solutions of `F(x, y) = m` for a binary form `F` of degree `n >= 3`
/// (`_solve_binary_form`).
fn solve_binary_form(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    let (form, m) = form_and_constant(eq)?;
    let symbols: &[Basic] = &eq.symbols;
    let t: Basic = parameter(&name_of(param), symbols);
    let (content, factors) = factor_list(&form, symbols)?;
    let content: Int = integer_of(&content)
        .ok_or_else(|| not_implemented(format!("the form {} has no integer content", printed(&form))))?;
    let mut polys: Vec<(Poly, u64)> = Vec::new();
    for (f, e) in &factors {
        let e: u64 = integer_of(e).and_then(|e| u64::try_from(&e).ok()).unwrap_or(1);
        polys.push((Poly::new(f, symbols)?, e));
    }
    let mut result: Pairs = Pairs::new();
    if m.is_zero() {
        // F = 0: the lines of its linear factors, (0, 0) otherwise
        result.insert((Basic::zero(), Basic::zero()));
        for (poly, _) in &polys {
            if poly.total_degree() == 1 {
                let line: [Int; 2] = [form_coefficient(poly, [1, 0])?, form_coefficient(poly, [0, 1])?];
                if let Some(points) = linear_solution(&line, &Int::ZERO, std::slice::from_ref(&t))? {
                    result.insert(canonical_line(points)?);
                }
            }
        }
        return Ok(as_solutions(result));
    }
    if !divides(&content, &m) {
        return Ok(Solutions::new());
    }
    let rest: Int = div_floor(&m, &content);
    let mut values: Vec<Int> = signed_divisors(&rest)?;
    values.sort();
    if let Some((p, _)) = polys.iter().find(|(p, _)| p.total_degree() == 1) {
        let line: [Int; 2] = [form_coefficient(p, [1, 0])?, form_coefficient(p, [0, 1])?];
        for d in &values {
            result.extend(integer_points_on_line(&form, &m, symbols, &line, d, &t)?);
        }
        return Ok(as_solutions(result));
    }
    if let Some((high, _)) = polys.iter().find(|(p, _)| p.total_degree() >= 3) {
        let factor: Basic = high.as_expr()?;
        for d in &values {
            for (x, y) in thue(&factor, d, &symbols[0], &symbols[1], THUE_BOUND)? {
                let point: (Basic, Basic) = (integer(&x), integer(&y));
                if check_point(&form, &m, symbols, &point)? {
                    result.insert(point);
                }
            }
        }
        return Ok(as_solutions(result));
    }
    let equation =
        |[a, b, c]: &[Int; 3], d: &Int| -> [Int; 6] { [a.clone(), b.clone(), c.clone(), Int::ZERO, Int::ZERO, -d] };
    for (q, _) in &polys {
        let abc: [Int; 3] = quadratic_coefficients(q)?;
        if is_negative(&(&abc[1] * &abc[1] - int(4) * &abc[0] * &abc[2])) {
            for d in &values {
                for candidate in binary_quadratic(equation(&abc, d), &t)? {
                    if check_point(&form, &m, symbols, &candidate)? {
                        result.insert(candidate);
                    }
                }
            }
            return Ok(as_solutions(result));
        }
    }
    if let [(q, e)] = polys.as_slice() {
        let abc: [Int; 3] = quadratic_coefficients(q)?;
        for d in &values {
            if d.pow(*e as usize) == rest {
                result.extend(binary_quadratic(equation(&abc, d), &t)?);
            }
        }
        return Ok(as_solutions(result));
    }
    Err(not_implemented(
        "No solver has been written for a product of indefinite binary quadratic forms.".to_string(),
    ))
}

// ---------------------------------------------------------------------------
// solving by type

/// The solutions of an equation of a known type, without factoring
/// (`_solve`).
pub(crate) fn solve(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_solve
    let kind: Option<Kind> = eq.kind;
    // task DA: the quadratics in three or more unknowns (solvers/diophantine_quadratic.py)
    if diophantine_quadratic::handles_quadratic(eq) {
        return diophantine_quadratic::solve_quadratic(eq, param);
    }
    // task DB: two unknowns with terms of several degrees (y**2 = x**3 + k, Runge's method, bounded curves,
    // shifted binary forms) go to diophantine_curves
    if eq.dimension == 2 && matches!(kind, None | Some(CUBIC_THUE) | Some(BINARY_FORM)) {
        let degrees: BTreeSet<u32> = eq
            .coefficients
            .keys()
            .map(|m| degree_of(m))
            .filter(|d| *d > 0)
            .collect();
        if degrees.len() > 1 {
            return super::diophantine_curves::solve_curve(eq, param);
        }
    }
    match kind {
        Some(LINEAR) => return solve_linear(eq, param),
        Some(BINARY_QUADRATIC) => return solve_binary_quadratic(eq, param),
        Some(HOMOGENEOUS_TERNARY_QUADRATIC) | Some(HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL) => {
            return solve_ternary_quadratic(eq, param)
        }
        Some(GENERAL_PYTHAGOREAN) => return solve_general_pythagorean(eq, param),
        Some(UNIVARIATE) => return solve_univariate(eq),
        Some(GENERAL_SUM_OF_SQUARES) => return solve_sum_of_powers(eq, 2, None),
        Some(GENERAL_SUM_OF_EVEN_POWERS) => return solve_sum_of_powers(eq, u64::from(eq.total_degree), None),
        Some(CUBIC_THUE) | Some(BINARY_FORM) => return solve_binary_form(eq, param),
        _ => {}
    }
    // task DA: no solution modulo a prime power proves that there is none
    if diophantine_quadratic::local_obstruction(eq)?.is_some() {
        return Ok(Solutions::new());
    }
    Err(not_implemented(format!(
        "No solver has been written for {}.",
        kind_name(eq)
    )))
}

/// The solutions of `eq = 0` by the solver of its type ([`classify_diop`]),
/// without factoring it (as SymPy's `diop_solve`, but always a set of
/// tuples).
pub fn diop_solve(eq: &Basic, param: Option<&Basic>) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_solve
    let equation: DiophantineEquation = DiophantineEquation::new(eq, None)?;
    if equation.kind.is_none() && equation.dimension != 2 {
        // task DB: two unknowns go to solve
        return Err(unrecognized());
    }
    solve(&equation, &parameter_or_t(param))
}

// ---------------------------------------------------------------------------
// diophantine

/// The tuples with the signs of the nonzero entries of `t` changed in every
/// way.
pub fn permute_signs(t: &[Int]) -> Vec<Vec<Int>> {
    let nonzero: Vec<usize> = (0..t.len()).filter(|&i| !t[i].is_zero()).collect();
    (0..1usize << nonzero.len())
        .map(|signs| {
            let mut values: Vec<Int> = t.to_vec();
            for (k, &i) in nonzero.iter().enumerate() {
                if signs >> k & 1 == 1 {
                    values[i] = -&values[i];
                }
            }
            values
        })
        .collect()
}

/// `itertools.permutations(t)`: by the positions, in lexicographic order.
pub(crate) fn permutations(t: &[Int]) -> Vec<Vec<Int>> {
    if t.is_empty() {
        return vec![Vec::new()];
    }
    let mut result: Vec<Vec<Int>> = Vec::new();
    for i in 0..t.len() {
        let mut others: Vec<Int> = t.to_vec();
        let first: Int = others.remove(i);
        for rest in permutations(&others) {
            let mut p: Vec<Int> = vec![first.clone()];
            p.extend(rest);
            result.push(p);
        }
    }
    result
}

/// The permutations of `t` with the signs of their nonzero entries changed
/// in every way, each tuple once. Two permutations which differ only in signs
/// (of `(1, -1)`: `(1, -1)` and `(-1, 1)`) have the same sign changes, so only
/// the first one is expanded (sympy/sympy#32079 UI5: `(1, -1)` gave 8 tuples,
/// 4 of them repeated).
pub fn signed_permutations(t: &[Int]) -> Vec<Vec<Int>> {
    let mut seen: HashSet<Vec<Int>> = HashSet::new();
    let mut result: Vec<Vec<Int>> = Vec::new();
    for p in permutations(t) {
        let magnitudes: Vec<Int> = p.iter().map(|v| if sign(v) < 0 { -v } else { v.clone() }).collect();
        if seen.insert(magnitudes) {
            result.extend(permute_signs(&p));
        }
    }
    result
}

/// Whether a value contradicts the assumptions on its unknown
/// (`_contradicts`).
pub(crate) fn contradicts(value: &Basic, symbol: &Basic) -> bool {
    let required = |p: Predicate| is(symbol, p) == Some(true);
    match integer_of(value) {
        None => [
            Predicate::positive,
            Predicate::negative,
            Predicate::nonnegative,
            Predicate::nonpositive,
        ]
        .into_iter()
        .any(|p| required(p) && is(value, p) == Some(false)),
        Some(v) => {
            let s: i64 = sign(&v);
            (required(Predicate::positive) && s <= 0)
                || (required(Predicate::negative) && s >= 0)
                || (required(Predicate::nonnegative) && s < 0)
                || (required(Predicate::nonpositive) && s > 0)
                || (required(Predicate::zero) && s != 0)
                || (required(Predicate::nonzero) && s == 0)
                || (required(Predicate::even) && bit(&v, 0))
                || (required(Predicate::odd) && !bit(&v, 0))
        }
    }
}

/// The changes of sign of the unknowns which leave the polynomial unchanged:
/// every monomial has an even exponent in the negated unknowns
/// (`_sign_symmetries`), as the unknowns to negate, those of the last unknowns
/// first (the order of `itertools.product`).
fn sign_symmetries(eq: &DiophantineEquation) -> Vec<Vec<bool>> {
    (0..1usize << eq.dimension)
        .map(|bits| {
            (0..eq.dimension)
                .rev()
                .map(|i| bits >> i & 1 == 1)
                .collect::<Vec<bool>>()
        })
        .filter(|negated| {
            eq.coefficients.keys().all(|m| {
                let odd: u32 = m.iter().zip(negated).filter(|(_, s)| **s).map(|(e, _)| *e).sum();
                odd % 2 == 0
            })
        })
        .collect()
}

/// Whether a value contradicts the assumptions on its unknown.
fn solution_contradicts(solution: &[Basic], var: &[Basic]) -> bool {
    solution
        .iter()
        .zip(var)
        .any(|(value, symbol)| contradicts(value, symbol))
}

/// A solution of a factor in its unknowns `var_t`, completed with the
/// parameters `n1, n2, ...` for the other unknowns; `None` when a value
/// contradicts the assumptions on its unknown (`_merge`).
fn merge(var: &[Basic], var_t: &[Basic], solution: &Solution) -> Option<Solution> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:merge_solution
    let mut values = solution.iter();
    let mut count: usize = 0;
    let mut merged: Solution = Vec::new();
    for v in var {
        if var_t.contains(v) {
            merged.push(values.next().expect("one value for each unknown").clone());
        } else {
            count += 1;
            merged.push(parameter(&format!("n{}", count), var));
        }
    }
    if solution_contradicts(&merged, var) {
        return None;
    }
    Some(merged)
}

/// Whether the equation is a sum of like powers, whose solutions are taken up
/// to signed permutations.
fn is_sum_of_like_powers(eq: &DiophantineEquation) -> bool {
    matches!(eq.kind, Some(GENERAL_SUM_OF_SQUARES) | Some(GENERAL_SUM_OF_EVEN_POWERS))
}

/// The solution of a factor first, then its other images under the changes of
/// sign which leave the factor unchanged and, for a sum of like powers, under
/// the signed permutations: solutions of the factor too (a family is left
/// alone) (`_images`).
fn images(equation: &DiophantineEquation, solution: &Solution) -> Vec<Solution> {
    let Some(ints) = solution.iter().map(integer_of).collect::<Option<Vec<Int>>>() else {
        return vec![solution.clone()];
    };
    let candidates: Vec<Vec<Int>> = if is_sum_of_like_powers(equation) {
        signed_permutations(&ints)
    } else {
        sign_symmetries(equation)
            .iter()
            .map(|change| {
                let pairs = change.iter().zip(&ints);
                pairs.map(|(s, v)| if *s { -v } else { v.clone() }).collect()
            })
            .collect()
    };
    let mut found: Vec<Solution> = vec![solution.clone()];
    let mut seen: HashSet<Vec<Int>> = HashSet::from([ints]);
    for c in candidates {
        if !seen.contains(&c) {
            found.push(c.iter().map(integer).collect());
            seen.insert(c);
        }
    }
    found
}

/// The solutions of a factor with their parameters renamed (underscores
/// appended) where an unknown of the whole equation has the name: the solver
/// of the factor only avoids the names of its own unknowns (`(d - 1)*(a**2 +
/// b**2 - p**2)` with `q` an unknown, and the cone parameter `q`, as SymPy's
/// sympy/sympy#32025 SD1) (`_renamed_parameters`).
fn renamed_parameters(solutions: Solutions, var: &[Basic]) -> Solutions {
    let taken: BTreeSet<String> = var.iter().map(name_of).collect();
    let mut parameters: Vec<Basic> = solutions
        .iter()
        .flatten()
        .flat_map(|value| value.free_symbols())
        .collect::<BTreeSet<Basic>>()
        .into_iter()
        .collect();
    parameters.sort_by_cached_key(sort_key);
    let clashes: Vec<&Basic> = parameters.iter().filter(|p| taken.contains(&name_of(p))).collect();
    if clashes.is_empty() {
        return solutions;
    }
    let mut names: BTreeSet<String> = taken;
    names.extend(parameters.iter().map(name_of));
    let mut mapping: HashMap<Basic, Basic> = HashMap::new();
    for p in clashes {
        let mut name: String = name_of(p);
        while names.contains(&name) {
            name.push('_');
        }
        mapping.insert(p.clone(), integer_symbol(&name));
        names.insert(name);
    }
    solutions
        .iter()
        .map(|s| s.iter().map(|value| value.xreplace(&mapping)).collect())
        .collect()
}

/// The depth-first search of [`keeping_assumptions`].
struct AssignmentSearch<'a> {
    symbols: &'a [Basic],
    /// the absolute values left with their multiplicities
    remaining: BTreeMap<Int, usize>,
    chosen: Vec<Int>,
    failed: HashSet<Vec<(Int, usize)>>,
}

impl AssignmentSearch<'_> {
    fn search(&mut self, i: usize) -> PolyResult<bool> {
        crate::timeout::check()?;
        if i == self.symbols.len() {
            return Ok(true);
        }
        let state: Vec<(Int, usize)> = self
            .remaining
            .iter()
            .filter(|(_, c)| **c > 0)
            .map(|(a, c)| (a.clone(), *c))
            .collect();
        if self.failed.contains(&state) {
            return Ok(false);
        }
        let mut values: Vec<Int> = state.iter().map(|(a, _)| a.clone()).collect();
        let negatives: Vec<Int> = values.iter().filter(|a| !a.is_zero()).map(|a| -a).collect();
        values.extend(negatives);
        for v in values {
            if contradicts(&integer(&v), &self.symbols[i]) {
                continue;
            }
            let size: Int = abs(&v);
            *self.remaining.entry(size.clone()).or_default() -= 1;
            self.chosen.push(v);
            if self.search(i + 1)? {
                return Ok(true);
            }
            self.chosen.pop();
            *self.remaining.entry(size).or_default() += 1;
        }
        self.failed.insert(state);
        Ok(false)
    }
}

/// A signed permutation of the integer values of a solution which keeps the
/// assumptions on the unknowns, or `None`: position by position the first
/// value which leaves a completion possible, the nonnegative ones in
/// increasing order before the negative ones (a depth-first search; the failed
/// sets of remaining values are remembered, so that it does not enumerate the
/// `n!*2**n` signed permutations) (`_keeping_assumptions`).
fn keeping_assumptions(solution: &Solution, symbols: &[Basic]) -> PolyResult<Option<Solution>> {
    let Some(ints) = solution.iter().map(integer_of).collect::<Option<Vec<Int>>>() else {
        return Ok(None);
    };
    let mut remaining: BTreeMap<Int, usize> = BTreeMap::new();
    for v in &ints {
        *remaining.entry(abs(v)).or_default() += 1;
    }
    let mut state = AssignmentSearch {
        symbols,
        remaining,
        chosen: Vec::new(),
        failed: HashSet::new(),
    };
    Ok(if state.search(0)? {
        Some(state.chosen.iter().map(integer).collect())
    } else {
        None
    })
}

/// The first image of a family under the changes of sign which leave the
/// factor unchanged whose values do not contradict the assumptions on the
/// unknowns, or `None` (`_signed_family`).
fn signed_family(
    equation: &DiophantineEquation,
    solution: &Solution,
    symbols: &[Basic],
) -> PolyResult<Option<Solution>> {
    for negated in sign_symmetries(equation) {
        let image: Solution = negated
            .iter()
            .zip(solution)
            .map(|(s, v)| {
                if *s {
                    expand(&mul(&[Basic::int(-1), v.clone()])?)
                } else {
                    Ok(v.clone())
                }
            })
            .collect::<PolyResult<_>>()?;
        if !solution_contradicts(&image, symbols) {
            return Ok(Some(image));
        }
    }
    Ok(None)
}

/// The factor of a product with the unknowns (`expr.as_independent(*var,
/// as_Add=False)[1]`).
fn dependent_part(expr: &Basic, var: &[Basic]) -> R {
    let depends = |e: &Basic| {
        let free: BTreeSet<Basic> = e.free_symbols();
        var.iter().any(|v| free.contains(v))
    };
    if !expr.is_mul() {
        return Ok(if depends(expr) || *expr == Basic::zero() {
            expr.clone()
        } else {
            Basic::one()
        });
    }
    let dependent: Vec<Basic> = expr.args().iter().filter(|a| depends(a)).cloned().collect();
    mul(&dependent)
}

/// The solutions of the polynomial equation `expr = 0` in the unknowns `var`
/// (`_numerator_solutions`).
fn numerator_solutions(expr: &Basic, var: &[Basic], param: &Basic, permute: bool) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diophantine
    let expr: Basic = crate::core::exprtools::factor_terms(expr, false, false, false, true)?;
    let expr: Basic = dependent_part(&expr, var)?;
    let mut sols: Solutions = Solutions::new();
    if is_number(&expr) {
        return Ok(sols);
    }
    let whole: DiophantineEquation = DiophantineEquation::new(&expr, Some(var))?;
    let terms: Vec<Basic> = if whole.kind == Some(GENERAL_SUM_OF_SQUARES) {
        // factoring such expressions may hang (SymPy)
        vec![whole.equation.clone()]
    } else {
        factor_list(&whole.equation, var)?
            .1
            .into_iter()
            .map(|(f, _)| f)
            .collect()
    };
    for base in &terms {
        let own: Vec<Basic> = var.iter().filter(|v| base.has(v)).cloned().collect();
        let equation: DiophantineEquation = DiophantineEquation::new(base, Some(&own))?;
        let solutions: Solutions = match solve(&equation, param) {
            Ok(solutions) => solutions,
            Err(PolyError::NotImplemented(message)) => {
                // task DD: a factor without a solver goes to the reduction of diophantine_systems (a bounded set
                // of real solutions, a product of polynomials equal to a constant), which is complete or None
                match solve_unsupported_equation(base, &own)? {
                    Some(reduced) => reduced,
                    None => return Err(PolyError::NotImplemented(message)),
                }
            }
            Err(e) => return Err(e),
        };
        let solutions: Solutions = renamed_parameters(solutions, var);
        // with permute, the images of every solution under the symmetries of its factor (SymPy looked at the
        // unfactored equation only, sympy/sympy#32025 SD3); without, a sum of like powers has one representative
        // of each set of signed permutations, replaced by one which keeps the assumptions on the unknowns when it
        // does not (SD4: x odd in x**4 + y**4 = 97 is (3, 2), not the representative (2, 3))
        // SymPy's general Pythagorean family covers the solutions up to a rational factor: a change of sign which
        // keeps the assumptions when the family does not (d < 0 in a**2 + b**2 + c**2 = d**2, as TQ2)
        for solution in &solutions {
            let candidates: Vec<Solution> = if permute {
                images(&equation, solution)
            } else {
                vec![solution.clone()]
            };
            let merged: Vec<Solution> = candidates.iter().filter_map(|image| merge(var, &own, image)).collect();
            if !merged.is_empty() {
                sols.extend(merged);
                continue;
            }
            let kept: Option<Solution> = if is_sum_of_like_powers(&equation) {
                keeping_assumptions(solution, &own)?
            } else if equation.kind == Some(GENERAL_PYTHAGOREAN) {
                signed_family(&equation, solution, &own)?
            } else {
                None
            };
            sols.extend(kept.and_then(|kept| merge(var, &own, &kept)));
        }
    }
    if sols.is_empty() && whole.constant().is_zero() {
        let null: Solution = vec![Basic::zero(); var.len()];
        if !solution_contradicts(&null, var) {
            sols.insert(null);
        }
    }
    if !permute {
        return Ok(sols);
    }
    let mut result: Solutions = Solutions::new();
    for sol in &sols {
        // the images under the symmetries of the whole polynomial too; they keep the assumptions on the unknowns
        // (positive ones stay positive, SD5)
        let kept = images(&whole, sol)
            .into_iter()
            .filter(|image| !solution_contradicts(image, var));
        result.extend(kept);
    }
    Ok(result)
}

/// The integer solutions of the polynomial equation `eq` (`eq = 0` for an
/// expression), a set of tuples of values in the order of the unknowns
/// sorted by `default_sort_key`, or of `syms`. The families of solutions
/// have integer parameters: `t` (from `param`), `t_0, t_1, ...` for the
/// linear factors, `n1, n2, ...` for the unknowns which a factor does not
/// contain, `k, p, q` for the cones. With `permute`, the changes of sign
/// under which each factor and the whole polynomial are invariant are applied
/// to the solutions (every signed permutation for the sums of squares and of
/// even powers). The assumptions on the unknowns remove the points which
/// contradict them, and the families whose values contradict them for every
/// value of the parameters; a sum of like powers is represented by a signed
/// permutation which keeps them.
///
/// `Type` for an equation which is not a polynomial with rational
/// coefficients (also a Boolean or an inequality), `NotImplemented` for a
/// factor of a type without a solver; an equation without unknowns has no
/// solution tuples (the empty set). See the module documentation for the types
/// and the differences with SymPy.
pub fn diophantine(eq: &Basic, param: Option<&Basic>, syms: Option<&[Basic]>, permute: bool) -> PolyResult<Solutions> {
    // PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diophantine
    let parameter: Basic = parameter_or_t(param);
    let expr: Basic = if matches!(eq.head(), Head::Relational(RelOp::Eq)) {
        add(&[eq.args()[0].clone(), mul(&[Basic::int(-1), eq.args()[1].clone()])?])?
    } else if crate::core::expr::is_expr(eq) {
        eq.clone()
    } else {
        // (`to_expr`)
        return Err(PolyError::Type(format!("{} is not an expression", printed(eq))));
    };
    let var: Vec<Basic> = sorted_unknowns(&expand(&expr)?);
    if let Some(syms) = syms {
        let order: Vec<Basic> = syms.iter().filter(|s| var.contains(s)).cloned().collect();
        if var.iter().any(|v| !order.contains(v)) {
            return Err(value_error(format!(
                "syms must contain every unknown of the equation: [{}]",
                var.iter().map(printed).collect::<Vec<String>>().join(", ")
            )));
        }
        if order != var {
            let position: Vec<usize> = order
                .iter()
                .map(|s| var.iter().position(|v| v == s).expect("an unknown"))
                .collect();
            let solutions: Solutions = diophantine(&expr, Some(&parameter), None, permute)?;
            return Ok(solutions
                .iter()
                .map(|s| position.iter().map(|i| s[*i].clone()).collect())
                .collect());
        }
    }
    // task DC: an unknown in an exponent (2**x + 3**y = 5**z, x**2 + 7 = 2**n)
    if has_exponential(&expr, &var) {
        return diop_exponential(&expr, &var);
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&expr)?;
    if is_number(&numerator) {
        return Ok(Solutions::new());
    }
    if !is_number(&denominator) {
        let mut result: Solutions = Solutions::new();
        for s in numerator_solutions(&numerator, &var, &parameter, permute)? {
            let pairs: Vec<(Basic, Basic)> = var.iter().cloned().zip(s.iter().cloned()).collect();
            if expand(&crate::core::subs::subs_mapping(&denominator, &pairs)?)? != Basic::zero() {
                result.insert(s);
            }
        }
        return Ok(result);
    }
    match Poly::new(&numerator, &var) {
        Ok(_) => {}
        Err(PolyError::Polys(..)) => {
            return Err(PolyError::Type(
                "Equation should be a polynomial with Rational coefficients.".to_string(),
            ))
        }
        Err(e) => return Err(e),
    }
    numerator_solutions(&numerator, &var, &parameter, permute)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(v: &[(i64, i64)]) -> Vec<(Int, Int)> {
        v.iter().map(|(a, b)| (int(*a), int(*b))).collect()
    }

    fn collected(f: impl Fn(Visit) -> PolyResult<bool>) -> Vec<Vec<i64>> {
        let mut out: Vec<Vec<i64>> = Vec::new();
        f(&mut |t| {
            out.push(t.iter().map(|v| i64::try_from(v).unwrap()).collect());
            Ok(true)
        })
        .unwrap();
        out
    }

    #[test]
    fn pell_equations() {
        let dn = |d: i64, n: i64| diop_DN_int(&int(d), &int(n)).unwrap();
        assert_eq!(dn(13, -4), pairs(&[(3, 1), (393, 109), (36, 10)]));
        assert_eq!(dn(986, 1), pairs(&[(49299, 1570)]));
        assert_eq!(dn(-1, 25), pairs(&[(4, 3), (3, 4), (5, 0), (0, 5)]));
        // short periods: sqrt(2) = [1; 2, 2, ...], sqrt(3) = [1; 1, 2, ...]
        assert_eq!(dn(2, 1), pairs(&[(3, 2)]));
        assert_eq!(dn(2, -1), pairs(&[(1, 1)]));
        assert_eq!(dn(3, 1), pairs(&[(2, 1)]));
        assert_eq!(dn(3, -1), pairs(&[]));
        assert_eq!(dn(5, 1), pairs(&[(9, 4)]));
        assert_eq!(dn(13, 1), pairs(&[(649, 180)]));
        let first: Vec<[Int; 6]> = PQa::new(&int(13), &int(4), &int(5))
            .take(4)
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(first[3], [2, 1, 4, 80, 21, 47].map(int));
        assert_eq!(
            cornacchia(&int(2), &int(3), &int(35)).unwrap(),
            pairs(&[(2, 3), (4, 1)]).into_iter().collect()
        );
    }

    #[test]
    fn square_discriminants_and_negative_quotients() {
        // sympy/sympy#32025 BQ3: the range of y was empty for a square D and N < 0
        let found = |d: i64, n: i64| diop_DN_int(&int(d), &int(n)).unwrap();
        assert_eq!(found(9, -5), pairs(&[(2, 1)]));
        assert_eq!(found(4, 5), pairs(&[(3, 1)]));
        // BQ4: the floor of (P + sqrt(D))/Q for Q < 0 dividing P + isqrt(D)
        let quotients = |p: i64, q: i64, d: i64| -> Vec<Int> {
            let terms = PQa::new(&int(p), &int(q), &int(d)).take(6);
            terms.map(|r| r.unwrap()[2].clone()).collect()
        };
        assert_eq!(quotients(3, 7, 2), [0, 1, 1, 1, 2, 2].map(int));
        assert_eq!(quotients(0, -1, 2), [-2, 1, 1, 2, 2, 2].map(int));
    }

    #[test]
    fn assumptions_symmetries_and_names() {
        let x = |p: Predicate| crate::core::symbol::Symbol::new("x", &[(Predicate::integer, true), (p, true)]).0;
        let [y, z, a, b, p, q]: [Basic; 6] = ["y", "z", "a", "b", "p", "q"].map(integer_symbol);
        let power_sum = |v: &[&Basic], e: i64, c: i64| -> Basic {
            let mut terms: Vec<Basic> = v.iter().map(|s| power(s, e).unwrap()).collect();
            terms.push(Basic::int(c));
            add(&terms).unwrap()
        };
        let solved = |e: &Basic, permute: bool| -> String {
            let found: Solutions = diophantine(e, None, None, permute).unwrap();
            let mut shown: Vec<String> = found
                .iter()
                .map(|s| s.iter().map(printed).collect::<Vec<String>>().join(" "))
                .collect();
            shown.sort();
            shown.join(", ")
        };
        // sympy/sympy#32025 SD4: x odd in x**4 + y**4 = 97 is (3, 2), not the representative (2, 3)
        let odd: Basic = power_sum(&[&x(Predicate::odd), &y], 4, -97);
        assert_eq!(solved(&odd, false), "3 2");
        assert_eq!(solved(&odd, true), "-3 -2, -3 2, 3 -2, 3 2");
        assert_eq!(
            solved(&power_sum(&[&x(Predicate::positive), &y, &z], 2, -4), true),
            "2 0 0"
        );
        // SD3: the symmetries of a factor
        let square: Basic = power(&power_sum(&[&y, &z], 4, -17), 2).unwrap();
        assert_eq!(diophantine(&square, None, None, true).unwrap().len(), 8);
        // SD1: the cone parameters p, q are unknowns
        let cone: Basic = add(&[
            power(&a, 2).unwrap(),
            power(&b, 2).unwrap(),
            mul(&[Basic::int(-1), power(&p, 2).unwrap()]).unwrap(),
        ])
        .unwrap();
        let product: Basic = mul(&[add(&[q, Basic::int(-1)]).unwrap(), cone]).unwrap();
        assert_eq!(
            solved(&product, false),
            "2*k*p_*q_ k*p_**2 - k*q_**2 k*p_**2 + k*q_**2 n1, k*p_**2 - k*q_**2 2*k*p_*q_ k*p_**2 + k*q_**2 n1, \
             n1 n2 n3 1"
        );
        // d < 0 in a**2 + b**2 + c**2 = d**2: the two complete families of the cone, with a multiplier k of a free sign
        let d: Basic =
            crate::core::symbol::Symbol::new("d", &[(Predicate::integer, true), (Predicate::negative, true)]).0;
        let c: Basic = integer_symbol("c");
        let sphere: Basic = add(&[
            power_sum(&[&a, &b, &c], 2, 0),
            mul(&[Basic::int(-1), power(&d, 2).unwrap()]).unwrap(),
        ])
        .unwrap();
        assert_eq!(
            solved(&sphere, false),
            "-k*p*q + k*p*r - k*q**2 - k*q*r - 2*k*q*s k*p**2 + k*p*q + k*p*r + 2*k*p*s + k*q*r -k*p*q - k*p*r - 2*k*p*s - k*q*r - 2*k*q*s - k*r**2 - 2*k*r*s - 2*k*s**2 \
             k*p**2 + k*p*q + k*p*r + 2*k*p*s + k*q**2 + k*q*r + 2*k*q*s + k*r**2 + 2*k*r*s + 2*k*s**2, \
             2*k*p*r - 2*k*q*s 2*k*p*s + 2*k*q*r k*p**2 + k*q**2 - k*r**2 - k*s**2 k*p**2 + k*q**2 + k*r**2 + k*s**2"
        );
        assert!(matches!(
            diophantine(&crate::core::logic::true_(), None, None, false),
            Err(PolyError::Type(_))
        ));
    }

    #[test]
    fn reducible_ternary_forms() {
        // sympy/sympy#32025 TQ7, TQ4
        let [x, y, z]: [Basic; 3] = ["x", "y", "z"].map(integer_symbol);
        let planes: Basic = add(&[
            mul(&[x.clone(), y.clone()]).unwrap(),
            mul(&[x.clone(), z.clone()]).unwrap(),
        ])
        .unwrap();
        assert_eq!(diop_ternary_quadratic(&planes).unwrap(), Some([0, 1, -1].map(int)));
        assert_eq!(diop_solve(&planes, None).unwrap().len(), 2);
        let double: Basic = expand(&power(&add(&[x, y, z]).unwrap(), 2).unwrap()).unwrap();
        assert_eq!(diop_ternary_quadratic(&double).unwrap(), Some([1, -1, 0].map(int)));
    }

    #[test]
    fn transformations_without_a_square() {
        // sympy/sympy#32025 BQ5: divisions by zero
        assert_eq!(find_DN_int(&[0, 1, -3, 0, 0, 1].map(int)).unwrap(), (int(1), int(12)));
        assert_eq!(find_DN_int(&[0, 1, 0, 0, 0, 1].map(int)).unwrap(), (int(1), int(-1)));
        for parabola in [[0, 0, 1, 1, 0, 0], [1, 2, 1, 1, 0, 0]] {
            assert!(matches!(find_DN_int(&parabola.map(int)), Err(PolyError::Value(_))));
        }
    }

    #[test]
    fn sums_of_squares_and_powers() {
        assert_eq!(sum_of_three_squares(&int(44542)).unwrap(), Some([18, 37, 207].map(int)));
        assert_eq!(sum_of_three_squares(&int(7)).unwrap(), None);
        assert_eq!(sum_of_four_squares(&int(3456)).unwrap(), [8, 8, 32, 48].map(int));
        assert_eq!(
            sum_of_four_squares(&int(1294585930293)).unwrap(),
            [0, 1234, 2161, 1137796].map(int)
        );
        assert_eq!(
            collected(|v| partition(&int(5), Some(3), false, v)),
            vec![vec![1, 1, 3], vec![1, 2, 2]]
        );
        assert_eq!(
            collected(|v| partition(&int(4), Some(2), true, v)),
            vec![vec![0, 4], vec![1, 3], vec![2, 2]]
        );
        assert_eq!(
            collected(|v| power_representation(&int(1729), 3, 2, false, v)),
            vec![vec![9, 10], vec![1, 12]]
        );
        assert_eq!(
            collected(|v| power_representation(&int(16), 4, 2, true, v)),
            vec![vec![0, 2]]
        );
        assert_eq!(
            collected(|v| sum_of_squares(&int(25), 2, true, v)),
            vec![vec![3, 4], vec![0, 5]]
        );
    }

    #[test]
    fn signs_and_permutations() {
        let t: Vec<Int> = [0, 1, 2].map(int).to_vec();
        assert_eq!(
            permute_signs(&t),
            [[0, 1, 2], [0, -1, 2], [0, 1, -2], [0, -1, -2]]
                .map(|v| v.map(int).to_vec())
                .to_vec()
        );
        assert_eq!(
            signed_permutations(&t[..2]),
            [[0, 1], [0, -1], [1, 0], [-1, 0]].map(|v| v.map(int).to_vec()).to_vec()
        );
        // sympy/sympy#32079 UI5: 8 tuples, 4 of them repeated
        assert_eq!(
            signed_permutations(&[1, -1].map(int)),
            [[1, -1], [-1, -1], [1, 1], [-1, 1]]
                .map(|v| v.map(int).to_vec())
                .to_vec()
        );
    }
}
