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
//! * `general_pythagorean`: `a1**2*x1**2 + ... = an**2*xn**2`, SymPy's
//!   family, which covers every solution up to a rational factor;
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
//!   `k, p, q` for the cones; a name already taken by an unknown gets an
//!   underscore appended;
//! * `permute=True` applies the changes of sign under which the
//!   polynomial is invariant (computed from its monomials: SymPy guessed them
//!   from the coefficients and permuted the sign of `x` in `x**2 + y**2 +
//!   x - 6`, so that `(-2, 0)` came out), and, for the sums of squares and
//!   of even powers, every signed permutation;
//! * `diop_solve` and the solvers of a type always return a set of
//!   tuples (SymPy returns a tuple for some types and a set for others);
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
//!        (SymPy 1.14) and the references of its docstrings.
//! 2. J. P. Robertson, *Solving the generalized Pell equation x**2 -
//!        D*y**2 = N*, 2004.
//! 3. K. Matthews, *Solving the Diophantine equation ax**2 + bxy + cy**2 +
//!        dx + ey + f = 0*, 2000.
//! 4. D. E. Knuth, *The Art of Computer Programming*, vol. 2, 4.5.3
//!        (continued fractions); G. Cornacchia, *Su di un metodo per la
//!        risoluzione in numeri interi dell'equazione ...*, 1908.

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

use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::Basic;
use crate::core::expr::{is, is_integer_class};
use crate::core::sorting::sort_key;
use crate::error::{value_error, PolyError, PolyResult};
use crate::ntheory::primetest::is_square;
use crate::numbers::*;
use crate::orderedmap::OrderedMap;
use crate::polys::polytools::Poly;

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

// WAVE12 scaffold: the bodies of the functions below follow.

/// The fundamental solutions of `x**2 - D*y**2 = N` as integers (`_diop_DN`).
#[allow(non_snake_case)]
pub(crate) fn diop_DN_int(D: &Int, N: &Int) -> PolyResult<Vec<(Int, Int)>> {
    Err(not_implemented(format!("scaffold: diop_DN({}, {})", D, N)))
}

/// The solutions of an equation of a known type, without factoring
/// (`_solve`).
pub(crate) fn solve(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    Err(not_implemented(format!("scaffold: {} in {}", eq.equation, param)))
}

/// `diophantine(eq, param, syms, permute)`: the integer solutions of `eq = 0`
/// (or of an `Eq`), in the order of the sorted unknowns or of `syms`.
pub fn diophantine(eq: &Basic, param: Option<&Basic>, syms: Option<&[Basic]>, permute: bool) -> PolyResult<Solutions> {
    let _: (Option<&Basic>, Option<&[Basic]>, bool) = (param, syms, permute);
    Err(not_implemented(format!("scaffold: {}", eq)))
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
/// in every way.
pub fn signed_permutations(t: &[Int]) -> Vec<Vec<Int>> {
    permutations(t).iter().flat_map(|p| permute_signs(p)).collect()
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
