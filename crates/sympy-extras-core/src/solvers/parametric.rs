//! Polynomial systems with parameters: the cases of the parameters, ported
//! from `sympy_extras.solvers.parametric`.
//!
//! The cases are computed as a comprehensive triangular decomposition: a
//! partition of the space of the parameters into cells, and for each cell
//! regular chains in the unknowns which specialise well at every point `u`
//! of the cell, so that the solutions of the system at `u` are the union of
//! the zeros of the specialised chains.
//!
//! **The cells.** A cell is a constructible set `{u : E(u) = 0, N(u) != 0}`
//! of the parameters. The zeros of the system over it are given by a
//! triangular decomposition in the sense of Lazard ([`triangularize`]) of
//! the system with the equations `E` and the inequations `N`, the unknowns
//! greater than the parameters. For a chain `T`, the polynomials whose main
//! variable is a parameter (`T_U`) say where it lies, the others (`T_X`)
//! give the unknowns. The special polynomials of the cell are those of the
//! parameters at whose zeros the description changes:
//!
//! * a polynomial of `T_U` which does not vanish on the whole cell (the
//!   chain lies over a smaller set), and the factors of the initials of
//!   `T_U`;
//! * the factors of the border polynomials of `T` (the chains whose `T_U`
//!   vanishes on the cell): for every initial of `T_X`, and every inequation
//!   of the system in the unknowns, its iterated resultant with the
//!   polynomials of `T_X` below it. Where the borders do not vanish, the
//!   initials do not vanish at any zero of the polynomials below, so that
//!   every zero of the lower polynomials extends and the formulas of the
//!   unknowns divide by no zero; the inequations do not vanish at any
//!   solution;
//! * the polynomials at which the radical formulas of a cubic or a quartic
//!   change (below).
//!
//! The generic part of the cell, where no special polynomial vanishes, is a
//! case: its solutions are the union of the zeros of the chains `T_X` of the
//! chains whose `T_U` vanishes on the cell. The rest of the cell is cut into
//! the disjoint cells `E = 0, g_i = 0, g_1 ... g_{i-1} != 0, N != 0`, which
//! are decomposed again. A special polynomial does not vanish on the whole
//! of its cell, so that the closure of the cells decreases and the recursion
//! ends.
//!
//! **The cases.** The cells are disjoint and cover the parameters, those
//! where the system has no solution included. The cells whose solutions are
//! the same formula are joined: a cell joins a more general one when the
//! formula of the latter, at the values of the parameters which the
//! equations of the cell solve, has no denominator which vanishes on the
//! cell and gives the same points (`a*x = b`: `b/a` at `b = 0, a != 0` is
//! the solution `0` of that cell). The condition of a joined case is a
//! conjunction when one is found which holds on its cells and on none of the
//! others, a disjunction of the conditions of its cells otherwise. Every
//! value of the parameters is then in at most one case, and in none where
//! the system has no solution. The only exception: a cell whose solutions
//! are several families of the unknowns, one of which has an inequation in
//! the unknowns or is not solved, gives one case for each, with the same
//! condition on the parameters.
//!
//! **The solutions** of a case are written one unknown after the other, the
//! smallest first: a polynomial of degree one in its main variable by a
//! division, one of degree two by the quadratic formula. A cubic or a
//! quartic in an unknown whose coefficients are polynomials in the
//! parameters (with `radicals`) is solved by the formulas of Cardano and
//! Ferrari, which hold for every branch of the roots:
//!
//! * the cubic `c_3 x^3 + c_2 x^2 + c_1 x + c_0` becomes `w^3 + P w + Q` by
//!   `x = w - c_2/(3 c_3)`, with the roots `omega^k C - P/(3 omega^k C)`,
//!   `C^3 = -Q/2 + sqrt(Q^2/4 + P^3/27)`, when `P != 0`, that is
//!   `3 c_3 c_1 - c_2^2 != 0` (then `C != 0` for either square root: the
//!   product of the two values of `C^3` is `-P^3/27`), and the roots
//!   `omega^k (-Q)^(1/3)` when `P = 0`;
//! * the quartic becomes `w^4 + P w^2 + Q w + R`; for `Q = 0` (`c_3^3 - 4 c_4
//!   c_3 c_2 + 8 c_4^2 c_1 = 0`) it is a quadratic in `w^2`; otherwise a root
//!   `m` of the resolvent cubic `m^3 + P m^2 + (P^2/4 - R) m - Q^2/8`, which
//!   is not zero since `Q != 0`, factors it into `w^2 -+ s w + P/2 + m +-
//!   Q/(2 s)`, `s = sqrt(2 m)`; the resolvent is solved by the cubic formula,
//!   whose own condition is `c_2^2 - 3 c_3 c_1 + 12 c_4 c_0 != 0`.
//!
//! Each condition is a special polynomial of the cell, so that every case
//! has one formula. Without `radicals`, and for an unknown of higher degree
//! or whose polynomial involves the other unknowns, a case whose parameters
//! are all fixed rational numbers gets the exact roots of its system; the
//! other cases are left as the equations of their chains. Over the complex
//! numbers there is no root object with parameters: the complex roots of a
//! polynomial cannot be numbered continuously in its coefficients, and
//! `IndexedRoot` numbers real roots only.
//!
//! An unknown which is not the main variable of a polynomial of its chain is
//! free in the case and stands for itself in the solutions, with the
//! inequations in the unknowns in the condition of the case.
//!
//! When the decomposition needs more than [`BUDGET`] cells, the cases are
//! read from one triangular decomposition ([`overlapping_cases`]): they
//! cover the solutions, but may overlap.

// References: C. Chen, O. Golubitsky, F. Lemaire, M. Moreno Maza, W. Pan, Comprehensive triangular
// decomposition, CASC 2007, LNCS 4770, 73-101; C. Chen, M. Moreno Maza, Algorithms for computing
// triangular decomposition of polynomial systems, J. Symbolic Comput. 47 (2012); D. Kapur, Y. Sun,
// D. Wang, A new algorithm for computing comprehensive Groebner systems, ISSAC 2010 (the disjoint
// cutting of the parameters).

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::rc::Rc;

use crate::core::add::{add, sub};
use crate::core::basic::{Basic, Head};
use crate::core::expr::as_numer_denom;
use crate::core::function::expand_default;
use crate::core::logic::{and_, or_};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::relational::{eq, ne};
use crate::error::{PolyError, PolyResult, PolysErrorKind, NOT_PORTED_PREFIX};
use crate::numbers::{denom, rat_from_parts, Int};
use crate::polys::domains::{RationalField, QQ};
use crate::polys::ideals::{Ideal, PolyLike};
use crate::polys::polytools::{cancel, factor_list, gcd_expr, resultant_expr, Poly};
use crate::polys::regularchains::regularchain::{triangularize, RegularChain};
use crate::polys::rings::MonomialOrder;
use crate::sets::sets::point_set;

/// Values of symbols, in the order in which they were found (the
/// dictionaries `dict[Symbol, Expr]`; a [`Family`] from the smallest
/// unknown).
type Values = Vec<(Basic, Basic)>;

/// Values of the unknowns, from the smallest (`Family`).
type Family = Values;

/// The largest number of cells of a comprehensive decomposition
/// (`_BUDGET`).
const BUDGET: usize = 400;

/// A case of a system with parameters (`ParametricCase`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricCase {
    /// The equations and inequations of the case. They are in the
    /// parameters, but for the inequations in the unknowns of a family of
    /// solutions of positive dimension.
    pub condition: Basic,
    /// The solutions, a finite set of tuples of the unknowns in terms of
    /// the parameters; an unknown which is free in the case stands for
    /// itself. `None` when an unknown is a root of a polynomial which is not
    /// solved (degree five or more, a cubic or quartic without radicals, or
    /// whose coefficients involve other unknowns).
    pub solutions: Option<Basic>,
    /// The polynomials of the chain in the unknowns, which vanish: with the
    /// condition, they are the case (for a case of several chains, those of
    /// the first one).
    pub equations: Vec<Basic>,
    /// The polynomials of each chain of the case: its solutions are the
    /// zeros of one of them (`[equations]` for a case of one chain).
    pub systems: Vec<Vec<Basic>>,
}

impl ParametricCase {
    /// A case of one chain.
    fn of_one(condition: Basic, solutions: Option<Basic>, equations: Vec<Basic>) -> ParametricCase {
        ParametricCase {
            condition,
            solutions,
            systems: vec![equations.clone()],
            equations,
        }
    }

    /// The case as a formula in polynomials of the unknowns and the
    /// parameters (`as_formula`).
    pub fn as_formula(&self) -> PolyResult<Basic> {
        let mut alternatives: Vec<Basic> = Vec::new();
        for system in &self.systems {
            alternatives.push(and_(
                &system
                    .iter()
                    .map(|e| eq(e, &Basic::zero()))
                    .collect::<PolyResult<Vec<_>>>()?,
            ));
        }
        Ok(and_(&[self.condition.clone(), or_(&alternatives)]))
    }
}

impl fmt::Display for ParametricCase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown: String = match &self.solutions {
            Some(s) => s.to_string(),
            None => {
                let equations: Vec<String> = self
                    .equations
                    .iter()
                    .map(|e| eq(e, &Basic::zero()).map(|r| r.to_string()).map_err(|_| fmt::Error))
                    .collect::<Result<_, fmt::Error>>()?;
                format!("[{}]", equations.join(", "))
            }
        };
        write!(f, "ParametricCase({}, {})", self.condition, shown)
    }
}

/// The complex solutions of polynomial `equations` with rational
/// coefficients in the `unknowns`, for every value of the `parameters` (the
/// other symbols of the system, by default; the symbols which are neither
/// are parameters too, after the given ones): disjoint cases of the
/// parameters, each with its solutions, none where the system has no
/// solution. The `inequations` are polynomials which do not vanish
/// (`parametric_cases`, with `radicals`).
pub fn parametric_cases(
    equations: &[Basic],
    unknowns: &[Basic],
    parameters: Option<&[Basic]>,
    inequations: &[Basic],
) -> PolyResult<Vec<ParametricCase>> {
    parametric_cases_with(equations, unknowns, parameters, inequations, true)
}

/// [`parametric_cases`] with the option `radicals`: without it the cubics
/// and quartics are not solved by radicals.
pub fn parametric_cases_with(
    equations: &[Basic],
    unknowns: &[Basic],
    parameters: Option<&[Basic]>,
    inequations: &[Basic],
    radicals: bool,
) -> PolyResult<Vec<ParametricCase>> {
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    for e in equations.iter().chain(inequations) {
        found.extend(e.free_symbols());
    }
    let mut others: Vec<Basic> = found.into_iter().filter(|s| !unknowns.contains(s)).collect();
    others.sort_by_key(crate::core::symbol::name_key);
    let chosen: Vec<Basic> = match parameters {
        None => others,
        Some(given) => {
            let mut chosen: Vec<Basic> = given.iter().filter(|p| !unknowns.contains(p)).cloned().collect();
            let rest: Vec<Basic> = others.into_iter().filter(|s| !chosen.contains(s)).collect();
            chosen.extend(rest);
            chosen
        }
    };
    let mut decomposition: Decomposition = Decomposition::new(equations, inequations, unknowns, &chosen, radicals);
    if !decomposition.run()? {
        return overlapping_cases(equations, inequations, unknowns, &decomposition.symbols);
    }
    decomposition.cases()
}

// ----------------------------------------------------------------------
// small operations

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}

fn constant(e: &Basic) -> bool {
    e.free_symbols().is_empty()
}

fn times(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    mul(&[a.clone(), b.clone()])
}

fn plus(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    add(&[a.clone(), b.clone()])
}

/// `n*a`.
fn scaled(n: i64, a: &Basic) -> PolyResult<Basic> {
    times(&int(n), a)
}

/// `a**n`.
fn power(a: &Basic, n: i64) -> PolyResult<Basic> {
    pow(a, &int(n))
}

fn sqrt(a: &Basic) -> PolyResult<Basic> {
    pow(a, &Basic::half())
}

/// `cancel(a/b)`.
fn quotient(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    cancel(&div(a, b)?, &[])
}

/// Whether a polynomial or its opposite is in the list.
fn listed(f: &Basic, polys: &[Basic]) -> PolyResult<bool> {
    Ok(polys.contains(f) || polys.contains(&neg(f)?))
}

fn in_one(p: &Basic, v: &Basic) -> PolyResult<Poly> {
    Poly::new(p, std::slice::from_ref(v))
}

fn without(items: &[Basic], left_out: usize) -> Vec<Basic> {
    let kept = items.iter().enumerate().filter(|(i, _)| *i != left_out);
    kept.map(|(_, e)| e.clone()).collect()
}

// ----------------------------------------------------------------------
// the parameters: cells, their consistency, the polynomials which vanish on them

/// The parameters at which the `equations` vanish and the `nonzero`
/// polynomials do not (`_Cell`).
#[derive(Debug, Clone)]
struct CellOf {
    equations: Vec<Basic>,
    nonzero: Vec<Basic>,
}

fn cell_of(equations: &[Basic], nonzero: &[Basic]) -> CellOf {
    CellOf {
        equations: equations.to_vec(),
        nonzero: nonzero.to_vec(),
    }
}

/// The list with one more polynomial.
fn with_one(items: &[Basic], e: &Basic) -> Vec<Basic> {
    let mut longer: Vec<Basic> = items.to_vec();
    longer.push(e.clone());
    longer
}

/// `e` without its constant factor (the irreducible factors of a
/// polynomial, with their multiplicities); `1` for a constant
/// (`_primitive`).
fn primitive(e: &Basic) -> PolyResult<Basic> {
    let mut result: Basic = Basic::one();
    if constant(e) {
        return Ok(result);
    }
    for (f, k) in factor_list(e, &[])?.1 {
        result = times(&result, &pow(&f, &k)?)?;
    }
    Ok(result)
}

/// The irreducible factors of a polynomial which is not zero
/// (`_irreducible`).
fn irreducible(e: &Basic) -> PolyResult<Vec<Basic>> {
    Ok(factors(e)?.into_iter().filter(|f| !constant(f)).collect())
}

/// The equations of a cell in a solved form: the parameters which their
/// reduced lexicographic Gröbner basis gives as polynomials in the others
/// (an element of degree one in its greatest parameter with a constant
/// coefficient: no other element contains that parameter), and the other
/// elements of the basis, in the parameters which are not solved; `empty`
/// when the equations have no common zero (`_Shape`).
#[derive(Debug)]
struct Shape {
    values: Values,
    rest: Vec<Basic>,
    empty: bool,
}

type Equations = BTreeSet<Basic>;

/// The polynomials of the parameters over a cell: consistency, the
/// polynomials which vanish on the whole cell or nowhere on it, the normal
/// forms modulo its equations, the parameters its equations solve.
///
/// The equations are put in solved form first ([`Shape`]): the parameters
/// they solve are substituted, and with at most one equation left the
/// questions are answered by factorisations (the zeros of an irreducible
/// polynomial where a polynomial does not vanish are dense in its
/// hypersurface unless it divides that polynomial); Gröbner bases (radical
/// membership by Rabinowitsch's trick) answer the others (`_Space`).
struct Space {
    parameters: Vec<Basic>,
    ideals: RefCell<HashMap<Equations, Rc<Ideal<RationalField>>>>,
    shapes: RefCell<HashMap<Equations, Rc<Shape>>>,
    factors: RefCell<HashMap<Basic, Rc<Vec<Basic>>>>,
    consistent: RefCell<HashMap<(Equations, Equations), bool>>,
}

fn set_of(items: &[Basic]) -> Equations {
    items.iter().cloned().collect()
}

fn without_zeros(equations: &[Basic]) -> Vec<Basic> {
    equations.iter().filter(|e| !is_zero(e)).cloned().collect()
}

impl Space {
    fn new(parameters: &[Basic]) -> Space {
        Space {
            parameters: parameters.to_vec(),
            ideals: RefCell::new(HashMap::new()),
            shapes: RefCell::new(HashMap::new()),
            factors: RefCell::new(HashMap::new()),
            consistent: RefCell::new(HashMap::new()),
        }
    }

    fn ideal(&self, equations: &[Basic]) -> PolyResult<Rc<Ideal<RationalField>>> {
        let key: Equations = set_of(equations);
        if let Some(found) = self.ideals.borrow().get(&key) {
            return Ok(found.clone());
        }
        let found = Rc::new(Ideal::new(equations, &self.parameters, QQ, MonomialOrder::Grevlex)?);
        self.ideals.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    /// The elements of the reduced lexicographic Gröbner basis of the
    /// equations.
    fn lex_basis(&self, equations: &[Basic]) -> PolyResult<Vec<Basic>> {
        let ideal = self.ideal(equations)?;
        let basis = ideal.groebner_basis(Some(&MonomialOrder::Lex))?;
        basis.iter().map(|g| ideal.to_expr(g)).collect()
    }

    /// The irreducible factors of a polynomial which is not zero.
    fn factors(&self, p: &Basic) -> PolyResult<Rc<Vec<Basic>>> {
        if let Some(found) = self.factors.borrow().get(p) {
            return Ok(found.clone());
        }
        let found: Rc<Vec<Basic>> = Rc::new(if constant(p) { Vec::new() } else { irreducible(p)? });
        self.factors.borrow_mut().insert(p.clone(), found.clone());
        Ok(found)
    }

    /// Whether the irreducible `f` divides one of the polynomials.
    fn divides(&self, f: &Basic, polys: &[Basic]) -> PolyResult<bool> {
        for p in polys {
            if listed(f, &self.factors(p)?)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The greatest parameter which occurs in `g`.
    fn head(&self, g: &Basic) -> Option<Basic> {
        let symbols: BTreeSet<Basic> = g.free_symbols();
        self.parameters.iter().find(|v| symbols.contains(*v)).cloned()
    }

    fn shape(&self, equations: &[Basic]) -> PolyResult<Rc<Shape>> {
        let equations: Vec<Basic> = without_zeros(equations);
        let key: Equations = set_of(&equations);
        if let Some(found) = self.shapes.borrow().get(&key) {
            return Ok(found.clone());
        }
        let found: Rc<Shape> = Rc::new(self.solved_shape(&equations)?);
        self.shapes.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    fn solved_shape(&self, equations: &[Basic]) -> PolyResult<Shape> {
        let nothing = |empty: bool| Shape {
            values: Vec::new(),
            rest: Vec::new(),
            empty,
        };
        if equations.is_empty() {
            return Ok(nothing(false));
        }
        if equations.iter().any(constant) || self.parameters.is_empty() {
            return Ok(nothing(true));
        }
        let basis: Vec<Basic> = self.lex_basis(equations)?;
        if basis.len() == 1 && constant(&basis[0]) {
            return Ok(nothing(true));
        }
        let mut values: Values = Vec::new();
        let mut rest: Vec<Basic> = Vec::new();
        for g in basis.iter().rev() {
            let head: Basic = self.head(g).expect("a parameter of an element which is not constant");
            let poly: Poly = in_one(g, &head)?;
            if poly.degree(0)? == 1 && constant(&poly.LC()?) {
                let value: Basic = div(&neg(&poly.TC()?)?, &poly.LC()?)?;
                let value: Basic = expand_default(&substituted(&value, &values)?)?;
                set_value(&mut values, &head, value);
            } else {
                rest.push(primitive(g)?);
            }
        }
        Ok(Shape {
            values,
            rest,
            empty: false,
        })
    }

    /// The inequations of a cell at the values of its shape, without the
    /// constants.
    fn nonconstant(&self, cell: &CellOf, shape: &Shape) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = Vec::new();
        for n in &cell.nonzero {
            let reduced: Basic = expand_default(&substituted(n, &shape.values)?)?;
            if !constant(&reduced) {
                found.push(reduced);
            }
        }
        Ok(found)
    }

    /// Whether the product of `first` and of the polynomials is in the
    /// radical of the ideal of `equations`.
    fn product_in_radical(&self, first: &Basic, polys: &[Basic], equations: &[Basic]) -> PolyResult<bool> {
        let mut product: Basic = first.clone();
        for n in polys {
            product = times(&product, n)?;
        }
        self.ideal(equations)?.radical_contains(&PolyLike::Expr(&product))
    }

    /// Whether the cell is not empty.
    fn consistent(&self, cell: &CellOf) -> PolyResult<bool> {
        crate::timeout::check()?;
        let key: (Equations, Equations) = (set_of(&cell.equations), set_of(&cell.nonzero));
        if let Some(known) = self.consistent.borrow().get(&key) {
            return Ok(*known);
        }
        let known: bool = self.is_consistent(cell)?;
        self.consistent.borrow_mut().insert(key, known);
        Ok(known)
    }

    fn is_consistent(&self, cell: &CellOf) -> PolyResult<bool> {
        if cell.nonzero.iter().any(is_zero) {
            return Ok(false);
        }
        let shape: Rc<Shape> = self.shape(&cell.equations)?;
        if shape.empty {
            return Ok(false);
        }
        let mut nonzero: Vec<Basic> = Vec::new();
        for n in &cell.nonzero {
            let reduced: Basic = expand_default(&substituted(n, &shape.values)?)?;
            if is_zero(&reduced) {
                return Ok(false);
            }
            if !constant(&reduced) {
                nonzero.push(reduced);
            }
        }
        match shape.rest.as_slice() {
            [] => Ok(true),
            [only] => {
                for f in self.factors(only)?.iter() {
                    if !self.divides(f, &nonzero)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            rest => Ok(!self.product_in_radical(&Basic::one(), &nonzero, rest)?),
        }
    }

    /// Whether `p` vanishes at every point of the (consistent) cell.
    fn vanishes_on(&self, p: &Basic, cell: &CellOf) -> PolyResult<bool> {
        let shape: Rc<Shape> = self.shape(&cell.equations)?;
        let reduced: Basic = expand_default(&substituted(p, &shape.values)?)?;
        if is_zero(&reduced) {
            return Ok(true);
        }
        if constant(&reduced) || shape.rest.is_empty() {
            return Ok(false);
        }
        let nonzero: Vec<Basic> = self.nonconstant(cell, &shape)?;
        if let [only] = shape.rest.as_slice() {
            for f in self.factors(only)?.iter() {
                if !self.divides(f, &nonzero)? && !self.divides(f, std::slice::from_ref(&reduced))? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        self.product_in_radical(&reduced, &nonzero, &shape.rest)
    }

    /// Whether `p` vanishes at no point of the cell.
    fn nowhere_zero(&self, p: &Basic, cell: &CellOf) -> PolyResult<bool> {
        let shape: Rc<Shape> = self.shape(&cell.equations)?;
        let reduced: Basic = expand_default(&substituted(p, &shape.values)?)?;
        if constant(&reduced) {
            return Ok(!is_zero(&reduced) || !self.consistent(cell)?);
        }
        if shape.rest.is_empty() {
            let nonzero: Vec<Basic> = self.nonconstant(cell, &shape)?;
            for f in self.factors(&reduced)?.iter() {
                if !self.divides(f, &nonzero)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        Ok(!self.consistent(&cell_of(&with_one(&cell.equations, p), &cell.nonzero))?)
    }

    /// Whether two cells have no common point: at once when an equation of
    /// one vanishes nowhere on the other because its factors divide
    /// inequations of the other.
    fn disjoint(&self, first: &CellOf, second: &CellOf) -> PolyResult<bool> {
        for (one, other) in [(first, second), (second, first)] {
            for e in &one.equations {
                if constant(e) {
                    continue;
                }
                let mut all: bool = true;
                for f in self.factors(e)?.iter() {
                    if !self.divides(f, &other.nonzero)? {
                        all = false;
                        break;
                    }
                }
                if all {
                    return Ok(true);
                }
            }
        }
        let mut both: CellOf = first.clone();
        both.equations.extend(second.equations.iter().cloned());
        both.nonzero.extend(second.nonzero.iter().cloned());
        Ok(!self.consistent(&both)?)
    }

    /// The same cell with simpler equations: the elements of their basis
    /// without repeated factors and without the factors which divide an
    /// inequation of the cell (`b*f = 0` with `f != 0` is `b = 0`).
    fn normal(&self, cell: &CellOf) -> PolyResult<CellOf> {
        if cell.equations.is_empty() {
            return Ok(cell.clone());
        }
        let shape: Rc<Shape> = self.shape(&cell.equations)?;
        let nonzero: Vec<Basic> = self.nonconstant(cell, &shape)?;
        let basis: Vec<Basic> = self.basis(&cell.equations)?;
        let mut equations: Vec<Basic> = Vec::new();
        let mut changed: bool = false;
        for g in &basis {
            let mut kept: Basic = Basic::one();
            for f in self.factors(g)?.iter() {
                if !self.divides(f, &nonzero)? {
                    kept = times(&kept, f)?;
                }
            }
            if kept != *g {
                changed = true;
            }
            equations.push(kept);
        }
        if !changed {
            return Ok(cell_of(&basis, &cell.nonzero));
        }
        Ok(cell_of(&self.basis(&equations)?, &cell.nonzero))
    }

    /// The normal form of `p` modulo the equations of the cell.
    fn reduced(&self, p: &Basic, cell: &CellOf) -> PolyResult<Basic> {
        let equations: Vec<Basic> = without_zeros(&cell.equations);
        if equations.is_empty() || constant(p) {
            return Ok(p.clone());
        }
        self.ideal(&equations)?.reduce(&PolyLike::Expr(p), None)
    }

    /// The reduced lexicographic Gröbner basis of the equations (the
    /// parameters in their order, the first one the greatest), primitive.
    fn basis(&self, equations: &[Basic]) -> PolyResult<Vec<Basic>> {
        let equations: Vec<Basic> = without_zeros(equations);
        if equations.is_empty() {
            return Ok(Vec::new());
        }
        self.lex_basis(&equations)?.iter().map(primitive).collect()
    }

    /// The parameters which the equations of the cell give as rational
    /// functions of the others: an element of their basis of degree one in
    /// its greatest parameter whose coefficient vanishes nowhere on the cell.
    /// Each value is written in the parameters which are not solved.
    fn solved(&self, cell: &CellOf) -> PolyResult<Values> {
        let mut values: Values = Vec::new();
        for g in self.basis(&cell.equations)?.iter().rev() {
            let Some(head) = self.head(g) else {
                continue;
            };
            let poly: Poly = in_one(g, &head)?;
            if poly.degree(0)? != 1 {
                continue;
            }
            let coefficient: Basic = poly.LC()?;
            if !constant(&coefficient) && !self.nowhere_zero(&coefficient, cell)? {
                continue;
            }
            let value: Basic = div(&neg(&poly.TC()?)?, &coefficient)?;
            let value: Basic = cancel(&substituted(&value, &values)?, &[])?;
            set_value(&mut values, &head, value);
        }
        Ok(values)
    }
}

// ----------------------------------------------------------------------
// the solutions of a chain

/// The solutions of one chain in a cell: the polynomials of the unknowns,
/// their solutions (`None` when they are not solved) and the inequations in
/// the unknowns which hold at the solutions (`_Component`).
#[derive(Debug, Clone)]
struct Component {
    polys: Vec<Basic>,
    families: Option<Vec<Family>>,
    conditions: Vec<Basic>,
}

/// A cell of the partition and the solutions of the system over it
/// (`_Leaf`).
#[derive(Debug, Clone)]
struct Leaf {
    cell: CellOf,
    components: Vec<Component>,
}

fn set_value(values: &mut Values, v: &Basic, value: Basic) {
    match values.iter_mut().find(|(k, _)| k == v) {
        Some(entry) => entry.1 = value,
        None => values.push((v.clone(), value)),
    }
}

/// `family.get(s, s)`.
fn value_of(family: &Family, s: &Basic) -> Basic {
    let found = family.iter().find(|(k, _)| k == s);
    found.map_or_else(|| s.clone(), |(_, x)| x.clone())
}

/// `e` with the values of some symbols, evaluated (`_substituted`).
fn substituted(e: &Basic, values: &[(Basic, Basic)]) -> PolyResult<Basic> {
    if values.is_empty() {
        return Ok(e.clone());
    }
    let rule: HashMap<Basic, Basic> = values.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &rule)
}

/// Whether `e` is not `zoo` or `nan` and has no such part (`_finite`).
fn finite(e: &Basic) -> bool {
    !matches!(e.head(), Head::ComplexInfinity | Head::NaN) && e.args().iter().all(finite)
}

/// The cube roots of unity (`_OMEGAS`).
fn omegas() -> PolyResult<[Basic; 3]> {
    let imaginary: Basic = div(&times(&sqrt(&int(3))?, &Basic::imaginary_unit())?, &int(2))?;
    let minus_half: Basic = neg(&Basic::half())?;
    Ok([
        Basic::one(),
        plus(&minus_half, &imaginary)?,
        sub(&minus_half, &imaginary)?,
    ])
}

/// The roots of `c3*x**3 + c2*x**2 + c1*x + c0` by Cardano's formula
/// (`degenerate`: where `3*c3*c1 - c2**2` vanishes) (`_cubic_roots`).
fn cubic_roots(c3: &Basic, c2: &Basic, c1: &Basic, c0: &Basic, degenerate: bool) -> PolyResult<Vec<Basic>> {
    let third: Basic = Basic::from_rational(rat_from_parts(Int::ONE, Int::from(3)));
    let shift: Basic = quotient(&neg(c2)?, &scaled(3, c3)?)?;
    let p_over: Basic = sub(&times(&scaled(3, c3)?, c1)?, &power(c2, 2)?)?;
    let p: Basic = quotient(&p_over, &scaled(3, &power(c3, 2)?)?)?;
    let q_over: Basic = plus(
        &sub(&scaled(2, &power(c2, 3)?)?, &times(&times(&scaled(9, c3)?, c2)?, c1)?)?,
        &times(&scaled(27, &power(c3, 2)?)?, c0)?,
    )?;
    let q: Basic = quotient(&q_over, &scaled(27, &power(c3, 3)?)?)?;
    let omegas: [Basic; 3] = omegas()?;
    if degenerate {
        let c: Basic = pow(&neg(&q)?, &third)?;
        return omegas.iter().map(|w| plus(&shift, &times(w, &c)?)).collect();
    }
    let radicand: Basic = plus(&div(&power(&q, 2)?, &int(4))?, &div(&power(&p, 3)?, &int(27))?)?;
    let root: Basic = sqrt(&cancel(&radicand, &[])?)?;
    let c: Basic = pow(&plus(&div(&neg(&q)?, &int(2))?, &root)?, &third)?;
    // 1/omega is the conjugate root of unity
    let inverses: [&Basic; 3] = [&omegas[0], &omegas[2], &omegas[1]];
    let mut roots: Vec<Basic> = Vec::new();
    for (w, v) in omegas.iter().zip(inverses) {
        let first: Basic = plus(&shift, &times(w, &c)?)?;
        roots.push(sub(&first, &div(&times(v, &p)?, &scaled(3, &c)?)?)?);
    }
    Ok(roots)
}

/// The roots of the quartic `c[0]*x**4 + ... + c[4]` by Ferrari's formula
/// (`biquadratic`: where its depressed form has no term of degree one;
/// `degenerate`: where its resolvent cubic is a pure cube)
/// (`_quartic_roots`).
fn quartic_roots(c: &[Basic; 5], biquadratic: bool, degenerate: bool) -> PolyResult<Vec<Basic>> {
    let [c4, c3, c2, c1, c0] = c;
    let shift: Basic = quotient(&neg(c3)?, &scaled(4, c4)?)?;
    let p_over: Basic = sub(&times(&scaled(8, c4)?, c2)?, &scaled(3, &power(c3, 2)?)?)?;
    let p: Basic = quotient(&p_over, &scaled(8, &power(c4, 2)?)?)?;
    let q: Basic = quotient(&depressed_linear(c4, c3, c2, c1)?, &scaled(8, &power(c4, 3)?)?)?;
    let r_over: Basic = add(&[
        scaled(-3, &power(c3, 4)?)?,
        times(&scaled(256, &power(c4, 3)?)?, c0)?,
        neg(&times(&times(&scaled(64, &power(c4, 2)?)?, c3)?, c1)?)?,
        times(&times(&scaled(16, c4)?, &power(c3, 2)?)?, c2)?,
    ])?;
    let r: Basic = quotient(&r_over, &scaled(256, &power(c4, 4)?)?)?;
    if biquadratic {
        let root: Basic = sqrt(&cancel(&sub(&power(&p, 2)?, &scaled(4, &r)?)?, &[])?)?;
        let squares: [Basic; 2] = [
            div(&plus(&neg(&p)?, &root)?, &int(2))?,
            div(&sub(&neg(&p)?, &root)?, &int(2))?,
        ];
        let mut roots: Vec<Basic> = Vec::new();
        for z in &squares {
            for sign in [1, -1] {
                roots.push(plus(&shift, &scaled(sign, &sqrt(z)?)?)?);
            }
        }
        return Ok(roots);
    }
    // a root of the resolvent m**3 + P*m**2 + (P**2/4 - R)*m - Q**2/8
    let linear: Basic = cancel(&sub(&div(&power(&p, 2)?, &int(4))?, &r)?, &[])?;
    let last: Basic = quotient(&neg(&power(&q, 2)?)?, &int(8))?;
    let m: Basic = cubic_roots(&Basic::one(), &p, &linear, &last, degenerate)?.remove(0);
    let s: Basic = sqrt(&scaled(2, &m)?)?;
    let middle: Basic = div(&neg(&plus(&m, &p)?)?, &int(2))?;
    let skew: Basic = div(&q, &scaled(2, &s)?)?;
    let first: Basic = sqrt(&sub(&middle, &skew)?)?;
    let second: Basic = sqrt(&plus(&middle, &skew)?)?;
    let half: Basic = div(&s, &int(2))?;
    let (right, left): (Basic, Basic) = (plus(&shift, &half)?, sub(&shift, &half)?);
    Ok(vec![
        plus(&right, &first)?,
        sub(&right, &first)?,
        plus(&left, &second)?,
        sub(&left, &second)?,
    ])
}

/// `c3**3 - 4*c4*c3*c2 + 8*c4**2*c1`, which vanishes where the depressed
/// quartic has no term of degree one.
fn depressed_linear(c4: &Basic, c3: &Basic, c2: &Basic, c1: &Basic) -> PolyResult<Basic> {
    plus(
        &sub(&power(c3, 3)?, &times(&times(&scaled(4, c4)?, c3)?, c2)?)?,
        &times(&scaled(8, &power(c4, 2)?)?, c1)?,
    )
}

/// The roots `-b/(2*a) -+ sqrt(b**2 - 4*a*c)/(2*a)`, the radicand in lowest
/// terms by `lowest`.
fn quadratic_roots(
    a: &Basic,
    b: &Basic,
    c: &Basic,
    lowest: &dyn Fn(&Basic) -> PolyResult<Basic>,
) -> PolyResult<Vec<Basic>> {
    let discriminant: Basic = sub(&power(b, 2)?, &times(&scaled(4, a)?, c)?)?;
    let root: Basic = sqrt(&lowest(&discriminant)?)?;
    let two_a: Basic = scaled(2, a)?;
    let (first, second): (Basic, Basic) = (div(&neg(b)?, &two_a)?, div(&root, &two_a)?);
    Ok(vec![sub(&first, &second)?, plus(&first, &second)?])
}

/// The comprehensive triangular decomposition of a system: the leaves of
/// the cutting of the parameters, then the cases (`_Decomposition`).
struct Decomposition {
    unknowns: Vec<Basic>,
    parameters: Vec<Basic>,
    symbols: Vec<Basic>,
    equations: Vec<Basic>,
    inequations: Vec<Basic>,
    in_parameters: Vec<Basic>,
    radicals: bool,
    space: Space,
    leaves: Vec<Leaf>,
    nodes: usize,
}

impl Decomposition {
    fn new(
        equations: &[Basic],
        inequations: &[Basic],
        unknowns: &[Basic],
        parameters: &[Basic],
        radicals: bool,
    ) -> Decomposition {
        let mut symbols: Vec<Basic> = unknowns.to_vec();
        symbols.extend(parameters.iter().cloned());
        let (inequations, in_parameters): (Vec<Basic>, Vec<Basic>) =
            inequations.iter().cloned().partition(|h| occurs_in(unknowns, h));
        Decomposition {
            unknowns: unknowns.to_vec(),
            parameters: parameters.to_vec(),
            symbols,
            equations: equations.to_vec(),
            inequations,
            in_parameters,
            radicals,
            space: Space::new(parameters),
            leaves: Vec::new(),
            nodes: 0,
        }
    }

    /// The leaves; `false` when the decomposition needs more cells than its
    /// budget (`run`, which raises `_Exhausted`).
    fn run(&mut self) -> PolyResult<bool> {
        let cell: CellOf = cell_of(&[], &self.in_parameters);
        self.node(&cell)
    }

    fn in_unknowns(&self, e: &Basic) -> bool {
        occurs_in(&self.unknowns, e)
    }

    // ------------------------------------------------------------------
    // the cutting

    /// Append the leaves of a cell: its generic part, then the cells where a
    /// special polynomial vanishes, decomposed again; `false` when the budget
    /// is exhausted (`_node`).
    fn node(&mut self, cell: &CellOf) -> PolyResult<bool> {
        self.nodes += 1;
        if self.nodes > BUDGET {
            return Ok(false);
        }
        if !self.space.consistent(cell)? {
            return Ok(true);
        }
        let cell: CellOf = self.space.normal(cell)?;
        let mut system: Vec<Basic> = self.equations.clone();
        system.extend(cell.equations.iter().cloned());
        let mut nonzero: Vec<Basic> = self.inequations.clone();
        nonzero.extend(cell.nonzero.iter().cloned());
        let chains: Vec<RegularChain> = triangularize(&system, &self.symbols, &nonzero, false)?;
        let mut specials: Vec<Basic> = Vec::new();
        let mut components: Vec<Component> = Vec::new();
        let mut elsewhere: Vec<Vec<Basic>> = Vec::new();
        for chain in &chains {
            let outside: Vec<Basic> = self.outside(chain, &cell)?;
            if !outside.is_empty() {
                elsewhere.push(outside);
                continue;
            }
            if let Some(component) = self.component(chain, &cell, &mut specials)? {
                components.push(component);
            }
        }
        for outside in &elsewhere {
            // the chain lies over the zeros of its polynomials in the parameters which do not vanish on
            // the whole cell: the generic part leaves out those of one of them (one which is special
            // already if there is one)
            if self.one_is_special(outside, &specials)? {
                continue;
            }
            let mut chosen: Option<((i64, usize), &Basic)> = None;
            for p in outside {
                let key: (i64, usize) = (total_degree(p)?, self.space.factors(p)?.len());
                if chosen.as_ref().map_or(true, |(least, _)| key < *least) {
                    chosen = Some((key, p));
                }
            }
            let (_, chosen) = chosen.expect("a polynomial");
            for f in self.space.factors(chosen)?.iter() {
                if !listed(f, &specials)? {
                    specials.push(f.clone());
                }
            }
        }
        let mut generic: CellOf = cell.clone();
        generic.nonzero.extend(specials.iter().cloned());
        if self.space.consistent(&generic)? {
            let cell: CellOf = self.space.normal(&generic)?;
            self.leaves.push(Leaf { cell, components });
        }
        for (i, g) in specials.iter().enumerate() {
            let mut nonzero: Vec<Basic> = cell.nonzero.clone();
            nonzero.extend(specials[..i].iter().cloned());
            if !self.node(&cell_of(&with_one(&cell.equations, g), &nonzero))? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn one_is_special(&self, outside: &[Basic], specials: &[Basic]) -> PolyResult<bool> {
        for p in outside {
            for f in self.space.factors(p)?.iter() {
                if self.space.divides(f, specials)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Add to the special polynomials the factors of a polynomial in the
    /// parameters which vanish somewhere on the cell; `false` (and nothing
    /// added) when one vanishes on the whole cell (`_special`).
    fn special(&self, p: &Basic, cell: &CellOf, specials: &mut Vec<Basic>) -> PolyResult<bool> {
        let reduced: Basic = self.space.reduced(p, cell)?;
        if is_zero(&reduced) {
            return Ok(false);
        }
        if constant(&reduced) {
            return Ok(true);
        }
        let factors: Vec<Basic> = irreducible(&reduced)?;
        for f in &factors {
            if self.space.vanishes_on(f, cell)? {
                return Ok(false);
            }
        }
        for f in factors {
            if !listed(&f, specials)? && !self.space.nowhere_zero(&f, cell)? {
                specials.push(f);
            }
        }
        Ok(true)
    }

    /// The polynomials of the chain in the parameters which do not vanish on
    /// the whole cell, reduced modulo its equations: the chain lies over a
    /// smaller set (`_outside`).
    fn outside(&self, chain: &RegularChain, cell: &CellOf) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = Vec::new();
        for (p, v) in chain.polys()?.iter().zip(chain.main_variables()) {
            if !self.unknowns.contains(&v) && !self.space.vanishes_on(p, cell)? {
                found.push(self.space.reduced(p, cell)?);
            }
        }
        Ok(found)
    }

    /// The solutions of a chain in the generic part of the cell, with its
    /// special polynomials added; `None` when the chain has no point there
    /// (`_component`).
    fn component(
        &self,
        chain: &RegularChain,
        cell: &CellOf,
        specials: &mut Vec<Basic>,
    ) -> PolyResult<Option<Component>> {
        let mut initials_in_parameters: Vec<Basic> = Vec::new();
        let mut in_unknowns: Vec<(Basic, Basic)> = Vec::new();
        for ((p, v), h) in chain
            .polys()?
            .into_iter()
            .zip(chain.main_variables())
            .zip(chain.initials()?)
        {
            if self.unknowns.contains(&v) {
                in_unknowns.push((p, v));
            } else {
                initials_in_parameters.push(h);
            }
        }
        for h in &initials_in_parameters {
            if !constant(h) && !self.special(h, cell, specials)? {
                // an initial vanishes on the whole cell: no point of the chain lies over it
                return Ok(None);
            }
        }
        let mut conditions: Vec<Basic> = Vec::new();
        for (k, (p, v)) in in_unknowns.iter().enumerate() {
            for f in irreducible(&in_one(p, v)?.LC()?)? {
                if !self.border(&f, &in_unknowns[..k], cell, specials, &mut conditions, true)? {
                    return Ok(None);
                }
            }
        }
        for h in &self.inequations {
            for f in irreducible(h)? {
                if self.in_unknowns(&f) {
                    self.border(&f, &in_unknowns, cell, specials, &mut conditions, false)?;
                }
            }
        }
        let families: Option<Vec<Family>> = self.formulas(&in_unknowns, cell, specials)?;
        Ok(Some(Component {
            polys: in_unknowns.into_iter().map(|(p, _)| p).collect(),
            families,
            conditions,
        }))
    }

    /// Add the special polynomials at which `f` (a factor of an initial, or
    /// of an inequation) vanishes at a zero of the polynomials `lower` of the
    /// chain, or keep `f != 0` as an inequation in the unknowns when this
    /// depends on the free unknowns. `false` when `f` is an initial in the
    /// parameters which vanishes on the whole cell (`_border`).
    fn border(
        &self,
        f: &Basic,
        lower: &[(Basic, Basic)],
        cell: &CellOf,
        specials: &mut Vec<Basic>,
        conditions: &mut Vec<Basic>,
        initial: bool,
    ) -> PolyResult<bool> {
        if !self.in_unknowns(f) {
            return if initial {
                self.special(f, cell, specials)
            } else {
                Ok(true)
            };
        }
        let mut r: Basic = f.clone();
        for (q, w) in lower.iter().rev() {
            if r.free_symbols().contains(w) {
                r = resultant_expr(&r, q, std::slice::from_ref(w))?;
            }
        }
        if is_zero(&r) {
            conditions.push(f.clone());
            return Ok(true);
        }
        let symbols: BTreeSet<Basic> = r.free_symbols();
        let free: Vec<Basic> = self.unknowns.iter().filter(|s| symbols.contains(s)).cloned().collect();
        let mut content: Basic = r.clone();
        if !free.is_empty() {
            content = Basic::zero();
            for coefficient in Poly::new(&r, &free)?.coeffs()? {
                content = gcd_expr(&content, &coefficient, &[])?;
            }
            conditions.push(f.clone());
        }
        if !constant(&content) && !self.special(&content, cell, specials)? {
            // vanishes on the whole cell: the points where f vanishes are taken out by the inequation
            if !conditions.contains(f) {
                conditions.push(f.clone());
            }
        }
        Ok(true)
    }

    /// Whether the polynomial `d` of the parameters vanishes on the whole
    /// cell; otherwise its factors are special polynomials (`_vanishing`).
    fn vanishing(&self, d: &Basic, cell: &CellOf, specials: &mut Vec<Basic>) -> PolyResult<bool> {
        let d: Basic = self.space.reduced(&cancel(d, &[])?, cell)?;
        if is_zero(&d) {
            return Ok(true);
        }
        if constant(&d) {
            return Ok(false);
        }
        Ok(!self.special(&d, cell, specials)?)
    }

    /// The unknowns from the polynomials of a chain, the smallest main
    /// variable first; `None` when one is not solved (`_formulas`).
    fn formulas(
        &self,
        polys: &[(Basic, Basic)],
        cell: &CellOf,
        specials: &mut Vec<Basic>,
    ) -> PolyResult<Option<Vec<Family>>> {
        let mut families: Vec<Family> = vec![Vec::new()];
        for (p, v) in polys {
            let poly: Poly = in_one(p, v)?;
            let degree: i64 = poly.degree(0)?;
            let coefficients: Vec<Basic> = poly.all_coeffs()?;
            let mut extended: Vec<Family> = Vec::new();
            if degree > 2 {
                if !self.radicals || degree > 4 || coefficients.iter().any(|c| self.in_unknowns(c)) {
                    return Ok(None);
                }
                let values: Vec<Basic> = self.radical_roots(&coefficients, cell, specials)?;
                for family in &families {
                    extended.extend(values.iter().map(|value| longer(family, v, value.clone())));
                }
                families = extended;
                continue;
            }
            for family in &families {
                let mut at: Vec<Basic> = Vec::new();
                for c in &coefficients {
                    at.push(substituted(c, family)?);
                }
                let found: Vec<Basic> = match at.as_slice() {
                    [a, b] => vec![cancelled(&div(&neg(b)?, a)?)?],
                    [a, b, c] => quadratic_roots(a, b, c, &cancelled)?,
                    _ => unreachable!("a polynomial of degree one or two in its main variable"),
                };
                extended.extend(found.into_iter().map(|value| longer(family, v, value)));
            }
            families = extended;
        }
        Ok(Some(families))
    }

    /// The roots of a cubic or a quartic with coefficients in the
    /// parameters, by the formula of the case (`_radical_roots`).
    fn radical_roots(&self, c: &[Basic], cell: &CellOf, specials: &mut Vec<Basic>) -> PolyResult<Vec<Basic>> {
        if let [c3, c2, c1, c0] = c {
            let p_over: Basic = sub(&times(&scaled(3, c3)?, c1)?, &power(c2, 2)?)?;
            let degenerate: bool = self.vanishing(&p_over, cell, specials)?;
            return cubic_roots(c3, c2, c1, c0, degenerate);
        }
        let [c4, c3, c2, c1, c0] = c else {
            unreachable!("the coefficients of a cubic or a quartic");
        };
        let biquadratic: bool = self.vanishing(&depressed_linear(c4, c3, c2, c1)?, cell, specials)?;
        let mut degenerate: bool = false;
        if !biquadratic {
            let resolvent: Basic = plus(
                &sub(&power(c2, 2)?, &times(&scaled(3, c3)?, c1)?)?,
                &times(&scaled(12, c4)?, c0)?,
            )?;
            degenerate = self.vanishing(&resolvent, cell, specials)?;
        }
        let all: [Basic; 5] = [c4.clone(), c3.clone(), c2.clone(), c1.clone(), c0.clone()];
        quartic_roots(&all, biquadratic, degenerate)
    }

    // ------------------------------------------------------------------
    // the cases

    /// The cases: the leaves with the same solutions joined (`cases`).
    fn cases(&self) -> PolyResult<Vec<ParametricCase>> {
        let leaves: Vec<Leaf> = self
            .leaves
            .iter()
            .map(|leaf| self.exact(leaf))
            .collect::<PolyResult<_>>()?;
        let mut solvable: Vec<((usize, usize), usize)> = Vec::new();
        for (i, leaf) in leaves.iter().enumerate() {
            if !leaf.components.is_empty() {
                let equations: usize = self.space.basis(&leaf.cell.equations)?.len();
                solvable.push(((equations, leaf.cell.nonzero.len()), i));
            }
        }
        solvable.sort_by_key(|(key, _)| *key);
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (_, i) in solvable {
            crate::timeout::check()?;
            let mut joined: bool = false;
            for group in &mut groups {
                if self.agrees(&leaves[group[0]], &leaves[i])? {
                    group.push(i);
                    joined = true;
                    break;
                }
            }
            if !joined {
                groups.push(vec![i]);
            }
        }
        // the values of the parameters at which an inequation of the system in the parameters vanishes
        // are no cell: they have no solution, as the cells without one
        let mut outside: Vec<CellOf> = Vec::new();
        for h in &self.in_parameters {
            for f in self.space.factors(h)?.iter() {
                outside.push(cell_of(std::slice::from_ref(f), &[]));
            }
        }
        let mut result: Vec<ParametricCase> = Vec::new();
        for group in &groups {
            let members: Vec<&CellOf> = group.iter().map(|i| &leaves[*i].cell).collect();
            let mut others: Vec<&CellOf> = Vec::new();
            for (i, leaf) in leaves.iter().enumerate() {
                if !group.contains(&i) {
                    others.push(&leaf.cell);
                }
            }
            others.extend(&outside);
            let (condition, solved) = self.condition(&members, &others)?;
            result.extend(self.written(&leaves[group[0]], &condition, &solved)?);
        }
        Ok(result)
    }

    /// A leaf whose parameters are fixed rational numbers, with an unknown
    /// which is not solved: its solutions, exactly (radicals, root objects),
    /// from the system with the values put in (`_exact`).
    fn exact(&self, leaf: &Leaf) -> PolyResult<Leaf> {
        if leaf.components.iter().all(|c| c.families.is_some()) {
            return Ok(leaf.clone());
        }
        let values: Values = self.space.solved(&leaf.cell)?;
        let all: bool = self.parameters.iter().all(|p| values.iter().any(|(s, _)| s == p));
        if !all || values.iter().any(|(_, v)| !constant(v)) {
            return Ok(leaf.clone());
        }
        let none = || Leaf {
            cell: leaf.cell.clone(),
            components: Vec::new(),
        };
        let at =
            |items: &[Basic]| -> PolyResult<Vec<Basic>> { items.iter().map(|e| substituted(e, &values)).collect() };
        let system: Vec<Basic> = at(&self.equations)?;
        let nonzero: Vec<Basic> = at(&self.inequations)?;
        if nonzero.iter().any(is_zero) {
            return Ok(none());
        }
        if self.unknowns.is_empty() {
            return Ok(leaf.clone());
        }
        let chains: Vec<RegularChain> = triangularize(&without_zeros(&system), &self.unknowns, &nonzero, false)?;
        if chains.iter().any(|chain| chain.dimension() > 0) {
            return Ok(leaf.clone());
        }
        let mut families: Vec<Family> = Vec::new();
        for chain in &chains {
            let points: Vec<Family> = match chain.solutions(false) {
                Ok(points) => points,
                // the roots are not told apart: the equations are kept
                Err(PolyError::NotImplemented(m)) if !m.starts_with(NOT_PORTED_PREFIX) => return Ok(leaf.clone()),
                Err(e) => return Err(e),
            };
            for point in points {
                families.push(self.unknowns.iter().map(|s| (s.clone(), value_of(&point, s))).collect());
            }
        }
        if families.is_empty() {
            return Ok(none());
        }
        Ok(Leaf {
            cell: leaf.cell.clone(),
            components: vec![Component {
                polys: Vec::new(),
                families: Some(families),
                conditions: Vec::new(),
            }],
        })
    }

    /// The coordinates of a family, the values of the parameters put in.
    fn point(&self, family: &Family, values: &Values) -> PolyResult<Vec<Basic>> {
        let coordinates = self.unknowns.iter();
        coordinates.map(|s| substituted(&value_of(family, s), values)).collect()
    }

    /// The solutions of a leaf without inequations in the unknowns as
    /// points, the values of the parameters put in, and whether it has
    /// components with such inequations; `None` when a component is not
    /// solved (`_points`).
    fn points(&self, leaf: &Leaf, values: &Values) -> PolyResult<Option<(Vec<Vec<Basic>>, bool)>> {
        let mut points: Vec<Vec<Basic>> = Vec::new();
        let mut rest: bool = false;
        for component in &leaf.components {
            let Some(families) = &component.families else {
                return Ok(None);
            };
            if !component.conditions.is_empty() {
                rest = true;
                continue;
            }
            for family in families {
                points.push(self.point(family, values)?);
            }
        }
        Ok(Some((points, rest)))
    }

    /// Whether the solutions of the leaf `general` hold on the cell of `leaf`
    /// and are those of `leaf` there: the same expressions, or at the values
    /// of the parameters which the equations of `leaf` solve, the same
    /// points, without a denominator which vanishes on its cell (`_agrees`).
    fn agrees(&self, general: &Leaf, leaf: &Leaf) -> PolyResult<bool> {
        let nothing: Values = Vec::new();
        let (Some((mine, false)), Some((own, false))) = (self.points(general, &nothing)?, self.points(leaf, &nothing)?)
        else {
            return Ok(false);
        };
        if mine.is_empty() || own.is_empty() {
            return Ok(false);
        }
        if mine.iter().all(|p| own.contains(p)) && own.iter().all(|p| mine.contains(p)) {
            return Ok(true);
        }
        if mine.iter().chain(&own).flatten().any(high_roots) {
            return Ok(false);
        }
        let values: Values = self.space.solved(&leaf.cell)?;
        let Some((theirs, _)) = self.points(leaf, &values)? else {
            return Ok(false);
        };
        let mut at: Vec<Vec<Basic>> = Vec::new();
        for point in &mine {
            let mut coordinates: Vec<Basic> = Vec::new();
            for e in point {
                let denominator: Basic = substituted(&as_numer_denom(e)?.1, &values)?;
                if !self.nonzero_on(&denominator, &leaf.cell)? {
                    return Ok(false);
                }
                let value: Basic = substituted(e, &values)?;
                if !finite(&value) {
                    return Ok(false);
                }
                coordinates.push(value);
            }
            at.push(coordinates);
        }
        same_points(&at, &theirs)
    }

    /// Whether `d`, a polynomial in the parameters, vanishes nowhere on the
    /// cell (`false` for any other expression) (`_nonzero_on`).
    fn nonzero_on(&self, d: &Basic, cell: &CellOf) -> PolyResult<bool> {
        if !finite(d) || self.in_unknowns(d) {
            return Ok(false);
        }
        // (the denominators of the values of the parameters vanish nowhere on the cell)
        let d: Basic = as_numer_denom(d)?.0;
        if constant(&d) {
            return Ok(!is_zero(&d));
        }
        match Poly::new(&d, &self.parameters) {
            Ok(_) => self.space.nowhere_zero(&d, cell),
            Err(PolyError::Polys(PolysErrorKind::PolynomialError, _)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn all_disjoint(&self, cell: &CellOf, others: &[&CellOf]) -> PolyResult<bool> {
        for other in others {
            if !self.space.disjoint(cell, other)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The condition of the union of the cells of a group, and the parameters
    /// which it solves: one conjunction when one holds on them and on none of
    /// the other cells, a disjunction otherwise (`_condition`).
    fn condition(&self, group: &[&CellOf], others: &[&CellOf]) -> PolyResult<(Basic, Values)> {
        let space: &Space = &self.space;
        let mut equations: Vec<Basic> = Vec::new();
        for cell in group {
            for e in &cell.equations {
                if equations.contains(e) {
                    continue;
                }
                let mut everywhere: bool = true;
                for other in group {
                    if !space.vanishes_on(e, other)? {
                        everywhere = false;
                        break;
                    }
                }
                if everywhere {
                    equations.push(e.clone());
                }
            }
        }
        let modulo: CellOf = cell_of(&equations, &[]);
        let mut candidates: Vec<Basic> = Vec::new();
        for cell in group {
            for n in &cell.nonzero {
                if constant(n) {
                    continue;
                }
                for f in irreducible(&space.reduced(n, &modulo)?)? {
                    if !listed(&f, &candidates)? {
                        candidates.push(f);
                    }
                }
            }
        }
        let mut nonzero: Vec<Basic> = Vec::new();
        for f in candidates {
            let mut nowhere: bool = true;
            for cell in group {
                if !space.nowhere_zero(&f, cell)? {
                    nowhere = false;
                    break;
                }
            }
            if nowhere {
                nonzero.push(f);
            }
        }
        if self.all_disjoint(&cell_of(&equations, &nonzero), others)? {
            // (from the last to the first: the positions of those before do not change)
            for i in (0..nonzero.len()).rev() {
                let fewer: Vec<Basic> = without(&nonzero, i);
                if self.all_disjoint(&cell_of(&equations, &fewer), others)? {
                    nonzero = fewer;
                }
            }
            for i in (0..equations.len()).rev() {
                let fewer: Vec<Basic> = without(&equations, i);
                if self.all_disjoint(&cell_of(&fewer, &nonzero), others)? {
                    equations = fewer;
                }
            }
            let cell: CellOf = self.tidied(&cell_of(&equations, &nonzero))?;
            return Ok((self.conjunction(&cell)?, space.solved(&cell)?));
        }
        let mut pieces: Vec<Basic> = Vec::new();
        for cell in group {
            pieces.push(self.conjunction(&self.tidied(cell)?)?);
        }
        Ok((or_(&pieces), Vec::new()))
    }

    /// The same cell, written shorter: the basis of its equations without the
    /// factors which vanish nowhere on it nor the elements which the others
    /// imply there, the inequations reduced modulo the equations, without
    /// those which the others imply (`_tidied`).
    fn tidied(&self, cell: &CellOf) -> PolyResult<CellOf> {
        let space: &Space = &self.space;
        let cell: CellOf = space.normal(cell)?;
        let mut equations: Vec<Basic> = cell.equations.clone();
        let mut position: usize = 0;
        while position < equations.len() {
            let fewer: Vec<Basic> = without(&equations, position);
            if space.vanishes_on(&equations[position], &cell_of(&fewer, &cell.nonzero))? {
                equations = fewer;
            } else {
                position += 1;
            }
        }
        if equations.len() < cell.equations.len() {
            equations = space.basis(&equations)?;
        }
        let cell: CellOf = cell_of(&equations, &cell.nonzero);
        let nonzero: Vec<Basic> = self.simplified(&cell)?;
        Ok(cell_of(&cell.equations, &nonzero))
    }

    /// The inequations of a cell, reduced modulo its equations, without those
    /// which the others imply (`_simplified`).
    fn simplified(&self, cell: &CellOf) -> PolyResult<Vec<Basic>> {
        let space: &Space = &self.space;
        let mut kept: Vec<Basic> = Vec::new();
        for n in &cell.nonzero {
            for f in space.factors(&space.reduced(n, cell)?)?.iter() {
                if !listed(f, &kept)? {
                    kept.push(f.clone());
                }
            }
        }
        let mut position: usize = 0;
        while position < kept.len() {
            let fewer: Vec<Basic> = without(&kept, position);
            if space.nowhere_zero(&kept[position], &cell_of(&cell.equations, &fewer))? {
                kept = fewer;
            } else {
                position += 1;
            }
        }
        Ok(kept)
    }

    fn conjunction(&self, cell: &CellOf) -> PolyResult<Basic> {
        let mut conditions: Vec<Basic> = Vec::new();
        for e in &cell.equations {
            conditions.push(solved_parameter(e, &self.parameters)?);
        }
        for f in &cell.nonzero {
            conditions.push(ne(f, &Basic::zero())?);
        }
        Ok(and_(&conditions))
    }

    /// The cases of a group: one with the points of the families without
    /// inequations in the unknowns, one for each other family (`_written`).
    fn written(&self, leaf: &Leaf, condition: &Basic, values: &Values) -> PolyResult<Vec<ParametricCase>> {
        let mut result: Vec<ParametricCase> = Vec::new();
        let mut points: Vec<Basic> = Vec::new();
        let mut systems: Vec<Vec<Basic>> = Vec::new();
        for component in &leaf.components {
            let mut polys: Vec<Basic> = Vec::new();
            for p in &component.polys {
                polys.push(substituted(p, values)?);
            }
            let mut conditions: Vec<Basic> = vec![condition.clone()];
            let Some(families) = &component.families else {
                for f in &component.conditions {
                    conditions.push(ne(f, &Basic::zero())?);
                }
                result.push(ParametricCase::of_one(and_(&conditions), None, polys));
                continue;
            };
            let mut found: Vec<Basic> = Vec::new();
            for family in families {
                let coordinates: Vec<Basic> = self
                    .point(family, values)?
                    .iter()
                    .map(tidy)
                    .collect::<PolyResult<_>>()?;
                found.push(Basic::new(Head::Tuple, coordinates));
            }
            if component.conditions.is_empty() {
                points.extend(found);
                systems.push(polys);
                continue;
            }
            for f in &component.conditions {
                conditions.push(ne(&substituted(f, values)?, &Basic::zero())?);
            }
            result.push(ParametricCase::of_one(
                and_(&conditions),
                Some(point_set(&found)?),
                polys,
            ));
        }
        if !systems.is_empty() {
            let case = ParametricCase {
                condition: condition.clone(),
                solutions: Some(point_set(&points)?),
                equations: systems[0].clone(),
                systems,
            };
            result.insert(0, case);
        }
        Ok(result)
    }
}

/// Whether one of the symbols occurs in `e`.
fn occurs_in(symbols: &[Basic], e: &Basic) -> bool {
    let free: BTreeSet<Basic> = e.free_symbols();
    symbols.iter().any(|s| free.contains(s))
}

/// Whether `e` has a root of an order above two (the formulas of the cubics
/// and quartics), on which `cancel` and the evaluation at values of the
/// parameters take very long (`_high_roots`).
fn high_roots(e: &Basic) -> bool {
    (e.is_pow() && e.args()[1].as_rational().is_some_and(|q| denom(q) > Int::from(2)))
        || e.args().iter().any(high_roots)
}

/// `e` in lowest terms (`cancel`), unless it has roots of an order above
/// two, which are left as they are (`_cancelled`).
fn cancelled(e: &Basic) -> PolyResult<Basic> {
    if high_roots(e) {
        Ok(e.clone())
    } else {
        cancel(e, &[])
    }
}

/// `_total_degree`.
fn total_degree(p: &Basic) -> PolyResult<i64> {
    let mut gens: Vec<Basic> = p.free_symbols().into_iter().collect();
    gens.sort_by_key(crate::core::symbol::name_key);
    if gens.is_empty() {
        return Ok(0);
    }
    Ok(Poly::new(p, &gens)?.total_degree())
}

/// A rational function of the parameters in lowest terms; other expressions
/// (with roots) as they are (`_tidy`).
fn tidy(e: &Basic) -> PolyResult<Basic> {
    fn rational(e: &Basic) -> bool {
        (!e.is_pow() || e.args()[1].is_integer_value()) && e.args().iter().all(rational)
    }
    if constant(e) || !rational(e) {
        return Ok(e.clone());
    }
    cancel(e, &[])
}

/// The family with one more value (`_extended`).
fn longer(family: &Family, v: &Basic, value: Basic) -> Family {
    let mut extended: Family = family.clone();
    set_value(&mut extended, v, value);
    extended
}

/// Whether two lists of points are the same set (coordinates equal by
/// `cancel`) (`_same_points`).
fn same_points(first: &[Vec<Basic>], second: &[Vec<Basic>]) -> PolyResult<bool> {
    fn equal(p: &[Basic], q: &[Basic]) -> PolyResult<bool> {
        for (x, y) in p.iter().zip(q) {
            if x != y && !is_zero(&cancelled(&sub(x, y)?)?) {
                return Ok(false);
            }
        }
        Ok(true)
    }
    fn among(p: &[Basic], points: &[Vec<Basic>], reversed: bool) -> PolyResult<bool> {
        for q in points {
            let same: bool = if reversed { equal(q, p)? } else { equal(p, q)? };
            if same {
                return Ok(true);
            }
        }
        Ok(false)
    }
    for p in first {
        if !among(p, second, false)? {
            return Ok(false);
        }
    }
    for q in second {
        if !among(q, first, true)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The equation of a case, solved for its greatest parameter when that one
/// occurs alone in it with a constant coefficient (`a = 0`, `b = 2`)
/// (`_solved_parameter`).
fn solved_parameter(p: &Basic, parameters: &[Basic]) -> PolyResult<Basic> {
    let symbols: BTreeSet<Basic> = p.free_symbols();
    if let Some(v) = parameters.iter().find(|v| symbols.contains(*v)) {
        let poly: Poly = in_one(p, v)?;
        if poly.degree(0)? == 1 {
            let (lc, tc): (Basic, Basic) = (poly.LC()?, poly.TC()?);
            if constant(&lc) && constant(&tc) {
                return eq(v, &div(&neg(&tc)?, &lc)?);
            }
        }
    }
    eq(p, &Basic::zero())
}

// ----------------------------------------------------------------------
// the cases of one triangular decomposition (when the comprehensive one
// exceeds its budget): they may overlap

/// The cases read from one triangular decomposition, chain by chain
/// (`_overlapping_cases`).
fn overlapping_cases(
    given: &[Basic],
    excluded: &[Basic],
    names: &[Basic],
    symbols: &[Basic],
) -> PolyResult<Vec<ParametricCase>> {
    let mut cases: Vec<ParametricCase> = Vec::new();
    for chain in triangularize(given, symbols, excluded, false)? {
        chain_cases(&chain, names, symbols, excluded, &mut cases, 0)?;
    }
    Ok(cases)
}

/// The irreducible factors of a polynomial which is not zero (`_factors`).
fn factors(h: &Basic) -> PolyResult<Vec<Basic>> {
    Ok(factor_list(h, &[])?.1.into_iter().map(|(f, _)| f).collect())
}

fn has_any(e: &Basic, symbols: &[Basic]) -> bool {
    symbols.iter().any(|s| e.has(s))
}

/// The inequations to write in the case of a chain, and the polynomials in
/// the parameters at whose zeros the case is split (`_kept_inequations`).
///
/// An inequation in the parameters stays even when it is implied: the chain
/// `(a + 1)*y - 1, (a + 1)*x - 1` has no zero with `a = -1`, but its solution
/// `1/(a + 1)` is only written for the other values. One in the unknowns is
/// dropped when it is implied, kept otherwise, but for one which vanishes at
/// some values of the parameters only: the case is then split at them (the
/// polynomials returned), and the inequation holds in the generic case.
///
/// Each inequation comes with the number of polynomials of the chain, from
/// the smallest, which must imply it: a factor of the initial of the `k`-th
/// polynomial divides the formula of its main variable, which is written at
/// every zero of the `k` polynomials below it, also at those where no zero of
/// the chain lies above. The whole chain implied `y != 0` for
/// `(3*a + 6)*x*y - 1` above `3*a**2*y**2 + ... - 2*a - 1` (with `y = 0` the
/// first is `-1`), but at `a = -1/2` the second has the root `y = 0`, at
/// which the formula of `x` divided by zero. The implication is decided with
/// the inequations in the parameters only: two inequations in the unknowns
/// may not each be dropped because of the other.
fn kept_inequations(
    chain: &RegularChain,
    inequations: &[(Basic, usize)],
    symbols: &[Basic],
    unknowns: &[Basic],
) -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
    let in_parameters: Vec<Basic> = inequations
        .iter()
        .filter(|(h, _)| !has_any(h, unknowns))
        .map(|(h, _)| h.clone())
        .collect();
    let polys: Vec<Basic> = chain.polys()?;
    let case: Vec<&Basic> = polys
        .iter()
        .zip(chain.main_variables())
        .filter(|(_, v)| !unknowns.contains(v))
        .map(|(p, _)| p)
        .collect();
    let mut kept: Vec<Basic> = in_parameters.clone();
    let mut splits: Vec<Basic> = Vec::new();
    for (h, below) in inequations {
        if !has_any(h, unknowns) {
            continue;
        }
        let mut system: Vec<Basic> = polys[..*below].to_vec();
        system.push(h.clone());
        let meets: Vec<RegularChain> = triangularize(&system, symbols, &in_parameters, false)?;
        if meets.is_empty() {
            continue;
        }
        // where h vanishes at a zero of the polynomials below, in the parameters: a polynomial in the
        // parameters of each chain which is not one of the case already (y != 0 for x*y - 1 with
        // 3*a - 1 below: the chain 3*a - 1, y restricts no parameter, y is free)
        let mut bad: Vec<Basic> = Vec::new();
        for c in &meets {
            let mut new: Option<Basic> = None;
            for (p, v) in c.polys()?.into_iter().zip(c.main_variables()) {
                if unknowns.contains(&v) {
                    continue;
                }
                let mut known: bool = false;
                for q in &case {
                    if proportional(&p, q)? {
                        known = true;
                        break;
                    }
                }
                if !known {
                    new = Some(p);
                    break;
                }
            }
            match new {
                Some(p) => bad.push(p),
                None => {
                    bad.clear();
                    break;
                }
            }
        }
        if bad.is_empty() {
            kept.push(h.clone());
        } else {
            for g in bad {
                if !splits.contains(&g) {
                    splits.push(g);
                }
            }
        }
    }
    Ok((kept, splits))
}

/// Whether two polynomials differ by a constant factor (`_proportional`).
fn proportional(p: &Basic, q: &Basic) -> PolyResult<bool> {
    Ok(cancel(&div(p, q)?, &[])?.free_symbols().is_empty())
}

/// Append the cases of a chain: the generic one, and those of the values of
/// the parameters at which the formulas of its unknowns fail (a division by
/// zero at a root of the polynomials below), from the chain with their
/// equation added (`_chain_cases`).
fn chain_cases(
    chain: &RegularChain,
    names: &[Basic],
    symbols: &[Basic],
    excluded: &[Basic],
    cases: &mut Vec<ParametricCase>,
    depth: usize,
) -> PolyResult<()> {
    // each factor with the number of polynomials of the chain below the first whose initial it divides
    // (the whole chain for the inequations of the system)
    let mut found: Vec<(Basic, usize)> = Vec::new();
    let polys: Vec<Basic> = chain.polys()?;
    let mut sources: Vec<(usize, Basic)> = chain.initials()?.into_iter().enumerate().collect();
    sources.extend(excluded.iter().map(|h| (polys.len(), h.clone())));
    for (k, h) in &sources {
        for factor in factors(h)? {
            if !factor.free_symbols().is_empty() && !found.iter().any(|(f, _)| *f == factor) {
                found.push((factor, *k));
            }
        }
    }
    let (mut nonzero, mut splits) = kept_inequations(chain, &found, symbols, names)?;
    if !splits.is_empty() && depth > symbols.len() {
        // (no more splitting: the inequations are written)
        for (f, _) in &found {
            if has_any(f, names) && !nonzero.contains(f) {
                nonzero.push(f.clone());
            }
        }
        splits.clear();
    }
    let mut conditions: Vec<Basic> = Vec::new();
    let mut in_unknowns: Vec<(Basic, Basic)> = Vec::new();
    for (p, v) in polys.iter().cloned().zip(chain.main_variables()) {
        if names.contains(&v) {
            in_unknowns.push((p, v));
        } else {
            conditions.push(solved_parameter(&p, std::slice::from_ref(&v))?);
        }
    }
    for h in nonzero.iter().chain(&splits) {
        conditions.push(ne(h, &Basic::zero())?);
    }
    let solutions: Option<Basic> = families(&in_unknowns, names)?;
    cases.push(ParametricCase::of_one(
        and_(&conditions),
        solutions,
        in_unknowns.into_iter().map(|(p, _)| p).collect(),
    ));
    // the zeros of the chain at the values of the splits: those of the chain with the equation added
    // where its initials and the inequations of the system do not vanish
    let nonvanishing: Vec<Basic> = found.into_iter().map(|(f, _)| f).collect();
    for g in splits {
        let mut system: Vec<Basic> = polys.clone();
        system.push(g);
        for special in triangularize(&system, symbols, &nonvanishing, false)? {
            chain_cases(&special, names, symbols, excluded, cases, depth + 1)?;
        }
    }
    Ok(())
}

/// The unknowns from the polynomials of a chain, the smallest main
/// variable first; `None` when one has degree three or more (`_families`).
fn families(polys: &[(Basic, Basic)], unknowns: &[Basic]) -> PolyResult<Option<Basic>> {
    let mut families: Vec<Family> = vec![Vec::new()];
    for (p, v) in polys {
        let poly: Poly = Poly::new(p, std::slice::from_ref(v))?;
        if poly.degree(0)? > 2 {
            return Ok(None);
        }
        let mut extended: Vec<Family> = Vec::new();
        for family in &families {
            let mut coefficients: Vec<Basic> = Vec::new();
            for c in poly.all_coeffs()? {
                coefficients.push(substituted(&c, family)?);
            }
            let values: Vec<Basic> = if coefficients.len() == 2 {
                vec![cancel(&div(&neg(&coefficients[1])?, &coefficients[0])?, &[])?]
            } else {
                quadratic_roots(&coefficients[0], &coefficients[1], &coefficients[2], &|e| {
                    cancel(e, &[])
                })?
            };
            for value in values {
                extended.push(longer(family, v, value));
            }
        }
        families = extended;
    }
    let mut points: Vec<Basic> = Vec::new();
    for family in &families {
        let values: Vec<Basic> = unknowns.iter().map(|s| value_of(family, s)).collect();
        points.push(Basic::new(Head::Tuple, values));
    }
    Ok(Some(point_set(&points)?))
}
