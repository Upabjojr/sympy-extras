//! Port of `sympy_extras/solvers/diophantine_quadratic.py`: quadratic equations in several unknowns.
//!
//! Quadratic Diophantine equations in three or more unknowns, and local
//! obstructions.
//!
//! A quadratic polynomial with integer coefficients is written `F(x) =
//! x^t*A*x/2 + b.x + c` with the Hessian `A` (an integer symmetric matrix
//! of even diagonal). `solve_quadratic` finds every integer zero of
//! `F` in the cases where they are a finite set or a finite union of
//! polynomial families, and proves that there is none where it can:
//!
//! 1. **Kernel.** Unimodular column operations give `U` (`det U = +-1`)
//!    with `A*U = [H | 0]`: the last `n - r` columns of `U` span the
//!    integer kernel of `A`, and in `x = U*(y, w)` the form depends on
//!    `y` (`r` unknowns) only. If `b` is not orthogonal to the kernel,
//!    another unimodular change of `w` makes `F = G(y) + g*w1` with `g`
//!    the gcd of the linear coefficients of `w`: the solutions are `w1 =
//!    -G(y)/g` with the other `w` free and `y` in the classes modulo
//!    `g` where `G(y) = 0` modulo `g`, `y = y0 + g*s`: a polynomial
//!    family for each class (`x**2 + y**2 + z = 7` is `z = 7 - x**2 -
//!    y**2`). Otherwise the equation in `y` alone is solved (binary
//!    quadratics by `diophantine`, recursively for
//!    three unknowns and more) and `w` is free.
//! 2. **Centre.** A nondegenerate `A` has the centre `x0 = -A^-1*b` and
//!    `F(x) = Q(x - x0) - m` with `Q(v) = v^t*A*v/2`, `m = -F(x0)`.
//!
//!    * A definite form bounds the solutions: they are enumerated in the
//!      ellipsoid, the range of each coordinate from the projection of the
//!      ellipsoid of the remaining ones (`|z_0 - z*_0|**2 <= 2*R*(A^-1)_00`,
//!      Fincke and Pohst's enumeration), which is complete.
//!    * `m = 0`: a cone with the vertex `x0`. In three unknowns its
//!      integer points are `x0 + u/D` (`D` the denominator of `x0`) for
//!      the integer zeros `u = k*F_i(p, q)` of `Q`
//!      (`cone_families`) with `u = -D*x0`
//!      modulo `D`: the classes of `(k, p, q)` modulo `D` where this
//!      holds are listed, each a polynomial family.
//!
//!      In four unknowns (task DQ of the solvers round) a primitive zero
//!      `P` of `Q` (a small one, or one of a hyperplane section, a conic:
//!      `cone_point`) is the first vector
//!      of a unimodular basis on which `Q = g*y1*y2 + c*y2**2 + y2*(m3*y3 +
//!      m4*y4) + R(y3, y4)`, so that `Q = 0` is `u*W = S(y3, y4)` with
//!      `u = y2`, `W = g*y1 + c*y2 + m3*y3 + m4*y4`, `S = -R`. When the
//!      discriminant of `S` is a square, `S = r0*L1*L2` and the solutions
//!      are `u = d1*p*r`, `W = (r0/d1)*q*s`, `L1 = p*s`, `L2 = q*r`
//!      for the divisors `d1` of `r0` (every rank-one matrix of integers
//!      is a column times a row; `d1 = gcd(u, r0)`). Otherwise, when the
//!      primitive part of `S` is the norm form of an order inside a
//!      maximal order `O` of class number 1 (Gaussian integers for
//!      `x**2 + y**2 + z**2 = w**2`), they are `u = d1*k*N(alpha)`, `W =
//!      (r1/d1)*k*N(beta)`, `y3 + y4*w = k*alpha*beta` (`alpha = p +
//!      q*w0`, `beta = r + s*w0` in `O`: in a principal ideal domain
//!      `gcd(u, gamma)` has the norm `u` when `u`, `W` and `gamma`
//!      have no common factor). The coordinates are then polynomials with
//!      rational coefficients in the parameters, integers on some classes of
//!      them modulo the common denominator only: the classes are listed (the
//!      factor `k` by linear congruences) and grouped into lattices, a
//!      family each. For the other binary forms (class number above 1, or
//!      not a principal form) the same holds with ideals: `gamma` generates
//!      `I*J` (`I` the ideal of `O` of the form, `J` integral of norm
//!      `|u*W|`), `J = k*A*B` with `N(A) = |u|`, and for each class
//!      representative `A0` (an ideal of norm up to Minkowski's bound)
//!      `gamma = k*alpha*beta/N(A0)` with `alpha` in `A0` and `beta`
//!      in `I*conj(A0)` (see `_ideal_parametrizations`): `u =
//!      d1*k*N(alpha)/N(A0)`, plus the families with `u*W = 0`. Only the
//!      cones in five unknowns or more raise `NotImplementedError` (SymPy's
//!      general Pythagorean family covers their solutions up to a rational
//!      factor only), and so does a cone whose zero is not found or whose
//!      families are too many.
//!    * otherwise (`m != 0`, indefinite) the integer points are infinitely
//!      many when there is one, and no finite union of polynomial families
//!      of this kind describes them in general (`x*y + y*z + z*x = 1` is
//!      `(x + z)*(y + z) = z**2 + 1`: the divisors of `z**2 + 1` for every
//!      `z`): `NotImplementedError`, unless there is no solution because
//!      there is no rational one (`Q` does not represent `m` over `Q`:
//!      Hilbert symbols and the Hasse–Minkowski theorem,
//!      `represents_rationally`)
//!      or no `p`-adic integral one (`local_obstruction`).
//!      `integer_points` lists the solutions in a box,
//!      `quadratic_point` finds one, `rational_parametrization`
//!      parametrises the rational ones.
//!
//! 3. **Local obstructions** (`local_obstruction`, any polynomial
//!    equation): the solutions modulo `p`, lifted to `p**k`; a solution
//!    modulo `p**(2*e + 1)` with a partial derivative of valuation `e`
//!    lifts to a `p`-adic one (Hensel), which decides the prime; no
//!    solution modulo `p**k` proves that there is none in the integers
//!    (`x**2 + y**2 + z**2 = 7` modulo 8, `x**3 + y**3 + z**3 = 4` modulo
//!    9).
//!
//! Behaviour decisions (also in `docs/conventions.md`):
//!
//! * the families have the integer parameters `t_0, t_1, ...` (the free
//!   unknowns and the classes) and `k, p, q` (the cones), and a family
//!   holds for *every* value of its parameters; the families of different
//!   classes may overlap;
//! * an equation whose solutions cannot be given completely raises
//!   `NotImplementedError` (never a partial answer), with the reason; the
//!   empty set is returned only with a proof (an obstruction).
//!
//! References
//! ==========
//!
//! * \[1\] U. Fincke, M. Pohst, *Improved methods for calculating vectors of
//!   short length in a lattice*, Math. Comp. 44 (1985), 463-471.
//! * \[2\] J. W. S. Cassels, *Rational Quadratic Forms*, Academic Press, 1978,
//!   Chapters 3 (Hensel's lemma), 4 and 6 (the Hasse principle).
//! * \[3\] J.-P. Serre, *A Course in Arithmetic*, Springer, 1973, Chapter IV.
//! * \[4\] L. J. Mordell, *Diophantine Equations*, Academic Press, 1969,
//!   Chapter 7 (the integer points of quadrics).

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::core::basic::Basic;
use crate::error::{arithmetic_error, value_error, PolyError, PolyResult};
use crate::ntheory::factor_::{divisors, factorint};
use crate::ntheory::quadratic_forms::{
    class_number, form_anisotropic_place, rational_diagonalization, represents_rationally, BinaryQuadraticForm, Matrix2,
};
use crate::numbers::*;
use crate::solvers::conics::{cone_families, cone_point, TernaryForm};
use crate::solvers::diophantine::{
    binary_quadratic, integer_of, integer_symbol, name_of, not_implemented, printed, solve_ternary_quadratic,
    DiophantineEquation, Solution, Solutions, GENERAL_SUM_OF_SQUARES, HOMOGENEOUS_TERNARY_QUADRATIC,
    HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL,
};
use crate::solvers::integers::hermite_normal_form_with_transform;
use crate::solvers::thue_equation::round_half_even;

type R = PolyResult<Basic>;

/// The coefficient and the exponents of each term of a polynomial.
pub type Terms = Vec<(Int, Vec<u32>)>;
type Matrix = Vec<Vec<Int>>;
type FMatrix = Vec<Vec<Rat>>;

/// The largest number of classes modulo g enumerated (`_CLASSES`).
const CLASSES: i64 = 1_000_000;
/// The largest number of families returned (`_FAMILIES`).
const FAMILIES: usize = 4096;
/// The largest number of nodes of the enumeration of an ellipsoid (`_NODES`).
const NODES: usize = 2_000_000;
/// The work allowed to the local search at one prime, in evaluations of the
/// polynomial (`_LOCAL_BUDGET`).
const LOCAL_BUDGET: i64 = 400_000;

// ---------------------------------------------------------------------------
// helpers

fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn square(b: &Basic) -> R {
    crate::core::power::pow(b, &Basic::int(2))
}
fn integer(n: &Int) -> Basic {
    Basic::integer(n.clone())
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn divides(d: &Int, n: &Int) -> bool {
    mod_floor(n, d).is_zero()
}
/// `_fraction_expr`.
fn fraction_expr(v: &Rat) -> R {
    Basic::rational(numer(v), denom(v))
}
/// `sum(a_i*b_i)`.
fn dot(a: &[Int], b: &[Int]) -> Int {
    a.iter().zip(b).fold(Int::ZERO, |s, (x, y)| s + x * y)
}
/// `sum(a_i*b_i)` of rational and integer vectors.
fn mixed_dot(a: &[Rat], b: &[Int]) -> Rat {
    a.iter().zip(b).fold(Rat::ZERO, |s, (x, y)| s + x * rat_from_int(y))
}
fn halved(n: &Int) -> Int {
    div_floor(n, &int(2))
}

/// The tuples of `itertools.product(range(low, high), repeat=n)`.
#[derive(Debug, Clone)]
pub(crate) struct Tuples {
    low: i64,
    high: i64,
    next: Option<Vec<i64>>,
}

impl Tuples {
    pub(crate) fn new(low: i64, high: i64, n: usize) -> Tuples {
        Tuples {
            low,
            high,
            next: if n > 0 && low >= high { None } else { Some(vec![low; n]) },
        }
    }
}

impl Iterator for Tuples {
    type Item = Vec<i64>;

    fn next(&mut self) -> Option<Vec<i64>> {
        let current: Vec<i64> = self.next.take()?;
        let mut following: Vec<i64> = current.clone();
        for i in (0..following.len()).rev() {
            following[i] += 1;
            if following[i] < self.high {
                self.next = Some(following);
                break;
            }
            following[i] = self.low;
        }
        Some(current)
    }
}

fn ints(v: &[i64]) -> Vec<Int> {
    v.iter().map(|c| int(*c)).collect()
}

/// Integer parameters `t_0, t_1, ...` (`param` as the base), avoiding the
/// names of the unknowns and the names given (`_Names`).
#[derive(Debug, Clone)]
struct Names {
    base: String,
    taken: BTreeSet<String>,
}

impl Names {
    fn new(base: &str, unknowns: &[Basic]) -> Names {
        Names {
            base: base.to_string(),
            taken: unknowns.iter().map(name_of).collect(),
        }
    }

    fn free_name(&self, name: &str) -> String {
        let mut name: String = name.to_string();
        while self.taken.contains(&name) {
            name.push('_');
        }
        name
    }

    fn fresh(&self, count: usize, used: &mut BTreeSet<String>) -> Vec<Basic> {
        let mut result: Vec<Basic> = Vec::new();
        let mut i: usize = 0;
        while result.len() < count {
            let name: String = self.free_name(&format!("{}_{}", self.base, i));
            if !used.contains(&name) {
                result.push(integer_symbol(&name));
                used.insert(name);
            }
            i += 1;
        }
        result
    }

    fn named(&self, name: &str) -> Basic {
        integer_symbol(&self.free_name(name))
    }
}

/// `_names`.
fn names_of(values: &[Basic]) -> BTreeSet<String> {
    values
        .iter()
        .flat_map(|v| v.free_symbols())
        .map(|s| name_of(&s))
        .collect()
}

/// A unimodular `U` (rows of an `n x n` matrix) with `M*U` in column echelon
/// form, and the rank: the columns of `U` from the rank on span the integer
/// kernel of `M` (`_column_echelon`).
fn column_echelon(rows: &[Vec<Int>], n: usize) -> (Matrix, usize) {
    let mut m: Matrix = rows.to_vec();
    let mut u: Matrix = (0..n)
        .map(|i| (0..n).map(|j| if i == j { Int::ONE } else { Int::ZERO }).collect())
        .collect();
    let mut rank: usize = 0;
    for r in 0..m.len() {
        if rank == n {
            break;
        }
        let nonzero: Vec<usize> = loop {
            let nonzero: Vec<usize> = (rank..n).filter(|&j| !m[r][j].is_zero()).collect();
            if nonzero.len() <= 1 {
                break nonzero;
            }
            let pivot: usize = *nonzero.iter().min_by_key(|&&j| abs(&m[r][j])).expect("not empty");
            for &j in nonzero.iter().filter(|&&j| j != pivot) {
                let factor: Int = div_floor(&m[r][j], &m[r][pivot]);
                for row in m.iter_mut().chain(u.iter_mut()) {
                    let term: Int = &factor * &row[pivot];
                    row[j] -= term;
                }
            }
        };
        if let Some(&j) = nonzero.first() {
            if j != rank {
                for row in m.iter_mut().chain(u.iter_mut()) {
                    row.swap(j, rank);
                }
            }
            rank += 1;
        }
    }
    (u, rank)
}

/// `U^t*A*U` (`_congruence`).
fn congruence(u: &Matrix, a: &Matrix) -> Matrix {
    let n: usize = u.len();
    let column = |j: usize| -> Vec<Int> { (0..n).map(|k| u[k][j].clone()).collect() };
    let columns: Matrix = (0..n).map(column).collect();
    let images: Matrix = columns
        .iter()
        .map(|c| a.iter().map(|row| dot(row, c)).collect())
        .collect();
    columns
        .iter()
        .map(|c| images.iter().map(|image| dot(c, image)).collect())
        .collect()
}

/// The inverse of a square integer matrix (Gauss–Jordan over Q), or `None`
/// for a singular one (`_inverse`).
fn inverse(a: &[Vec<Int>]) -> Option<FMatrix> {
    let n: usize = a.len();
    let mut m: FMatrix = (0..n)
        .map(|i| {
            let mut row: Vec<Rat> = a[i].iter().map(rat_from_int).collect();
            row.extend((0..n).map(|j| if i == j { Rat::ONE } else { Rat::ZERO }));
            row
        })
        .collect();
    for col in 0..n {
        let pivot: usize = (col..n).find(|&r| !m[r][col].is_zero())?;
        m.swap(col, pivot);
        let lead: Rat = m[col][col].clone();
        for v in m[col].iter_mut() {
            *v = &*v / &lead;
        }
        let row: Vec<Rat> = m[col].clone();
        for (r, other) in m.iter_mut().enumerate() {
            if r != col && !other[col].is_zero() {
                let f: Rat = other[col].clone();
                for (v, w) in other.iter_mut().zip(&row) {
                    *v -= &f * w;
                }
            }
        }
    }
    Some(m.into_iter().map(|row| row[n..].to_vec()).collect())
}

/// The inverse of a matrix known to be nondegenerate.
fn inverse_of(a: &[Vec<Int>]) -> PolyResult<FMatrix> {
    inverse(a).ok_or_else(|| arithmetic_error("a singular matrix".to_string()))
}

/// `U*values`, expanded (`_combine`).
fn combine(u: &Matrix, values: &[Basic]) -> PolyResult<Solution> {
    let mut result: Solution = Vec::new();
    for row in u {
        let mut terms: Vec<Basic> = Vec::new();
        for (c, v) in row.iter().zip(values) {
            if !c.is_zero() {
                terms.push(mul(&[integer(c), v.clone()])?);
            }
        }
        result.push(expand(&add(&terms)?)?);
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// the quadric

/// `F(x) = x^t*A*x/2 + b.x + c` of a quadratic equation (`_Quadric`).
#[derive(Debug, Clone)]
struct Quadric {
    a: Matrix,
    b: Vec<Int>,
    c: Int,
}

impl Quadric {
    fn new(eq: &DiophantineEquation) -> Quadric {
        let n: usize = eq.dimension;
        let entry = |i: usize, j: usize| {
            if i == j {
                int(2) * eq.square(i)
            } else {
                eq.product(i, j)
            }
        };
        Quadric {
            a: (0..n).map(|i| (0..n).map(|j| entry(i, j)).collect()).collect(),
            b: (0..n).map(|i| eq.linear(i)).collect(),
            c: eq.constant(),
        }
    }
}

/// The matrix over the rationals.
fn rational_matrix(a: &Matrix) -> FMatrix {
    a.iter().map(|row| row.iter().map(rat_from_int).collect()).collect()
}

/// Whether [`solve_quadratic`] is the solver of the equation: a quadratic in
/// three or more unknowns other than a sum of squares.
pub fn handles_quadratic(eq: &DiophantineEquation) -> bool {
    eq.total_degree == 2 && eq.dimension >= 3 && eq.kind != Some(GENERAL_SUM_OF_SQUARES)
}

/// Every integer solution of a quadratic equation in three or more unknowns,
/// as a set of points and of polynomial families in integer parameters (see
/// the module documentation); `NotImplemented` when they cannot be given
/// completely.
pub fn solve_quadratic(eq: &DiophantineEquation, param: &Basic) -> PolyResult<Solutions> {
    let q: Quadric = Quadric::new(eq);
    if eq.kind == Some(HOMOGENEOUS_TERNARY_QUADRATIC) || eq.kind == Some(HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL) {
        return match solve_ternary_quadratic(eq, param) {
            Err(PolyError::NotImplemented(message)) => {
                // a cone too large for Holzer's search: only 0 when the form is anisotropic (Hasse–Minkowski)
                if inverse(&q.a).is_some() && form_anisotropic_place(&rational_matrix(&q.a))?.is_some() {
                    return Ok([vec![Basic::zero(); 3]].into_iter().collect());
                }
                Err(PolyError::NotImplemented(message))
            }
            other => other,
        };
    }
    let names: Names = Names::new(&name_of(param), &eq.symbols);
    Ok(solve_quadric(&q, &names, eq)?.into_iter().collect())
}

/// `_solve_quadric`.
fn solve_quadric(quadric: &Quadric, names: &Names, eq: &DiophantineEquation) -> PolyResult<Vec<Solution>> {
    let n: usize = quadric.b.len();
    let (u, r) = column_echelon(&quadric.a, n);
    if r == n {
        return nondegenerate(quadric, names, eq);
    }
    let at: Matrix = congruence(&u, &quadric.a);
    let bt: Vec<Int> = (0..n)
        .map(|j| (0..n).fold(Int::ZERO, |s, k| s + &u[k][j] * &quadric.b[k]))
        .collect();
    let reduced: Quadric = Quadric {
        a: at[..r].iter().map(|row| row[..r].to_vec()).collect(),
        b: bt[..r].to_vec(),
        c: quadric.c.clone(),
    };
    let b2: Vec<Int> = bt[r..].to_vec();
    if b2.iter().any(|v| !v.is_zero()) {
        let (mut v, _) = column_echelon(std::slice::from_ref(&b2), n - r);
        let mut g: Int = (0..n - r).fold(Int::ZERO, |s, k| s + &b2[k] * &v[k][0]);
        if is_negative(&g) {
            for row in v.iter_mut() {
                row[0] = -&row[0];
            }
            g = -g;
        }
        let entry = |i: usize, j: usize| -> Int {
            if j < r {
                return u[i][j].clone();
            }
            (r..n).fold(Int::ZERO, |s, k| s + &u[i][k] * &v[k - r][j - r])
        };
        let w: Matrix = (0..n).map(|i| (0..n).map(|j| entry(i, j)).collect()).collect();
        return linear_direction(&reduced, &g, n - r, names)?
            .iter()
            .map(|family| combine(&w, family))
            .collect();
    }
    let mut families: Vec<Solution> = Vec::new();
    for mut family in solve_reduced(&reduced, names, eq)? {
        let mut used: BTreeSet<String> = names_of(&family);
        family.extend(names.fresh(n - r, &mut used));
        families.push(combine(&u, &family)?);
    }
    Ok(families)
}

/// The integer roots of `a*z**2 + e*z + f`, `a != 0`, in increasing order.
fn quadratic_roots(a: &Int, e: &Int, f: &Int) -> Vec<Int> {
    let disc: Int = e * e - int(4) * a * f;
    if is_negative(&disc) {
        return Vec::new();
    }
    let s: Int = isqrt(&disc);
    if &s * &s != disc {
        return Vec::new();
    }
    let double: Int = int(2) * a;
    let roots: BTreeSet<Int> = [-e + &s, -e - &s]
        .iter()
        .filter(|num| divides(&double, num))
        .map(|num| div_floor(num, &double))
        .collect();
    roots.into_iter().collect()
}

/// The solutions of a quadric of nondegenerate `A` in `r` unknowns
/// (`_solve_reduced`).
fn solve_reduced(quadric: &Quadric, names: &Names, eq: &DiophantineEquation) -> PolyResult<Vec<Solution>> {
    let Quadric { a, b, c } = quadric;
    match b.len() {
        0 => Ok(if c.is_zero() { vec![Vec::new()] } else { Vec::new() }),
        1 => {
            let roots: Vec<Int> = quadratic_roots(&halved(&a[0][0]), &b[0], c);
            Ok(roots.iter().map(|z| vec![integer(z)]).collect())
        }
        2 => {
            let t: Basic = names.named(&names.base);
            let coefficients: [Int; 6] = [
                halved(&a[0][0]),
                a[0][1].clone(),
                halved(&a[1][1]),
                b[0].clone(),
                b[1].clone(),
                c.clone(),
            ];
            let pairs = binary_quadratic(coefficients, &t)?;
            Ok(pairs.into_iter().map(|(u, v)| vec![u, v]).collect())
        }
        _ => solve_quadric(quadric, names, eq),
    }
}

/// The families of `G(y) + g*w1 = 0`, `G(y) = y^t*A*y/2 + b.y + c`, in the
/// unknowns `y` (`r` of them) and `w` (`k`): `y = y0 + g*s` for the classes
/// `y0` modulo `g` with `G(y0) = 0` modulo `g`, `w1 = -G(y)/g`, the other `w`
/// free (`_linear_direction`).
fn linear_direction(quadric: &Quadric, g: &Int, k: usize, names: &Names) -> PolyResult<Vec<Solution>> {
    let Quadric { a, b, c } = quadric;
    let r: usize = b.len();
    let value = |y: &[Int]| -> Int {
        let mut total: Int = c + dot(b, y);
        for i in 0..r {
            total += halved(&a[i][i]) * &y[i] * &y[i];
            for j in i + 1..r {
                total += &a[i][j] * &y[i] * &y[j];
            }
        }
        total
    };
    if g.pow(r) > int(CLASSES) {
        return Err(not_implemented(format!("too many classes modulo {} to list", g)));
    }
    // (without unknowns y there is one class, whatever g is)
    let modulus: i64 = if r == 0 {
        1
    } else {
        i64::try_from(g).expect("a small modulus")
    };
    let mut classes: Vec<Vec<Int>> = Vec::new();
    for y0 in Tuples::new(0, modulus, r) {
        crate::timeout::check()?;
        let y0: Vec<Int> = ints(&y0);
        if divides(g, &value(&y0)) {
            classes.push(y0);
        }
    }
    if classes.len() > FAMILIES {
        return Err(not_implemented(format!(
            "the solutions are {} families, too many to list",
            classes.len()
        )));
    }
    let mut families: Vec<Solution> = Vec::new();
    for y0 in classes {
        let mut used: BTreeSet<String> = BTreeSet::new();
        let s: Vec<Basic> = names.fresh(r, &mut used);
        let free: Vec<Basic> = names.fresh(k - 1, &mut used);
        // G(y0 + g*s)/g = G(y0)/g + gradient.s + g*(s^t*A*s/2)
        let mut terms: Vec<Basic> = vec![integer(&div_floor(&value(&y0), g))];
        for i in 0..r {
            let gradient: Int = dot(&a[i], &y0) + &b[i];
            terms.push(mul(&[integer(&gradient), s[i].clone()])?);
            terms.push(mul(&[integer(&(g * halved(&a[i][i]))), square(&s[i])?])?);
            for j in i + 1..r {
                terms.push(mul(&[integer(&(g * &a[i][j])), s[i].clone(), s[j].clone()])?);
            }
        }
        let w1: Basic = expand(&mul(&[Basic::int(-1), add(&terms)?])?)?;
        let mut family: Solution = Vec::new();
        for i in 0..r {
            family.push(expand(&add(&[integer(&y0[i]), mul(&[integer(g), s[i].clone()])?])?)?);
        }
        family.push(w1);
        family.extend(free);
        families.push(family);
    }
    Ok(families)
}

// ---------------------------------------------------------------------------
// nondegenerate forms

/// `_signature`.
fn signature(a: &Matrix) -> (usize, usize) {
    let (diagonal, _) = rational_diagonalization(&rational_matrix(a));
    let negative: usize = diagonal.iter().filter(|d| rat_is_negative(d)).count();
    let zero: usize = diagonal.iter().filter(|d| d.is_zero()).count();
    (diagonal.len() - negative - zero, negative)
}

/// `_nondegenerate`.
fn nondegenerate(quadric: &Quadric, names: &Names, eq: &DiophantineEquation) -> PolyResult<Vec<Solution>> {
    let Quadric { a, b, c } = quadric;
    let n: usize = b.len();
    let inverse: FMatrix = inverse_of(a)?;
    let x0: Vec<Rat> = inverse.iter().map(|row| -mixed_dot(row, b)).collect();
    let m: Rat = -(rat_from_int(c) + mixed_dot(&x0, b) / rat(2, 1));
    let vertex: Vec<Solution> = if x0.iter().all(|v| v.is_int()) {
        vec![x0.iter().map(|v| integer(&numer(v))).collect()]
    } else {
        Vec::new()
    };
    let (positive, negative) = signature(a);
    if positive == 0 || negative == 0 {
        if m.is_zero() {
            return Ok(vertex);
        }
        if rat_is_negative(&m) == (positive > 0) {
            return Ok(Vec::new());
        }
        let points: Vec<Vec<Int>> = if positive > 0 {
            ellipsoid_points(a, b, c)?
        } else {
            let opposite = |v: &[Int]| -> Vec<Int> { v.iter().map(|x| -x).collect() };
            let negated: Matrix = a.iter().map(|row| opposite(row)).collect();
            ellipsoid_points(&negated, &opposite(b), &-c)?
        };
        return Ok(points.iter().map(|p| p.iter().map(integer).collect()).collect());
    }
    let gram: FMatrix = rational_matrix(a);
    if m.is_zero() {
        if form_anisotropic_place(&gram)?.is_some() {
            return Ok(vertex);
        }
        if n == 3 {
            return shifted_cone(a, &x0, names);
        }
        if n == 4 {
            return quaternary_cone(a, &x0, names);
        }
        return Err(not_implemented(format!(
            "{} = 0 is a cone in {} unknowns: no solver for its integer points",
            printed(&eq.equation),
            n
        )));
    }
    // Q(x - x0) = m with Q(v) = v^t*A*v/2: no rational solution, or no p-adic integral one
    if represents_rationally(&gram, &(rat(2, 1) * &m))?.is_some() {
        return Ok(Vec::new());
    }
    if quadric_obstruction(&quadric_terms(quadric), n, &inverse, &m)?.is_some() {
        return Ok(Vec::new());
    }
    Err(not_implemented(format!(
        "{} = 0 has infinitely many integer solutions or none, which are not a finite union of polynomial families \
         in general: see integer_points and quadratic_point",
        printed(&eq.equation)
    )))
}

/// The terms of `x^t*A*x/2 + b.x + c` (`_quadric_terms`).
fn quadric_terms(quadric: &Quadric) -> Terms {
    let Quadric { a, b, c } = quadric;
    let n: usize = b.len();
    let unit = |indices: &[usize]| -> Vec<u32> {
        (0..n)
            .map(|j| indices.iter().filter(|&&i| i == j).count() as u32)
            .collect()
    };
    let mut terms: Terms = vec![(c.clone(), unit(&[]))];
    for i in 0..n {
        terms.push((halved(&a[i][i]), unit(&[i, i])));
        terms.push((b[i].clone(), unit(&[i])));
        for (j, entry) in a[i].iter().enumerate().skip(i + 1) {
            terms.push((entry.clone(), unit(&[i, j])));
        }
    }
    terms.retain(|(coefficient, _)| !coefficient.is_zero());
    terms
}

/// A modulus without solutions, at the primes where a nondegenerate quadric
/// may have no `p`-adic integral point: 2 and those dividing the determinant
/// or `m` (`_quadric_obstruction`, given the inverse of the matrix).
fn quadric_obstruction(terms: &Terms, n: usize, inverse: &FMatrix, m: &Rat) -> PolyResult<Option<Int>> {
    let denominator: Int = inverse.iter().flatten().fold(Int::ONE, |l, v| lcm(&l, &denom(v)));
    let determinant_part: Int = denominator * abs(&numer(m)) * denom(m);
    let mut primes: BTreeSet<i64> = [2, 3].into_iter().collect();
    for p in factorint(&determinant_part, None).into_keys() {
        if let Ok(p) = i64::try_from(&p) {
            if p > 1 && p < 1000 {
                primes.insert(p);
            }
        }
    }
    obstruction(terms, n, &primes.into_iter().collect::<Vec<i64>>(), 8)
}

/// The least and the largest integer `z` with `(z - center)**2 <= radius2`
/// (`_int_range`; an empty range when the first is larger).
fn int_range(center: &Rat, radius2: &Rat) -> (Int, Int) {
    if rat_is_negative(radius2) {
        return (Int::ONE, Int::ZERO);
    }
    let s: Int = isqrt(&rat_floor(radius2));
    let base: Int = rat_floor(center);
    let outside = |z: &Int| -> bool {
        let d: Rat = rat_from_int(z) - center;
        &d * &d > *radius2
    };
    let mut hi: Int = &base + &s + int(2);
    while rat_from_int(&hi) > *center && outside(&hi) {
        hi -= Int::ONE;
    }
    let mut lo: Int = base - s - int(2);
    while rat_from_int(&lo) < *center && outside(&lo) {
        lo += Int::ONE;
    }
    (lo, hi)
}

/// The state of the enumeration of [`ellipsoid_points`].
struct Ellipsoid<'a> {
    a: &'a Matrix,
    inverses: Vec<FMatrix>,
    found: Vec<Vec<Int>>,
    nodes: usize,
}

impl Ellipsoid<'_> {
    fn search(&mut self, k: usize, beta: &[Int], gamma: &Int, prefix: &mut Vec<Int>) -> PolyResult<()> {
        crate::timeout::check()?;
        self.nodes += 1;
        if self.nodes > NODES {
            return Err(not_implemented(
                "the ellipsoid has too many integer points to list".to_string(),
            ));
        }
        let a: Int = halved(&self.a[k][k]);
        if k == self.a.len() - 1 {
            for z in quadratic_roots(&a, &beta[0], gamma) {
                let mut point: Vec<Int> = prefix.clone();
                point.push(z);
                self.found.push(point);
            }
            return Ok(());
        }
        let inverse: &FMatrix = &self.inverses[k];
        let center: Vec<Rat> = inverse.iter().map(|row| -mixed_dot(row, beta)).collect();
        let minimum: Rat = rat_from_int(gamma) + mixed_dot(&center, beta) / rat(2, 1);
        if !rat_is_negative(&minimum) && !minimum.is_zero() {
            return Ok(());
        }
        let (mut z, hi) = int_range(&center[0], &(rat(-2, 1) * &minimum * &inverse[0][0]));
        while z <= hi {
            let next: Vec<Int> = (1..beta.len()).map(|j| &beta[j] + &self.a[k + j][k] * &z).collect();
            let value: Int = gamma + &beta[0] * &z + &a * &z * &z;
            prefix.push(z.clone());
            self.search(k + 1, &next, &value, prefix)?;
            prefix.pop();
            z += Int::ONE;
        }
        Ok(())
    }
}

/// The integer zeros of `x^t*A*x/2 + b.x + c` for a positive definite `A`:
/// the range of each coordinate from the projection of the ellipsoid of the
/// remaining ones (`_ellipsoid_points`).
fn ellipsoid_points(a: &Matrix, b: &[Int], c: &Int) -> PolyResult<Vec<Vec<Int>>> {
    let n: usize = b.len();
    let mut inverses: Vec<FMatrix> = Vec::new();
    for k in 0..n {
        let block: Matrix = a[k..].iter().map(|row| row[k..].to_vec()).collect();
        inverses.push(inverse_of(&block)?);
    }
    let mut state = Ellipsoid {
        a,
        inverses,
        found: Vec::new(),
        nodes: 0,
    };
    state.search(0, b, c, &mut Vec::new())?;
    Ok(state.found)
}

/// The integer points of the cone `Q(x - x0) = 0` in three unknowns (`Q`
/// isotropic): `x = x0 + u/D` for the zeros `u = k*F(p, q)` of `Q` with `u =
/// -D*x0` modulo `D` (`_shifted_cone`).
fn shifted_cone(a: &Matrix, x0: &[Rat], names: &Names) -> PolyResult<Vec<Solution>> {
    let form: TernaryForm = ternary_form(a);
    let families = cone_families(&form).ok_or_else(|| {
        let coefficients: Vec<String> = form.iter().map(|c| c.to_string()).collect();
        not_implemented(format!(
            "the cone with the form ({}) is too large for the search of a point",
            coefficients.join(", ")
        ))
    })?;
    let d: Int = x0.iter().fold(Int::ONE, |l, v| lcm(&l, &denom(v)));
    let shift: Vec<Int> = x0
        .iter()
        .map(|v| mod_floor(&numer(&-(v * rat_from_int(&d))), &d))
        .collect();
    let [k, p, q]: [Basic; 3] = ["k", "p", "q"].map(|name| names.named(name));
    let count: Int = Int::from(families.len()) * &d * &d;
    if count > Int::from(FAMILIES) {
        return Err(not_implemented(format!(
            "the cone has {} classes of points modulo {}, too many to list",
            count, d
        )));
    }
    let modulus: i64 = i64::try_from(&d).expect("a small modulus");
    // residue + multiple*parameter (the parameter itself for D = 1)
    let class = |residue: &Int, multiple: &Int, parameter: &Basic| -> R {
        if d.is_one() {
            return Ok(parameter.clone());
        }
        add(&[integer(residue), mul(&[integer(multiple), parameter.clone()])?])
    };
    let scale: Basic = fraction_expr(&rat_from_parts(Int::ONE, d.clone()))?;
    let mut result: Vec<Solution> = Vec::new();
    for family in families {
        for class_of in Tuples::new(0, modulus, 2) {
            crate::timeout::check()?;
            let (p0, q0): (Int, Int) = (int(class_of[0]), int(class_of[1]));
            let values: Vec<Int> = family
                .iter()
                .map(|g| mod_floor(&(&g[0] * &p0 * &p0 + &g[1] * &p0 * &q0 + &g[2] * &q0 * &q0), &d))
                .collect();
            let hit: Option<Int> = (0..modulus)
                .map(int)
                .find(|kk| values.iter().zip(&shift).all(|(v, w)| divides(&d, &(kk * v - w))));
            let k1: Int = match hit {
                Some(k1) => k1,
                None => continue,
            };
            let h: Int = div_floor(&d, &values.iter().fold(d.clone(), |g, v| gcd(&g, v)));
            let kk: Basic = class(&k1, &h, &k)?;
            let pp: Basic = class(&p0, &d, &p)?;
            let qq: Basic = class(&q0, &d, &q)?;
            let mut point: Solution = Vec::new();
            for (x, g) in x0.iter().zip(&family) {
                let value: Basic = add(&[
                    mul(&[integer(&g[0]), square(&pp)?])?,
                    mul(&[integer(&g[1]), pp.clone(), qq.clone()])?,
                    mul(&[integer(&g[2]), square(&qq)?])?,
                ])?;
                point.push(expand(&add(&[
                    fraction_expr(x)?,
                    mul(&[scale.clone(), kk.clone(), value])?,
                ])?)?);
            }
            result.push(point);
        }
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// cones in four unknowns

/// A polynomial with rational coefficients in the parameters of a family: the
/// nonzero coefficient of each vector of exponents (`_Polynomial`).
type Polynomial = BTreeMap<Vec<u32>, Rat>;
/// Classes of the parameters of a family: the residue and the modulus of each
/// parameter (`_Classes`).
type Classes = (Vec<i64>, Vec<i64>);

/// The largest number of classes of the parameters which are enumerated
/// (`_PARAMETER_CLASSES`).
const PARAMETER_CLASSES: i64 = 300_000;
/// The hyperplane sections tried in the search of a zero of a quaternary form
/// (`_SECTIONS`).
const SECTIONS: usize = 400;
/// The largest set of classes whose stabiliser is computed (`_STABILISED`).
const STABILISED: usize = 1024;
/// The zeros of a quaternary form whose families are compared.
const COMPARED_ZEROS: usize = 24;

/// `_constant`.
fn constant(c: &Rat, n: usize) -> Polynomial {
    let mut result: Polynomial = Polynomial::new();
    if !c.is_zero() {
        result.insert(vec![0; n], c.clone());
    }
    result
}

/// `_variable`.
fn variable(i: usize, n: usize) -> Polynomial {
    Polynomial::from([((0..n).map(|j| u32::from(j == i)).collect(), Rat::ONE)])
}

/// Add a term, without keeping a zero coefficient.
fn add_term(p: &mut Polynomial, exponents: Vec<u32>, c: Rat) {
    let value: Rat = match p.remove(&exponents) {
        Some(old) => old + c,
        None => c,
    };
    if !value.is_zero() {
        p.insert(exponents, value);
    }
}

/// `_plus`.
fn plus(terms: &[Polynomial]) -> Polynomial {
    let mut result: Polynomial = Polynomial::new();
    for (m, c) in terms.iter().flatten() {
        add_term(&mut result, m.clone(), c.clone());
    }
    result
}

/// `_times`.
fn times(p: &Polynomial, q: &Polynomial) -> Polynomial {
    let mut result: Polynomial = Polynomial::new();
    for (m1, c1) in p {
        for (m2, c2) in q {
            add_term(&mut result, m1.iter().zip(m2).map(|(a, b)| a + b).collect(), c1 * c2);
        }
    }
    result
}

/// `_scaled`.
fn scaled(p: &Polynomial, c: &Rat) -> Polynomial {
    if c.is_zero() {
        return Polynomial::new();
    }
    p.iter().map(|(m, v)| (m.clone(), v * c)).collect()
}

/// `_scaled` by an integer.
fn multiple(p: &Polynomial, c: &Int) -> Polynomial {
    scaled(p, &rat_from_int(c))
}

/// The common denominator of the coefficients of some polynomials.
fn common_denominator(polynomials: &[Polynomial]) -> Int {
    polynomials
        .iter()
        .flat_map(|p| p.values())
        .fold(Int::ONE, |l, c| lcm(&l, &denom(c)))
}

/// A polynomial times its common denominator, modulo this denominator: whether
/// its values, or the coefficients on a class of the parameters, are integers
/// depends on nothing else, and the denominators of the classes which are
/// enumerated are small (`_value_at`, where the Python adds the integers over
/// the common denominator).
struct Fractional {
    denominator: i64,
    terms: Vec<(i64, Vec<u32>)>,
}

impl Fractional {
    fn new(p: &Polynomial) -> Fractional {
        let common: Int = common_denominator(std::slice::from_ref(p));
        let small = |v: &Int| -> i64 { i64::try_from(v).expect("a small denominator") };
        Fractional {
            denominator: small(&common),
            terms: p
                .iter()
                .map(|(m, c)| {
                    (
                        small(&mod_floor(&numer(&(c * rat_from_int(&common))), &common)),
                        m.clone(),
                    )
                })
                .collect(),
        }
    }

    /// The numerator of the fractional part of the value at the point.
    fn value(&self, point: &[i64]) -> i64 {
        let d: i64 = self.denominator;
        let mut total: i64 = 0;
        for (c, m) in &self.terms {
            let mut term: i64 = *c;
            for (v, e) in point.iter().zip(m) {
                for _ in 0..*e {
                    term = term * v.rem_euclid(d) % d;
                }
            }
            total = (total + term) % d;
        }
        total
    }

    /// Whether the value at the point is an integer.
    fn is_integral(&self, point: &[i64]) -> bool {
        self.value(point) == 0
    }

    /// Whether the coefficients at `residues[i] + moduli[i]*t_i` are integers:
    /// the coefficient of `t**b` is the sum over the monomials `x**m` with `m >=
    /// b` of `c_m*prod(binomial(m_i, b_i)*residues_i**(m_i -
    /// b_i)*moduli_i**b_i)`.
    fn has_integral_coefficients(&self, (residues, moduli): &Classes) -> bool {
        let d: i64 = self.denominator;
        let power = |v: i64, e: u32| -> i64 { (0..e).fold(1 % d, |t, _| t * v.rem_euclid(d) % d) };
        let mut sums: BTreeMap<Vec<u32>, i64> = BTreeMap::new();
        for (c, m) in &self.terms {
            let mut expanded: Vec<(Vec<u32>, i64)> = vec![(Vec::new(), *c)];
            for ((e, r), modulus) in m.iter().zip(residues).zip(moduli) {
                expanded = expanded
                    .iter()
                    .flat_map(|(b, term)| {
                        (0..=*e).map(move |f| {
                            let mut b: Vec<u32> = b.clone();
                            b.push(f);
                            let binomial: i64 = (0..f).fold(1i64, |t, i| t * i64::from(e - i) / i64::from(i + 1));
                            (
                                b,
                                term * (binomial % d) % d * power(*r, e - f) % d * power(*modulus, f) % d,
                            )
                        })
                    })
                    .collect();
            }
            for (b, term) in expanded {
                let sum: &mut i64 = sums.entry(b).or_insert(0);
                *sum = (*sum + term) % d;
            }
        }
        sums.values().all(|v| *v == 0)
    }
}

/// The `d = d0 + h*t` with `a*d = b` modulo `m`, as `d = d1 + h1*t`, or `None`
/// when there is none (`_congruence_step`).
fn congruence_step((d0, h): (i64, i64), a: i64, b: i64, m: i64) -> Option<(i64, i64)> {
    let g: i64 = i64::try_from(&gcd(&int(a * h), &int(m))).ok()?;
    let rest: i64 = b - a * d0;
    if rest % g != 0 {
        return None;
    }
    let m1: i64 = m / g;
    let t0: i64 = if m1 > 1 {
        let inverse: i64 = i64::try_from(&mod_inverse(&int(a * h / g), &int(m1))?).ok()?;
        (rest / g).rem_euclid(m1) * inverse % m1
    } else {
        0
    };
    let h1: i64 = h * m1;
    Some(((d0 + h * t0).rem_euclid(h1), h1))
}

/// The modulus of the classes of `count` parameters, when they are few enough.
fn classes_modulus(coordinates: &[Polynomial], count: usize) -> PolyResult<i64> {
    let modulus: Int = common_denominator(coordinates);
    let classes: Int = modulus.pow(count);
    match i64::try_from(&modulus) {
        Ok(small) if classes <= int(PARAMETER_CLASSES) => Ok(small),
        _ => Err(not_implemented(format!(
            "the parameters have {} classes modulo {}, too many to list",
            classes, modulus
        ))),
    }
}

/// The classes of the parameters on which every coordinate is an integer:
/// those of the parameters other than `linear` modulo the common denominator
/// `L` of the coefficients (on which the integrality depends only), and for
/// each of them the values of the parameter `linear`, in which the coordinates
/// are affine, by linear congruences (`_integral_classes`).
fn integral_classes(
    coordinates: &[Polynomial],
    fractional: &[Fractional],
    n: usize,
    linear: Option<usize>,
) -> PolyResult<Vec<Classes>> {
    let enumerated: Vec<usize> = (0..n).filter(|i| Some(*i) != linear).collect();
    let modulus: i64 = classes_modulus(coordinates, enumerated.len())?;
    let mut result: Vec<Classes> = Vec::new();
    for values in Tuples::new(0, modulus, enumerated.len()) {
        crate::timeout::check()?;
        let mut point: Vec<i64> = vec![0; n];
        for (i, v) in enumerated.iter().zip(&values) {
            point[*i] = *v;
        }
        let mut moduli: Vec<i64> = vec![modulus; n];
        let Some(k) = linear else {
            if fractional.iter().all(|p| p.is_integral(&point)) {
                result.push((point, moduli));
            }
            continue;
        };
        let mut class: Option<(i64, i64)> = Some((0, 1));
        for p in fractional {
            let Some(known) = class else { break };
            let alpha: i64 = p.value(&point);
            point[k] = 1;
            let beta: i64 = p.value(&point) - alpha;
            point[k] = 0;
            // (beta*d + alpha)/denominator is an integer
            class = congruence_step(known, beta, -alpha, p.denominator);
        }
        if let Some((d0, h)) = class {
            (point[k], moduli[k]) = (d0, h);
            result.push((point, moduli));
        }
    }
    if let Some(k) = linear {
        if result.iter().all(|(residues, _)| residues[k] == 0) {
            // k = 0 modulo its step h(c) on the class c: the union over the classes is the union, over the steps h,
            // of the k = 0 modulo h on the classes whose step divides h, whose classes merge better (all of them for
            // the largest step)
            let steps: BTreeSet<i64> = result.iter().map(|(_, moduli)| moduli[k]).collect();
            let mut joined: Vec<Classes> = Vec::new();
            for h in steps {
                for (residues, moduli) in result.iter().filter(|(_, moduli)| h % moduli[k] == 0) {
                    let mut moduli: Vec<i64> = moduli.clone();
                    moduli[k] = h;
                    joined.push((residues.clone(), moduli));
                }
            }
            result = joined;
        }
    }
    Ok(result)
}

/// Fewer classes with the same union: the classes which differ only in the
/// residue of one parameter, the residues a coset of a subgroup, are merged
/// into the coset (when the coefficients of the family stay integers), until no
/// more are (`_merged_classes`).
fn merged_classes(classes: Vec<Classes>, fractional: &[Fractional], n: usize) -> PolyResult<Vec<Classes>> {
    let mut current: BTreeSet<Classes> = classes.into_iter().collect();
    let mut changed: bool = true;
    while changed {
        changed = false;
        for i in 0..n {
            crate::timeout::check()?;
            let mut groups: BTreeMap<Classes, Vec<Classes>> = BTreeMap::new();
            for (residues, moduli) in &current {
                let mut others: Vec<i64> = residues.clone();
                others.remove(i);
                groups
                    .entry((others, moduli.clone()))
                    .or_default()
                    .push((residues.clone(), moduli.clone()));
            }
            let mut merged: BTreeSet<Classes> = BTreeSet::new();
            for ((_, moduli), members) in groups {
                let m: i64 = moduli[i];
                let present: BTreeSet<i64> = members.iter().map(|(residues, _)| residues[i]).collect();
                let size: i64 = present.len() as i64;
                if size > 1 && m % size == 0 {
                    let step: i64 = m / size;
                    let first: i64 = present.first().copied().unwrap_or(0);
                    if present == (0..size).map(|j| (first + step * j) % m).collect() {
                        let mut candidate: Classes = members[0].clone();
                        candidate.0[i] = first % step;
                        candidate.1[i] = step;
                        if fractional.iter().all(|p| p.has_integral_coefficients(&candidate)) {
                            merged.insert(candidate);
                            changed = true;
                            continue;
                        }
                    }
                }
                merged.extend(members);
            }
            current = merged;
        }
    }
    Ok(current.into_iter().collect())
}

/// `p` at `x_i = constants[i] + sum(matrix[i][j]*t_j)` (`_substituted`).
fn substituted(p: &Polynomial, constants: &[i64], matrix: &[Vec<i64>]) -> Polynomial {
    let n: usize = constants.len();
    let images: Vec<Polynomial> = (0..n)
        .map(|i| {
            let mut terms: Vec<Polynomial> = vec![constant(&rat(constants[i], 1), n)];
            terms.extend((0..n).map(|j| multiple(&variable(j, n), &int(matrix[i][j]))));
            plus(&terms)
        })
        .collect();
    let mut powers: BTreeMap<(usize, u32), Polynomial> = BTreeMap::new();
    let mut result: Polynomial = Polynomial::new();
    for (m, c) in p {
        let mut term: Polynomial = constant(c, n);
        for (i, e) in m.iter().enumerate().filter(|(_, e)| **e > 0) {
            let power: &Polynomial = powers
                .entry((i, *e))
                .or_insert_with(|| (1..*e).fold(images[i].clone(), |q, _| times(&q, &images[i])));
            term = times(&term, power);
        }
        for (m, c) in term {
            add_term(&mut result, m, c);
        }
    }
    result
}

/// The coordinates at `residues[i] + moduli[i]*t_i` (`_shifted`).
fn shifted(coordinates: &[Polynomial], (residues, moduli): &Classes) -> Vec<Polynomial> {
    let n: usize = residues.len();
    let matrix: Vec<Vec<i64>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { moduli[i] } else { 0 }).collect())
        .collect();
    coordinates.iter().map(|p| substituted(p, residues, &matrix)).collect()
}

/// Whether the coefficients of the coordinates are integers.
fn is_integral_family(family: &[Polynomial]) -> bool {
    family.iter().flat_map(|p| p.values()).all(|c| c.is_int())
}

/// The class `c + h` modulo `modulus`.
fn translated(c: &[i64], h: &[i64], modulus: i64) -> Vec<i64> {
    c.iter().zip(h).map(|(a, b)| (a + b).rem_euclid(modulus)).collect()
}

/// The set of at most [`STABILISED`] classes modulo `modulus` as cosets `c + H`
/// of its stabiliser `H = {h: classes + h = classes}`: the representatives and a
/// basis (the columns) of the lattice of the integer vectors whose class is in
/// `H` (`_cosets`; the larger sets do not reach it, in the Python either).
fn cosets(classes: &BTreeSet<Vec<i64>>, modulus: i64) -> PolyResult<(Vec<Vec<i64>>, Vec<Vec<i64>>)> {
    let Some(first) = classes.first() else {
        return Ok((Vec::new(), Vec::new()));
    };
    let opposite: Vec<i64> = first.iter().map(|v| -v).collect();
    let differences: BTreeSet<Vec<i64>> = classes.iter().map(|c| translated(c, &opposite, modulus)).collect();
    let table: HashSet<&Vec<i64>> = classes.iter().collect();
    let mut stabiliser: Vec<Vec<i64>> = Vec::new();
    for h in differences {
        crate::timeout::check()?;
        if classes.iter().all(|c| table.contains(&translated(c, &h, modulus))) {
            stabiliser.push(h);
        }
    }
    let basis: Vec<Vec<i64>> = subgroup_basis(&stabiliser, modulus, first.len())?;
    let mut remaining: BTreeSet<Vec<i64>> = classes.clone();
    let mut representatives: Vec<Vec<i64>> = Vec::new();
    while let Some(c) = remaining.first().cloned() {
        for h in &stabiliser {
            remaining.remove(&translated(&c, h, modulus));
        }
        representatives.push(c);
    }
    Ok((representatives, basis))
}

/// A basis (the columns) of the lattice of the integer vectors whose class
/// modulo `modulus` is in the subgroup (`_subgroup_basis`).
fn subgroup_basis(subgroup: &[Vec<i64>], modulus: i64, m: usize) -> PolyResult<Vec<Vec<i64>>> {
    let members: Vec<&Vec<i64>> = subgroup.iter().filter(|h| h.iter().any(|v| *v != 0)).collect();
    let rows: Matrix = (0..m)
        .map(|i| {
            (0..m)
                .map(|j| if i == j { int(modulus) } else { Int::ZERO })
                .chain(members.iter().map(|h| int(h[i])))
                .collect()
        })
        .collect();
    let (h, _) = hermite_normal_form_with_transform(&rows);
    let mut basis: Matrix = h.iter().map(|row| row[..m].to_vec()).collect();
    if m == 2 {
        // Lagrange's reduction: the shortest basis, so that the families have small coefficients
        let column = |j: usize| -> Vec<Int> { basis.iter().map(|row| row[j].clone()).collect() };
        let (mut u, mut v): (Vec<Int>, Vec<Int>) = (column(0), column(1));
        loop {
            if dot(&u, &u) > dot(&v, &v) {
                std::mem::swap(&mut u, &mut v);
            }
            let k: Int = round_half_even(&rat_from_parts(dot(&u, &v), dot(&u, &u)));
            if k.is_zero() {
                break;
            }
            v = v.iter().zip(&u).map(|(a, b)| a - &k * b).collect();
        }
        basis = u.into_iter().zip(v).map(|(a, b)| vec![a, b]).collect();
    }
    basis
        .iter()
        .map(|row| {
            row.iter()
                .map(|v| i64::try_from(v).map_err(|_| arithmetic_error("a basis of large entries".to_string())))
                .collect()
        })
        .collect()
}

/// The families of coordinates which are bilinear forms in `(p, q)` and `(r,
/// s)`: for each class of `(r, s)` modulo the common denominator `L`, the
/// classes of `(p, q)` on which they are integers are a subgroup `H`; for each
/// such `H`, the `(r, s)` whose subgroup contains `H` are a subgroup too, and
/// the two lattices give one family (whose coefficients are integers: it is
/// multilinear and takes integer values) (`_bilinear_families`).
fn bilinear_families(coordinates: &[Polynomial]) -> PolyResult<Vec<Vec<Polynomial>>> {
    let modulus: i64 = classes_modulus(coordinates, 4)?;
    let fractional: Vec<Fractional> = coordinates.iter().map(Fractional::new).collect();
    let pairs: Vec<Vec<i64>> = Tuples::new(0, modulus, 2).collect();
    // the sets of pairs by their indices, in the lexicographic order of the pairs
    let mut valid: Vec<BTreeSet<usize>> = Vec::new();
    for rs in &pairs {
        crate::timeout::check()?;
        let integral = |pq: &[i64]| -> bool {
            let point: [i64; 4] = [pq[0], pq[1], rs[0], rs[1]];
            fractional.iter().all(|p| p.is_integral(&point))
        };
        valid.push((0..pairs.len()).filter(|i| integral(&pairs[*i])).collect());
    }
    let mut subgroups: Vec<BTreeSet<usize>> = valid.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
    subgroups.sort_by_key(|h| std::cmp::Reverse(h.len()));
    let mut chosen: Vec<(BTreeSet<usize>, BTreeSet<usize>)> = Vec::new();
    for h in subgroups {
        let r: BTreeSet<usize> = (0..pairs.len()).filter(|i| valid[*i].is_superset(&h)).collect();
        if !chosen.iter().any(|(h1, r1)| h.is_subset(h1) && r.is_subset(r1)) {
            chosen.push((h, r));
        }
    }
    let mut result: Vec<Vec<Polynomial>> = Vec::new();
    for (h, r) in &chosen {
        let members = |set: &BTreeSet<usize>| -> Vec<Vec<i64>> { set.iter().map(|i| pairs[*i].clone()).collect() };
        let first: Vec<Vec<i64>> = subgroup_basis(&members(h), modulus, 2)?;
        let second: Vec<Vec<i64>> = subgroup_basis(&members(r), modulus, 2)?;
        let matrix: Vec<Vec<i64>> = vec![
            vec![first[0][0], first[0][1], 0, 0],
            vec![first[1][0], first[1][1], 0, 0],
            vec![0, 0, second[0][0], second[0][1]],
            vec![0, 0, second[1][0], second[1][1]],
        ];
        let family: Vec<Polynomial> = coordinates.iter().map(|p| substituted(p, &[0; 4], &matrix)).collect();
        if !is_integral_family(&family) {
            return Err(arithmetic_error("a bilinear family is not integral".to_string()));
        }
        result.push(family);
    }
    Ok(result)
}

/// The classes with the residues `c` modulo `modulus` of the enumerated
/// parameters and `k0` modulo `h` of the parameter `linear` (`_full_class`).
struct ClassShape<'a> {
    enumerated: &'a [usize],
    n: usize,
    modulus: i64,
    linear: Option<usize>,
    k0: i64,
    h: i64,
}

impl ClassShape<'_> {
    fn full_class(&self, c: &[i64]) -> Classes {
        let mut residues: Vec<i64> = vec![0; self.n];
        let mut moduli: Vec<i64> = vec![self.modulus; self.n];
        for (i, v) in self.enumerated.iter().zip(c) {
            residues[*i] = *v;
        }
        if let Some(k) = self.linear {
            (residues[k], moduli[k]) = (self.k0, self.h);
        }
        (residues, moduli)
    }

    /// The constants and the matrix of the coset of `c` by the lattice of the
    /// `basis`.
    fn substitution(&self, c: &[i64], basis: &[Vec<i64>]) -> (Vec<i64>, Vec<Vec<i64>>) {
        let mut matrix: Vec<Vec<i64>> = vec![vec![0; self.n]; self.n];
        for (a, i) in self.enumerated.iter().enumerate() {
            for (b, j) in self.enumerated.iter().enumerate() {
                matrix[*i][*j] = basis[a][b];
            }
        }
        if let Some(k) = self.linear {
            matrix[k][k] = self.h;
        }
        (self.full_class(c).0, matrix)
    }
}

/// The families of the classes of the parameters: for each class of the
/// parameter `linear`, the classes of the others as cosets of a lattice
/// ([`cosets`]), each one family (those whose coefficients are not integers
/// class by class, merged by [`merged_classes`]) (`_lattice_families`).
fn lattice_families(
    classes: &[Classes],
    coordinates: &[Polynomial],
    fractional: &[Fractional],
    n: usize,
    linear: Option<usize>,
) -> PolyResult<Vec<Vec<Polynomial>>> {
    let enumerated: Vec<usize> = (0..n).filter(|i| Some(*i) != linear).collect();
    let mut groups: BTreeMap<(i64, i64), BTreeSet<Vec<i64>>> = BTreeMap::new();
    let mut modulus: i64 = 1;
    for (residues, moduli) in classes {
        modulus = moduli[enumerated[0]];
        let key: (i64, i64) = linear.map_or((0, 1), |k| (residues[k], moduli[k]));
        groups
            .entry(key)
            .or_default()
            .insert(enumerated.iter().map(|i| residues[*i]).collect());
    }
    let mut result: Vec<Vec<Polynomial>> = Vec::new();
    for ((k0, h), members) in &groups {
        let shape = ClassShape {
            enumerated: &enumerated,
            n,
            modulus,
            linear,
            k0: *k0,
            h: *h,
        };
        let everything: Vec<Classes> = members.iter().map(|c| shape.full_class(c)).collect();
        let merged: Vec<Classes> = merged_classes(everything, fractional, n)?;
        if members.len() > STABILISED {
            // no stabiliser computed: the cosets would be the classes themselves, the merge is better
            result.extend(merged.iter().map(|class| shifted(coordinates, class)));
            continue;
        }
        let mut lattices: Vec<Vec<Polynomial>> = Vec::new();
        let mut rest: Vec<Classes> = Vec::new();
        let (representatives, basis) = cosets(members, modulus)?;
        for representative in representatives {
            crate::timeout::check()?;
            let (constants, matrix) = shape.substitution(&representative, &basis);
            let family: Vec<Polynomial> = coordinates
                .iter()
                .map(|p| substituted(p, &constants, &matrix))
                .collect();
            if is_integral_family(&family) {
                lattices.push(family);
                continue;
            }
            // the classes of the coset, one by one
            let mut coset: BTreeSet<Vec<i64>> = BTreeSet::from([representative.clone()]);
            let mut pending: Vec<Vec<i64>> = vec![representative];
            while let Some(c) = pending.pop() {
                for column in 0..enumerated.len() {
                    let step: Vec<i64> = basis.iter().map(|row| row[column]).collect();
                    let image: Vec<i64> = translated(&c, &step, modulus);
                    if coset.insert(image.clone()) {
                        pending.push(image);
                    }
                }
            }
            rest.extend(coset.iter().map(|c| shape.full_class(c)));
        }
        let rest: Vec<Classes> = merged_classes(rest, fractional, n)?;
        lattices.extend(rest.iter().map(|class| shifted(coordinates, class)));
        // or the classes merged parameter by parameter, if fewer
        if merged.len() < lattices.len() {
            lattices = merged.iter().map(|class| shifted(coordinates, class)).collect();
        }
        result.extend(lattices);
    }
    Ok(result)
}

/// `v^t*A*v/2` (`_form_value`).
fn form_value(a: &Matrix, v: &[Int]) -> Int {
    halved(&a.iter().zip(v).fold(Int::ZERO, |s, (row, x)| s + x * dot(row, v)))
}

/// The primitive vector on the line of a nonzero one, its first nonzero
/// coordinate positive (`_primitive_vector`).
fn primitive_vector(v: &[Int]) -> Vec<Int> {
    let mut g: Int = v.iter().fold(Int::ZERO, |g, c| gcd(&g, c));
    if v.iter().find(|c| !c.is_zero()).is_some_and(is_negative) {
        g = -g;
    }
    v.iter().map(|c| div_floor(c, &g)).collect()
}

/// The ternary form `[xx, yy, zz, xy, xz, yz]` of a Hessian.
fn ternary_form(a: &Matrix) -> TernaryForm {
    [
        halved(&a[0][0]),
        halved(&a[1][1]),
        halved(&a[2][2]),
        a[0][1].clone(),
        a[0][2].clone(),
        a[1][2].clone(),
    ]
}

/// A primitive zero of the form on the hyperplane orthogonal to `normal`, from
/// the ternary form of a basis of its integer points (a zero of the conic, or
/// the kernel of a degenerate one) (`_section_zero`).
fn section_zero(a: &Matrix, normal: &[Int]) -> PolyResult<Option<Vec<Int>>> {
    let n: usize = normal.len();
    let (u, _) = column_echelon(&[normal.to_vec()], n);
    let full: Matrix = congruence(&u, a);
    let section: Matrix = full[1..].iter().map(|row| row[1..].to_vec()).collect();
    let point: Option<Vec<Int>> = if inverse(&section).is_none() {
        let (v, rank) = column_echelon(&section, n - 1);
        Some(v.iter().map(|row| row[rank].clone()).collect())
    } else {
        cone_point(&ternary_form(&section))?.1.map(|p| p.to_vec())
    };
    let point: Vec<Int> = match point {
        Some(point) if point.iter().any(|c| !c.is_zero()) => point,
        _ => return Ok(None),
    };
    let zero: Vec<Int> = u.iter().map(|row| dot(&row[1..], &point)).collect();
    if !form_value(a, &zero).is_zero() {
        return Err(arithmetic_error("the point of a section is not a zero".to_string()));
    }
    Ok(Some(primitive_vector(&zero)))
}

/// Primitive zeros of an isotropic nondegenerate form in four unknowns: those
/// with coordinates up to 2 (one of each pair), else one found on a hyperplane
/// section (the sections through a zero are isotropic; the normals are tried in
/// increasing size) (`_quaternary_zeros`).
fn quaternary_zeros(a: &Matrix) -> PolyResult<Vec<Vec<Int>>> {
    let n: usize = a.len();
    let found: BTreeSet<Vec<Int>> = Tuples::new(-2, 3, n)
        .filter(|v| v.iter().any(|c| *c != 0))
        .map(|v| ints(&v))
        .filter(|v| form_value(a, v).is_zero())
        .map(|v| primitive_vector(&v))
        .collect();
    if !found.is_empty() {
        let mut zeros: Vec<Vec<Int>> = found.into_iter().collect();
        zeros.sort_by_key(|v| v.iter().fold(Int::ZERO, |s, c| s + abs(c)));
        return Ok(zeros);
    }
    let mut tried: usize = 0;
    for size in 1..4i64 {
        for normal in Tuples::new(-size, size + 1, n) {
            if normal.iter().all(|c| c.abs() != size) {
                continue;
            }
            // (the vectors of coprime coordinates, the first nonzero one positive)
            let normal: Vec<Int> = ints(&normal);
            if primitive_vector(&normal) != normal {
                continue;
            }
            tried += 1;
            if tried > SECTIONS {
                return Ok(Vec::new());
            }
            crate::timeout::check()?;
            if let Some(zero) = section_zero(a, &normal)? {
                return Ok(vec![zero]);
            }
        }
    }
    Ok(Vec::new())
}

/// The transpose of the inverse of a unimodular matrix (`_integer_inverse`).
fn dual_matrix(u: &Matrix) -> PolyResult<Matrix> {
    let inverse: FMatrix = inverse_of(u)?;
    if inverse.iter().flatten().any(|v| !v.is_int()) {
        return Err(arithmetic_error("a matrix is not unimodular".to_string()));
    }
    Ok((0..u.len())
        .map(|i| inverse.iter().map(|row| numer(&row[i])).collect())
        .collect())
}

/// A unimodular `B` with the first column `P` (a primitive zero) on which
/// `Q(B*y) = g*y1*y2 + c*y2**2 + y2*(m3*y3 + m4*y4) + R(y3, y4)`, `g > 0`, and
/// the Hessian `B^t*A*B` of that form (`_hyperbolic_basis`).
fn hyperbolic_basis(a: &Matrix, p: &[Int]) -> PolyResult<(Matrix, Matrix)> {
    let n: usize = p.len();
    let (u, _) = column_echelon(&[p.to_vec()], n);
    let mut b: Matrix = dual_matrix(&u)?;
    if b.iter().zip(p).any(|(row, c)| row[0] != *c) {
        for row in &mut b {
            row[0] = -&row[0];
        }
    }
    let a1: Matrix = congruence(&b, a);
    let (c, _) = column_echelon(&[a1[0][1..].to_vec()], n - 1);
    let mut b2: Matrix = b
        .iter()
        .map(|row| {
            let mut new: Vec<Int> = vec![row[0].clone()];
            new.extend((0..n - 1).map(|j| (0..n - 1).fold(Int::ZERO, |s, k| s + &row[k + 1] * &c[k][j])));
            new
        })
        .collect();
    let mut a2: Matrix = congruence(&b2, a);
    if is_negative(&a2[0][1]) {
        for row in &mut b2 {
            row[1] = -&row[1];
        }
        a2 = congruence(&b2, a);
    }
    if !a2[0][0].is_zero() || a2[0][1] <= Int::ZERO || a2[0][2..].iter().any(|v| !v.is_zero()) {
        return Err(arithmetic_error("no hyperbolic basis of the form".to_string()));
    }
    Ok((b2, a2))
}

/// `(D0, f)` with `D = f**2*D0`, `D0` a fundamental discriminant
/// (`_fundamental_discriminant`).
fn fundamental_discriminant(d: &Int) -> (Int, Int) {
    let mut square: Int = Int::ONE;
    for (p, e) in factorint(&abs(d), None) {
        square *= p.pow((e / 2) as usize);
    }
    let core: Int = div_floor(d, &(&square * &square));
    if mod_floor(&core, &int(4)).is_one() {
        return (core, square);
    }
    (int(4) * core, halved(&square))
}

/// `(T, e)` with `f(T*(a, b)) = e*N(a + b*w)`, `e = +-1`, `N` the principal form
/// of the discriminant of the primitive form `f` (an equivalence of
/// determinant 1 or -1), or `None` (`_principal_equivalence`).
fn principal_equivalence(f: &BinaryQuadraticForm) -> PolyResult<Option<(Matrix2, Int)>> {
    let d: Int = f.discriminant();
    let parity: Int = mod_floor(&d, &int(2));
    let last: Int = div_floor(&(&parity - &d), &int(4));
    let mirror: Matrix2 = [Int::ONE, Int::ZERO, Int::ZERO, -Int::ONE];
    for sign in [Int::ONE, -Int::ONE] {
        let target: BinaryQuadraticForm = BinaryQuadraticForm::new(sign.clone(), &sign * &parity, &sign * &last);
        if let Some(m) = f.equivalence(&target)? {
            return Ok(Some((m, sign)));
        }
        if let Some([al, be, ga, de]) = f.transform(&mirror).equivalence(&target)? {
            return Ok(Some(([al, be, -ga, -de], sign)));
        }
    }
    Ok(None)
}

/// `u`, `W` and the coordinates `y3, y4` of the solutions of `u*W = S(y3, y4)`
/// in the parameters (`_Parametrization`).
type Parametrization = [Polynomial; 4];

/// `(a, b) = T*(x, y)`.
fn transformed([al, be, ga, de]: &Matrix2, x: &Polynomial, y: &Polynomial) -> (Polynomial, Polynomial) {
    (
        plus(&[multiple(x, al), multiple(y, be)]),
        plus(&[multiple(x, ga), multiple(y, de)]),
    )
}

/// The solutions of `u*W = S(a, b)` for a form `S` of square discriminant `r**2
/// != 0`, `S = r0*L1*L2` (`L1, L2` primitive linear forms), in the parameters
/// `p, q, r, s`: for each positive divisor `d1` of `r0`, `u = d1*p*r`, `W =
/// (r0/d1)*q*s`, `L1 = p*s`, `L2 = q*r`, `(a, b)` from `(L1, L2)` (rational: the
/// classes of the parameters decide). With `d1 = gcd(u, r0)`, `u = d1*u'` and `W
/// = (r0/d1)*W'` with `u'*W' = L1*L2`, which is `u' = p*r`, `W' = q*s`, `L1 =
/// p*s`, `L2 = q*r` for some integers (take `p = gcd(u', L1)`). `None` for a
/// nonsquare discriminant (`_split_parametrizations`).
fn split_parametrizations(form: &BinaryQuadraticForm) -> PolyResult<Option<Vec<Parametrization>>> {
    let disc: Int = form.discriminant();
    if disc <= Int::ZERO {
        return Ok(None);
    }
    let r: Int = isqrt(&disc);
    if &r * &r != disc {
        return Ok(None);
    }
    let (l1, l2, r0): ([Int; 2], [Int; 2], Rat) = if form.a.is_zero() {
        let h: Int = gcd(&form.b, &form.c);
        (
            [Int::ZERO, Int::ONE],
            [div_floor(&form.b, &h), div_floor(&form.c, &h)],
            rat_from_int(&h),
        )
    } else {
        let line = |root: Int| -> [Int; 2] {
            let rho: Rat = rat_from_parts(root - &form.b, int(2) * &form.a);
            [denom(&rho), -numer(&rho)]
        };
        let (l1, l2) = (line(r.clone()), line(-&r));
        let r0: Rat = rat_from_parts(form.a.clone(), &l1[0] * &l2[0]);
        (l1, l2, r0)
    };
    if !r0.is_int() {
        return Err(arithmetic_error(
            "the content of a split form is not an integer".to_string(),
        ));
    }
    let r0: Int = numer(&r0);
    let det: Int = &l1[0] * &l2[1] - &l1[1] * &l2[0];
    let [p, q, r, s]: [Polynomial; 4] = [0, 1, 2, 3].map(|i| variable(i, 4));
    let (first, second) = (times(&p, &s), times(&q, &r));
    let share: Rat = rat_from_parts(Int::ONE, det);
    let a: Polynomial = scaled(&plus(&[multiple(&first, &l2[1]), multiple(&second, &-&l1[1])]), &share);
    let b: Polynomial = scaled(&plus(&[multiple(&first, &-&l2[0]), multiple(&second, &l1[0])]), &share);
    Ok(Some(
        divisors(&abs(&r0))?
            .iter()
            .map(|d1| {
                [
                    multiple(&times(&p, &r), d1),
                    multiple(&times(&q, &s), &div_floor(&r0, d1)),
                    a.clone(),
                    b.clone(),
                ]
            })
            .collect(),
    ))
}

/// The form without its content, and the content.
fn primitive_part(form: &BinaryQuadraticForm) -> (BinaryQuadraticForm, Int) {
    let content: Int = form.content();
    (
        BinaryQuadraticForm::new(
            div_floor(&form.a, &content),
            div_floor(&form.b, &content),
            div_floor(&form.c, &content),
        ),
        content,
    )
}

/// The solutions of `u*W = S(a, b)` for a form `S` of nonsquare discriminant, in
/// the parameters `k, p, q, r, s`, when the primitive part `f` of `S = s*f` has
/// the discriminant `f0**2*D0`, `D0` fundamental with class number 1, and
/// `f(T*(a', b')) = e*N(a' + b'*w)` for a `T` of determinant +-1 (`N` the norm,
/// `w = (D mod 2 + sqrt(D))/2`); the empty list otherwise.
///
/// In the maximal order `O` of discriminant `D0` (a principal ideal domain)
/// `u*W = N(gamma)` holds exactly when `u = k*N(alpha)`, `W = k*N(beta)`,
/// `gamma = k*alpha*beta` for an integer `k` and `alpha, beta` in `O`: with `k`
/// the content of `(u, W, gamma)`, `alpha = gcd(u/k, gamma/k)` has the norm
/// `+-u/k` (compare the valuations at the primes of `O` above each prime: no
/// prime divides `u/k`, `W/k` and `gamma/k` together). For `u*W = r1*N(gamma)`,
/// `r1 = s*e`, the divisor `d1 = gcd(u, r1)` gives `u = d1*u'`, `W = (r1/d1)*W'`
/// with `u'*W' = N(gamma)`: a parametrisation for each positive divisor of
/// `r1`. `gamma = a' + b'*w = (a' + k0*b') + f0*b'*w0` lies in the order of `f`
/// when its coordinate on `w0` is a multiple of `f0` (a class of the
/// parameters) (`_norm_parametrizations`).
fn norm_parametrizations(form: &BinaryQuadraticForm) -> PolyResult<Vec<Parametrization>> {
    let (f, content) = primitive_part(form);
    let delta: Int = f.discriminant();
    let (d0, f0) = fundamental_discriminant(&delta);
    if class_number(&d0, false)? != 1 {
        return Ok(Vec::new());
    }
    let Some((t, sign)) = principal_equivalence(&f)? else {
        return Ok(Vec::new());
    };
    let r1: Int = content * sign;
    let order: MaximalOrder = MaximalOrder::new(&d0);
    let k0: Int = halved(&(mod_floor(&delta, &int(2)) - &f0 * &order.e0));
    let [k, p, q, r, s]: [Polynomial; 5] = [0, 1, 2, 3, 4].map(|i| variable(i, 5));
    let (alpha, beta) = ((p, q), (r, s));
    let (x, y) = order.polynomial_product(&alpha, &beta);
    let (a0, b0) = (times(&k, &x), times(&k, &y));
    let b1: Polynomial = scaled(&b0, &rat_from_parts(Int::ONE, f0));
    let a1: Polynomial = plus(&[a0, multiple(&b1, &-k0)]);
    let (a, b) = transformed(&t, &a1, &b1);
    let u: Polynomial = times(&k, &order.polynomial_norm(&alpha));
    let w: Polynomial = times(&k, &order.polynomial_norm(&beta));
    Ok(divisors(&abs(&r1))?
        .iter()
        .map(|d1| {
            [
                multiple(&u, d1),
                multiple(&w, &div_floor(&r1, d1)),
                a.clone(),
                b.clone(),
            ]
        })
        .collect())
}

/// An element `x + y*w` of the maximal order of discriminant `D0`, `w = (D0 mod 2
/// + sqrt(D0))/2` (`_Element`).
type Element = (Int, Int);
/// A `Z`-basis of an ideal.
type Ideal = [Element; 2];

/// The maximal order `Z + Z*w` of the quadratic field of the fundamental
/// discriminant `D0`, `w**2 = e0*w + m0`; its ideals as `Z`-bases
/// (`_MaximalOrder`).
struct MaximalOrder {
    d0: Int,
    e0: Int,
    m0: Int,
}

thread_local! {
    /// The representatives of the classes of the last discriminants
    /// (`lru_cache(maxsize=64)`).
    static CLASS_REPRESENTATIVES: RefCell<Vec<(Int, Vec<Ideal>)>> = const { RefCell::new(Vec::new()) };
}

impl MaximalOrder {
    fn new(d0: &Int) -> MaximalOrder {
        let e0: Int = mod_floor(d0, &int(2));
        MaximalOrder {
            d0: d0.clone(),
            m0: div_floor(&(d0 - &e0), &int(4)),
            e0,
        }
    }

    fn product(&self, a: &Element, b: &Element) -> Element {
        (
            &a.0 * &b.0 + &self.m0 * &a.1 * &b.1,
            &a.0 * &b.1 + &a.1 * &b.0 + &self.e0 * &a.1 * &b.1,
        )
    }

    fn conjugate(&self, a: &Element) -> Element {
        (&a.0 + &self.e0 * &a.1, -&a.1)
    }

    fn norm(&self, a: &Element) -> Int {
        &a.0 * &a.0 + &self.e0 * &a.0 * &a.1 - &self.m0 * &a.1 * &a.1
    }

    /// A `Z`-basis of the lattice spanned (of rank 2).
    fn span(generators: &[Element]) -> Ideal {
        let rows: Matrix = vec![
            generators.iter().map(|g| g.0.clone()).collect(),
            generators.iter().map(|g| g.1.clone()).collect(),
        ];
        let (h, _) = hermite_normal_form_with_transform(&rows);
        [0, 1].map(|j| (h[0][j].clone(), h[1][j].clone()))
    }

    /// A `Z`-basis of the ideal generated.
    fn ideal(&self, generators: &[Element]) -> Ideal {
        let w: Element = (Int::ZERO, Int::ONE);
        let mut all: Vec<Element> = generators.to_vec();
        all.extend(generators.iter().map(|g| self.product(g, &w)));
        MaximalOrder::span(&all)
    }

    fn times(&self, a: &Ideal, b: &Ideal) -> Ideal {
        let products: Vec<Element> = a
            .iter()
            .flat_map(|x| b.iter().map(move |y| self.product(x, y)))
            .collect();
        MaximalOrder::span(&products)
    }

    /// The conjugates of the elements of a basis.
    fn conjugate_ideal(&self, a: &Ideal) -> Ideal {
        [self.conjugate(&a[0]), self.conjugate(&a[1])]
    }

    /// The norm of the ideal: its index in the order.
    fn index(a: &Ideal) -> Int {
        abs(&(&a[0].0 * &a[1].1 - &a[0].1 * &a[1].0))
    }

    /// `N(p*a1 + q*a2)/N(A)` on the basis `a1, a2` of the ideal.
    fn norm_form(&self, a: &Ideal) -> BinaryQuadraticForm {
        let [(x1, y1), (x2, y2)] = a;
        let middle: Int = int(2) * x1 * x2 + &self.e0 * (x1 * y2 + x2 * y1) - int(2) * &self.m0 * y1 * y2;
        let n: Int = MaximalOrder::index(a);
        BinaryQuadraticForm::new(
            div_floor(&self.norm(&a[0]), &n),
            div_floor(&middle, &n),
            div_floor(&self.norm(&a[1]), &n),
        )
    }

    /// The basis of the ideal on which its norm form is reduced (small
    /// coefficients in the families).
    fn reduced(&self, a: &Ideal) -> PolyResult<Ideal> {
        let (_, [al, be, ga, de]) = self.norm_form(a).reduction()?;
        let combination = |x: &Int, y: &Int| -> Element { (x * &a[0].0 + y * &a[1].0, x * &a[0].1 + y * &a[1].1) };
        Ok([combination(&al, &ga), combination(&be, &de)])
    }

    /// Integral ideals, one at least in each ideal class: the primitive ideals
    /// `[a, (-b + sqrt(D0))/2]` of norm `a` up to `sqrt(|D0|)`, above
    /// Minkowski's bound, each kept unless the product by the conjugate of one
    /// kept is principal (its norm form represents `1` or `-1`)
    /// (`_class_representatives`).
    fn class_representatives(&self) -> PolyResult<Vec<Ideal>> {
        let cached: Option<Vec<Ideal>> = CLASS_REPRESENTATIVES.with(|cache| {
            let cache = cache.borrow();
            cache
                .iter()
                .find(|(d0, _)| *d0 == self.d0)
                .map(|(_, kept)| kept.clone())
        });
        if let Some(kept) = cached {
            return Ok(kept);
        }
        let mut kept: Vec<Ideal> = vec![[(Int::ONE, Int::ZERO), (Int::ZERO, Int::ONE)]];
        let bound: Int = isqrt(&abs(&self.d0));
        let mut a: Int = int(2);
        while a <= bound {
            // (b of the parity of D0 only)
            let mut b: Int = self.e0.clone();
            while b < int(2) * &a {
                crate::timeout::check()?;
                if divides(&(int(4) * &a), &(&b * &b - &self.d0)) {
                    let ideal: Ideal =
                        MaximalOrder::span(&[(a.clone(), Int::ZERO), (halved(&(-&b - &self.e0)), Int::ONE)]);
                    let mut is_new: bool = true;
                    for known in &kept {
                        let quotient: Ideal = self.times(&ideal, &self.conjugate_ideal(known));
                        if principal_equivalence(&self.norm_form(&quotient))?.is_some() {
                            is_new = false;
                            break;
                        }
                    }
                    if is_new {
                        kept.push(ideal);
                    }
                }
                b += int(2);
            }
            a += Int::ONE;
        }
        CLASS_REPRESENTATIVES.with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.len() >= 64 {
                cache.remove(0);
            }
            cache.push((self.d0.clone(), kept.clone()));
        });
        Ok(kept)
    }

    /// The product of two elements with polynomial coordinates.
    fn polynomial_product(
        &self,
        a: &(Polynomial, Polynomial),
        b: &(Polynomial, Polynomial),
    ) -> (Polynomial, Polynomial) {
        let last: Polynomial = times(&a.1, &b.1);
        (
            plus(&[times(&a.0, &b.0), multiple(&last, &self.m0)]),
            plus(&[times(&a.0, &b.1), times(&a.1, &b.0), multiple(&last, &self.e0)]),
        )
    }

    /// The norm of an element with polynomial coordinates.
    fn polynomial_norm(&self, z: &(Polynomial, Polynomial)) -> Polynomial {
        plus(&[
            times(&z.0, &z.0),
            multiple(&times(&z.0, &z.1), &self.e0),
            multiple(&times(&z.1, &z.1), &-&self.m0),
        ])
    }
}

/// `x*a1 + y*a2` on a basis of an ideal.
fn general_element(basis: &Ideal, x: &Polynomial, y: &Polynomial) -> (Polynomial, Polynomial) {
    (
        plus(&[multiple(x, &basis[0].0), multiple(y, &basis[1].0)]),
        plus(&[multiple(x, &basis[0].1), multiple(y, &basis[1].1)]),
    )
}

/// The solutions of `u*W = S(a, b)` for a form `S = s*f` of nonsquare
/// discriminant (`f` primitive, reduced first), in the parameters `k, p, q, r,
/// s`, for any class number.
///
/// With `f = (fa, fb, fc)` of discriminant `f0**2*D0` (`D0` fundamental, `O` the
/// maximal order), `gamma = fa*a + b*(fb + sqrt(D))/2` has the norm `fa*f(a, b)`
/// and generates `I*J` with `I` the ideal of `O` generated by `fa` and `(fb +
/// sqrt(D))/2` (of norm `|fa|`: the ideal of the order of `f` is invertible) and
/// `J` integral of norm `|f(a, b)|`. For `d1 = gcd(u, s)`, `u = d1*u'`, `W =
/// (s/d1)*W'`, `u'*W' = f(a, b)`; when it is not 0, with `k` the largest integer
/// dividing `u'`, `W'` and `J`, `J/k = A*B` with `A = J/k + (u'/k)` of norm
/// `|u'/k|` and `B = J/k + (W'/k)` (compare the valuations at the primes above
/// each prime number: no prime divides `u'/k`, `W'/k` and `J/k` together). For
/// the representative `A0` of the class of `A**-1` (Minkowski's bound:
/// [`MaximalOrder::class_representatives`]) and `B0 = I*conj(A0)`, `A*A0 =
/// (alpha)`, `B*B0 = (beta)` and `A0*B0 = N(A0)*I`, so `gamma =
/// k*alpha*beta/N(A0)` (a unit absorbed in `alpha`, the sign of `k` chosen with
/// that of `u'`): `alpha = p*a1 + q*a2` and `beta = r*b1 + s*b2` on bases of
/// `A0` and `B0`, `u = d1*k*N(alpha)/N(A0)`, `W = (s/d1)*k*N(beta)/(N(A0)*fa)`.
/// The solutions with `u*W = 0` (then `a = b = 0`) are the two families `(k, 0,
/// 0, 0)` and `(0, k, 0, 0)`. Whether `gamma` lies in the order of `f` (`b` an
/// integer) is a class of the parameters. Reference: the ideal-theoretic proof
/// of the composition of forms, D. A. Cox, *Primes of the form x\*\*2 +
/// n\*y\*\*2*, sections 3 and 7 (`_ideal_parametrizations`).
fn ideal_parametrizations(form: &BinaryQuadraticForm) -> PolyResult<Vec<Parametrization>> {
    let (f, content) = primitive_part(form);
    let (f, m) = f.reduction()?;
    let (d0, f0) = fundamental_discriminant(&f.discriminant());
    let order: MaximalOrder = MaximalOrder::new(&d0);
    let gamma1: Element = (halved(&(&f.b - &f0 * &order.e0)), f0.clone());
    let ideal: Ideal = order.ideal(&[(f.a.clone(), Int::ZERO), gamma1.clone()]);
    let [k, p, q, r, s]: [Polynomial; 5] = [0, 1, 2, 3, 4].map(|i| variable(i, 5));
    let share = |d: &Int| -> Rat { rat_from_parts(Int::ONE, d.clone()) };
    let mut result: Vec<Parametrization> = Vec::new();
    for a0 in order.class_representatives()? {
        let b0: Ideal = order.reduced(&order.times(&ideal, &order.conjugate_ideal(&a0)))?;
        let index: Int = MaximalOrder::index(&a0);
        let alpha = general_element(&order.reduced(&a0)?, &p, &q);
        let beta = general_element(&b0, &r, &s);
        let (x0, y0) = order.polynomial_product(&alpha, &beta);
        let (x0, y0) = (
            scaled(&times(&k, &x0), &share(&index)),
            scaled(&times(&k, &y0), &share(&index)),
        );
        // gamma = fa*x + y*gamma1 in the coordinates of the reduced form, then those of S
        let y: Polynomial = scaled(&y0, &share(&f0));
        let x: Polynomial = scaled(&plus(&[x0, multiple(&y, &-&gamma1.0)]), &share(&f.a));
        let (a, b) = transformed(&m, &x, &y);
        let u: Polynomial = times(&k, &order.polynomial_norm(&alpha));
        let w: Polynomial = times(&k, &order.polynomial_norm(&beta));
        for d1 in divisors(&content)? {
            result.push([
                scaled(&u, &rat_from_parts(d1.clone(), index.clone())),
                scaled(&w, &rat_from_parts(div_floor(&content, &d1), &index * &f.a)),
                a.clone(),
                b.clone(),
            ]);
        }
    }
    let zero = Polynomial::new;
    result.push([k.clone(), zero(), zero(), zero()]);
    result.push([zero(), k, zero(), zero()]);
    Ok(result)
}

/// The integer zeros of `Q(x - x0)` (Hessian `A`, four unknowns, isotropic,
/// nondegenerate; the vertex `x0` with the denominator `D`) from the zero `P` of
/// `Q`: the coordinates `x = x0 + B*y/D` as polynomials in the parameters, which
/// are integers on some classes of them only, for each choice of the
/// parametrisation of `u*W = S(y3, y4)` (see [`quaternary_cone`])
/// (`_ConeFamilies`).
struct ConeFamilies {
    names: &'static [&'static str],
    /// The parameter in which the coordinates are affine (`k`), or `None`.
    linear: Option<usize>,
    /// A cone with the vertex 0 (the coordinates are forms in the parameters).
    homogeneous: bool,
    /// The coordinates of each parametrisation.
    choices: Vec<Vec<Polynomial>>,
}

impl ConeFamilies {
    fn new(a: &Matrix, x0: &[Rat], zero: &[Int]) -> PolyResult<ConeFamilies> {
        let (b, a2) = hyperbolic_basis(a, zero)?;
        let c: Int = halved(&a2[1][1]);
        let form: BinaryQuadraticForm = BinaryQuadraticForm::new(-halved(&a2[2][2]), -&a2[2][3], -halved(&a2[3][3]));
        let d: Int = x0.iter().fold(Int::ONE, |l, v| lcm(&l, &denom(v)));
        let (names, linear, parametrizations): (&[&str], Option<usize>, Vec<Parametrization>) =
            match split_parametrizations(&form)? {
                Some(split) => (&["p", "q", "r", "s"], None, split),
                None => {
                    let mut found: Vec<Parametrization> = norm_parametrizations(&form)?;
                    if found.is_empty() {
                        found = ideal_parametrizations(&form)?;
                    }
                    (&["k", "p", "q", "r", "s"], Some(0), found)
                }
            };
        let n: usize = names.len();
        let choices: Vec<Vec<Polynomial>> = parametrizations
            .into_iter()
            .map(|[u, w, y3, y4]| {
                // g*y1 = W - c*y2 - m3*y3 - m4*y4 with y2 = u
                let y1: Polynomial = scaled(
                    &plus(&[
                        w,
                        multiple(&u, &-&c),
                        multiple(&y3, &-&a2[1][2]),
                        multiple(&y4, &-&a2[1][3]),
                    ]),
                    &rat_from_parts(Int::ONE, a2[0][1].clone()),
                );
                let y: [Polynomial; 4] = [y1, u, y3, y4];
                x0.iter()
                    .zip(&b)
                    .map(|(x, row)| {
                        let mut terms: Vec<Polynomial> = vec![constant(x, n)];
                        terms.extend(
                            row.iter()
                                .zip(&y)
                                .map(|(entry, yj)| scaled(yj, &rat_from_parts(entry.clone(), d.clone()))),
                        );
                        plus(&terms)
                    })
                    .collect()
            })
            .collect();
        Ok(ConeFamilies {
            names,
            linear,
            homogeneous: x0.iter().all(|v| v.is_zero()),
            choices,
        })
    }

    /// The number of classes of the parameters which are enumerated.
    fn cost(&self) -> Int {
        let count: usize = self.names.len() - usize::from(self.linear.is_some());
        self.choices.iter().fold(Int::ZERO, |total, coordinates| {
            total + common_denominator(coordinates).pow(count)
        })
    }

    fn families(&self) -> PolyResult<Vec<Vec<Polynomial>>> {
        let mut result: Vec<Vec<Polynomial>> = Vec::new();
        let n: usize = self.names.len();
        for coordinates in &self.choices {
            if self.linear.is_none() && self.homogeneous {
                result.extend(bilinear_families(coordinates)?);
                continue;
            }
            // (the classes are few enough, hence the denominators small)
            classes_modulus(coordinates, n - usize::from(self.linear.is_some()))?;
            let fractional: Vec<Fractional> = coordinates.iter().map(Fractional::new).collect();
            let classes: Vec<Classes> = integral_classes(coordinates, &fractional, n, self.linear)?;
            result.extend(lattice_families(&classes, coordinates, &fractional, n, self.linear)?);
        }
        Ok(result)
    }
}

/// The integer points of the cone `Q(x - x0) = 0` in four unknowns (`Q`
/// isotropic and nondegenerate, of Hessian `A`) as polynomial families (see the
/// module documentation) (`_quaternary_cone`).
fn quaternary_cone(a: &Matrix, x0: &[Rat], names: &Names) -> PolyResult<Vec<Solution>> {
    let mut candidates: Vec<ConeFamilies> = Vec::new();
    for zero in quaternary_zeros(a)?.iter().take(COMPARED_ZEROS) {
        let families: ConeFamilies = ConeFamilies::new(a, x0, zero)?;
        if !families.choices.is_empty() {
            candidates.push(families);
        }
    }
    let Some(best) = candidates.iter().min_by_key(|families| families.cost()) else {
        let rows: Vec<String> = a
            .iter()
            .map(|row| format!("[{}]", row.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")))
            .collect();
        return Err(not_implemented(format!(
            "the cone with the Hessian [{}]: no zero found",
            rows.join(", ")
        )));
    };
    let symbols: Vec<Basic> = best.names.iter().map(|name| names.named(name)).collect();
    let mut result: Vec<Solution> = Vec::new();
    for family in best.families()? {
        crate::timeout::check()?;
        let mut values: Solution = Vec::new();
        for p in &family {
            let mut terms: Vec<Basic> = Vec::new();
            for (m, coefficient) in p {
                if !coefficient.is_int() {
                    return Err(arithmetic_error("a family of a cone is not integral".to_string()));
                }
                let mut factors: Vec<Basic> = vec![integer(&numer(coefficient))];
                for (symbol, e) in symbols.iter().zip(m).filter(|(_, e)| **e > 0) {
                    factors.push(crate::core::power::pow(symbol, &Basic::int(i64::from(*e)))?);
                }
                terms.push(mul(&factors)?);
            }
            values.push(expand(&add(&terms)?)?);
        }
        result.push(values);
    }
    if result.len() > FAMILIES {
        return Err(not_implemented(format!(
            "the cone has {} families, too many to list",
            result.len()
        )));
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// local obstructions

/// `_terms_of`.
fn terms_of(eq: &DiophantineEquation) -> Terms {
    eq.coefficients.iter().map(|(m, c)| (c.clone(), m.clone())).collect()
}

/// `_evaluate`.
fn evaluate(terms: &Terms, x: &[Int]) -> Int {
    let mut total: Int = Int::ZERO;
    for (coefficient, exponents) in terms {
        let mut value: Int = coefficient.clone();
        for (v, e) in x.iter().zip(exponents) {
            if *e > 0 {
                value *= v.pow(*e as usize);
            }
        }
        total += value;
    }
    total
}

/// `_derivatives`.
fn derivatives(terms: &Terms, n: usize) -> Vec<Terms> {
    (0..n)
        .map(|i| {
            terms
                .iter()
                .filter(|(_, exponents)| exponents[i] > 0)
                .map(|(coefficient, exponents)| {
                    let mut e: Vec<u32> = exponents.clone();
                    e[i] -= 1;
                    (coefficient * Int::from(exponents[i]), e)
                })
                .collect()
        })
        .collect()
}

/// `_valuation` (`None` for 0).
fn valuation(v: &Int, p: &Int) -> Option<u32> {
    if v.is_zero() {
        return None;
    }
    let mut v: Int = v.clone();
    let mut e: u32 = 0;
    loop {
        let (q, r) = div_mod_floor(&v, p);
        if !r.is_zero() {
            return Some(e);
        }
        v = q;
        e += 1;
    }
}

/// `(Some(false), k)`: no solution modulo `p**k`; `(Some(true), k)`: a
/// solution modulo `p**k` which Hensel's lemma lifts to `Z_p`; `(None, k)`:
/// undecided within the budget (`_local_status`).
fn local_status(terms: &Terms, n: usize, p: i64, max_exponent: u32) -> PolyResult<(Option<bool>, u32)> {
    let prime: Int = int(p);
    let classes: Int = prime.pow(n);
    let budget: Int = int(LOCAL_BUDGET);
    if classes > budget {
        return Ok((None, 0));
    }
    let derivatives: Vec<Terms> = derivatives(terms, n);
    let digits: Vec<Vec<Int>> = Tuples::new(0, p, n).map(|x| ints(&x)).collect();
    let mut roots: Vec<Vec<Int>> = Vec::new();
    for x in &digits {
        crate::timeout::check()?;
        if divides(&prime, &evaluate(terms, x)) {
            roots.push(x.clone());
        }
    }
    let mut k: u32 = 1;
    let mut modulus: Int = prime.clone();
    loop {
        if roots.is_empty() {
            return Ok((Some(false), k));
        }
        for x in &roots {
            crate::timeout::check()?;
            let least: Option<u32> = derivatives
                .iter()
                .filter_map(|d| valuation(&evaluate(d, x), &prime))
                .min();
            if least.is_some_and(|e| e < k && 2 * e < k) {
                return Ok((Some(true), k));
            }
        }
        if k >= max_exponent || Int::from(roots.len()) * &classes > budget {
            return Ok((None, k));
        }
        let next: Int = &modulus * &prime;
        let mut lifted: Vec<Vec<Int>> = Vec::new();
        for x in &roots {
            for t in &digits {
                crate::timeout::check()?;
                let y: Vec<Int> = x.iter().zip(t).map(|(xi, ti)| xi + &modulus * ti).collect();
                if divides(&next, &evaluate(terms, &y)) {
                    lifted.push(y);
                }
            }
        }
        roots = lifted;
        modulus = next;
        k += 1;
    }
}

/// `_obstruction`.
fn obstruction(terms: &Terms, n: usize, primes: &[i64], max_exponent: u32) -> PolyResult<Option<Int>> {
    for p in primes {
        let (status, k) = local_status(terms, n, *p, max_exponent)?;
        if status == Some(false) {
            return Ok(Some(int(*p).pow(k as usize)));
        }
    }
    Ok(None)
}

/// The primes and the largest exponent which [`local_obstruction`] tries by
/// default.
const LOCAL_PRIMES: [i64; 6] = [2, 3, 5, 7, 11, 13];
const LOCAL_EXPONENT: u32 = 8;

/// A modulus `p**k` modulo which the polynomial equation `eq = 0` (integer
/// coefficients) has no solution, which proves that it has no integer
/// solution; `None` when none is found at the primes up to 13 and their
/// powers up to the eighth ([`local_obstruction_at`] takes others).
pub fn local_obstruction(eq: &DiophantineEquation) -> PolyResult<Option<Int>> {
    local_obstruction_at(eq, &LOCAL_PRIMES, LOCAL_EXPONENT)
}

/// `local_obstruction(eq, primes, max_exponent)`.
pub fn local_obstruction_at(eq: &DiophantineEquation, primes: &[i64], max_exponent: u32) -> PolyResult<Option<Int>> {
    obstruction(&terms_of(eq), eq.dimension, primes, max_exponent)
}

// ---------------------------------------------------------------------------
// solutions in a box, one solution, the rational points

/// Every integer solution of the quadratic equation `eq = 0` with all the
/// coordinates in `[-bound, bound]`, by the exact roots in the last unknown
/// of degree 2 (or 1) for every value of the others.
pub fn integer_points(eq: &DiophantineEquation, bound: i64) -> PolyResult<BTreeSet<Vec<Int>>> {
    if eq.total_degree > 2 {
        return Err(value_error("integer_points takes quadratic equations".to_string()));
    }
    let n: usize = eq.dimension;
    // the unknown solved for: a square one if any
    let rank = |i: usize| (!eq.square(i).is_zero(), !eq.linear(i).is_zero());
    let last: usize = (1..n).fold(0, |best, i| if rank(i) > rank(best) { i } else { best });
    let others: Vec<usize> = (0..n).filter(|&i| i != last).collect();
    let terms: Terms = terms_of(eq);
    let a: Int = eq.square(last);
    let mut result: BTreeSet<Vec<Int>> = BTreeSet::new();
    for values in Tuples::new(-bound, bound + 1, n - 1) {
        crate::timeout::check()?;
        let mut point: Vec<Int> = vec![Int::ZERO; n];
        for (i, v) in others.iter().zip(values) {
            point[*i] = int(v);
        }
        // F = a*z**2 + e*z + f in the last unknown
        let (mut e, mut f): (Int, Int) = (Int::ZERO, Int::ZERO);
        for (coefficient, exponents) in &terms {
            let mut value: Int = coefficient.clone();
            for &i in &others {
                if exponents[i] > 0 {
                    value *= point[i].pow(exponents[i] as usize);
                }
            }
            match exponents[last] {
                0 => f += value,
                1 => e += value,
                _ => {}
            }
        }
        let roots: Vec<Int> = if !a.is_zero() {
            quadratic_roots(&a, &e, &f)
        } else if e.is_zero() {
            if f.is_zero() {
                (-bound..=bound).map(int).collect()
            } else {
                Vec::new()
            }
        } else if divides(&e, &f) {
            vec![div_floor(&-f, &e)]
        } else {
            Vec::new()
        };
        for z in roots {
            if abs(&z) <= int(bound) {
                point[last] = z;
                result.insert(point.clone());
            }
        }
    }
    Ok(result)
}

/// An integer solution of a quadratic equation in three or more unknowns,
/// `None` when it is proved that there is none (by [`solve_quadratic`] or an
/// obstruction); `NotImplemented` when no solution with coordinates up to
/// `bound` (50 by default in Python) was found and none is proved impossible.
pub fn quadratic_point(eq: &DiophantineEquation, bound: i64) -> PolyResult<Option<Vec<Int>>> {
    if eq.total_degree != 2 || eq.dimension < 3 {
        return Err(value_error(
            "quadratic_point takes quadratic equations in three or more unknowns".to_string(),
        ));
    }
    if obstruction(&terms_of(eq), eq.dimension, &[2, 3, 5, 7], 8)?.is_some() {
        return Ok(None);
    }
    let families: Option<Solutions> = if handles_quadratic(eq) {
        match solve_quadratic(eq, &integer_symbol("t")) {
            Ok(families) => Some(families),
            Err(PolyError::NotImplemented(_)) => None,
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    if let Some(families) = families {
        if families.is_empty() {
            return Ok(None);
        }
        let mut sorted: Vec<Solution> = families.into_iter().collect();
        sorted.sort_by_cached_key(|family| {
            let values: Vec<String> = family.iter().map(printed).collect();
            format!("({})", values.join(", "))
        });
        for family in sorted {
            let mut parameters: Vec<Basic> = family.iter().flat_map(|v| v.free_symbols()).collect();
            parameters.sort_by_cached_key(name_of);
            parameters.dedup();
            let zeros: Vec<(Basic, Basic)> = parameters.into_iter().map(|s| (s, Basic::zero())).collect();
            let mut point: Vec<Int> = Vec::new();
            for v in &family {
                point.extend(integer_of(&crate::core::subs::subs_mapping(v, &zeros)?));
            }
            if point.len() == family.len() {
                return Ok(Some(point));
            }
        }
    }
    let mut size: i64 = 1;
    while size <= bound {
        let points: BTreeSet<Vec<Int>> = integer_points(eq, size)?;
        let nearest: Option<Vec<Int>> = points.into_iter().min_by_key(|v| (v.iter().map(abs).max(), v.clone()));
        if nearest.is_some() {
            return Ok(nearest);
        }
        size = if size < bound { (2 * size).min(bound) } else { bound + 1 };
    }
    Err(not_implemented(format!(
        "no solution of {} = 0 with coordinates up to {}, and none proved impossible",
        printed(&eq.equation),
        bound
    )))
}

/// The rational points of the quadric `eq = 0` from one of them, `P`: the
/// second intersection `P - (L(d)/Q(d))*d` of the line in the direction `d`
/// with the quadric, `L(d) = grad F(P).d`, `Q` the quadratic part; `d` are
/// the `parameters` (`d_0, d_1, ...`). Every rational point other than `P` is
/// the value at a rational `d` with `Q(d) != 0` (`d` its direction from `P`),
/// except the points of the lines through `P` in the quadric (`Q(d) = L(d) =
/// 0`): of a pair of lines through `P` only the other line is parametrised.
/// The default names `d_i` avoid those of the unknowns (`d_0_` when `d_0` is
/// one). A `Value` error when `P` is not on the quadric and when it is a
/// singular point (`grad F(P) = 0`: the vertex of a cone, a point of a double
/// line), where the formula gives the constant `P`.
pub fn rational_parametrization(
    eq: &DiophantineEquation,
    point: &[Rat],
    parameters: Option<&[Basic]>,
) -> PolyResult<Solution> {
    if eq.total_degree != 2 {
        return Err(value_error(
            "rational_parametrization takes quadratic equations".to_string(),
        ));
    }
    let n: usize = eq.dimension;
    let q: Quadric = Quadric::new(eq);
    if point.len() != n {
        return Err(value_error(format!("the point needs {} coordinates", n)));
    }
    // A*P
    let image: Vec<Rat> = q.a.iter().map(|row| mixed_dot(point, row)).collect();
    let form: Rat = point.iter().zip(&image).fold(Rat::ZERO, |s, (x, y)| s + x * y);
    if !(form / rat(2, 1) + mixed_dot(point, &q.b) + rat_from_int(&q.c)).is_zero() {
        let coordinates: Vec<String> = point.iter().map(|v| v.to_string()).collect();
        return Err(value_error(format!(
            "({}) is not a point of the quadric",
            coordinates.join(", ")
        )));
    }
    let gradient: Vec<Rat> = image.iter().zip(&q.b).map(|(x, b)| x + rat_from_int(b)).collect();
    if gradient.iter().all(|g| g.is_zero()) {
        // sympy/sympy#32050 VI14: the parametrisation was the constant P
        let coordinates: Vec<String> = point.iter().map(|v| v.to_string()).collect();
        return Err(value_error(format!(
            "({}) is a singular point of the quadric: no line through it meets the quadric again",
            coordinates.join(", ")
        )));
    }
    let d: Vec<Basic> = match parameters {
        Some(parameters) => parameters.to_vec(),
        None => {
            // sympy/sympy#32050 VI3: an equation in d_0, d_1 had the parameters d_0, d_1
            let taken: Vec<String> = eq.symbols.iter().map(|s| s.to_string()).collect();
            (0..n)
                .map(|i| {
                    let mut name: String = format!("d_{}", i);
                    while taken.contains(&name) {
                        name.push('_');
                    }
                    crate::core::symbol::Symbol::new(&name, &[]).0
                })
                .collect()
        }
    };
    if d.len() != n {
        return Err(value_error(format!("{} parameters for {} unknowns", d.len(), n)));
    }
    let mut linear: Vec<Basic> = Vec::new();
    let mut quadratic: Vec<Basic> = Vec::new();
    for i in 0..n {
        linear.push(mul(&[fraction_expr(&gradient[i])?, d[i].clone()])?);
        quadratic.push(mul(&[integer(&halved(&q.a[i][i])), square(&d[i])?])?);
    }
    for i in 0..n {
        for j in i + 1..n {
            quadratic.push(mul(&[integer(&q.a[i][j]), d[i].clone(), d[j].clone()])?);
        }
    }
    let inverse: Basic = crate::core::power::pow(&add(&quadratic)?, &Basic::int(-1))?;
    let ratio: Basic = mul(&[add(&linear)?, inverse])?;
    point
        .iter()
        .zip(&d)
        .map(|(x, d_i)| add(&[fraction_expr(x)?, mul(&[Basic::int(-1), ratio.clone(), d_i.clone()])?]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuples() {
        let all: Vec<Vec<i64>> = Tuples::new(-1, 1, 2).collect();
        assert_eq!(all, vec![vec![-1, -1], vec![-1, 0], vec![0, -1], vec![0, 0]]);
        assert_eq!(Tuples::new(0, 5, 0).count(), 1);
        assert_eq!(Tuples::new(0, 0, 2).count(), 0);
        assert_eq!(Tuples::new(0, 3, 3).count(), 27);
    }

    #[test]
    fn echelon_and_inverse() {
        let m: Matrix = vec![ints(&[2, 4, 6]), ints(&[1, 2, 3])];
        let (u, rank) = column_echelon(&m, 3);
        assert_eq!(rank, 1);
        for row in &m {
            for j in 1..3 {
                let column: Vec<Int> = u.iter().map(|r| r[j].clone()).collect();
                assert!(dot(row, &column).is_zero());
            }
        }
        let a: Matrix = vec![ints(&[2, 1]), ints(&[1, 4])];
        assert_eq!(
            inverse(&a).unwrap(),
            vec![vec![rat(4, 7), rat(-1, 7)], vec![rat(-1, 7), rat(2, 7)]]
        );
        assert!(inverse(&[ints(&[1, 2]), ints(&[2, 4])]).is_none());
    }

    #[test]
    fn ellipsoid() {
        // x**2 + y**2 + z**2 = 9: r3(9) = 30
        let a: Matrix = vec![ints(&[2, 0, 0]), ints(&[0, 2, 0]), ints(&[0, 0, 2])];
        assert_eq!(ellipsoid_points(&a, &ints(&[0, 0, 0]), &int(-9)).unwrap().len(), 30);
        assert_eq!(int_range(&rat(1, 2), &rat(9, 4)), (int(-1), int(2)));
    }

    #[test]
    fn obstructions() {
        let terms = |v: &[(i64, [u32; 3])]| -> Terms { v.iter().map(|(c, e)| (int(*c), e.to_vec())).collect() };
        let squares: Terms = terms(&[(1, [2, 0, 0]), (1, [0, 2, 0]), (1, [0, 0, 2]), (-7, [0, 0, 0])]);
        assert_eq!(obstruction(&squares, 3, &LOCAL_PRIMES, 8).unwrap(), Some(int(8)));
        let cubes: Terms = terms(&[(1, [3, 0, 0]), (1, [0, 3, 0]), (1, [0, 0, 3]), (-4, [0, 0, 0])]);
        assert_eq!(obstruction(&cubes, 3, &LOCAL_PRIMES, 8).unwrap(), Some(int(9)));
    }

    /// The number of solutions of `Q(x) = 0` with coordinates up to `bound`
    /// which the families of the cone give for parameters up to `range`.
    fn covered(a: &Matrix, bound: i64, range: i64) -> (usize, usize) {
        let zero: Vec<Rat> = vec![Rat::ZERO; 4];
        let first: Vec<Int> = quaternary_zeros(a).unwrap().remove(0);
        let cone: ConeFamilies = ConeFamilies::new(a, &zero, &first).unwrap();
        let mut found: BTreeSet<Vec<Int>> = BTreeSet::new();
        for family in cone.families().unwrap() {
            assert!(is_integral_family(&family));
            for point in Tuples::new(-range, range + 1, cone.names.len()) {
                let values: Vec<Int> = family
                    .iter()
                    .map(|p| {
                        numer(&p.iter().fold(Rat::ZERO, |t, (m, c)| {
                            let term: Int = point
                                .iter()
                                .zip(m)
                                .fold(Int::ONE, |t, (v, e)| t * int(*v).pow(*e as usize));
                            t + c * rat_from_int(&term)
                        }))
                    })
                    .collect();
                assert!(form_value(a, &values).is_zero());
                if values.iter().all(|v| abs(v) <= int(bound)) {
                    found.insert(values);
                }
            }
        }
        let all: usize = Tuples::new(-bound, bound + 1, 4)
            .filter(|v| form_value(a, &ints(v)).is_zero())
            .count();
        (found.len(), all)
    }

    #[test]
    fn cones_in_four_unknowns() {
        // x*y = z*w, x**2 + y**2 + z**2 = w**2 (Gaussian integers), x**2 + 5*y**2 = z*w (class number 2)
        let split: Matrix = vec![
            ints(&[0, 1, 0, 0]),
            ints(&[1, 0, 0, 0]),
            ints(&[0, 0, 0, -1]),
            ints(&[0, 0, -1, 0]),
        ];
        let sphere: Matrix = vec![
            ints(&[2, 0, 0, 0]),
            ints(&[0, 2, 0, 0]),
            ints(&[0, 0, 2, 0]),
            ints(&[0, 0, 0, -2]),
        ];
        let ideal: Matrix = vec![
            ints(&[2, 0, 0, 0]),
            ints(&[0, 10, 0, 0]),
            ints(&[0, 0, 0, -1]),
            ints(&[0, 0, -1, 0]),
        ];
        for a in [&split, &sphere, &ideal] {
            let (found, all) = covered(a, 3, 3);
            assert_eq!(found, all, "{:?}", a);
        }
    }

    #[test]
    fn maximal_orders() {
        assert_eq!(fundamental_discriminant(&int(-75)), (int(-3), int(5)));
        assert_eq!(fundamental_discriminant(&int(-16)), (int(-4), int(2)));
        for (d0, classes) in [(-4, 1), (-20, 2), (-23, 3), (40, 2)] {
            let order: MaximalOrder = MaximalOrder::new(&int(d0));
            assert!(order.class_representatives().unwrap().len() >= classes, "{}", d0);
        }
        assert_eq!(congruence_step((0, 1), 4, 2, 6), Some((2, 3)));
        assert_eq!(congruence_step((0, 1), 4, 1, 6), None);
    }
}
