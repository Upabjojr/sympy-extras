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

use std::collections::BTreeSet;

use crate::core::basic::Basic;
use crate::error::{arithmetic_error, value_error, PolyError, PolyResult};
use crate::ntheory::factor_::factorint;
use crate::ntheory::quadratic_forms::{form_anisotropic_place, rational_diagonalization, represents_rationally};
use crate::numbers::*;
use crate::solvers::conics::{cone_families, TernaryForm};
use crate::solvers::diophantine::{
    binary_quadratic, integer_of, integer_symbol, name_of, not_implemented, printed, solve_ternary_quadratic,
    DiophantineEquation, Kind, Solution, Solutions, GENERAL_PYTHAGOREAN, GENERAL_SUM_OF_SQUARES,
    HOMOGENEOUS_TERNARY_QUADRATIC, HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL,
};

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
/// three or more unknowns other than a sum of squares or SymPy's general
/// Pythagorean equation.
pub fn handles_quadratic(eq: &DiophantineEquation) -> bool {
    let other: [Kind; 2] = [GENERAL_SUM_OF_SQUARES, GENERAL_PYTHAGOREAN];
    eq.total_degree == 2 && eq.dimension >= 3 && !eq.kind.is_some_and(|k| other.contains(&k))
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
    let form: TernaryForm = [
        halved(&a[0][0]),
        halved(&a[1][1]),
        halved(&a[2][2]),
        a[0][1].clone(),
        a[0][2].clone(),
        a[1][2].clone(),
    ];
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
}
