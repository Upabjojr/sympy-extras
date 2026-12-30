//! The logarithmic part of Trager's algorithm on a curve with symbolic
//! parameters: the residues algebraic over the field `C = QQ(a, b, ...)` of
//! the parameters, the divisors of the residues and the functions with a
//! multiple of them as divisor, over a finite extension of `C`; ported from
//! `sympy_extras.integrals.curves_parametric_logs`.
//!
//! [`super::curves_parametric`] reduces the integrand by Hermite's method to
//! `h = sum_i A_i w_i/D` in an integral basis `w` normal at infinity of the
//! curve `F(z, y) = 0` over `C` (`x = N + 1/z`, `D` squarefree, `h dz` without
//! pole above `z = oo`). This module computes the rest of Trager's algorithm
//! with the field of constants `C`, without the Puiseux expansions of the
//! rational case (whose number fields are over the rationals):
//!
//! 1. **Unramified poles.** Let `Delta` be the discriminant of the integral
//!    basis (`det Tr(w_i w_j)`, whose roots are the branch points) and `D = D_0
//!    D_1` with `D_1 = gcd(D, Delta)`. Above the roots of `D_0` the places are
//!    unramified, so `B = O/D_0 O` (`O = sum_i C[z] w_i`, multiplied by the
//!    table of the basis) is a product of the residue fields of those places,
//!    an étale algebra, and `O/D_0^r O` the product of the local rings modulo
//!    `pi^r`. The places above the roots of `D_1` must carry no residue: `A =
//!    sum_i A_i w_i` vanishes at all of them, `A^n` in `D_1 O`; otherwise
//!    nothing is decided here.
//! 2. **Residues.** At a place `P` above a root `z_0` of `D_0`, `z - z_0` is a
//!    local parameter and the residue of `h dz` is `alpha(P)` for `alpha = A/D'
//!    mod D_0` in `B`. The residues are the eigenvalues of the multiplication
//!    by `alpha` on `B`, the roots of its characteristic polynomial `R(t)` over
//!    `C`.
//! 3. **The field of the residues** `K` is the splitting field of `R` over
//!    `C`, built by primitive elements: a root `rho` of an irreducible factor
//!    `g` over `K` is adjoined as `theta' = rho + s theta`, whose minimal
//!    polynomial over `C` is that of the multiplication by `theta'` on
//!    `K[t]/(g)` (when it has full degree), with the matrix between the powers
//!    of `theta'` and the tower basis `theta^i rho^j` (the embedding, and the
//!    expression of the elements in the tower). Polynomials over `K` are
//!    factored by Trager's norms: `N_s(t) = Norm_{K/C} g(t - s theta)` (the
//!    characteristic polynomial of the multiplication by `t` on `K[t]/(g(t - s
//!    theta))`), squarefree for a suitable `s`, is factored over `C` (the
//!    multivariate factorisation over the rationals and Gauss's lemma), and `g
//!    = prod_q gcd(g(t), q(t + s theta))`.
//! 4. **The divisors.** A basis `beta_j` of the span of the residues over the
//!    rationals (their coordinates in `K` over `C`, cleared of denominators,
//!    compared coefficient by coefficient in the parameters) gives the divisors
//!    `delta_j = sum_rho c_{j rho} [rho]` of degree zero, `[rho]` the sum of the
//!    places of residue `rho`. With `e_rho` in `B x K` the idempotent of those
//!    places (Lagrange's interpolation of the eigenvalues of `alpha`, lifted
//!    modulo `D_0^r` by Newton's iteration `e <- 3e^2 - 2e^3`), `ord_P N >= r`
//!    at the places of residue `rho` is `N e_rho = 0` in `O/D_0^r O`, a set of
//!    linear equations over `K`. A function `u = N/D_0^k` with divisor `n
//!    delta_j` is sought as `N = sum_i N_i w_i`, `deg N_i <= k deg D_0 - k_i`
//!    (no pole above `z = oo`, `k_i` the pole orders of the basis there), `N`
//!    of order at least `n c_{j rho} + k` at the places of residue `rho`: a nonzero solution
//!    has exactly that divisor (the degrees being zero).
//! 5. **The torsion.** On a curve of genus zero every divisor of degree zero
//!    over `K` is principal over `K` (Hilbert's theorem 90), so `n = 1`.
//!    Otherwise the order of `delta_j` is read at a *good specialisation* `a_0`
//!    of the parameters: the plane curve keeps its total degree, stays
//!    absolutely irreducible and keeps its genus, so that the family has
//!    constant `delta`-invariant and a simultaneous normalisation (Teissier;
//!    Chiang-Hsieh and Lipman), a smooth family of curves: the Jacobian has good
//!    reduction at the place of `K` above `a_0`, and the reduction is injective
//!    on the torsion (residue characteristic zero: the kernel of the reduction
//!    is a formal group, torsion free); `D_0` stays squarefree and away from the
//!    discriminant, the minimal polynomial of `K` squarefree and the residues
//!    distinct, so the places of residue `rho` reduce to those of residue
//!    `rho(a_0)` and `delta_j(a_0)` is the reduction of `delta_j`. Its order
//!    `m_0` is found by the same linear algebra over the number field of the
//!    place (the multiples bounded by the reduction modulo primes of
//!    [`super::curves_torsion`]); then `delta_j` is torsion exactly when `m_0
//!    delta_j` is principal. A `delta_j(a_0)` with no principal multiple up to
//!    the bound, or a generic `delta_j` not principal at `m_0`, is not torsion:
//!    the integral is **not elementary** (Trager's theorem).
//! 6. **The check.** `h - sum_j beta_j/(n_j m_j) u_j'/u_j` is computed in the
//!    function field over `K`: zero, the integral is elementary; otherwise it
//!    is a nonzero differential of the first kind and the integral is **not
//!    elementary**.
//!
//! Every verdict is for generic values of the parameters (the computation is
//! over the field `C` of rational functions of the parameters), the
//! convention of [`super::curves_parametric`].

// References: B. M. Trager, Integration of algebraic functions, PhD thesis, MIT, 1984 (residues,
// divisors and the torsion test, chapters 5 and 6; factorisation over algebraic extensions by
// norms); M. Bronstein, Symbolic integration tutorial, ISSAC 1998, section 2; B. Teissier,
// Résolution simultanée I, II, Lecture Notes in Mathematics 777, Springer, 1980; H.-J. Chiang-Hsieh,
// J. Lipman, A numerical criterion for simultaneous normalization, Duke Math. J. 133 (2006),
// 347-390; H. Cohen, A course in computational algebraic number theory, Springer, 1993, algorithm
// 2.2.9 (the characteristic polynomial through the Hessenberg form).

#![allow(clippy::mutable_key_type)]
// the matrix loops index as the Python ones do
#![allow(clippy::needless_range_loop)]

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use super::curves::{int, rank};
use super::curves_parametric::{points, specialised, CPoly, Constant, ConstantField, Reason};
use super::curves_torsion::{genus_of_orders, torsion_bound};
use crate::core::add::add;
use crate::core::basic::Basic;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult};
use crate::ntheory::factor_::divisors as divisors_of;
use crate::ntheory::generate::nextprime;
use crate::numbers::{lcm, Int, Rat};
use crate::polys::densearith::{dup_div, dup_mul, dup_mul_ground, dup_rem, dup_sub};
use crate::polys::densebasic::{dup_degree, dup_strip};
use crate::polys::densetools::{dup_diff, dup_monic, dup_shift};
use crate::polys::domains::{Domain, FiniteField, FracElement, PolynomialRing, QuotientField, RationalField, QQ};
use crate::polys::euclidtools::{dup_gcd, dup_invert};
use crate::polys::functionfields::{Element, FunctionField};
use crate::polys::galoistools::gf_factor_sqf;
use crate::polys::polytools::{cancel, factor_list};
use crate::polys::polyutils::dict_from_expr;
use crate::polys::rings::PolyElement;
use crate::polys::sqfreetools::dup_sqf_part;
use crate::simplify::radsimp::fraction;

/// The extension `K` as a domain.
pub type ExtensionField = QuotientField<ConstantField>;
/// An element of a finite extension `K = C[theta]/(m)`: a polynomial in
/// `theta` over `C` of degree below `[K : C]`, highest degree first.
pub type KElement = Vec<Constant>;
/// A polynomial over `K`, highest degree first.
pub type KPoly = Vec<KElement>;
/// A matrix by rows.
type Matrix<T> = Vec<Vec<T>>;
/// A polynomial over the domain `F`, highest degree first.
type Poly<F> = Vec<<F as Domain>::Elem>;
/// `table[i][j]` the coordinates of `w_i w_j`, polynomials.
type Table<F> = Vec<Vec<Vec<Poly<F>>>>;

type CField = FunctionField<ConstantField>;
type CElement = Element<ConstantField>;

/// The largest degree over `C` of the field of the residues built
/// (`RESIDUE_FIELD_DEGREE`).
pub const RESIDUE_FIELD_DEGREE: usize = 12;

/// The multiples of a divisor tried at a specialisation without a bound on
/// the torsion (Mazur's bound for the elliptic curves over the rationals)
/// (`TORSION_BOUND`).
pub const TORSION_BOUND: i64 = 12;

// ---------------------------------------------------------------------
// Linear algebra over a field

/// The inverse of the square matrix `m` over the field `f` by Gauss-Jordan
/// elimination, `None` when it is singular (`_inverse_matrix`).
fn inverse_matrix<F: Domain>(m: &Matrix<F::Elem>, f: &F) -> PolyResult<Option<Matrix<F::Elem>>> {
    let n: usize = m.len();
    let mut work: Matrix<F::Elem> = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .cloned()
                .chain((0..n).map(|j| if i == j { f.one() } else { f.zero() }))
                .collect()
        })
        .collect();
    for column in 0..n {
        let Some(pivot) = (column..n).find(|r| !f.is_zero(&work[*r][column])) else {
            return Ok(None);
        };
        work.swap(column, pivot);
        let inverse: F::Elem = f.invert(&work[column][column])?;
        for c in work[column].iter_mut() {
            if !f.is_zero(c) {
                *c = f.mul(c, &inverse);
            }
        }
        let line: Vec<F::Elem> = work[column].clone();
        for r in 0..n {
            if r != column && !f.is_zero(&work[r][column]) {
                let factor: F::Elem = work[r][column].clone();
                subtract_multiple(&mut work[r], &factor, &line, f);
            }
        }
    }
    Ok(Some(work.into_iter().map(|row| row[n..].to_vec()).collect()))
}

/// `row - factor*other` in place.
fn subtract_multiple<F: Domain>(row: &mut [F::Elem], factor: &F::Elem, other: &[F::Elem], f: &F) {
    for (a, b) in row.iter_mut().zip(other) {
        if !f.is_zero(b) {
            *a = f.sub(a, &f.mul(factor, b));
        }
    }
}

/// The row vector `v` times the matrix `m` (`_row_times`).
fn row_times<F: Domain>(v: &[F::Elem], m: &Matrix<F::Elem>, f: &F) -> Vec<F::Elem> {
    let mut result: Vec<F::Elem> = vec![f.zero(); m.first().map_or(0, Vec::len)];
    for (c, row) in v.iter().zip(m) {
        if f.is_zero(c) {
            continue;
        }
        for (total, entry) in result.iter_mut().zip(row) {
            if !f.is_zero(entry) {
                *total = f.add(total, &f.mul(c, entry));
            }
        }
    }
    result
}

/// The characteristic polynomial `det(t I - m)` of a square matrix over the
/// field `f` (monic, highest degree first), through the Hessenberg form
/// (Cohen, algorithm 2.2.9) (`_charpoly`).
fn charpoly<F: Domain>(matrix: &Matrix<F::Elem>, f: &F) -> PolyResult<Poly<F>> {
    let n: usize = matrix.len();
    let mut h: Matrix<F::Elem> = matrix.clone();
    for m in 1..n.saturating_sub(1) {
        let Some(i) = (m..n).find(|r| !f.is_zero(&h[*r][m - 1])) else {
            continue;
        };
        if i != m {
            h.swap(i, m);
            for row in h.iter_mut() {
                row.swap(i, m);
            }
        }
        let pivot: F::Elem = f.invert(&h[m][m - 1])?;
        for j in m + 1..n {
            if f.is_zero(&h[j][m - 1]) {
                continue;
            }
            let u: F::Elem = f.mul(&h[j][m - 1], &pivot);
            let line: Vec<F::Elem> = h[m].clone();
            subtract_multiple(&mut h[j], &u, &line, f);
            for row in h.iter_mut() {
                if !f.is_zero(&row[j]) {
                    row[m] = f.add(&row[m], &f.mul(&u, &row[j]));
                }
            }
        }
    }
    let mut p: Vec<Poly<F>> = vec![vec![f.one()]];
    for m in 1..=n {
        let mut current: Poly<F> = dup_mul(&[f.one(), f.neg(&h[m - 1][m - 1])], &p[m - 1], f);
        let mut t: F::Elem = f.one();
        for i in 1..m {
            t = f.mul(&t, &h[m - i][m - i - 1]);
            if f.is_zero(&t) {
                break;
            }
            let c: F::Elem = f.mul(&t, &h[m - i - 1][m - 1]);
            if !f.is_zero(&c) {
                current = dup_sub(&current, &dup_mul_ground(&p[m - i - 1], &c, f), f);
            }
        }
        p.push(current);
    }
    Ok(p.swap_remove(n))
}

/// The coefficients of a dense polynomial lowest degree first, padded to
/// `size` (`_low`).
fn low<F: Domain>(p: &[F::Elem], size: usize, f: &F) -> Vec<F::Elem> {
    let mut result: Vec<F::Elem> = p.iter().rev().cloned().collect();
    if result.len() < size {
        result.resize(size, f.zero());
    }
    result
}

/// The dense polynomial (highest degree first) of the coefficients `v` given
/// lowest degree first (`_high`).
fn high<F: Domain>(v: &[F::Elem], f: &F) -> Poly<F> {
    let reversed: Vec<F::Elem> = v.iter().rev().cloned().collect();
    dup_strip(&reversed, f)
}

/// `z^k`, highest degree first.
fn unit_polynomial<F: Domain>(k: usize, f: &F) -> Poly<F> {
    let mut result: Poly<F> = vec![f.zero(); k + 1];
    result[0] = f.one();
    result
}

fn degree<T>(p: &[T]) -> usize {
    dup_degree(p).max(0) as usize
}

// ---------------------------------------------------------------------
// Finite extensions of the field of the parameters

/// The rational `q` as an element of the field of the parameters.
fn rational_constant(q: &Rat, c: &ConstantField) -> Constant {
    c.from_ring(&c.ring.ring.ground(q.clone()))
}

/// A finite extension `K = C[theta]/(m)` of the field `C` of the parameters,
/// with the tower it was built by: `K` is `P(rho)` for a root `rho` of the
/// irreducible `adjoined` over the parent field `P = C(theta_P)`, `theta = rho
/// + s theta_P`; `to_tower` has the coordinates of `theta^l` in the tower basis
/// `theta_P^i rho^j` (index `j [P : C] + i`), `from_tower` is its inverse. The
/// field `C` itself is `C[theta]/(theta)` (`ResidueField`).
#[derive(Debug, Clone)]
pub struct ResidueField {
    pub c: ConstantField,
    /// The minimal polynomial of the generator over `C`, monic.
    pub minpoly: CPoly,
    pub k: ExtensionField,
    pub degree: usize,
    /// The parent field and the monic polynomial whose root is adjoined.
    parent: Option<(Rc<ResidueField>, KPoly)>,
    to_tower: Matrix<Constant>,
    from_tower: Matrix<Constant>,
    /// The expression of the root adjoined, computed when first asked.
    root: OnceCell<Option<Basic>>,
}

impl ResidueField {
    fn new(
        c: ConstantField,
        minpoly: CPoly,
        parent: Option<(Rc<ResidueField>, KPoly)>,
        to_tower: Matrix<Constant>,
        from_tower: Matrix<Constant>,
    ) -> PolyResult<ResidueField> {
        Ok(ResidueField {
            k: QuotientField::new(c.clone(), minpoly.clone())?,
            degree: degree(&minpoly),
            c,
            minpoly,
            parent,
            to_tower,
            from_tower,
            root: OnceCell::new(),
        })
    }

    /// The field `C` itself (`rational`).
    pub fn rational(c: &ConstantField) -> PolyResult<ResidueField> {
        ResidueField::new(c.clone(), vec![c.one(), c.zero()], None, Vec::new(), Vec::new())
    }

    /// The element `c` of `C` in `K` (`constant`).
    pub fn constant(&self, c: &Constant) -> KElement {
        self.k.from_ground(c)
    }

    /// A polynomial over `C` as one over `K` (`constant_poly`).
    pub fn constant_poly(&self, p: &[Constant]) -> KPoly {
        lift(p, &self.c)
    }

    fn tower_vector(&self, x: &[Constant]) -> Vec<Constant> {
        row_times(&low(x, self.degree, &self.c), &self.to_tower, &self.c)
    }

    fn from_tower_vector(&self, v: &[Constant]) -> KElement {
        high(&row_times(v, &self.from_tower, &self.c), &self.c)
    }

    fn parent_field(&self) -> PolyResult<&ResidueField> {
        match &self.parent {
            Some((parent, _)) => Ok(parent),
            None => Err(value_error("a field without parent".to_string())),
        }
    }

    /// An element of the parent field in this one (`from_parent`).
    pub fn from_parent(&self, x: &[Constant]) -> PolyResult<KElement> {
        self.parent_field()?;
        Ok(self.from_tower_vector(&low(x, self.degree, &self.c)))
    }

    /// The root `rho` adjoined to the parent field (`root`).
    pub fn root(&self) -> PolyResult<KElement> {
        let parent: &ResidueField = self.parent_field()?;
        let mut v: Vec<Constant> = vec![self.c.zero(); self.degree];
        v[parent.degree] = self.c.one();
        Ok(self.from_tower_vector(&v))
    }

    /// The extension by a root of the polynomial `g` over this field,
    /// irreducible of degree at least two, by a primitive element `rho + s
    /// theta` (see the module documentation) (`adjoin`).
    pub fn adjoin(self: &Rc<Self>, g: &[KElement]) -> PolyResult<ResidueField> {
        let (k, c) = (&self.k, &self.c);
        let g: KPoly = dup_monic(g, k)?;
        let d: usize = degree(&g);
        let size: usize = self.degree * d;
        if size > RESIDUE_FIELD_DEGREE {
            return Err(value_error("the field of the residues is too large".to_string()));
        }
        let shifts: &[i64] = if self.degree == 1 {
            &[0]
        } else {
            &[1, -1, 2, -2, 3, -3, 5, -5, 7]
        };
        for s in shifts {
            // theta' = t + s theta_P in P[t]/(g)
            let shift: KElement = if self.degree > 1 {
                k.mul(&k.from_int(*s), &k.generator())
            } else {
                k.zero()
            };
            let theta: KPoly = vec![k.one(), shift];
            let mut power: KPoly = vec![k.one()];
            let mut rows: Matrix<Constant> = Vec::new();
            for _ in 0..=size {
                rows.push(self.flatten(&power, d));
                power = dup_rem(&dup_mul(&power, &theta, k), &g, k)?;
            }
            let last: Vec<Constant> = rows.pop().expect("a row");
            let Some(inverse) = inverse_matrix(&rows, c)? else {
                continue;
            };
            let relation: Vec<Constant> = row_times(&last, &inverse, c);
            let minpoly: CPoly = std::iter::once(c.one())
                .chain(relation.iter().rev().map(|entry| c.neg(entry)))
                .collect();
            return ResidueField::new(c.clone(), minpoly, Some((Rc::clone(self), g)), rows, inverse);
        }
        Err(value_error("no primitive element found".to_string()))
    }

    /// The coordinates over `C` of an element `sum_j p_j rho^j` of the tower
    /// `K[rho]` (index `j [K : C] + i` for `theta^i rho^j`) (`_flatten`).
    fn flatten(&self, p: &[KElement], d: usize) -> Vec<Constant> {
        low(p, d, &self.k)
            .iter()
            .flat_map(|c| low(c, self.degree, &self.c))
            .collect()
    }

    /// `x` as an expression in the parameters (named as the field of the
    /// parameters names them) and radicals: through the tower, each step a
    /// root of a binomial or of a quadratic polynomial; `None` when a step has
    /// no such expression (or the field has no tower) (`expression`).
    pub fn expression(&self, x: &[Constant]) -> PolyResult<Option<Basic>> {
        let c = &self.c;
        if self.degree == 1 {
            return Ok(Some(match x.first() {
                Some(value) => c.to_expr(value)?,
                None => Basic::zero(),
            }));
        }
        let Some((parent, _)) = &self.parent else {
            return Ok(None);
        };
        let Some(rho) = self.root_expression()? else {
            return Ok(None);
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (j, part) in self.tower_vector(x).chunks(parent.degree).enumerate() {
            let b: KElement = high(part, c);
            if b.is_empty() {
                continue;
            }
            let Some(coefficient) = parent.expression(&b)? else {
                return Ok(None);
            };
            terms.push(if j == 0 {
                coefficient
            } else {
                mul(&[coefficient, pow(&rho, &int(j as i64))?])?
            });
        }
        Ok(Some(add(&terms)?))
    }

    /// The expression of the root `rho` adjoined to the parent field (`None`
    /// without one) (`root_expression`).
    pub fn root_expression(&self) -> PolyResult<Option<Basic>> {
        if let Some(known) = self.root.get() {
            return Ok(known.clone());
        }
        let found: Option<Basic> = match &self.parent {
            Some((parent, adjoined)) => parent.root_of(adjoined)?,
            None => None,
        };
        Ok(self.root.get_or_init(|| found).clone())
    }

    /// A root of the monic polynomial `g` over this field in radicals when `g`
    /// is a binomial `t^q - c` or quadratic, else `None` (`_root_of`).
    fn root_of(&self, g: &[KElement]) -> PolyResult<Option<Basic>> {
        let k = &self.k;
        let d: usize = degree(g);
        if g[1..d].iter().all(|c| c.is_empty()) {
            return self.radical(&k.neg(&g[d]), d);
        }
        if d != 2 {
            return Ok(None);
        }
        // t**2 + p t + q: -p/2 + sqrt(p**2/4 - q)
        let one_half: Rat = Rat::ONE / Rat::from(Int::from(2));
        let half: KElement = k.mul(&g[1], &self.constant(&rational_constant(&one_half, &self.c)));
        let root: Option<Basic> = self.radical(&k.sub(&k.mul(&half, &half), &g[2]), 2)?;
        let minus_half: Option<Basic> = self.expression(&k.neg(&half))?;
        match (minus_half, root) {
            (Some(minus_half), Some(root)) => Ok(Some(add(&[minus_half, root])?)),
            _ => Ok(None),
        }
    }

    /// A `q`-th root of the element `c` of this field: `theta^j c_0^(1/q)`
    /// when `c = theta^(q j) c_0` with `c_0` in `C` (the `q`-th powers taken
    /// out of the numerator and the denominator of `c_0`), otherwise the
    /// `q`-th root of its expression (`_radical`).
    fn radical(&self, c: &KElement, q: usize) -> PolyResult<Option<Basic>> {
        let k = &self.k;
        if c.is_empty() {
            return Ok(Some(Basic::zero()));
        }
        if self.degree > 1 {
            let inverse: KElement = k.invert(&k.generator())?;
            for j in 0..self.degree {
                let c_0: KElement = k.mul(c, &k.pow(&inverse, (q * j) as u64));
                if c_0.len() == 1 {
                    if let Some(power) = self.expression(&k.pow(&k.generator(), j as u64))? {
                        return Ok(Some(mul(&[power, constant_radical(&c_0[0], q, &self.c)?])?));
                    }
                }
            }
        } else if c.len() == 1 {
            return Ok(Some(constant_radical(&c[0], q, &self.c)?));
        }
        match self.expression(c)? {
            Some(inner) => Ok(Some(pow(&inner, &unit_fraction(q)?)?)),
            None => Ok(None),
        }
    }
}

/// `1/q` as an expression.
fn unit_fraction(q: usize) -> PolyResult<Basic> {
    Basic::rational(Int::ONE, Int::from(q))
}

/// A `q`-th root of the polynomial `p` in the parameters, the `q`-th powers of
/// its factors taken out (a product of `q`-th roots is a `q`-th root of the
/// product) (`_polynomial_radical`).
fn polynomial_radical(p: &PolyElement<RationalField>, q: usize, c: &ConstantField) -> PolyResult<Basic> {
    let (constant, factors) = factor_list(&c.ring.to_expr(p)?, &[])?;
    let q_int: i64 = q as i64;
    let mut outside: Vec<Basic> = Vec::new();
    let mut remaining: Vec<Basic> = Vec::new();
    for (base, k) in &factors {
        let exponent: i64 = k
            .as_rational()
            .filter(|k| k.is_int())
            .and_then(|k| i64::try_from(k.numerator()).ok())
            .unwrap_or(1);
        if exponent >= q_int {
            outside.push(pow(base, &int(exponent / q_int))?);
        }
        if exponent % q_int != 0 {
            remaining.push(pow(base, &int(exponent % q_int))?);
        }
    }
    mul(&[
        mul(&outside)?,
        pow(&constant, &unit_fraction(q)?)?,
        pow(&mul(&remaining)?, &unit_fraction(q)?)?,
    ])
}

/// A `q`-th root of the element `value` of `C`: that of its numerator over
/// that of its denominator (`_constant_radical`).
fn constant_radical(value: &Constant, q: usize, c: &ConstantField) -> PolyResult<Basic> {
    let denominator: Basic = polynomial_radical(&value.denom, q, c)?;
    mul(&[polynomial_radical(&value.numer, q, c)?, pow(&denominator, &int(-1))?])
}

/// The polynomial over `C` as an expression in `t` (`_polynomial_expr`).
fn polynomial_expr(p: &CPoly, c: &ConstantField, t: &Basic) -> PolyResult<Basic> {
    let mut terms: Vec<Basic> = Vec::new();
    for (i, coefficient) in p.iter().enumerate() {
        if !c.is_zero(coefficient) {
            terms.push(mul(&[
                c.to_expr(coefficient)?,
                pow(t, &int((p.len() - 1 - i) as i64))?,
            ])?);
        }
    }
    add(&terms)
}

/// The monic irreducible factors over `C` of the squarefree polynomial `f`:
/// its numerator factored over the rationals in the variable and the
/// parameters (Gauss's lemma) (`_factor_over_parameters`).
fn factor_over_parameters(f: &CPoly, c: &ConstantField) -> PolyResult<Vec<CPoly>> {
    if dup_degree(f) <= 1 {
        return Ok(vec![dup_monic(f, c)?]);
    }
    let mut name: String = "residue_t".to_string();
    while c.ring.names.contains(&name) {
        name.push('_');
    }
    let t: Basic = Dummy::new(&name, &[]).0;
    let numerator: Basic = fraction(&cancel(&polynomial_expr(f, c, &t)?, &[])?)?.0;
    let mut variables: Vec<Basic> = vec![t.clone()];
    variables.extend(c.ring.names.iter().map(|n| Symbol::new(n, &[]).0));
    let (_, factors) = factor_list(&numerator, &variables)?;
    let mut result: Vec<CPoly> = Vec::new();
    for (g, _) in &factors {
        if !g.free_symbols().contains(&t) {
            continue;
        }
        let terms = dict_from_expr(g, std::slice::from_ref(&name), c)?;
        let top: u32 = terms.keys().map(|m| m[0]).max().unwrap_or(0);
        let coefficients: CPoly = (0..=top)
            .rev()
            .map(|e| terms.get(&vec![e]).cloned().unwrap_or_else(|| c.zero()))
            .collect();
        result.push(dup_monic(&coefficients, c)?);
    }
    Ok(result)
}

fn is_squarefree<F: Domain>(p: &[F::Elem], f: &F) -> bool {
    dup_degree(&dup_gcd(p, &dup_diff(p, 1, f), f)) <= 0
}

/// `Norm_{K/C}(g)` for a monic `g` over `K`: the characteristic polynomial of
/// the multiplication by `t` on `K[t]/(g)` (`_norm`).
fn norm(field: &ResidueField, g: &KPoly) -> PolyResult<CPoly> {
    let (k, c) = (&field.k, &field.c);
    let d: usize = degree(g);
    let mut rows: Matrix<Constant> = Vec::new();
    for j in 0..d {
        for i in 0..field.degree {
            // theta^i t^j times t
            let mut element: KPoly = vec![k.reduce(unit_polynomial(i, c))];
            element.resize(j + 2, k.zero());
            rows.push(field.flatten(&dup_rem(&element, g, k)?, d));
        }
    }
    charpoly(&rows, c)
}

/// The monic irreducible factors over `K` of the monic squarefree `f`
/// (Trager's factorisation by norms) (`_factor_over`).
fn factor_over(field: &ResidueField, f: &KPoly) -> PolyResult<Vec<KPoly>> {
    let (k, c) = (&field.k, &field.c);
    if dup_degree(f) <= 1 {
        return Ok(vec![f.clone()]);
    }
    if field.degree == 1 {
        let constants: CPoly = f
            .iter()
            .map(|e| e.first().cloned().unwrap_or_else(|| c.zero()))
            .collect();
        let factors: Vec<CPoly> = factor_over_parameters(&constants, c)?;
        return Ok(factors.iter().map(|q| field.constant_poly(q)).collect());
    }
    for s in [0, 1, -1, 2, -2, 3, -3] {
        let shift: KElement = k.mul(&k.from_int(s), &k.generator());
        let shifted: KPoly = dup_shift(f, &k.neg(&shift), k);
        let norm: CPoly = norm(field, &shifted)?;
        if !is_squarefree(&norm, c) {
            continue;
        }
        let mut factors: Vec<KPoly> = Vec::new();
        for q in factor_over_parameters(&norm, c)? {
            let g: KPoly = dup_gcd(&shifted, &field.constant_poly(&q), k);
            if dup_degree(&g) >= 1 {
                factors.push(dup_monic(&dup_shift(&g, &shift, k), k)?);
            }
        }
        return Ok(factors);
    }
    Err(value_error("no squarefree norm found".to_string()))
}

/// The splitting field over `C` of the squarefree polynomial `r` and its roots
/// there; `Value` beyond [`RESIDUE_FIELD_DEGREE`] (`splitting_field`).
pub fn splitting_field(r: &CPoly, c: &ConstantField) -> PolyResult<(Rc<ResidueField>, Vec<KElement>)> {
    let mut field: Rc<ResidueField> = Rc::new(ResidueField::rational(c)?);
    let mut pending: Vec<KPoly> = vec![field.constant_poly(r)];
    let mut roots: Vec<KElement> = Vec::new();
    while !pending.is_empty() {
        let mut nonlinear: Vec<KPoly> = Vec::new();
        for g in &pending {
            for factor in factor_over(&field, g)? {
                match dup_degree(&factor) {
                    1 => roots.push(field.k.neg(&factor[1])),
                    d if d > 1 => nonlinear.push(factor),
                    _ => {}
                }
            }
        }
        let Some(first) = nonlinear.first() else {
            break;
        };
        let bigger: Rc<ResidueField> = Rc::new(field.adjoin(first)?);
        let rho: KElement = bigger.root()?;
        roots = roots.iter().map(|x| bigger.from_parent(x)).collect::<PolyResult<_>>()?;
        roots.push(rho.clone());
        pending = Vec::new();
        for g in &nonlinear {
            pending.push(g.iter().map(|x| bigger.from_parent(x)).collect::<PolyResult<_>>()?);
        }
        // the adjoined factor without the root found
        let k: &ExtensionField = &bigger.k;
        pending[0] = dup_div(&pending[0], &[k.one(), k.neg(&rho)], k)?.0;
        field = bigger;
    }
    Ok((field, roots))
}

// ---------------------------------------------------------------------
// The algebra O/D^r O at the regular poles

/// `O/M O` for the ring `O = sum_i F[z] w_i` of the integral elements, `w_i
/// w_j = sum_k m_{ijk} w_k` (`table[i][j]` the polynomials `m_{ijk}`):
/// elements as the lists of their `n` coordinates, polynomials in `z` reduced
/// modulo `M` (`_Algebra`).
struct ResidueAlgebra<F: Domain> {
    f: F,
    r: PolynomialRing<F>,
    modulus: Poly<F>,
    n: usize,
    table: Table<F>,
    unit: Vec<Poly<F>>,
    size: usize,
}

/// An element of a [`ResidueAlgebra`].
type Coordinates<F> = Vec<Poly<F>>;

impl<F: Domain> ResidueAlgebra<F> {
    fn new(f: &F, modulus: Poly<F>, table: &Table<F>, unit: &[Poly<F>]) -> PolyResult<ResidueAlgebra<F>> {
        let r: PolynomialRing<F> = PolynomialRing::new(f.clone(), "z");
        let mut reduced: Table<F> = Vec::new();
        for row in table {
            let mut line: Vec<Vec<Poly<F>>> = Vec::new();
            for entry in row {
                line.push(entry.iter().map(|c| r.rem(c, &modulus)).collect::<PolyResult<_>>()?);
            }
            reduced.push(line);
        }
        Ok(ResidueAlgebra {
            f: f.clone(),
            n: unit.len(),
            table: reduced,
            unit: unit.iter().map(|c| r.rem(c, &modulus)).collect::<PolyResult<_>>()?,
            size: degree(&modulus),
            r,
            modulus,
        })
    }

    fn reduced(&self, a: &[Poly<F>]) -> PolyResult<Coordinates<F>> {
        a.iter().map(|c| self.r.rem(c, &self.modulus)).collect()
    }

    fn sub(&self, a: &[Poly<F>], b: &[Poly<F>]) -> Coordinates<F> {
        a.iter().zip(b).map(|(u, v)| self.r.sub(u, v)).collect()
    }

    fn scaled(&self, a: &[Poly<F>], c: &F::Elem) -> Coordinates<F> {
        a.iter().map(|u| dup_mul_ground(u, c, &self.f)).collect()
    }

    fn mul(&self, a: &[Poly<F>], b: &[Poly<F>]) -> PolyResult<Coordinates<F>> {
        let r = &self.r;
        let mut result: Coordinates<F> = vec![r.zero(); self.n];
        for (i, u) in a.iter().enumerate() {
            if u.is_empty() {
                continue;
            }
            for (j, v) in b.iter().enumerate() {
                if v.is_empty() {
                    continue;
                }
                let product: Poly<F> = r.rem(&r.mul(u, v), &self.modulus)?;
                if product.is_empty() {
                    continue;
                }
                for (total, m) in result.iter_mut().zip(&self.table[i][j]) {
                    if !m.is_empty() {
                        *total = r.add(total, &r.mul(&product, m));
                    }
                }
            }
        }
        self.reduced(&result)
    }

    fn times_z(&self, a: &[Poly<F>]) -> PolyResult<Coordinates<F>> {
        let z: Poly<F> = vec![self.f.one(), self.f.zero()];
        a.iter()
            .map(|c| self.r.rem(&self.r.mul(c, &z), &self.modulus))
            .collect()
    }

    /// The coordinates over `F` in the basis `z^j w_i` (index `i deg M + j`)
    /// (`flatten`).
    fn flatten(&self, a: &[Poly<F>]) -> Vec<F::Elem> {
        a.iter().flat_map(|c| low(c, self.size, &self.f)).collect()
    }
}

/// A polynomial over `F` as one over an extension `F[theta]/(m)` (`_lift`).
fn lift<F: Domain>(p: &[F::Elem], f: &F) -> Vec<Vec<F::Elem>> {
    p.iter()
        .map(|c| if f.is_zero(c) { Vec::new() } else { vec![c.clone()] })
        .collect()
}

// ---------------------------------------------------------------------
// The data of the logarithmic part

/// The pole orders at infinity of the basis, its table of multiplication
/// (`table[i][j]` the coordinates of `w_i w_j`, polynomials), the coordinates
/// of `1`, the unramified part `d` of the denominator and the coordinates of
/// `alpha = A/D' mod D` in `B = O/D O`, whose eigenvalues are the residues,
/// over the field of constants `F` (that of the parameters, the rationals at a
/// specialisation, or a prime field for its reduction) (`_Setup`).
struct Setup<F: Domain> {
    f: F,
    orders: Vec<i64>,
    d: Poly<F>,
    alpha: Vec<Poly<F>>,
    table: Table<F>,
    unit: Vec<Poly<F>>,
    powers: RefCell<HashMap<usize, Poly<F>>>,
}

impl<F: Domain> Setup<F> {
    fn new(f: F, orders: Vec<i64>, d: Poly<F>, alpha: Vec<Poly<F>>, table: Table<F>, unit: Vec<Poly<F>>) -> Setup<F> {
        Setup {
            f,
            orders,
            d,
            alpha,
            table,
            unit,
            powers: RefCell::new(HashMap::new()),
        }
    }

    /// `D^r` (`D_power`).
    fn d_power(&self, r: usize) -> Poly<F> {
        if let Some(found) = self.powers.borrow().get(&r) {
            return found.clone();
        }
        let found: Poly<F> = crate::polys::densearith::dup_pow(&self.d, r, &self.f);
        self.powers.borrow_mut().insert(r, found.clone());
        found
    }
}

/// The [`Setup`] of the integral `basis` of `e` (`_setup_on`).
fn setup_on<F: Domain>(
    e: &FunctionField<F>,
    basis: &[Element<F>],
    orders: &[i64],
    d: Poly<F>,
    alpha: Vec<Poly<F>>,
) -> PolyResult<Setup<F>> {
    let n: usize = basis.len();
    let mut table: Table<F> = vec![vec![Vec::new(); n]; n];
    for i in 0..n {
        for j in i..n {
            let coordinates: Vec<Poly<F>> = polynomial_coordinates(e, &e.mul(&basis[i], &basis[j]), basis)?;
            table[j][i] = coordinates.clone();
            table[i][j] = coordinates;
        }
    }
    let unit: Vec<Poly<F>> = polynomial_coordinates(e, &e.one(), basis)?;
    Ok(Setup::new(e.k.clone(), orders.to_vec(), d, alpha, table, unit))
}

/// The coordinates of the integral element `element` in the integral `basis`,
/// polynomials (`_polynomial_coordinates`).
fn polynomial_coordinates<F: Domain>(
    e: &FunctionField<F>,
    element: &Element<F>,
    basis: &[Element<F>],
) -> PolyResult<Vec<Poly<F>>> {
    let mut result: Vec<Poly<F>> = Vec::new();
    for c in e.coordinates(element, basis)? {
        if c.numer.is_empty() {
            result.push(Vec::new());
            continue;
        }
        if dup_degree(&c.denom) > 0 {
            return Err(value_error("an element which is not integral".to_string()));
        }
        result.push(dup_mul_ground(&c.numer, &e.k.invert(&c.denom[0])?, &e.k));
    }
    Ok(result)
}

/// The inclusion of the polynomials over `F` into those over `K`.
type Embed<F, K> = fn(&[<F as Domain>::Elem], &F) -> Vec<<K as Domain>::Elem>;

/// `(N, k)` with `u = sum_i N_i w_i/D^k`.
type Principal<K> = (Vec<Poly<K>>, usize);

/// The products of the basis elements and an idempotent.
type Columns<K> = Rc<Vec<Coordinates<K>>>;

/// The classes of places of the same residue over the extension `K` of the
/// field of constants `F` (`residues` the distinct eigenvalues of `alpha`, all
/// in `K`; `embed` the inclusion of the polynomials over `F` into those over
/// `K`), their idempotents in `O/D^r O x K`, and the search of a function with
/// a given divisor (`_Divisors`).
struct Divisors<F: Domain, K: Domain> {
    setup: Rc<Setup<F>>,
    k: K,
    embed: Embed<F, K>,
    residues: Vec<K::Elem>,
    algebras: RefCell<HashMap<usize, Rc<ResidueAlgebra<K>>>>,
    /// The idempotents of each class by the precision.
    idempotents: RefCell<HashMap<usize, BTreeMap<usize, Coordinates<K>>>>,
    columns: RefCell<HashMap<(usize, usize), Columns<K>>>,
}

impl<F: Domain, K: Domain> Divisors<F, K> {
    fn new(setup: Rc<Setup<F>>, k: K, embed: Embed<F, K>, residues: Vec<K::Elem>) -> Divisors<F, K> {
        Divisors {
            setup,
            k,
            embed,
            residues,
            algebras: RefCell::new(HashMap::new()),
            idempotents: RefCell::new(HashMap::new()),
            columns: RefCell::new(HashMap::new()),
        }
    }

    fn embedded(&self, polys: &[Poly<F>]) -> Vec<Poly<K>> {
        polys.iter().map(|c| (self.embed)(c, &self.setup.f)).collect()
    }

    /// `O/D^r O x K` (`algebra`).
    fn algebra(&self, r: usize) -> PolyResult<Rc<ResidueAlgebra<K>>> {
        if let Some(found) = self.algebras.borrow().get(&r) {
            return Ok(Rc::clone(found));
        }
        let setup: &Setup<F> = &self.setup;
        let table: Table<K> = setup
            .table
            .iter()
            .map(|row| row.iter().map(|entry| self.embedded(entry)).collect())
            .collect();
        let modulus: Poly<K> = (self.embed)(&setup.d_power(r), &setup.f);
        let found: Rc<ResidueAlgebra<K>> = Rc::new(ResidueAlgebra::new(
            &self.k,
            modulus,
            &table,
            &self.embedded(&setup.unit),
        )?);
        self.algebras.borrow_mut().insert(r, Rc::clone(&found));
        Ok(found)
    }

    /// The idempotent of the places whose residue is `residues[index]` modulo
    /// `D^r`: Lagrange's interpolation of the eigenvalues of `alpha` modulo
    /// `D`, then Newton's iteration `e <- 3e^2 - 2e^3` (the precision doubles)
    /// (`idempotent`).
    fn idempotent(&self, index: usize, r: usize) -> PolyResult<Coordinates<K>> {
        let k: &K = &self.k;
        let known: Option<(usize, Coordinates<K>)> = self
            .idempotents
            .borrow()
            .get(&index)
            .and_then(|found| found.range(..=r).next_back())
            .map(|(precision, e)| (*precision, e.clone()));
        let (mut precision, mut e): (usize, Coordinates<K>) = match known {
            Some(found) => found,
            None => {
                let b: Rc<ResidueAlgebra<K>> = self.algebra(1)?;
                let alpha: Coordinates<K> = self.embedded(&self.setup.alpha);
                let rho: &K::Elem = &self.residues[index];
                let mut e: Coordinates<K> = b.unit.clone();
                for (j, sigma) in self.residues.iter().enumerate() {
                    if j != index {
                        let factor: Coordinates<K> = b.sub(&alpha, &b.scaled(&b.unit, sigma));
                        e = b.scaled(&b.mul(&e, &factor)?, &k.invert(&k.sub(rho, sigma))?);
                    }
                }
                self.keep(index, 1, &e);
                (1, e)
            }
        };
        while precision < r {
            precision = (2 * precision).min(r);
            let b: Rc<ResidueAlgebra<K>> = self.algebra(precision)?;
            e = b.reduced(&e)?;
            let square: Coordinates<K> = b.mul(&e, &e)?;
            let cube: Coordinates<K> = b.mul(&square, &e)?;
            e = b.sub(&b.scaled(&square, &k.from_int(3)), &b.scaled(&cube, &k.from_int(2)));
            self.keep(index, precision, &e);
        }
        Ok(e)
    }

    fn keep(&self, index: usize, precision: usize, e: &Coordinates<K>) {
        self.idempotents
            .borrow_mut()
            .entry(index)
            .or_default()
            .insert(precision, e.clone());
    }

    /// The products `w_i e` modulo `D^r` of the basis elements and the
    /// idempotent of the class `index` (`columns`).
    fn columns(&self, index: usize, r: usize) -> PolyResult<Columns<K>> {
        if let Some(found) = self.columns.borrow().get(&(index, r)) {
            return Ok(Rc::clone(found));
        }
        let e: Coordinates<K> = self.idempotent(index, r)?;
        let b: Rc<ResidueAlgebra<K>> = self.algebra(r)?;
        let n: usize = self.setup.unit.len();
        let mut products: Vec<Coordinates<K>> = Vec::new();
        for i in 0..n {
            let mut w: Coordinates<K> = vec![Vec::new(); n];
            w[i] = vec![self.k.one()];
            products.push(b.mul(&w, &e)?);
        }
        let found: Columns<K> = Rc::new(products);
        self.columns.borrow_mut().insert((index, r), Rc::clone(&found));
        Ok(found)
    }

    /// `(N, k)` with `u = sum_i N_i w_i/D^k` of divisor `n sum_rho c_rho
    /// [rho]` (`coefficients` the `c_rho`, in the order of the residues), or
    /// `None` when that divisor is not principal (`principal_multiple`).
    fn principal_multiple(&self, coefficients: &[i64], n: i64) -> PolyResult<Option<Principal<K>>> {
        let setup: &Setup<F> = &self.setup;
        let field: &K = &self.k;
        let k: i64 = coefficients.iter().map(|c| -n * c).max().unwrap_or(0).max(0);
        let degree_den: i64 = k * degree(&setup.d) as i64;
        // the number of unknown coefficients of each N_i
        let sizes: Vec<usize> = setup
            .orders
            .iter()
            .map(|order| (degree_den - order + 1).max(0) as usize)
            .collect();
        let unknowns: usize = sizes.iter().sum();
        if unknowns == 0 {
            return Ok(None);
        }
        // the equations class by class, eliminated as they come: no solution
        // as soon as the rank is the number of unknowns
        let mut pivots: BTreeMap<usize, BTreeMap<usize, K::Elem>> = BTreeMap::new();
        let mut classes: Vec<(usize, i64)> = coefficients.iter().copied().enumerate().collect();
        classes.sort_by_key(|(_, c)| -c.abs());
        for (index, c) in classes {
            let r: i64 = n * c + k;
            if r <= 0 {
                continue;
            }
            let r: usize = r as usize;
            let b: Rc<ResidueAlgebra<K>> = self.algebra(r)?;
            let mut columns: Vec<Vec<K::Elem>> = Vec::new();
            for (product, size) in self.columns(index, r)?.iter().zip(&sizes) {
                let mut v: Coordinates<K> = product.clone();
                for _ in 0..*size {
                    columns.push(b.flatten(&v));
                    v = b.times_z(&v)?;
                }
            }
            for p in 0..columns[0].len() {
                crate::timeout::check()?;
                let row: BTreeMap<usize, K::Elem> = columns
                    .iter()
                    .enumerate()
                    .filter(|(_, column)| !field.is_zero(&column[p]))
                    .map(|(u, column)| (u, column[p].clone()))
                    .collect();
                if row.is_empty() {
                    continue;
                }
                let Some(reduced) = field.sparse_reduce(&[row], &pivots).pop() else {
                    continue;
                };
                let (lead, value) = reduced.iter().next().expect("a nonzero row");
                let inverse: K::Elem = field.invert(value)?;
                let monic: BTreeMap<usize, K::Elem> = reduced
                    .iter()
                    .map(|(u, value)| (*u, field.mul(value, &inverse)))
                    .collect();
                pivots.insert(*lead, monic);
                if pivots.len() == unknowns {
                    return Ok(None);
                }
            }
        }
        let rows: Vec<BTreeMap<usize, K::Elem>> = pivots.into_values().collect();
        let echelon: Matrix<K::Elem> = field
            .try_sparse_echelon(&rows)?
            .into_iter()
            .map(|row| {
                (0..unknowns)
                    .map(|u| row.get(&u).cloned().unwrap_or_else(|| field.zero()))
                    .collect()
            })
            .collect();
        let kernel: Matrix<K::Elem> = field.nullspace(&echelon, unknowns)?;
        let solution: &Vec<K::Elem> = kernel.first().expect("fewer equations than unknowns");
        let mut numerators: Vec<Poly<K>> = Vec::new();
        let mut start: usize = 0;
        for size in sizes {
            numerators.push(high(&solution[start..start + size], field));
            start += size;
        }
        Ok(Some((numerators, k as usize)))
    }
}

// ---------------------------------------------------------------------
// The rational structure of the residues

/// Vectors over the rationals with the same linear relations over the
/// rationals as the elements `values` of `K`: their coordinates over `C`, each
/// over a common denominator, coefficient by coefficient in the parameters
/// (`_rational_vectors`).
fn rational_vectors(values: &[KElement], field: &ResidueField) -> PolyResult<Vec<Vec<Rat>>> {
    let c = &field.c;
    let ring = &c.ring;
    let coordinates: Vec<Vec<Constant>> = values.iter().map(|v| low(v, field.degree, c)).collect();
    // the numerators of the coordinates of each value
    let mut numerators: Vec<Vec<PolyElement<RationalField>>> = vec![Vec::new(); values.len()];
    for i in 0..field.degree {
        let mut common: PolyElement<RationalField> = ring.one();
        for v in &coordinates {
            if !v[i].numer.is_zero() {
                common = ring.lcm(&common, &v[i].denom);
            }
        }
        for (v, column) in coordinates.iter().zip(numerators.iter_mut()) {
            column.push(ring.mul(&v[i].numer, &ring.exquo(&common, &v[i].denom)?));
        }
    }
    let keys: BTreeSet<(usize, Vec<u32>)> = numerators
        .iter()
        .flat_map(|column| {
            column
                .iter()
                .enumerate()
                .flat_map(|(i, p)| p.terms.keys().map(move |m| (i, m.clone())))
        })
        .collect();
    Ok(numerators
        .iter()
        .map(|column| {
            keys.iter()
                .map(|(i, m)| column[*i].terms.get(m).cloned().unwrap_or(Rat::ZERO))
                .collect()
        })
        .collect())
}

/// The indices of a basis of the span of `vectors` over the rationals and the
/// coordinates of every vector in it (`_rational_basis`).
fn rational_basis(vectors: &[Vec<Rat>]) -> PolyResult<(Vec<usize>, Vec<Vec<Rat>>)> {
    let mut chosen: Vec<usize> = Vec::new();
    for (i, vector) in vectors.iter().enumerate() {
        let mut trial: Vec<Vec<Rat>> = chosen.iter().map(|j| vectors[*j].clone()).collect();
        trial.push(vector.clone());
        if rank(&trial) > chosen.len() {
            chosen.push(i);
        }
    }
    let r: usize = chosen.len();
    let mut coordinates: Vec<Vec<Rat>> = Vec::new();
    for vector in vectors {
        let mut rows: Vec<BTreeMap<usize, Rat>> = Vec::new();
        for (k, value) in vector.iter().enumerate() {
            let mut row: BTreeMap<usize, Rat> = chosen
                .iter()
                .enumerate()
                .filter(|(_, i)| !vectors[**i][k].is_zero())
                .map(|(j, i)| (j, vectors[*i][k].clone()))
                .collect();
            if !value.is_zero() {
                row.insert(r, value.clone());
            }
            if !row.is_empty() {
                rows.push(row);
            }
        }
        let mut solution: Vec<Rat> = vec![Rat::ZERO; r];
        for row in QQ.sparse_echelon(&rows) {
            let pivot: usize = *row.keys().next().expect("a nonzero row");
            if pivot == r {
                return Err(value_error("a residue outside the span of the basis".to_string()));
            }
            solution[pivot] = row.get(&r).cloned().unwrap_or(Rat::ZERO);
        }
        coordinates.push(solution);
    }
    Ok((chosen, coordinates))
}

// ---------------------------------------------------------------------
// The result

/// `c log u` with `c` in `K` and `u = sum_i N_i w_i/D^k`, `u` the element of
/// the function field over `K` (`LogarithmicTerm`).
#[derive(Debug, Clone)]
pub struct LogarithmicTerm {
    pub coefficient: KElement,
    pub u: Element<ExtensionField>,
}

/// The verdict of the logarithmic part: `nonelementary` `Some(false)` with the
/// logarithms when they account for the whole integrand, `Some(true)` when the
/// integral is proved not elementary for generic parameters (the reason:
/// [`Reason::NotTorsion`], [`Reason::FirstKind`]), `None` when undecided (the
/// reason says why) (`LogarithmicPart`).
#[derive(Debug, Clone)]
pub struct LogarithmicPart {
    pub nonelementary: Option<bool>,
    pub reason: Reason,
    pub field: Option<Rc<ResidueField>>,
    pub terms: Vec<LogarithmicTerm>,
}

impl LogarithmicPart {
    fn undecided(reason: Reason) -> LogarithmicPart {
        LogarithmicPart {
            nonelementary: None,
            reason,
            field: None,
            terms: Vec::new(),
        }
    }

    fn proved(reason: Reason, field: Option<Rc<ResidueField>>) -> LogarithmicPart {
        LogarithmicPart {
            nonelementary: Some(true),
            reason,
            field,
            terms: Vec::new(),
        }
    }
}

/// An element of the function field over `C` in the one over `K`
/// (`_lifted_element`).
fn lifted_element(e: &CElement, c: &ConstantField) -> Element<ExtensionField> {
    Element {
        coefficients: e
            .coefficients
            .iter()
            .map(|q| FracElement {
                numer: lift(&q.numer, c),
                denom: lift(&q.denom, c),
            })
            .collect(),
    }
}

/// The discriminant `det(Tr(w_i w_j))` of the integral basis, a polynomial
/// whose roots are the branch points (`_basis_discriminant`).
fn basis_discriminant<F: Domain>(e: &FunctionField<F>, basis: &[Element<F>]) -> PolyResult<Poly<F>> {
    let d: FracElement<F::Elem> = e.discriminant(basis)?;
    if dup_degree(&d.denom) > 0 {
        return Err(value_error("a basis which is not integral".to_string()));
    }
    Ok(d.numer)
}

/// `sum_i a_i w_i` for polynomials `a_i`.
fn combined<F: Domain>(e: &FunctionField<F>, a: &[Poly<F>], basis: &[Element<F>]) -> Element<F> {
    let mut element: Element<F> = e.zero();
    for (p, w) in a.iter().zip(basis) {
        if !p.is_empty() {
            element = e.add(&element, &e.scaled(w, &e.kx.from_ring(p)));
        }
    }
    element
}

/// Whether `sum_i A_i w_i` vanishes at every place above the roots of `d`
/// (squarefree): its `n`-th power is in `D O` (`_vanishes_at_all_places`).
fn vanishes_at_all_places(e: &CField, basis: &[CElement], a: &[CPoly], d: &CPoly) -> PolyResult<bool> {
    let power: CElement = e.power(&combined(e, a, basis), e.n as u64);
    for c in e.coordinates(&power, basis)? {
        if c.numer.is_empty() {
            continue;
        }
        if dup_degree(&c.denom) > 0 || !e.r.rem(&c.numer, d)?.is_empty() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The coordinates of `alpha = A/D' mod D_0` in the basis (`_alpha`).
fn alpha_of(e: &CField, a: &[CPoly], d: &CPoly, d_0: &CPoly) -> PolyResult<Vec<CPoly>> {
    let r = &e.r;
    let inverse: CPoly = dup_invert(&r.rem(&r.diff(d), d_0)?, d_0, &e.k)?;
    a.iter().map(|p| r.rem(&r.mul(p, &inverse), d_0)).collect()
}

/// The squarefree part of the characteristic polynomial of the multiplication
/// by `alpha` on `B`: the residues are its roots (`_residue_polynomial`).
fn residue_polynomial(setup: &Setup<ConstantField>) -> PolyResult<CPoly> {
    let c = &setup.f;
    let n: usize = setup.unit.len();
    let b: ResidueAlgebra<ConstantField> = ResidueAlgebra::new(c, setup.d.clone(), &setup.table, &setup.unit)?;
    let mut rows: Matrix<Constant> = Vec::new();
    for i in 0..n {
        for j in 0..b.size {
            let mut element: Vec<CPoly> = vec![Vec::new(); n];
            element[i] = unit_polynomial(j, c);
            rows.push(b.flatten(&b.mul(&setup.alpha, &element)?));
        }
    }
    Ok(dup_sqf_part(&charpoly(&rows, c)?, c))
}

/// The divisor of an element of the basis of the span of the residues: the
/// element, the common denominator and the integer coefficients.
type ResidueDivisor = (KElement, i64, Vec<i64>);

/// The divisors of a basis over the rationals of the span of the `residues`,
/// `nonzero` the indices of those which are not zero.
fn divisors_of_residues(
    residues: &[KElement],
    nonzero: &[usize],
    field: &ResidueField,
) -> PolyResult<Vec<ResidueDivisor>> {
    let values: Vec<KElement> = nonzero.iter().map(|i| residues[*i].clone()).collect();
    let (chosen, coordinates) = rational_basis(&rational_vectors(&values, field)?)?;
    let machine = |n: &Int| i64::try_from(n).map_err(|_| value_error("a large divisor".to_string()));
    let mut divisors: Vec<ResidueDivisor> = Vec::new();
    for (j, index) in chosen.iter().enumerate() {
        let m: Int = coordinates
            .iter()
            .fold(Int::ONE, |m, row| lcm(&m, &Int::from(row[j].denominator().clone())));
        let m_rat: Rat = Rat::from(m.clone());
        let mut c: Vec<i64> = vec![0; residues.len()];
        for (position, i) in nonzero.iter().enumerate() {
            c[*i] = machine((&coordinates[position][j] * &m_rat).numerator())?;
        }
        divisors.push((values[*index].clone(), machine(&m)?, c));
    }
    Ok(divisors)
}

/// The logarithmic part of `int h dz`, `h = sum_i A_i w_i/D` the reduced
/// integrand on the curve `e` over the field of the parameters (`basis`
/// integral and normal at infinity with the pole `orders`, `h z^2` integral at
/// infinity, `d` monic squarefree; `curve_x` the curve in the original
/// variable, for the reduction modulo primes); see the module documentation
/// (`logarithmic_part`).
pub fn logarithmic_part(
    e: &CField,
    basis: &[CElement],
    orders: &[i64],
    a: &[CPoly],
    d: &CPoly,
    h: &CElement,
    curve_x: &[CPoly],
) -> PolyResult<LogarithmicPart> {
    let c: &ConstantField = &e.k;
    let r = &e.r;
    let Some(genus) = genus_of_orders(orders) else {
        return Ok(LogarithmicPart::undecided(Reason::Constants));
    };
    // the places above the roots of the discriminant of the integral basis
    // are those which ramify
    let bad: CPoly = r.gcd(d, &basis_discriminant(e, basis)?);
    if dup_degree(&bad) > 0 && !vanishes_at_all_places(e, basis, a, &bad)? {
        // a residue at a ramified place
        return Ok(LogarithmicPart::undecided(Reason::RamifiedPoles));
    }
    let d_0: CPoly = r.exquo(d, &bad)?;
    if dup_degree(&d_0) < 1 {
        return Ok(LogarithmicPart::proved(Reason::FirstKind, None));
    }
    let alpha: Vec<CPoly> = alpha_of(e, a, d, &d_0)?;
    let setup: Rc<Setup<ConstantField>> = Rc::new(setup_on(e, basis, orders, d_0, alpha)?);
    let (field, residues) = match residue_polynomial(&setup).and_then(|polynomial| splitting_field(&polynomial, c)) {
        Err(PolyError::Value(_)) => return Ok(LogarithmicPart::undecided(Reason::FieldOfTheResidues)),
        other => other?,
    };
    let k: &ExtensionField = &field.k;
    let nonzero: Vec<usize> = (0..residues.len()).filter(|i| !residues[*i].is_empty()).collect();
    if nonzero.is_empty() {
        return Ok(LogarithmicPart::proved(Reason::FirstKind, Some(field)));
    }
    let divisors: Vec<ResidueDivisor> = divisors_of_residues(&residues, &nonzero, &field)?;
    let special: Option<Special> = if genus > 0 {
        good_specialisation(e, basis, &setup, &field, &residues, curve_x, genus)?
    } else {
        None
    };
    let generic: Divisors<ConstantField, ExtensionField> = Divisors::new(Rc::clone(&setup), k.clone(), lift, residues);
    let curve_k: Vec<KPoly> = e.curve.iter().map(|p| lift(p, c)).collect();
    let e_k: FunctionField<ExtensionField> = FunctionField::new(&curve_k, &e.x, &e.y, k.clone())?;
    let kz = &e_k.kx;
    // the multiples n tried: 1 on a curve of genus zero (every divisor of
    // degree zero is principal there); otherwise those not excluded at a good
    // specialisation (see Special); the first of every divisor before the
    // linear algebra over K, the slow part
    let mut firsts: Vec<i64> = Vec::new();
    for (_, _, coefficients) in &divisors {
        let first: Option<i64> = match &special {
            None => Some(1),
            Some(special) => special.candidate(coefficients, 0)?,
        };
        let Some(first) = first else {
            if special.as_ref().is_some_and(|special| special.bound.is_some()) {
                // no multiple of delta(a_0) dividing the bound on the torsion
                // is principal: delta(a_0) is not torsion, nor is delta
                return Ok(LogarithmicPart::proved(Reason::NotTorsion, Some(field)));
            }
            return Ok(LogarithmicPart::undecided(Reason::Torsion));
        };
        firsts.push(first);
    }
    let mut terms: Vec<LogarithmicTerm> = Vec::new();
    for ((beta, m, coefficients), first) in divisors.iter().zip(firsts) {
        let mut found: Option<(Principal<ExtensionField>, i64)> = None;
        let mut order: Option<i64> = Some(first);
        while let Some(n) = order {
            if let Some(function) = generic.principal_multiple(coefficients, n)? {
                found = Some((function, n));
                break;
            }
            let Some(special) = &special else {
                if genus == 0 {
                    return Err(value_error(
                        "a divisor of degree zero not principal on a curve of genus zero".to_string(),
                    ));
                }
                return Ok(LogarithmicPart::undecided(Reason::Torsion));
            };
            if special.principal(coefficients, n)? {
                // n delta(a_0) principal: were delta torsion, its order would
                // be that of delta(a_0) (the reduction is injective on the
                // torsion), a divisor of n, and n delta principal
                return Ok(LogarithmicPart::proved(Reason::NotTorsion, Some(field)));
            }
            order = special.candidate(coefficients, n)?;
        }
        let Some(((numerators, power), n)) = found else {
            if special.as_ref().is_some_and(|special| special.bound.is_some()) {
                // no multiple of delta(a_0) dividing the bound is principal
                return Ok(LogarithmicPart::proved(Reason::NotTorsion, Some(field)));
            }
            return Ok(LogarithmicPart::undecided(Reason::Torsion));
        };
        let lifted: Vec<Element<ExtensionField>> = basis.iter().map(|w| lifted_element(w, c)).collect();
        let denominator: KPoly = lift(&setup.d_power(power), c);
        let u: Element<ExtensionField> = e_k.scaled(
            &combined(&e_k, &numerators, &lifted),
            &kz.invert(&kz.from_ring(&denominator))?,
        );
        let scale: Rat = Rat::ONE / Rat::from(Int::from(n) * Int::from(*m));
        terms.push(LogarithmicTerm {
            coefficient: k.mul(beta, &field.constant(&rational_constant(&scale, c))),
            u,
        });
    }
    // the exact check: h - sum c u'/u
    let mut rest: Element<ExtensionField> = lifted_element(h, c);
    for term in &terms {
        let ratio: Element<ExtensionField> = e_k.mul(&e_k.derivative(&term.u)?, &e_k.invert(&term.u)?);
        let scale = kz.from_ring(std::slice::from_ref(&term.coefficient));
        rest = e_k.sub(&rest, &e_k.scaled(&ratio, &scale));
    }
    let elementary: bool = e_k.is_zero(&rest);
    Ok(LogarithmicPart {
        nonelementary: Some(!elementary),
        reason: if elementary {
            Reason::Elementary
        } else {
            Reason::FirstKind
        },
        field: Some(field),
        terms,
    })
}

// ---------------------------------------------------------------------
// The torsion at a specialisation of the parameters

/// The polynomial over the rationals of the values of the coefficients at
/// `point`, `None` when one has a pole there (`_specialised_poly`).
fn specialised_poly(p: &[Constant], point: &[Rat]) -> Option<Vec<Rat>> {
    let values: Option<Vec<Rat>> = p.iter().map(|c| specialised(c, point)).collect();
    values.map(|values| dup_strip(&values, &QQ))
}

fn specialised_polys(polys: &[CPoly], point: &[Rat]) -> Option<Vec<Vec<Rat>>> {
    polys.iter().map(|p| specialised_poly(p, point)).collect()
}

/// The total degree of the plane curve (`_total_degree`).
fn total_degree<T>(curve: &[Vec<T>]) -> usize {
    let n: usize = curve.len().saturating_sub(1);
    curve
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_empty())
        .map(|(i, c)| degree(c) + n - i)
        .max()
        .unwrap_or(0)
}

/// The primes tried for the reduction of a specialisation (each must have a
/// root of the minimal polynomial of the number field) (`_PRIMES_FROM`,
/// `_PRIMES_TRIED`).
const PRIMES_FROM: u64 = 1 << 30;
const PRIMES_TRIED: usize = 40;

/// A good specialisation `a_0` of the parameters (see the module
/// documentation): the classes of places over the number field `K_0 =
/// QQ[t]/(phi)` of a place of `K` above `a_0`, the bound on the torsion of the
/// Jacobian over `K_0` (`None` without one), and the reduction of the whole
/// linear algebra modulo a prime `p` at a root of `phi` modulo `p` (`None`
/// without one). The reduction of a matrix has a rank at most that of the
/// matrix: a multiple without a principal function modulo `p` has none over
/// `K_0` (`_Special`).
struct Special {
    bound: Option<Int>,
    modular: Option<Divisors<FiniteField, FiniteField>>,
    exact: Divisors<RationalField, QuotientField<RationalField>>,
}

impl Special {
    /// The multiples `n` tried: the divisors of the bound, or all `n` up to
    /// [`TORSION_BOUND`] without one (`multiples`).
    fn multiples(&self) -> PolyResult<Vec<i64>> {
        let Some(bound) = &self.bound else {
            return Ok((1..=TORSION_BOUND).collect());
        };
        let mut found: Vec<i64> = Vec::new();
        for d in divisors_of(bound)? {
            found.push(i64::try_from(&d).map_err(|_| value_error("a large multiple of a divisor".to_string()))?);
        }
        found.sort_unstable();
        Ok(found)
    }

    /// The first multiple `n > after` of the divisor `delta(a_0) = sum_rho
    /// c_rho [rho(a_0)]` which may be principal (not excluded modulo `p`),
    /// `None` when none is (`candidate`).
    fn candidate(&self, coefficients: &[i64], after: i64) -> PolyResult<Option<i64>> {
        for n in self.multiples()? {
            if n <= after {
                continue;
            }
            let possible: bool = match &self.modular {
                None => true,
                Some(modular) => modular.principal_multiple(coefficients, n)?.is_some(),
            };
            if possible {
                return Ok(Some(n));
            }
        }
        Ok(None)
    }

    /// Whether `n delta(a_0)` is principal (over `K_0`) (`principal`).
    fn principal(&self, coefficients: &[i64], n: i64) -> PolyResult<bool> {
        Ok(self.exact.principal_multiple(coefficients, n)?.is_some())
    }
}

/// The first good specialisation of the parameters among the points of
/// [`points`], `None` when none is (`_good_specialisation`).
fn good_specialisation(
    e: &CField,
    basis: &[CElement],
    setup: &Setup<ConstantField>,
    field: &ResidueField,
    residues: &[KElement],
    curve_x: &[CPoly],
    genus: i64,
) -> PolyResult<Option<Special>> {
    // alpha as a function on the curve (integral), to be specialised and
    // written in the integral basis at the point
    let family = Family {
        e,
        setup,
        alpha: combined(e, &setup.alpha, basis),
        field,
        residues,
        curve_x,
        genus,
        generic_degree: total_degree(&e.curve),
    };
    for point in points(field.c.ring.names.len()) {
        match family.specialisation(&point) {
            Ok(Some(special)) => return Ok(Some(special)),
            Ok(None) | Err(PolyError::Value(_) | PolyError::ZeroDivision(_) | PolyError::Arithmetic(_)) => {}
            Err(other) => return Err(other),
        }
    }
    Ok(None)
}

/// The family of curves over the parameters, with what is specialised.
struct Family<'a> {
    e: &'a CField,
    setup: &'a Setup<ConstantField>,
    alpha: CElement,
    field: &'a ResidueField,
    residues: &'a [KElement],
    curve_x: &'a [CPoly],
    genus: i64,
    generic_degree: usize,
}

impl Family<'_> {
    /// The data of the logarithmic part at `point` when it is a good
    /// specialisation, `None` otherwise (`_specialisation`).
    fn specialisation(&self, point: &[Rat]) -> PolyResult<Option<Special>> {
        let (e, setup) = (self.e, self.setup);
        let Some(curve_0) = specialised_polys(&e.curve, point) else {
            return Ok(None);
        };
        if curve_0[0].is_empty() || total_degree(&curve_0) != self.generic_degree {
            return Ok(None);
        }
        let (Some(d_0), Some(minpoly_0)) = (
            specialised_poly(&setup.d, point),
            specialised_poly(&self.field.minpoly, point),
        ) else {
            return Ok(None);
        };
        if d_0.len() != setup.d.len() || !is_squarefree(&d_0, &QQ) || !is_squarefree(&minpoly_0, &QQ) {
            return Ok(None);
        }
        let e_0: FunctionField<RationalField> = FunctionField::new(&curve_0, &e.x, &e.y, QQ)?;
        if e_0.unit.is_empty() || e_0.unit.len() != e.unit.len() {
            return Ok(None);
        }
        let basis_0: Vec<Element<RationalField>> = e_0.normal_basis()?;
        let orders_0: Vec<i64> = e_0.pole_orders_at_infinity(&basis_0)?;
        // the same genus, and the curve still absolutely irreducible (its
        // functions without poles the constants)
        if genus_of_orders(&orders_0) != Some(self.genus) {
            return Ok(None);
        }
        let r_0 = &e_0.r;
        // the places above the roots of D stay unramified
        if dup_degree(&r_0.gcd(&d_0, &basis_discriminant(&e_0, &basis_0)?)) > 0 {
            return Ok(None);
        }
        let mut coefficients_0: Vec<FracElement<Rat>> = Vec::new();
        for q in &self.alpha.coefficients {
            if q.numer.is_empty() {
                coefficients_0.push(e_0.kx.zero());
                continue;
            }
            let (Some(numerator), Some(denominator)) =
                (specialised_poly(&q.numer, point), specialised_poly(&q.denom, point))
            else {
                return Ok(None);
            };
            if denominator.is_empty() {
                return Ok(None);
            }
            coefficients_0.push(e_0.kx.new_element(numerator, denominator)?);
        }
        let mut alpha_0: Vec<Vec<Rat>> = Vec::new();
        let alpha_function: Element<RationalField> = Element {
            coefficients: coefficients_0,
        };
        for c in e_0.coordinates(&alpha_function, &basis_0)? {
            if c.numer.is_empty() {
                alpha_0.push(Vec::new());
                continue;
            }
            if dup_degree(&r_0.gcd(&c.denom, &d_0)) > 0 {
                return Ok(None);
            }
            let inverse: Vec<Rat> = if dup_degree(&c.denom) > 0 {
                dup_invert(&r_0.rem(&c.denom, &d_0)?, &d_0, &QQ)?
            } else {
                vec![QQ.invert(&c.denom[0])?]
            };
            alpha_0.push(r_0.rem(&r_0.mul(&c.numer, &inverse), &d_0)?);
        }
        // a place of K above the point: an irreducible factor of the minimal
        // polynomial there
        let (_, factors) = QQ.factor_dense(&minpoly_0)?;
        let Some((smallest, _)) = factors.iter().min_by_key(|(factor, _)| factor.len()) else {
            return Ok(None);
        };
        let phi: Vec<Rat> = dup_monic(smallest, &QQ)?;
        let k_0: QuotientField<RationalField> = QuotientField::new(QQ, phi.clone())?;
        let mut residues_0: Vec<Vec<Rat>> = Vec::new();
        for rho in self.residues {
            let Some(values) = specialised_poly(rho, point) else {
                return Ok(None);
            };
            let reduced: Vec<Rat> = k_0.reduce(values);
            if residues_0.contains(&reduced) {
                return Ok(None);
            }
            residues_0.push(reduced);
        }
        let Some(x_curve) = specialised_polys(self.curve_x, point) else {
            return Ok(None);
        };
        let minpoly: Option<&[Rat]> = if phi.len() > 2 { Some(&phi) } else { None };
        let bound: Option<Int> = torsion_bound(&x_curve, self.genus, minpoly)?;
        let setup_0: Rc<Setup<RationalField>> = Rc::new(setup_on(&e_0, &basis_0, &orders_0, d_0, alpha_0)?);
        let modular: Option<Divisors<FiniteField, FiniteField>> = modular_divisors(&setup_0, &phi, &residues_0)?;
        Ok(Some(Special {
            bound,
            modular,
            exact: Divisors::new(setup_0, k_0, lift, residues_0),
        }))
    }
}

/// The rational `c` modulo the prime (`Value` when it divides its
/// denominator) (`_mod`).
fn modulo(c: &Rat, fp: &FiniteField) -> PolyResult<u64> {
    let denominator: u64 = fp.from_integer(&Int::from(c.denominator().clone()));
    if denominator == 0 {
        return Err(value_error("not integral at the prime".to_string()));
    }
    Ok(fp.mul(&fp.from_integer(c.numerator()), &fp.invert(&denominator)?))
}

fn modulo_poly(p: &[Rat], fp: &FiniteField) -> PolyResult<Vec<u64>> {
    let values: Vec<u64> = p.iter().map(|c| modulo(c, fp)).collect::<PolyResult<_>>()?;
    Ok(dup_strip(&values, fp))
}

fn modulo_polys(polys: &[Vec<Rat>], fp: &FiniteField) -> PolyResult<Vec<Vec<u64>>> {
    polys.iter().map(|p| modulo_poly(p, fp)).collect()
}

/// The polynomials over the prime field are those of the extension
/// (`_identity`).
fn same(p: &[u64], _f: &FiniteField) -> Vec<u64> {
    p.to_vec()
}

/// The reduction of the linear algebra over `K_0 = QQ[t]/(phi)` at a prime `p`
/// and a root `r` of `phi` modulo `p`: the data are integral at `p` and the
/// residues stay distinct, so that every quantity computed (the idempotents,
/// their products, the equations) is the image of the one over `K_0` under the
/// ring homomorphism `t -> r` (`None` when no prime among [`PRIMES_TRIED`]
/// does) (`_modular_divisors`).
fn modular_divisors(
    setup_0: &Setup<RationalField>,
    phi: &[Rat],
    residues_0: &[Vec<Rat>],
) -> PolyResult<Option<Divisors<FiniteField, FiniteField>>> {
    let mut p: u64 = PRIMES_FROM;
    for _ in 0..PRIMES_TRIED {
        p = u64::try_from(&nextprime(&Int::from(p))).expect("a prime of 31 bits");
        match reduction_at(setup_0, phi, residues_0, p) {
            Ok(Some(found)) => return Ok(Some(found)),
            Ok(None) | Err(PolyError::Value(_)) => {}
            Err(other) => return Err(other),
        }
    }
    Ok(None)
}

/// The reduction at the prime `p`, `None` when `phi` has no root modulo `p`
/// (the body of the loop of `_modular_divisors`).
fn reduction_at(
    setup_0: &Setup<RationalField>,
    phi: &[Rat],
    residues_0: &[Vec<Rat>],
    p: u64,
) -> PolyResult<Option<Divisors<FiniteField, FiniteField>>> {
    let fp: FiniteField = FiniteField::new(p)?;
    let (_, factors) = gf_factor_sqf(&modulo_poly(phi, &fp)?, &fp);
    let Some(linear) = factors.iter().find(|f| f.len() == 2) else {
        return Ok(None);
    };
    let r: u64 = fp.neg(&linear[1]);
    let mut residues: Vec<u64> = Vec::new();
    for rho in residues_0 {
        let mut value: u64 = 0;
        for c in rho {
            value = fp.add(&fp.mul(&value, &r), &modulo(c, &fp)?);
        }
        if residues.contains(&value) {
            return Err(value_error("residues equal modulo the prime".to_string()));
        }
        residues.push(value);
    }
    let mut table: Table<FiniteField> = Vec::new();
    for row in &setup_0.table {
        table.push(
            row.iter()
                .map(|entry| modulo_polys(entry, &fp))
                .collect::<PolyResult<_>>()?,
        );
    }
    let setup: Setup<FiniteField> = Setup::new(
        fp,
        setup_0.orders.clone(),
        modulo_poly(&setup_0.d, &fp)?,
        modulo_polys(&setup_0.alpha, &fp)?,
        table,
        modulo_polys(&setup_0.unit, &fp)?,
    );
    Ok(Some(Divisors::new(Rc::new(setup), fp, same, residues)))
}

#[cfg(test)]
mod tests {
    use super::super::curves::hermite_steps;
    use super::super::curves_parametric::{regular_integer, ParametricIntegrand, Transformed};
    use super::*;
    use crate::polys::domains::{SparseFractionField, SparsePolynomialRing};

    fn parameters(names: &[&str]) -> ConstantField {
        SparseFractionField::new(SparsePolynomialRing::sympy(
            QQ,
            names.iter().map(|n| n.to_string()).collect(),
        ))
    }

    #[test]
    fn characteristic_polynomials_and_inverses() -> PolyResult<()> {
        let q = |rows: &[&[i64]]| -> Matrix<Rat> {
            rows.iter()
                .map(|row| row.iter().map(|v| Rat::from(Int::from(*v))).collect())
                .collect()
        };
        // the companion matrix of t**3 - 2 t - 5
        let companion = q(&[&[0, 1, 0], &[0, 0, 1], &[5, 2, 0]]);
        assert_eq!(charpoly(&companion, &QQ)?, q(&[&[1, 0, -2, -5]])[0]);
        let full = q(&[&[2, 1, 0], &[0, 1, 3], &[1, 0, 1]]);
        assert_eq!(charpoly(&full, &QQ)?, q(&[&[1, -4, 5, -5]])[0]);
        let inverse = inverse_matrix(&companion, &QQ)?.expect("an invertible matrix");
        assert_eq!(row_times(&companion[2], &inverse, &QQ), q(&[&[0, 0, 1]])[0]);
        assert_eq!(inverse_matrix(&q(&[&[1, 2], &[2, 4]]), &QQ)?, None);
        Ok(())
    }

    #[test]
    fn splitting_fields_over_the_parameters() -> PolyResult<()> {
        let c: ConstantField = parameters(&["a"]);
        let a: Constant = c.gens().remove(0);
        let square: Constant = c.neg(&c.add(&c.mul(&a, &a), &c.one()));
        // t**2 - (a**2 + 1)
        let (field, roots) = splitting_field(&vec![c.one(), c.zero(), square], &c)?;
        assert_eq!((field.degree, roots.len()), (2, 2));
        let shown = field.expression(&field.root()?)?.map(|e| e.to_string());
        assert_eq!(shown, Some("sqrt(a**2 + 1)".to_string()));
        // t**3 - a: the cube roots of a, of degree six
        let cubic: CPoly = vec![c.one(), c.zero(), c.zero(), c.neg(&a)];
        let (field, roots) = splitting_field(&cubic, &c)?;
        assert_eq!((field.degree, roots.len()), (6, 3));
        let k = &field.k;
        for root in &roots {
            assert_eq!(k.pow(root, 3), field.constant(&a));
        }
        Ok(())
    }

    /// The multiples excluded modulo a prime are not principal over the
    /// number field of the specialisation, and those principal there are not
    /// excluded: `x/((x - a) (x^3 + 1)^(1/3))`, where the three points at
    /// infinity are flexes (their differences of order 3).
    #[test]
    fn modular_exclusion_agrees_with_the_number_field() -> PolyResult<()> {
        let (x, a) = (Symbol::new("x", &[]).0, Symbol::new("a", &[]).0);
        let shift: Basic = add(&[x.clone(), mul(&[int(-1), a])?])?;
        let cubic: Basic = add(&[pow(&x, &int(3))?, int(1)])?;
        let third: Basic = Basic::rational(Int::from(-1), Int::from(3))?;
        let f: Basic = mul(&[x.clone(), pow(&shift, &int(-1))?, pow(&cubic, &third)?])?;
        let integrand = ParametricIntegrand::new(&f, &x)?;
        let t = Transformed::new(&integrand, regular_integer(&integrand)?)?;
        let e: &CField = &t.field;
        let basis: Vec<CElement> = e.normal_basis()?;
        let orders: Vec<i64> = e.pole_orders_at_infinity(&basis)?;
        let (_, numerators, d) = hermite_steps(e, &basis, &t.integrand_element)?;
        let bad: CPoly = e.r.gcd(&d, &basis_discriminant(e, &basis)?);
        let d_0: CPoly = e.r.exquo(&d, &bad)?;
        let alpha: Vec<CPoly> = alpha_of(e, &numerators, &d, &d_0)?;
        let setup = setup_on(e, &basis, &orders, d_0, alpha)?;
        let (field, residues) = splitting_field(&residue_polynomial(&setup)?, &e.k)?;
        let special = good_specialisation(e, &basis, &setup, &field, &residues, &integrand.curve_coefficients, 1)?
            .expect("a good specialisation");
        assert_eq!(special.bound, Some(Int::from(9)));
        let modular = special.modular.as_ref().expect("a reduction modulo a prime");
        let mut principal_somewhere: bool = false;
        for j in 1..residues.len() {
            let mut c: Vec<i64> = vec![0; residues.len()];
            (c[0], c[j]) = (1, -1);
            for n in [1, 3] {
                let exact: bool = special.principal(&c, n)?;
                assert!(!exact || modular.principal_multiple(&c, n)?.is_some());
                principal_somewhere = principal_somewhere || exact;
            }
        }
        assert!(principal_somewhere);
        Ok(())
    }
}
