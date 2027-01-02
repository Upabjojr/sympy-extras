//! Port of `sympy_extras/matrices/linalg.py`: exact linear algebra of
//! matrices of expressions. The entries are lifted to fractions over
//! `ZZ` or over `ZZ[k_1, ..., k_n]` in their kernels (the non-rational
//! atoms), or, with `I` and real roots of positive rationals (of any index)
//! among the kernels, to the field which they generate over
//! `QQ(parameters)` (`polys::domains::multiquadratic`); the computation is
//! fraction-free in the domain (`DomainMatrix`) and the pivots are
//! certified nonzero by the structure theorem when the kernels are not
//! all symbols. When one is proved zero, by a relation between the kernels
//! which the ring does not know (`sin(t)**2 + cos(t)**2 = 1`), the pivots
//! are found again by Gaussian elimination over the field of an elementary
//! tower (`simplify::structure`), whose generators are algebraically
//! independent, so that an entry is zero there exactly when it vanishes as a
//! function; with the rows `S` and the columns `P` of these pivots, the
//! reduced row echelon form is `M[S, P]**-1 M[S, :]` and the inverse
//! `adj(M)/det(M)`, written with adjugates and determinants, which are
//! polynomial identities in the entries and hold whatever the relations
//! (sympy/sympy#32190 MS8, MS12). The entries keep the kernels of the input,
//! unsimplified by the relations, except those which the structure theorem
//! proves rational numbers. `NotImplementedError` when a pivot is neither
//! proved zero nor proved nonzero.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};

use crate::core::basic::{Basic, Head};
use crate::error::{value_error, zero_division, PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::domainmatrix::DomainMatrix;
use crate::numbers::{denom, div_mod_floor, numer, Int, Rat};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::integerring::{IntegerRing, ZZ};
use crate::polys::domains::multiquadratic::{MultiquadraticElement, MultiquadraticField};
use crate::polys::domains::sparsefractionfield::{SparseFracElement, SparseFractionField};
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;
use crate::polys::rings::PolyElement;

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn integer(n: &Int) -> Basic {
    Basic::from_rational(Rat::from(n.clone()))
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn mul_all(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}

pub(crate) fn integer_exponent(e: &Basic) -> Option<Int> {
    if e.is_pow() && e.args()[1].is_integer_value() {
        Some(numer(e.args()[1].as_rational().expect("an integer")))
    } else {
        None
    }
}

pub(crate) fn collect_kernels(e: &Basic, found: &mut Vec<Basic>) {
    if e.is_rational_class() {
        return;
    }
    if e.is_add() || e.is_mul() {
        for a in e.args() {
            collect_kernels(a, found);
        }
        return;
    }
    if integer_exponent(e).is_some() {
        collect_kernels(&e.args()[0], found);
        return;
    }
    if !found.contains(e) {
        found.push(e.clone());
    }
}

/// The lifting of expressions to a domain (`_Lift`).
pub(crate) trait Lift {
    type K: Domain + Clone;
    fn domain(&self) -> &Self::K;
    fn exact(&self) -> bool;
    fn atom(&self, e: &Basic) -> PolyResult<<Self::K as Domain>::Elem>;
    fn expr(&self, a: &<Self::K as Domain>::Elem) -> R;
    /// `expr` with sums and products which are not evaluated (for the error
    /// messages).
    fn expr_unevaluated(&self, a: &<Self::K as Domain>::Elem) -> R {
        self.expr(a)
    }
    fn cancel(
        &self,
        n: &<Self::K as Domain>::Elem,
        d: &<Self::K as Domain>::Elem,
    ) -> PolyResult<(<Self::K as Domain>::Elem, <Self::K as Domain>::Elem)>;

    /// `e` as a fraction `(n, d)` over the domain (`fraction`).
    #[allow(clippy::type_complexity)]
    fn fraction(&self, e: &Basic) -> PolyResult<(<Self::K as Domain>::Elem, <Self::K as Domain>::Elem)>
    where
        Self: Sized,
    {
        fraction_default(self, e)
    }

    /// `n/d` as an expression in lowest terms (`ratio`).
    fn ratio(&self, n: &<Self::K as Domain>::Elem, d: &<Self::K as Domain>::Elem) -> R {
        let (p, q) = self.cancel(n, d)?;
        if self.domain().is_one(&q) {
            return self.expr(&p);
        }
        crate::core::mul::div(&self.expr(&p)?, &self.expr(&q)?)
    }
}

/// The default `fraction` of a lift, recursing through `lift.fraction`
/// (an override, as `_QuotientLift.fraction`, sees the subterms).
#[allow(clippy::type_complexity)]
pub(crate) fn fraction_default<L: Lift>(
    lift: &L,
    e: &Basic,
) -> PolyResult<(<L::K as Domain>::Elem, <L::K as Domain>::Elem)> {
    let k: &L::K = lift.domain();
    if let Some(r) = e.as_rational() {
        return Ok((k.from_integer(&numer(r)), k.from_integer(&denom(r))));
    }
    if e.is_add() {
        let (mut n, mut d) = (k.zero(), k.one());
        for a in e.args() {
            let (p, q) = lift.fraction(a)?;
            if q == d {
                n = k.add(&n, &p);
            } else if k.is_one(&q) {
                n = k.add(&n, &k.mul(&p, &d));
            } else if k.is_one(&d) {
                n = k.add(&k.mul(&n, &q), &p);
                d = q;
            } else {
                let common = k.gcd(&d, &q);
                if k.is_one(&common) {
                    n = k.add(&k.mul(&n, &q), &k.mul(&p, &d));
                    d = k.mul(&d, &q);
                } else {
                    let cofactor = k.exquo(&q, &common)?;
                    n = k.add(&k.mul(&n, &cofactor), &k.mul(&p, &k.exquo(&d, &common)?));
                    d = k.mul(&d, &cofactor);
                }
            }
        }
        return Ok((n, d));
    }
    if e.is_mul() {
        let (mut n, mut d) = (k.one(), k.one());
        for a in e.args() {
            let (p, q) = lift.fraction(a)?;
            n = k.mul(&n, &p);
            d = k.mul(&d, &q);
        }
        return Ok((n, d));
    }
    if let Some(exponent) = integer_exponent(e) {
        let (mut p, mut q) = lift.fraction(&e.args()[0])?;
        let mut kk: Int = exponent;
        if kk < Int::from(0) {
            if k.is_zero(&p) {
                return Err(zero_division(&format!("division by zero in {}", e)));
            }
            std::mem::swap(&mut p, &mut q);
            kk = -kk;
        }
        let kk: u64 = u64::try_from(&kk).map_err(|_| value_error(format!("the exponent of {} is too large", e)))?;
        return Ok((k.pow(&p, kk), k.pow(&q, kk)));
    }
    Ok((lift.atom(e)?, k.one()))
}

pub(crate) struct IntegerLift;

impl Lift for IntegerLift {
    type K = IntegerRing;
    fn domain(&self) -> &IntegerRing {
        &ZZ
    }
    fn exact(&self) -> bool {
        true
    }
    fn atom(&self, e: &Basic) -> PolyResult<Int> {
        Err(value_error(format!("{} is not a rational number", e)))
    }
    fn expr(&self, a: &Int) -> R {
        Ok(integer(a))
    }
    fn cancel(&self, n: &Int, d: &Int) -> PolyResult<(Int, Int)> {
        let mut g: Int = ZZ.gcd(n, d);
        if *d < Int::from(0) {
            g = -g;
        }
        Ok((ZZ.exquo(n, &g)?, ZZ.exquo(d, &g)?))
    }
}

pub(crate) type ZPoly = PolyElement<IntegerRing>;

pub(crate) struct PolynomialLift {
    pub(crate) ring: SparsePolynomialRing<IntegerRing>,
    pub(crate) kernels: Vec<Basic>,
    pub(crate) index: HashMap<Basic, ZPoly>,
    pub(crate) exact: bool,
}

impl PolynomialLift {
    pub(crate) fn new(kernels: &[Basic]) -> PolynomialLift {
        let names: Vec<String> = (0..kernels.len()).map(|i| format!("_k{}", i)).collect();
        let ring: SparsePolynomialRing<IntegerRing> = SparsePolynomialRing::sympy(ZZ, names);
        let gens: Vec<ZPoly> = ring.ring.gens();
        let index: HashMap<Basic, ZPoly> = kernels.iter().cloned().zip(gens).collect();
        PolynomialLift {
            ring,
            kernels: kernels.to_vec(),
            index,
            exact: kernels.iter().all(|k| k.is_symbol()),
        }
    }
}

impl Lift for PolynomialLift {
    type K = SparsePolynomialRing<IntegerRing>;
    fn domain(&self) -> &SparsePolynomialRing<IntegerRing> {
        &self.ring
    }
    fn exact(&self) -> bool {
        self.exact
    }
    fn atom(&self, e: &Basic) -> PolyResult<ZPoly> {
        self.index
            .get(e)
            .cloned()
            .ok_or_else(|| value_error(format!("KeyError: {}", e)))
    }
    fn expr(&self, a: &ZPoly) -> R {
        let mut parts: Vec<Basic> = Vec::new();
        for (monomial, coefficient) in &a.terms {
            let mut factors: Vec<Basic> = vec![integer(coefficient)];
            for (kernel, exponent) in self.kernels.iter().zip(monomial) {
                if *exponent == 1 {
                    factors.push(kernel.clone());
                } else if *exponent != 0 {
                    factors.push(pw(kernel, &int(i64::from(*exponent)))?);
                }
            }
            parts.push(mul_all(&factors)?);
        }
        if parts.is_empty() {
            Ok(int(0))
        } else {
            add_all(&parts)
        }
    }
    fn expr_unevaluated(&self, a: &ZPoly) -> R {
        let mut parts: Vec<Basic> = Vec::new();
        for (monomial, coefficient) in &a.terms {
            let mut factors: Vec<Basic> = Vec::new();
            if *coefficient != Int::from(1) {
                factors.push(integer(coefficient));
            }
            for (kernel, exponent) in self.kernels.iter().zip(monomial) {
                if *exponent == 1 {
                    factors.push(kernel.clone());
                } else if *exponent != 0 {
                    factors.push(Basic::new(Head::Pow, vec![kernel.clone(), int(i64::from(*exponent))]));
                }
            }
            parts.push(match factors.len() {
                0 => int(1),
                1 => factors[0].clone(),
                _ => Basic::new(Head::Mul, factors),
            });
        }
        Ok(match parts.len() {
            0 => int(0),
            1 => parts[0].clone(),
            _ => Basic::new(Head::Add, parts),
        })
    }
    fn cancel(&self, n: &ZPoly, d: &ZPoly) -> PolyResult<(ZPoly, ZPoly)> {
        Ok(self.ring.cancel(n, d))
    }
}

pub(crate) fn kernels(matrices: &[&ExprMatrix]) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for m in matrices {
        for e in &m.entries {
            collect_kernels(e, &mut found);
        }
    }
    found
}

type Scaled<L> = (DomainMatrix<<L as Lift>::K>, Vec<<<L as Lift>::K as Domain>::Elem>);

fn scaled<L: Lift>(lift: &L, m: &ExprMatrix, common: bool) -> PolyResult<Scaled<L>> {
    let k: &L::K = lift.domain();
    let mut fractions: Vec<Vec<_>> = Vec::new();
    for i in 0..m.rows {
        let mut line = Vec::new();
        for e in m.row(i) {
            let (n, d) = lift.fraction(e)?;
            line.push(lift.cancel(&n, &d)?);
        }
        fractions.push(line);
    }
    let mut dens = Vec::new();
    for line in &fractions {
        let mut d = k.one();
        for (_, q) in line {
            if !k.is_one(q) {
                d = k.lcm(&d, q);
            }
        }
        dens.push(d);
    }
    if common {
        let mut total = k.one();
        for d in &dens {
            if !k.is_one(d) {
                total = k.lcm(&total, d);
            }
        }
        dens = vec![total; m.rows];
    }
    let mut rows = Vec::new();
    for (line, d) in fractions.iter().zip(dens.iter()) {
        let mut row = Vec::new();
        for (p, q) in line {
            row.push(if q == d { p.clone() } else { k.mul(p, &k.exquo(d, q)?) });
        }
        rows.push(row);
    }
    Ok((DomainMatrix::new(rows, k.clone(), Some(m.cols))?, dens))
}

/// The error for a pivot which is not proved nonzero: its form in the
/// kernels as well when it evaluates to 0 (a relation between the kernels
/// which the elimination did not know; the message said "the pivot 0")
/// (`_pivot_message`).
pub(crate) fn pivot_message(pivot: &Basic, value: &Basic) -> String {
    if *value == int(0) {
        return format!(
            "the pivot {} of the elimination is zero by a relation between the kernels of the entries: \
             simplify the entries of the matrix first",
            pivot
        );
    }
    format!(
        "the pivot {} is not proved nonzero: simplify the entries of the matrix first",
        value
    )
}

/// What ends an elimination over the ring of the kernels.
enum Uncertified {
    /// A pivot is proved zero by the zero test (with the message of the
    /// error): the kernels satisfy a relation which the ring does not know
    /// ([`relation_echelon`] finds the pivots then) (`_ProvedZero`).
    ProvedZero(String),
    /// Any other error.
    Other(PolyError),
}

impl From<PolyError> for Uncertified {
    fn from(error: PolyError) -> Uncertified {
        Uncertified::Other(error)
    }
}

impl Uncertified {
    /// The error as the others see it: a `_ProvedZero` is a
    /// `NotImplementedError`.
    fn into_error(self) -> PolyError {
        match self {
            Uncertified::ProvedZero(message) => PolyError::NotImplemented(message),
            Uncertified::Other(error) => error,
        }
    }
}

type Certified<T> = Result<T, Uncertified>;

/// The pivots of an elimination are nonzero quantities, or
/// `NotImplementedError` ([`Uncertified::ProvedZero`] for a pivot proved
/// zero) (`_certify`).
fn certify<L: Lift>(lift: &L, pivots: &[<L::K as Domain>::Elem]) -> Certified<()> {
    if lift.exact() {
        return Ok(());
    }
    for value in pivots {
        let e: Basic = lift.expr(value)?;
        if e.is_rational_class() && e != int(0) {
            continue;
        }
        match crate::simplify::structure::is_zero(&e, &[])? {
            Some(false) => {}
            verdict => {
                let message: String = pivot_message(&lift.expr_unevaluated(value)?, &e);
                return Err(if verdict == Some(true) {
                    Uncertified::ProvedZero(message)
                } else {
                    Uncertified::Other(PolyError::NotImplemented(message))
                });
            }
        }
    }
    Ok(())
}

/// The pivots of a row echelon form of a matrix: pivot `k` is in column
/// `columns[k]` and comes from row `rows[k]` of the matrix (so that the
/// submatrix of these rows and columns is invertible) (`_Echelon`).
struct Echelon {
    rows: Vec<usize>,
    columns: Vec<usize>,
}

/// The pivots of `M` found by Gaussian elimination over the field of an
/// elementary tower (`simplify::structure`), whose generators are proved
/// algebraically independent: there an entry is zero exactly when it
/// vanishes as a function, so that the relations between the kernels
/// (`sin(x)**2 + cos(x)**2 = 1`) are taken into account. `None` when an entry
/// is not elementary, when a candidate pivot is neither proved zero nor
/// proved nonzero, or after the time limit of the settings
/// (`_relation_echelon`).
fn relation_echelon(m: &ExprMatrix) -> PolyResult<Option<Echelon>> {
    use crate::simplify::structure::{Element, Tower};
    let eliminate = || -> PolyResult<Option<Echelon>> {
        let mut tower: Tower = Tower::new(&[]);
        let mut rows: Vec<Vec<Element>> = Vec::new();
        for i in 0..m.rows {
            rows.push(m.row(i).iter().map(|e| tower.element(e)).collect::<PolyResult<_>>()?);
        }
        let mut order: Vec<usize> = (0..m.rows).collect();
        let mut columns: Vec<usize> = Vec::new();
        let mut r: usize = 0;
        for column in 0..m.cols {
            if r == m.rows {
                break;
            }
            let mut chosen: Option<usize> = None;
            for (i, row) in rows.iter().enumerate().skip(r) {
                if tower.vanishes(&row[column])? {
                    continue;
                }
                if !tower.certifies(&row[column])? {
                    return Ok(None);
                }
                chosen = Some(i);
                break;
            }
            let Some(chosen) = chosen else {
                continue;
            };
            rows.swap(r, chosen);
            order.swap(r, chosen);
            let pivot_row: Vec<Element> = rows[r].clone();
            for row in rows.iter_mut().skip(r + 1) {
                if tower.vanishes(&row[column])? {
                    continue;
                }
                let factor: Element = tower.div(&row[column], &pivot_row[column])?;
                let mut reduced: Vec<Element> = Vec::new();
                for (a, b) in row.iter().zip(&pivot_row) {
                    reduced.push(tower.sub(a, &tower.mul(&factor, b)?)?);
                }
                *row = reduced;
            }
            columns.push(column);
            r += 1;
        }
        order.truncate(r);
        Ok(Some(Echelon { rows: order, columns }))
    };
    Ok(crate::timeout::attempt_within(crate::settings::settings().timeout, eliminate)?.flatten())
}

/// `e`, or its value when the structure theorem proves it a rational number
/// (`2/(4 - 3*sin(x)**2 - 3*cos(x)**2)` is 2) (`_settled`).
fn settled(e: &Basic) -> R {
    if e.is_rational_class() {
        return Ok(e.clone());
    }
    let value: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::simplify::structure::canonical_form(e, &[])
    })?;
    Ok(value.filter(|v| v.is_rational_class()).unwrap_or_else(|| e.clone()))
}

/// The pivots of [`relation_echelon`] after the failure `error`, which is
/// returned when they are not found or when it is no pivot proved zero
/// (`_echelon_or_raise`).
fn echelon_or_error(m: &ExprMatrix, error: Uncertified) -> PolyResult<Echelon> {
    if let Uncertified::Other(error) = error {
        return Err(error);
    }
    match relation_echelon(m)? {
        Some(echelon) => Ok(echelon),
        None => Err(error.into_error()),
    }
}

/// The nonzero rows of the reduced row echelon form of `M`, whose pivots are
/// `echelon`: `B**-1 * M[S, :]` for the rows `S` and the columns `P` of the
/// pivots and `B = M[S, P]`, written with the adjugate and the determinant of
/// `B`, which are polynomial identities in the entries and hold whatever the
/// relations between their kernels. The entries which the form makes 0
/// (before and above the pivots) are written `0`, the others in lowest terms
/// ([`normal`]) (`_reduced_rows`).
fn reduced_rows(m: &ExprMatrix, echelon: &Echelon) -> PolyResult<Vec<Vec<Basic>>> {
    let r: usize = echelon.columns.len();
    if r == 0 {
        return Ok(Vec::new());
    }
    let mut chosen: Vec<Basic> = Vec::new();
    let mut selected: Vec<Basic> = Vec::new();
    for i in &echelon.rows {
        chosen.extend(echelon.columns.iter().map(|j| m.at(*i, *j).clone()));
        selected.extend_from_slice(m.row(*i));
    }
    let b: ExprMatrix = ExprMatrix::new(r, r, chosen)?;
    let selected: ExprMatrix = ExprMatrix::new(r, m.cols, selected)?;
    let determinant: Basic = det(&b)?;
    let product: ExprMatrix = adjugate(&b)?.matmul(&selected)?;
    let mut reduced: Vec<Vec<Basic>> = Vec::new();
    for (k, pivot) in echelon.columns.iter().enumerate() {
        let mut line: Vec<Basic> = Vec::new();
        for j in 0..m.cols {
            line.push(if echelon.columns.contains(&j) {
                int(i64::from(j == *pivot))
            } else if j < *pivot {
                int(0)
            } else {
                settled(&normal(&crate::core::mul::div(product.at(k, j), &determinant)?)?)?
            });
        }
        reduced.push(line);
    }
    Ok(reduced)
}

/// (`_nullspace_of_reduced`)
fn nullspace_of_reduced(reduced: &[Vec<Basic>], pivots: &[usize], ncols: usize) -> PolyResult<Vec<ExprMatrix>> {
    let mut basis: Vec<ExprMatrix> = Vec::new();
    for free in 0..ncols {
        if pivots.contains(&free) {
            continue;
        }
        let mut vector: Vec<Basic> = vec![int(0); ncols];
        vector[free] = int(1);
        for (i, column) in pivots.iter().enumerate() {
            vector[*column] = crate::core::mul::neg(&reduced[i][free])?;
        }
        basis.push(ExprMatrix::column(vector));
    }
    Ok(basis)
}

pub(crate) fn square(m: &ExprMatrix) -> PolyResult<usize> {
    if m.rows != m.cols {
        return Err(value_error(format!("a {} x {} matrix is not square", m.rows, m.cols)));
    }
    Ok(m.rows)
}

fn det_with<L: Lift>(lift: &L, m: &ExprMatrix) -> R {
    let k: &L::K = lift.domain();
    let (s, dens) = scaled(lift, m, false)?;
    let mut denominator = k.one();
    for d in &dens {
        denominator = k.mul(&denominator, d);
    }
    lift.ratio(&s.det()?, &denominator)
}

fn charpoly_with<L: Lift>(lift: &L, m: &ExprMatrix) -> PolyResult<Vec<Basic>> {
    let k: &L::K = lift.domain();
    let (s, dens) = scaled(lift, m, true)?;
    let d = dens.first().cloned().unwrap_or_else(|| k.one());
    let mut coefficients: Vec<Basic> = Vec::new();
    let mut power = k.one();
    for c in s.charpoly()? {
        coefficients.push(lift.ratio(&c, &power)?);
        power = k.mul(&power, &d);
    }
    Ok(coefficients)
}

fn adjugate_with<L: Lift>(lift: &L, m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    let k: &L::K = lift.domain();
    let n: usize = m.rows;
    let (s, dens) = scaled(lift, m, true)?;
    let d = if n > 0 {
        k.pow(&dens[0], (n - 1) as u64)
    } else {
        k.one()
    };
    let mut entries: Vec<Basic> = Vec::new();
    for row in &s.adjugate()?.rows {
        for a in row {
            entries.push(lift.ratio(a, &d)?);
        }
    }
    ExprMatrix::new(n, n, entries)
}

fn inverse_with<L: Lift>(lift: &L, m: &ExprMatrix) -> Certified<ExprMatrix> {
    let k: &L::K = lift.domain();
    let n: usize = m.rows;
    let (s, dens) = scaled(lift, m, false)?;
    let (reduced, den, pivots, values) = s.hstack(&DomainMatrix::eye(n, k.clone()))?.elimination()?;
    if pivots != (0..n).collect::<Vec<usize>>() {
        return Err(Uncertified::Other(value_error("the matrix is singular".to_string())));
    }
    certify(lift, &values)?;
    let mut entries: Vec<Basic> = Vec::new();
    for row in &reduced.rows {
        for (j, a) in row[n..].iter().enumerate() {
            entries.push(lift.ratio(&k.mul(a, &dens[j]), &den)?);
        }
    }
    Ok(ExprMatrix::new(n, n, entries)?)
}

fn rref_with<L: Lift>(lift: &L, m: &ExprMatrix) -> Certified<(ExprMatrix, Vec<usize>)> {
    let (s, _) = scaled(lift, m, false)?;
    let (reduced, den, pivots, values) = s.elimination()?;
    certify(lift, &values)?;
    let mut entries: Vec<Basic> = Vec::new();
    for row in &reduced.rows {
        for a in row {
            entries.push(lift.ratio(a, &den)?);
        }
    }
    Ok((ExprMatrix::new(m.rows, m.cols, entries)?, pivots))
}

fn rank_with<L: Lift>(lift: &L, m: &ExprMatrix) -> Certified<usize> {
    let (s, _) = scaled(lift, m, false)?;
    let (_, _, pivots, values) = s.elimination()?;
    certify(lift, &values)?;
    Ok(pivots.len())
}

fn nullspace_vectors<L: Lift>(
    lift: &L,
    reduced: &DomainMatrix<L::K>,
    den: &<L::K as Domain>::Elem,
    pivots: &[usize],
    ncols: usize,
) -> PolyResult<Vec<ExprMatrix>> {
    let mut basis: Vec<ExprMatrix> = Vec::new();
    for free in 0..ncols {
        if pivots.contains(&free) {
            continue;
        }
        let mut vector: Vec<Basic> = vec![int(0); ncols];
        vector[free] = int(1);
        for (i, column) in pivots.iter().enumerate() {
            vector[*column] = lift.ratio(&lift.domain().neg(&reduced.rows[i][free]), den)?;
        }
        basis.push(ExprMatrix::column(vector));
    }
    Ok(basis)
}

fn nullspace_with<L: Lift>(lift: &L, m: &ExprMatrix) -> Certified<Vec<ExprMatrix>> {
    let (s, _) = scaled(lift, m, false)?;
    let (reduced, den, pivots, values) = s.elimination()?;
    certify(lift, &values)?;
    Ok(nullspace_vectors(lift, &reduced, &den, &pivots, m.cols)?)
}

/// A particular solution and a basis of the solutions of the homogeneous
/// system (`LinearSolution`).
#[derive(Debug, Clone, PartialEq)]
pub struct LinearSolution {
    pub particular: ExprMatrix,
    pub nullspace: Vec<ExprMatrix>,
}

impl LinearSolution {
    pub fn is_unique(&self) -> bool {
        self.nullspace.is_empty()
    }

    pub fn repr(&self) -> String {
        let vectors: Vec<String> = self.nullspace.iter().map(|v| v.repr()).collect();
        format!("LinearSolution({}, [{}])", self.particular.repr(), vectors.join(", "))
    }
}

/// The augmented matrix `[A | B]`.
pub(crate) fn augmented(a: &ExprMatrix, b: &ExprMatrix) -> PolyResult<ExprMatrix> {
    let mut result: ExprMatrix = a.clone();
    for j in 0..b.cols {
        let column: Vec<Basic> = (0..b.rows).map(|i| b.at(i, j).clone()).collect();
        result = result.col_insert(result.cols, &ExprMatrix::column(column))?;
    }
    Ok(result)
}

fn linear_solve_with<L: Lift>(lift: &L, a: &ExprMatrix, b: &ExprMatrix) -> Certified<Option<LinearSolution>> {
    let (s, _) = scaled(lift, &augmented(a, b)?, false)?;
    let (reduced, den, pivots, values) = s.elimination()?;
    certify(lift, &values)?;
    if pivots.iter().any(|c| *c >= a.cols) {
        return Ok(None);
    }
    let mut solution: Vec<Vec<Basic>> = vec![vec![int(0); b.cols]; a.cols];
    for (i, column) in pivots.iter().enumerate() {
        solution[*column] = reduced.rows[i][a.cols..]
            .iter()
            .map(|x| lift.ratio(x, &den))
            .collect::<PolyResult<_>>()?;
    }
    let particular: ExprMatrix = ExprMatrix::new(a.cols, b.cols, solution.into_iter().flatten().collect())?;
    Ok(Some(LinearSolution {
        particular,
        nullspace: nullspace_vectors(lift, &reduced, &den, &pivots, a.cols)?,
    }))
}

fn radicand(e: &Basic) -> Option<Rat> {
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if let (Some(b), Some(x)) = (base.as_rational(), exponent.as_rational()) {
            if *x == Rat::from(Int::from(1)) / Rat::from(Int::from(2)) && numer(b) > Int::from(0) {
                return Some(b.clone());
            }
        }
    }
    None
}

pub(crate) fn is_radical(e: &Basic) -> bool {
    matches!(e.head(), Head::ImaginaryUnit) || radicand(e).is_some()
}

/// `(r, q)` when `e` is `r**q` for a positive rational `r` and a rational
/// `q` which is not an integer (the real positive root) (`_root`).
fn real_root(e: &Basic) -> Option<(Rat, Rat)> {
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if let (Some(b), Some(x)) = (base.as_rational(), exponent.as_rational()) {
            if numer(b) > Int::from(0) && denom(x) != Int::from(1) {
                return Some((b.clone(), x.clone()));
            }
        }
    }
    None
}

/// `_is_root`.
pub(crate) fn is_root(e: &Basic) -> bool {
    matches!(e.head(), Head::ImaginaryUnit) || real_root(e).is_some()
}

/// `r**q` as the product of the `p**e` for the primes `p`, in increasing
/// order (`_prime_exponents`).
fn prime_exponents(r: &Rat, q: &Rat) -> Vec<(Int, Rat)> {
    let mut exponents: BTreeMap<Int, Rat> = BTreeMap::new();
    for (part, sign) in [(numer(r), 1), (denom(r), -1)] {
        for (prime, k) in crate::ntheory::factor_::factorint(&part, None) {
            let known: Rat = exponents.get(&prime).cloned().unwrap_or(Rat::ZERO);
            exponents.insert(prime, known + Rat::from(Int::from(k) * Int::from(sign)) * q.clone());
        }
    }
    exponents.into_iter().collect()
}

fn small_radicand(p: &Int) -> PolyResult<i64> {
    i64::try_from(p).map_err(|_| value_error(format!("the radicand {} is too large", p)))
}

fn squarefree(r: &Rat) -> (Rat, Vec<Int>) {
    let mut outside: Rat = Rat::from(Int::from(1)) / Rat::from(denom(r));
    let mut primes: Vec<Int> = Vec::new();
    for (prime, exponent) in crate::ntheory::factor_::factorint(&(numer(r) * denom(r)), None) {
        let mut p: Int = Int::from(1);
        for _ in 0..exponent / 2 {
            p *= prime.clone();
        }
        outside *= Rat::from(p);
        if exponent % 2 == 1 {
            primes.push(prime);
        }
    }
    (outside, primes)
}

pub(crate) type Ground = SparseFractionField<IntegerRing>;
pub(crate) type Radical = MultiquadraticElement<SparseFracElement<IntegerRing>>;

/// The lifting to `QQ(parameters)(I, sqrt(p), ...)`, or more generally to
/// `QQ(parameters)(I, p**(1/n), ...)` with real positive roots of primes
/// (`_ComplexLift`).
pub(crate) struct ComplexLift {
    pub(crate) lift: PolynomialLift,
    pub(crate) ground: Ground,
    pub(crate) field: MultiquadraticField<Ground>,
    pub(crate) position: Vec<(i64, usize)>,
    /// The index of the root of each radicand.
    pub(crate) indices: BTreeMap<i64, u64>,
}

impl ComplexLift {
    fn new(parameters: &[Basic], radicals: &[Basic]) -> PolyResult<ComplexLift> {
        let spare: Vec<Basic> = vec![crate::core::symbol::Symbol::new("_spare", &[]).0];
        let lift: PolynomialLift = PolynomialLift::new(if parameters.is_empty() { &spare } else { parameters });
        let ground: Ground = SparseFractionField::new(lift.ring.clone());
        // the index of the root of each prime: the lcm of the denominators of its exponents (2 for I)
        let mut indices: BTreeMap<i64, u64> = BTreeMap::new();
        for kernel in radicals {
            let Some((r, q)) = real_root(kernel) else {
                indices.insert(-1, 2);
                continue;
            };
            for (prime, exponent) in prime_exponents(&r, &q) {
                if denom(&exponent) > Int::from(1) {
                    let p: i64 = small_radicand(&prime)?;
                    let known: Int = Int::from(indices.get(&p).copied().unwrap_or(1));
                    let index: Int = crate::numbers::lcm(&known, &denom(&exponent));
                    let index: u64 = u64::try_from(&index)
                        .map_err(|_| value_error(format!("the index of the root {} is too large", kernel)))?;
                    indices.insert(p, index);
                }
            }
        }
        let radicands: Vec<i64> = indices.keys().copied().collect();
        let roots: Vec<u64> = indices.values().copied().collect();
        let field = MultiquadraticField::with_indices(ground.clone(), radicands.clone(), roots)?;
        let position: Vec<(i64, usize)> = radicands.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        Ok(ComplexLift {
            lift,
            ground,
            field,
            position,
            indices,
        })
    }

    fn index(&self, d: i64) -> usize {
        self.position
            .iter()
            .find(|(e, _)| *e == d)
            .expect("a radicand of the field")
            .1
    }

    /// A rational number as an element of the field (`_rational`).
    fn rational(&self, c: &Rat) -> PolyResult<Radical> {
        let ring = &self.lift.ring;
        let element = self
            .ground
            .new_element(&ring.from_integer(&numer(c)), &ring.from_integer(&denom(c)))?;
        Ok(self.field.from_ground(element))
    }

    /// A root of a positive rational of any index: `p**(m/n) = p**k *
    /// (p**(1/n))**j` with `m = k*n + j` for each prime.
    fn root_element(&self, e: &Basic, r: &Rat, q: &Rat) -> PolyResult<Radical> {
        let f = &self.field;
        let mut outside: Rat = Rat::from(Int::from(1));
        let mut value: Radical = f.one();
        for (prime, exponent) in prime_exponents(r, q) {
            let known: Option<(usize, u64)> = i64::try_from(&prime)
                .ok()
                .and_then(|p| self.indices.get(&p).map(|n| (self.index(p), *n)));
            let index: Int = Int::from(known.map_or(1, |(_, n)| n));
            let m: Int = numer(&exponent) * (index.clone() / denom(&exponent));
            let (k, j) = div_mod_floor(&m, &index);
            let size: usize = usize::try_from(&crate::numbers::abs(&k))
                .map_err(|_| value_error(format!("the exponent of {} is too large", e)))?;
            let power: Rat = Rat::from(prime.pow(size));
            if k < Int::from(0) {
                outside /= power;
            } else {
                outside *= power;
            }
            if let (Some((i, _)), true) = (known, j != Int::from(0)) {
                let j: u64 = u64::try_from(&j).expect("smaller than the index");
                value = f.mul(&value, &f.pow(&f.generator(i), j));
            }
        }
        Ok(f.mul(&self.rational(&outside)?, &value))
    }

    pub(crate) fn element(&self, e: &Basic) -> PolyResult<Radical> {
        let f = &self.field;
        if matches!(e.head(), Head::ImaginaryUnit) {
            return Ok(f.generator(self.index(-1)));
        }
        if let Some((r, q)) = real_root(e) {
            if !f.quadratic || radicand(e).is_none() {
                return self.root_element(e, &r, &q);
            }
        }
        if let Some(r) = radicand(e) {
            let (outside, primes) = squarefree(&r);
            let mut value: Radical = self.rational(&outside)?;
            for prime in primes {
                let p: i64 = i64::try_from(&prime).expect("a small prime");
                value = f.mul(&value, &f.generator(self.index(p)));
            }
            return Ok(value);
        }
        if e.is_rational_class() || e.is_symbol() {
            let (n, d) = self.lift.fraction(e)?;
            return Ok(f.from_ground(self.ground.new_element(&n, &d)?));
        }
        if e.is_add() {
            let mut total: Radical = f.zero();
            for a in e.args() {
                total = f.add(&total, &self.element(a)?);
            }
            return Ok(total);
        }
        if e.is_mul() {
            let mut product: Radical = f.one();
            for a in e.args() {
                product = f.mul(&product, &self.element(a)?);
            }
            return Ok(product);
        }
        if let Some(k) = integer_exponent(e) {
            let k: i64 = i64::try_from(&k).map_err(|_| value_error(format!("the exponent of {} is too large", e)))?;
            return f.pow_signed(&self.element(&e.args()[0])?, k);
        }
        Err(value_error(format!(
            "{} is not a rational function of symbols, I and roots of positive rationals",
            e
        )))
    }

    pub(crate) fn expr(&self, a: &Radical) -> R {
        let mut terms: Vec<Basic> = Vec::new();
        if !self.field.quadratic {
            for (key, c) in a {
                let mut parts: Vec<Basic> = vec![self.lift.ratio(&c.numer, &c.denom)?];
                let digits: Vec<u64> = self.field.digits(*key);
                for ((d, e), n) in self.field.radicands.iter().zip(digits).zip(self.field.indices.iter()) {
                    if e != 0 && *d == -1 {
                        parts.push(Basic::atom(Head::ImaginaryUnit));
                    } else if e != 0 {
                        let exponent: Rat = Rat::from(Int::from(e)) / Rat::from(Int::from(*n));
                        parts.push(pw(&int(*d), &Basic::from_rational(exponent))?);
                    }
                }
                terms.push(mul_all(&parts)?);
            }
            return if terms.is_empty() { Ok(int(0)) } else { add_all(&terms) };
        }
        for (mask, c) in a {
            let coefficient: Basic = self.lift.ratio(&c.numer, &c.denom)?;
            let mut factors: Vec<Basic> = vec![coefficient];
            let mut product: Int = Int::from(1);
            for (d, i) in &self.position {
                if mask >> i & 1 == 1 {
                    if *d == -1 {
                        factors.push(Basic::atom(Head::ImaginaryUnit));
                    } else {
                        product *= Int::from(*d);
                    }
                }
            }
            if product != Int::from(1) {
                factors.push(pw(
                    &integer(&product),
                    &Basic::from_rational(Rat::from(Int::from(1)) / Rat::from(Int::from(2))),
                )?);
            }
            terms.push(mul_all(&factors)?);
        }
        if terms.is_empty() {
            Ok(int(0))
        } else {
            add_all(&terms)
        }
    }

    pub(crate) fn matrix(&self, m: &ExprMatrix) -> PolyResult<DomainMatrix<MultiquadraticField<Ground>>> {
        let mut rows: Vec<Vec<Radical>> = Vec::new();
        for i in 0..m.rows {
            rows.push(m.row(i).iter().map(|e| self.element(e)).collect::<PolyResult<_>>()?);
        }
        DomainMatrix::new(rows, self.field.clone(), Some(m.cols))
    }

    fn expr_matrix(&self, d: &DomainMatrix<MultiquadraticField<Ground>>) -> PolyResult<ExprMatrix> {
        let mut entries: Vec<Basic> = Vec::new();
        for row in &d.rows {
            for a in row {
                entries.push(self.expr(a)?);
            }
        }
        ExprMatrix::new(d.nrows, d.ncols, entries)
    }

    fn nullspace(
        &self,
        d: &DomainMatrix<MultiquadraticField<Ground>>,
        pivots: &[usize],
        ncols: usize,
    ) -> PolyResult<Vec<ExprMatrix>> {
        let mut basis: Vec<ExprMatrix> = Vec::new();
        for free in 0..ncols {
            if pivots.contains(&free) {
                continue;
            }
            let mut vector: Vec<Basic> = vec![int(0); ncols];
            vector[free] = int(1);
            for (i, column) in pivots.iter().enumerate() {
                vector[*column] = self.expr(&self.field.neg(&d.rows[i][free]))?;
            }
            basis.push(ExprMatrix::column(vector));
        }
        Ok(basis)
    }
}

pub(crate) fn complex_lift(kernels: &[Basic]) -> PolyResult<Option<ComplexLift>> {
    let radicals: Vec<Basic> = kernels.iter().filter(|k| is_root(k)).cloned().collect();
    if radicals.is_empty() {
        return Ok(None);
    }
    let parameters: Vec<Basic> = kernels.iter().filter(|k| !is_root(k)).cloned().collect();
    if !parameters.iter().all(|k| k.is_symbol()) {
        return Ok(None);
    }
    Ok(Some(ComplexLift::new(&parameters, &radicals)?))
}

/// The largest precision, in decimal digits, of the floats in the entries of
/// the matrices, or `None` when there is none (`float_precision`).
pub fn float_precision(matrices: &[&ExprMatrix]) -> Option<usize> {
    let mut digits: Option<usize> = None;
    for m in matrices {
        for e in &m.entries {
            for atom in e.preorder() {
                if let Some(prec) = atom.float_precision() {
                    let dps: usize = usize::try_from(crate::core::float::prec_to_dps(prec)).unwrap_or(1);
                    if digits.map_or(true, |d| dps > d) {
                        digits = Some(dps);
                    }
                }
            }
        }
    }
    digits
}

/// The matrix with every float replaced by the rational number it stores
/// (`exact_matrix`).
pub fn exact_matrix(m: &ExprMatrix) -> ExprMatrix {
    if float_precision(&[m]).is_none() {
        return m.clone();
    }
    ExprMatrix {
        rows: m.rows,
        cols: m.cols,
        entries: m.entries.iter().map(crate::core::evalf::floats_as_rationals).collect(),
    }
}

/// The expression with its numbers as floats of `digits` decimal digits (an
/// exact zero stays `0`): the form of the results for a matrix with floats
/// (`approximate`).
pub fn approximate(e: &Basic, digits: usize) -> R {
    crate::core::evalf::evalf(e, digits, &[])
}

/// [`approximate`] on every entry (`approximate_matrix`).
pub fn approximate_matrix(m: &ExprMatrix, digits: usize) -> PolyResult<ExprMatrix> {
    m.applyfunc(&|e| approximate(e, digits))
}

/// [`approximate_matrix`] on every matrix of a list.
pub(crate) fn approximate_all(ms: &[ExprMatrix], digits: usize) -> PolyResult<Vec<ExprMatrix>> {
    ms.iter().map(|m| approximate_matrix(m, digits)).collect()
}

/// [`approximate_matrix`] on a pair of matrices.
pub(crate) fn approximate_pair(pair: &(ExprMatrix, ExprMatrix), digits: usize) -> PolyResult<(ExprMatrix, ExprMatrix)> {
    Ok((
        approximate_matrix(&pair.0, digits)?,
        approximate_matrix(&pair.1, digits)?,
    ))
}

/// `e` as a quotient of expanded polynomials in its kernels (`normal`).
pub fn normal(e: &Basic) -> R {
    let mut found: Vec<Basic> = Vec::new();
    collect_kernels(e, &mut found);
    if found.is_empty() {
        let (n, d) = IntegerLift.fraction(e)?;
        return IntegerLift.ratio(&n, &d);
    }
    let lift: PolynomialLift = PolynomialLift::new(&found);
    let (n, d) = lift.fraction(e)?;
    lift.ratio(&n, &d)
}

/// The determinant (`det`).
pub fn det(m: &ExprMatrix) -> R {
    if let Some(digits) = float_precision(&[m]) {
        return approximate(&det(&exact_matrix(m))?, digits);
    }
    square(m)?;
    let ks: Vec<Basic> = kernels(&[m]);
    if let Some(g) = complex_lift(&ks)? {
        return g.expr(&g.matrix(m)?.det()?);
    }
    if ks.is_empty() {
        det_with(&IntegerLift, m)
    } else {
        det_with(&PolynomialLift::new(&ks), m)
    }
}

/// The coefficients of `det(x*I - M)`, the leading one first
/// (`charpoly_coefficients`).
pub fn charpoly_coefficients(m: &ExprMatrix) -> PolyResult<Vec<Basic>> {
    if let Some(digits) = float_precision(&[m]) {
        return charpoly_coefficients(&exact_matrix(m))?
            .iter()
            .map(|c| approximate(c, digits))
            .collect();
    }
    square(m)?;
    let ks: Vec<Basic> = kernels(&[m]);
    if let Some(g) = complex_lift(&ks)? {
        return g.matrix(m)?.charpoly()?.iter().map(|c| g.expr(c)).collect();
    }
    if ks.is_empty() {
        charpoly_with(&IntegerLift, m)
    } else {
        charpoly_with(&PolynomialLift::new(&ks), m)
    }
}

/// `det(x*I - M)` (`charpoly`).
pub fn charpoly(m: &ExprMatrix, x: &Basic) -> R {
    let coefficients: Vec<Basic> = charpoly_coefficients(m)?;
    let n: i64 = coefficients.len() as i64 - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in coefficients.iter().enumerate() {
        terms.push(mul_all(&[c.clone(), pw(x, &int(n - k as i64))?])?);
    }
    add_all(&terms)
}

/// The adjugate (`adjugate`).
pub fn adjugate(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    if let Some(digits) = float_precision(&[m]) {
        return approximate_matrix(&adjugate(&exact_matrix(m))?, digits);
    }
    square(m)?;
    let ks: Vec<Basic> = kernels(&[m]);
    if let Some(g) = complex_lift(&ks)? {
        return g.expr_matrix(&g.matrix(m)?.adjugate()?);
    }
    if ks.is_empty() {
        adjugate_with(&IntegerLift, m)
    } else {
        adjugate_with(&PolynomialLift::new(&ks), m)
    }
}

/// The inverse (`inverse`); `ValueError` for a singular matrix.
pub fn inverse(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    if let Some(digits) = float_precision(&[m]) {
        return approximate_matrix(&inverse(&exact_matrix(m))?, digits);
    }
    square(m)?;
    let ks: Vec<Basic> = kernels(&[m]);
    if let Some(g) = complex_lift(&ks)? {
        return g.expr_matrix(&g.matrix(m)?.inv()?);
    }
    if ks.is_empty() {
        return inverse_with(&IntegerLift, m).map_err(Uncertified::into_error);
    }
    let error: Uncertified = match inverse_with(&PolynomialLift::new(&ks), m) {
        Ok(found) => return Ok(found),
        Err(error) => error,
    };
    // a pivot is zero by a relation between the kernels (sympy/sympy#32190 MS8): the rank over the field of the
    // structure theorem, then the adjugate over the determinant, which hold whatever the relations
    let n: usize = m.rows;
    if echelon_or_error(m, error)?.columns.len() < n {
        return Err(value_error("the matrix is singular".to_string()));
    }
    let determinant: Basic = det(m)?;
    adjugate(m)?.applyfunc(&|e| settled(&normal(&crate::core::mul::div(e, &determinant)?)?))
}

/// The rank (`rank`).
pub fn rank(m: &ExprMatrix) -> PolyResult<usize> {
    if float_precision(&[m]).is_some() {
        return rank(&exact_matrix(m));
    }
    let ks: Vec<Basic> = kernels(&[m]);
    if let Some(g) = complex_lift(&ks)? {
        return g.matrix(m)?.rank();
    }
    if ks.is_empty() {
        return rank_with(&IntegerLift, m).map_err(Uncertified::into_error);
    }
    match rank_with(&PolynomialLift::new(&ks), m) {
        Ok(found) => Ok(found),
        Err(error) => Ok(echelon_or_error(m, error)?.columns.len()),
    }
}

/// The pivots of the fraction-free elimination of `M` (its rows cleared of
/// denominators), minors of the matrix, as polynomials in its symbols: the
/// rank, the row echelon form, the null space and the solutions of systems at
/// values of the symbols at which none of them vanishes (and the entries are
/// defined) are the generic ones substituted. `None` when an entry has
/// kernels other than symbols (`elimination_pivots`).
pub fn elimination_pivots(m: &ExprMatrix) -> PolyResult<Option<Vec<Basic>>> {
    if float_precision(&[m]).is_some() {
        return elimination_pivots(&exact_matrix(m));
    }
    let ks: Vec<Basic> = kernels(&[m]);
    if !ks.iter().all(|k| k.is_symbol()) {
        return Ok(None);
    }
    if ks.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let lift: PolynomialLift = PolynomialLift::new(&ks);
    let (s, _) = scaled(&lift, m, false)?;
    let (_, _, _, values) = s.elimination()?;
    values.iter().map(|v| lift.expr(v)).collect::<PolyResult<_>>().map(Some)
}

/// The reduced row echelon form and its pivot columns (`rref`).
pub fn rref(m: &ExprMatrix) -> PolyResult<(ExprMatrix, Vec<usize>)> {
    if let Some(digits) = float_precision(&[m]) {
        let (exact, pivots) = rref(&exact_matrix(m))?;
        return Ok((approximate_matrix(&exact, digits)?, pivots));
    }
    let ks: Vec<Basic> = kernels(&[m]);
    if let Some(g) = complex_lift(&ks)? {
        let (echelon, columns) = g.matrix(m)?.rref()?;
        return Ok((g.expr_matrix(&echelon)?, columns));
    }
    if ks.is_empty() {
        return rref_with(&IntegerLift, m).map_err(Uncertified::into_error);
    }
    let error: Uncertified = match rref_with(&PolynomialLift::new(&ks), m) {
        Ok(found) => return Ok(found),
        Err(error) => error,
    };
    let found: Echelon = echelon_or_error(m, error)?;
    let mut entries: Vec<Basic> = reduced_rows(m, &found)?.into_iter().flatten().collect();
    entries.resize(m.rows * m.cols, int(0));
    Ok((ExprMatrix::new(m.rows, m.cols, entries)?, found.columns))
}

/// A basis of the kernel (`nullspace`).
pub fn nullspace(m: &ExprMatrix) -> PolyResult<Vec<ExprMatrix>> {
    if let Some(digits) = float_precision(&[m]) {
        return approximate_all(&nullspace(&exact_matrix(m))?, digits);
    }
    let ks: Vec<Basic> = kernels(&[m]);
    if let Some(g) = complex_lift(&ks)? {
        let (echelon, columns) = g.matrix(m)?.rref()?;
        return g.nullspace(&echelon, &columns, m.cols);
    }
    if ks.is_empty() {
        return nullspace_with(&IntegerLift, m).map_err(Uncertified::into_error);
    }
    let error: Uncertified = match nullspace_with(&PolynomialLift::new(&ks), m) {
        Ok(found) => return Ok(found),
        Err(error) => error,
    };
    let pivots: Echelon = echelon_or_error(m, error)?;
    nullspace_of_reduced(&reduced_rows(m, &pivots)?, &pivots.columns, m.cols)
}

/// The solutions of `A*X = B` (`linear_solve`); `None` when there is none.
pub fn linear_solve(a: &ExprMatrix, b: &ExprMatrix) -> PolyResult<Option<LinearSolution>> {
    if let Some(digits) = float_precision(&[a, b]) {
        let Some(exact) = linear_solve(&exact_matrix(a), &exact_matrix(b))? else {
            return Ok(None);
        };
        return Ok(Some(LinearSolution {
            particular: approximate_matrix(&exact.particular, digits)?,
            nullspace: approximate_all(&exact.nullspace, digits)?,
        }));
    }
    if a.rows != b.rows {
        return Err(value_error(format!(
            "{} equations and {} right-hand sides",
            a.rows, b.rows
        )));
    }
    let ks: Vec<Basic> = kernels(&[a, b]);
    if let Some(g) = complex_lift(&ks)? {
        let (echelon, columns) = g.matrix(a)?.hstack(&g.matrix(b)?)?.rref()?;
        if columns.iter().any(|c| *c >= a.cols) {
            return Ok(None);
        }
        let mut solution: Vec<Vec<Basic>> = vec![vec![int(0); b.cols]; a.cols];
        for (i, column) in columns.iter().enumerate() {
            solution[*column] = echelon.rows[i][a.cols..]
                .iter()
                .map(|x| g.expr(x))
                .collect::<PolyResult<_>>()?;
        }
        let particular: ExprMatrix = ExprMatrix::new(a.cols, b.cols, solution.into_iter().flatten().collect())?;
        return Ok(Some(LinearSolution {
            particular,
            nullspace: g.nullspace(&echelon, &columns, a.cols)?,
        }));
    }
    if ks.is_empty() {
        return linear_solve_with(&IntegerLift, a, b).map_err(Uncertified::into_error);
    }
    let error: Uncertified = match linear_solve_with(&PolynomialLift::new(&ks), a, b) {
        Ok(found) => return Ok(found),
        Err(error) => error,
    };
    // the augmented matrix over the field of the structure theorem (sympy/sympy#32190 MS8)
    let joined: ExprMatrix = augmented(a, b)?;
    let pivots: Echelon = echelon_or_error(&joined, error)?;
    if pivots.columns.iter().any(|column| *column >= a.cols) {
        return Ok(None);
    }
    let reduced: Vec<Vec<Basic>> = reduced_rows(&joined, &pivots)?;
    let mut rows: Vec<Vec<Basic>> = vec![vec![int(0); b.cols]; a.cols];
    for (i, column) in pivots.columns.iter().enumerate() {
        rows[*column] = reduced[i][a.cols..].to_vec();
    }
    Ok(Some(LinearSolution {
        particular: ExprMatrix::new(a.cols, b.cols, rows.into_iter().flatten().collect())?,
        nullspace: nullspace_of_reduced(&reduced, &pivots.columns, a.cols)?,
    }))
}

/// The conjugate transpose, the symbols being real: the transpose for a
/// matrix without `I` (`conjugate_transpose`).
pub fn conjugate_transpose(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    let transposed: ExprMatrix = m.transpose();
    let i: Basic = Basic::atom(crate::core::basic::Head::ImaginaryUnit);
    if !transposed.has(&i) {
        return Ok(transposed);
    }
    let rule: std::collections::HashMap<Basic, Basic> = [(i.clone(), crate::core::mul::neg(&i)?)].into_iter().collect();
    transposed.xreplace(&rule).applyfunc(&normal)
}

/// The symbols of the entries of `M` which are not in `others` (the
/// variable of the exponential, the exponent of the power) (`_parameters`).
fn parameters(m: &ExprMatrix, others: &[Basic]) -> Vec<Basic> {
    let excluded: Vec<Basic> = others.iter().flat_map(|e| e.free_symbols()).collect();
    let mut result: Vec<Basic> = Vec::new();
    for e in &m.entries {
        for s in e.free_symbols() {
            if s.is_symbol() && !excluded.contains(&s) && !result.contains(&s) {
                result.push(s);
            }
        }
    }
    result.sort_by_key(crate::core::symbol::name_key);
    result
}

/// `result`, the generic value of a function of `M`, with a case for each
/// isolated value of the parameters of `M` at which one of its entries is
/// undefined: the components of a function of a matrix divide by the
/// differences of the eigenvalues, which vanish where two of them meet
/// (`exp(t*M)` for `M = [[a, 1], [0, 0]]` has the entry `(exp(a*t) - 1)/a`,
/// `t` at `a = 0`). The value at such a point is `compute` of the matrix
/// there, so that it gets the cases of the parameters left in turn.
///
/// When the function is `continuous` in the parameters (the functions of a
/// matrix), an entry which is defined at the point is the value there.
/// Otherwise (the pseudoinverse, whose generic form assumes the generic rank)
/// every entry gets the case of each point where one of them is undefined: an
/// entry may be defined there and still not be the value
/// (`_with_parameter_cases`).
pub(crate) fn with_parameter_cases(
    m: &ExprMatrix,
    result: ExprMatrix,
    others: &[Basic],
    compute: &dyn Fn(&ExprMatrix) -> PolyResult<ExprMatrix>,
    continuous: bool,
) -> PolyResult<ExprMatrix> {
    use crate::special_values::{replaced, undefined_at, Point};
    let parameters: Vec<Basic> = parameters(m, others);
    if parameters.is_empty() {
        return Ok(result);
    }
    let computed: std::cell::RefCell<Vec<(Point, ExprMatrix)>> = std::cell::RefCell::new(Vec::new());
    let entry_at = |point: &Point, index: usize| -> PolyResult<Basic> {
        if let Some((_, known)) = computed.borrow().iter().find(|(p, _)| p == point) {
            return Ok(known.entries[index].clone());
        }
        let value: ExprMatrix = compute(&m.applyfunc(&|e| replaced(e, point))?)?;
        let entry: Basic = value.entries[index].clone();
        computed.borrow_mut().push((point.clone(), value));
        Ok(entry)
    };
    let mut denominators: Vec<Basic> = Vec::new();
    if !continuous {
        for e in &result.entries {
            let (_, d) = crate::core::expr::as_numer_denom(e)?;
            if !d.free_symbols().is_empty() {
                denominators.push(d);
            }
        }
    }
    let degenerate = |_: &Basic| -> PolyResult<Vec<Basic>> { Ok(denominators.clone()) };
    // (the entries have the same denominators: their zeros are found once)
    let entries: Vec<Basic> = crate::special_values::shared_zeros(|| {
        result
            .entries
            .iter()
            .enumerate()
            .map(|(index, e)| {
                let entry = |point: &Point, _: &[Basic]| -> PolyResult<Option<Basic>> {
                    let value: Basic = entry_at(point, index)?;
                    if !continuous
                        && !undefined_at(e, point)?
                        && normal(&crate::core::add::sub(&replaced(e, point)?, &value)?)? == Basic::zero()
                    {
                        // (no case: the generic entry is the value there)
                        return Ok(None);
                    }
                    Ok(Some(value))
                };
                crate::special_values::with_special_values(
                    e,
                    &parameters,
                    &[],
                    &entry,
                    None,
                    false,
                    None,
                    true,
                    if continuous { None } else { Some(&degenerate) },
                    false,
                    &[],
                )
            })
            .collect::<PolyResult<_>>()
    })?;
    ExprMatrix::new(result.rows, result.cols, entries)
}

/// The Moore–Penrose pseudoinverse (symbols taken to be real) by a full rank
/// factorisation. With symbols the factorisation is that of the generic rank;
/// the pseudoinverse is not continuous where the rank drops, and the generic
/// form is undefined there: each isolated value of the symbols at which an
/// entry is undefined gets a `Piecewise` case, the pseudoinverse of the matrix
/// at that value (in every entry which it changes) (`pseudoinverse`).
pub fn pseudoinverse(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    if let Some(digits) = float_precision(&[m]) {
        return approximate_matrix(&pseudoinverse(&exact_matrix(m))?, digits);
    }
    let (reduced, pivots) = rref(m)?;
    let r: usize = pivots.len();
    if r == 0 {
        return Ok(ExprMatrix::zeros(m.cols, m.rows));
    }
    let mut b_entries: Vec<Basic> = Vec::new();
    for i in 0..m.rows {
        for j in &pivots {
            b_entries.push(m.at(i, *j).clone());
        }
    }
    let b: ExprMatrix = ExprMatrix::new(m.rows, r, b_entries)?;
    let mut c_entries: Vec<Basic> = Vec::new();
    for i in 0..r {
        for j in 0..m.cols {
            c_entries.push(reduced.at(i, j).clone());
        }
    }
    let c: ExprMatrix = ExprMatrix::new(r, m.cols, c_entries)?;
    let (bt, ct) = (conjugate_transpose(&b)?, conjugate_transpose(&c)?);
    let product: ExprMatrix = ct
        .matmul(&inverse(&c.matmul(&ct)?)?)?
        .matmul(&inverse(&bt.matmul(&b)?)?)?
        .matmul(&bt)?;
    // the generic rank: where it drops, the pseudoinverse of the matrix at that value
    with_parameter_cases(m, product.applyfunc(&normal)?, &[], &pseudoinverse, false)
}
