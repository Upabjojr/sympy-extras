//! Port of `sympy_extras/matrices/normalforms.py`: normal forms of
//! polynomial matrices over the field of the coefficients: the Smith form
//! with its unimodular transformations, the Hermite and Popov forms, the
//! rank; invariant factors, minimal polynomial, companion and Frobenius
//! (rational canonical) forms, elementary divisors, similarity.
//!
//! The field is that of the rational functions of the symbols other than `x`,
//! with `I` and roots of rationals; the forms are the generic ones (for the
//! values of the symbols at which no leading coefficient met vanishes:
//! [`parametric_cases`](super::parametric::parametric_cases) gives the others).
//! Other kernels (`sin(t)`, `exp(t)`, `pi`) are taken as indeterminates, and
//! every coefficient which the reductions invert, or whose vanishing changes a
//! degree, is submitted to the zero test of `simplify::structure`: one which is
//! proved zero (`sin(t)**2 + cos(t)**2 - 1`) is dropped, one which is not
//! decided raises `NotImplementedError`. The forms are then right as
//! quantities, their entries written in the kernels of the input and not
//! simplified by the relations between them.
//!
//! **Integers.** Without the variable `x`, [`smith_normal_form`],
//! [`hermite_normal_form`] and [`is_unimodular`] take the entries as integers,
//! or as Gaussian integers when `I` is in them: the same reductions with the
//! Euclidean division of numbers, the invariants and the pivots normalised to
//! be positive (to have a positive real part and a nonnegative imaginary part),
//! the entries above a pivot `p` of the Hermite form in `[0, p)` (of the form
//! `p z` with the parts of `z` in `[-1/2, 1/2)`).

#![allow(clippy::needless_range_loop)]
// (the hash of an expression does not depend on its caches)
#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::HashMap;

use crate::core::basic::Basic;
use crate::error::{value_error, PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::eigen::{
    characteristic_factors_of_roots, coefficients as coefficients_of, fresh_symbol_pub, transform, Field,
    FunctionEntries, GaussianEntries, RationalEntries,
};
use crate::matrices::linalg::{complex_lift, kernels as kernels_of, normal, pivot_message, square, PolynomialLift};
use crate::numbers::{abs, div_floor, Int};
use crate::polys::densearith::{dup_add, dup_div, dup_mul, dup_mul_ground, dup_neg, dup_rem};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::gaussiandomains::{GaussianInteger, GaussianIntegerRing, ZZ_I};
use crate::polys::domains::integerring::{IntegerRing, ZZ};
use crate::simplify::structure::is_zero;

type R = PolyResult<Basic>;
type Coefficients = Vec<Basic>;
type PolynomialRows = Vec<Vec<Coefficients>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

/// `S = U M V` with `S` the Smith form (`SmithDecomposition`).
#[derive(Debug, Clone, PartialEq)]
pub struct SmithDecomposition {
    pub s: ExprMatrix,
    pub u: ExprMatrix,
    pub v: ExprMatrix,
}

impl SmithDecomposition {
    /// The nonzero diagonal entries (`invariants`).
    pub fn invariants(&self) -> Vec<Basic> {
        (0..self.s.rows.min(self.s.cols))
            .map(|i| self.s.at(i, i).clone())
            .filter(|e| *e != int(0))
            .collect()
    }
}

type Elem<F> = <<F as Field>::D as Domain>::Elem;
type PMatrix<F> = Vec<Vec<Vec<Elem<F>>>>;

struct Reduction<F: Field> {
    s: PMatrix<F>,
    u: PMatrix<F>,
    v: PMatrix<F>,
    u_inverse: PMatrix<F>,
}

struct Worker<F: Field> {
    field: F,
    /// Whether a nonzero element of the field is a nonzero quantity (the
    /// kernels are symbols, `I` and roots).
    exact: bool,
    verdicts: RefCell<HashMap<Basic, Option<bool>>>,
}

impl<F: Field> Worker<F> {
    fn new(field: F, exact: bool) -> Worker<F> {
        Worker {
            field,
            exact,
            verdicts: RefCell::new(HashMap::new()),
        }
    }

    // -- zero tests

    /// `f` without its leading coefficients which are zero quantities
    /// (`sin(t)**2 + cos(t)**2 - 1`, no zero of the field of the kernels), so
    /// that its leading coefficient, which the reduction inverts, is proved
    /// nonzero; `NotImplementedError` when the zero test does not decide.
    /// `None` when nothing is dropped, as always over an exact field
    /// (`_cleaned`, which gives `f` itself then).
    fn cleaned(&self, f: &[Elem<F>]) -> PolyResult<Option<Vec<Elem<F>>>> {
        if self.exact || f.is_empty() {
            return Ok(None);
        }
        for (position, c) in f.iter().enumerate() {
            if self.k().is_zero(c) {
                continue;
            }
            let e: Basic = self.field.expr(c)?;
            let known: Option<Option<bool>> = self.verdicts.borrow().get(&e).copied();
            let verdict: Option<bool> = match known {
                Some(verdict) => verdict,
                None => {
                    let found: Option<bool> = if e.is_rational_class() {
                        Some(false)
                    } else {
                        is_zero(&e, &[])?
                    };
                    self.verdicts.borrow_mut().insert(e.clone(), found);
                    found
                }
            };
            match verdict {
                Some(false) => return Ok((position > 0).then(|| f[position..].to_vec())),
                Some(true) => {}
                None => {
                    return Err(PolyError::NotImplemented(pivot_message(
                        &self.field.expr_unevaluated(c)?,
                        &e,
                    )))
                }
            }
        }
        Ok(Some(Vec::new()))
    }

    /// Whether two polynomials given by their coefficients (with nonzero
    /// leading ones) are the same quantity (`same`).
    fn same(&self, f: &[Basic], g: &[Basic]) -> PolyResult<bool> {
        if f.len() != g.len() {
            return Ok(false);
        }
        if self.exact {
            return Ok(f == g);
        }
        for (a, b) in f.iter().zip(g) {
            if a == b {
                continue;
            }
            let difference: Basic = crate::core::add::sub(a, b)?;
            match is_zero(&difference, &[])? {
                None => {
                    return Err(PolyError::NotImplemented(format!(
                        "whether {} is zero is not decided: simplify the entries of the matrix first",
                        difference
                    )))
                }
                Some(false) => return Ok(false),
                Some(true) => {}
            }
        }
        Ok(true)
    }

    // -- polynomials

    fn k(&self) -> &F::D {
        self.field.domain()
    }

    fn polynomial(&self, coefficients: &[Basic]) -> PolyResult<Vec<Elem<F>>> {
        let mut result: Vec<Elem<F>> = coefficients
            .iter()
            .map(|c| self.field.element(c))
            .collect::<PolyResult<_>>()?;
        while !result.is_empty() && self.k().is_zero(&result[0]) {
            result.remove(0);
        }
        Ok(result)
    }

    fn expression(&self, f: &[Elem<F>], x: &Basic) -> R {
        let degree: i64 = f.len() as i64 - 1;
        let mut terms: Vec<Basic> = Vec::new();
        for (k, c) in f.iter().enumerate() {
            terms.push(crate::core::mul::mul(&[
                self.field.expr(c)?,
                crate::core::power::pow(x, &int(degree - k as i64))?,
            ])?);
        }
        crate::core::add::add(&terms)
    }

    fn matrix(&self, rows: &[Vec<Vec<Elem<F>>>], ncols: usize, x: &Basic) -> PolyResult<ExprMatrix> {
        let mut entries: Vec<Basic> = Vec::new();
        for row in rows {
            for f in row {
                entries.push(self.expression(f, x)?);
            }
        }
        ExprMatrix::new(rows.len(), ncols, entries)
    }

    fn identity(&self, n: usize) -> PMatrix<F> {
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { vec![self.k().one()] } else { Vec::new() })
                    .collect()
            })
            .collect()
    }

    fn rows_of(&self, rows: &PolynomialRows) -> PolyResult<PMatrix<F>> {
        rows.iter()
            .map(|row| row.iter().map(|f| self.polynomial(f)).collect())
            .collect()
    }

    fn combine(&self, target: &[Vec<Elem<F>>], source: &[Vec<Elem<F>>], q: &[Elem<F>]) -> Vec<Vec<Elem<F>>> {
        let k = self.k();
        target
            .iter()
            .zip(source.iter())
            .map(|(a, b)| {
                if b.is_empty() {
                    a.clone()
                } else {
                    dup_add(a, &dup_mul(q, b, k), k)
                }
            })
            .collect()
    }

    fn reduce(&self, mut b: PMatrix<F>, ncols: usize) -> PolyResult<Reduction<F>> {
        let k = self.k();
        let (m, n) = (b.len(), ncols);
        let (mut u, mut v, mut w) = (self.identity(m), self.identity(n), self.identity(m));
        for t in 0..m.min(n) {
            let mut finished: bool = false;
            loop {
                let mut best: Option<(usize, usize)> = None;
                for i in t..m {
                    for j in t..n {
                        if !b[i][j].is_empty() && best.map_or(true, |(bi, bj)| b[i][j].len() < b[bi][bj].len()) {
                            best = Some((i, j));
                        }
                    }
                }
                let Some((bi, bj)) = best else {
                    finished = true;
                    break;
                };
                if let Some(cleaned) = self.cleaned(&b[bi][bj])? {
                    // a leading coefficient was a zero quantity: the entry has a lower degree
                    b[bi][bj] = cleaned;
                    continue;
                }
                if bi != t {
                    b.swap(t, bi);
                    u.swap(t, bi);
                    for row in w.iter_mut() {
                        row.swap(t, bi);
                    }
                }
                if bj != t {
                    for matrix in [&mut b, &mut v] {
                        for row in matrix.iter_mut() {
                            row.swap(t, bj);
                        }
                    }
                }
                let pivot: Vec<Elem<F>> = b[t][t].clone();
                let mut again: bool = false;
                for i in t + 1..m {
                    if !b[i][t].is_empty() {
                        let quotient = dup_div(&b[i][t], &pivot, k)?.0;
                        let q = dup_neg(&quotient, k);
                        self.add_row(&mut b, &mut u, &mut w, i, t, &q);
                        again = again || !b[i][t].is_empty();
                    }
                }
                for j in t + 1..n {
                    if !b[t][j].is_empty() {
                        let quotient = dup_div(&b[t][j], &pivot, k)?.0;
                        let q = dup_neg(&quotient, k);
                        for matrix in [&mut b, &mut v] {
                            for row in matrix.iter_mut() {
                                if !row[t].is_empty() {
                                    row[j] = dup_add(&row[j], &dup_mul(&q, &row[t], k), k);
                                }
                            }
                        }
                        again = again || !b[t][j].is_empty();
                    }
                }
                if again {
                    continue;
                }
                let mut culprit: Option<usize> = None;
                'search: for i in t + 1..m {
                    for j in t + 1..n {
                        if b[i][j].is_empty() {
                            continue;
                        }
                        let remainder = dup_rem(&b[i][j], &pivot, k)?;
                        if !self.cleaned(&remainder)?.unwrap_or(remainder).is_empty() {
                            culprit = Some(i);
                            break 'search;
                        }
                    }
                }
                let Some(c) = culprit else { break };
                self.add_row(&mut b, &mut u, &mut w, t, c, &[k.one()]);
            }
            if finished {
                break;
            }
            let leading = b[t][t][0].clone();
            if !k.is_one(&leading) {
                let inverse = k.invert(&leading)?;
                b[t] = b[t].iter().map(|a| dup_mul_ground(a, &inverse, k)).collect();
                u[t] = u[t].iter().map(|a| dup_mul_ground(a, &inverse, k)).collect();
                for row in w.iter_mut() {
                    row[t] = dup_mul_ground(&row[t], &leading, k);
                }
            }
        }
        Ok(Reduction {
            s: b,
            u,
            v,
            u_inverse: w,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_row(
        &self,
        b: &mut PMatrix<F>,
        u: &mut PMatrix<F>,
        w: &mut PMatrix<F>,
        target: usize,
        source: usize,
        q: &[Elem<F>],
    ) {
        let k = self.k();
        b[target] = self.combine(&b[target], &b[source], q);
        u[target] = self.combine(&u[target], &u[source], q);
        let negative = dup_neg(q, k);
        for row in w.iter_mut() {
            if !row[target].is_empty() {
                row[source] = dup_add(&row[source], &dup_mul(&negative, &row[target], k), k);
            }
        }
    }

    fn smith(&self, rows: &PolynomialRows, ncols: usize, x: &Basic) -> PolyResult<SmithDecomposition> {
        let result = self.reduce(self.rows_of(rows)?, ncols)?;
        Ok(SmithDecomposition {
            s: self.matrix(&result.s, ncols, x)?,
            u: self.matrix(&result.u, rows.len(), x)?,
            v: self.matrix(&result.v, ncols, x)?,
        })
    }

    fn hermite(
        &self,
        rows: &PolynomialRows,
        ncols: usize,
        x: &Basic,
    ) -> PolyResult<(ExprMatrix, ExprMatrix, Vec<usize>)> {
        let k = self.k();
        let mut b: PMatrix<F> = self.rows_of(rows)?;
        let m: usize = b.len();
        let mut u: PMatrix<F> = self.identity(m);
        let mut pivots: Vec<usize> = Vec::new();
        let mut r: usize = 0;
        for column in 0..ncols {
            if r == m {
                break;
            }
            loop {
                let mut best: Option<usize> = None;
                for i in r..m {
                    if !b[i][column].is_empty() && best.map_or(true, |bi| b[i][column].len() < b[bi][column].len()) {
                        best = Some(i);
                    }
                }
                let Some(bi) = best else { break };
                if let Some(cleaned) = self.cleaned(&b[bi][column])? {
                    b[bi][column] = cleaned;
                    continue;
                }
                if bi != r {
                    b.swap(r, bi);
                    u.swap(r, bi);
                }
                let mut again: bool = false;
                for i in r + 1..m {
                    if !b[i][column].is_empty() {
                        let q = dup_neg(&dup_div(&b[i][column], &b[r][column], k)?.0, k);
                        b[i] = self.combine(&b[i], &b[r], &q);
                        u[i] = self.combine(&u[i], &u[r], &q);
                        again = again || !b[i][column].is_empty();
                    }
                }
                if !again {
                    break;
                }
            }
            if b[r][column].is_empty() {
                continue;
            }
            let leading = b[r][column][0].clone();
            if !k.is_one(&leading) {
                let inverse = k.invert(&leading)?;
                b[r] = b[r].iter().map(|a| dup_mul_ground(a, &inverse, k)).collect();
                u[r] = u[r].iter().map(|a| dup_mul_ground(a, &inverse, k)).collect();
            }
            for i in 0..r {
                if !b[i][column].is_empty() {
                    let quotient = dup_div(&b[i][column], &b[r][column], k)?.0;
                    if !quotient.is_empty() {
                        let q = dup_neg(&quotient, k);
                        b[i] = self.combine(&b[i], &b[r], &q);
                        u[i] = self.combine(&u[i], &u[r], &q);
                    }
                }
            }
            pivots.push(column);
            r += 1;
        }
        Ok((self.matrix(&b, ncols, x)?, self.matrix(&u, m, x)?, pivots))
    }

    /// `(degree, column)` of the row: the last entry of the largest degree;
    /// `(-1, -1)` for a zero row; the entries are [`cleaned`](Worker::cleaned)
    /// first (`pivot` in `popov`).
    fn popov_pivot(&self, row: &mut [Vec<Elem<F>>]) -> PolyResult<(i64, i64)> {
        for entry in row.iter_mut() {
            if let Some(cleaned) = self.cleaned(entry)? {
                *entry = cleaned;
            }
        }
        let (mut degree, mut column) = (-1i64, -1i64);
        for (j, entry) in row.iter().enumerate() {
            if !entry.is_empty() && entry.len() as i64 > degree {
                degree = entry.len() as i64 - 1;
                column = j as i64;
            }
        }
        Ok((degree, column))
    }

    fn popov(&self, rows: &PolynomialRows, ncols: usize, x: &Basic) -> PolyResult<(ExprMatrix, ExprMatrix)> {
        let k = self.k();
        let mut b: PMatrix<F> = self.rows_of(rows)?;
        let m: usize = b.len();
        let mut u: PMatrix<F> = self.identity(m);
        loop {
            let mut seen: Vec<(i64, usize)> = Vec::new();
            let mut clash: Option<(usize, usize)> = None;
            for i in 0..m {
                let (_, column) = self.popov_pivot(&mut b[i])?;
                if column < 0 {
                    continue;
                }
                if let Some((_, first)) = seen.iter().find(|(c, _)| *c == column) {
                    clash = Some((*first, i));
                    break;
                }
                seen.push((column, i));
            }
            let Some((first, second)) = clash else { break };
            let (low, high) = if self.popov_pivot(&mut b[first])?.0 <= self.popov_pivot(&mut b[second])?.0 {
                (first, second)
            } else {
                (second, first)
            };
            let (low_degree, column) = self.popov_pivot(&mut b[low])?;
            let column: usize = column as usize;
            let shift: usize = (self.popov_pivot(&mut b[high])?.0 - low_degree) as usize;
            let factor = k.neg(&k.mul(&b[high][column][0], &k.invert(&b[low][column][0])?));
            let mut q: Vec<Elem<F>> = vec![factor];
            q.extend(std::iter::repeat(k.zero()).take(shift));
            b[high] = self.combine(&b[high], &b[low], &q);
            u[high] = self.combine(&u[high], &u[low], &q);
        }
        for i in 0..m {
            let (_, column) = self.popov_pivot(&mut b[i])?;
            if column >= 0 && !k.is_one(&b[i][column as usize][0]) {
                let inverse = k.invert(&b[i][column as usize][0])?;
                b[i] = b[i].iter().map(|a| dup_mul_ground(a, &inverse, k)).collect();
                u[i] = u[i].iter().map(|a| dup_mul_ground(a, &inverse, k)).collect();
            }
        }
        let mut ended: bool = false;
        for _ in 0..64 * (m + 1) * (m + 1) {
            let mut changed: bool = false;
            for r in 0..m {
                let (degree, column) = self.popov_pivot(&mut b[r])?;
                if column < 0 {
                    continue;
                }
                let column: usize = column as usize;
                for i in 0..m {
                    if i != r {
                        if let Some(cleaned) = self.cleaned(&b[i][column])? {
                            b[i][column] = cleaned;
                        }
                    }
                    if i != r && !b[i][column].is_empty() && b[i][column].len() as i64 > degree {
                        let q = dup_neg(&dup_div(&b[i][column], &b[r][column], k)?.0, k);
                        b[i] = self.combine(&b[i], &b[r], &q);
                        u[i] = self.combine(&u[i], &u[r], &q);
                        changed = true;
                    }
                }
            }
            if !changed {
                ended = true;
                break;
            }
        }
        if !ended {
            return Err(PolyError::Arithmetic(
                "the reduction to the Popov form did not end".to_string(),
            ));
        }
        let columns: Vec<i64> = (0..m)
            .map(|i| Ok(self.popov_pivot(&mut b[i])?.1))
            .collect::<PolyResult<_>>()?;
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|i| (columns[*i] < 0, columns[*i]));
        let bo: PMatrix<F> = order.iter().map(|i| b[*i].clone()).collect();
        let uo: PMatrix<F> = order.iter().map(|i| u[*i].clone()).collect();
        Ok((self.matrix(&bo, ncols, x)?, self.matrix(&uo, m, x)?))
    }

    #[allow(clippy::type_complexity)]
    fn characteristic(&self, a: &ExprMatrix) -> PolyResult<(Vec<Vec<Elem<F>>>, Reduction<F>)> {
        let k = self.k();
        let n: usize = a.rows;
        let values: Vec<Vec<Elem<F>>> = (0..n)
            .map(|i| {
                a.row(i)
                    .iter()
                    .map(|e| self.field.element(e))
                    .collect::<PolyResult<_>>()
            })
            .collect::<PolyResult<_>>()?;
        let mut b: PMatrix<F> = Vec::new();
        for i in 0..n {
            let mut line: Vec<Vec<Elem<F>>> = Vec::new();
            for j in 0..n {
                let constant = k.neg(&values[i][j]);
                if i == j {
                    line.push(vec![k.one(), constant]);
                } else {
                    line.push(if k.is_zero(&constant) {
                        Vec::new()
                    } else {
                        vec![constant]
                    });
                }
            }
            b.push(line);
        }
        let reduction = self.reduce(b, n)?;
        Ok((values, reduction))
    }

    fn invariants(&self, a: &ExprMatrix) -> PolyResult<Vec<Coefficients>> {
        let (_, result) = self.characteristic(a)?;
        (0..a.rows)
            .filter(|i| result.s[*i][*i].len() > 1)
            .map(|i| result.s[i][i].iter().map(|c| self.field.expr(c)).collect())
            .collect()
    }

    fn multiplicities(&self, a: &ExprMatrix, factor: &[Basic]) -> PolyResult<Vec<usize>> {
        let k = self.k();
        let f = self.polynomial(factor)?;
        let (_, result) = self.characteristic(a)?;
        let mut found: Vec<usize> = Vec::new();
        for i in 0..a.rows {
            let mut s = result.s[i][i].clone();
            let mut exponent: usize = 0;
            while s.len() > 1 {
                let (quotient, remainder) = dup_div(&s, &f, k)?;
                if !remainder.is_empty() {
                    break;
                }
                s = quotient;
                exponent += 1;
            }
            if exponent > 0 {
                found.push(exponent);
            }
        }
        Ok(found)
    }

    fn frobenius(&self, a: &ExprMatrix) -> PolyResult<(ExprMatrix, ExprMatrix)> {
        let k = self.k();
        let n: usize = a.rows;
        let (values, result) = self.characteristic(a)?;
        let image = |v: &[Elem<F>]| -> Vec<Elem<F>> {
            values
                .iter()
                .map(|row| {
                    let mut total = k.zero();
                    for (x, y) in row.iter().zip(v.iter()) {
                        if !k.is_zero(x) && !k.is_zero(y) {
                            total = k.add(&total, &k.mul(x, y));
                        }
                    }
                    total
                })
                .collect()
        };
        let mut columns: Vec<Vec<Elem<F>>> = Vec::new();
        let mut frob: Vec<Vec<Elem<F>>> = vec![vec![k.zero(); n]; n];
        for i in 0..n {
            let s = &result.s[i][i];
            let degree: i64 = s.len() as i64 - 1;
            if degree < 1 {
                continue;
            }
            let degree: usize = degree as usize;
            let mut generator: Vec<Elem<F>> = vec![k.zero(); n];
            let top: usize = (0..n).map(|r| result.u_inverse[r][i].len()).max().unwrap_or(0);
            for kk in 0..top {
                generator = image(&generator);
                for r in 0..n {
                    let f = &result.u_inverse[r][i];
                    let position: i64 = kk as i64 - (top as i64 - f.len() as i64);
                    if position >= 0 {
                        generator[r] = k.add(&generator[r], &f[position as usize]);
                    }
                }
            }
            let start: usize = columns.len();
            let mut vector = generator;
            for kk in 0..degree {
                columns.push(vector.clone());
                vector = image(&vector);
                if kk > 0 {
                    frob[start + kk][start + kk - 1] = k.one();
                }
                frob[start + kk][start + degree - 1] = k.neg(&s[degree - kk]);
            }
        }
        if columns.len() != n {
            return Err(PolyError::Arithmetic(format!(
                "the degrees of the invariant factors do not add up to {}",
                n
            )));
        }
        let mut p: Vec<Basic> = Vec::new();
        for i in 0..n {
            for j in 0..n {
                p.push(self.field.expr(&columns[j][i])?);
            }
        }
        let f_entries: Vec<Basic> = frob
            .iter()
            .flatten()
            .map(|c| self.field.expr(c))
            .collect::<PolyResult<_>>()?;
        Ok((ExprMatrix::new(n, n, p)?, ExprMatrix::new(n, n, f_entries)?))
    }
}

// ---------------------------------------------------------------------------
// the integers and the Gaussian integers

type RingElem<E> = <<E as Euclidean>::D as Domain>::Elem;

/// A Euclidean ring of numbers (`ZZ`, `ZZ_I`): the Euclidean norm, and the
/// canonical remainder of the Hermite form (`_Euclidean`).
trait Euclidean: Sized {
    type D: Domain;

    fn domain(&self) -> &Self::D;

    fn norm(&self, a: &RingElem<Self>) -> Int;

    /// The quotient `q` with `a - q pivot` in the canonical set of remainders
    /// modulo the normalised `pivot` (`reduced`).
    fn reduced(&self, a: &RingElem<Self>, pivot: &RingElem<Self>) -> PolyResult<RingElem<Self>>;
}

/// `_Integers`.
struct Integers;

impl Euclidean for Integers {
    type D = IntegerRing;

    fn domain(&self) -> &IntegerRing {
        &ZZ
    }

    fn norm(&self, a: &Int) -> Int {
        abs(a)
    }

    fn reduced(&self, a: &Int, pivot: &Int) -> PolyResult<Int> {
        // the remainder in [0, pivot), the pivot being positive
        Ok(div_floor(a, pivot))
    }
}

/// `_GaussianIntegers`.
struct GaussianIntegers;

impl Euclidean for GaussianIntegers {
    type D = GaussianIntegerRing;

    fn domain(&self) -> &GaussianIntegerRing {
        &ZZ_I
    }

    fn norm(&self, a: &GaussianInteger) -> Int {
        &a.x * &a.x + &a.y * &a.y
    }

    fn reduced(&self, a: &GaussianInteger, pivot: &GaussianInteger) -> PolyResult<GaussianInteger> {
        // the quotient rounded to the nearest Gaussian integer (halves up): the remainder is pivot*z with z in the
        // box [-1/2, 1/2) x [-1/2, 1/2), one in each class modulo the pivot
        ZZ_I.quo(a, pivot)
    }
}

/// The Smith and Hermite forms over a Euclidean ring of numbers
/// (`_EuclideanForms`).
struct EuclideanForms<E: Euclidean> {
    ring: E,
}

impl<E: Euclidean> EuclideanForms<E> {
    fn rows(&self, m: &ExprMatrix) -> PolyResult<Vec<Vec<RingElem<E>>>> {
        (0..m.rows)
            .map(|i| {
                m.row(i)
                    .iter()
                    .map(|e| self.ring.domain().from_expr(&crate::core::function::expand_default(e)?))
                    .collect()
            })
            .collect()
    }

    fn matrix(&self, rows: &[Vec<RingElem<E>>], ncols: usize) -> PolyResult<ExprMatrix> {
        let entries: Vec<Basic> = rows
            .iter()
            .flatten()
            .map(|a| self.ring.domain().to_expr(a))
            .collect::<PolyResult<_>>()?;
        ExprMatrix::new(rows.len(), ncols, entries)
    }

    fn identity(&self, n: usize) -> Vec<Vec<RingElem<E>>> {
        let k: &E::D = self.ring.domain();
        (0..n)
            .map(|i| (0..n).map(|j| if i == j { k.one() } else { k.zero() }).collect())
            .collect()
    }

    /// Row `target` += `q` * row `source` (`add_row`).
    fn add_row(&self, matrix: &mut [Vec<RingElem<E>>], target: usize, source: usize, q: &RingElem<E>) {
        let k: &E::D = self.ring.domain();
        let row: Vec<RingElem<E>> = matrix[target]
            .iter()
            .zip(&matrix[source])
            .map(|(a, b)| {
                if k.is_zero(b) {
                    a.clone()
                } else {
                    k.add(a, &k.mul(q, b))
                }
            })
            .collect();
        matrix[target] = row;
    }

    /// Column `target` += `q` * column `source` (`add_column`).
    fn add_column(&self, matrix: &mut [Vec<RingElem<E>>], target: usize, source: usize, q: &RingElem<E>) {
        let k: &E::D = self.ring.domain();
        for row in matrix.iter_mut() {
            if !k.is_zero(&row[source]) {
                row[target] = k.add(&row[target], &k.mul(q, &row[source]));
            }
        }
    }

    /// Multiplies the row by a unit.
    fn scale_row(&self, row: &mut [RingElem<E>], unit: &RingElem<E>) {
        for a in row.iter_mut() {
            *a = self.ring.domain().mul(a, unit);
        }
    }

    fn smith(&self, given: &ExprMatrix) -> PolyResult<SmithDecomposition> {
        let k: &E::D = self.ring.domain();
        let mut b = self.rows(given)?;
        let (m, n) = given.shape();
        let (mut u, mut v) = (self.identity(m), self.identity(n));
        for t in 0..m.min(n) {
            let mut finished: bool = false;
            loop {
                // the entry of least norm of what remains, brought to the corner, divides its row and its column with
                // remainders; a remainder is a smaller entry: again
                let mut best: Option<(usize, usize, Int)> = None;
                for i in t..m {
                    for j in t..n {
                        if k.is_zero(&b[i][j]) {
                            continue;
                        }
                        let norm: Int = self.ring.norm(&b[i][j]);
                        if best.as_ref().map_or(true, |(_, _, least)| norm < *least) {
                            best = Some((i, j, norm));
                        }
                    }
                }
                let Some((i, j, _)) = best else {
                    finished = true;
                    break;
                };
                if i != t {
                    b.swap(t, i);
                    u.swap(t, i);
                }
                if j != t {
                    for row in b.iter_mut().chain(v.iter_mut()) {
                        row.swap(t, j);
                    }
                }
                let pivot: RingElem<E> = b[t][t].clone();
                let mut again: bool = false;
                for i in t + 1..m {
                    if !k.is_zero(&b[i][t]) {
                        let q = k.neg(&k.quo(&b[i][t], &pivot)?);
                        self.add_row(&mut b, i, t, &q);
                        self.add_row(&mut u, i, t, &q);
                        again = again || !k.is_zero(&b[i][t]);
                    }
                }
                for j in t + 1..n {
                    if !k.is_zero(&b[t][j]) {
                        let q = k.neg(&k.quo(&b[t][j], &pivot)?);
                        self.add_column(&mut b, j, t, &q);
                        self.add_column(&mut v, j, t, &q);
                        again = again || !k.is_zero(&b[t][j]);
                    }
                }
                if again {
                    continue;
                }
                // the pivot must divide what remains: otherwise bring an entry it does not divide into its row
                let mut culprit: Option<usize> = None;
                'search: for i in t + 1..m {
                    for j in t + 1..n {
                        if !k.is_zero(&k.rem(&b[i][j], &pivot)?) {
                            culprit = Some(i);
                            break 'search;
                        }
                    }
                }
                let Some(c) = culprit else { break };
                self.add_row(&mut b, t, c, &k.one());
                self.add_row(&mut u, t, c, &k.one());
            }
            if finished {
                break;
            }
            let unit: RingElem<E> = k.canonical_unit(&b[t][t]);
            if !k.is_one(&unit) {
                self.scale_row(&mut b[t], &unit);
                self.scale_row(&mut u[t], &unit);
            }
        }
        Ok(SmithDecomposition {
            s: self.matrix(&b, n)?,
            u: self.matrix(&u, m)?,
            v: self.matrix(&v, n)?,
        })
    }

    fn hermite(&self, given: &ExprMatrix) -> PolyResult<(ExprMatrix, ExprMatrix)> {
        let k: &E::D = self.ring.domain();
        let mut b = self.rows(given)?;
        let (m, ncols) = given.shape();
        let mut u = self.identity(m);
        let mut r: usize = 0;
        for column in 0..ncols {
            if r == m {
                break;
            }
            loop {
                // Euclid's algorithm down the column: the entry of least norm divides the others with remainders
                let mut best: Option<(usize, Int)> = None;
                for i in r..m {
                    if k.is_zero(&b[i][column]) {
                        continue;
                    }
                    let norm: Int = self.ring.norm(&b[i][column]);
                    if best.as_ref().map_or(true, |(_, least)| norm < *least) {
                        best = Some((i, norm));
                    }
                }
                let Some((i, _)) = best else { break };
                if i != r {
                    b.swap(r, i);
                    u.swap(r, i);
                }
                let mut again: bool = false;
                for i in r + 1..m {
                    if !k.is_zero(&b[i][column]) {
                        let q = k.neg(&k.quo(&b[i][column], &b[r][column])?);
                        self.add_row(&mut b, i, r, &q);
                        self.add_row(&mut u, i, r, &q);
                        again = again || !k.is_zero(&b[i][column]);
                    }
                }
                if !again {
                    break;
                }
            }
            if k.is_zero(&b[r][column]) {
                continue;
            }
            let unit: RingElem<E> = k.canonical_unit(&b[r][column]);
            if !k.is_one(&unit) {
                self.scale_row(&mut b[r], &unit);
                self.scale_row(&mut u[r], &unit);
            }
            for i in 0..r {
                if !k.is_zero(&b[i][column]) {
                    let q = self.ring.reduced(&b[i][column], &b[r][column])?;
                    if !k.is_zero(&q) {
                        let q = k.neg(&q);
                        self.add_row(&mut b, i, r, &q);
                        self.add_row(&mut u, i, r, &q);
                    }
                }
            }
            r += 1;
        }
        Ok((self.matrix(&b, ncols)?, self.matrix(&u, m)?))
    }
}

/// The forms over `ZZ` or `ZZ_I` (`_NumberForms`).
enum NumberForms {
    Integers(EuclideanForms<Integers>),
    Gaussian(EuclideanForms<GaussianIntegers>),
}

/// The forms over `ZZ`, or over `ZZ_I` when `I` is in the entries;
/// `ValueError` for an entry which is not an integer (a Gaussian integer)
/// (`_number_forms`).
fn number_forms(m: &ExprMatrix) -> PolyResult<NumberForms> {
    for e in &m.entries {
        if !crate::core::assumptions::is_number(e) {
            return Err(value_error(format!(
                "the entry {} is not a number: give the variable of the polynomials",
                e
            )));
        }
    }
    let i: Basic = Basic::imaginary_unit();
    Ok(if m.entries.iter().any(|e| e.has(&i)) {
        NumberForms::Gaussian(EuclideanForms { ring: GaussianIntegers })
    } else {
        NumberForms::Integers(EuclideanForms { ring: Integers })
    })
}

enum Forms {
    Gaussian(Worker<GaussianEntries>),
    Function(Worker<FunctionEntries>),
    Rational(Worker<RationalEntries>),
}

macro_rules! each {
    ($f:expr, |$w:ident| $body:expr) => {
        match $f {
            Forms::Gaussian($w) => $body,
            Forms::Function($w) => $body,
            Forms::Rational($w) => $body,
        }
    };
}

fn forms(coefficients: &[Basic]) -> PolyResult<Forms> {
    let kernels: Vec<Basic> = kernels_of(&[&ExprMatrix::new(1, coefficients.len(), coefficients.to_vec())?]);
    if let Some(g) = complex_lift(&kernels)? {
        return Ok(Forms::Gaussian(Worker::new(GaussianEntries::new(g), true)));
    }
    if !kernels.is_empty() {
        // kernels which are not symbols (sin(t), exp(t), pi) are indeterminates: every coefficient which the reductions
        // invert is submitted to the zero test of the structure theorem
        let lift: PolynomialLift = PolynomialLift::new(&kernels);
        let exact: bool = lift.exact;
        return Ok(Forms::Function(Worker::new(FunctionEntries::new(lift), exact)));
    }
    Ok(Forms::Rational(Worker::new(RationalEntries::new(), true)))
}

fn entry_coefficients(e: &Basic, x: &Basic) -> PolyResult<Coefficients> {
    let expanded: Basic = crate::core::function::expand_default(e)?;
    if expanded == int(0) {
        Ok(vec![int(0)])
    } else {
        coefficients_of(&expanded, x)
    }
}

fn polynomial_expr(coefficients: &[Basic], x: &Basic) -> R {
    let degree: i64 = coefficients.len() as i64 - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in coefficients.iter().enumerate() {
        terms.push(crate::core::mul::mul(&[
            c.clone(),
            crate::core::power::pow(x, &int(degree - k as i64))?,
        ])?);
    }
    crate::core::add::add(&terms)
}

fn polynomial_rows(m: &ExprMatrix, x: &Basic) -> PolyResult<(PolynomialRows, Vec<Basic>)> {
    let rows: PolynomialRows = (0..m.rows)
        .map(|i| m.row(i).iter().map(|e| entry_coefficients(e, x)).collect())
        .collect::<PolyResult<_>>()?;
    let flat: Vec<Basic> = rows.iter().flatten().flatten().cloned().collect();
    Ok((rows, flat))
}

/// The Smith normal form over `K[x]` of a matrix whose entries are polynomials
/// in `x`, with `S = U M V`; `ValueError` for an entry which is not a polynomial
/// in `x`.
///
/// Without `x` the entries must be integers, and the form is the one over the
/// integers: `U` and `V` have integer entries and the determinants `1` or `-1`,
/// the invariants are positive. With `I` in the entries they must be Gaussian
/// integers `a + b*I`, and the form is over the Gaussian integers, each
/// invariant the associate (the product by `1`, `I`, `-1` or `-I`) with a
/// positive real part and a nonnegative imaginary part. `ValueError` for an
/// entry which is not such a number (`smith_normal_form`).
pub fn smith_normal_form(m: &ExprMatrix, x: Option<&Basic>) -> PolyResult<SmithDecomposition> {
    if let Some(digits) = crate::matrices::linalg::float_precision(&[m]) {
        use crate::matrices::linalg::{approximate_matrix, exact_matrix};
        let exact: SmithDecomposition = smith_normal_form(&exact_matrix(m), x)?;
        return Ok(SmithDecomposition {
            s: approximate_matrix(&exact.s, digits)?,
            u: approximate_matrix(&exact.u, digits)?,
            v: approximate_matrix(&exact.v, digits)?,
        });
    }
    let Some(x) = x else {
        return match number_forms(m)? {
            NumberForms::Integers(f) => f.smith(m),
            NumberForms::Gaussian(f) => f.smith(m),
        };
    };
    let (rows, flat) = polynomial_rows(m, x)?;
    each!(forms(&flat)?, |w| w.smith(&rows, m.cols, x))
}

/// The Hermite normal form `H = U M` over `K[x]` of a matrix whose entries are
/// polynomials in `x`.
///
/// Without `x` the entries must be integers (Gaussian integers), and the form
/// is the one over the integers (the Gaussian integers), of the lattice spanned
/// by the rows: the pivots are positive (their real parts positive, their
/// imaginary parts nonnegative) and the entries above a pivot `p` are in
/// `[0, p)` (of the form `p*z` with the real and imaginary parts of `z` in
/// `[-1/2, 1/2)`); `U` has integer entries and the determinant `1` or `-1` (a
/// unit) (`hermite_normal_form`).
pub fn hermite_normal_form(m: &ExprMatrix, x: Option<&Basic>) -> PolyResult<(ExprMatrix, ExprMatrix)> {
    if let Some(digits) = crate::matrices::linalg::float_precision(&[m]) {
        return crate::matrices::linalg::approximate_pair(
            &hermite_normal_form(&crate::matrices::linalg::exact_matrix(m), x)?,
            digits,
        );
    }
    let Some(x) = x else {
        return match number_forms(m)? {
            NumberForms::Integers(f) => f.hermite(m),
            NumberForms::Gaussian(f) => f.hermite(m),
        };
    };
    let (rows, flat) = polynomial_rows(m, x)?;
    let (h, u, _) = each!(forms(&flat)?, |w| w.hermite(&rows, m.cols, x))?;
    Ok((h, u))
}

/// The Popov form `P = U M` (`popov_form`).
pub fn popov_form(m: &ExprMatrix, x: &Basic) -> PolyResult<(ExprMatrix, ExprMatrix)> {
    if let Some(digits) = crate::matrices::linalg::float_precision(&[m]) {
        return crate::matrices::linalg::approximate_pair(
            &popov_form(&crate::matrices::linalg::exact_matrix(m), x)?,
            digits,
        );
    }
    let (rows, flat) = polynomial_rows(m, x)?;
    each!(forms(&flat)?, |w| w.popov(&rows, m.cols, x))
}

/// The rank over the rational functions (`polynomial_matrix_rank`).
pub fn polynomial_matrix_rank(m: &ExprMatrix, x: &Basic) -> PolyResult<usize> {
    let m: &ExprMatrix = &crate::matrices::linalg::exact_matrix(m);
    let (rows, flat) = polynomial_rows(m, x)?;
    Ok(each!(forms(&flat)?, |w| w.hermite(&rows, m.cols, x))?.2.len())
}

/// Whether a square matrix of polynomials in `x` has an inverse with
/// polynomial entries: its Hermite form is the identity (its determinant is a
/// nonzero element of the field). Without `x`, whether a matrix of integers
/// (Gaussian integers) has an inverse with integer (Gaussian integer) entries:
/// its determinant is `1` or `-1` (`I` or `-I`) (`is_unimodular`).
pub fn is_unimodular(m: &ExprMatrix, x: Option<&Basic>) -> PolyResult<bool> {
    let n: usize = square(m)?;
    Ok(hermite_normal_form(&crate::matrices::linalg::exact_matrix(m), x)?.0 == ExprMatrix::eye(n))
}

/// The invariant factors of `x I - A` (`invariant_factors`).
pub fn invariant_factors(a: &ExprMatrix, x: &Basic) -> PolyResult<Vec<Basic>> {
    if let Some(digits) = crate::matrices::linalg::float_precision(&[a]) {
        return invariant_factors(&crate::matrices::linalg::exact_matrix(a), x)?
            .iter()
            .map(|f| crate::matrices::linalg::approximate(f, digits))
            .collect();
    }
    square(a)?;
    let found: Vec<Coefficients> = each!(forms(&a.entries)?, |w| w.invariants(a))?;
    found.iter().map(|f| polynomial_expr(f, x)).collect()
}

/// The minimal polynomial (`matrix_minimal_polynomial`).
pub fn matrix_minimal_polynomial(a: &ExprMatrix, x: &Basic) -> R {
    let factors: Vec<Basic> = invariant_factors(a, x)?;
    Ok(factors.last().cloned().unwrap_or_else(|| int(1)))
}

/// The companion matrix of `p` (`companion_matrix`).
pub fn companion_matrix(p: &Basic, x: &Basic) -> PolyResult<ExprMatrix> {
    let cs: Vec<Basic> = coefficients_of(p, x)?;
    let n: usize = cs.len() - 1;
    if n < 1 {
        return Err(value_error(format!(
            "{} is not a polynomial of positive degree in {}",
            p, x
        )));
    }
    let leading: Basic = cs[0].clone();
    let mut entries: Vec<Basic> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if j == n - 1 {
                entries.push(crate::core::mul::div(&crate::core::mul::neg(&cs[n - i])?, &leading)?);
            } else {
                entries.push(int(if i == j + 1 { 1 } else { 0 }));
            }
        }
    }
    ExprMatrix::new(n, n, entries)
}

/// `(P, F)` with `F = P**-1 A P` the Frobenius form (`frobenius_form`).
pub fn frobenius_form(a: &ExprMatrix) -> PolyResult<(ExprMatrix, ExprMatrix)> {
    if let Some(digits) = crate::matrices::linalg::float_precision(&[a]) {
        return crate::matrices::linalg::approximate_pair(
            &frobenius_form(&crate::matrices::linalg::exact_matrix(a))?,
            digits,
        );
    }
    square(a)?;
    each!(forms(&a.entries)?, |w| w.frobenius(a))
}

/// The elementary divisors `(factor, exponent)` (`elementary_divisors`).
///
/// Entries with functions of one argument (sines and cosines of its integer
/// multiples, exponentials, hyperbolic functions), `pi` and `E` (independent, by
/// Schanuel's conjecture) or radicals of a parameter: the divisors over the
/// field of the rational functions of these kernels, computed over the rational
/// functions of new symbols (`tan(h/2)`, `exp(h)`, `t` with `t**2 = a`: see
/// [`eigen`](super::eigen)), monic, written back. That field must be the field
/// of the kernels: `NotImplementedError` when it is an extension of it (`cos(t)`
/// with `cos(2*t)`, where `cos(t)` is not a rational function of `cos(2*t)`),
/// since the factors there may not be those over the field of the entries.
pub fn elementary_divisors(a: &ExprMatrix, x: &Basic) -> PolyResult<Vec<(Basic, usize)>> {
    if let Some(digits) = crate::matrices::linalg::float_precision(&[a]) {
        // monic: the integer coefficients of the exact factors mean nothing for floats
        let mut monic: Vec<(Basic, usize)> = Vec::new();
        for (f, k) in elementary_divisors(&crate::matrices::linalg::exact_matrix(a), x)? {
            let cs: Vec<Basic> = coefficients_of(&f, x)?;
            let scaled: Vec<Basic> = cs
                .iter()
                .map(|c| crate::core::mul::div(c, &cs[0]))
                .collect::<PolyResult<_>>()?;
            monic.push((
                crate::matrices::linalg::approximate(&polynomial_expr(&scaled, x)?, digits)?,
                k,
            ));
        }
        return Ok(monic);
    }
    square(a)?;
    if let Some(transform) = transform(a, false)? {
        // functions of one argument, pi, E, radicals of a parameter: over the isomorphic field of rational functions of
        // new symbols (eigen::transform), made monic (a polynomial in u = tan(h/2) is a rational function of cos(h) and
        // sin(h)) and written back
        if !transform.isomorphic {
            return Err(PolyError::NotImplemented(format!(
                "the elementary divisors of {} over the field of the kernels of its entries: the field of the computation would be an extension of it",
                a.repr()
            )));
        }
        let mut divisors: Vec<(Basic, usize)> = Vec::new();
        for (f, k) in elementary_divisors(&transform.matrix, x)? {
            let cs: Vec<Basic> = coefficients_of(&f, x)?;
            let mut written: Vec<Basic> = vec![int(1)];
            for c in &cs[1..] {
                written.push(transform.back(&normal(&crate::core::mul::div(c, &cs[0])?)?)?);
            }
            divisors.push((polynomial_expr(&written, x)?, k));
        }
        return Ok(divisors);
    }
    let unknown: Basic = fresh_symbol_pub(a);
    let (_, factors) = characteristic_factors_of_roots(a, &unknown, true)?;
    let f = forms(&a.entries)?;
    let mut result: Vec<(Basic, usize)> = Vec::new();
    for (factor, _) in &factors {
        let cs: Vec<Basic> = coefficients_of(factor, &unknown)?;
        let mut exponents: Vec<usize> = each!(&f, |w| w.multiplicities(a, &cs))?;
        exponents.sort();
        for exponent in exponents {
            result.push((crate::core::subs::subs(factor, &unknown, x)?, exponent));
        }
    }
    Ok(result)
}

/// Whether `A` and `B` are similar (`is_similar`).
pub fn is_similar(a: &ExprMatrix, b: &ExprMatrix) -> PolyResult<bool> {
    if square(a)? != square(b)? {
        return Ok(false);
    }
    let (a, b): (&ExprMatrix, &ExprMatrix) = (
        &crate::matrices::linalg::exact_matrix(a),
        &crate::matrices::linalg::exact_matrix(b),
    );
    let mut all: Vec<Basic> = a.entries.clone();
    all.extend(b.entries.iter().cloned());
    let f = forms(&all)?;
    let (first, second) = (each!(&f, |w| w.invariants(a))?, each!(&f, |w| w.invariants(b))?);
    if first.len() != second.len() {
        return Ok(false);
    }
    for (p, q) in first.iter().zip(&second) {
        if !each!(&f, |w| w.same(p, q))? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, cols: usize, values: &[i64]) -> ExprMatrix {
        ExprMatrix::new(rows, cols, values.iter().map(|v| int(*v)).collect()).unwrap()
    }

    #[test]
    fn forms_over_the_integers() {
        let m = matrix(3, 3, &[2, 4, 4, -6, 6, 12, 10, -4, -16]);
        let d = smith_normal_form(&m, None).unwrap();
        assert_eq!(d.invariants(), vec![int(2), int(6), int(12)]);
        assert_eq!(d.u.matmul(&m).unwrap().matmul(&d.v).unwrap(), d.s);
        let (h, u) = hermite_normal_form(&matrix(2, 2, &[4, 6, 6, 4]), None).unwrap();
        assert_eq!((h, u), (matrix(2, 2, &[2, 8, 0, 10]), matrix(2, 2, &[2, -1, 3, -2])));
        assert!(is_unimodular(&matrix(2, 2, &[2, 3, 1, 2]), None).unwrap());
        assert!(!is_unimodular(&matrix(2, 2, &[2, 0, 0, 1]), None).unwrap());
    }

    #[test]
    fn remainders_of_the_gaussian_integers() {
        // 2 - 5*I = (13 + 9*I)*z with z in the box: already reduced
        let (a, p) = (GaussianInteger::from_i64(2, -5), GaussianInteger::from_i64(13, 9));
        assert_eq!(GaussianIntegers.reduced(&a, &p).unwrap(), ZZ_I.zero());
        // the remainder modulo 10 in [0, 10)
        assert_eq!(Integers.reduced(&Int::from(-2), &Int::from(10)).unwrap(), Int::from(-1));
    }
}
