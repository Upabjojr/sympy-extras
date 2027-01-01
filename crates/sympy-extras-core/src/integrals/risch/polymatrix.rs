//! Matrices over the field of the Risch algorithm, ported from
//! `sympy_extras.integrals.risch.polymatrix`: [`FieldMatrix`], an
//! immutable dense matrix of [`RationalFunction`] elements with the
//! operations the parametric problems use (joins, products, the reduced
//! row echelon form and the nullspace by Gauss–Jordan elimination over the
//! field). It takes the place of SymPy's `PolyMatrix`.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{value_error, PolyError, PolyResult};

use super::tower::RationalFunction;

/// The nonzero entries of a row by their columns.
pub(super) type SparseRow = BTreeMap<usize, RationalFunction>;

/// An immutable `rows x cols` matrix over the field of the tower, stored
/// row by row (`FieldMatrix`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FieldMatrix {
    pub rows: usize,
    pub cols: usize,
    entries: Vec<RationalFunction>,
}

impl std::fmt::Display for FieldMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.rows == 0 {
            return write!(f, "FieldMatrix({}, {}, [])", self.rows, self.cols);
        }
        let rows: Vec<String> = (0..self.rows)
            .map(|i| {
                let row: Vec<String> = (0..self.cols)
                    .map(|j| self.entries[i * self.cols + j].to_string())
                    .collect();
                format!("[{}]", row.join(", "))
            })
            .collect();
        write!(f, "FieldMatrix([{}])", rows.join(", "))
    }
}

fn shapes(message: &str, a: &FieldMatrix, b: &FieldMatrix) -> PolyError {
    value_error(format!(
        "{} of shapes ({}, {}) and ({}, {})",
        message, a.rows, a.cols, b.rows, b.cols
    ))
}

impl FieldMatrix {
    pub fn new(rows: usize, cols: usize, entries: Vec<RationalFunction>) -> PolyResult<FieldMatrix> {
        if entries.len() != rows * cols {
            return Err(value_error(format!(
                "{} entries for a {}x{} matrix",
                entries.len(),
                rows,
                cols
            )));
        }
        Ok(FieldMatrix { rows, cols, entries })
    }

    pub fn from_function(rows: usize, cols: usize, f: impl Fn(usize, usize) -> RationalFunction) -> FieldMatrix {
        let entries: Vec<RationalFunction> = (0..rows)
            .flat_map(|i| (0..cols).map(move |j| (i, j)))
            .map(|(i, j)| f(i, j))
            .collect();
        FieldMatrix { rows, cols, entries }
    }

    /// The matrix of a list of rows (`cols` for an empty list).
    pub fn from_rows(rows: &[Vec<RationalFunction>], cols: usize) -> PolyResult<FieldMatrix> {
        if rows.is_empty() {
            return FieldMatrix::new(0, cols, Vec::new());
        }
        let n: usize = rows[0].len();
        if rows.iter().any(|r| r.len() != n) {
            return Err(value_error("rows of different lengths".to_string()));
        }
        FieldMatrix::new(rows.len(), n, rows.iter().flatten().cloned().collect())
    }

    pub fn row_vector(entries: &[RationalFunction]) -> FieldMatrix {
        FieldMatrix {
            rows: 1,
            cols: entries.len(),
            entries: entries.to_vec(),
        }
    }

    pub fn column(entries: &[RationalFunction]) -> FieldMatrix {
        FieldMatrix {
            rows: entries.len(),
            cols: 1,
            entries: entries.to_vec(),
        }
    }

    pub fn zeros(m: usize, n: usize) -> FieldMatrix {
        FieldMatrix {
            rows: m,
            cols: n,
            entries: vec![RationalFunction::zero(); m * n],
        }
    }

    pub fn eye(n: usize) -> FieldMatrix {
        FieldMatrix::from_function(n, n, |i, j| {
            if i == j {
                RationalFunction::one()
            } else {
                RationalFunction::zero()
            }
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn flat(&self) -> &[RationalFunction] {
        &self.entries
    }

    /// The entry `(i, j)`, negative indices from the end (`entry`).
    pub fn entry(&self, i: i64, j: i64) -> PolyResult<&RationalFunction> {
        let r: i64 = if i < 0 { i + self.rows as i64 } else { i };
        let c: i64 = if j < 0 { j + self.cols as i64 } else { j };
        if !(0 <= r && r < self.rows as i64 && 0 <= c && c < self.cols as i64) {
            return Err(PolyError::Index(format!("index ({}, {}) out of range", i, j)));
        }
        Ok(&self.entries[r as usize * self.cols + c as usize])
    }

    fn at(&self, i: usize, j: usize) -> &RationalFunction {
        &self.entries[i * self.cols + j]
    }

    /// The `k`-th entry in the order of the rows.
    pub fn element(&self, k: usize) -> &RationalFunction {
        &self.entries[k]
    }

    /// The submatrix of the given rows and columns (`__getitem__` with
    /// slices).
    pub fn submatrix(&self, rows: &[usize], cols: &[usize]) -> FieldMatrix {
        let entries: Vec<RationalFunction> = rows
            .iter()
            .flat_map(|r| cols.iter().map(move |c| self.at(*r, *c).clone()))
            .collect();
        FieldMatrix {
            rows: rows.len(),
            cols: cols.len(),
            entries,
        }
    }

    pub fn row(&self, i: usize) -> FieldMatrix {
        self.submatrix(&[i], &(0..self.cols).collect::<Vec<usize>>())
    }

    pub fn col(&self, j: usize) -> FieldMatrix {
        self.submatrix(&(0..self.rows).collect::<Vec<usize>>(), &[j])
    }

    pub fn neg(&self) -> FieldMatrix {
        FieldMatrix {
            rows: self.rows,
            cols: self.cols,
            entries: self.entries.iter().map(|e| e.neg()).collect(),
        }
    }

    pub fn add(&self, other: &FieldMatrix) -> PolyResult<FieldMatrix> {
        if self.shape() != other.shape() {
            return Err(shapes("matrices", self, other));
        }
        let entries: Vec<RationalFunction> = self
            .entries
            .iter()
            .zip(&other.entries)
            .map(|(a, b)| a.add(b))
            .collect::<PolyResult<_>>()?;
        FieldMatrix::new(self.rows, self.cols, entries)
    }

    pub fn sub(&self, other: &FieldMatrix) -> PolyResult<FieldMatrix> {
        if self.shape() != other.shape() {
            return Err(shapes("matrices", self, other));
        }
        let entries: Vec<RationalFunction> = self
            .entries
            .iter()
            .zip(&other.entries)
            .map(|(a, b)| a.sub(b))
            .collect::<PolyResult<_>>()?;
        FieldMatrix::new(self.rows, self.cols, entries)
    }

    /// The matrix product.
    pub fn mul(&self, other: &FieldMatrix) -> PolyResult<FieldMatrix> {
        if self.cols != other.rows {
            return Err(shapes("matrices", self, other));
        }
        let mut entries: Vec<RationalFunction> = Vec::with_capacity(self.rows * other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut total: RationalFunction = RationalFunction::zero();
                for k in 0..self.cols {
                    let a: &RationalFunction = self.at(i, k);
                    if !a.is_zero() {
                        let b: &RationalFunction = other.at(k, j);
                        if !b.is_zero() {
                            total = total.add(&a.mul(b)?)?;
                        }
                    }
                }
                entries.push(total);
            }
        }
        FieldMatrix::new(self.rows, other.cols, entries)
    }

    /// The product by a scalar.
    pub fn scale(&self, c: &RationalFunction) -> PolyResult<FieldMatrix> {
        let entries: Vec<RationalFunction> = self.entries.iter().map(|e| e.mul(c)).collect::<PolyResult<_>>()?;
        FieldMatrix::new(self.rows, self.cols, entries)
    }

    pub fn div(&self, c: &RationalFunction) -> PolyResult<FieldMatrix> {
        self.scale(&c.invert()?)
    }

    pub fn row_join(&self, other: &FieldMatrix) -> PolyResult<FieldMatrix> {
        if self.rows != other.rows {
            if self.is_empty() && self.cols == 0 {
                return Ok(other.clone());
            }
            return Err(shapes("row_join", self, other));
        }
        let mut entries: Vec<RationalFunction> = Vec::with_capacity(self.len() + other.len());
        for i in 0..self.rows {
            entries.extend_from_slice(&self.entries[i * self.cols..(i + 1) * self.cols]);
            entries.extend_from_slice(&other.entries[i * other.cols..(i + 1) * other.cols]);
        }
        FieldMatrix::new(self.rows, self.cols + other.cols, entries)
    }

    /// The blocks side by side, built at once: a [`FieldMatrix::row_join`] of
    /// one column at a time copies the whole matrix each time (`hstack`).
    pub fn hstack(blocks: &[&FieldMatrix]) -> PolyResult<FieldMatrix> {
        let Some(first) = blocks.first() else {
            return Err(value_error("hstack of no blocks".to_string()));
        };
        let rows: usize = first.rows;
        if blocks.iter().any(|block| block.rows != rows) {
            let shapes: Vec<String> = blocks.iter().map(|b| format!("({}, {})", b.rows, b.cols)).collect();
            return Err(value_error(format!("hstack of {}", shapes.join(", "))));
        }
        let cols: usize = blocks.iter().map(|block| block.cols).sum();
        let mut entries: Vec<RationalFunction> = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for block in blocks {
                entries.extend_from_slice(&block.entries[i * block.cols..(i + 1) * block.cols]);
            }
        }
        FieldMatrix::new(rows, cols, entries)
    }

    pub fn col_join(&self, other: &FieldMatrix) -> PolyResult<FieldMatrix> {
        if self.cols != other.cols {
            if self.is_empty() && self.rows == 0 {
                return Ok(other.clone());
            }
            return Err(shapes("col_join", self, other));
        }
        let mut entries: Vec<RationalFunction> = self.entries.clone();
        entries.extend_from_slice(&other.entries);
        FieldMatrix::new(self.rows + other.rows, self.cols, entries)
    }

    pub fn applyfunc(&self, f: impl Fn(&RationalFunction) -> PolyResult<RationalFunction>) -> PolyResult<FieldMatrix> {
        let entries: Vec<RationalFunction> = self.entries.iter().map(f).collect::<PolyResult<_>>()?;
        FieldMatrix::new(self.rows, self.cols, entries)
    }

    pub fn transpose(&self) -> FieldMatrix {
        let entries: Vec<RationalFunction> = (0..self.cols)
            .flat_map(|j| (0..self.rows).map(move |i| (i, j)))
            .map(|(i, j)| self.at(i, j).clone())
            .collect();
        FieldMatrix {
            rows: self.cols,
            cols: self.rows,
            entries,
        }
    }

    /// The nonzero rows of the reduced row echelon form (of a row echelon
    /// form with pivots 1 when not `reduced`: the entries above the pivots are
    /// left), as maps from the columns to the nonzero entries, in the order of
    /// their pivot columns, and the pivot columns: Gauss–Jordan elimination on
    /// sparse rows, the pivot of a column taken in the sparsest row which has
    /// not been a pivot row (the reduced form does not depend on the choice).
    /// The relation matrices of the parametric problems are large and sparse
    /// (1691 x 1697 with 2966 nonzero entries for `erf(x)*erf(2*x)`)
    /// (`_reduced_rows`).
    fn echelon_rows(&self, reduced: bool) -> PolyResult<(Vec<SparseRow>, Vec<usize>)> {
        let mut rows: Vec<SparseRow> = Vec::with_capacity(self.rows);
        let mut columns: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); self.cols];
        for i in 0..self.rows {
            let mut row: SparseRow = SparseRow::new();
            for (j, column) in columns.iter_mut().enumerate() {
                let e: &RationalFunction = self.at(i, j);
                if !e.is_zero() {
                    row.insert(j, e.clone());
                    column.insert(i);
                }
            }
            rows.push(row);
        }
        let mut used: Vec<bool> = vec![false; self.rows];
        let mut pivots: Vec<usize> = Vec::new();
        let mut pivot_rows: Vec<usize> = Vec::new();
        for c in 0..self.cols {
            if pivots.len() == self.rows {
                break;
            }
            // (the sparsest row, then the one whose other entries start last)
            let first_other = |i: usize| -> usize { rows[i].keys().copied().find(|j| *j != c).unwrap_or(self.cols) };
            let Some(p) = columns[c]
                .iter()
                .copied()
                .filter(|i| !used[*i])
                .min_by_key(|i| (rows[*i].len(), std::cmp::Reverse(first_other(*i)), *i))
            else {
                continue;
            };
            used[p] = true;
            let mut pivot: SparseRow = std::mem::take(&mut rows[p]);
            let inverse: RationalFunction = pivot[&c].invert()?;
            for e in pivot.values_mut() {
                *e = e.mul(&inverse)?;
            }
            let targets: Vec<usize> = columns[c].iter().copied().collect();
            for i in targets {
                if i == p || (used[i] && !reduced) {
                    continue;
                }
                let row: &mut SparseRow = &mut rows[i];
                let factor: RationalFunction = row[&c].clone();
                for (j, b) in &pivot {
                    let product: RationalFunction = factor.mul(b)?;
                    let entry: RationalFunction = match row.get(j) {
                        None => product.neg(),
                        Some(value) => value.sub(&product)?,
                    };
                    if !entry.is_zero() {
                        row.insert(*j, entry);
                        columns[*j].insert(i);
                    } else if row.remove(j).is_some() {
                        columns[*j].remove(&i);
                    }
                }
            }
            rows[p] = pivot;
            pivots.push(c);
            pivot_rows.push(p);
        }
        let found: Vec<SparseRow> = pivot_rows.iter().map(|p| std::mem::take(&mut rows[*p])).collect();
        Ok((found, pivots))
    }

    /// The nonzero rows of the reduced row echelon form, sparse (maps from the
    /// columns to the nonzero entries, in the order of their pivot columns), and
    /// the pivot columns: a basis of the row space whose row with the pivot `p` is
    /// zero before the column `p` (`reduced_rows`).
    pub(super) fn reduced_rows(&self) -> PolyResult<(Vec<SparseRow>, Vec<usize>)> {
        self.echelon_rows(true)
    }

    /// The reduced row echelon form and the pivot columns (Gauss–Jordan
    /// elimination over the field).
    pub fn rref(&self) -> PolyResult<(FieldMatrix, Vec<usize>)> {
        let (reduced, pivots) = self.reduced_rows()?;
        let mut entries: Vec<RationalFunction> = vec![RationalFunction::zero(); self.len()];
        for (k, row) in reduced.into_iter().enumerate() {
            for (j, e) in row {
                entries[k * self.cols + j] = e;
            }
        }
        Ok((FieldMatrix::new(self.rows, self.cols, entries)?, pivots))
    }

    /// A basis of the column vectors `v` with `M v = 0`: one for each
    /// column without a pivot, `1` there (SymPy's basis).
    ///
    /// By back substitution in a row echelon form: the reduced form of a banded
    /// matrix is dense (1691 rows of up to 1691 entries made from two each).
    pub fn nullspace(&self) -> PolyResult<Vec<FieldMatrix>> {
        let (echelon, pivots) = self.echelon_rows(false)?;
        // the rows with an entry in each column, off their pivots: the rows a
        // value of the column reaches (the row k has its entries off its pivot
        // in the columns of the pivots of the rows after it, and in the free
        // columns)
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); self.cols];
        let mut is_pivot: Vec<bool> = vec![false; self.cols];
        for (k, (c, row)) in pivots.iter().zip(&echelon).enumerate() {
            is_pivot[*c] = true;
            for j in row.keys().filter(|j| *j != c) {
                users[*j].push(k);
            }
        }
        let mut basis: Vec<FieldMatrix> = Vec::new();
        for free in (0..self.cols).filter(|j| !is_pivot[*j]) {
            let mut solution: SparseRow = SparseRow::from([(free, RationalFunction::one())]);
            // the rows reached, the last first: a row is reached from the rows
            // after it only, which are done before it
            let mut waiting: BTreeSet<usize> = users[free].iter().copied().collect();
            while let Some(k) = waiting.pop_last() {
                let c: usize = pivots[k];
                let mut total: RationalFunction = RationalFunction::zero();
                for (j, e) in echelon[k].iter().filter(|(j, _)| **j != c) {
                    if let Some(value) = solution.get(j) {
                        total = total.add(&e.mul(value)?)?;
                    }
                }
                if total.is_zero() {
                    continue;
                }
                solution.insert(c, total.neg());
                waiting.extend(users[c].iter().copied());
            }
            let mut v: Vec<RationalFunction> = vec![RationalFunction::zero(); self.cols];
            for (j, e) in solution {
                v[j] = e;
            }
            basis.push(FieldMatrix::new(self.cols, 1, v)?);
        }
        Ok(basis)
    }

    pub fn rank(&self) -> PolyResult<usize> {
        Ok(self.rref()?.1.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::Int;

    fn number(n: i64) -> RationalFunction {
        RationalFunction::from_int(&Int::from(n))
    }

    fn matrix(rows: &[&[i64]]) -> FieldMatrix {
        FieldMatrix::from_function(rows.len(), rows[0].len(), |i, j| number(rows[i][j]))
    }

    #[test]
    fn the_reduced_form_does_not_depend_on_the_pivot_rows() {
        let m: FieldMatrix = matrix(&[&[2, 4, 0, 2], &[1, 2, 1, 0], &[3, 6, 1, 2]]);
        let (reduced, pivots) = m.rref().unwrap();
        assert_eq!(pivots, vec![0, 2]);
        assert_eq!(reduced, matrix(&[&[1, 2, 0, 1], &[0, 0, 1, -1], &[0, 0, 0, 0]]));
        let basis: Vec<FieldMatrix> = m.nullspace().unwrap();
        assert_eq!(
            basis,
            vec![matrix(&[&[-2], &[1], &[0], &[0]]), matrix(&[&[-1], &[0], &[1], &[1]])]
        );
    }

    /// A thousand rows with two entries each: the reduced form is dense, and
    /// the elimination on dense rows took minutes.
    #[test]
    fn the_nullspace_of_a_banded_matrix() {
        let n: usize = 1000;
        let m: FieldMatrix =
            FieldMatrix::from_function(n, n + 2, |i, j| number(if j == i { -1 } else { i64::from(j == i + 1) }));
        let basis: Vec<FieldMatrix> = m.nullspace().unwrap();
        assert_eq!(basis.len(), 2);
        assert!(basis[0].flat()[..=n].iter().all(|e| *e == number(1)));
        assert!(basis[0].element(n + 1).is_zero());
        assert!(basis[1].flat()[..=n].iter().all(|e| e.is_zero()));
    }

    #[test]
    fn blocks_side_by_side() {
        let (eye, column) = (FieldMatrix::eye(2), matrix(&[&[3], &[4]]));
        let joined: FieldMatrix = FieldMatrix::hstack(&[&eye, &column, &FieldMatrix::zeros(2, 1)]).unwrap();
        assert_eq!(joined, matrix(&[&[1, 0, 3, 0], &[0, 1, 4, 0]]));
        assert!(FieldMatrix::hstack(&[]).is_err());
        assert!(FieldMatrix::hstack(&[&eye, &FieldMatrix::eye(3)]).is_err());
    }
}
