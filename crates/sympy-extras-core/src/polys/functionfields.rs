//! Port of `sympy_extras/polys/functionfields.py`: the algebraic function
//! fields `K(x)[y]/(F)` (arithmetic of their [`Element`]s), integral bases
//! by Trager's algorithm (the trace radical and its idealizer, as
//! polynomial linear algebra over `K[x]`), the local integral bases at
//! infinity and the bases normal at infinity.
//!
//! The linear algebra of Trager's algorithm is done modulo `Q` (the square
//! factors of the discriminant) or `Q d`, `d` the denominator of the
//! current order, since `Q V` is contained in the trace radical `J`:
//! Hermite normal forms modulo a polynomial (Domich, Kannan and Trotter),
//! by Gaussian elimination over `K[x]/(Q)` with dynamic evaluation (`Q` is
//! squarefree) and the Chinese remainder theorem, every entry kept reduced
//! modulo `Q` (no Euclidean remainder sequences on whole rows, whose
//! rational coefficients swell). The first order is `K[x][c y]` with `c`
//! the least divisor of the leading coefficient `a_n` that makes `c y`
//! integral, and a square factor of the discriminant is dropped as soon as
//! a step does not enlarge the order there (Trager's criterion holds factor
//! by factor). The basis returned is in Hermite normal form, which the
//! module determines: the result does not depend on the choices made along
//! the way.
//!
//! [`FunctionField`] is generic in its field of constants `K` (`QQ`, a
//! number field, the rational functions of parameters). An [`Element`]
//! holds its coordinates only; the arithmetic is on the field. The caches
//! of the Python class (the derivative of `Y`, the power traces, the
//! bases) are kept; the cache of the inverses of the basis matrices, by
//! the identity of the lists, is not (it only saves time).
//!
//! [`Element::as_expr`] expands with the guarded default `expand` of the
//! core ([`expand_default`]).

// the matrix algorithms index rows and columns as the Python module does
#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::core::add::add;
use crate::core::basic::{Basic, Head};
use crate::core::expr::is_integer_class;
use crate::core::function::expand_default;
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::error::{value_error, zero_division, PolyResult};
use crate::numbers::*;

use super::densearith::dup_div;
use super::densebasic::{dup_degree, dup_from_dict, dup_strip};
use super::domains::domain::Domain;
use super::domains::fractionfield::{FracElement, FractionField};
use super::domains::polynomialring::PolynomialRing;
use super::domains::rationalfield::QQ;
use super::domains::sparsefractionfield::SparseFractionField;
use super::domains::sparsepolynomialring::SparsePolynomialRing;
use super::polyutils::dict_from_expr;
use super::sqfreetools::dup_sqf_list;

/// A matrix, by rows.
pub type Matrix<T> = Vec<Vec<T>>;

type Frac<K> = FracElement<<K as Domain>::Elem>;
type Poly<K> = Vec<<K as Domain>::Elem>;

/// An element of a [`FunctionField`]: its coordinates in the power basis
/// `1, Y, ..., Y^(n-1)` of the integral generator over `K(x)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Element<K: Domain> {
    pub coefficients: Vec<Frac<K>>,
}

/// The algebraic function field `K(x)[y]/(F)` of the curve `F(x, y) = 0`
/// (`FunctionField`); when the leading coefficient `a_n(x)` is not
/// constant the generator is `Y = a_n y`, and `unit` records `a_n`.
pub struct FunctionField<K: Domain> {
    pub x: Basic,
    pub y: Basic,
    pub k: K,
    pub r: PolynomialRing<K>,
    pub kx: FractionField<K>,
    pub n: usize,
    /// The leading coefficient `a_n` of the curve.
    pub unit: Poly<K>,
    /// The monic polynomial of `Y` over `K[x]`, highest degree first.
    pub f: Vec<Frac<K>>,
    /// The coefficients of the curve in `y`, highest degree first.
    pub curve: Vec<Poly<K>>,
    dy: RefCell<Option<Element<K>>>,
    power_traces_cache: RefCell<Option<Vec<Frac<K>>>>,
    integral_basis_cache: RefCell<Option<Vec<Element<K>>>>,
    local_at_infinity_cache: RefCell<Option<Vec<Element<K>>>>,
    normal_cache: RefCell<Option<Vec<Element<K>>>>,
}

fn name_of(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        Head::Wild(w) => w.symbol.name.clone(),
        _ => s.to_string(),
    }
}

/// The derivative of an element of `K(x)`.
fn derivative_of_fraction<K: Domain>(c: &Frac<K>, kx: &FractionField<K>) -> PolyResult<Frac<K>> {
    if c.numer.is_empty() {
        return Ok(c.clone());
    }
    let r = &kx.ring;
    let (n, d) = (&c.numer, &c.denom);
    kx.new_element(r.sub(&r.mul(&r.diff(n), d), &r.mul(n, &r.diff(d))), r.mul(d, d))
}

impl<K: Domain> FunctionField<K> {
    /// The function field of the curve of the coefficients in `y` (highest
    /// degree first, polynomials in `x` over `K`, highest degree first).
    pub fn new(coefficients: &[Poly<K>], x: &Basic, y: &Basic, k: K) -> PolyResult<FunctionField<K>> {
        let n: usize = coefficients.len().saturating_sub(1);
        if n < 1 || coefficients[0].is_empty() {
            return Err(value_error("the curve has no root y".to_string()));
        }
        let r: PolynomialRing<K> = PolynomialRing::new(k.clone(), &name_of(x));
        let kx: FractionField<K> = FractionField::new(r.clone());
        let leading: Poly<K> = dup_strip(&coefficients[0], &k);
        let mut monic: Vec<Poly<K>> = vec![r.one()];
        for (i, c) in coefficients.iter().enumerate().skip(1) {
            monic.push(r.mul(&dup_strip(c, &k), &r.pow(&leading, (i - 1) as u64)));
        }
        let f: Vec<Frac<K>> = monic.iter().map(|c| kx.from_ring(c)).collect();
        let curve: Vec<Poly<K>> = coefficients.iter().map(|c| dup_strip(c, &k)).collect();
        Ok(FunctionField {
            x: x.clone(),
            y: y.clone(),
            k,
            r,
            kx,
            n,
            unit: leading,
            f,
            curve,
            dy: RefCell::new(None),
            power_traces_cache: RefCell::new(None),
            integral_basis_cache: RefCell::new(None),
            local_at_infinity_cache: RefCell::new(None),
            normal_cache: RefCell::new(None),
        })
    }

    /// The polynomial of the curve as an expression (`original`).
    pub fn original(&self) -> PolyResult<Basic> {
        let mut parts: Vec<Basic> = Vec::new();
        for (k, c) in self.curve.iter().enumerate() {
            if !c.is_empty() {
                parts.push(mul(&[
                    self.r.to_expr(c)?,
                    pow(&self.y, &Basic::int((self.n - k) as i64))?,
                ])?);
            }
        }
        add(&parts)
    }

    // -- elements

    /// The element of the coordinates, padded or cut to `n`.
    pub fn element_of(&self, coefficients: Vec<Frac<K>>) -> Element<K> {
        let mut padded: Vec<Frac<K>> = coefficients;
        padded.resize(self.n, self.kx.zero());
        padded.truncate(self.n);
        Element { coefficients: padded }
    }

    pub fn zero(&self) -> Element<K> {
        self.element_of(Vec::new())
    }

    pub fn one(&self) -> Element<K> {
        self.element_of(vec![self.kx.one()])
    }

    /// The integral generator `Y = a_n y`.
    pub fn generator(&self) -> Element<K> {
        self.element_of(vec![self.kx.zero(), self.kx.one()])
    }

    /// The element of `K(x)` given by an expression.
    pub fn constant(&self, c: &Basic) -> PolyResult<Element<K>> {
        Ok(self.element_of(vec![self.kx.from_expr(c)?]))
    }

    /// The element given by a rational expression in `x` and `y`.
    pub fn element(&self, expr: &Basic) -> PolyResult<Element<K>> {
        if !expr.free_symbols().contains(&self.y) {
            return self.constant(expr);
        }
        if *expr == self.y {
            // y = Y/a_n
            let inverse: Frac<K> = self.kx.invert(&self.kx.from_ring(&self.unit))?;
            return Ok(self.element_of(vec![self.kx.zero(), inverse]));
        }
        match expr.head() {
            Head::Add => {
                let mut total: Element<K> = self.zero();
                for a in expr.args() {
                    total = self.add(&total, &self.element(a)?);
                }
                Ok(total)
            }
            Head::Mul => {
                let mut product: Element<K> = self.one();
                for a in expr.args() {
                    product = self.mul(&product, &self.element(a)?);
                }
                Ok(product)
            }
            Head::Pow if is_integer_class(&expr.args()[1]) => {
                let base: Element<K> = self.element(&expr.args()[0])?;
                let k: &Int = expr.args()[1].as_rational().expect("an integer").numerator();
                let e: u64 = u64::try_from(&abs(k)).map_err(|_| value_error("a huge exponent".to_string()))?;
                if is_negative(k) {
                    Ok(self.power(&self.invert(&base)?, e))
                } else {
                    Ok(self.power(&base, e))
                }
            }
            _ => Err(value_error(format!(
                "{} is not a rational function of {} and {}",
                expr, self.x, self.y
            ))),
        }
    }

    // -- arithmetic

    pub fn add(&self, a: &Element<K>, b: &Element<K>) -> Element<K> {
        self.element_of(
            a.coefficients
                .iter()
                .zip(&b.coefficients)
                .map(|(x, y)| self.kx.add(x, y))
                .collect(),
        )
    }

    pub fn sub(&self, a: &Element<K>, b: &Element<K>) -> Element<K> {
        self.element_of(
            a.coefficients
                .iter()
                .zip(&b.coefficients)
                .map(|(x, y)| self.kx.sub(x, y))
                .collect(),
        )
    }

    pub fn neg(&self, a: &Element<K>) -> Element<K> {
        self.element_of(a.coefficients.iter().map(|x| self.kx.neg(x)).collect())
    }

    /// The element times `c` of `K(x)`.
    pub fn scaled(&self, a: &Element<K>, c: &Frac<K>) -> Element<K> {
        self.element_of(a.coefficients.iter().map(|x| self.kx.mul(c, x)).collect())
    }

    /// The product over common denominators: the product of the numerators
    /// in `K[x][Y]` reduced modulo `F`, then one fraction per coordinate.
    pub fn mul(&self, a: &Element<K>, b: &Element<K>) -> Element<K> {
        let (r, kx) = (&self.r, &self.kx);
        let (big_a, d_a) = numerators(&a.coefficients, r);
        let (big_b, d_b) = numerators(&b.coefficients, r);
        if big_a.iter().all(|c| c.is_empty()) || big_b.iter().all(|c| c.is_empty()) {
            return self.zero();
        }
        let product: Vec<Poly<K>> = product_in_powers(&big_a, &big_b, &self.monic_coefficients(), r);
        let denominator: Poly<K> = r.mul(&d_a, &d_b);
        self.element_of(
            product
                .into_iter()
                .map(|c| {
                    if c.is_empty() {
                        kx.zero()
                    } else {
                        kx.new_element(c, denominator.clone())
                            .expect("a product of nonzero denominators")
                    }
                })
                .collect(),
        )
    }

    pub fn power(&self, a: &Element<K>, mut k: u64) -> Element<K> {
        let mut result: Element<K> = self.one();
        let mut base: Element<K> = a.clone();
        while k > 0 {
            if k % 2 == 1 {
                result = self.mul(&result, &base);
            }
            k /= 2;
            if k > 0 {
                base = self.mul(&base, &base);
            }
        }
        result
    }

    pub fn is_zero(&self, a: &Element<K>) -> bool {
        a.coefficients.iter().all(|c| c.numer.is_empty())
    }

    pub fn divide(&self, a: &Element<K>, b: &Element<K>) -> PolyResult<Element<K>> {
        Ok(self.mul(a, &self.invert(b)?))
    }

    /// The coefficients (low degree first) reduced modulo `F`.
    pub fn reduce(&self, coefficients: &[Frac<K>]) -> Vec<Frac<K>> {
        let kx = &self.kx;
        let n: usize = self.n;
        let mut work: Vec<Frac<K>> = coefficients.to_vec();
        let lower: Vec<Frac<K>> = self.f[1..].iter().rev().cloned().collect(); // a_0, ..., a_{n-1}
        if work.len() > n {
            for k in (n..work.len()).rev() {
                let c: Frac<K> = work[k].clone();
                if c.numer.is_empty() {
                    continue;
                }
                work[k] = kx.zero();
                for (i, a) in lower.iter().enumerate() {
                    if !a.numer.is_empty() {
                        work[k - n + i] = kx.sub(&work[k - n + i], &kx.mul(&c, a));
                    }
                }
            }
        }
        let mut result: Vec<Frac<K>> = work.into_iter().take(n).collect();
        result.resize(n, kx.zero());
        result
    }

    /// The inverse of `e = A/d` (`A` in `K[x][Y]`): the coordinates `b` of
    /// `B = A^(-1)` modulo `F` solve `b M = e_0`, `M` the matrix of the
    /// multiplication by `A` over `K[x]` (row `i` the coordinates of `Y^i
    /// A`), found fraction-free by Bareiss's elimination over `K[x]` and one
    /// fraction per coordinate at the end; `ZeroDivision` when `M` is
    /// singular (`e` zero, or a zero divisor of a reducible curve).
    pub fn invert(&self, e: &Element<K>) -> PolyResult<Element<K>> {
        let (r, kx, n) = (&self.r, &self.kx, self.n);
        let (a, d) = numerators(&e.coefficients, r);
        if a.iter().all(|c| c.is_empty()) {
            return Err(zero_division("inverse of zero"));
        }
        let monic: Vec<Poly<K>> = self.monic_coefficients();
        let mut rows: Matrix<Poly<K>> = vec![a];
        for i in 1..n {
            let next: Vec<Poly<K>> = times_generator(&rows[i - 1], &monic, r);
            rows.push(next);
        }
        // M^T x = e_0, augmented, fraction-free
        let system: Matrix<Poly<K>> = (0..n)
            .map(|i| {
                let mut row: Vec<Poly<K>> = rows.iter().map(|b| b[i].clone()).collect();
                row.push(if i == 0 { r.one() } else { r.zero() });
                row
            })
            .collect();
        let Some((x, big_d)) = solve_fraction_free(&system, r)? else {
            return Err(zero_division("not invertible: the curve is reducible"));
        };
        let mut coefficients: Vec<Frac<K>> = Vec::with_capacity(n);
        for row in &x {
            coefficients.push(if row[0].is_empty() {
                kx.zero()
            } else {
                kx.new_element(r.mul(&d, &row[0]), big_d.clone())?
            });
        }
        Ok(self.element_of(coefficients))
    }

    /// The coefficients `a_0, ..., a_(n-1)` of the monic polynomial `Y^n +
    /// a_(n-1) Y^(n-1) + ... + a_0` of the integral generator, polynomials,
    /// lowest degree first.
    pub fn monic_coefficients(&self) -> Vec<Poly<K>> {
        self.f[1..].iter().rev().map(|c| c.numer.clone()).collect()
    }

    /// The derivative with respect to `x` (`y' = -F_x/F_y`).
    pub fn derivative(&self, e: &Element<K>) -> PolyResult<Element<K>> {
        let kx = &self.kx;
        let mut plain: Vec<Frac<K>> = Vec::new();
        for c in &e.coefficients {
            plain.push(derivative_of_fraction(c, kx)?);
        }
        let chain: Vec<Frac<K>> = (1..self.n)
            .map(|i| kx.mul(&e.coefficients[i], &kx.from_int(i as i64)))
            .collect();
        let plain: Element<K> = self.element_of(plain);
        let chain: Element<K> = self.element_of(chain);
        Ok(self.add(&plain, &self.mul(&chain, &self.derivative_of_y()?)))
    }

    /// `Y' = -F_x(Y)/F_Y(Y)` for the integral generator (cached).
    pub fn derivative_of_y(&self) -> PolyResult<Element<K>> {
        if let Some(dy) = self.dy.borrow().as_ref() {
            return Ok(dy.clone());
        }
        let kx = &self.kx;
        let n: usize = self.n;
        let low: Vec<Frac<K>> = self.f.iter().rev().cloned().collect(); // a_0 ... a_n
        let mut fx: Vec<Frac<K>> = Vec::new();
        for a in &low[..n] {
            fx.push(derivative_of_fraction(a, kx)?);
        }
        let fy: Vec<Frac<K>> = (1..=n).map(|k| kx.mul(&low[k], &kx.from_int(k as i64))).collect();
        let fx: Element<K> = self.element_of(fx);
        let fy: Element<K> = self.element_of(fy);
        let dy: Element<K> = self.neg(&self.mul(&fx, &self.invert(&fy)?));
        *self.dy.borrow_mut() = Some(dy.clone());
        Ok(dy)
    }

    /// `Tr(Y^k)` for `k < 2n - 1` by Newton's identities (cached).
    pub fn power_traces(&self) -> Vec<Frac<K>> {
        if let Some(p) = self.power_traces_cache.borrow().as_ref() {
            return p.clone();
        }
        let kx = &self.kx;
        let n: usize = self.n;
        let a: Vec<Frac<K>> = self.f.iter().rev().cloned().collect();
        let mut p: Vec<Frac<K>> = vec![kx.from_int(n as i64)];
        for k in 1..(2 * n - 1) {
            let mut total: Frac<K> = kx.zero();
            for i in 1..=(k.saturating_sub(1)).min(n) {
                total = kx.sub(&total, &kx.mul(&a[n - i], &p[k - i]));
            }
            if k <= n {
                total = kx.sub(&total, &kx.mul(&kx.from_int(k as i64), &a[n - k]));
            }
            p.push(total);
        }
        *self.power_traces_cache.borrow_mut() = Some(p.clone());
        p
    }

    pub fn trace(&self, e: &Element<K>) -> Frac<K> {
        let p: Vec<Frac<K>> = self.power_traces();
        let kx = &self.kx;
        let mut total: Frac<K> = kx.zero();
        for (k, c) in e.coefficients.iter().enumerate() {
            if !c.numer.is_empty() {
                total = kx.add(&total, &kx.mul(c, &p[k]));
            }
        }
        total
    }

    // -- bases

    /// The coordinates of `e` in `basis` (elements of `K(x)`).
    pub fn coordinates(&self, e: &Element<K>, basis: &[Element<K>]) -> PolyResult<Vec<Frac<K>>> {
        let rows: Matrix<Frac<K>> = basis.iter().map(|w| w.coefficients.clone()).collect();
        let inverse: Matrix<Frac<K>> = inverse_matrix(&rows, &self.kx)?;
        let kx = &self.kx;
        let mut result: Vec<Frac<K>> = Vec::new();
        for j in 0..self.n {
            let mut total: Frac<K> = kx.zero();
            for (i, c) in e.coefficients.iter().enumerate() {
                if !c.numer.is_empty() && !inverse[i][j].numer.is_empty() {
                    total = kx.add(&total, &kx.mul(c, &inverse[i][j]));
                }
            }
            result.push(total);
        }
        Ok(result)
    }

    /// `det(Tr(w_i w_j))`.
    pub fn discriminant(&self, basis: &[Element<K>]) -> PolyResult<Frac<K>> {
        let traces: Matrix<Frac<K>> = basis
            .iter()
            .map(|u| basis.iter().map(|v| self.trace(&self.mul(u, v))).collect())
            .collect();
        determinant_over_field(&traces, &self.kx)
    }

    /// Whether `e` is integral over `K[x]`.
    pub fn is_integral(&self, e: &Element<K>) -> bool {
        let kx = &self.kx;
        let rows: Matrix<Frac<K>> = (0..self.n)
            .map(|k| {
                let mut unit: Vec<Frac<K>> = vec![kx.zero(); k];
                unit.push(kx.one());
                self.mul(e, &self.element_of(unit)).coefficients
            })
            .collect();
        charpoly(&rows, kx).iter().all(|c| is_polynomial::<K>(c))
    }

    /// An integral basis in Hermite normal form (Trager's algorithm,
    /// cached).
    pub fn integral_basis(&self) -> PolyResult<Vec<Element<K>>> {
        if let Some(b) = self.integral_basis_cache.borrow().as_ref() {
            return Ok(b.clone());
        }
        let kx = &self.kx;
        let (rows, denominator) = maximal_order(&self.curve, &self.r, &self.k)?;
        let mut basis: Vec<Element<K>> = Vec::with_capacity(self.n);
        for row in rows {
            let mut coefficients: Vec<Frac<K>> = Vec::with_capacity(self.n);
            for c in row {
                coefficients.push(if c.is_empty() {
                    kx.zero()
                } else {
                    kx.new_element(c, denominator.clone())?
                });
            }
            basis.push(self.element_of(coefficients));
        }
        let result: Vec<Element<K>> = self.triangular(&basis)?;
        *self.integral_basis_cache.borrow_mut() = Some(result.clone());
        Ok(result)
    }

    /// The basis of the same module in triangular form (`_triangular`).
    fn triangular(&self, basis: &[Element<K>]) -> PolyResult<Vec<Element<K>>> {
        let (r, kx) = (&self.r, &self.kx);
        let mut denominator: Poly<K> = r.one();
        for w in basis {
            for c in &w.coefficients {
                denominator = r.lcm(&denominator, &c.denom);
            }
        }
        let scale: Frac<K> = kx.from_ring(&denominator);
        let mut rows: Matrix<Poly<K>> = Vec::new();
        for w in basis {
            let mut row: Vec<Poly<K>> = Vec::new();
            for c in &w.coefficients {
                row.push(as_polynomial(&kx.mul(c, &scale), r)?);
            }
            rows.push(row);
        }
        let rows: Matrix<Poly<K>> = row_hermite(&rows, r, &self.k)?;
        let mut result: Vec<Element<K>> = Vec::new();
        for row in rows {
            let mut coefficients: Vec<Frac<K>> = Vec::new();
            for c in row {
                coefficients.push(if c.is_empty() {
                    kx.zero()
                } else {
                    kx.new_element(c, denominator.clone())?
                });
            }
            result.push(self.element_of(coefficients));
        }
        // stable, by the highest power of Y present
        result.sort_by_key(|w| w.coefficients.iter().rposition(|c| !c.numer.is_empty()).unwrap_or(0));
        Ok(result)
    }

    /// A basis of the elements integral at infinity (cached).
    pub fn local_basis_at_infinity(&self) -> PolyResult<Vec<Element<K>>> {
        if let Some(b) = self.local_at_infinity_cache.borrow().as_ref() {
            return Ok(b.clone());
        }
        let (n, k, r, kx) = (self.n, &self.k, &self.r, &self.kx);
        let low: Vec<Poly<K>> = self.f.iter().rev().map(|c| c.numer.clone()).collect(); // a_0 ... a_n
        let mut m: i64 = 0;
        for (i, a) in low.iter().enumerate().take(n) {
            if !a.is_empty() {
                let d: i64 = dup_degree(a) as i64;
                let parts: i64 = (n - i) as i64;
                m = m.max(-((-d).div_euclid(parts)));
            }
        }
        let mut g: Vec<Poly<K>> = Vec::new();
        for i in (0..=n).rev() {
            let mut reversed: Poly<K> = low[i].iter().rev().cloned().collect();
            let length: usize = (m as usize) * (n - i) + 1;
            while reversed.len() < length {
                reversed.push(k.zero());
            }
            g.push(dup_strip(&reversed, k));
        }
        let other: FunctionField<K> = FunctionField::new(&g, &self.x, &self.y, k.clone())?;
        let mut result: Vec<Element<K>> = Vec::new();
        for w in other.integral_basis()? {
            let mut coefficients: Vec<Frac<K>> = Vec::new();
            for (i, c) in w.coefficients.iter().enumerate() {
                if c.numer.is_empty() {
                    coefficients.push(kx.zero());
                    continue;
                }
                let exponent: i64 = dup_degree(&c.denom) as i64 - dup_degree(&c.numer) as i64 - m * i as i64;
                let mut numerator: Poly<K> = dup_strip(&c.numer.iter().rev().cloned().collect::<Vec<_>>(), k);
                let mut denominator: Poly<K> = dup_strip(&c.denom.iter().rev().cloned().collect::<Vec<_>>(), k);
                if exponent >= 0 {
                    numerator = r.mul(&numerator, &monomial(exponent as usize, k));
                } else {
                    denominator = r.mul(&denominator, &monomial((-exponent) as usize, k));
                }
                coefficients.push(kx.new_element(numerator, denominator)?);
            }
            result.push(self.element_of(coefficients));
        }
        *self.local_at_infinity_cache.borrow_mut() = Some(result.clone());
        Ok(result)
    }

    /// The least `k` with `x^(-k) e` integral at infinity.
    pub fn pole_order_at_infinity(&self, e: &Element<K>) -> PolyResult<i64> {
        let local: Vec<Element<K>> = self.local_basis_at_infinity()?;
        let orders: Vec<i64> = self
            .coordinates(e, &local)?
            .iter()
            .filter_map(|c| degree_of_fraction::<K>(c))
            .collect();
        orders
            .into_iter()
            .max()
            .ok_or_else(|| value_error("the pole order of zero".to_string()))
    }

    /// An integral basis normal at infinity (Trager, cached).
    pub fn normal_basis(&self) -> PolyResult<Vec<Element<K>>> {
        if let Some(b) = self.normal_cache.borrow().as_ref() {
            return Ok(b.clone());
        }
        let mut basis: Vec<Element<K>> = self.integral_basis()?;
        let local: Vec<Element<K>> = self.local_basis_at_infinity()?;
        let (k, kx, n) = (&self.k, &self.kx, self.n);
        loop {
            let mut orders: Vec<i64> = Vec::new();
            for w in &basis {
                orders.push(self.pole_order_at_infinity(w)?);
            }
            let mut leading: Matrix<K::Elem> = Vec::new();
            for (w, order) in basis.iter().zip(&orders) {
                let mut row: Vec<K::Elem> = Vec::new();
                for c in self.coordinates(w, &local)? {
                    row.push(value_at_infinity::<K>(&c, *order, k)?);
                }
                leading.push(row);
            }
            let transposed: Matrix<K::Elem> = (0..n)
                .map(|j| (0..n).map(|i| leading[i][j].clone()).collect())
                .collect();
            let kernel: Vec<Vec<K::Elem>> = k.nullspace(&transposed, n)?;
            let Some(vector) = kernel.first() else { break };
            let top: i64 = (0..n)
                .filter(|&i| !k.is_zero(&vector[i]))
                .map(|i| orders[i])
                .max()
                .expect("a nonzero entry");
            let replaced: usize = (0..n)
                .filter(|&i| !k.is_zero(&vector[i]) && orders[i] == top)
                .max()
                .expect("a nonzero entry");
            let mut combination: Element<K> = self.zero();
            for i in 0..n {
                if !k.is_zero(&vector[i]) {
                    let factor: Frac<K> = kx.from_ring(&monomial_times(&vector[i], (top - orders[i]) as usize, k));
                    combination = self.add(&combination, &self.scaled(&basis[i], &factor));
                }
            }
            basis[replaced] = combination;
        }
        *self.normal_cache.borrow_mut() = Some(basis.clone());
        Ok(basis)
    }

    pub fn pole_orders_at_infinity(&self, basis: &[Element<K>]) -> PolyResult<Vec<i64>> {
        basis.iter().map(|w| self.pole_order_at_infinity(w)).collect()
    }

    /// The element as an expression in `x` and the generator `y` of the
    /// curve as given (`as_expr`).
    pub fn as_expr(&self, e: &Element<K>) -> PolyResult<Basic> {
        let r = &self.r;
        let mut denominator: Poly<K> = r.one();
        for c in &e.coefficients {
            denominator = r.lcm(&denominator, &c.denom);
        }
        let y_integral: Basic = mul(&[r.to_expr(&self.unit)?, self.y.clone()])?;
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in e.coefficients.iter().enumerate() {
            if !c.numer.is_empty() {
                let numerator: Poly<K> = r.exquo(&r.mul(&c.numer, &denominator), &c.denom)?;
                terms.push(mul(&[
                    r.to_expr(&numerator)?,
                    pow(&y_integral, &Basic::int(i as i64))?,
                ])?);
            }
        }
        if terms.is_empty() {
            return Ok(Basic::zero());
        }
        div(&expand_default(&add(&terms)?)?, &r.to_expr(&denominator)?)
    }
}

fn monomial<K: Domain>(k: usize, d: &K) -> Poly<K> {
    let mut m: Poly<K> = vec![d.one()];
    m.extend(std::iter::repeat_with(|| d.zero()).take(k));
    m
}

fn monomial_times<K: Domain>(c: &K::Elem, k: usize, d: &K) -> Poly<K> {
    let mut m: Poly<K> = vec![c.clone()];
    m.extend(std::iter::repeat_with(|| d.zero()).take(k));
    m
}

/// The symbols of `f` other than `x` and `y`, sorted by name
/// (`parameters_of`).
pub fn parameters_of(f: &Basic, x: &Basic, y: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x && s != y).collect();
    found.sort_by_key(name_of);
    found
}

/// The function field of the curve `F(x, y) = 0` with coefficients in `K`
/// (`function_field`).
pub fn function_field<K: Domain>(f: &Basic, x: &Basic, y: &Basic, k: K) -> PolyResult<FunctionField<K>> {
    let terms = dict_from_expr(f, &[name_of(y), name_of(x)], &k)?;
    let n: usize = terms.keys().map(|m| m[0] as usize).max().unwrap_or(0);
    if n < 1 {
        return Err(value_error(format!("{} has no root {}", f, y)));
    }
    let mut dense: Vec<BTreeMap<usize, K::Elem>> = vec![BTreeMap::new(); n + 1];
    for (m, c) in terms {
        dense[n - m[0] as usize].insert(m[1] as usize, c);
    }
    let coefficients: Vec<Poly<K>> = dense.iter().map(|d| dup_from_dict(d, &k)).collect();
    FunctionField::new(&coefficients, x, y, k)
}

// ---------------------------------------------------------------------
// polynomial matrices over K[x]

fn is_polynomial<K: Domain>(c: &Frac<K>) -> bool {
    dup_degree(&c.denom) <= 0
}

/// An element of `K(x)` which is a polynomial, as an element of `K[x]`.
fn as_polynomial<K: Domain>(c: &Frac<K>, r: &PolynomialRing<K>) -> PolyResult<Poly<K>> {
    if dup_degree(&c.denom) > 0 {
        return Err(value_error(format!(
            "{}/({}) is not a polynomial",
            r.to_expr(&c.numer)?,
            r.to_expr(&c.denom)?
        )));
    }
    if r.is_one(&c.denom) {
        return Ok(c.numer.clone());
    }
    Ok(r.mul(&c.numer, &vec![r.ground.invert(&c.denom[0])?]))
}

fn degree_of_fraction<K: Domain>(c: &Frac<K>) -> Option<i64> {
    if c.numer.is_empty() {
        return None;
    }
    Some(dup_degree(&c.numer) as i64 - dup_degree(&c.denom) as i64)
}

fn value_at_infinity<K: Domain>(c: &Frac<K>, k: i64, d: &K) -> PolyResult<K::Elem> {
    if c.numer.is_empty() || (dup_degree(&c.numer) as i64 - dup_degree(&c.denom) as i64) < k {
        return Ok(d.zero());
    }
    d.quo(&c.numer[0], &c.denom[0])
}

type Echelon<K> = (Matrix<Poly<K>>, Matrix<Poly<K>>, Vec<usize>);

/// `(H, U, pivots)` with `M U = H` in column echelon form, `U` unimodular
/// over `K[x]` (`_column_echelon`).
fn column_echelon<K: Domain>(m: &Matrix<Poly<K>>, r: &PolynomialRing<K>, k: &K) -> PolyResult<Echelon<K>> {
    let rows: usize = m.len();
    let columns: usize = m.first().map_or(0, |row| row.len());
    let mut h: Matrix<Poly<K>> = m.clone();
    let mut u: Matrix<Poly<K>> = (0..columns)
        .map(|i| (0..columns).map(|j| if i == j { r.one() } else { r.zero() }).collect())
        .collect();
    let mut pivots: Vec<usize> = Vec::new();
    let mut current: usize = 0;
    for i in 0..rows {
        if current >= columns {
            break;
        }
        for j in (current + 1)..columns {
            while !h[i][j].is_empty() {
                if h[i][current].is_empty() {
                    swap_columns(&mut h, &mut u, current, j);
                    continue;
                }
                let q: Poly<K> = r.quo(&h[i][j], &h[i][current])?;
                add_column(&mut h, &mut u, j, current, &r.neg(&q), r);
                if !h[i][j].is_empty() {
                    swap_columns(&mut h, &mut u, current, j);
                }
            }
        }
        if !h[i][current].is_empty() {
            let lc: K::Elem = h[i][current][0].clone();
            if !k.is_one(&lc) {
                let inverse: Poly<K> = vec![k.invert(&lc)?];
                for row in h.iter_mut() {
                    row[current] = r.mul(&row[current], &inverse);
                }
                for row in u.iter_mut() {
                    row[current] = r.mul(&row[current], &inverse);
                }
            }
            pivots.push(current);
            current += 1;
        }
    }
    Ok((h, u, pivots))
}

fn swap_columns<T>(h: &mut Matrix<T>, u: &mut Matrix<T>, a: usize, b: usize) {
    for row in h.iter_mut() {
        row.swap(a, b);
    }
    for row in u.iter_mut() {
        row.swap(a, b);
    }
}

fn add_column<K: Domain>(
    h: &mut Matrix<Poly<K>>,
    u: &mut Matrix<Poly<K>>,
    target: usize,
    source: usize,
    factor: &Poly<K>,
    r: &PolynomialRing<K>,
) {
    for row in h.iter_mut().chain(u.iter_mut()) {
        // (the entries grow: the elimination ran for minutes past the time
        // limit of the Trager method, sqrt(2 + 2*sin(x)) over (-pi/2, pi))
        crate::timeout::check_infallible();
        if !row[source].is_empty() {
            row[target] = r.add(&row[target], &r.mul(factor, &row[source]));
        }
    }
}

/// The rows of a square matrix over `K[x]` spanning the same module, in
/// echelon form with monic pivots and the entries above them reduced
/// (`_row_hermite`).
fn row_hermite<K: Domain>(rows: &Matrix<Poly<K>>, r: &PolynomialRing<K>, k: &K) -> PolyResult<Matrix<Poly<K>>> {
    let transposed: Matrix<Poly<K>> = (0..rows[0].len())
        .map(|c| (0..rows.len()).map(|row| rows[row][c].clone()).collect())
        .collect();
    let (h, _, pivots) = column_echelon(&transposed, r, k)?;
    let mut result: Matrix<Poly<K>> = pivots
        .iter()
        .map(|&c| (0..h.len()).map(|row| h[row][c].clone()).collect())
        .collect();
    for i in 0..result.len() {
        let pivot_column: usize = result[i].iter().position(|v| !v.is_empty()).expect("a nonzero row");
        for j in 0..i {
            if !result[j][pivot_column].is_empty() {
                let q: Poly<K> = r.quo(&result[j][pivot_column], &result[i][pivot_column])?;
                let reduced: Vec<Poly<K>> = result[j]
                    .iter()
                    .zip(&result[i])
                    .map(|(a, b)| r.sub(a, &r.mul(&q, b)))
                    .collect();
                result[j] = reduced;
            }
        }
    }
    Ok(result)
}

/// The determinant over `K[x]`, fraction-free (Bareiss).
pub fn determinant<K: Domain>(m: &Matrix<Poly<K>>, r: &PolynomialRing<K>) -> PolyResult<Poly<K>> {
    let n: usize = m.len();
    if n == 0 {
        return Ok(r.one());
    }
    let mut a: Matrix<Poly<K>> = m.clone();
    let mut positive: bool = true;
    let mut previous: Poly<K> = r.one();
    for k in 0..n - 1 {
        if a[k][k].is_empty() {
            let Some(swap) = (k + 1..n).find(|&i| !a[i][k].is_empty()) else {
                return Ok(r.zero());
            };
            a.swap(k, swap);
            positive = !positive;
        }
        for i in k + 1..n {
            for j in k + 1..n {
                let value: Poly<K> = r.sub(&r.mul(&a[i][j], &a[k][k]), &r.mul(&a[i][k], &a[k][j]));
                a[i][j] = r.exquo(&value, &previous)?;
            }
            a[i][k] = r.zero();
        }
        previous = a[k][k].clone();
    }
    Ok(if positive {
        a[n - 1][n - 1].clone()
    } else {
        r.neg(&a[n - 1][n - 1])
    })
}

/// The determinant over a field (Gaussian elimination).
pub fn determinant_over_field<K: Domain>(m: &Matrix<Frac<K>>, f: &FractionField<K>) -> PolyResult<Frac<K>> {
    let n: usize = m.len();
    let mut a: Matrix<Frac<K>> = m.clone();
    let mut result: Frac<K> = f.one();
    for k in 0..n {
        let Some(pivot) = (k..n).find(|&i| !a[i][k].numer.is_empty()) else {
            return Ok(f.zero());
        };
        if pivot != k {
            a.swap(k, pivot);
            result = f.neg(&result);
        }
        result = f.mul(&result, &a[k][k]);
        let inverse: Frac<K> = f.invert(&a[k][k])?;
        for i in k + 1..n {
            if !a[i][k].numer.is_empty() {
                let factor: Frac<K> = f.mul(&a[i][k], &inverse);
                for j in k + 1..n {
                    if !a[k][j].numer.is_empty() {
                        a[i][j] = f.sub(&a[i][j], &f.mul(&factor, &a[k][j]));
                    }
                }
            }
        }
    }
    Ok(result)
}

/// The inverse of a square matrix over a field of rational functions;
/// `ZeroDivision` when it is singular. Fraction-free: with the rows over
/// their common denominators, `M = diag(d)^(-1) N`, `M^(-1) = N^(-1)
/// diag(d)`, `D N^(-1)` (`D = +-det N`) by Bareiss's elimination over the
/// polynomials, one fraction per entry at the end (`_inverse`).
pub fn inverse_matrix<K: Domain>(m: &Matrix<Frac<K>>, f: &FractionField<K>) -> PolyResult<Matrix<Frac<K>>> {
    let r: &PolynomialRing<K> = &f.ring;
    let n: usize = m.len();
    let mut denominators: Vec<Poly<K>> = Vec::with_capacity(n);
    let mut system: Matrix<Poly<K>> = Vec::with_capacity(n);
    for (i, row) in m.iter().enumerate() {
        let (mut full, d) = numerators(row, r);
        full.extend((0..n).map(|j| if i == j { r.one() } else { r.zero() }));
        system.push(full);
        denominators.push(d);
    }
    let Some((x, d)) = solve_fraction_free(&system, r)? else {
        return Err(zero_division("the matrix is singular"));
    };
    let mut result: Matrix<Frac<K>> = Vec::with_capacity(n);
    for row in &x {
        let mut entries: Vec<Frac<K>> = Vec::with_capacity(n);
        for (c, denominator) in row.iter().zip(&denominators) {
            entries.push(if c.is_empty() {
                f.zero()
            } else {
                f.new_element(r.mul(c, denominator), d.clone())?
            });
        }
        result.push(entries);
    }
    Ok(result)
}

fn dot<K: Domain>(a: &[Frac<K>], b: &[Frac<K>], f: &FractionField<K>) -> Frac<K> {
    let mut total: Frac<K> = f.zero();
    for (u, v) in a.iter().zip(b) {
        if !u.numer.is_empty() && !v.numer.is_empty() {
            total = f.add(&total, &f.mul(u, v));
        }
    }
    total
}

/// The characteristic polynomial `det(t I - M)`, highest degree first
/// (Berkowitz).
fn charpoly<K: Domain>(m: &Matrix<Frac<K>>, f: &FractionField<K>) -> Vec<Frac<K>> {
    let n: usize = m.len();
    let mut poly: Vec<Frac<K>> = vec![f.one()];
    for k in 0..n {
        let a: &Frac<K> = &m[k][k];
        let row: &[Frac<K>] = &m[k][..k];
        let mut column: Vec<Frac<K>> = vec![f.one(), f.neg(a)];
        let mut vector: Vec<Frac<K>> = (0..k).map(|i| m[i][k].clone()).collect();
        for _ in 0..k {
            column.push(f.neg(&dot(row, &vector, f)));
            vector = (0..k).map(|i| dot(&m[i][..k], &vector, f)).collect();
        }
        let mut new: Vec<Frac<K>> = Vec::new();
        for i in 0..k + 2 {
            let mut total: Frac<K> = f.zero();
            for (j, p) in poly.iter().enumerate().take(i.min(k) + 1) {
                if i - j < column.len() {
                    total = f.add(&total, &f.mul(&column[i - j], p));
                }
            }
            new.push(total);
        }
        poly = new;
    }
    poly
}

/// The adjugate matrix `det(M) M^(-1)` (the cofactors when `M` is
/// singular).
pub fn adjugate<K: Domain>(
    m: &Matrix<Poly<K>>,
    r: &PolynomialRing<K>,
    kx: &FractionField<K>,
) -> PolyResult<Matrix<Poly<K>>> {
    let n: usize = m.len();
    let det: Poly<K> = determinant(m, r)?;
    if !det.is_empty() {
        let lifted: Matrix<Frac<K>> = m
            .iter()
            .map(|row| row.iter().map(|c| kx.from_ring(c)).collect())
            .collect();
        let inverse: Matrix<Frac<K>> = inverse_matrix(&lifted, kx)?;
        let scale: Frac<K> = kx.from_ring(&det);
        let mut result: Matrix<Poly<K>> = Vec::new();
        for row in inverse {
            let mut out: Vec<Poly<K>> = Vec::new();
            for c in row {
                out.push(as_polynomial(&kx.mul(&scale, &c), r)?);
            }
            result.push(out);
        }
        return Ok(result);
    }
    let mut result: Matrix<Poly<K>> = vec![vec![r.zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            let minor: Matrix<Poly<K>> = (0..n)
                .filter(|&row| row != j)
                .map(|row| (0..n).filter(|&c| c != i).map(|c| m[row][c].clone()).collect())
                .collect();
            let cofactor: Poly<K> = determinant(&minor, r)?;
            result[i][j] = if (i + j) % 2 == 0 { cofactor } else { r.neg(&cofactor) };
        }
    }
    Ok(result)
}

/// The coordinates over their least common denominator: the numerators and
/// the denominator (`_numerators`).
fn numerators<K: Domain>(coefficients: &[Frac<K>], r: &PolynomialRing<K>) -> (Vec<Poly<K>>, Poly<K>) {
    let mut d: Poly<K> = r.one();
    for c in coefficients {
        if !c.numer.is_empty() && c.denom != d && !r.is_one(&c.denom) {
            d = r.lcm(&d, &c.denom);
        }
    }
    let values: Vec<Poly<K>> = coefficients
        .iter()
        .map(|c| {
            if c.numer.is_empty() {
                r.zero()
            } else if c.denom == d {
                c.numer.clone()
            } else {
                let cofactor: Poly<K> = r
                    .exquo(&d, &c.denom)
                    .expect("the denominator divides the common multiple");
                r.mul(&c.numer, &cofactor)
            }
        })
        .collect();
    (values, d)
}

/// `Y a` modulo the monic polynomial with the lower coefficients `monic`
/// (coordinates lowest degree first) (`_times_generator`).
fn times_generator<K: Domain>(a: &[Poly<K>], monic: &[Poly<K>], r: &PolynomialRing<K>) -> Vec<Poly<K>> {
    let n: usize = monic.len();
    let top: &Poly<K> = &a[n - 1];
    let mut shifted: Vec<Poly<K>> = vec![r.zero()];
    shifted.extend_from_slice(&a[..n - 1]);
    if !top.is_empty() {
        for (u, v) in shifted.iter_mut().zip(monic) {
            if !v.is_empty() {
                *u = r.sub(u, &r.mul(top, v));
            }
        }
    }
    shifted
}

/// `(Y, D)` with `Y/D` the solution `X` of the square system `A X = B` given
/// by the augmented rows `[A | B]` over `K[x]`, `D` plus or minus `det A` and
/// `Y` (one row per unknown, one column per right-hand side) polynomial:
/// Bareiss's fraction-free elimination, then the back substitution of `Y =
/// D X` with exact divisions (Cramer's rule makes `D X` polynomial); `None`
/// when `A` is singular (`_solve_fraction_free`).
#[allow(clippy::type_complexity)]
fn solve_fraction_free<K: Domain>(
    system: &Matrix<Poly<K>>,
    r: &PolynomialRing<K>,
) -> PolyResult<Option<(Matrix<Poly<K>>, Poly<K>)>> {
    let n: usize = system.len();
    let width: usize = system[0].len();
    let mut m: Matrix<Poly<K>> = system.clone();
    let mut previous: Poly<K> = r.one();
    for k in 0..n {
        if m[k][k].is_empty() {
            let Some(swap) = (k + 1..n).find(|&i| !m[i][k].is_empty()) else {
                return Ok(None);
            };
            m.swap(k, swap);
        }
        let pivot_row: Vec<Poly<K>> = m[k].clone();
        let pivot: &Poly<K> = &pivot_row[k];
        for i in k + 1..n {
            crate::timeout::check_infallible();
            let factor: Poly<K> = std::mem::take(&mut m[i][k]);
            for j in k + 1..width {
                let mut value: Poly<K> = if m[i][j].is_empty() {
                    r.zero()
                } else {
                    r.mul(&m[i][j], pivot)
                };
                if !factor.is_empty() && !pivot_row[j].is_empty() {
                    value = r.sub(&value, &r.mul(&factor, &pivot_row[j]));
                }
                m[i][j] = if value.is_empty() {
                    value
                } else {
                    r.exquo(&value, &previous)?
                };
            }
        }
        previous = pivot_row[k].clone();
    }
    let d: Poly<K> = m[n - 1][n - 1].clone();
    let mut y: Matrix<Poly<K>> = vec![vec![r.zero(); width - n]; n];
    for column in 0..width - n {
        for i in (0..n).rev() {
            crate::timeout::check_infallible();
            let mut total: Poly<K> = if m[i][n + column].is_empty() {
                r.zero()
            } else {
                r.mul(&d, &m[i][n + column])
            };
            for j in i + 1..n {
                if !m[i][j].is_empty() && !y[j][column].is_empty() {
                    total = r.sub(&total, &r.mul(&m[i][j], &y[j][column]));
                }
            }
            y[i][column] = if total.is_empty() {
                total
            } else {
                r.exquo(&total, &m[i][i])?
            };
        }
    }
    Ok(Some((y, d)))
}

// ---------------------------------------------------------------------
// Trager's algorithm on polynomial matrices, the linear algebra modulo the
// square factors of the discriminant

/// The entries of `row` reduced modulo `d` (`_reduced`).
fn reduced_row<K: Domain>(row: &[Poly<K>], d: &Poly<K>, r: &PolynomialRing<K>) -> PolyResult<Vec<Poly<K>>> {
    row.iter()
        .map(|c| if c.len() >= d.len() { r.rem(c, d) } else { Ok(c.clone()) })
        .collect()
}

fn is_zero_row<T>(row: &[Vec<T>]) -> bool {
    row.iter().all(|c| c.is_empty())
}

/// The rows reduced modulo `d`, without the zero ones.
fn reduced_rows<K: Domain>(rows: &Matrix<Poly<K>>, d: &Poly<K>, r: &PolynomialRing<K>) -> PolyResult<Matrix<Poly<K>>> {
    let mut result: Matrix<Poly<K>> = Vec::new();
    for row in rows {
        let row: Vec<Poly<K>> = reduced_row(row, d, r)?;
        if !is_zero_row(&row) {
            result.push(row);
        }
    }
    Ok(result)
}

/// `a - q b` entry by entry.
fn row_minus<K: Domain>(a: &[Poly<K>], q: &Poly<K>, b: &[Poly<K>], r: &PolynomialRing<K>) -> Vec<Poly<K>> {
    a.iter()
        .zip(b)
        .map(|(u, v)| {
            if v.is_empty() {
                u.clone()
            } else {
                r.sub(u, &r.mul(q, v))
            }
        })
        .collect()
}

/// `p` made monic (`_monic`).
fn monic_poly<K: Domain>(p: &Poly<K>, k: &K) -> PolyResult<Poly<K>> {
    if k.is_one(&p[0]) {
        return Ok(p.clone());
    }
    let inverse: K::Elem = k.invert(&p[0])?;
    Ok(p.iter().map(|c| k.mul(c, &inverse)).collect())
}

/// A factor of the modulus with the echelon rows modulo it, by pivot column.
type EchelonPart<K> = (Poly<K>, BTreeMap<usize, Vec<Poly<K>>>);

/// Gaussian elimination of `rows` over `K[x]/(D)`, `D` monic and squarefree,
/// as over a field (dynamic evaluation, Della Dora, Dicrescenzo and Duval,
/// 1985): an entry that is a zero divisor splits `D` by its gcd and the
/// elimination restarts on both factors. The parts `D_i` (monic, pairwise
/// coprime, of product `D`) with, for each, the echelon rows by pivot
/// column (zero before it, one there, entries reduced modulo `D_i`)
/// (`_echelon_parts`).
fn echelon_parts<K: Domain>(
    rows: &Matrix<Poly<K>>,
    d: &Poly<K>,
    m: usize,
    r: &PolynomialRing<K>,
) -> PolyResult<Vec<EchelonPart<K>>> {
    let mut result: Vec<EchelonPart<K>> = Vec::new();
    let mut work: Vec<Poly<K>> = vec![d.clone()];
    'parts: while let Some(part) = work.pop() {
        if dup_degree(&part) <= 0 {
            continue;
        }
        let mut pending: Matrix<Poly<K>> = reduced_rows(rows, &part, r)?;
        let mut pivots: BTreeMap<usize, Vec<Poly<K>>> = BTreeMap::new();
        for c in 0..m {
            crate::timeout::check_infallible();
            let Some(chosen) = pending.iter().position(|row| !row[c].is_empty()) else {
                continue;
            };
            let g: Poly<K> = r.gcd(&pending[chosen][c], &part);
            if dup_degree(&g) > 0 {
                let cofactor: Poly<K> = r.exquo(&part, &g)?;
                work.push(g);
                work.push(cofactor);
                continue 'parts;
            }
            let row: Vec<Poly<K>> = pending.remove(chosen);
            let (s, _, _) = r.gcdex(&row[c], &part)?;
            let scaled: Vec<Poly<K>> = row[c + 1..]
                .iter()
                .map(|a| if a.is_empty() { r.zero() } else { r.mul(&s, a) })
                .collect();
            let tail: Vec<Poly<K>> = reduced_row(&scaled, &part, r)?;
            let mut remaining: Matrix<Poly<K>> = Vec::with_capacity(pending.len());
            for mut other in pending {
                let factor: Poly<K> = std::mem::take(&mut other[c]);
                if !factor.is_empty() {
                    crate::timeout::check_infallible();
                    let rest: Vec<Poly<K>> = reduced_row(&row_minus(&other[c + 1..], &factor, &tail, r), &part, r)?;
                    other.truncate(c + 1);
                    other.extend(rest);
                }
                if !is_zero_row(&other) {
                    remaining.push(other);
                }
            }
            pending = remaining;
            let mut echelon: Vec<Poly<K>> = vec![r.zero(); c];
            echelon.push(r.one());
            echelon.extend(tail);
            pivots.insert(c, echelon);
        }
        result.push((part, pivots));
    }
    Ok(result)
}

/// [`hnf_modulo`] for a squarefree `D`: the module is the vectors whose
/// residues modulo each part `D_i` of [`echelon_parts`] lie in the span of
/// its echelon rows, so that its pivot at column `c` is the product of the
/// parts without a pivot there and a row with that pivot is the vector
/// congruent modulo each `D_i` to the pivot times its echelon row at `c`
/// (zero when there is none), by the Chinese remainder theorem; the entries
/// above the pivots are then reduced, which gives the Hermite normal form
/// (unique, so the same as the general algorithm's) (`_hnf_squarefree`).
pub fn hnf_squarefree<K: Domain>(
    rows: &Matrix<Poly<K>>,
    d: &Poly<K>,
    m: usize,
    r: &PolynomialRing<K>,
    k: &K,
) -> PolyResult<Matrix<Poly<K>>> {
    let d: Poly<K> = monic_poly(d, k)?;
    let parts: Vec<EchelonPart<K>> = echelon_parts(rows, &d, m, r)?;
    // the idempotents E_i = 1 mod D_i, 0 mod D_j (j != i)
    let mut idempotents: Vec<Poly<K>> = Vec::with_capacity(parts.len());
    for (part, _) in &parts {
        let cofactor: Poly<K> = r.exquo(&d, part)?;
        let (s, _, _) = r.gcdex(&cofactor, part)?;
        idempotents.push(r.rem(&r.mul(&s, &cofactor), &d)?);
    }
    let mut result: Matrix<Poly<K>> = Vec::with_capacity(m);
    for c in 0..m {
        crate::timeout::check_infallible();
        let mut h: Poly<K> = r.one();
        for (part, pivots) in &parts {
            if !pivots.contains_key(&c) {
                h = r.mul(&h, part);
            }
        }
        let mut row: Vec<Poly<K>> = vec![r.zero(); m];
        if dup_degree(&h) < dup_degree(&d) {
            for ((_, pivots), idempotent) in parts.iter().zip(&idempotents) {
                let Some(echelon) = pivots.get(&c) else {
                    continue;
                };
                let scale: Poly<K> = r.rem(&r.mul(&h, idempotent), &d)?;
                for j in c + 1..m {
                    if !echelon[j].is_empty() {
                        row[j] = r.add(&row[j], &r.mul(&scale, &echelon[j]));
                    }
                }
            }
            row = reduced_row(&row, &d, r)?;
        }
        row[c] = h;
        result.push(row);
    }
    reduce_above_pivots(&mut result, m, r)?;
    Ok(result)
}

/// The entries above each pivot of a triangular matrix reduced modulo the
/// pivot, in place (`_reduce_above_pivots`).
fn reduce_above_pivots<K: Domain>(result: &mut Matrix<Poly<K>>, m: usize, r: &PolynomialRing<K>) -> PolyResult<()> {
    for j in 0..m {
        for i in 0..j {
            if !result[i][j].is_empty() && result[i][j].len() >= result[j][j].len() {
                let q: Poly<K> = r.quo(&result[i][j], &result[j][j])?;
                let reduced: Vec<Poly<K>> = row_minus(&result[i], &q, &result[j], r);
                result[i] = reduced;
            }
        }
    }
    Ok(())
}

/// The Hermite normal form of the `K[x]`-module generated by `rows`
/// (vectors of `m` polynomials) and `D K[x]^m`: `m` rows, the `i`-th zero
/// before column `i`, its entry there (the pivot) a monic divisor of `D`,
/// the entries above a pivot of smaller degree than it.
///
/// The algorithm of Domich, Kannan and Trotter (*Hermite normal form
/// computation using modulo determinant arithmetic*, Math. Oper. Res. 12
/// (1987)) over the Euclidean ring `K[x]`: the module contains `D e_c` for
/// every column `c`, so that every entry is kept reduced modulo `D`; the
/// rows are combined by the Euclidean algorithm on their entries of the
/// current column, and the pivot `g` found is replaced by `h = gcd(g, D) = s
/// g + t D` through the unimodular transformation `[[s, t], [-D/h, g/h]]` of
/// the pivot row and `D e_c`, whose second row, `-(D/h)` times the pivot row
/// outside column `c`, joins the rows of the next columns (`_hnf_modulo`).
pub fn hnf_modulo<K: Domain>(
    rows: &Matrix<Poly<K>>,
    d: &Poly<K>,
    m: usize,
    r: &PolynomialRing<K>,
    k: &K,
) -> PolyResult<Matrix<Poly<K>>> {
    let d: Poly<K> = monic_poly(d, k)?;
    let mut pool: Matrix<Poly<K>> = reduced_rows(rows, &d, r)?;
    let mut result: Matrix<Poly<K>> = Vec::with_capacity(m);
    for c in 0..m {
        let mut pivot: Option<Vec<Poly<K>>> = None;
        let mut rest: Matrix<Poly<K>> = Vec::new();
        for row in pool {
            if row[c].is_empty() {
                rest.push(row);
                continue;
            }
            let Some(mut current) = pivot.take() else {
                pivot = Some(row);
                continue;
            };
            // the Euclidean algorithm on the entries of column c
            let mut other: Vec<Poly<K>> = row;
            if other[c].len() < current[c].len() {
                std::mem::swap(&mut current, &mut other);
            }
            while !other[c].is_empty() {
                crate::timeout::check_infallible();
                let q: Poly<K> = r.quo(&other[c], &current[c])?;
                other = reduced_row(&row_minus(&other, &q, &current, r), &d, r)?;
                if !other[c].is_empty() {
                    std::mem::swap(&mut current, &mut other);
                }
            }
            if !is_zero_row(&other) {
                rest.push(other);
            }
            pivot = Some(current);
        }
        let mut row: Vec<Poly<K>> = vec![r.zero(); c];
        let Some(pivot) = pivot else {
            row.push(d.clone());
            row.resize(m, r.zero());
            result.push(row);
            pool = rest;
            continue;
        };
        let (s, _, h) = r.gcdex(&pivot[c], &d)?;
        let cofactor: Poly<K> = r.exquo(&d, &h)?;
        let times = |factor: &Poly<K>| -> PolyResult<Vec<Poly<K>>> {
            let scaled: Vec<Poly<K>> = pivot[c + 1..].iter().map(|a| r.mul(factor, a)).collect();
            reduced_row(&scaled, &d, r)
        };
        if dup_degree(&cofactor) > 0 {
            let mut extra: Vec<Poly<K>> = vec![r.zero(); c + 1];
            extra.extend(times(&cofactor)?);
            if !is_zero_row(&extra) {
                rest.push(extra);
            }
        }
        row.push(h);
        row.extend(times(&s)?);
        result.push(row);
        pool = rest;
    }
    reduce_above_pivots(&mut result, m, r)?;
    Ok(result)
}

/// The polynomial vector `c` with `c B = v` for `B` upper triangular (the
/// divisions are exact: `Value` otherwise) (`_solve_triangular`).
fn solve_triangular<K: Domain>(v: &[Poly<K>], b: &Matrix<Poly<K>>, r: &PolynomialRing<K>) -> PolyResult<Vec<Poly<K>>> {
    let mut c: Vec<Poly<K>> = Vec::with_capacity(b.len());
    for j in 0..b.len() {
        let mut s: Poly<K> = v[j].clone();
        for i in 0..j {
            if !c[i].is_empty() && !b[i][j].is_empty() {
                s = r.sub(&s, &r.mul(&c[i], &b[i][j]));
            }
        }
        c.push(if s.is_empty() { s } else { r.exquo(&s, &b[j][j])? });
    }
    Ok(c)
}

/// An order of a function field over `K[x]`: the module `(1/d) B`, `B` the
/// rows of its Hermite normal form (upper triangular) in the coordinates of
/// the powers `1, Y, ..., Y^(n-1)` of an integral generator, with `monic`
/// (the coefficients `a_0, ..., a_(n-1)` of the monic polynomial of `Y`,
/// polynomials, lowest degree first) and its multiplication table:
/// `table[i][j]` the coordinates of `w_i w_j` in the basis (`_Order`).
struct Order<K: Domain> {
    b: Matrix<Poly<K>>,
    d: Poly<K>,
    n: usize,
    monic: Vec<Poly<K>>,
    table: Vec<Vec<Vec<Poly<K>>>>,
}

impl<K: Domain> Order<K> {
    fn new(b: Matrix<Poly<K>>, d: Poly<K>, monic: Vec<Poly<K>>, r: &PolynomialRing<K>) -> PolyResult<Order<K>> {
        let n: usize = monic.len();
        let mut table: Vec<Vec<Vec<Poly<K>>>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut products: Vec<Vec<Poly<K>>> = Vec::with_capacity(n);
            for j in 0..n {
                if j < i {
                    products.push(table[j][i].clone());
                    continue;
                }
                crate::timeout::check_infallible();
                // d^2 w_i w_j in the coordinates of the powers, divided by d
                let mut product: Vec<Poly<K>> = product_in_powers(&b[i], &b[j], &monic, r);
                for c in product.iter_mut() {
                    if !c.is_empty() {
                        *c = r.exquo(c, &d)?;
                    }
                }
                products.push(solve_triangular(&product, &b, r)?);
            }
            table.push(products);
        }
        Ok(Order { b, d, n, monic, table })
    }

    /// `(Tr(w_i w_j))`, from the traces of the powers of `Y`
    /// (`trace_matrix`).
    fn trace_matrix(&self, power_traces: &[Poly<K>], r: &PolynomialRing<K>) -> PolyResult<Matrix<Poly<K>>> {
        let n: usize = self.n;
        let mut traces: Vec<Poly<K>> = Vec::with_capacity(n);
        for row in &self.b {
            let total: Poly<K> = sum_of_products(row, power_traces, r);
            traces.push(if total.is_empty() {
                total
            } else {
                r.exquo(&total, &self.d)?
            });
        }
        let mut matrix: Matrix<Poly<K>> = vec![vec![r.zero(); n]; n];
        for i in 0..n {
            for j in i..n {
                let total: Poly<K> = sum_of_products(&self.table[i][j], &traces, r);
                matrix[j][i] = total.clone();
                matrix[i][j] = total;
            }
        }
        Ok(matrix)
    }
}

fn sum_of_products<K: Domain>(a: &[Poly<K>], b: &[Poly<K>], r: &PolynomialRing<K>) -> Poly<K> {
    let mut total: Poly<K> = r.zero();
    for (u, v) in a.iter().zip(b) {
        if !u.is_empty() && !v.is_empty() {
            total = r.add(&total, &r.mul(u, v));
        }
    }
    total
}

/// The product of two polynomials in `Y` of degree below `n` (coefficients
/// lowest degree first) reduced modulo the monic polynomial `Y^n + a_(n-1)
/// Y^(n-1) + ... + a_0` (`_product_in_powers`).
fn product_in_powers<K: Domain>(
    a: &[Poly<K>],
    b: &[Poly<K>],
    monic: &[Poly<K>],
    r: &PolynomialRing<K>,
) -> Vec<Poly<K>> {
    let n: usize = monic.len();
    let mut product: Vec<Poly<K>> = vec![r.zero(); 2 * n - 1];
    for (i, u) in a.iter().enumerate() {
        if u.is_empty() {
            continue;
        }
        for (j, v) in b.iter().enumerate() {
            if !v.is_empty() {
                product[i + j] = r.add(&product[i + j], &r.mul(u, v));
            }
        }
    }
    for k in (n..2 * n - 1).rev() {
        let c: Poly<K> = std::mem::take(&mut product[k]);
        if c.is_empty() {
            continue;
        }
        for (i, a_i) in monic.iter().enumerate() {
            if !a_i.is_empty() {
                product[k - n + i] = r.sub(&product[k - n + i], &r.mul(&c, a_i));
            }
        }
    }
    product.truncate(n);
    product
}

/// `Tr(Y^k)` for `k < n` by Newton's identities (`monic` the coefficients
/// `a_0, ..., a_(n-1)` of the monic polynomial of `Y`)
/// (`_power_traces_of`).
fn power_traces_of<K: Domain>(monic: &[Poly<K>], r: &PolynomialRing<K>) -> Vec<Poly<K>> {
    let n: usize = monic.len();
    let mut p: Vec<Poly<K>> = vec![r.from_int(n as i64)];
    for k in 1..n {
        let mut total: Poly<K> = r.mul(&r.from_int(-(k as i64)), &monic[n - k]);
        for i in 1..k {
            if !monic[n - i].is_empty() && !p[k - i].is_empty() {
                total = r.sub(&total, &r.mul(&monic[n - i], &p[k - i]));
            }
        }
        p.push(total);
    }
    p
}

/// One step of Trager's algorithm: the idealizer of the `Q`-trace radical
/// `J` of `order` and its index over the order (a monic divisor of a power
/// of `Q`), or `None` when they are equal (the order is maximal at the
/// factors of `Q`).
///
/// `Q` is squarefree ([`hnf_squarefree`]).
///
/// `Q V <= J <= V`, so that `J` is found modulo `Q`: the vectors `u` with `u
/// T = 0 (mod Q)` (`T` the trace matrix) are the second block of the rows of
/// the Hermite normal form of `[T | I]` and `Q K[x]^(2n)` whose first block
/// is zero. The idealizer `{u : u J <= J}` lies in `Q^(-1) V`; in the
/// coordinates of `V` it is the dual `{u : u . c in K[x] for c in C}` of the
/// module `C` spanned by the columns of the matrices `X_k = M_k A^(-1)`
/// (`M_k` the multiplication by the `k`-th element of `J`, `A` the rows of
/// `J`), which contains `Q K[x]^n` and is found modulo `Q`: with `G` its
/// Hermite normal form, the idealizer is spanned by the rows of
/// `(G^T)^(-1)` and its index over `V` is `det G` (`_enlarged`).
fn enlarged<K: Domain>(
    order: &Order<K>,
    q: &Poly<K>,
    r: &PolynomialRing<K>,
    k: &K,
) -> PolyResult<Option<(Order<K>, Poly<K>)>> {
    let n: usize = order.n;
    let traces: Matrix<Poly<K>> = order.trace_matrix(&power_traces_of(&order.monic, r), r)?;
    let mut rows: Matrix<Poly<K>> = Vec::with_capacity(n);
    for (i, trace_row) in traces.iter().enumerate() {
        let mut row: Vec<Poly<K>> = reduced_row(trace_row, q, r)?;
        row.extend((0..n).map(|j| if j == i { r.one() } else { r.zero() }));
        rows.push(row);
    }
    let a: Matrix<Poly<K>> = hnf_squarefree(&rows, q, 2 * n, r, k)?[n..]
        .iter()
        .map(|row| row[n..].to_vec())
        .collect();
    let mut columns: Matrix<Poly<K>> = Vec::with_capacity(n * n);
    for a_k in &a {
        let mut x: Matrix<Poly<K>> = Vec::with_capacity(n);
        for i in 0..n {
            crate::timeout::check_infallible();
            let mut m_ki: Vec<Poly<K>> = vec![r.zero(); n];
            for (m, c) in a_k.iter().enumerate() {
                if c.is_empty() {
                    continue;
                }
                for (u, v) in m_ki.iter_mut().zip(&order.table[i][m]) {
                    if !v.is_empty() {
                        *u = r.add(u, &r.mul(c, v));
                    }
                }
            }
            x.push(solve_triangular(&m_ki, &a, r)?);
        }
        for l in 0..n {
            let column: Vec<Poly<K>> = x.iter().map(|row| row[l].clone()).collect();
            columns.push(reduced_row(&column, q, r)?);
        }
    }
    let g: Matrix<Poly<K>> = hnf_squarefree(&columns, q, n, r, k)?;
    let mut index: Poly<K> = r.one();
    for i in 0..n {
        index = r.mul(&index, &g[i][i]);
    }
    if dup_degree(&index) <= 0 {
        return Ok(None);
    }
    // S = Q (G^T)^{-1}, G^T lower triangular: the rows of S/Q span the
    // idealizer in the coordinates of the order
    let mut s: Matrix<Poly<K>> = vec![vec![r.zero(); n]; n];
    for j in 0..n {
        for i in j..n {
            let mut total: Poly<K> = if i == j { q.clone() } else { r.zero() };
            for l in j..i {
                if !g[l][i].is_empty() && !s[l][j].is_empty() {
                    total = r.sub(&total, &r.mul(&g[l][i], &s[l][j]));
                }
            }
            s[i][j] = if total.is_empty() {
                total
            } else {
                r.exquo(&total, &g[i][i])?
            };
        }
    }
    // in the coordinates of the powers: (S B)/(Q d), the module containing
    // Q d K[x]^n since the order contains the powers of Y
    let mut d: Poly<K> = r.mul(q, &order.d);
    let mut p: Matrix<Poly<K>> = Vec::with_capacity(n);
    for s_i in &s {
        let mut row: Vec<Poly<K>> = vec![r.zero(); n];
        for (c, b_l) in s_i.iter().zip(&order.b) {
            if c.is_empty() {
                continue;
            }
            for (u, v) in row.iter_mut().zip(b_l) {
                if !v.is_empty() {
                    *u = r.add(u, &r.mul(c, v));
                }
            }
        }
        p.push(row);
    }
    let mut h: Matrix<Poly<K>> = hnf_modulo(&p, &d, n, r, k)?;
    let mut content: Poly<K> = d.clone();
    for c in h.iter().flatten() {
        if !c.is_empty() {
            content = r.gcd(&content, c);
            if dup_degree(&content) == 0 {
                break;
            }
        }
    }
    if dup_degree(&content) > 0 {
        for c in h.iter_mut().flatten() {
            if !c.is_empty() {
                *c = r.exquo(c, &content)?;
            }
        }
        d = r.exquo(&d, &content)?;
    }
    Ok(Some((
        Order::new(h, monic_poly(&d, k)?, order.monic.clone(), r)?,
        index,
    )))
}

/// The pairwise coprime squarefree `pieces` (with their multiplicities)
/// split until the valuation of `p` is the same at every root of each, with
/// these valuations: `(piece, multiplicity, valuation)` (`_valuations`).
fn valuations<K: Domain>(
    pieces: Vec<(Poly<K>, usize)>,
    p: &Poly<K>,
    r: &PolynomialRing<K>,
) -> PolyResult<Vec<(Poly<K>, usize, usize)>> {
    let mut result: Vec<(Poly<K>, usize, usize)> = Vec::new();
    let mut stack: Vec<(Poly<K>, usize)> = pieces;
    while let Some((piece, multiplicity)) = stack.pop() {
        let mut rest: Poly<K> = p.clone();
        let mut v: usize = 0;
        loop {
            let g: Poly<K> = r.gcd(&rest, &piece);
            if dup_degree(&g) <= 0 {
                result.push((piece, multiplicity, v));
                break;
            }
            if dup_degree(&g) < dup_degree(&piece) {
                let cofactor: Poly<K> = r.exquo(&piece, &g)?;
                stack.push((g, multiplicity));
                stack.push((cofactor, multiplicity));
                break;
            }
            rest = r.exquo(&rest, &piece)?;
            v += 1;
        }
    }
    Ok(result)
}

/// The integral closure of `K[x]` in the function field of the curve `sum_i
/// a_i y^i` (`curve` the coefficients from `a_n`, polynomials): its basis in
/// the coordinates of the powers of `Y = a_n y`, as rows over a common
/// denominator.
///
/// Trager's algorithm on an integral generator `Y' = c y` with `c` the least
/// divisor of `a_n` (over its squarefree factors) for which it is integral,
/// so that the first order `K[x][Y']` is as large as possible; the steps
/// work at the square factors of the discriminant at which the order is not
/// yet known to be maximal, the others being dropped as soon as a step does
/// not enlarge the order there (Trager's criterion holds locally: the
/// idealizer is formed factor by factor) (`_maximal_order`).
fn maximal_order<K: Domain>(curve: &[Poly<K>], r: &PolynomialRing<K>, k: &K) -> PolyResult<(Matrix<Poly<K>>, Poly<K>)> {
    let n: usize = curve.len() - 1;
    let a_n: &Poly<K> = &curve[0];
    let mut c: Poly<K> = r.one();
    if dup_degree(a_n) > 0 {
        for (s, j) in dup_sqf_list(a_n, k).1 {
            let mut exponent: usize = 0;
            for i in 0..n {
                let mut a: Poly<K> = curve[n - i].clone(); // the coefficient of y^i
                if a.is_empty() {
                    continue;
                }
                let mut v: usize = 0;
                while v < j {
                    let (q, rest) = dup_div(&a, &s, k)?;
                    if !rest.is_empty() {
                        break;
                    }
                    a = q;
                    v += 1;
                }
                exponent = exponent.max((j - v).div_ceil(n - i));
            }
            c = r.mul(&c, &r.pow(&s, exponent as u64));
        }
    }
    // Y'^n + sum_i a_i c^(n - i)/a_n Y'^i
    let mut monic: Vec<Poly<K>> = Vec::with_capacity(n);
    for i in 0..n {
        let a: &Poly<K> = &curve[n - i];
        monic.push(if a.is_empty() {
            r.zero()
        } else {
            r.exquo(&r.mul(a, &r.pow(&c, (n - i) as u64)), a_n)?
        });
    }
    let identity: Matrix<Poly<K>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { r.one() } else { r.zero() }).collect())
        .collect();
    let mut order: Order<K> = Order::new(identity, r.one(), monic, r)?;
    let disc: Poly<K> = determinant(&order.trace_matrix(&power_traces_of(&order.monic, r), r)?, r)?;
    if disc.is_empty() {
        return Err(value_error("the curve is not squarefree".to_string()));
    }
    let mut pieces: Vec<(Poly<K>, usize)> = dup_sqf_list(&disc, k).1.into_iter().filter(|(_, m)| *m >= 2).collect();
    while !pieces.is_empty() {
        let mut q: Poly<K> = r.one();
        for (f, _) in &pieces {
            q = r.mul(&q, f);
        }
        let Some((larger, index)) = enlarged(&order, &q, r, k)? else {
            break;
        };
        order = larger;
        pieces = valuations::<K>(pieces, &index, r)?
            .into_iter()
            .filter(|(_, m, v)| *v > 0 && *m >= 2 * v + 2)
            .map(|(f, m, v)| (f, m - 2 * v))
            .collect();
    }
    // Y' = Y/u with u = a_n/c: sum_j b_j Y'^j / d = sum_j b_j u^(n-1-j) Y^j / (u^(n-1) d)
    let u: Poly<K> = r.exquo(a_n, &c)?;
    let mut powers: Vec<Poly<K>> = vec![r.one()];
    for i in 1..n {
        let next: Poly<K> = r.mul(&powers[i - 1], &u);
        powers.push(next);
    }
    let rows: Matrix<Poly<K>> = order
        .b
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, b)| {
                    if b.is_empty() {
                        r.zero()
                    } else {
                        r.mul(b, &powers[n - 1 - j])
                    }
                })
                .collect()
        })
        .collect();
    let denominator: Poly<K> = r.mul(&order.d, &powers[n - 1]);
    Ok((rows, denominator))
}

/// An integral basis of the function field of the curve `F(x, y) = 0`
/// over `QQ`, or the rational functions of the other symbols of `F`
/// (`integral_basis`).
pub fn integral_basis(f: &Basic, x: &Basic, y: &Basic) -> PolyResult<Vec<Basic>> {
    let parameters: Vec<Basic> = parameters_of(f, x, y);
    if !parameters.is_empty() {
        let k = SparseFractionField::new(SparsePolynomialRing::sympy(
            QQ,
            parameters.iter().map(name_of).collect(),
        ));
        let field = function_field(f, x, y, k)?;
        return field.integral_basis()?.iter().map(|w| field.as_expr(w)).collect();
    }
    let field = function_field(f, x, y, QQ)?;
    field.integral_basis()?.iter().map(|w| field.as_expr(w)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::printing::sstr;
    use crate::core::Symbol;

    fn shown(basis: &[Basic]) -> Vec<String> {
        basis.iter().map(sstr).collect()
    }

    #[test]
    fn docstring_examples() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let p = |e: Basic, n: i64| pow(&e, &Basic::int(n)).unwrap();
        // y**2 - x**3: [1, y/x]
        let cusp: Basic = add(&[p(y.clone(), 2), mul(&[Basic::negative_one(), p(x.clone(), 3)]).unwrap()]).unwrap();
        assert_eq!(shown(&integral_basis(&cusp, &x, &y).unwrap()), vec!["1", "y/x"]);
        // x*y**2 - 1: [1, x*y]
        let hyperbola: Basic = add(&[mul(&[x.clone(), p(y.clone(), 2)]).unwrap(), Basic::negative_one()]).unwrap();
        assert_eq!(shown(&integral_basis(&hyperbola, &x, &y).unwrap()), vec!["1", "x*y"]);
    }

    /// The bases of the curves of three square roots, of `sqrt` and a
    /// fourth root, and of a square root and a cube root, as in Python.
    #[test]
    fn bases_of_degree_six_and_eight() {
        use crate::core::parsing::parse;
        let (x, y): (Basic, Basic) = (parse("x", true).unwrap(), parse("y", true).unwrap());
        for (curve, expected) in [
            ("9*x**4 - 28*x**3*y**2 + 36*x**3 + 30*x**2*y**4 - 84*x**2*y**2 + 30*x**2 - 12*x*y**6 + 60*x*y**4 - 68*x*y**2 - 12*x + y**8 - 12*y**6 + 38*y**4 - 12*y**2 + 1", "[1, y**2, y**3, y**4, y**5, y**6, (-9*x*y**7/256 - 27*x*y**3/16 - 9*y**7/256 + 9*y**5/16 - 27*y**3/16 + y)/(x**2 + 2*x - 1/3), y**7]"),
            ("x**4 - 4*x**3*y**2 + 2*x**3 + 6*x**2*y**4 - 24*x**2*y**2 + 3*x**2 - 4*x*y**6 + 10*x*y**4 - 24*x*y**2 + 2*x + y**8 - 4*y**6 + 6*y**4 - 4*y**2 + 1", "[y**2, y**3, y**4, y**5, (4*x*y**6/5 - 4*x*y**4/5 + 76*x*y**2/25 + 29*y**6/25 - 9*y**4/5 + 19*y**2/5 + 1)/(x**2 + 9*x/4 + 1), y**6, (439*x**3*y**7/500 - 31*x**3*y**5/25 + 76*x**3*y**3/25 + 4427*x**2*y**7/2000 - 359*x**2*y**5/100 + 956*x**2*y**3/125 + 4427*x*y**7/2000 - 96*x*y**5/25 + 3949*x*y**3/500 + 699*y**7/500 - 13*y**5/5 + 576*y**3/125 + y)/(x**4 + 13*x**3/4 + 17*x**2/4 + 13*x/4 + 1), y**7]"),
            ("-x**3 + 3*x**2*y**2 - 6*x**2*y + x**2 - 3*x*y**4 - 2*x*y**3 - 6*x*y + 2*x + y**6 - 2*y**3 + 1", "[y, y**2, y**3, y**4, (8*x**2*y**5/9 - 128*x**2*y**4/273 + 80*x**2*y**3/91 - 128*x**2*y**2/63 + 424*x**2*y/273 + 81*x*y**5/728 + 10*x*y**4/273 - 185*x*y**3/364 - 6*x*y**2/7 - 1961*x*y/2184 + 657*y**5/728 - 27*y**4/91 + 5*y**3/4 - 12*y**2/7 + 477*y/728 + 1)/(x**3 + 27*x**2/64 + 27*x/32 + 27/64), y**5]"),
        ] {
            let basis: Vec<Basic> = integral_basis(&parse(curve, true).unwrap(), &x, &y).unwrap();
            assert_eq!(format!("[{}]", shown(&basis).join(", ")), expected);
        }
    }

    /// The Gaussian elimination over `K[x]/(D)` with the splittings of `D`
    /// and the Chinese remainder theorem give the Hermite normal form of the
    /// Euclidean algorithm (it is unique).
    #[test]
    fn hermite_forms_modulo_a_squarefree_polynomial() {
        let r = PolynomialRing::new(QQ, "x");
        let linear = |a: i64| -> Vec<Rat> { vec![rat(1, 1), rat(a, 1)] };
        let factors: Vec<Vec<Rat>> = vec![linear(0), linear(-1), linear(2), vec![rat(1, 1), rat(0, 1), rat(1, 1)]];
        let d: Vec<Rat> = factors.iter().fold(r.one(), |total, f| r.mul(&total, f));
        for s in 0..30i64 {
            let m: usize = 1 + (s % 4) as usize;
            let rows: Matrix<Vec<Rat>> = (0..1 + s % 5)
                .map(|i| {
                    (0..m as i64)
                        .map(|j| {
                            let t: i64 = 31 * s + 7 * i + 3 * j;
                            let p: Vec<Rat> =
                                dup_strip(&[rat(t % 5 - 2, 1), rat(t % 7 - 3, 2), rat(t % 3 - 1, 1)], &QQ);
                            r.rem(&r.mul(&p, &factors[(t % 4) as usize]), &d).unwrap()
                        })
                        .collect()
                })
                .collect();
            assert_eq!(
                hnf_squarefree(&rows, &d, m, &r, &QQ).unwrap(),
                hnf_modulo(&rows, &d, m, &r, &QQ).unwrap()
            );
        }
    }

    #[test]
    fn products_and_inverses() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let p = |e: &Basic, n: i64| pow(e, &Basic::int(n)).unwrap();
        // x*y**3 - x - 1
        let curve: Basic = add(&[
            mul(&[x.clone(), p(&y, 3)]).unwrap(),
            mul(&[Basic::negative_one(), x.clone()]).unwrap(),
            Basic::negative_one(),
        ])
        .unwrap();
        let field = function_field(&curve, &x, &y, QQ).unwrap();
        let e = field
            .element(&add(&[y.clone(), div(&p(&y, 2), &x).unwrap(), x.clone()]).unwrap())
            .unwrap();
        assert_eq!(field.mul(&e, &field.invert(&e).unwrap()), field.one());
        assert!(field.invert(&field.zero()).is_err());
        // the product against the arithmetic of fractions
        let kx = &field.kx;
        let mut product: Vec<Frac<crate::polys::domains::RationalField>> = vec![kx.zero(); 5];
        for (i, u) in e.coefficients.iter().enumerate() {
            for (j, v) in e.coefficients.iter().enumerate() {
                product[i + j] = kx.add(&product[i + j], &kx.mul(u, v));
            }
        }
        assert_eq!(field.mul(&e, &e), field.element_of(field.reduce(&product)));
    }
}
