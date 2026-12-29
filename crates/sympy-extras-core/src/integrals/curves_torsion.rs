//! The torsion of the Jacobian of a plane curve, bounded by reduction
//! modulo primes: the test which decides Trager's logarithmic part, ported
//! from `sympy_extras.integrals.curves_torsion`.
//!
//! After the Hermite reduction, the integral of an algebraic function `h`
//! with simple poles is elementary exactly when every divisor `delta_j`
//! built from the residues of `h` is a *torsion* point of the Jacobian: some
//! multiple `n delta_j` is the divisor of a function. Searching `n = 1, 2,
//! ...` decides nothing when no multiple is found, unless the search is
//! bounded by the order of the torsion. This module computes such a bound
//! for a curve `C` over the rationals and divisors over a number field `K`:
//!
//! 1. **Good primes.** A prime `p` is good when it is larger than the degree
//!    `n` of the curve in `y` (so that the trace radical of the integral
//!    basis computation is the nilradical), when the reduction of the
//!    equation is still of degree `n` in `y` and squarefree, when the field
//!    of constants of the reduction is `GF(p)` and its genus is the genus `g`
//!    of `C`, and when `K` has a prime of degree one above `p`. The geometric
//!    genus of the special fibre of a model of `C` is at most `g`: when it is
//!    `g`, the special fibre of the normalised model is a smooth curve, so
//!    `C` (and its Jacobian `J`) has good reduction at `p`.
//! 2. **Injectivity.** For a prime of good reduction, the reduction map
//!    `J(K) -> J_p(GF(p))` is injective on the torsion of order prime to `p`
//!    (Katz). So `n` divides `B = prod_l l^(e_l)` with `e_l` the least
//!    `v_l(#J_{p_i}(GF(p_i)))` over the good primes `p_i != l`.
//! 3. **The class number** `#J_p(GF(p)) = L(1)` comes from the numerator
//!    `L(T) = sum_j a_j T^j` of the zeta function of the reduced curve: with
//!    `N_k` the number of places of degree one over `GF(p^k)` and `S_k = p^k
//!    + 1 - N_k`, Newton's identities `j a_j = -sum_{i=1}^j S_i a_{j-i}` give
//!    `a_1, ..., a_g`, and the functional equation `a_{2g-j} = p^(g-j) a_j`
//!    the others. The Weil bounds are checked.
//! 4. **Counting the places.** The curve is moved by `x = N + 1/z` with `N`
//!    an element of `GF(p)` where the curve is regular, so that the places
//!    above `z = oo` are the `n` unramified places above `x = N`. Above `z_0`
//!    where the reduced equation `F(z_0, y)` keeps its degree and is
//!    squarefree, the places of degree one are the roots of `F(z_0, y)`.
//!    Above the other `z_0` the fibre `O/(z - z_0) O` of the integral
//!    closure, given by the structure constants of an integral basis, is the
//!    product of local algebras whose residue fields are those of the places
//!    above `z_0`; the `q`-th power map `phi` is linear, kills the nilradical
//!    (`q > n`), and `dim ker(phi^m - 1) = sum_i gcd(d_i, m)`, a system with
//!    an invertible matrix (Smith's gcd matrix) for the numbers of places of
//!    each degree `d <= n`.
//!
//! The finite fields are written by discrete logarithms ([`LogarithmField`],
//! Zech's logarithms for the sums), so that the counts are fast.

// References: B. M. Trager, Integration of algebraic functions, PhD thesis, MIT, 1984, chapter 6;
// M. Bronstein, Symbolic integration tutorial, ISSAC 1998, section 2; N. M. Katz, Galois properties
// of torsion points on abelian varieties, Inventiones Math. 62 (1981), appendix; H. Stichtenoth,
// Algebraic function fields and codes, 2nd ed., Springer, 2009, chapter 5.

// the matrix loops index as the Python ones do
#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::core::Dummy;
use crate::error::{arithmetic_error, value_error, zero_division, PolyError, PolyResult};
use crate::ntheory::factor_::factorint;
use crate::ntheory::generate::nextprime;
use crate::numbers::{denom, div_floor, isqrt, lcm, mod_floor, numer, Int, Rat};
use crate::polys::densearith::{dup_add, dup_mul, dup_mul_ground, dup_pow, dup_rem, dup_sub};
use crate::polys::densebasic::{dup_degree, dup_strip};
use crate::polys::densetools::{dup_diff, dup_eval, dup_monic};
use crate::polys::domains::{ConvertFrom, Domain, FiniteField, GaloisField, QQ};
use crate::polys::euclidtools::dup_gcd;
use crate::polys::functionfields::{Element, FunctionField};

/// The largest number of elements of the fields over which the places are
/// counted (the counts take a time proportional to it)
/// (`FIELD_SIZE_LIMIT`).
pub const FIELD_SIZE_LIMIT: u64 = 40000;

/// The number of good primes whose class numbers are combined
/// (`GOOD_PRIMES`).
pub const GOOD_PRIMES: usize = 3;

/// The number of primes tried for good reduction (`PRIMES_TRIED`).
pub const PRIMES_TRIED: usize = 60;

/// A polynomial over a prime field, highest degree first.
pub type PrimePoly = Vec<u64>;

/// A plane curve over a prime field: its coefficients in `y` from the
/// highest degree, polynomials in the other variable.
pub type PrimeCurve = Vec<PrimePoly>;

/// `table[i][j]` the coordinates of `w_i w_j`.
type Table = Vec<Vec<Vec<PrimePoly>>>;

// ---------------------------------------------------------------------
// The finite fields by logarithms

/// The finite field `GF(p^k)` with its elements written by their discrete
/// logarithms: `0` is zero and `1 + i` is `g^i` for a primitive element `g`;
/// a product adds the logarithms, a sum goes through Zech's logarithm
/// `Z(i) = log(1 + g^i)` (a table of `p^k` entries) (`LogarithmField`).
#[derive(Debug, Clone)]
pub struct LogarithmField {
    pub p: u64,
    pub k: usize,
    /// `p^k`.
    pub q: u64,
    m: u64,
    zech: Arc<Vec<u64>>,
    prime: Arc<Vec<u64>>,
    minus_one: u64,
}

impl PartialEq for LogarithmField {
    fn eq(&self, other: &Self) -> bool {
        self.p == other.p && self.k == other.k
    }
}

impl LogarithmField {
    pub fn new(p: u64, k: usize) -> PolyResult<LogarithmField> {
        let field: GaloisField = GaloisField::new(p, k, None)?;
        let q: u64 = u32::try_from(k)
            .ok()
            .and_then(|k| p.checked_pow(k))
            .ok_or_else(|| value_error(format!("GF({}**{}) is too large", p, k)))?;
        let m: u64 = q - 1;
        let mut cofactors: Vec<u64> = Vec::new();
        if m > 1 {
            for ell in factorint(&Int::from(m), None).keys() {
                cofactors.push(m / u64::try_from(ell).expect("a prime factor of a word"));
            }
        }
        let primitive: Vec<u64> = field
            .elements()
            .find(|c| !field.is_zero(c) && cofactors.iter().all(|e| !field.is_one(&field.pow(c, *e))))
            .ok_or_else(|| value_error(format!("no primitive element of GF({}**{})", p, k)))?;
        let mut logarithm: HashMap<Vec<u64>, u64> = HashMap::new();
        let mut powers: Vec<Vec<u64>> = Vec::new();
        let mut power: Vec<u64> = field.one();
        for i in 0..m {
            logarithm.insert(power.clone(), i);
            let next: Vec<u64> = field.mul(&power, &primitive);
            powers.push(std::mem::replace(&mut power, next));
        }
        let one: Vec<u64> = field.one();
        let zech: Vec<u64> = powers
            .iter()
            .map(|a| {
                let total: Vec<u64> = field.add(&one, a);
                if total.is_empty() {
                    0
                } else {
                    logarithm[&total] + 1
                }
            })
            .collect();
        let mut prime: Vec<u64> = vec![0];
        prime.extend((1..p).map(|c| logarithm[&field.from_int(c as i64)] + 1));
        let minus_one: u64 = logarithm[&field.from_int(-1)] + 1;
        Ok(LogarithmField {
            p,
            k,
            q,
            m,
            zech: Arc::new(zech),
            prime: Arc::new(prime),
            minus_one,
        })
    }
}

impl Domain for LogarithmField {
    type Elem = u64;

    /// `ValueError`: the elements by logarithms have no expression.
    fn to_expr(&self, _a: &u64) -> PolyResult<crate::core::Basic> {
        Err(value_error(format!(
            "the elements of {} by logarithms have no expression",
            self.name()
        )))
    }

    fn name(&self) -> String {
        if self.k > 1 {
            format!("GF({}**{})", self.p, self.k)
        } else {
            format!("GF({})", self.p)
        }
    }

    fn is_field(&self) -> bool {
        true
    }

    fn is_ordered(&self) -> bool {
        false
    }

    fn characteristic(&self) -> Int {
        Int::from(self.p)
    }

    fn zero(&self) -> u64 {
        0
    }

    fn one(&self) -> u64 {
        1
    }

    fn is_zero(&self, a: &u64) -> bool {
        *a == 0
    }

    fn is_one(&self, a: &u64) -> bool {
        *a == 1
    }

    fn add(&self, a: &u64, b: &u64) -> u64 {
        if *a == 0 {
            return *b;
        }
        if *b == 0 {
            return *a;
        }
        let d: u64 = if b >= a { b - a } else { b + self.m - a };
        let z: u64 = self.zech[d as usize];
        if z == 0 {
            return 0;
        }
        let t: u64 = a + z - 2;
        (if t >= self.m { t - self.m } else { t }) + 1
    }

    fn neg(&self, a: &u64) -> u64 {
        self.mul(a, &self.minus_one)
    }

    fn sub(&self, a: &u64, b: &u64) -> u64 {
        self.add(a, &self.mul(b, &self.minus_one))
    }

    fn mul(&self, a: &u64, b: &u64) -> u64 {
        if *a == 0 || *b == 0 {
            return 0;
        }
        let t: u64 = a + b - 2;
        (if t >= self.m { t - self.m } else { t }) + 1
    }

    fn pow(&self, a: &u64, n: u64) -> u64 {
        if *a == 0 {
            return u64::from(n == 0);
        }
        let exponent: u128 = u128::from(a - 1) * u128::from(n) % u128::from(self.m);
        exponent as u64 + 1
    }

    fn invert(&self, a: &u64) -> PolyResult<u64> {
        if *a == 0 {
            return Err(zero_division("zero has no inverse"));
        }
        // (1 - a) mod m
        Ok((self.m - (a - 1)) % self.m + 1)
    }

    fn quo(&self, a: &u64, b: &u64) -> PolyResult<u64> {
        Ok(self.mul(a, &self.invert(b)?))
    }

    fn exquo(&self, a: &u64, b: &u64) -> PolyResult<u64> {
        Ok(self.mul(a, &self.invert(b)?))
    }

    fn rem(&self, _a: &u64, b: &u64) -> PolyResult<u64> {
        if *b == 0 {
            return Err(zero_division("division by zero"));
        }
        Ok(0)
    }

    fn gcd(&self, a: &u64, b: &u64) -> u64 {
        u64::from(*a != 0 || *b != 0)
    }

    fn gcdex(&self, a: &u64, b: &u64) -> PolyResult<(u64, u64, u64)> {
        if *a != 0 {
            return Ok((self.invert(a)?, 0, 1));
        }
        if *b != 0 {
            return Ok((0, self.invert(b)?, 1));
        }
        Ok((0, 0, 0))
    }

    fn from_int(&self, n: i64) -> u64 {
        self.prime[i128::from(n).rem_euclid(i128::from(self.p)) as usize]
    }

    fn from_integer(&self, n: &Int) -> u64 {
        self.prime[usize::try_from(&mod_floor(n, &Int::from(self.p))).expect("a residue")]
    }

    fn elements(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        Box::new(0..self.q)
    }
}

impl ConvertFrom<FiniteField> for LogarithmField {
    fn convert(&self, a: &u64, k0: &FiniteField) -> PolyResult<u64> {
        if k0.p() == self.p {
            return Ok(self.residue(*a));
        }
        Err(value_error(format!(
            "no conversion from {} to {}",
            k0.name(),
            self.name()
        )))
    }
}

impl LogarithmField {
    /// The image of the residue `a` modulo `p` (`from_int` of the Python
    /// code on a residue).
    fn residue(&self, a: u64) -> u64 {
        self.prime[(a % self.p) as usize]
    }

    fn residues(&self, p: &[u64]) -> Vec<u64> {
        p.iter().map(|a| self.residue(*a)).collect()
    }
}

/// The rational `c` modulo the prime of the field (`Value` when it divides
/// its denominator) (`_modular`).
fn modular(c: &Rat, fp: &FiniteField) -> PolyResult<u64> {
    let denominator: u64 = fp.from_integer(&denom(c));
    if denominator == 0 {
        return Err(value_error(format!("{} is not integral at {}", c, fp.p())));
    }
    Ok(fp.mul(&fp.from_integer(&numer(c)), &fp.invert(&denominator)?))
}

/// The curve modulo the prime, `None` when a coefficient is not integral or
/// the degree in `y` drops (the beginning of `reduce_curve` and of
/// `class_number`).
fn reduced_coefficients(curve: &[Vec<Rat>], fp: &FiniteField) -> PolyResult<Option<PrimeCurve>> {
    let mut reduced: PrimeCurve = Vec::new();
    for coefficient in curve {
        let mut residues: PrimePoly = Vec::new();
        for c in coefficient {
            match modular(c, fp) {
                Ok(residue) => residues.push(residue),
                Err(PolyError::Value(_)) => return Ok(None),
                Err(other) => return Err(other),
            }
        }
        reduced.push(dup_strip(&residues, fp));
    }
    if reduced.is_empty() || reduced[0].is_empty() {
        return Ok(None);
    }
    Ok(Some(reduced))
}

/// The number of distinct roots of `g` (over `k`, nonzero) in `k`: the
/// degree of `gcd(g, y^q - y)` (`_distinct_roots`).
fn distinct_roots(g: &[u64], k: &LogarithmField) -> PolyResult<u64> {
    let d: isize = dup_degree(g);
    if d <= 0 {
        return Ok(0);
    }
    if d == 1 {
        return Ok(1);
    }
    let g: Vec<u64> = dup_monic(g, k)?;
    let y: Vec<u64> = vec![k.one(), k.zero()];
    let mut result: Vec<u64> = vec![k.one()];
    let mut base: Vec<u64> = y.clone();
    let mut e: u64 = k.q;
    while e > 0 {
        if e & 1 == 1 {
            result = dup_rem(&dup_mul(&result, &base, k), &g, k)?;
        }
        e >>= 1;
        if e > 0 {
            base = dup_rem(&dup_mul(&base, &base, k), &g, k)?;
        }
    }
    let difference: Vec<u64> = dup_sub(&result, &y, k);
    let common: Vec<u64> = if difference.is_empty() {
        g
    } else {
        dup_gcd(&g, &difference, k)
    };
    Ok(dup_degree(&common) as u64)
}

// ---------------------------------------------------------------------
// The reduced curves

/// The reduction modulo a good prime `p` of a plane curve over the
/// rationals, moved by `x = N + 1/z`: the curve in `z` and `y`, an integral
/// basis of its function field over `GF(p)` with the structure constants
/// (`table[i][j]` the coordinates of `w_i w_j`, polynomials in `z`) and the
/// coordinates of `1`, the genus, and the equation at `x = N` (the places
/// above `z = oo`) (`ReducedCurve`).
#[derive(Debug, Clone)]
pub struct ReducedCurve {
    pub p: u64,
    pub n: u64,
    pub curve: PrimeCurve,
    pub table: Table,
    pub identity: Vec<u64>,
    pub genus: i64,
    pub at_n: PrimePoly,
}

/// The genus `sum_i k_i - n + 1` of a function field from the pole orders
/// `k_i` at infinity of an integral basis normal there, `None` when the
/// field of constants is larger than the ground field (more than one element
/// of the basis is regular everywhere): `dim L(m D_oo) = sum_i max(0, m -
/// k_i + 1)` against Riemann-Roch for large `m` (`genus_of_orders`).
pub fn genus_of_orders(orders: &[i64]) -> Option<i64> {
    if orders.iter().map(|k| (1 - k).max(0)).sum::<i64>() != 1 {
        return None;
    }
    Some(orders.iter().sum::<i64>() - orders.len() as i64 + 1)
}

/// The reduction modulo `p` of the curve with these coefficients in `y`
/// (from the highest degree; polynomials in `x` with rational coefficients,
/// highest degree first), or `None` when `p` is not a prime of good
/// reduction found here: `p` at most the degree in `y`, a coefficient not
/// integral at `p`, a degree drop, a discriminant vanishing modulo `p`, no
/// regular point `x = N` over `GF(p)`, a larger field of constants or
/// another genus than `curve` over the rationals (`reduce_curve`).
pub fn reduce_curve(curve: &[Vec<Rat>], p: u64) -> PolyResult<Option<ReducedCurve>> {
    let n: usize = curve.len().saturating_sub(1);
    if n < 1 || p <= n as u64 {
        return Ok(None);
    }
    let fp: FiniteField = FiniteField::new(p)?;
    let Some(reduced) = reduced_coefficients(curve, &fp)? else {
        return Ok(None);
    };
    // the genus over the rationals
    let over_q = FunctionField::new(curve, &Dummy::new("x", &[]).0, &Dummy::new("y", &[]).0, QQ)?;
    let orders: Vec<i64> = over_q.pole_orders_at_infinity(&over_q.normal_basis()?)?;
    match genus_of_orders(&orders) {
        Some(genus) => reduce(&reduced, &fp, genus),
        None => Ok(None),
    }
}

/// The structure constants of the integral basis normal at infinity of the
/// curve in `z` and the coordinates of `1`, `None` unless the curve has the
/// genus `genus` and the field of constants `GF(p)` (the guarded part of
/// `_reduce`).
fn structure_constants(
    curve: &PrimeCurve,
    fp: &FiniteField,
    genus: i64,
) -> PolyResult<Option<(Table, Vec<PrimePoly>)>> {
    let field: FunctionField<FiniteField> =
        FunctionField::new(curve, &Dummy::new("z", &[]).0, &Dummy::new("y", &[]).0, *fp)?;
    let basis: Vec<Element<FiniteField>> = field.normal_basis()?;
    if genus_of_orders(&field.pole_orders_at_infinity(&basis)?) != Some(genus) {
        return Ok(None);
    }
    let mut table: Table = Vec::new();
    for w in &basis {
        let mut row: Vec<Vec<PrimePoly>> = Vec::new();
        for v in &basis {
            row.push(polynomial_coordinates(&field, &field.mul(w, v), &basis)?);
        }
        table.push(row);
    }
    let identity: Vec<PrimePoly> = polynomial_coordinates(&field, &field.one(), &basis)?;
    Ok(Some((table, identity)))
}

/// The data of [`ReducedCurve`] for the curve `reduced` over `GF(p)`, `None`
/// unless it has the genus `genus` and the field of constants `GF(p)`
/// (`_reduce`).
fn reduce(reduced: &PrimeCurve, fp: &FiniteField, genus: i64) -> PolyResult<Option<ReducedCurve>> {
    let p: u64 = fp.p();
    let mut regular: Option<(u64, PrimePoly)> = None;
    for candidate in 0..p {
        let values: Vec<u64> = reduced.iter().map(|c| dup_eval(c, &candidate, fp)).collect();
        if values[0] == 0 {
            continue;
        }
        if dup_degree(&dup_gcd(&values, &dup_diff(&values, 1, fp), fp)) == 0 {
            regular = Some((candidate, values));
            break;
        }
    }
    let Some((n, at_n)) = regular else {
        return Ok(None);
    };
    // x = (N z + 1)/z: z^d c(N + 1/z)
    let d: usize = reduced
        .iter()
        .filter(|c| !c.is_empty())
        .map(|c| c.len() - 1)
        .max()
        .expect("a leading coefficient");
    let a: PrimePoly = dup_strip(&[n, 1], fp);
    let b: PrimePoly = vec![1, 0];
    let mut curve_z: PrimeCurve = Vec::new();
    for c in reduced {
        let mut total: PrimePoly = Vec::new();
        for (i, coefficient) in c.iter().enumerate() {
            if *coefficient != 0 {
                let k: usize = c.len() - 1 - i;
                let term: PrimePoly = dup_mul(&dup_pow(&a, k, fp), &dup_pow(&b, d - k, fp), fp);
                total = dup_add(&total, &dup_mul_ground(&term, coefficient, fp), fp);
            }
        }
        curve_z.push(total);
    }
    let (table, identity_polys) = match structure_constants(&curve_z, fp, genus) {
        Ok(Some(found)) => found,
        Ok(None) | Err(PolyError::Value(_) | PolyError::ZeroDivision(_) | PolyError::Arithmetic(_)) => return Ok(None),
        Err(other) => return Err(other),
    };
    let mut identity: Vec<u64> = Vec::new();
    for c in &identity_polys {
        if c.len() > 1 {
            return Ok(None);
        }
        identity.push(c.first().copied().unwrap_or(0));
    }
    Ok(Some(ReducedCurve {
        p,
        n,
        curve: curve_z,
        table,
        identity,
        genus,
        at_n,
    }))
}

/// The coordinates of an integral element `e` in the integral `basis`:
/// polynomials (`Value` otherwise) (`_polynomial_coordinates`).
fn polynomial_coordinates(
    field: &FunctionField<FiniteField>,
    e: &Element<FiniteField>,
    basis: &[Element<FiniteField>],
) -> PolyResult<Vec<PrimePoly>> {
    let mut result: Vec<PrimePoly> = Vec::new();
    for c in field.coordinates(e, basis)? {
        if dup_degree(&c.denom) > 0 {
            return Err(value_error("an element which is not integral".to_string()));
        }
        if c.numer.is_empty() {
            result.push(Vec::new());
            continue;
        }
        let inverse: u64 = field.k.invert(&c.denom[0])?;
        result.push(dup_mul_ground(&c.numer, &inverse, &field.k));
    }
    Ok(result)
}

// ---------------------------------------------------------------------
// The places

/// The number of places of degree one of the reduced curve over the field
/// `k` (an extension of its prime field): the points above `z = oo` (the
/// roots of the equation at `x = N`), the roots of `F(z_0, y)` above the
/// regular `z_0`, and the places of degree one in the fibres of the integral
/// closure above the other `z_0` (`rational_places`).
pub fn rational_places(curve: &ReducedCurve, k: &LogarithmField) -> PolyResult<u64> {
    let mut count: u64 = distinct_roots(&k.residues(&curve.at_n), k)?;
    let coefficients: Vec<Vec<u64>> = curve.curve.iter().map(|c| k.residues(c)).collect();
    let identity: Vec<u64> = k.residues(&curve.identity);
    let mut table_k: Option<Table> = None;
    for z0 in 0..k.q {
        crate::timeout::check()?;
        let values: Vec<u64> = coefficients.iter().map(|c| dup_eval(c, &z0, k)).collect();
        if values[0] != 0 {
            let derivative: Vec<u64> = dup_diff(&values, 1, k);
            if !derivative.is_empty() && dup_degree(&dup_gcd(&values, &derivative, k)) == 0 {
                count += distinct_roots(&values, k)?;
                continue;
            }
        }
        let table: &Table = table_k.get_or_insert_with(|| {
            curve
                .table
                .iter()
                .map(|rows| {
                    rows.iter()
                        .map(|row| row.iter().map(|c| k.residues(c)).collect())
                        .collect()
                })
                .collect()
        });
        count += fibre_places(table, &identity, z0, k)?;
    }
    Ok(count)
}

/// The number of places of degree one in the fibre above `z_0` of the
/// integral closure, from the structure constants (polynomials over `k`) of
/// an integral basis: `dim ker(phi^m - 1) = sum_i gcd(d_i, m)` for the `q`-th
/// power map `phi`, solved for the number of residue degrees `d_i = 1`
/// (`_fibre_places`).
fn fibre_places(table_k: &Table, identity: &[u64], z0: u64, k: &LogarithmField) -> PolyResult<u64> {
    let n: usize = table_k.len();
    let table: Vec<Vec<Vec<u64>>> = table_k
        .iter()
        .map(|row| {
            row.iter()
                .map(|c| c.iter().map(|poly| dup_eval(poly, &z0, k)).collect())
                .collect()
        })
        .collect();

    let multiply = |u: &[u64], v: &[u64]| -> Vec<u64> {
        let mut w: Vec<u64> = vec![0; n];
        for i in 0..n {
            if u[i] == 0 {
                continue;
            }
            for j in 0..n {
                if v[j] == 0 {
                    continue;
                }
                let c: u64 = k.mul(&u[i], &v[j]);
                for (entry, t) in w.iter_mut().zip(&table[i][j]) {
                    if *t != 0 {
                        *entry = k.add(entry, &k.mul(&c, t));
                    }
                }
            }
        }
        w
    };
    let power = |u: Vec<u64>, mut e: u64| -> Vec<u64> {
        let mut result: Vec<u64> = identity.to_vec();
        let mut base: Vec<u64> = u;
        while e > 0 {
            if e & 1 == 1 {
                result = multiply(&result, &base);
            }
            e >>= 1;
            if e > 0 {
                base = multiply(&base, &base);
            }
        }
        result
    };

    // the matrix of the q-th power map (rows: the images of the basis)
    let frobenius: Vec<Vec<u64>> = (0..n)
        .map(|i| power((0..n).map(|j| u64::from(i == j)).collect(), k.q))
        .collect();
    let mut dimensions: Vec<usize> = Vec::new();
    let mut current: Vec<Vec<u64>> = frobenius.clone();
    for m in 1..=n {
        if m > 1 {
            current = current
                .iter()
                .map(|row| {
                    (0..n)
                        .map(|j| (0..n).fold(0, |total, i| k.add(&total, &k.mul(&row[i], &frobenius[i][j]))))
                        .collect()
                })
                .collect();
        }
        let mut rows: Vec<BTreeMap<usize, u64>> = Vec::new();
        for i in 0..n {
            let row: BTreeMap<usize, u64> = (0..n)
                .map(|j| {
                    (
                        j,
                        if i == j {
                            k.sub(&current[i][j], &1)
                        } else {
                            current[i][j]
                        },
                    )
                })
                .filter(|(_, v)| *v != 0)
                .collect();
            if !row.is_empty() {
                rows.push(row);
            }
        }
        dimensions.push(n - k.sparse_echelon(&rows).len());
    }
    // sum_d c_d gcd(d, m) = D_m: the gcd matrix is invertible
    let mut system: Vec<BTreeMap<usize, Rat>> = Vec::new();
    for m in 1..=n {
        let mut equation: BTreeMap<usize, Rat> = (1..=n)
            .map(|d| {
                let g: Int = crate::numbers::gcd(&Int::from(d), &Int::from(m));
                (d - 1, Rat::from(g))
            })
            .collect();
        if dimensions[m - 1] > 0 {
            equation.insert(n, -Rat::from(Int::from(dimensions[m - 1])));
        }
        system.push(equation);
    }
    let c1: Option<Rat> = QQ
        .sparse_echelon(&system)
        .into_iter()
        .find(|equation| equation.keys().next() == Some(&0))
        .map(|equation| -equation.get(&n).cloned().unwrap_or(Rat::ZERO));
    c1.filter(|c| c.is_int())
        .and_then(|c| u64::try_from(c.numerator()).ok())
        .ok_or_else(|| arithmetic_error("the fibre above a point has no consistent residue degrees".to_string()))
}

// ---------------------------------------------------------------------
// The class number and the bound

/// The numerator `L(T) = sum_{j=0}^{2g} a_j T^j` of the zeta function of the
/// reduced curve over `GF(p)`, from the numbers of places of degree one over
/// `GF(p^k)`, `k <= g`, by Newton's identities and the functional equation
/// `a_{2g-j} = p^(g-j) a_j`; coefficients from the lowest degree.
/// `Arithmetic` when the counts are not those of a curve of genus `g` (a
/// coefficient which is not an integer, the Weil bounds violated)
/// (`l_polynomial`).
pub fn l_polynomial(curve: &ReducedCurve) -> PolyResult<Vec<Int>> {
    let p: Int = Int::from(curve.p);
    let g: usize = usize::try_from(curve.genus).map_err(|_| value_error("a negative genus".to_string()))?;
    let mut s: Vec<Int> = Vec::new();
    for k in 1..=g {
        let count: u64 = rational_places(curve, &LogarithmField::new(curve.p, k)?)?;
        s.push(p.pow(k) + Int::ONE - Int::from(count));
    }
    let mut a: Vec<Int> = vec![Int::ONE];
    for j in 1..=g {
        let mut total: Int = Int::ZERO;
        for i in 1..=j {
            total += &s[i - 1] * &a[j - i];
        }
        let j_int: Int = Int::from(j);
        if !mod_floor(&total, &j_int).is_zero() {
            return Err(arithmetic_error(
                "the counts of places are not those of a curve".to_string(),
            ));
        }
        a.push(div_floor(&-total, &j_int));
    }
    for j in (0..g).rev() {
        a.push(p.pow(g - j) * &a[j]);
    }
    let h: Int = a.iter().fold(Int::ZERO, |total, c| total + c);
    // (sqrt(p) - 1)^(2g) <= h <= (sqrt(p) + 1)^(2g), with integer roots
    let root: Int = isqrt(&p);
    if h < (&root - Int::ONE).pow(2 * g) || h > (&root + Int::from(2)).pow(2 * g) {
        return Err(arithmetic_error(
            "the class number violates the Weil bounds".to_string(),
        ));
    }
    Ok(a)
}

/// Whether `p^genus` is above [`FIELD_SIZE_LIMIT`].
fn too_large(p: u64, genus: i64) -> bool {
    let q: Option<u64> = u32::try_from(genus).ok().and_then(|g| p.checked_pow(g));
    match q {
        Some(q) => q > FIELD_SIZE_LIMIT,
        None => true,
    }
}

/// The number of points of the Jacobian of the reduction modulo `p` of the
/// curve (its coefficients in `y` from the highest degree, polynomials in
/// `x` over the rationals), `L(1)`, or `None` when `p` is not a prime of good
/// reduction or the reduction has not the genus `genus` (`class_number`).
pub fn class_number(curve: &[Vec<Rat>], p: u64, genus: i64) -> PolyResult<Option<Int>> {
    let fp: FiniteField = FiniteField::new(p)?;
    if p < curve.len() as u64 {
        return Ok(None);
    }
    let Some(reduced) = reduced_coefficients(curve, &fp)? else {
        return Ok(None);
    };
    if too_large(p, genus) {
        return Ok(None);
    }
    let Some(data) = reduce(&reduced, &fp, genus)? else {
        return Ok(None);
    };
    Ok(Some(
        l_polynomial(&data)?.into_iter().fold(Int::ZERO, |total, c| total + c),
    ))
}

/// Whether the number field of the minimal polynomial `minpoly` (rational,
/// highest degree first) has a prime of degree one above `p`: a simple root
/// of the polynomial modulo `p` (Dedekind: the local ring of the order at it
/// is a discrete valuation ring) (`_has_degree_one_prime`).
fn has_degree_one_prime(minpoly: &[Rat], p: u64) -> PolyResult<bool> {
    let mut common: Int = Int::ONE;
    for c in minpoly {
        common = lcm(&common, &denom(c));
    }
    let scale: Rat = Rat::from(common);
    let fp: FiniteField = FiniteField::new(p)?;
    let residues: Vec<u64> = minpoly.iter().map(|c| fp.from_integer(&numer(&(c * &scale)))).collect();
    if residues[0] == 0 {
        return Ok(false);
    }
    let derivative: Vec<u64> = dup_diff(&residues, 1, &fp);
    Ok((0..p).any(|r| dup_eval(&residues, &r, &fp) == 0 && dup_eval(&derivative, &r, &fp) != 0))
}

/// The bound `B = prod_l l^(e_l)` on the order of the torsion from the class
/// numbers `(p, h_p)` of at least two good primes: `e_l` the least
/// `v_l(h_p)` over the primes `p != l` (the reduction is injective on the
/// torsion prime to `p`) (`combined_bound`).
pub fn combined_bound(orders: &[(u64, Int)]) -> PolyResult<Int> {
    if orders.len() < 2 {
        return Err(value_error("two primes at least are needed".to_string()));
    }
    let candidates: BTreeSet<Int> = orders
        .iter()
        .flat_map(|(_, h)| factorint(h, None).into_keys())
        .collect();
    let mut bound: Int = Int::ONE;
    for ell in &candidates {
        let least: Option<usize> = orders
            .iter()
            .filter(|(p, _)| Int::from(*p) != *ell)
            .map(|(_, h)| {
                let mut h: Int = h.clone();
                let mut v: usize = 0;
                while mod_floor(&h, ell).is_zero() {
                    h = div_floor(&h, ell);
                    v += 1;
                }
                v
            })
            .min();
        if let Some(v) = least {
            bound *= ell.pow(v);
        }
    }
    Ok(bound)
}

/// A multiple `B` of the order of every torsion point of the Jacobian `J(K)`
/// of the curve (coefficients in `y` from the highest degree, polynomials in
/// `x` over the rationals, irreducible, of genus `genus`) over the number
/// field `K` of the minimal polynomial `minpoly` (`None` for the rationals),
/// from the class numbers of its reductions modulo good primes; `None` when
/// fewer than two good primes are found within the limits
/// ([`FIELD_SIZE_LIMIT`], [`GOOD_PRIMES`]) (`torsion_bound`).
pub fn torsion_bound(curve: &[Vec<Rat>], genus: i64, minpoly: Option<&[Rat]>) -> PolyResult<Option<Int>> {
    if genus == 0 {
        return Ok(Some(Int::ONE));
    }
    let n: u64 = curve.len().saturating_sub(1) as u64;
    let mut orders: Vec<(u64, Int)> = Vec::new();
    let mut p: u64 = n.max(2);
    for _ in 0..PRIMES_TRIED {
        p = u64::try_from(&nextprime(&Int::from(p))).expect("a small prime");
        if too_large(p, genus) {
            break;
        }
        if let Some(m) = minpoly {
            if m.len() > 2 && !has_degree_one_prime(m, p)? {
                continue;
            }
        }
        let h: Int = match class_number(curve, p, genus) {
            Ok(Some(h)) => h,
            Ok(None) | Err(PolyError::Arithmetic(_) | PolyError::ZeroDivision(_)) => continue,
            Err(other) => return Err(other),
        };
        orders.push((p, h));
        if orders.len() >= GOOD_PRIMES || (orders.len() >= 2 && combined_bound(&orders)? == Int::ONE) {
            break;
        }
    }
    if orders.len() < 2 {
        return Ok(None);
    }
    Ok(Some(combined_bound(&orders)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn curve(coefficients: &[&[i64]]) -> Vec<Vec<Rat>> {
        coefficients
            .iter()
            .map(|c| c.iter().map(|v| rat(*v, 1)).collect())
            .collect()
    }

    fn big(n: i64) -> Int {
        Int::from(n)
    }

    #[test]
    fn logarithm_field_arithmetic() -> PolyResult<()> {
        for (p, k) in [(3, 1), (5, 2), (3, 4), (2, 1), (2, 3)] {
            let f = LogarithmField::new(p, k)?;
            assert_eq!(f.elements().count() as u64, f.q);
            for a in f.elements() {
                assert_eq!(f.add(&a, &f.neg(&a)), 0);
                if a != 0 {
                    assert_eq!(f.mul(&a, &f.invert(&a)?), 1);
                    assert_eq!(f.pow(&a, f.q - 1), 1);
                }
                for b in f.elements() {
                    assert_eq!(f.sub(&f.add(&a, &b), &b), a);
                    let c = f.from_int(2);
                    assert_eq!(f.mul(&c, &f.add(&a, &b)), f.add(&f.mul(&c, &a), &f.mul(&c, &b)));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn docstring_examples() -> PolyResult<()> {
        let cubic = curve(&[&[1], &[], &[-1, 0, 0, -1]]);
        for (p, h) in [(5, 6), (7, 12), (11, 12)] {
            assert_eq!(class_number(&cubic, p, 1)?, Some(big(h)));
        }
        assert_eq!(class_number(&cubic, 2, 1)?, None);
        assert_eq!(class_number(&cubic, 3, 1)?, None);
        assert_eq!(torsion_bound(&cubic, 1, None)?, Some(big(6)));
        let reduced = reduce_curve(&cubic, 7)?.expect("a good prime");
        assert_eq!(l_polynomial(&reduced)?, vec![big(1), big(4), big(7)]);
        assert_eq!(rational_places(&reduced, &LogarithmField::new(7, 1)?)?, 12);
        assert_eq!(rational_places(&reduced, &LogarithmField::new(7, 2)?)?, 48);
        let fermat = curve(&[&[1], &[], &[], &[-1, 0, 0, -1]]);
        assert_eq!(torsion_bound(&fermat, 1, None)?, Some(big(3)));
        let quintic = curve(&[&[1], &[], &[-1, 0, 0, 0, -1, -1]]);
        assert_eq!(class_number(&quintic, 5, 2)?, Some(big(36)));
        assert_eq!(class_number(&quintic, 7, 2)?, None);
        // a node at the origin: the places above it come from the fibre
        let nodal = curve(&[&[1], &[], &[-1, 0, 0, -1, 0, 0]]);
        assert_eq!(class_number(&nodal, 7, 1)?, Some(big(12)));
        Ok(())
    }

    #[test]
    fn genus_and_bounds() -> PolyResult<()> {
        assert_eq!(genus_of_orders(&[0, 2]), Some(1));
        assert_eq!(genus_of_orders(&[0, 2, 3]), Some(3));
        assert_eq!(genus_of_orders(&[0, 0]), None);
        assert_eq!(combined_bound(&[(5, big(6)), (7, big(12)), (11, big(12))])?, big(6));
        assert_eq!(combined_bound(&[(5, big(10)), (7, big(5))])?, big(5));
        assert_eq!(combined_bound(&[(5, big(25)), (7, big(5)), (11, big(10))])?, big(5));
        assert_eq!(combined_bound(&[(5, big(10)), (7, big(21))])?, big(1));
        Ok(())
    }
}
