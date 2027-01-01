//! Complex roots of polynomials with rational or algebraic coefficients as
//! nodes of the core, ported from `sympy_extras.polys.complexrootof` (SymPy's
//! `CRootOf`): the node [`Head::ComplexRootOf`] (`CRootOf(f, k)`, never
//! evaluating; two roots of the same polynomial in different variables are
//! equal, the variable being bound), the evaluating [`rootof`] and
//! [`all_roots`], [`real_roots`], [`root_count`], [`polynomial_roots`],
//! [`complex_rectangles`], [`algebraic_number`] and
//! [`real_roots_indexed`].
//!
//! The order of the roots is SymPy's: the real roots first, increasing;
//! then the others factor by factor (SymPy's `ordered` of the factors), the
//! roots of a factor by the bisection rectangles of Collins and Krandick,
//! the root below the real axis just before its conjugate. The rectangles
//! are found from exact isolating regions (`qqbar::Algebraic`), a root on a
//! cut line recognised exactly as a real root of the gcd of the real and
//! imaginary parts of `f` along the line.
//!
//! **Algebraic coefficients.** The coefficients of the polynomial may be
//! algebraic numbers written with `I`, radicals and `CRootOf` nodes (SymPy's
//! `CRootOf` refuses them; its `Poly.all_roots` over an algebraic field lists
//! them): they are elements of their number field
//! ([`NumberField`], whose generator is the `CRootOf` node itself when it is
//! the only atom, exact arithmetic). The roots are those of the norm `N(f)`
//! (the resultant with the minimal polynomial of the generator, SymPy's
//! `lift`) which are roots of `f`, in the order of the roots of the norm, each
//! at its first place with its multiplicity in `f` (SymPy's
//! `_get_roots_alg`). Which roots of an irreducible factor `g` of the norm are
//! roots of a square-free factor `q` of `f` is decided exactly: `gcd(q, g)`
//! over the field has that many roots, and the others are excluded by the
//! value of the gcd on their isolating regions in rational interval arithmetic
//! (SymPy evaluates `q` numerically at the roots of the norm).

// PORTED FROM SYMPY: sympy/polys/rootoftools.py (ComplexRootOf), sympy/polys/rootisolation.py
// (dup_isolate_complex_roots_sqf: the bisection order) (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::Arc;

use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::evalf::{complex, real_rat, Complex};
use crate::error::{arithmetic_error, value_error, PolyError, PolyResult, PolysErrorKind};
use crate::numbers::*;

use super::densebasic::dup_from_dict;
use super::densetools::dup_shift;
use super::domains::{AlgebraicElement, AlgebraicField, Domain, IntegerRing, QQ, ZZ};
use super::euclidtools::{dup_gcd, dup_qq_gcd};
use super::factortools::{dup_ext_norm, dup_zz_factor};
use super::numberfieldpolys::{ext_polys, number_field, NumberField};
use super::numberfields::qqbar::{box_product, Algebraic, Box4};
use super::polytools::Poly;
use super::rootisolation::{dup_isolate_real_roots_sqf, dup_refine_real_root, Interval};
use super::sqfreetools::{dup_sqf_list, dup_sqf_part};

/// A polynomial with integer coefficients, highest degree first.
pub type IntegerPoly = Vec<Int>;

/// A root by its irreducible factor and its index among its roots.
pub type Address = (IntegerPoly, usize);

/// The coefficients and the variable of a `CRootOf` node (its head).
#[derive(Debug, Clone)]
pub struct RootData {
    /// The coefficients, highest degree first, when they are rational (empty
    /// otherwise: [`RootData::ground_coefficients`]).
    pub coefficients: Vec<Rat>,
    pub variable: Basic,
    /// The polynomial with algebraic coefficients, `None` for rational ones.
    pub algebraic: Option<AlgebraicPolynomial>,
    /// The algebraic coefficients as expressions in the atoms of their number
    /// field (empty for rational ones).
    pub ground: Vec<Basic>,
}

impl RootData {
    /// Whether the coefficients of the polynomial are rational numbers
    /// (SymPy's `CRootOf`), not algebraic ones.
    pub fn has_rational_coefficients(&self) -> bool {
        self.algebraic.is_none()
    }

    /// The coefficients of the polynomial, highest degree first, as
    /// expressions: the rational numbers, or the algebraic numbers written in
    /// the atoms of their number field.
    pub fn ground_coefficients(&self) -> Vec<Basic> {
        if self.algebraic.is_some() {
            return self.ground.clone();
        }
        self.coefficients
            .iter()
            .map(|c| Basic::from_rational(c.clone()))
            .collect()
    }

    /// The degree of the polynomial.
    pub fn degree(&self) -> usize {
        match &self.algebraic {
            Some(p) => p.degree(),
            None => self.coefficients.len().saturating_sub(1),
        }
    }
}

const KEPT: usize = 2000;

// ---------------------------------------------------------------------------
// The roots on the lines of the cuts

/// The common real roots of the real and imaginary parts of a polynomial
/// along a line, as isolating intervals refined on demand.
struct LineRoots {
    g: Vec<Rat>,
    intervals: Vec<Interval>,
}

impl LineRoots {
    fn refined(&mut self, eps: &Rat) -> Vec<Interval> {
        self.intervals = self
            .intervals
            .iter()
            .map(|(a, b)| dup_refine_real_root(&self.g, a.clone(), b.clone(), eps))
            .collect();
        self.intervals.clone()
    }
}

fn stripped(f: Vec<Rat>) -> Vec<Rat> {
    let k: usize = f.iter().take_while(|c| c.is_zero()).count();
    f[k..].to_vec()
}

fn line_roots(real: Vec<Rat>, imaginary: Vec<Rat>) -> LineRoots {
    let g: Vec<Rat> = dup_qq_gcd(&stripped(real), &stripped(imaginary));
    if g.len() < 2 {
        return LineRoots {
            g: Vec::new(),
            intervals: Vec::new(),
        };
    }
    let g: Vec<Rat> = dup_sqf_part(&g, &QQ);
    let intervals: Vec<Interval> = dup_isolate_real_roots_sqf(&g, None);
    LineRoots { g, intervals }
}

/// The roots `c + i y` of `f`, `y` real.
fn vertical(f: &[Int], c: &Rat) -> LineRoots {
    let rational: Vec<Rat> = f.iter().map(rat_from_int).collect();
    let h: Vec<Rat> = dup_shift(&rational, c, &QQ);
    let n: usize = h.len() - 1;
    let (mut real, mut imaginary): (Vec<Rat>, Vec<Rat>) = (Vec::new(), Vec::new());
    // h(i y) = sum h_k i**k y**k, h_k the coefficient of degree k
    for k in (0..=n).rev() {
        let coefficient: &Rat = &h[n - k];
        let signed: Rat = if k % 4 == 0 || k % 4 == 1 {
            coefficient.clone()
        } else {
            -coefficient.clone()
        };
        if k % 2 == 0 {
            real.push(signed);
            imaginary.push(Rat::ZERO);
        } else {
            real.push(Rat::ZERO);
            imaginary.push(signed);
        }
    }
    line_roots(real, imaginary)
}

/// The roots `t + i c` of `f`, `t` real.
fn horizontal(f: &[Int], c: &Rat) -> LineRoots {
    // Horner's rule in t + i c, the coefficients as (real, imaginary)
    let (mut re, mut im): (Vec<Rat>, Vec<Rat>) = (Vec::new(), Vec::new());
    for a in f {
        let mut new_re: Vec<Rat> = re.clone();
        new_re.push(Rat::ZERO);
        let mut new_im: Vec<Rat> = im.clone();
        new_im.push(Rat::ZERO);
        for j in 0..re.len() {
            new_re[j + 1] = &new_re[j + 1] - c * &im[j];
            new_im[j + 1] = &new_im[j + 1] + c * &re[j];
        }
        let last: usize = new_re.len() - 1;
        new_re[last] = &new_re[last] + rat_from_int(a);
        re = new_re;
        im = new_im;
    }
    line_roots(re, im)
}

/// The roots of a polynomial on the lines of the cuts, computed once per
/// line (`_Lines`).
#[derive(Default)]
struct Lines {
    vertical: BTreeMap<Rat, LineRoots>,
    horizontal: BTreeMap<Rat, LineRoots>,
}

thread_local! {
    static LINES: RefCell<HashMap<IntegerPoly, Lines>> = RefCell::new(HashMap::new());
    /// the roots of the irreducible polynomials in SymPy's order, with the
    /// number of real roots (the refinements of the regions are kept)
    static ROOTS: RefCell<HashMap<IntegerPoly, (usize, Vec<Arc<Algebraic>>)>> = RefCell::new(HashMap::new());
}

/// `op` on the line roots of `f` on the line `c` (vertical or not).
fn with_line<T>(f: &[Int], c: &Rat, vertical_line: bool, op: impl FnOnce(&mut LineRoots) -> T) -> T {
    LINES.with(|cell| {
        let mut lines = cell.borrow_mut();
        if lines.len() > KEPT && !lines.contains_key(f) {
            lines.clear();
        }
        let entry: &mut Lines = lines.entry(f.to_vec()).or_default();
        let map: &mut BTreeMap<Rat, LineRoots> = if vertical_line {
            &mut entry.vertical
        } else {
            &mut entry.horizontal
        };
        let roots: &mut LineRoots = map.entry(c.clone()).or_insert_with(|| {
            if vertical_line {
                vertical(f, c)
            } else {
                horizontal(f, c)
            }
        });
        op(roots)
    })
}

/// A width for the line roots, below `eps` and the width of the region
/// they are to fit in.
fn finer(eps: &Rat, width: &Rat) -> Rat {
    if *width > Rat::ZERO {
        let quarter: Rat = width / rat(4, 1);
        if quarter < *eps {
            quarter
        } else {
            eps.clone()
        }
    } else {
        eps.clone()
    }
}

/// The sign of `re(z) - c` for a number which is not real, decided exactly.
fn compare_real_part(z: &Algebraic, c: &Rat, eps: &Rat) -> PolyResult<i32> {
    let mut eps: Rat = eps.clone();
    let minpoly: IntegerPoly = z.minpoly();
    loop {
        let (re_min, re_max, im_min, im_max) = z.enclosure(&eps)?;
        if re_max < *c {
            return Ok(-1);
        }
        if re_min > *c {
            return Ok(1);
        }
        let width: Rat = &im_max - &im_min;
        let target: Rat = finer(&eps, &width);
        let on_line: bool = with_line(&minpoly, c, true, |lines| {
            // a root of the minimal polynomial on the line, in the region
            // which isolates z, is z
            !lines.intervals.is_empty() && lines.refined(&target).iter().any(|(a, b)| im_min <= *a && *b <= im_max)
        });
        if on_line {
            return Ok(0);
        }
        eps = &eps / rat(16, 1);
    }
}

/// The sign of `im(z) - c`, decided exactly.
fn compare_imaginary_part(z: &Algebraic, c: &Rat, eps: &Rat) -> PolyResult<i32> {
    let mut eps: Rat = eps.clone();
    let minpoly: IntegerPoly = z.minpoly();
    loop {
        let (re_min, re_max, im_min, im_max) = z.enclosure(&eps)?;
        if im_max < *c {
            return Ok(-1);
        }
        if im_min > *c {
            return Ok(1);
        }
        let width: Rat = &re_max - &re_min;
        let target: Rat = finer(&eps, &width);
        let on_line: bool = with_line(&minpoly, c, false, |lines| {
            !lines.intervals.is_empty() && lines.refined(&target).iter().any(|(a, b)| re_min <= *a && *b <= re_max)
        });
        if on_line {
            return Ok(0);
        }
        eps = &eps / rat(16, 1);
    }
}

// ---------------------------------------------------------------------------
// SymPy's order of the roots of a square-free polynomial

/// SymPy's bound of the isolation: `2 max |a_i/a_n|`.
fn bound(f: &[Int]) -> Rat {
    let lc: Int = abs(&f[0]);
    let mut largest: Rat = Rat::ZERO;
    for c in f {
        let v: Rat = rat_from_parts(abs(c), lc.clone());
        if v > largest {
            largest = v;
        }
    }
    largest * rat(2, 1)
}

// PORTED FROM SYMPY: sympy/polys/rootisolation.py:dup_isolate_complex_roots_sqf
/// SymPy's isolating rectangles `(ax, ay, bx, by)` of the roots above the
/// real axis of the square-free `f` (integer coefficients, highest degree
/// first), in SymPy's order, each with the index of its root in `upper`
/// (all the roots of `f` above the axis).
pub fn complex_rectangles(f: &[Int], upper: &[Arc<Algebraic>]) -> PolyResult<Vec<(Box4, usize)>> {
    if upper.is_empty() {
        return Ok(Vec::new());
    }
    let b: Rat = bound(f);
    let two: Rat = rat(2, 1);
    let four: Rat = rat(4, 1);
    let mut found: Vec<(Box4, usize)> = Vec::new();
    let mut cells: Vec<(Rat, Rat, Rat, Rat, Vec<usize>)> =
        vec![(-b.clone(), Rat::ZERO, b.clone(), b, (0..upper.len()).collect())];
    let mut first: bool = true;
    while let Some((u, v, s, t, roots)) = cells.pop() {
        if roots.len() == 1 && !first {
            found.push(((u, v, s, t), roots[0]));
            continue;
        }
        first = false;
        if &s - &u > &t - &v {
            let x: Rat = (&u + &s) / &two;
            let eps: Rat = (&s - &u) / &four;
            let mut left: Vec<usize> = Vec::new();
            let mut right: Vec<usize> = Vec::new();
            for r in roots {
                if compare_real_part(&upper[r], &x, &eps)? < 0 {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
            if !left.is_empty() {
                cells.push((u.clone(), v.clone(), x.clone(), t.clone(), left));
            }
            if !right.is_empty() {
                cells.push((x, v, s, t, right));
            }
        } else {
            let y: Rat = (&v + &t) / &two;
            let eps: Rat = (&t - &v) / &four;
            let mut lower: Vec<usize> = Vec::new();
            let mut higher: Vec<usize> = Vec::new();
            for r in roots {
                if compare_imaginary_part(&upper[r], &y, &eps)? <= 0 {
                    lower.push(r);
                } else {
                    higher.push(r);
                }
            }
            if !lower.is_empty() {
                cells.push((u.clone(), v.clone(), s.clone(), y.clone(), lower));
            }
            if !higher.is_empty() {
                cells.push((u, y, s, t, higher));
            }
        }
    }
    found.sort_by(|a, b| (&a.0 .0, &a.0 .1).cmp(&(&b.0 .0, &b.0 .1)));
    Ok(found)
}

/// Whether a number which is not real lies above the real axis.
fn above(z: &Algebraic) -> PolyResult<bool> {
    let mut eps: Rat = Rat::ONE;
    loop {
        let (_, _, im_min, im_max) = z.enclosure(&eps)?;
        if im_min > Rat::ZERO {
            return Ok(true);
        }
        if im_max < Rat::ZERO {
            return Ok(false);
        }
        eps = &eps / rat(16, 1);
    }
}

/// A stable sort of real numbers by their order (Python's `sort` with
/// `_RealKey`).
fn sort_reals<T: Clone>(items: Vec<T>, value: impl Fn(&T) -> Arc<Algebraic>) -> PolyResult<Vec<T>> {
    let mut sorted: Vec<T> = Vec::new();
    for item in items {
        let mut position: usize = sorted.len();
        while position > 0 && value(&item).compare(&value(&sorted[position - 1]))? < 0 {
            position -= 1;
        }
        sorted.insert(position, item);
    }
    Ok(sorted)
}

/// The number of real roots and the roots of the irreducible `f`
/// (primitive, positive leading coefficient) in SymPy's order.
fn irreducible_roots(f: &[Int]) -> PolyResult<(usize, Vec<Arc<Algebraic>>)> {
    if let Some(found) = ROOTS.with(|cell| cell.borrow().get(f).cloned()) {
        return Ok(found);
    }
    let result: (usize, Vec<Arc<Algebraic>>) = if f.len() == 2 {
        let value: Rat = rat_from_parts(-f[1].clone(), f[0].clone());
        (1, vec![Arc::new(Algebraic::from_rational(&value))])
    } else {
        let (reals, others) = super::numberfields::qqbar::roots(f)?;
        let reals: Vec<Arc<Algebraic>> = sort_reals(reals.into_iter().map(Arc::new).collect(), |a| a.clone())?;
        let mut upper: Vec<Arc<Algebraic>> = Vec::new();
        for r in others {
            if above(&r)? {
                upper.push(Arc::new(r));
            }
        }
        let mut ordered: Vec<Arc<Algebraic>> = reals.clone();
        for (_, i) in complex_rectangles(f, &upper)? {
            ordered.push(Arc::new(upper[i].conjugate()));
            ordered.push(upper[i].clone());
        }
        (reals.len(), ordered)
    };
    ROOTS.with(|cell| {
        let mut roots = cell.borrow_mut();
        if roots.len() > KEPT {
            roots.clear();
        }
        roots.insert(f.to_vec(), result.clone());
    });
    Ok(result)
}

fn is_known_irreducible(f: &[Int]) -> bool {
    ROOTS.with(|cell| cell.borrow().contains_key(f))
}

// ---------------------------------------------------------------------------
// Polynomials

/// The coefficients times their common denominator.
fn integer_coefficients(coefficients: &[Rat]) -> Vec<Int> {
    let mut denominator: Int = Int::ONE;
    for c in coefficients {
        denominator = lcm(&denominator, &denom(c));
    }
    coefficients
        .iter()
        .map(|c| numer(&(c * rat_from_int(&denominator))))
        .collect()
}

fn factor_expr(f: &[Int], x: &Basic) -> PolyResult<Basic> {
    let n: usize = f.len() - 1;
    let terms: Vec<(Vec<u32>, Rat)> = f
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, c)| (vec![(n - i) as u32], rat_from_int(c)))
        .collect();
    Poly::from_dict(&terms, std::slice::from_ref(x))?.as_expr()
}

// PORTED FROM SYMPY: sympy/polys/rootoftools.py:_pure_factors
/// The irreducible factors over `ZZ` with their multiplicities.
fn pure_factors(coefficients: &[Rat]) -> PolyResult<Vec<(IntegerPoly, usize)>> {
    let k: IntegerRing = ZZ;
    let (_, factors) = dup_zz_factor(&integer_coefficients(coefficients), &k)?;
    Ok(factors.into_iter().filter(|(g, _)| g.len() > 1).collect())
}

/// SymPy's `ordered` of the factors: `_nodes` then `default_sort_key`.
fn factor_key(f: &[Int], x: &Basic) -> PolyResult<(usize, crate::core::sorting::SortKey)> {
    let e: Basic = factor_expr(f, x)?;
    Ok((e.count_nodes(), crate::core::sorting::sort_key(&e)))
}

// PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._all_roots
/// The roots of the polynomial in SymPy's order, with multiplicities, by
/// their factors and indices: the real roots increasing, then (without
/// `real`) the others factor by factor.
fn addresses(coefficients: &[Rat], x: &Basic, real: bool) -> PolyResult<Vec<Address>> {
    let factors: Vec<(IntegerPoly, usize)> = pure_factors(coefficients)?;
    let mut reals: Vec<(Arc<Algebraic>, Address, usize)> = Vec::new();
    for (g, k) in &factors {
        let (count, roots) = irreducible_roots(g)?;
        for (i, r) in roots.iter().enumerate().take(count) {
            reals.push((r.clone(), (g.clone(), i), *k));
        }
    }
    let reals = sort_reals(reals, |item| item.0.clone())?;
    let mut result: Vec<Address> = Vec::new();
    for (_, address, k) in reals {
        for _ in 0..k {
            result.push(address.clone());
        }
    }
    if real {
        return Ok(result);
    }
    let mut keyed: Vec<((usize, crate::core::sorting::SortKey), IntegerPoly, usize)> = Vec::new();
    for (g, k) in factors {
        keyed.push((factor_key(&g, x)?, g, k));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, g, k) in keyed {
        let (count, roots) = irreducible_roots(&g)?;
        for i in count..roots.len() {
            for _ in 0..k {
                result.push((g.clone(), i));
            }
        }
    }
    Ok(result)
}

// PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._roots_trivial
/// The root of a linear factor, and with `radicals` of a quadratic one or
/// of a binomial, in radicals.
fn trivial(f: &[Int], index: usize, x: &Basic, radicals: bool) -> PolyResult<Option<Basic>> {
    if f.len() == 2 {
        return Ok(Some(Basic::from_rational(rat_from_parts(-f[1].clone(), f[0].clone()))));
    }
    if !radicals {
        return Ok(None);
    }
    let nonzero: usize = f.iter().filter(|c| !c.is_zero()).count();
    if f.len() == 3 || (nonzero == 2 && !f[f.len() - 1].is_zero()) {
        let poly: Poly = Poly::new(&factor_expr(f, x)?, std::slice::from_ref(x))?;
        let Some(found) = super::roots::trivial_roots(&poly)? else {
            return Ok(None);
        };
        if found.len() <= 2 || index >= found.len() {
            // a quadratic: SymPy's formula lists its roots in the order of the indices
            return Ok(found.get(index).cloned());
        }
        // a binomial: the formula lists its roots by their arguments, which is
        // not the order of the indices (the rectangles of the bisection);
        // SymPy's _roots_trivial takes found[index], another root
        // (CRootOf(x**8 + 1, 4, radicals=True) is 0.38 - 0.92*I, the root of
        // index 4 is 0.92 - 0.38*I)
        return matching_radical(&found, &irreducible_roots(f)?.1[index]);
    }
    Ok(None)
}

/// The candidate (exact, distinct roots of the polynomial of `z`) whose
/// value is `z`: the one nearest to `z`, nearer than a third of the smallest
/// distance between two candidates (`None` when no candidate is so near, or
/// one cannot be evaluated) (`_matching_radical`).
fn matching_radical(candidates: &[Basic], z: &Algebraic) -> PolyResult<Option<Basic>> {
    use crate::core::evalf::{numeric_value, parts, Real};
    const PREC: usize = 64;
    let distance = |u: &Complex, v: &Complex| -> Real {
        let (a, b) = parts(&(u - v));
        (&a * &a + &b * &b).sqrt()
    };
    let target: Complex = complex_value(z, PREC)?;
    let mut values: Vec<Complex> = Vec::new();
    for c in candidates {
        let Some(v) = numeric_value(c, PREC) else {
            return Ok(None);
        };
        values.push(v);
    }
    let mut gap: Option<Real> = None;
    for (i, u) in values.iter().enumerate() {
        for v in &values[i + 1..] {
            let d: Real = distance(u, v);
            if !gap.as_ref().is_some_and(|g| d >= *g) {
                gap = Some(d);
            }
        }
    }
    let mut best: Option<(usize, Real)> = None;
    for (i, v) in values.iter().enumerate() {
        let d: Real = distance(v, &target);
        if !best.as_ref().is_some_and(|(_, b)| d >= *b) {
            best = Some((i, d));
        }
    }
    let (Some(gap), Some((i, d))) = (gap, best) else {
        return Ok(None);
    };
    let three: Real = real_rat(&rat(3, 1), PREC);
    Ok(if d < gap / three {
        Some(candidates[i].clone())
    } else {
        None
    })
}

/// The root as [`rootof`] of its irreducible factor gives it: the integer
/// basis of the factor taken out too (`rootof(f, k)` of a composite `f` takes
/// out that of `f` only, and SymPy's node of the factor was not the one of
/// `rootof` of the factor itself: sympy/sympy#32061 FR19,
/// `CRootOf(x**4 - 32*x**2 + 1280, 0)` for a root of `(x**4 - 32*x**2 +
/// 1280)*(4*x**5 - ...)` where `rootof(x**4 - 32*x**2 + 1280, 0)` is
/// `4*CRootOf(x**4 - 2*x**2 + 5, 0)`) (`_root`).
fn root(address: &Address, x: &Basic, radicals: bool) -> PolyResult<Basic> {
    let (f, index) = address;
    if let Some(t) = trivial(f, *index, x, radicals)? {
        return Ok(t);
    }
    let rationals: Vec<Rat> = f.iter().map(rat_from_int).collect();
    let (coeff, reduced) = preprocessed(&rationals, x)?;
    if coeff != Basic::one() {
        // the factor is irreducible, and so is the scaled one (primitive, positive leading coefficient), whose roots
        // are in the same order
        return scaled(&coeff, root(&(integer_coefficients(&reduced), *index), x, radicals)?);
    }
    complex_root_of(&factor_expr(f, x)?, &Basic::integer(Int::from(*index)))
}

/// The roots of the polynomial with the rational `coefficients` (highest
/// degree first) in `x`, as SymPy's `Poly.all_roots` (with `real`,
/// `Poly.real_roots`) gives them.
pub fn polynomial_roots(coefficients: &[Rat], x: &Basic, radicals: bool, real: bool) -> PolyResult<Vec<Basic>> {
    if coefficients.iter().all(|c| c.is_zero()) {
        return Err(value_error("the roots of the zero polynomial".to_string()));
    }
    let (coeff, scaled_coefficients) = preprocessed(coefficients, x)?;
    let mut result: Vec<Basic> = Vec::new();
    for address in addresses(&scaled_coefficients, x, real)? {
        result.push(scaled(&coeff, root(&address, x, radicals)?)?);
    }
    Ok(result)
}

// PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._get_roots
/// SymPy's `preprocess_roots`: the roots are `coeff` times those of the
/// polynomial returned.
fn preprocessed(coefficients: &[Rat], x: &Basic) -> PolyResult<(Basic, Vec<Rat>)> {
    let n: usize = coefficients.len() - 1;
    let terms: Vec<(Vec<u32>, Rat)> = coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, c)| (vec![(n - i) as u32], c.clone()))
        .collect();
    let poly: Poly = Poly::from_dict(&terms, std::slice::from_ref(x))?;
    let (coeff, scaled_poly) = super::polyroots::preprocess_roots(&poly)?;
    let mut found: Vec<Rat> = Vec::new();
    for c in scaled_poly.all_coeffs()? {
        match c.as_rational() {
            Some(v) if c.is_number_node() => found.push(v.clone()),
            _ => {
                return Err(PolyError::Type(format!(
                    "rational coefficients are expected, got {}",
                    c
                )))
            }
        }
    }
    Ok((coeff, found))
}

fn scaled(coeff: &Basic, root: Basic) -> PolyResult<Basic> {
    if *coeff == Basic::one() {
        return Ok(root);
    }
    crate::core::mul::mul(&[coeff.clone(), root])
}

// ---------------------------------------------------------------------------
// Polynomials with algebraic coefficients

/// A univariate polynomial whose coefficients are algebraic numbers written
/// with `I`, radicals and `CRootOf` nodes, not all of them rational: the atoms
/// of the number field of the coefficients ([`NumberField`], whose generator
/// is the `CRootOf` node itself when it is the only atom) and the dense
/// coefficients in that field, highest degree first (`_AlgebraicPolynomial`;
/// the field is the one of [`number_field`], which is kept by its atoms).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct AlgebraicPolynomial {
    variable: Basic,
    atoms: Vec<Basic>,
    coefficients: Vec<AlgebraicElement>,
}

impl AlgebraicPolynomial {
    fn field(&self) -> PolyResult<Rc<NumberField>> {
        number_field(&self.atoms)
    }

    fn degree(&self) -> usize {
        self.coefficients.len().saturating_sub(1)
    }

    /// The coefficients as expressions in the atoms of the field.
    fn coefficient_exprs(&self) -> PolyResult<Vec<Basic>> {
        let field: Rc<NumberField> = self.field()?;
        self.coefficients.iter().map(|c| field.expr(c)).collect()
    }
}

/// A univariate polynomial whose roots are taken: its rational coefficients,
/// or its coefficients in a number field (`algebraic`, the rational ones then
/// empty) (`_Polynomial`).
struct Polynomial {
    rational: Vec<Rat>,
    algebraic: Option<AlgebraicPolynomial>,
    variable: Basic,
}

impl Polynomial {
    /// The degree, `-1` for the zero polynomial.
    fn degree(&self) -> i64 {
        match &self.algebraic {
            Some(p) => p.degree() as i64,
            None => self.rational.len() as i64 - 1,
        }
    }
}

/// The univariate polynomial `f` in `x` (or in the one symbol of `f`): its
/// rational coefficients, or its coefficients in the number field of the
/// algebraic numbers among them (`I`, radicals and `CRootOf` nodes);
/// `NotImplemented` for a coefficient which is not such a number (`pi`, a
/// float, a parameter) (`_as_poly`).
fn as_poly(f: &Basic, x: Option<&Basic>) -> PolyResult<Polynomial> {
    let x: Basic = match x {
        Some(x) => x.clone(),
        None => {
            let mut symbols: Vec<Basic> = f.free_symbols().into_iter().collect();
            symbols.sort_by_key(|s| s.to_string());
            if symbols.len() != 1 {
                return Err(value_error(format!("a univariate polynomial is expected, got {}", f)));
            }
            symbols.remove(0)
        }
    };
    let poly: Option<Poly> = match Poly::new(f, std::slice::from_ref(&x)) {
        Ok(p) => Some(p),
        // ZZ_I, RR: not domains of the ported Poly
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed, _)) => None,
        Err(PolyError::Polys(_, _)) => return Err(value_error(format!("{} is not a polynomial in {}", f, x))),
        Err(e) => return Err(e),
    };
    if let Some(poly) = poly {
        let domain: String = poly.domain.name();
        if domain == "ZZ" || domain == "QQ" {
            let mut coefficients: Vec<Rat> = Vec::new();
            for c in poly.all_coeffs()? {
                match c.as_rational() {
                    Some(v) if c.is_number_node() => coefficients.push(v.clone()),
                    _ => {
                        return Err(PolyError::NotImplemented(format!(
                            "CRootOf is not supported over {}",
                            domain
                        )))
                    }
                }
            }
            return Ok(Polynomial {
                rational: coefficients,
                algebraic: None,
                variable: x,
            });
        }
    }
    let Some(algebraic) = algebraic_polynomial(f, &x)? else {
        return Err(PolyError::NotImplemented(format!(
            "CRootOf is not supported over the coefficients of {}",
            f
        )));
    };
    if algebraic.coefficients.iter().all(|c| c.len() <= 1) {
        // rational numbers written with algebraic ones (r**3 - r for a root r of y**3 - y - 1)
        let rational: Vec<Rat> = algebraic
            .coefficients
            .iter()
            .map(|c| c.first().cloned().unwrap_or(Rat::ZERO))
            .collect();
        return Ok(Polynomial {
            rational,
            algebraic: None,
            variable: x,
        });
    }
    Ok(Polynomial {
        rational: Vec::new(),
        algebraic: Some(algebraic),
        variable: x,
    })
}

/// `e` as a polynomial in `x` over the number field of its coefficients
/// ([`ext_polys`]); `None` when a coefficient is not a number of such a field
/// (`_algebraic_polynomial`).
fn algebraic_polynomial(e: &Basic, x: &Basic) -> PolyResult<Option<AlgebraicPolynomial>> {
    let found = match ext_polys(std::slice::from_ref(e), std::slice::from_ref(x), &[], true) {
        Ok(Some(found)) => found,
        Ok(None)
        | Err(
            PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::Value(_)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_),
        ) => return Ok(None),
        Err(error) => return Err(error),
    };
    let terms: BTreeMap<usize, AlgebraicElement> = found.polys[0]
        .terms
        .iter()
        .map(|(m, c)| (m[0] as usize, c.clone()))
        .collect();
    Ok(Some(AlgebraicPolynomial {
        variable: x.clone(),
        atoms: found.field.atoms.clone(),
        coefficients: dup_from_dict(&terms, &found.field.field),
    }))
}

/// A box containing the values of the polynomial `c` (rational coefficients,
/// highest degree first) on the box `t` (`_polynomial_box`).
fn polynomial_box(c: &[Rat], t: &Box4) -> Box4 {
    let mut b: Box4 = (Rat::ZERO, Rat::ZERO, Rat::ZERO, Rat::ZERO);
    for a in c {
        b = box_product(&b, t);
        b = (&b.0 + a, &b.1 + a, b.2, b.3);
    }
    b
}

/// A box containing the values of the polynomial whose coefficients lie in
/// the boxes `coefficients` (highest degree first) on `z` (`_horner_box`).
fn horner_box(coefficients: &[Box4], z: &Box4) -> Box4 {
    let mut b: Box4 = (Rat::ZERO, Rat::ZERO, Rat::ZERO, Rat::ZERO);
    for c in coefficients {
        b = box_product(&b, z);
        b = (&b.0 + &c.0, &b.1 + &c.1, &b.2 + &c.2, &b.3 + &c.3);
    }
    b
}

fn contains_zero(b: &Box4) -> bool {
    b.0 <= Rat::ZERO && Rat::ZERO <= b.1 && b.2 <= Rat::ZERO && Rat::ZERO <= b.3
}

/// The indices of the `count` candidates (distinct numbers among which are
/// the roots of `h`, whose coefficients are polynomials in `theta` with
/// rational coefficients, `count` of them) which are roots of `h`. A candidate
/// is excluded when the value of `h` on the boxes of the candidate and of
/// `theta`, in exact rational interval arithmetic, does not contain zero,
/// which proves that it is no root; the boxes are refined until `count`
/// candidates are left, which are then the roots (the value at a root is zero,
/// those at the others are not, and the boxes shrink to them). No numerical
/// comparison decides: an exclusion is a proof, the rest is a count
/// (`_roots_among`).
fn roots_among(
    h: &[AlgebraicElement],
    theta: &Algebraic,
    candidates: &[Arc<Algebraic>],
    count: usize,
) -> PolyResult<Vec<usize>> {
    let mut left: Vec<usize> = (0..candidates.len()).collect();
    let mut eps: Rat = rat(1, 4);
    loop {
        crate::timeout::check()?;
        let t: Box4 = theta.enclosure(&eps)?;
        let boxes: Vec<Box4> = h.iter().map(|c| polynomial_box(c, &t)).collect();
        let mut kept: Vec<usize> = Vec::new();
        for i in left {
            if contains_zero(&horner_box(&boxes, &candidates[i].enclosure(&eps)?)) {
                kept.push(i);
            }
        }
        left = kept;
        if left.len() == count {
            return Ok(left);
        }
        if left.len() < count {
            return Err(arithmetic_error("a root of the gcd was excluded".to_string()));
        }
        eps = &eps / rat(16, 1);
    }
}

/// `q(c*x)` (dense over `K`, highest degree first) (`_scaled_argument`).
fn scaled_argument(q: &[AlgebraicElement], c: &Rat, k: &AlgebraicField) -> Vec<AlgebraicElement> {
    if c.is_one() {
        return q.to_vec();
    }
    let mut power: Rat = Rat::ONE;
    let mut result: Vec<AlgebraicElement> = Vec::with_capacity(q.len());
    for a in q.iter().rev() {
        result.push(k.mul(a, &k.from_rational(&power)));
        power = &power * c;
    }
    result.reverse();
    result
}

/// The indices, among the roots of the irreducible `g` (integer coefficients)
/// in SymPy's order, of the roots of `q` (dense over the field): `gcd(q, g)`
/// over the field has as many roots, all the roots of `g` when its degree is
/// that of `g`, otherwise found by [`roots_among`] (`_common_roots`).
fn common_roots(q: &[AlgebraicElement], g: &[Int], field: &NumberField) -> PolyResult<Vec<usize>> {
    let k: &AlgebraicField = &field.field;
    let lifted: Vec<AlgebraicElement> = g.iter().map(|a| k.from_integer(a)).collect();
    let h: Vec<AlgebraicElement> = dup_gcd(q, &lifted, k);
    let count: usize = h.len().saturating_sub(1);
    let n: usize = g.len() - 1;
    if count == 0 {
        return Ok(Vec::new());
    }
    if count == n {
        return Ok((0..n).collect());
    }
    roots_among(&h, &field.theta, &irreducible_roots(g)?.1, count)
}

/// A root of a polynomial with algebraic coefficients: its address among the
/// roots of the norm with the integer basis taken out, and its multiplicity.
type AlgebraicEntry = (Address, usize);

/// The integer basis of the norm and the distinct roots.
type AlgebraicEntries = (Rat, Vec<AlgebraicEntry>);

thread_local! {
    /// The distinct roots of the polynomials with algebraic coefficients in
    /// SymPy's order, with the integer basis of the norm.
    static ALGEBRAIC_ROOTS: RefCell<BTreeMap<AlgebraicPolynomial, Rc<AlgebraicEntries>>> =
        const { RefCell::new(BTreeMap::new()) };
}

// PORTED FROM SYMPY: sympy/polys/rootoftools.py:ComplexRootOf._get_roots_alg
/// The distinct roots of `p` in SymPy's order of `Poly.all_roots` over an
/// algebraic field (`_get_roots_alg`), with their multiplicities: the roots of
/// the norm `N(p)` (SymPy's `lift`, the resultant with the minimal polynomial
/// of the generator of the field, whose roots are those of `p` and of its
/// conjugates), the integer basis `c` taken out (`preprocess_roots`), in
/// SymPy's order; each root of `p` at its first place, with the multiplicity
/// of its square-free factor in `p`. Which roots of an irreducible factor `g`
/// of the norm are roots of a square-free factor `q` of `p` is decided exactly
/// ([`common_roots`]), where SymPy evaluates `q` numerically at the roots of
/// the norm (`which_all_roots`). Returns `c` and the roots by their addresses
/// among the roots of the factors of the norm divided by `c`
/// (`_algebraic_entries`).
fn algebraic_entries(p: &AlgebraicPolynomial) -> PolyResult<Rc<AlgebraicEntries>> {
    if let Some(found) = ALGEBRAIC_ROOTS.with(|cell| cell.borrow().get(p).cloned()) {
        return Ok(found);
    }
    let field: Rc<NumberField> = p.field()?;
    let k: &AlgebraicField = &field.field;
    let x: &Basic = &p.variable;
    let (coeff, scaled_norm) = preprocessed(&dup_ext_norm(&p.coefficients, k), x)?;
    let Some(c) = coeff.as_rational().filter(|_| coeff.is_rational_class()).cloned() else {
        let exprs: Vec<String> = p.coefficient_exprs()?.iter().map(|e| e.to_string()).collect();
        return Err(PolyError::NotImplemented(format!(
            "the integer basis {} of the norm of ({})",
            coeff,
            exprs.join(", ")
        )));
    };
    let (_, squarefree) = dup_sqf_list(&p.coefficients, k);
    let shifted: Vec<(Vec<AlgebraicElement>, usize)> = squarefree
        .iter()
        .map(|(q, m)| (scaled_argument(q, &c, k), *m))
        .collect();
    let factors: Vec<IntegerPoly> = pure_factors(&scaled_norm)?.into_iter().map(|(g, _)| g).collect();
    let mut chosen: HashMap<Address, usize> = HashMap::new();
    for g in &factors {
        for (q, m) in &shifted {
            for index in common_roots(q, g, &field)? {
                chosen.insert((g.clone(), index), *m);
            }
        }
    }
    // the order of `addresses` restricted to the roots of p: the real roots in increasing order, then the others
    // factor by factor
    let mut reals: Vec<(Arc<Algebraic>, AlgebraicEntry)> = Vec::new();
    for g in &factors {
        let (count, roots) = irreducible_roots(g)?;
        for (i, r) in roots.iter().enumerate().take(count) {
            let address: Address = (g.clone(), i);
            if let Some(m) = chosen.get(&address) {
                reals.push((r.clone(), (address, *m)));
            }
        }
    }
    let mut entries: Vec<AlgebraicEntry> = sort_reals(reals, |item| item.0.clone())?
        .into_iter()
        .map(|(_, entry)| entry)
        .collect();
    let mut keyed: Vec<((usize, crate::core::sorting::SortKey), IntegerPoly)> = Vec::new();
    for g in factors {
        keyed.push((factor_key(&g, x)?, g));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, g) in keyed {
        let (count, roots) = irreducible_roots(&g)?;
        for i in count..roots.len() {
            let address: Address = (g.clone(), i);
            if let Some(m) = chosen.get(&address) {
                entries.push((address, *m));
            }
        }
    }
    let result: Rc<AlgebraicEntries> = Rc::new((c, entries));
    ALGEBRAIC_ROOTS.with(|cell| {
        let mut known = cell.borrow_mut();
        if known.len() > KEPT {
            known.clear();
        }
        known.insert(p.clone(), result.clone());
    });
    Ok(result)
}

/// The roots of `p` with multiplicities, in SymPy's order
/// ([`algebraic_entries`]), as SymPy's `_get_roots_alg` writes them: those of
/// the norm, radicals for its quadratic factors and its binomials with
/// `radicals`; with `real` the real roots only (`_algebraic_roots`).
fn algebraic_roots(p: &AlgebraicPolynomial, radicals: bool, real: bool) -> PolyResult<Vec<Basic>> {
    let found: Rc<AlgebraicEntries> = algebraic_entries(p)?;
    let (c, entries): &AlgebraicEntries = &found;
    let coeff: Basic = Basic::from_rational(c.clone());
    let mut result: Vec<Basic> = Vec::new();
    for (address, m) in entries {
        if real && address.1 >= irreducible_roots(&address.0)?.0 {
            continue;
        }
        let value: Basic = scaled(&coeff, root(address, &p.variable, radicals)?)?;
        result.extend(std::iter::repeat(value).take(*m));
    }
    Ok(result)
}

/// The address of the `k`-th root of `p` (multiplicities counted) among the
/// roots of its own minimal polynomial (primitive, positive leading
/// coefficient) (`_algebraic_address`).
fn algebraic_address(p: &AlgebraicPolynomial, k: usize) -> PolyResult<Address> {
    let found: Rc<AlgebraicEntries> = algebraic_entries(p)?;
    let (c, entries): &AlgebraicEntries = &found;
    let mut k: usize = k;
    for ((g, index), m) in entries {
        if k < *m {
            if c.is_one() {
                return Ok((g.clone(), *index));
            }
            let value: Algebraic = irreducible_roots(g)?.1[*index].mul(&Algebraic::from_rational(c))?;
            let minimal: IntegerPoly = value.minpoly();
            for (i, candidate) in irreducible_roots(&minimal)?.1.iter().enumerate() {
                if candidate.equals(&value)? {
                    return Ok((minimal, i));
                }
            }
            return Err(arithmetic_error(format!(
                "the root {} is not found among the roots of its minimal polynomial",
                value.repr()?
            )));
        }
        k -= *m;
    }
    Err(PolyError::Index("root index out of range".to_string()))
}

/// (`_roots_of`)
fn roots_of(p: &Polynomial, radicals: bool, real: bool) -> PolyResult<Vec<Basic>> {
    if p.degree() < 1 {
        return Ok(Vec::new());
    }
    match &p.algebraic {
        Some(a) => algebraic_roots(a, radicals, real),
        None => polynomial_roots(&p.rational, &p.variable, radicals, real),
    }
}

/// The roots of `f` with multiplicities, in SymPy's order. The coefficients
/// are rational numbers, or algebraic numbers written with `I`, radicals and
/// `CRootOf` nodes: then the roots are those of the norm of `f` which are roots
/// of `f`, in the order of the roots of the norm, as SymPy's `Poly(f, x,
/// extension=True).all_roots()` gives them (decided exactly) (`all_roots`).
pub fn all_roots(f: &Basic, x: Option<&Basic>, radicals: bool) -> PolyResult<Vec<Basic>> {
    roots_of(&as_poly(f, x)?, radicals, false)
}

/// The real roots of `f` with multiplicities, increasing; algebraic
/// coefficients as in [`all_roots`] (`real_roots`).
pub fn real_roots(f: &Basic, x: Option<&Basic>, radicals: bool) -> PolyResult<Vec<Basic>> {
    let _evaluating = crate::core::parameters::evaluating();
    roots_of(&as_poly(f, x)?, radicals, true)
}

/// The numbers of real roots and of all roots of `f`, with
/// multiplicities (`root_count`).
pub fn root_count(f: &Basic, x: Option<&Basic>) -> PolyResult<(usize, usize)> {
    let p: Polynomial = as_poly(f, x)?;
    if let Some(a) = &p.algebraic {
        let mut real: usize = 0;
        for ((g, index), m) in &algebraic_entries(a)?.1 {
            if *index < irreducible_roots(g)?.0 {
                real += *m;
            }
        }
        return Ok((real, a.degree()));
    }
    let (_, scaled_coefficients) = preprocessed(&p.rational, &p.variable)?;
    Ok((
        addresses(&scaled_coefficients, &p.variable, true)?.len(),
        p.rational.len() - 1,
    ))
}

/// The `index`-th root of `f` in SymPy's order, evaluated as SymPy's
/// `rootof` (a negative index counts from the end). The coefficients may be
/// algebraic numbers written with `I`, radicals and `CRootOf` nodes (SymPy's
/// `CRootOf` refuses them): the roots are then in the order of [`all_roots`],
/// and each is written as a root of the norm of `f`, a polynomial with
/// rational coefficients.
pub fn rootof(f: &Basic, index: i64, x: Option<&Basic>, radicals: bool) -> PolyResult<Basic> {
    let p: Polynomial = as_poly(f, x)?;
    let degree: i64 = p.degree();
    if degree <= 0 {
        return Err(value_error(format!("cannot construct CRootOf object for {}", f)));
    }
    if index < -degree || index >= degree {
        return Err(PolyError::Index(format!(
            "root index out of [{}, {}] range, got {}",
            -degree,
            degree - 1,
            index
        )));
    }
    let mut k: usize = (if index < 0 { index + degree } else { index }) as usize;
    let gen: &Basic = &p.variable;
    if let Some(a) = &p.algebraic {
        let found: Rc<AlgebraicEntries> = algebraic_entries(a)?;
        for (address, m) in &found.1 {
            if k < *m {
                return scaled(&Basic::from_rational(found.0.clone()), root(address, gen, radicals)?);
            }
            k -= *m;
        }
        return Err(PolyError::Index("root index out of range".to_string()));
    }
    let (coeff, scaled_coefficients) = preprocessed(&p.rational, gen)?;
    let found: Vec<Address> = addresses(&scaled_coefficients, gen, false)?;
    scaled(&coeff, root(&found[k], gen, radicals)?)
}

// ---------------------------------------------------------------------------
// The node

/// The integer of an `Integer` node.
fn index_of(k: &Basic) -> PolyResult<i64> {
    match k.head() {
        Head::Rational {
            integer_class: true,
            value,
        } => i64::try_from(value.numerator())
            .map_err(|_| value_error(format!("expected an integer root index, got {}", k))),
        _ => Err(value_error(format!("expected an integer root index, got {}", k))),
    }
}

/// The node `CRootOf(f, k)`: its arguments checked and stored, never
/// evaluated (`ComplexRootOf(f, k)`).
pub fn complex_root_of(f: &Basic, k: &Basic) -> PolyResult<Basic> {
    let index: i64 = index_of(k)?;
    let symbols: Vec<Basic> = f.free_symbols().into_iter().collect();
    if symbols.len() != 1 {
        return Err(value_error(format!(
            "CRootOf(f, k) takes a univariate polynomial, got {}",
            f
        )));
    }
    let p: Polynomial = as_poly(f, Some(&symbols[0]))?;
    let degree: i64 = p.degree();
    if degree < 1 {
        return Err(value_error(format!("cannot construct CRootOf object for {}", f)));
    }
    if index < 0 || index >= degree {
        return Err(PolyError::Index(format!(
            "root index out of [0, {}] range, got {}",
            degree - 1,
            index
        )));
    }
    let ground: Vec<Basic> = match &p.algebraic {
        Some(a) => a.coefficient_exprs()?,
        None => Vec::new(),
    };
    let data: RootData = RootData {
        coefficients: p.rational,
        variable: p.variable,
        algebraic: p.algebraic,
        ground,
    };
    Ok(Basic::new(
        Head::ComplexRootOf(Arc::new(data)),
        vec![f.clone(), Basic::integer(Int::from(index))],
    ))
}

/// The data of a `CRootOf` node.
pub fn data_of(e: &Basic) -> &RootData {
    match e.head() {
        Head::ComplexRootOf(d) => d,
        _ => unreachable!("a CRootOf node"),
    }
}

/// The index of a `CRootOf` node.
pub fn index_of_node(e: &Basic) -> usize {
    index_of(&e.args()[1]).expect("a checked index") as usize
}

/// Whether `e` has a `CRootOf` node.
pub(crate) fn has_root(e: &Basic) -> bool {
    matches!(e.head(), Head::ComplexRootOf(_)) || e.args().iter().any(has_root)
}

/// The node `e` rebuilt from new arguments, evaluated (`_evaluated`: `rootof`
/// without radicals).
pub fn rebuild_root(e: &Basic, args: &[Basic]) -> PolyResult<Basic> {
    if !matches!(
        args[1].head(),
        Head::Rational {
            integer_class: true,
            ..
        }
    ) {
        return Err(PolyError::Type(format!(
            "invalid arguments of a CRootOf: ({}, {})",
            args[0], args[1]
        )));
    }
    let variable: &Basic = &data_of(e).variable;
    let found: PolyResult<Basic> = rootof(&args[0], index_of(&args[1])?, Some(variable), false);
    if args[0] != e.args()[0] && matches!(found, Err(PolyError::Value(_) | PolyError::NotImplemented(_))) {
        // the variable of the polynomial is bound: a rewriting of the polynomial which treats it as a free symbol
        // is no polynomial in it (expand(complex=True) writes y as re(y) + I*im(y), and SymPy's CRootOf then
        // raises: roots(x**3 - r, x) failed in roots_binomial); the root itself is unchanged
        return rootof(&e.args()[0], index_of_node(e) as i64, Some(variable), false);
    }
    found
}

fn address_of(coefficients: &[Rat], x: &Basic, index: usize) -> PolyResult<Address> {
    if coefficients.len() > 2 {
        let integers: Vec<Int> = integer_coefficients(coefficients);
        let mut content: Int = Int::ZERO;
        for c in &integers {
            content = gcd(&content, c);
        }
        let mut normalised: Vec<Int> = integers.iter().map(|c| c / &content).collect();
        if normalised[0] < Int::ZERO {
            normalised = normalised.into_iter().map(|c| -c).collect();
        }
        if is_known_irreducible(&normalised) {
            // already known to be irreducible
            return Ok((normalised, index));
        }
    }
    Ok(addresses(coefficients, x, false)?[index].clone())
}

/// The irreducible factor of the root and its index among the roots of
/// that factor (for algebraic coefficients, the minimal polynomial of the
/// root over `QQ`) (`address`).
pub fn address(e: &Basic) -> PolyResult<Address> {
    let data: &RootData = data_of(e);
    if let Some(p) = &data.algebraic {
        return algebraic_address(p, index_of_node(e));
    }
    address_of(&data.coefficients, &data.variable, index_of_node(e))
}

/// The algebraic number of the root (`algebraic`).
pub fn algebraic(e: &Basic) -> PolyResult<Arc<Algebraic>> {
    let (f, index) = address(e)?;
    Ok(irreducible_roots(&f)?.1[index].clone())
}

/// Whether the number which is not real is on the imaginary axis.
fn real_part_is_zero(z: &Algebraic) -> PolyResult<bool> {
    Ok(compare_real_part(z, &Rat::ZERO, &Rat::ONE)? == 0)
}

/// The facts (`_eval_facts`).
pub fn root_facts(e: &Basic) -> FactList {
    let mut facts: FactList = FactList::new();
    let Ok(a) = algebraic(e) else {
        return facts;
    };
    for (p, v) in [
        (Predicate::commutative, true),
        (Predicate::complex, true),
        (Predicate::finite, true),
        (Predicate::algebraic, true),
        (Predicate::transcendental, false),
    ] {
        facts.set(p, v);
    }
    if a.is_real() {
        let Ok(s) = a.sign() else {
            return facts;
        };
        for (p, v) in [
            (Predicate::real, true),
            (Predicate::extended_real, true),
            (Predicate::imaginary, false),
            (Predicate::zero, s == 0),
            (Predicate::positive, s > 0),
            (Predicate::negative, s < 0),
            (Predicate::rational, a.is_rational()),
        ] {
            facts.set(p, v);
        }
        if !a.is_rational() {
            facts.set(Predicate::irrational, true);
        }
        return facts;
    }
    let imaginary: bool = real_part_is_zero(&a).unwrap_or(false);
    for (p, v) in [
        (Predicate::real, false),
        (Predicate::extended_real, false),
        (Predicate::zero, false),
        (Predicate::rational, false),
        (Predicate::integer, false),
        (Predicate::imaginary, imaginary),
    ] {
        facts.set(p, v);
    }
    facts
}

/// The polynomial and the index of a `CRootOf` node as SymPy's `CRootOf`
/// has them: the irreducible factor in the variable of the node
/// (`ComplexRootOf.polynomial_root`).
pub fn polynomial_root(e: &Basic) -> PolyResult<Option<(Poly, usize)>> {
    let Head::ComplexRootOf(data) = e.head() else {
        return Ok(None);
    };
    let (f, index) = address(e)?;
    let x: Basic = data.variable.clone();
    Ok(Some((
        Poly::new(&factor_expr(&f, &x)?, std::slice::from_ref(&x))?,
        index,
    )))
}

/// The value of an algebraic number at `prec` bits: the middle of its
/// isolating region refined until each part has a relative width below
/// `2**-prec` (a real part which is exactly zero is zero).
pub fn complex_value(a: &Algebraic, prec: usize) -> PolyResult<Complex> {
    let power = |k: usize| -> Rat { rat_from_parts(Int::ONE, Int::from(2).pow(k)) };
    let mut eps: Rat = power(prec + 4);
    let floor: Rat = power(4 * prec + 64);
    let relative: Rat = power(prec + 2);
    let mut imaginary: Option<bool> = if a.is_real() { Some(false) } else { None };
    let two: Rat = rat(2, 1);
    let (re_mid, im_mid) = loop {
        let (mut re_min, mut re_max, im_min, im_max) = a.enclosure(&eps)?;
        let mut re_mid: Rat = (&re_min + &re_max) / &two;
        let im_mid: Rat = (&im_min + &im_max) / &two;
        if imaginary.is_none() && re_min <= Rat::ZERO && Rat::ZERO <= re_max {
            imaginary = Some(real_part_is_zero(a)?);
        }
        if imaginary == Some(true) {
            re_mid = Rat::ZERO;
            re_min = Rat::ZERO;
            re_max = Rat::ZERO;
        }
        let abs_rat = |r: &Rat| -> Rat {
            if *r < Rat::ZERO {
                -r.clone()
            } else {
                r.clone()
            }
        };
        let real_done: bool = re_mid.is_zero() || &re_max - &re_min <= abs_rat(&re_mid) * &relative;
        let imaginary_done: bool = im_mid.is_zero() || &im_max - &im_min <= abs_rat(&im_mid) * &relative;
        if (real_done && imaginary_done) || eps < floor {
            break (re_mid, im_mid);
        }
        eps = &eps / rat(4, 1);
        let mut smallest: Rat = Rat::ONE;
        let mut any: bool = false;
        for m in [&re_mid, &im_mid] {
            if !m.is_zero() {
                let v: Rat = abs_rat(m);
                if !any || v < smallest {
                    smallest = v;
                    any = true;
                }
            }
        }
        if smallest < Rat::ONE {
            let candidate: Rat = &smallest * power(prec + 4);
            if candidate < eps {
                eps = candidate;
            }
        }
    };
    Ok(complex(real_rat(&re_mid, prec), real_rat(&im_mid, prec)))
}

/// The numerical value of a `CRootOf` node.
pub fn root_value(e: &Basic, prec: usize) -> Option<Complex> {
    let a: Arc<Algebraic> = algebraic(e).ok()?;
    complex_value(&a, prec).ok()
}

/// Whether the root `e` is the algebraic number `other`, decided exactly
/// (`None` for a number which is not built from rationals, `I`, radicals and
/// roots of polynomials, or not a number): not equal when the minimal
/// polynomial of `other` is not that of the root, else equal when the
/// isolating regions of the two numbers, refined, leave one root of that
/// polynomial between them. Never a numerical comparison alone, unlike SymPy,
/// whose answer was `True` for any number inside the current isolating
/// rectangle (SymPy issue 32061) (`ComplexRootOf._eval_is_eq`).
pub fn root_is_eq(e: &Basic, other: &Basic) -> PolyResult<Option<bool>> {
    if !crate::core::assumptions::is_number(other) || !other.free_symbols().is_empty() {
        return Ok(None);
    }
    match exact_algebraic(other)? {
        Some(value) => Ok(Some(algebraic(e)?.equals(&value)?)),
        None => Ok(None),
    }
}

/// `value`, or `None` for Python's `except (ValueError, ArithmeticError)`.
fn or_none<T>(value: PolyResult<Option<T>>) -> PolyResult<Option<T>> {
    match value {
        Err(PolyError::Value(_) | PolyError::ZeroDivision(_) | PolyError::Arithmetic(_)) => Ok(None),
        other => other,
    }
}

/// The algebraic number of an expression built from rationals, `I`, principal
/// radicals and `CRootOf` nodes by sums, products and powers with rational
/// exponents, exactly; `None` for any other expression (a float, `pi`, a
/// symbol) (`exact_algebraic`).
pub fn exact_algebraic(e: &Basic) -> PolyResult<Option<Algebraic>> {
    if matches!(e.head(), Head::ComplexRootOf(_)) {
        return Ok(Some((*algebraic(e)?).clone()));
    }
    if !e
        .preorder()
        .into_iter()
        .any(|n| matches!(n.head(), Head::ComplexRootOf(_)))
    {
        if !radical_expression(e) {
            return Ok(None);
        }
        return match super::numberfieldpolys::algebraic_value(e) {
            Err(PolyError::Type(_)) => Ok(None),
            value => or_none(value.map(Some)),
        };
    }
    or_none(exact_combination(e))
}

/// The sums, products and powers of [`exact_algebraic`].
fn exact_combination(e: &Basic) -> PolyResult<Option<Algebraic>> {
    if e.is_add() || e.is_mul() {
        let mut parts: Vec<Algebraic> = Vec::with_capacity(e.args().len());
        for a in e.args() {
            match exact_algebraic(a)? {
                Some(part) => parts.push(part),
                None => return Ok(None),
            }
        }
        let mut result: Algebraic = parts[0].clone();
        for part in &parts[1..] {
            result = if e.is_add() {
                result.add(part)?
            } else {
                result.mul(part)?
            };
        }
        return Ok(Some(result));
    }
    if e.is_pow() {
        let exponent: &Basic = &e.args()[1];
        let Some(r) = exponent.as_rational().filter(|_| exponent.is_rational_class()) else {
            return Ok(None);
        };
        let Some(base) = exact_algebraic(&e.args()[0])? else {
            return Ok(None);
        };
        let too_large = || value_error(format!("{} is too large", exponent));
        let n: i64 = i64::try_from(numer(r)).map_err(|_| too_large())?;
        let q: usize = usize::try_from(denom(r)).map_err(|_| too_large())?;
        if base.is_zero() {
            return Ok(if n > 0 { Some(base) } else { None });
        }
        let root: Algebraic = if q > 1 { base.nth_root(q)? } else { base };
        return Ok(Some(if n >= 0 { root.pow(n)? } else { root.inverse()?.pow(-n)? }));
    }
    Ok(None)
}

/// Whether `e` is built from rationals and `I` by sums, products and powers
/// with rational exponents (what `algebraic_value` takes)
/// (`_radical_expression`).
fn radical_expression(e: &Basic) -> bool {
    if e.is_rational_class() || matches!(e.head(), Head::ImaginaryUnit) {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(radical_expression);
    }
    e.is_pow() && e.args()[1].is_rational_class() && radical_expression(&e.args()[0])
}

/// The algebraic number of a rational, of `I`, of a `CRootOf` or of an
/// `IndexedRoot` with rational coefficients (`algebraic_number`).
pub fn algebraic_number(e: &Basic) -> PolyResult<Option<Arc<Algebraic>>> {
    if e.is_number_node() {
        if let Some(v) = e.as_rational() {
            return Ok(Some(Arc::new(Algebraic::from_rational(v))));
        }
    }
    if matches!(e.head(), Head::ImaginaryUnit) {
        return Ok(Some(Arc::new(Algebraic::imaginary_unit())));
    }
    if matches!(e.head(), Head::ComplexRootOf(_)) {
        return Ok(Some(algebraic(e)?));
    }
    crate::polys::cad::indexedroot::algebraic_of(e)
}

/// `e` with its real `CRootOf` nodes written as the canonical `IndexedRoot`
/// of the same number, in the variable of the node (`real_roots_indexed`).
pub fn real_roots_indexed(e: &Basic) -> PolyResult<Basic> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in e.preorder() {
        if matches!(node.head(), Head::ComplexRootOf(_)) && !rule.contains_key(&node) {
            let a: Arc<Algebraic> = algebraic(&node)?;
            if a.is_real() {
                let name: String = crate::polys::cad::indexedroot::variable_name(&data_of(&node).variable);
                rule.insert(node.clone(), crate::polys::cad::indexedroot::real_root(&a, &name)?);
            }
        }
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rule)
}

/// `CRootOf(f, k)`.
pub fn print_root(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    format!("CRootOf({}, {})", doprint(&e.args()[0]), index_of_node(e))
}
