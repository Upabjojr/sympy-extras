//! Port of `sympy_extras/concrete/gosper.py` (SymPy's `gosper.py` and
//! `hypersimp`): Gosper's algorithm for the indefinite and definite sums
//! of hypergeometric terms. The polynomials in the summation variable are
//! dense lists of expressions (the constant first), each coefficient
//! cancelled; the Python operators are mirrored one at a time.

use crate::core::basic::{Basic, Function, Head};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::numbers::*;

type R = PolyResult<Basic>;

fn add(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn c(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn factor(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}

/// A polynomial in `n`: the coefficients, the constant first, each
/// cancelled (`_UPoly`).
#[derive(Clone, Debug)]
pub struct UPoly {
    pub c: Vec<Basic>,
}

impl UPoly {
    pub fn new(coeffs: &[Basic]) -> PolyResult<UPoly> {
        let mut cs: Vec<Basic> = coeffs.iter().map(c).collect::<PolyResult<_>>()?;
        while cs.last().is_some_and(|v| *v == Basic::zero()) {
            cs.pop();
        }
        Ok(UPoly { c: cs })
    }

    /// `e`, a polynomial in `n` (`ValueError` otherwise).
    pub fn of(e: &Basic, n: &Basic) -> PolyResult<UPoly> {
        let mut by: std::collections::BTreeMap<i64, Vec<Basic>> = std::collections::BTreeMap::new();
        let ex: Basic = crate::core::function::expand_default(e)?;
        for t in crate::core::expr::terms_of(&ex) {
            let (coeff, k) = crate::solvers::solvers::as_coeff_exponent(&t, n)?;
            let k_int: Option<i64> = if k.is_integer_value() {
                k.as_rational().and_then(|r| i64::try_from(&numer(r)).ok())
            } else {
                None
            };
            match k_int {
                Some(kv) if !coeff.has(n) && kv >= 0 => by.entry(kv).or_default().push(coeff),
                _ => return Err(PolyError::Value(format!("{} is not a polynomial in {}", e, n))),
            }
        }
        let top: i64 = by.keys().max().copied().unwrap_or(0);
        let coeffs: Vec<Basic> = (0..=top)
            .map(|k| crate::core::add::add(by.get(&k).map(|v| v.as_slice()).unwrap_or(&[])))
            .collect::<PolyResult<_>>()?;
        UPoly::new(&coeffs)
    }

    pub fn is_zero(&self) -> bool {
        self.c.is_empty()
    }
    pub fn degree(&self) -> i64 {
        self.c.len() as i64 - 1
    }
    pub fn lc(&self) -> Basic {
        self.c.last().cloned().unwrap_or_else(Basic::zero)
    }
    pub fn nth(&self, k: i64) -> Basic {
        if k >= 0 && (k as usize) < self.c.len() {
            self.c[k as usize].clone()
        } else {
            Basic::zero()
        }
    }
    /// The polynomial as an expression in `n`.
    /// The derivative (`diff`).
    pub fn diff(&self) -> PolyResult<UPoly> {
        let terms: Vec<Basic> = self
            .c
            .iter()
            .enumerate()
            .skip(1)
            .map(|(k, c)| crate::core::mul::mul(&[c.clone(), Basic::int(k as i64)]))
            .collect::<PolyResult<_>>()?;
        UPoly::new(&terms)
    }

    pub fn as_expr(&self, n: &Basic) -> R {
        let terms: Vec<Basic> = self
            .c
            .iter()
            .enumerate()
            .map(|(k, cv)| mul(cv, &pow(n, &int(k as i64))?))
            .collect::<PolyResult<_>>()?;
        crate::core::add::add(&terms)
    }
    fn minus(&self, other: &UPoly) -> PolyResult<UPoly> {
        let size: usize = self.c.len().max(other.c.len());
        let v: Vec<Basic> = (0..size)
            .map(|k| sub(&self.nth(k as i64), &other.nth(k as i64)))
            .collect::<PolyResult<_>>()?;
        UPoly::new(&v)
    }
    pub(crate) fn times(&self, other: &UPoly) -> PolyResult<UPoly> {
        if self.is_zero() || other.is_zero() {
            return UPoly::new(&[]);
        }
        let mut out: Vec<Basic> = vec![Basic::zero(); self.c.len() + other.c.len() - 1];
        for (i, a) in self.c.iter().enumerate() {
            for (j, b) in other.c.iter().enumerate() {
                out[i + j] = add(&out[i + j], &mul(a, b)?)?;
            }
        }
        UPoly::new(&out)
    }
    fn scale(&self, k: &Basic) -> PolyResult<UPoly> {
        let v: Vec<Basic> = self.c.iter().map(|cv| mul(cv, k)).collect::<PolyResult<_>>()?;
        UPoly::new(&v)
    }
    pub fn monic(&self) -> PolyResult<UPoly> {
        if self.c.is_empty() {
            return Ok(self.clone());
        }
        self.scale(&div(&Basic::one(), &self.lc())?)
    }
    pub fn divmod(&self, other: &UPoly) -> PolyResult<(UPoly, UPoly)> {
        let mut rem: Vec<Basic> = self.c.clone();
        let mut q: Vec<Basic> = vec![Basic::zero(); (rem.len() as i64 - other.c.len() as i64 + 1).max(1) as usize];
        let lc: Basic = other.lc();
        while rem.len() >= other.c.len() && !rem.is_empty() {
            let k: usize = rem.len() - other.c.len();
            let f: Basic = c(&div(rem.last().expect("a term"), &lc)?)?;
            q[k] = f.clone();
            for (j, b) in other.c.iter().enumerate() {
                rem[j + k] = c(&sub(&rem[j + k], &mul(&f, b)?)?)?;
            }
            while rem.last().is_some_and(|v| *v == Basic::zero()) {
                rem.pop();
            }
        }
        Ok((UPoly::new(&q)?, UPoly::new(&rem)?))
    }
    pub fn quo(&self, other: &UPoly) -> PolyResult<UPoly> {
        Ok(self.divmod(other)?.0)
    }
    pub fn gcd(&self, other: &UPoly) -> PolyResult<UPoly> {
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
            let r: UPoly = a.divmod(&b)?.1;
            a = b;
            b = r;
        }
        if a.is_zero() {
            UPoly::new(&[Basic::one()])
        } else {
            a.monic()
        }
    }
    /// `p(n + s)`.
    pub fn shift(&self, s: &Basic) -> PolyResult<UPoly> {
        let mut out: Vec<Basic> = vec![Basic::zero(); self.c.len()];
        for (k, cv) in self.c.iter().enumerate() {
            for (j, slot) in out.iter_mut().enumerate().take(k + 1) {
                let binom: Basic =
                    crate::functions::combinatorial::factorials::binomial(&int(k as i64), &int(j as i64))?;
                *slot = add(slot, &mul(&mul(cv, &binom)?, &pow(s, &int((k - j) as i64))?)?)?;
            }
        }
        UPoly::new(&out)
    }
}

/// The determinant by fraction-free (Bareiss) elimination.
fn determinant(rows: &[Vec<Basic>]) -> R {
    let mut m: Vec<Vec<Basic>> = rows.to_vec();
    let size: usize = m.len();
    if size == 0 {
        return Ok(Basic::one());
    }
    let mut sign: i64 = 1;
    let mut previous: Basic = Basic::one();
    for k in 0..size - 1 {
        if m[k][k] == Basic::zero() {
            let Some(pivot) = (k + 1..size).find(|r| m[*r][k] != Basic::zero()) else {
                return Ok(Basic::zero());
            };
            m.swap(k, pivot);
            sign = -sign;
        }
        for i in k + 1..size {
            for j in k + 1..size {
                let v: Basic = sub(&mul(&m[i][j], &m[k][k])?, &mul(&m[i][k], &m[k][j])?)?;
                m[i][j] = c(&div(&v, &previous)?)?;
            }
        }
        previous = m[k][k].clone();
    }
    c(&mul(&int(sign), &m[size - 1][size - 1])?)
}

/// The polynomial `p` in `x` times the least common denominator of its
/// coefficients, as an expression (`_cleared`).
pub(crate) fn cleared(p: &UPoly, x: &Basic) -> R {
    let dens: Vec<Basic> =
        p.c.iter()
            .map(|cv| crate::core::expr::as_numer_denom(cv).map(|(_, d)| d))
            .collect::<PolyResult<_>>()?;
    let scale: Basic = crate::polys::polytools::lcm_list(&dens, &[])?;
    let terms: Vec<Basic> =
        p.c.iter()
            .enumerate()
            .map(|(k, cv)| mul(&c(&mul(cv, &scale)?)?, &pow(x, &int(k as i64))?))
            .collect::<PolyResult<_>>()?;
    crate::core::add::add(&terms)
}

/// The resultant of `a` and `b` up to a factor free of the symbols of `b`
/// not in `a`: by the typed polynomials, by the Sylvester determinant
/// when a coefficient is outside their domains.
fn resultant(a: &UPoly, b: &UPoly) -> R {
    let (da, db) = (a.degree(), b.degree());
    if da < 0 || db < 0 {
        return Ok(Basic::zero());
    }
    let size: usize = (da + db) as usize;
    if size == 0 {
        return Ok(Basic::one());
    }
    let x: Basic = Dummy::new("x", &[]).0;
    let typed = (|| -> R {
        let ca: Basic = cleared(a, &x)?;
        let cb: Basic = cleared(b, &x)?;
        crate::polys::polytools::resultant_expr(&ca, &cb, std::slice::from_ref(&x))
    })();
    match typed {
        Ok(r) => return Ok(r),
        Err(PolyError::NotImplemented(m)) if m.starts_with("not ported") => return Err(PolyError::NotImplemented(m)),
        Err(PolyError::Polys(..))
        | Err(PolyError::Value(_))
        | Err(PolyError::Type(_))
        | Err(PolyError::NotImplemented(_)) => {}
        Err(err) => return Err(err),
    }
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for k in 0..db as usize {
        let mut row: Vec<Basic> = vec![Basic::zero(); size];
        for (j, cv) in a.c.iter().rev().enumerate() {
            row[k + j] = cv.clone();
        }
        rows.push(row);
    }
    for k in 0..da as usize {
        let mut row: Vec<Basic> = vec![Basic::zero(); size];
        for (j, cv) in b.c.iter().rev().enumerate() {
            row[k + j] = cv.clone();
        }
        rows.push(row);
    }
    determinant(&rows)
}

/// The nonnegative integer roots of `r` in `h`, from the linear factors
/// of its factorization.
fn nonnegative_integer_roots(r: &Basic, h: &Basic) -> PolyResult<Vec<i64>> {
    let (numer_, _) = crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(r, false, true)?)?;
    let mut roots: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
    let f: Basic = factor(&numer_)?;
    for t in crate::core::expr::factors_of(&f) {
        let base: Basic = if t.is_pow() { t.args()[0].clone() } else { t.clone() };
        if !base.has(h) {
            continue;
        }
        let p: UPoly = match UPoly::of(&base, h) {
            Ok(p) => p,
            Err(PolyError::Value(_)) => continue,
            Err(err) => return Err(err),
        };
        if p.degree() == 1 {
            let root: Basic = c(&div(&crate::core::mul::neg(&p.nth(0))?, &p.nth(1))?)?;
            if root.is_integer_value() {
                if let Some(v) = root.as_rational().and_then(|q| i64::try_from(&numer(q)).ok()) {
                    if v >= 0 {
                        roots.insert(v);
                    }
                }
            }
        }
    }
    Ok(roots.into_iter().collect())
}

/// `None` for the errors of the native algebra on polynomials it does not
/// factor (`BasePolynomialError`, `ValueError`, `TypeError`,
/// `NotImplementedError`).
fn factored_or_none<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(
            PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::NotImplemented(_),
        ) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The irreducible factors of `p` in `n` as polynomials in `n`.
pub(crate) fn irreducible_factors(p: &UPoly, n: &Basic) -> PolyResult<Vec<UPoly>> {
    crate::polys::polytools::factor_list(&cleared(p, n)?, &[])?
        .1
        .iter()
        .filter(|(f, _)| f.has(n))
        .map(|(f, _)| UPoly::of(f, n))
        .collect()
}

/// The nonnegative integers `h` with `gcd(A(n), B(n + h)) != 1` (the
/// nonnegative integer roots of the resultant of `A(n)` and `B(n + h)`), from
/// the irreducible factors of `A` and `B`: `r(n + h)` is `p(n)` for monic
/// factors `p` of `A` and `r` of `B` of one degree `d`, which gives `h` from
/// the coefficients of `n**(d - 1)`; `None` when they cannot be factored. The
/// resultant of two polynomials of degree 3 with four parameters took a minute
/// (known bugs, batch 30: the symbolic Pfaff-Saalschütz sum spent most of its
/// time there) (`_dispersion_set`).
pub fn dispersion_set(big_a: &UPoly, big_b: &UPoly, n: &Basic) -> PolyResult<Option<Vec<i64>>> {
    let monic = |p: &UPoly| -> PolyResult<Vec<UPoly>> { irreducible_factors(p, n)?.iter().map(UPoly::monic).collect() };
    let factors = || -> PolyResult<(Vec<UPoly>, Vec<UPoly>)> { Ok((monic(big_a)?, monic(big_b)?)) };
    let Some((of_a, of_b)) = factored_or_none(factors())? else {
        return Ok(None);
    };
    let mut found: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
    for p in &of_a {
        let d: i64 = p.degree();
        for r in &of_b {
            if r.degree() != d || d < 1 {
                continue;
            }
            let h: Basic = c(&div(&sub(&p.nth(d - 1), &r.nth(d - 1))?, &int(d))?)?;
            if !crate::core::expr::is_integer_class(&h) {
                continue;
            }
            let Some(value) = h.as_rational().and_then(|q| i64::try_from(&numer(q)).ok()) else {
                continue;
            };
            if value < 0 || found.contains(&value) {
                continue;
            }
            let mut same: bool = true;
            for (u, v) in r.shift(&h)?.c.iter().zip(&p.c) {
                if c(&sub(u, v)?)? != Basic::zero() {
                    same = false;
                    break;
                }
            }
            if same {
                found.insert(value);
            }
        }
    }
    Ok(Some(found.into_iter().collect()))
}

/// The nonnegative integer roots of the resultant of `A(n)` and `B(n + h)`:
/// [`dispersion_set`] without a factorization.
pub fn dispersion_by_resultant(big_a: &UPoly, big_b: &UPoly) -> PolyResult<Vec<i64>> {
    let h: Basic = Dummy::new("h", &[]).0;
    nonnegative_integer_roots(&resultant(big_a, &big_b.shift(&h)?)?, &h)
}

/// The Gosper normal form `f/g = Z*A*C(n + 1)/(B*C(n))`: `(Z*A, B, C)`
/// (`gosper_normal`).
pub fn gosper_normal(f: &Basic, g: &Basic, n: &Basic) -> PolyResult<(UPoly, UPoly, UPoly)> {
    let (p, q) = (UPoly::of(f, n)?, UPoly::of(g, n)?);
    let (a, mut big_a) = (p.lc(), p.monic()?);
    let (b, mut big_b) = (q.lc(), q.monic()?);
    let mut big_c: UPoly = UPoly::new(&[Basic::one()])?;
    let z: Basic = c(&div(&a, &b)?)?;
    let dispersion: Vec<i64> = match dispersion_set(&big_a, &big_b, n)? {
        Some(found) => found,
        None => dispersion_by_resultant(&big_a, &big_b)?,
    };
    for i in dispersion {
        let d: UPoly = big_a.gcd(&big_b.shift(&int(i))?)?;
        big_a = big_a.quo(&d)?;
        big_b = big_b.quo(&d.shift(&int(-i))?)?;
        for j in 1..=i {
            big_c = big_c.times(&d.shift(&int(-j))?)?;
        }
    }
    Ok((big_a.scale(&z)?, big_b, big_c))
}

/// The ratio `f(k + 1)/f(k)` with the functions in gamma, expanded and
/// the powers combined, when it is a rational function of `k`
/// (`consecutive_ratio`).
pub fn consecutive_ratio(f: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
    if has_piecewise(f) {
        return piecewise_ratio(f, k);
    }
    let shifted: Basic = crate::core::subs::subs(f, k, &add(k, &Basic::one())?)?;
    let mut g: Basic = div(&shifted, f)?;
    g = crate::core::rewriting::rewrite(&g, &[], "gamma", &crate::core::rewriting::RewriteHints::default())?;
    let mut branches: Vec<Basic> = vec![g.clone()];
    if has_piecewise(&g) {
        // (the cases of rewritten factorials: the last one is the generic one; the first one too, each case being an
        // identity for the integers k. In the last one the signs (-1)**k of the rising factorials and a power 2**(-k -
        // 1) were (-2)**(-k - 1), which powsimp does not combine with 2**k: the ratio of RisingFactorial(a,
        // k)*RisingFactorial(b, k)/(RisingFactorial(c, k)*factorial(k)*2**k) was no rational function and the sum of
        // the term, Gauss's second theorem, was left alone; SymPy's hypersimp has the same)
        let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(&g, None)?;
        let (Head::Piecewise, Some(first), Some(last)) = (folded.head(), folded.args().first(), folded.args().last())
        else {
            return Err(PolyError::Type("a Piecewise is expected".to_string()));
        };
        branches = vec![last.args()[0].clone(), first.args()[0].clone()];
    }
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: true,
    };
    for branch in branches {
        let expanded: Basic = crate::core::function::expand_with(&branch, true, hints)?;
        let combined: Basic = crate::simplify::powsimp::powsimp(
            &expanded,
            true,
            crate::simplify::powsimp::Combine::Exp,
            false,
            &crate::simplify::powsimp::count_ops,
        )?;
        let kind = crate::core::expr::PolynomialKind::Rational;
        if crate::core::expr::polynomial_like(&combined, std::slice::from_ref(k), kind) == Some(true) {
            return Ok(Some(combined));
        }
    }
    Ok(None)
}

fn has_piecewise(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise))
}

/// The consecutive ratio of a term with cases: the ratio of the pieces when it
/// is the same in all of them and no condition depends on `k`, `None`
/// otherwise. SymPy takes the last piece: the ratio of `Piecewise((2**k, k <
/// 5), (3**k, True))` was 3, and the sum from 0 to `n` by Gosper's algorithm
/// `23/2` at `n = 3`, where it is 15 (`_piecewise_ratio`).
fn piecewise_ratio(e: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
    let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(e, None)?;
    if !matches!(folded.head(), Head::Piecewise) {
        return if has_piecewise(&folded) {
            Ok(None)
        } else {
            consecutive_ratio(&folded, k)
        };
    }
    let mut first: Option<Basic> = None;
    for pair in folded.args() {
        let (expr, cond) = (&pair.args()[0], &pair.args()[1]);
        if cond.has(k) || has_piecewise(expr) {
            return Ok(None);
        }
        let Some(ratio) = consecutive_ratio(expr, k)? else {
            return Ok(None);
        };
        match &first {
            None => first = Some(ratio),
            Some(known) => {
                let difference: Basic = crate::simplify::simplify::simplify(&sub(&ratio, known)?, &Default::default())?;
                if difference != Basic::zero() {
                    return Ok(None);
                }
            }
        }
    }
    Ok(first)
}

/// `consecutive_ratio` simplified (`hypersimp`).
pub fn hypersimp(f: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
    let Some(g) = consecutive_ratio(f, k)? else {
        return Ok(None);
    };
    let options = crate::simplify::simplify::Options {
        ratio: f64::INFINITY,
        ..Default::default()
    };
    Ok(Some(crate::simplify::simplify::simplify(&g, &options)?))
}

pub(crate) fn solve_linear(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for eq in equations {
        let mut row: Vec<Basic> = unknowns
            .iter()
            .map(|u| c(&crate::core::function::derivative(eq, u)?))
            .collect::<PolyResult<_>>()?;
        let mut constant: Basic = eq.clone();
        for u in unknowns {
            constant = crate::core::subs::subs(&constant, u, &Basic::zero())?;
        }
        row.push(c(&crate::core::mul::neg(&constant)?)?);
        rows.push(row);
    }
    let mut pivots: Vec<usize> = Vec::new();
    let mut r: usize = 0;
    let width: usize = unknowns.len();
    for col in 0..width {
        let Some(pivot) = (r..rows.len()).find(|i| rows[*i][col] != Basic::zero()) else {
            continue;
        };
        rows.swap(r, pivot);
        let lead: Basic = rows[r][col].clone();
        rows[r] = rows[r].iter().map(|v| c(&div(v, &lead)?)).collect::<PolyResult<_>>()?;
        for i in 0..rows.len() {
            if i != r && rows[i][col] != Basic::zero() {
                let f: Basic = rows[i][col].clone();
                let new: Vec<Basic> = rows[i]
                    .iter()
                    .zip(&rows[r])
                    .map(|(v, w)| c(&sub(v, &mul(&f, w)?)?))
                    .collect::<PolyResult<_>>()?;
                rows[i] = new;
            }
        }
        pivots.push(col);
        r += 1;
    }
    for row in &rows[r..] {
        if *row.last().expect("a constant") != Basic::zero() {
            return Ok(None);
        }
    }
    let mut solution: Vec<(Basic, Basic)> = Vec::new();
    for (i, col) in pivots.iter().enumerate() {
        let mut rest: Basic = rows[i][width].clone();
        for j in 0..width {
            if j != *col && !pivots.contains(&j) && rows[i][j] != Basic::zero() {
                rest = sub(&rest, &mul(&rows[i][j], &unknowns[j])?)?;
            }
        }
        solution.push((unknowns[*col].clone(), c(&rest)?));
    }
    Ok(Some(solution))
}

/// The rational function `g` for which `g*f` is an antidifference of `f`
/// (`gosper_term`); `None` when `f` is not Gosper-summable.
pub fn gosper_term(f: &Basic, n: &Basic) -> PolyResult<Option<Basic>> {
    let Some(r) = hypersimp(f, n)? else { return Ok(None) };
    let (p, q) = crate::core::expr::as_numer_denom(&r)?;
    let (big_a, big_b, big_c) = gosper_normal(&p, &q, n)?;
    let big_b: UPoly = big_b.shift(&Basic::negative_one())?;
    let (nn, m, kk) = (big_a.degree(), big_b.degree(), big_c.degree());
    let mut d_set: Vec<Basic> = Vec::new();
    if nn != m || big_a.lc() != big_b.lc() {
        d_set.push(int(kk - nn.max(m)));
    } else if nn == 0 {
        d_set.push(int(kk - nn + 1));
        d_set.push(Basic::zero());
    } else {
        d_set.push(int(kk - nn + 1));
        d_set.push(c(&div(&sub(&big_b.nth(nn - 1), &big_a.nth(nn - 1))?, &big_a.lc())?)?);
    }
    let candidates: Vec<i64> = d_set
        .iter()
        .filter(|d| d.is_integer_value())
        .filter_map(|d| d.as_rational().and_then(|q| i64::try_from(&numer(q)).ok()))
        .filter(|v| *v >= 0)
        .collect();
    let Some(d) = candidates.iter().max().copied() else {
        return Ok(None);
    };
    let coeffs: Vec<Basic> = (0..=d).map(|k| Dummy::new(&format!("c{}", k), &[]).0).collect();
    let reversed: Vec<Basic> = coeffs.iter().rev().cloned().collect();
    let x: UPoly = UPoly::new(&reversed)?;
    let h: UPoly = big_a
        .times(&x.shift(&Basic::one())?)?
        .minus(&big_b.times(&x)?)?
        .minus(&big_c)?;
    let Some(solution) = solve_linear(&h.c, &coeffs)? else {
        return Ok(None);
    };
    let mut xe: Basic = x.as_expr(n)?;
    xe = crate::core::subs::subs_pairs(&xe, &solution)?;
    for coeff in &coeffs {
        if !solution.iter().any(|(k, _)| k == coeff) {
            xe = crate::core::subs::subs(&xe, coeff, &Basic::zero())?;
        }
    }
    if crate::core::expr::is(&xe, crate::core::assumptions::Predicate::zero) == Some(true) || xe == Basic::zero() {
        return Ok(None);
    }
    Ok(Some(div(&mul(&big_b.as_expr(n)?, &xe)?, &big_c.as_expr(n)?)?))
}

/// `upper` at the bound `b` minus `lower` at the bound `a` of the range of
/// `var`, by substitution, at an infinite bound by a limit where the
/// substitution leaves an infinity or `nan`. `None` when such a limit is not
/// found, or for two infinities which do not add up. (The substitution of `oo`
/// alone left `2 - oo*beta(oo, 3/2)` for the divergent sum of `k*beta(k, 3/2)`,
/// the mean of a Yule-Simon distribution, sympy/sympy#31294 D1, and `nan` for
/// the sum of `k**2/2**k`; `difference_at_bounds`.)
pub fn difference_at_bounds(
    upper: &Basic,
    lower: &Basic,
    var: &Basic,
    a: &Basic,
    b: &Basic,
) -> PolyResult<Option<Basic>> {
    let infinite = |n: &Basic| {
        matches!(
            n.head(),
            Head::NaN | Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        ) || crate::core::accumbounds::is_bounds(n)
    };
    let mut values: Vec<Basic> = Vec::with_capacity(2);
    let mut at_infinity: bool = false;
    for (expr, point) in [(upper, b), (lower, a)] {
        let mut value: Basic = crate::core::subs::subs(expr, var, point)?;
        if matches!(point.head(), Head::Infinity | Head::NegativeInfinity) {
            at_infinity = true;
            if value.preorder().iter().any(infinite) {
                let Some(found) = limit_at(expr, var, point)? else {
                    return Ok(None);
                };
                value = found;
            }
        }
        values.push(value);
    }
    let result: Basic = sub(&values[0], &values[1])?;
    let undefined: bool = result.preorder().iter().any(|n| matches!(n.head(), Head::NaN));
    Ok(if at_infinity && undefined { None } else { Some(result) })
}

/// The limit of `e`, finite or infinite; `None` when it is not found or there
/// is none (`_limit_at`).
fn limit_at(e: &Basic, var: &Basic, point: &Basic) -> PolyResult<Option<Basic>> {
    let found: Basic = match crate::core::limits::limit(e, var, point, "+") {
        Ok(v) => v,
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        // (the polynomial errors are no ValueErrors)
        Err(PolyError::Value(_) | PolyError::Pole(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    let nodes = found.preorder();
    let none: bool = nodes.iter().any(|n| {
        matches!(n.head(), Head::Limit | Head::NaN | Head::ComplexInfinity) || crate::core::accumbounds::is_bounds(n)
    });
    if none || found.free_symbols().contains(var) {
        return Ok(None);
    }
    let infinity = |n: &Basic| matches!(n.head(), Head::Infinity | Head::NegativeInfinity);
    if nodes.iter().any(infinity) && !infinity(&found) {
        return Ok(None);
    }
    Ok(Some(found))
}

/// The most steps by which [`times_certificate`] moves away from an end
/// (`_SHIFTS`).
const SHIFTS: i64 = 6;

fn identically_zero(e: &Basic) -> PolyResult<bool> {
    Ok(crate::core::function::expand_default(e)? == Basic::zero())
}

/// `e*g` at `var = point` where the rational certificate `g` has a pole for
/// all the parameters (`None` elsewhere, the substitution being right there):
/// the term at `point` written as `e(point - d)` times the ratios `e(k +
/// 1)/e(k)` in between (or `e(point + d)` divided by them), whose zero cancels
/// the pole of `g`; `d` is the first shift for which the term there is a
/// number neither 0 nor infinite, no ratio in between has a pole and the
/// cancelled product has none at `point`. `None` when there is none
/// (`_times_certificate`).
fn times_certificate(e: &Basic, g: &Basic, var: &Basic, point: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::as_numer_denom;
    use crate::core::subs::subs;
    let (gn, gd) = as_numer_denom(&c(g)?)?;
    if !gd.has(var) || !identically_zero(&subs(&gd, var, point)?)? {
        return Ok(None);
    }
    let Some(ratio) = hypersimp(e, var)? else {
        return Ok(None);
    };
    let (rn, rd) = as_numer_denom(&c(&ratio)?)?;
    let regular = |p: &Basic, at: &Basic| -> PolyResult<bool> { Ok(!identically_zero(&subs(p, var, at)?)?) };
    let infinite = |n: &Basic| {
        matches!(
            n.head(),
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    };
    for d in 1..=SHIFTS {
        for down in [true, false] {
            // down: e(point) = e(point - d)*r(point - d)*...*r(point - 1), else e(point + d)/(r(point)*...*r(point +
            // d - 1))
            let offsets: Vec<i64> = if down {
                (1..=d).map(|j| -j).collect()
            } else {
                (0..d).collect()
            };
            let mut defined: bool = true;
            for j in &offsets {
                let at: Basic = add(point, &int(*j))?;
                if !regular(&rd, &at)? || (!down && !regular(&rn, &at)?) {
                    defined = false;
                    break;
                }
            }
            if !defined {
                continue;
            }
            let ratios: Vec<Basic> = offsets
                .iter()
                .map(|j| subs(&ratio, var, &add(var, &int(*j))?))
                .collect::<PolyResult<_>>()?;
            let product: Basic = crate::core::mul::mul(&ratios)?;
            let (factor_, start): (Basic, Basic) = if down {
                (product, add(point, &int(-d))?)
            } else {
                (div(&Basic::one(), &product)?, add(point, &int(d))?)
            };
            let term: Basic = subs(e, var, &start)?;
            if term.preorder().iter().any(infinite)
                || crate::core::expr::is(&term, crate::core::assumptions::Predicate::zero) == Some(true)
                || term == Basic::zero()
            {
                continue;
            }
            let (cn, cd) = as_numer_denom(&c(&div(&mul(&gn, &factor_)?, &gd)?)?)?;
            if !regular(&cd, point)? {
                continue;
            }
            return mul(&div(&subs(&cn, var, point)?, &subs(&cd, var, point)?)?, &term).map(Some);
        }
    }
    Ok(None)
}

/// The definite sum of `e` over `(var, a, b)` from its certificate `g`
/// (`gosper_definite`).
pub fn gosper_definite(e: &Basic, g: &Basic, var: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::assumptions::Predicate;
    // (the certificate cancelled: (k**3/3 - k/3)/(k**2 + k) for binomial(-k, 2) has no pole at k = 0, where its
    // substitution gave nan, and the limit taken instead was 0 at a symbolic upper end: the sum from 0 to N was 0
    // instead of N*(N + 1)*(N + 2)/6, sympy/sympy#32058 SE5)
    let g: Basic = c(g)?;
    let mut upper_e: Basic = mul(e, &add(&g, &Basic::one())?)?;
    let mut lower_e: Basic = mul(e, &g)?;
    // (an end where the certificate has a pole for all the parameters and the term is 0, as a 0*oo: the
    // substitution gave 0, and the sum of binomial(n - k, 2) from 0 to n - 1 was 0 instead of binomial(n + 1, 3),
    // sympy/sympy#32058 SE4)
    if crate::core::expr::is(b, Predicate::finite) == Some(true) {
        if let Some(at_b) = times_certificate(e, &g, var, b)? {
            upper_e = add(&at_b, &crate::core::subs::subs(e, var, b)?)?;
        }
    }
    if crate::core::expr::is(a, Predicate::finite) == Some(true) {
        if let Some(at_a) = times_certificate(e, &g, var, a)? {
            lower_e = at_a;
        }
    }
    let mut result: Option<Basic> = difference_at_bounds(&upper_e, &lower_e, var, a, b)?;
    if result.as_ref().is_some_and(|r| matches!(r.head(), Head::NaN)) {
        let lim = (|| -> R {
            sub(
                &crate::core::limits::limit(&upper_e, var, b, "+")?,
                &crate::core::limits::limit(&lower_e, var, a, "+")?,
            )
        })();
        result = match lim {
            Ok(v) => Some(v),
            Err(PolyError::NotImplemented(m)) if !m.starts_with("not ported") => None,
            Err(err) => return Err(err),
        };
    }
    let Some(result) = result else { return Ok(None) };
    let factored: Basic = factor(&result)?;
    if result.is_add() {
        #[allow(clippy::mutable_key_type)]
        let mut bounds = a.free_symbols();
        bounds.extend(b.free_symbols());
        let gammas = |n: &Basic| {
            matches!(
                n.head(),
                Head::Function(Function::Gamma | Function::RisingFactorial | Function::Factorial)
            )
        };
        let divided: bool = factored.atoms(Some(&|n: &Basic| n.is_pow())).iter().any(|node| {
            crate::core::expr::is(&node.args()[1], crate::core::assumptions::Predicate::negative) == Some(true)
                && node.preorder().iter().any(gammas)
                && !node.free_symbols().is_subset(&bounds)
        });
        if divided {
            // the two terms apart: over a common denominator the sum of gamma(b + k)/gamma(c + k) from 1 to n
            // has the factor gamma(c + 1) in both parts, undefined at c = -1, where the sum is not
            let terms: Vec<Basic> = result.args().iter().map(factor).collect::<PolyResult<_>>()?;
            return Ok(Some(crate::core::add::add(&terms)?));
        }
    }
    Ok(Some(factored))
}

/// The sum of the hypergeometric term `f` by Gosper's algorithm:
/// indefinite in `k`, or definite over `(k, a, b)` (`gosper_sum`).
pub fn gosper_sum(f: &Basic, k: &Basic, bounds: Option<(&Basic, &Basic)>) -> PolyResult<Option<Basic>> {
    let _evaluating = crate::core::parameters::evaluating();
    let Some(g) = gosper_term(f, k)? else { return Ok(None) };
    match bounds {
        None => Ok(Some(factor(&mul(f, &g)?)?)),
        Some((a, b)) => gosper_definite(f, &g, k, a, b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispersions_from_factors() {
        // Python: the docstring of _dispersion_set and test_dispersion_from_factors
        let read = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        let x: Basic = read("x");
        let poly = |text: &str| UPoly::of(&read(text), &x).unwrap().monic().unwrap();
        for (p, r, expected) in [
            ("(x + a)*(x + 3)", "(x + a - 2)*(x - 1)", vec![2, 4]),
            (
                "(x + a)*(x + 3)*(x**2 + b)",
                "(x + a - 2)*(x - 1)*((x + 5)**2 + b)",
                vec![2, 4],
            ),
            ("(x - n)*(x + a)*(x + b)", "(x + a - 3)*(x - n - 2)", vec![2, 3]),
            (
                "(x - n)*(x + a)*(x + b)",
                "(x + 1)*(x + c)*(x + 1 + a + b - c - n)",
                vec![],
            ),
        ] {
            assert_eq!(
                dispersion_set(&poly(p), &poly(r), &x).unwrap(),
                Some(expected),
                "{} {}",
                p,
                r
            );
        }
    }

    #[test]
    fn removable_poles_of_the_certificate() {
        // sympy/sympy#32058 SE4 and SE5
        #[allow(clippy::mutable_key_type)]
        let integers: std::collections::HashMap<Basic, Basic> = ["k", "n"]
            .iter()
            .map(|name| {
                let whole = [(crate::core::assumptions::Predicate::integer, true)];
                let symbol = |facts: &[_]| crate::core::symbol::Symbol::new(name, facts).0;
                (symbol(&[]), symbol(&whole))
            })
            .collect();
        let read = |text: &str| {
            let plain: Basic = crate::core::parsing::parse(text, false).unwrap();
            crate::core::function::xreplace_evaluated(&plain, &integers).unwrap()
        };
        let (k, n) = (read("k"), read("n"));
        for (term, high, at, expected) in [("binomial(n - k, 2)", "n - 1", 5, 20), ("binomial(-k, 2)", "n", 4, 20)] {
            let found: Basic = gosper_sum(&read(term), &k, Some((&int(0), &read(high))))
                .unwrap()
                .unwrap();
            assert_eq!(
                crate::core::subs::subs(&found, &n, &int(at)).unwrap(),
                int(expected),
                "{}",
                term
            );
        }
    }
}
