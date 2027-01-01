//! Port of `sympy_extras/series/approximants.py`: Padé approximants and
//! rational interpolation by the extended Euclidean algorithm stopped at
//! a degree (`r = t g mod modulus`, `deg r <= m`), series reversion by
//! Lagrange inversion, the corresponding continued fraction of a power
//! series by Viskovatov's algorithm (Cuyt et al., *Handbook of Continued
//! Fractions for Special Functions*, 6.1 and 6.3) and Thiele's interpolating
//! continued fraction by inverse differences (Baker, Graves-Morris, *Padé
//! Approximants*, 7.1); in the field of the coefficients of
//! `matrices/eigen.rs`, the leading coefficients certified nonzero.

use crate::core::basic::Basic;
use crate::error::{value_error, PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::eigen::{
    coefficients as coefficients_of, Field, FunctionEntries, GaussianEntries, RationalEntries,
};
use crate::matrices::linalg::{complex_lift, kernels as kernels_of, normal, PolynomialLift};
use crate::polys::densearith::{dup_add, dup_div, dup_exquo, dup_mul, dup_mul_ground, dup_sub};
use crate::polys::densetools::dup_eval;
use crate::polys::domains::domain::Domain;
use crate::polys::euclidtools::dup_gcd;

type R = PolyResult<Basic>;
type Pair = (Vec<Basic>, Vec<Basic>);
/// A corresponding fraction: `c0` and the pairs `(a_i, k_i)`.
pub type Fraction = (Basic, Vec<(Basic, usize)>);

fn int(n: i64) -> Basic {
    Basic::int(n)
}

struct Worker<F: Field> {
    field: F,
    exact: bool,
}

type Elem<F> = <<F as Field>::D as Domain>::Elem;

impl<F: Field> Worker<F> {
    fn nonzero(&self, f: Vec<Elem<F>>) -> PolyResult<Vec<Elem<F>>> {
        if !f.is_empty() && !self.exact {
            let e: Basic = self.field.expr(&f[0])?;
            let nonzero_rational: bool = e.is_rational_class() && e != int(0);
            if !nonzero_rational && crate::simplify::structure::is_zero(&e, &[])? != Some(false) {
                return Err(PolyError::NotImplemented(format!(
                    "the coefficient {} is not proved nonzero: simplify the coefficients first",
                    e
                )));
            }
        }
        Ok(f)
    }

    fn dense(&self, ascending: &[Basic]) -> PolyResult<Vec<Elem<F>>> {
        let k: &F::D = self.field.domain();
        let mut f: Vec<Elem<F>> = ascending
            .iter()
            .rev()
            .map(|c| self.field.element(c))
            .collect::<PolyResult<_>>()?;
        while !f.is_empty() && k.is_zero(&f[0]) {
            f.remove(0);
        }
        Ok(f)
    }

    fn ascending(&self, f: &[Elem<F>]) -> PolyResult<Vec<Basic>> {
        f.iter().rev().map(|c| self.field.expr(c)).collect()
    }

    #[allow(clippy::type_complexity)]
    fn euclid(
        &self,
        modulus: Vec<Elem<F>>,
        g: Vec<Elem<F>>,
        bound: usize,
    ) -> PolyResult<(Vec<Elem<F>>, Vec<Elem<F>>, Vec<Elem<F>>)> {
        let k: &F::D = self.field.domain();
        let (mut r0, mut r1) = (modulus, g);
        let mut t0: Vec<Elem<F>> = Vec::new();
        let mut t1: Vec<Elem<F>> = vec![k.one()];
        while r1.len() as i64 - 1 > bound as i64 {
            let (quotient, remainder) = dup_div(&r0, &self.nonzero(r1.clone())?, k)?;
            r0 = std::mem::replace(&mut r1, remainder);
            let next: Vec<Elem<F>> = dup_sub(&t0, &dup_mul(&quotient, &t1, k), k);
            t0 = std::mem::replace(&mut t1, next);
        }
        let cofactor: Vec<Elem<F>> = t1.clone();
        if !r1.is_empty() {
            let common: Vec<Elem<F>> = dup_gcd(&self.nonzero(r1.clone())?, &t1, k);
            if common.len() > 1 {
                r1 = dup_exquo(&r1, &common, k)?;
                t1 = dup_exquo(&t1, &common, k)?;
            }
        } else {
            t1 = vec![k.one()];
        }
        Ok((r1, t1, cofactor))
    }

    fn normalised(&self, mut r: Vec<Elem<F>>, mut t: Vec<Elem<F>>) -> PolyResult<Pair> {
        let k: &F::D = self.field.domain();
        let last = t[t.len() - 1].clone();
        let scale = if !k.is_zero(&last) { last } else { t[0].clone() };
        if !k.is_one(&scale) {
            let inverse = k.invert(&scale)?;
            r = dup_mul_ground(&r, &inverse, k);
            t = dup_mul_ground(&t, &inverse, k);
        }
        Ok((self.ascending(&r)?, self.ascending(&t)?))
    }

    fn pade(&self, coefficients: &[Basic], m: usize, n: usize, strict: bool) -> PolyResult<Pair> {
        let k: &F::D = self.field.domain();
        let total: usize = m + n + 1;
        let mut modulus: Vec<Elem<F>> = vec![k.one()];
        modulus.extend(std::iter::repeat(k.zero()).take(total));
        let (r, t, cofactor) = self.euclid(modulus, self.dense(&coefficients[..total.min(coefficients.len())])?, m)?;
        if strict && k.is_zero(&cofactor[cofactor.len() - 1]) {
            return Err(value_error(format!(
                "the [{}/{}] Pade approximant does not exist",
                m, n
            )));
        }
        self.normalised(r, t)
    }

    fn interpolate(&self, nodes: &[Basic], values: &[Basic], degree: usize) -> PolyResult<Option<Pair>> {
        let k: &F::D = self.field.domain();
        let points: Vec<Elem<F>> = nodes.iter().map(|e| self.field.element(e)).collect::<PolyResult<_>>()?;
        let ordinates: Vec<Elem<F>> = values
            .iter()
            .map(|e| self.field.element(e))
            .collect::<PolyResult<_>>()?;
        for i in 0..points.len() {
            if points[..i].contains(&points[i]) {
                return Err(value_error("the points of interpolation are not distinct".to_string()));
            }
        }
        let mut modulus: Vec<Elem<F>> = vec![k.one()];
        let mut g: Vec<Elem<F>> = Vec::new();
        for (point, value) in points.iter().zip(ordinates.iter()) {
            let difference = k.sub(value, &dup_eval(&g, point, k));
            if !k.is_zero(&difference) {
                let weight = k.exquo(&difference, &dup_eval(&modulus, point, k))?;
                g = dup_add(&g, &dup_mul_ground(&modulus, &weight, k), k);
            }
            modulus = dup_mul(&modulus, &[k.one(), k.neg(point)], k);
        }
        let (r, t, _) = self.euclid(modulus, g, degree)?;
        for (point, value) in points.iter().zip(ordinates.iter()) {
            let denominator = dup_eval(&t, point, k);
            if k.is_zero(&denominator) || k.mul(&denominator, value) != dup_eval(&r, point, k) {
                return Ok(None);
            }
        }
        Ok(Some(self.normalised(r, t)?))
    }

    fn revert(&self, coefficients: &[Basic]) -> PolyResult<Vec<Basic>> {
        let k: &F::D = self.field.domain();
        let n: usize = coefficients.len();
        let series: Vec<Elem<F>> = coefficients
            .iter()
            .map(|c| self.field.element(c))
            .collect::<PolyResult<_>>()?;
        if n < 2 || k.is_zero(&series[1]) {
            return Err(value_error(
                "the series has no inverse: the coefficient of the first power is zero".to_string(),
            ));
        }
        self.nonzero(vec![series[1].clone()])?;
        let product = |f: &[Elem<F>], g: &[Elem<F>]| -> Vec<Elem<F>> {
            let mut out: Vec<Elem<F>> = vec![k.zero(); n - 1];
            for (i, a) in f.iter().enumerate() {
                if k.is_zero(a) {
                    continue;
                }
                for j in 0..(n - 1).saturating_sub(i) {
                    if !k.is_zero(&g[j]) {
                        out[i + j] = k.add(&out[i + j], &k.mul(a, &g[j]));
                    }
                }
            }
            out
        };
        let inverse = k.invert(&series[1])?;
        let mut phi: Vec<Elem<F>> = Vec::new();
        for kk in 0..n - 1 {
            let mut total = if kk == 0 { k.one() } else { k.zero() };
            for j in 1..=kk {
                total = k.sub(&total, &k.mul(&series[j + 1], &phi[kk - j]));
            }
            phi.push(k.mul(&total, &inverse));
        }
        let mut result: Vec<Basic> = vec![int(0)];
        let mut power: Vec<Elem<F>> = phi.clone();
        for kk in 1..n {
            result.push(self.field.expr(&k.exquo(&power[kk - 1], &k.from_int(kk as i64))?)?);
            if kk + 1 < n {
                power = product(&power, &phi);
            }
        }
        Ok(result)
    }

    /// Viskovatov's algorithm: `c0` and the pairs `(a_i, k_i)` of `c0 + a1
    /// x**k1/(1 + a2 x**k2/(1 + ...))`, as far as the coefficients determine
    /// them (`fraction`).
    fn fraction(&self, coefficients: &[Basic]) -> PolyResult<Fraction> {
        let dom: &F::D = self.field.domain();
        let series: Vec<Elem<F>> = coefficients
            .iter()
            .map(|c| self.field.element(c))
            .collect::<PolyResult<_>>()?;
        let Some(first) = series.first() else {
            return Ok((int(0), Vec::new()));
        };
        let c0: Basic = self.field.expr(first)?;
        let mut rest: Vec<Elem<F>> = vec![dom.zero()];
        rest.extend(series[1..].iter().cloned());
        let mut pairs: Vec<(Basic, usize)> = Vec::new();
        while let Some(k) = (1..rest.len()).find(|i| !dom.is_zero(&rest[*i])) {
            crate::timeout::check()?;
            let a: Elem<F> = self.nonzero(vec![rest[k].clone()])?.swap_remove(0);
            let inverse_a = dom.invert(&a)?;
            // t = rest/(a x**k): a series with t[0] = 1, known to len(rest) - k terms
            let t: Vec<Elem<F>> = rest[k..].iter().map(|c| dom.mul(c, &inverse_a)).collect();
            pairs.push((self.field.expr(&a)?, k));
            let length: usize = t.len();
            if length <= 1 {
                break;
            }
            // h = 1/t modulo x**length, h[0] = 1
            let mut h: Vec<Elem<F>> = vec![dom.one()];
            for i in 1..length {
                let mut total = dom.zero();
                for j in 1..=i {
                    total = dom.sub(&total, &dom.mul(&t[j], &h[i - j]));
                }
                h.push(total);
            }
            h[0] = dom.zero();
            rest = h;
        }
        Ok((c0, pairs))
    }

    /// The inverse differences `b_k = phi_k(x_k)` of Thiele's continued
    /// fraction, fewer when `phi_k` is constant on the points left (the
    /// fraction ends there), `None` when one is infinite (a zero difference
    /// among nonzero ones) (`thiele`).
    fn thiele(&self, nodes: &[Basic], values: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
        let dom: &F::D = self.field.domain();
        let points: Vec<Elem<F>> = nodes.iter().map(|e| self.field.element(e)).collect::<PolyResult<_>>()?;
        for i in 0..points.len() {
            if points[..i].contains(&points[i]) {
                return Err(value_error("the points of interpolation are not distinct".to_string()));
            }
        }
        let mut phi: Vec<Elem<F>> = values
            .iter()
            .map(|e| self.field.element(e))
            .collect::<PolyResult<_>>()?;
        let mut out: Vec<Basic> = Vec::new();
        for k in 0..points.len() {
            out.push(self.field.expr(&phi[k])?);
            let differences: Vec<Elem<F>> = phi[k + 1..].iter().map(|v| dom.sub(v, &phi[k])).collect();
            if differences.iter().all(|d| dom.is_zero(d)) {
                // phi_k is constant on the points left: the fraction ends here and goes through all of them
                return Ok(Some(out));
            }
            if differences.iter().any(|d| dom.is_zero(d)) {
                return Ok(None);
            }
            for (i, difference) in (k + 1..points.len()).zip(&differences) {
                phi[i] = dom.quo(&dom.sub(&points[i], &points[k]), difference)?;
            }
        }
        Ok(Some(out))
    }
}

/// The operations of the approximation over the field of the coefficients.
enum Approximation {
    Gaussian(Worker<GaussianEntries>),
    Function(Worker<FunctionEntries>),
    Rational(Worker<RationalEntries>),
}

macro_rules! each {
    ($a:expr, |$w:ident| $body:expr) => {
        match $a {
            Approximation::Gaussian($w) => $body,
            Approximation::Function($w) => $body,
            Approximation::Rational($w) => $body,
        }
    };
}

fn approximation(coefficients: &[Basic]) -> PolyResult<Approximation> {
    let kernels: Vec<Basic> = kernels_of(&[&ExprMatrix::new(1, coefficients.len(), coefficients.to_vec())?]);
    if let Some(g) = complex_lift(&kernels)? {
        return Ok(Approximation::Gaussian(Worker {
            field: GaussianEntries::new(g),
            exact: true,
        }));
    }
    if !kernels.is_empty() {
        let lift: PolynomialLift = PolynomialLift::new(&kernels);
        let exact: bool = lift.exact;
        return Ok(Approximation::Function(Worker {
            field: FunctionEntries::new(lift),
            exact,
        }));
    }
    Ok(Approximation::Rational(Worker {
        field: RationalEntries::new(),
        exact: true,
    }))
}

fn polynomial(ascending: &[Basic], h: &Basic) -> R {
    let terms: Vec<Basic> = ascending
        .iter()
        .enumerate()
        .map(|(k, c)| crate::core::mul::mul(&[c.clone(), crate::core::power::pow(h, &int(k as i64))?]))
        .collect::<PolyResult<_>>()?;
    crate::core::add::add(&terms)
}

fn quotient(numerator: &[Basic], denominator: &[Basic], h: &Basic) -> R {
    normal(&crate::core::mul::div(
        &polynomial(numerator, h)?,
        &polynomial(denominator, h)?,
    )?)
}

/// The first `n` Taylor coefficients of `f` at `x0` (`taylor_coefficients`).
pub fn taylor_coefficients(f: &Basic, x: &Basic, n: i64, x0: &Basic) -> PolyResult<Vec<Basic>> {
    if n <= 0 {
        return Ok(Vec::new());
    }
    let shifted: Basic = if *x0 != int(0) {
        crate::core::subs::subs(f, x, &crate::core::add::add(&[x.clone(), x0.clone()])?)?
    } else {
        f.clone()
    };
    let expansion: Basic = crate::core::series::series(&shifted, Some(x), &int(0), n, "+", None, &int(0))?;
    let truncated: Basic = crate::core::function::expand_default(&crate::core::order::remove_o(&expansion)?)?;
    let cs: Vec<Basic> = if truncated == int(0) {
        vec![int(0)]
    } else {
        coefficients_of(&truncated, x)?
    };
    if cs.iter().any(|c| c.has(x)) {
        return Err(value_error(format!(
            "the expansion of {} at {} is not a power series",
            f, x0
        )));
    }
    let mut ascending: Vec<Basic> = cs.into_iter().rev().take(n as usize).collect();
    while (ascending.len() as i64) < n {
        ascending.push(int(0));
    }
    Ok(ascending)
}

/// The `[m/n]` Padé approximant from the Taylor coefficients
/// (`pade_from_coefficients`).
pub fn pade_from_coefficients(coefficients: &[Basic], x: &Basic, m: i64, n: i64, strict: bool) -> R {
    if m < 0 || n < 0 {
        return Err(value_error(
            "the degrees of a Pade approximant are not negative".to_string(),
        ));
    }
    if (coefficients.len() as i64) < m + n + 1 {
        return Err(value_error(format!(
            "{} coefficients are needed for the [{}/{}] approximant",
            m + n + 1,
            m,
            n
        )));
    }
    let (numerator, denominator) = each!(approximation(coefficients)?, |w| w.pade(
        coefficients,
        m as usize,
        n as usize,
        strict
    ))?;
    quotient(&numerator, &denominator, x)
}

/// The `[m/n]` Padé approximant of `f` at `x0` (`pade`).
pub fn pade(f: &Basic, x: &Basic, m: i64, n: i64, x0: &Basic, strict: bool) -> R {
    if m < 0 || n < 0 {
        return Err(value_error(
            "the degrees of a Pade approximant are not negative".to_string(),
        ));
    }
    let coefficients: Vec<Basic> = taylor_coefficients(f, x, m + n + 1, x0)?;
    let (numerator, denominator) = each!(approximation(&coefficients)?, |w| w.pade(
        &coefficients,
        m as usize,
        n as usize,
        strict
    ))?;
    quotient(&numerator, &denominator, &crate::core::add::sub(x, x0)?)
}

/// The rational function of numerator degree `degree` through the points
/// (`rational_interpolate`); `None` when there is none.
pub fn rational_interpolate(points: &[(Basic, Basic)], x: &Basic, degree: i64) -> PolyResult<Option<Basic>> {
    let count: i64 = points.len() as i64;
    if !(0 <= degree && degree < count.max(1)) {
        return Err(value_error(format!(
            "the degree of the numerator is between 0 and {}",
            count - 1
        )));
    }
    let nodes: Vec<Basic> = points.iter().map(|(p, _)| p.clone()).collect();
    let values: Vec<Basic> = points.iter().map(|(_, v)| v.clone()).collect();
    let mut all: Vec<Basic> = nodes.clone();
    all.extend(values.iter().cloned());
    let found = each!(approximation(&all)?, |w| w.interpolate(
        &nodes,
        &values,
        degree as usize
    ))?;
    match found {
        None => Ok(None),
        Some((p, q)) => Ok(Some(quotient(&p, &q, x)?)),
    }
}

/// The coefficients of the inverse series (`revert_coefficients`).
pub fn revert_coefficients(coefficients: &[Basic]) -> PolyResult<Vec<Basic>> {
    each!(approximation(coefficients)?, |w| w.revert(coefficients))
}

/// The inverse series of `f` at `x0` in `y` (`series_reversion`).
pub fn series_reversion(f: &Basic, x: &Basic, y: &Basic, n: i64, x0: &Basic) -> R {
    let coefficients: Vec<Basic> = taylor_coefficients(f, x, n, x0)?;
    if n < 2 {
        return Ok(x0.clone());
    }
    let reverted: Vec<Basic> = each!(approximation(&coefficients)?, |w| w.revert(&coefficients))?;
    crate::core::add::add(&[
        x0.clone(),
        polynomial(&reverted, &crate::core::add::sub(y, &coefficients[0])?)?,
    ])
}

/// `c0 + n1/(d1 + n2/(d2 + ...))` for the pairs `(n_i, d_i)` of the partial
/// numerators and denominators, built from the inside (`_nested`).
fn nested(c0: &Basic, parts: &[(Basic, Basic)]) -> R {
    let mut tail: Option<Basic> = None;
    for (numerator, denominator) in parts.iter().rev() {
        let below: Basic = match &tail {
            None => denominator.clone(),
            Some(t) => crate::core::add::add(&[denominator.clone(), t.clone()])?,
        };
        tail = Some(crate::core::mul::div(numerator, &below)?);
    }
    match tail {
        None => Ok(c0.clone()),
        Some(t) => crate::core::add::add(&[c0.clone(), t]),
    }
}

/// The corresponding (C-)fraction of the power series with the given
/// coefficients (of `x**0`, `x**1`, ...): `(c0, [(a_1, k_1), ...])` with `f =
/// c0 + a_1 x**k_1/(1 + a_2 x**k_2/(1 + ...))`, the `a_i` nonzero, as far as
/// the coefficients determine it (each step uses `k_i` of them), by
/// Viskovatov's algorithm: `f - c0 = a1 x**k1/h1` with `h1(0) = 1`, then the
/// same for `h1 - 1`. A rational function has a finite fraction; the
/// convergents of a normal series are the Padé approximants `[0/0], [1/0],
/// [1/1], [2/1], ...` (`corresponding_fraction_coefficients`).
pub fn corresponding_fraction_coefficients(coefficients: &[Basic]) -> PolyResult<Fraction> {
    each!(approximation(coefficients)?, |w| w.fraction(coefficients))
}

/// The corresponding fraction of `f` at `x0` from the first `n`
/// coefficients of its Taylor series (see
/// [`corresponding_fraction_coefficients`]), as a nested expression in `x -
/// x0` (`corresponding_fraction`).
pub fn corresponding_fraction(f: &Basic, x: &Basic, n: i64, x0: &Basic) -> R {
    if n <= 0 {
        return Ok(int(0));
    }
    let coefficients: Vec<Basic> = taylor_coefficients(f, x, n, x0)?;
    let (c0, pairs) = corresponding_fraction_coefficients(&coefficients)?;
    let h: Basic = crate::core::add::sub(x, x0)?;
    let parts: Vec<(Basic, Basic)> = pairs
        .iter()
        .map(|(a, k)| {
            let power: Basic = crate::core::power::pow(&h, &int(*k as i64))?;
            Ok((crate::core::mul::mul(&[a.clone(), power])?, int(1)))
        })
        .collect::<PolyResult<_>>()?;
    nested(&c0, &parts)
}

/// Thiele's interpolating continued fraction through the points `(x_i,
/// y_i)`, `b_0 + (x - x_0)/(b_1 + (x - x_1)/(b_2 + ...))` with the inverse
/// differences `b_k = phi_k(x_k)`, `phi_0 = y`, `phi_k(x_i) = (x_i -
/// x_(k-1))/(phi_(k-1)(x_i) - phi_(k-1)(x_(k-1)))`; shorter when an inverse
/// difference is the same at all the points left. `None` when one is
/// infinite at some of the points (the points in another order, or
/// [`rational_interpolate`], may still give the function)
/// (`thiele_interpolate`).
pub fn thiele_interpolate(points: &[(Basic, Basic)], x: &Basic) -> PolyResult<Option<Basic>> {
    let nodes: Vec<Basic> = points.iter().map(|(p, _)| p.clone()).collect();
    let values: Vec<Basic> = points.iter().map(|(_, v)| v.clone()).collect();
    if nodes.is_empty() {
        return Err(value_error("no points of interpolation".to_string()));
    }
    let mut all: Vec<Basic> = nodes.clone();
    all.extend(values.iter().cloned());
    let Some(found) = each!(approximation(&all)?, |w| w.thiele(&nodes, &values))? else {
        return Ok(None);
    };
    let parts: Vec<(Basic, Basic)> = nodes
        .iter()
        .zip(&found[1..])
        .map(|(node, b)| Ok((crate::core::add::sub(x, node)?, b.clone())))
        .collect::<PolyResult<_>>()?;
    nested(&found[0], &parts).map(Some)
}
