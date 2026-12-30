//! Port of `sympy_extras/polys/rootoftools.py` (SymPy's `RootSum`): the
//! node `RootSum(f, Lambda(var, body))` of the core, `Head::RootSum` with
//! the arguments `(f, Tuple(var), body, t)` (the `Lambda` flattened, as in
//! `ImageSet`; `t` the bound variable of `f`), which never evaluates, and
//! [`root_sum`], which evaluates as SymPy's constructor does: the
//! polynomial preprocessed (`preprocess_roots`), the terms of the function
//! free of the variable taken out, the polynomial factored, the sums over
//! linear factors (and quadratic ones with `quadratic`) written with the
//! roots, a rational function of the variable summed by the trace in
//! `K[t]/(q)` (Newton's sums), the rest as `RootSum` nodes. The node's
//! `doit` uses `roots`, its derivative is a `RootSum` of the derivative,
//! and without free symbols its value is the sum at the numerical roots
//! (mpmath's `polyroots`, ported). Coefficients with radicals of numbers
//! are taken as elements of `EX` (the polynomial is not factored).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::basic::{Basic, Head};
use crate::core::evalf::{Complex, Real};
use crate::core::symbol::Dummy;
use crate::error::{value_error, PolyError, PolyResult};
use crate::numbers::*;
use crate::polys::densearith::dup_rem;
use crate::polys::densebasic::dup_strip;
use crate::polys::domains::{Domain, SparsePolynomialRing, EX, QQ};
use crate::polys::polytools::Poly;
use crate::polys::rings::PolyElement;

type R = PolyResult<Basic>;

fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn tuple(v: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, v)
}

/// The node `RootSum(f, Lambda(var, body))` with the variable `t` of `f`.
pub fn node(f: &Basic, var: &Basic, body: &Basic, t: &Basic) -> Basic {
    Basic::new(
        Head::RootSum,
        vec![f.clone(), tuple(vec![var.clone()]), body.clone(), t.clone()],
    )
}

/// The parts `(f, var, body, t)` of a node.
pub fn parts(e: &Basic) -> (&Basic, &Basic, &Basic, &Basic) {
    let a = e.args();
    (&a[0], &a[1].args()[0], &a[2], &a[3])
}

/// The coefficients of `f` in `t`, highest degree first, over any domain
/// (`polynomial_coefficients`); a `ValueError` when it is no polynomial.
pub fn polynomial_coefficients(f: &Basic, t: &Basic) -> PolyResult<Vec<Basic>> {
    let decomposed = match crate::polys::polytools::decompose_with_gens(f, std::slice::from_ref(t)) {
        Ok(d) => d,
        Err(PolyError::Polys(_, message)) => return Err(value_error(message)),
        Err(e) => return Err(e),
    };
    let mut terms: Vec<(u32, Basic)> = Vec::new();
    for (monomial, parts) in &decomposed {
        let value: Basic = add(parts)?;
        if value != Basic::zero() {
            terms.push((monomial[0], value));
        }
    }
    let Some(n) = terms.iter().map(|(k, _)| *k).max() else {
        return Ok(vec![]);
    };
    Ok((0..=n)
        .rev()
        .map(|k| {
            terms
                .iter()
                .find(|(d, _)| *d == k)
                .map(|(_, c)| c.clone())
                .unwrap_or_else(Basic::zero)
        })
        .collect())
}

/// `sum c_k t**k` of coefficients highest degree first
/// (`expr_of_coefficients`).
pub fn expr_of_coefficients(coefficients: &[Basic], t: &Basic) -> R {
    let n: usize = coefficients.len().saturating_sub(1);
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in coefficients.iter().enumerate() {
        if *c == Basic::zero() {
            continue;
        }
        let k: usize = n - i;
        terms.push(if k > 0 {
            mul(&[c.clone(), pow(t, &Basic::int(k as i64))?])?
        } else {
            c.clone()
        });
    }
    if terms.is_empty() {
        return Ok(Basic::zero());
    }
    add(&terms)
}

fn xreplace(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    crate::core::function::xreplace_evaluated(e, rule)
}

fn call(var: &Basic, body: &Basic, value: &Basic) -> R {
    xreplace(body, &HashMap::from([(var.clone(), value.clone())]))
}

fn is_radical_number(e: &Basic) -> bool {
    if matches!(e.head(), Head::ImaginaryUnit) {
        return true;
    }
    e.is_pow()
        && e.args()[1].is_rational_class()
        && e.args()[1].as_rational().is_some_and(|v| !v.is_int())
        && e.args()[0].free_symbols().is_empty()
}

/// Whether `e` has a radical of a number or `I` (`has_radical_number`).
pub fn has_radical_number(e: &Basic) -> bool {
    e.preorder().iter().any(is_radical_number)
}

/// `e` with its constants which are not rational numbers replaced by
/// dummies (with `radicals` also the radicals of numbers and `I`), and the
/// map back (`generic_constants`).
pub fn generic_constants(e: &Basic, radicals: bool) -> PolyResult<(Basic, HashMap<Basic, Basic>)> {
    fn walk(node: &Basic, radicals: bool, forward: &mut Vec<(Basic, Basic)>) {
        if node.is_rational_class() || (!node.free_symbols().is_empty() && node.args().is_empty()) {
            return;
        }
        let integer_power: bool = node.is_pow()
            && node.args()[1].is_rational_class()
            && node.args()[1].as_rational().is_some_and(|v| v.is_int());
        if node.free_symbols().is_empty()
            && !node.is_add()
            && !node.is_mul()
            && (radicals || !has_radical_number(node))
            && !integer_power
        {
            if !forward.iter().any(|(k, _)| k == node) {
                let d: Basic = Dummy::new(&format!("c{}", forward.len()), &[]).0;
                forward.push((node.clone(), d));
            }
            return;
        }
        for a in node.args() {
            if !matches!(a.head(), Head::Tuple) && !crate::core::logic::is_boolean(a) {
                walk(a, radicals, forward);
            }
        }
    }
    let mut forward: Vec<(Basic, Basic)> = Vec::new();
    walk(e, radicals, &mut forward);
    let back: HashMap<Basic, Basic> = forward.iter().map(|(k, v)| (v.clone(), k.clone())).collect();
    if forward.is_empty() {
        return Ok((e.clone(), back));
    }
    Ok((xreplace(e, &forward.into_iter().collect())?, back))
}

/// The polynomial of a `RootSum` after `preprocess_roots`: a `Poly` over a
/// polynomial domain (`back` restoring its constants), or the
/// coefficients over `EX` (`poly` is `None`).
pub(crate) struct Polynomial {
    poly: Option<Poly>,
    back: HashMap<Basic, Basic>,
    coefficients: Vec<Basic>,
    t: Basic,
}

impl Polynomial {
    pub(crate) fn new(
        poly: Option<Poly>,
        coefficients: Vec<Basic>,
        t: &Basic,
        back: HashMap<Basic, Basic>,
    ) -> PolyResult<Polynomial> {
        let restored: Vec<Basic> = coefficients
            .iter()
            .map(|c| {
                if back.is_empty() {
                    Ok(c.clone())
                } else {
                    xreplace(c, &back)
                }
            })
            .collect::<PolyResult<_>>()?;
        Ok(Polynomial {
            poly,
            back,
            coefficients: restored,
            t: t.clone(),
        })
    }
    fn restored(&self, e: &Basic) -> R {
        if self.back.is_empty() {
            Ok(e.clone())
        } else {
            xreplace(e, &self.back)
        }
    }
    fn degree(&self) -> usize {
        self.coefficients.len().saturating_sub(1)
    }
    fn as_expr(&self) -> R {
        match &self.poly {
            Some(p) => self.restored(&p.as_expr()?),
            None => expr_of_coefficients(&self.coefficients, &self.t),
        }
    }
}

pub(crate) fn is_failure(e: &PolyError) -> bool {
    !matches!(
        e,
        PolyError::Index(_) | PolyError::Recursion(_) | PolyError::Arithmetic(_)
    )
}

fn transformed(f: &Basic, t: &Basic) -> PolyResult<(Basic, Polynomial)> {
    if polynomial_coefficients(f, t)?.is_empty() {
        return Err(value_error("the zero polynomial has no roots to sum over".to_string()));
    }
    let canceled: Basic = crate::polys::polytools::cancel(f, std::slice::from_ref(t))?;
    let numerator: Basic = crate::core::expr::as_numer_denom(&canceled)?.0;
    let ex = |numerator: &Basic| -> PolyResult<(Basic, Polynomial)> {
        Ok((
            Basic::one(),
            Polynomial::new(None, polynomial_coefficients(numerator, t)?, t, HashMap::new())?,
        ))
    };
    if has_radical_number(&numerator) {
        return ex(&numerator);
    }
    let (generic, back) = generic_constants(&numerator, false)?;
    let native: Poly = match Poly::new(&generic, std::slice::from_ref(t)) {
        Ok(p) => p,
        Err(e) if is_failure(&e) => return ex(&numerator),
        Err(e) => return Err(e),
    };
    if native.gens.as_slice() != std::slice::from_ref(t) || native.is_ex() {
        // (over EX: the polynomial as SymPy keeps it, its roots not scaled)
        return ex(&numerator);
    }
    let (coeff, poly) = crate::polys::polyroots::preprocess_roots(&native)?;
    let coefficients: Vec<Basic> = poly.all_coeffs()?;
    let p: Polynomial = Polynomial::new(Some(poly), coefficients, t, back)?;
    Ok((p.restored(&coeff)?, p))
}

fn pure_factors(p: &Polynomial) -> PolyResult<Vec<(Polynomial, usize)>> {
    let Some(poly) = &p.poly else {
        return Ok(vec![(
            Polynomial::new(None, p.coefficients.clone(), &p.t, HashMap::new())?,
            1,
        )]);
    };
    let (_, factors) = poly.factor_list()?;
    factors
        .into_iter()
        .map(|(g, k)| {
            Ok((
                Polynomial::new(Some(g.clone()), g.all_coeffs()?, &p.t, p.back.clone())?,
                k,
            ))
        })
        .collect()
}

fn simplified(e: &Basic) -> R {
    let found = crate::timeout::attempt_within(crate::settings::settings().timeout.map(|t| t / 10.0), || {
        crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
    })?;
    Ok(found.unwrap_or_else(|| e.clone()))
}

pub(crate) fn linear_root(p: &Polynomial) -> R {
    if let Some(poly) = &p.poly {
        return p.restored(&crate::polys::polyroots::roots_linear(poly)?[0]);
    }
    let (b, c) = (&p.coefficients[0], &p.coefficients[1]);
    simplified(&mul(&[
        Basic::negative_one(),
        c.clone(),
        pow(b, &Basic::negative_one())?,
    ])?)
}

pub(crate) fn quadratic_roots(p: &Polynomial) -> PolyResult<Vec<Basic>> {
    if let Some(poly) = &p.poly {
        return crate::polys::polyroots::roots_quadratic(poly)?
            .iter()
            .map(|r| p.restored(r))
            .collect();
    }
    let (a, b, c) = (&p.coefficients[0], &p.coefficients[1], &p.coefficients[2]);
    let zero: Basic = Basic::zero();
    let minus_one: Basic = Basic::negative_one();
    if *c == zero {
        return Ok(vec![
            zero,
            simplified(&mul(&[minus_one, b.clone(), pow(a, &Basic::negative_one())?])?)?,
        ]);
    }
    let sqrt = crate::polys::polyroots::sqrt_taken;
    if *b == zero {
        let r: Basic = sqrt(&simplified(&mul(&[
            minus_one,
            c.clone(),
            pow(a, &Basic::negative_one())?,
        ])?)?)?;
        return Ok(vec![neg(&r)?, r]);
    }
    let d: Basic = simplified(&add(&[
        pow(b, &Basic::int(2))?,
        mul(&[Basic::int(-4), a.clone(), c.clone()])?,
    ])?)?;
    let big_a: Basic = mul(&[Basic::int(2), a.clone()])?;
    let big_b: Basic = simplified(&mul(&[minus_one, b.clone(), pow(&big_a, &Basic::negative_one())?])?)?;
    let big_d: Basic = crate::core::exprtools::factor_terms(
        &mul(&[sqrt(&d)?, pow(&big_a, &Basic::negative_one())?])?,
        false,
        false,
        false,
        true,
    )?;
    let (mut r0, mut r1) = (crate::core::add::sub(&big_b, &big_d)?, add(&[big_b, big_d])?);
    if crate::core::expr::is_true(a, crate::core::assumptions::Predicate::negative) {
        std::mem::swap(&mut r0, &mut r1);
    } else {
        r0 = crate::polys::polyroots::expand_2arg(&r0)?;
        r1 = crate::polys::polyroots::expand_2arg(&r1)?;
    }
    Ok(vec![r0, r1])
}

fn is_rational_function(e: &Basic, var: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(var),
        crate::core::expr::PolynomialKind::Rational,
    ) == Some(true)
}

/// The sum of `g(r)/(a + b*r)` over the roots `r` of `p`, `a` and `b` with
/// symbols which `g`, a rational function, and `p` do not have: `g` is
/// reduced to a polynomial `S` modulo `p`, and `sum S(r)/(y - r) = (S*p' mod
/// p)(y)/p(y)` (both sides are proper with the same residues) at `y =
/// -a/b`. The derivative of `sum g(r)*log(x - r)` is of this form; the
/// inverse of `x - r` modulo `p` has powers of `p(x)` in its denominators,
/// and took minutes with `sqrt(2)` in the coefficients. `None` for another
/// function (`_linear_denominator_case`).
fn linear_denominator_case(p: &Polynomial, var: &Basic, body: &Basic) -> PolyResult<Option<Basic>> {
    let minus_one: Basic = Basic::negative_one();
    let mut line: Option<(Basic, Basic)> = None;
    let mut rest: Vec<Basic> = Vec::new();
    let parts: Vec<Basic> = if body.is_mul() {
        body.args().to_vec()
    } else {
        vec![body.clone()]
    };
    for part in parts {
        if part.free_symbols().iter().all(|s| s == var) {
            rest.push(part);
            continue;
        }
        if line.is_some() || !part.is_pow() || part.args()[1] != minus_one {
            return Ok(None);
        }
        let base: &Basic = &part.args()[0];
        let b: Basic = crate::core::function::diff(base, &[(var.clone(), 1)])?;
        let a: Basic = crate::core::subs::subs(base, var, &Basic::zero())?;
        if b.has(var) || b == Basic::zero() || a.has(var) {
            return Ok(None);
        }
        let left: Basic = add(&[
            base.clone(),
            neg(&a)?,
            mul(&[minus_one.clone(), b.clone(), var.clone()])?,
        ])?;
        if crate::core::function::expand_method(&left)? != Basic::zero() {
            return Ok(None);
        }
        line = Some((a, b));
    }
    let Some((a, b)) = line else {
        return Ok(None);
    };
    if p.coefficients.iter().any(|c| {
        c.free_symbols()
            .iter()
            .any(|s| a.free_symbols().contains(s) || b.free_symbols().contains(s))
    }) {
        return Ok(None);
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&mul(&rest)?)?;
    let reduced = || -> PolyResult<(Vec<Basic>, Vec<Basic>)> {
        use crate::polys::densearith::dup_mul;
        let k = EX;
        let in_ex = |cs: &[Basic]| -> PolyResult<Vec<Basic>> { cs.iter().map(|c| k.from_expr(c)).collect() };
        let big_n: Vec<Basic> = in_ex(&polynomial_coefficients(&numerator, var)?)?;
        let big_d: Vec<Basic> = in_ex(&polynomial_coefficients(&denominator, var)?)?;
        let q: Vec<Basic> = dup_strip(&in_ex(&p.coefficients)?, &k);
        let derivative: Vec<Basic> = crate::polys::densetools::dup_diff(&q, 1, &k);
        if dup_strip(&big_d, &k) == derivative {
            // (g = N/p': the sum is that of Lagrange's interpolation)
            return Ok((dup_rem(&big_n, &q, &k)?, q));
        }
        let inverse: Vec<Basic> = crate::polys::euclidtools::dup_invert(&dup_rem(&big_d, &q, &k)?, &q, &k)?;
        let s: Vec<Basic> = dup_rem(&dup_mul(&big_n, &inverse, &k), &q, &k)?;
        Ok((dup_rem(&dup_mul(&s, &derivative, &k), &q, &k)?, q))
    };
    let (over, q) = match reduced() {
        Ok(found) => found,
        Err(
            PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::ZeroDivision(_),
        ) => return Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(None),
        Err(e) => return Err(e),
    };
    let inverse: Basic = pow(&b, &minus_one)?;
    let y: Basic = mul(&[minus_one.clone(), a, inverse.clone()])?;
    let value: Basic = mul(&[
        expr_of_coefficients(&over, &y)?,
        pow(&expr_of_coefficients(&q, &y)?, &minus_one)?,
    ])?;
    Ok(Some(mul(&[minus_one, value, inverse])?))
}

fn is_symbol(e: &Basic) -> bool {
    matches!(e.head(), Head::Symbol(_) | Head::Dummy(..) | Head::Wild(_))
}

fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        Head::Wild(w) => w.symbol.name.clone(),
        _ => s.to_string(),
    }
}

/// Whether `e` is a power with an `Integer` exponent.
fn is_integer_power(e: &Basic) -> bool {
    e.is_pow() && crate::core::expr::is_integer_class(&e.args()[1])
}

/// Tells the symbols of one [`Generic`] form from those of the others.
static GENERIC_FORMS: AtomicU64 = AtomicU64::new(0);

/// The new symbols of [`generic_form`].
struct Generic {
    form: u64,
    forward: HashMap<Basic, Basic>,
    back: HashMap<Basic, Basic>,
    names: Vec<String>,
}

impl Generic {
    fn symbol(&mut self, node: &Basic) -> Basic {
        if let Some(found) = self.forward.get(node) {
            return found.clone();
        }
        let name: String = format!("_rootsum_{}_{}", self.form, self.names.len());
        let renamed: Basic = crate::core::Symbol::new(&name, &[]).0;
        self.forward.insert(node.clone(), renamed.clone());
        self.back.insert(renamed.clone(), node.clone());
        self.names.push(name);
        renamed
    }

    fn walk(&mut self, node: &Basic, var: &Basic) -> PolyResult<Option<Basic>> {
        if node.is_rational_class() {
            return Ok(Some(node.clone()));
        }
        if is_symbol(node) {
            return Ok(Some(self.symbol(node)));
        }
        if node.is_add() || node.is_mul() || is_integer_power(node) {
            let mut parts: Vec<Basic> = Vec::new();
            for a in node.args() {
                match self.walk(a, var)? {
                    Some(found) => parts.push(found),
                    None => return Ok(None),
                }
            }
            return Ok(Some(if node.is_add() {
                add(&parts)?
            } else if node.is_mul() {
                mul(&parts)?
            } else {
                pow(&parts[0], &parts[1])?
            }));
        }
        let free = node.free_symbols();
        if free.contains(var) || free.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.symbol(node)))
    }
}

/// `e`, a rational function of `var`, with its symbols and its
/// subexpressions free of `var` which are not rational operations on
/// symbols (`sqrt(x**2 + 1)`, `exp(x)`) replaced by new symbols with names
/// of their own, so that it is a rational function over the rationals of
/// the new symbols; the map back and the names (`var` first). `None` when
/// `e` has a number which is not rational (`sqrt(2)`, `I`: the `EX` path) or
/// `var` inside such a subexpression (`_generic_form`).
fn generic_form(e: &Basic, var: &Basic) -> PolyResult<Option<(Basic, Generic)>> {
    let mut generic: Generic = Generic {
        form: GENERIC_FORMS.fetch_add(1, Ordering::Relaxed),
        forward: HashMap::new(),
        back: HashMap::new(),
        names: Vec::new(),
    };
    generic.symbol(var);
    let found: Option<Basic> = generic.walk(e, var)?;
    Ok(found.map(|f| (f, generic)))
}

/// `(a, b)` with `c M**(-1) e_0 = a/b`: by Bareiss' fraction-free
/// elimination of `[[M, e_0], [c, 0]]`, whose determinant is `-det(M) c
/// M**(-1) e_0` (the Schur complement), `b = det(M)` the leading minor
/// reached on the way; `None` when `M` is singular (`_bordered_ratio`).
fn bordered_ratio<D: Domain>(m: &[Vec<D::Elem>], c: &[D::Elem], r: &D) -> PolyResult<Option<(D::Elem, D::Elem)>> {
    let d: usize = m.len();
    let mut a: Vec<Vec<D::Elem>> = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut full: Vec<D::Elem> = row.clone();
            full.push(if i == 0 { r.one() } else { r.zero() });
            full
        })
        .collect();
    let mut last: Vec<D::Elem> = c.to_vec();
    last.push(r.zero());
    a.push(last);
    let mut previous: D::Elem = r.one();
    // (a swap changes the sign of both: it cancels in the ratio)
    for k in 0..d {
        if r.is_zero(&a[k][k]) {
            let Some(i) = (k + 1..d).find(|&i| !r.is_zero(&a[i][k])) else {
                return Ok(None);
            };
            a.swap(k, i);
        }
        let pivot_row: Vec<D::Elem> = a[k].clone();
        let pivot: &D::Elem = &pivot_row[k];
        for row in a.iter_mut().skip(k + 1) {
            let factor: D::Elem = row[k].clone();
            for j in k + 1..=d {
                crate::timeout::check()?;
                let value: D::Elem = r.sub(&r.mul(&row[j], pivot), &r.mul(&factor, &pivot_row[j]));
                row[j] = r.exquo(&value, &previous)?;
            }
            row[k] = r.zero();
        }
        previous = pivot_row[k].clone();
    }
    // a[d - 1][d - 1] = +-det(M), a[d][d] = +-det(bordered)
    Ok(Some((r.neg(&a[d][d]), a[d - 1][d - 1].clone())))
}

/// The largest number of terms which the determinant of the typed trace may
/// have (the product over the variables of `n*d_i + 1`, `d_i` the degree of
/// the matrix in the `i`-th variable): past it, the exact divisions of
/// Bareiss' elimination over the polynomials do not end in reasonable time
/// (the derivative of a sum over the roots of a polynomial of degree eight
/// with `sqrt(x)` and `sqrt(1 - sqrt(x))`, about two million terms, ran for
/// hours), and the sum stays a `RootSum`.
const TYPED_TRACE_TERMS: i64 = 20_000;

/// The same bound on the degrees read on the tree of the function before
/// its fractions are put together ([`degree_bounds`]), which overestimate
/// them.
const TYPED_TRACE_ESTIMATE: i64 = 100_000;

/// What [`typed_trace`] finds.
enum TypedTrace {
    Found(Basic),
    /// Another sum: the `EX` path.
    Other,
    /// The trace is too large to compute: the sum stays a `RootSum` (the
    /// `EX` path would be slower still) (`_TraceTooLarge`).
    TooLarge,
}

/// Upper bounds of the degrees in each of the symbols `names` of the
/// numerator and of the denominator of the rational function `e` once its
/// fractions are put together, read on the tree without putting them
/// together (`a/b + c/d` is `(a d + c b)/(b d)`); `None` when `e` is not a
/// rational function of them (`_degree_bounds`).
fn degree_bounds(e: &Basic, names: &[String]) -> Option<(Vec<i64>, Vec<i64>)> {
    let size: usize = names.len();
    if is_symbol(e) {
        let mut top: Vec<i64> = vec![0; size];
        let name: String = symbol_name(e);
        if let Some(i) = names.iter().position(|n| *n == name) {
            top[i] = 1;
        }
        return Some((top, vec![0; size]));
    }
    if e.is_rational_class() {
        return Some((vec![0; size], vec![0; size]));
    }
    if e.is_add() || e.is_mul() {
        let parts: Vec<(Vec<i64>, Vec<i64>)> = e
            .args()
            .iter()
            .map(|a| degree_bounds(a, names))
            .collect::<Option<_>>()?;
        let sum = |values: &mut dyn Iterator<Item = i64>| -> i64 { values.fold(0, i64::saturating_add) };
        let bottom: Vec<i64> = (0..size).map(|i| sum(&mut parts.iter().map(|p| p.1[i]))).collect();
        let top: Vec<i64> = (0..size)
            .map(|i| {
                if e.is_mul() {
                    sum(&mut parts.iter().map(|p| p.0[i]))
                } else {
                    parts
                        .iter()
                        .map(|p| p.0[i].saturating_add(bottom[i] - p.1[i]))
                        .max()
                        .unwrap_or(0)
                }
            })
            .collect();
        return Some((top, bottom));
    }
    if is_integer_power(e) {
        let (top, bottom) = degree_bounds(&e.args()[0], names)?;
        let exponent: &Int = e.args()[1].as_rational()?.numerator();
        let k: i64 = i64::try_from(&abs(exponent)).unwrap_or(i64::MAX);
        let scaled = |degrees: Vec<i64>| -> Vec<i64> { degrees.into_iter().map(|d| d.saturating_mul(k)).collect() };
        return Some(if is_negative(exponent) {
            (scaled(bottom), scaled(top))
        } else {
            (scaled(top), scaled(bottom))
        });
    }
    None
}

/// The sum of the rational function `body` over the roots of the
/// irreducible `p` with rational coefficients when the coefficients of
/// `body` are rational functions of symbols and of subexpressions free of
/// the variable (`sqrt(x**2 + 1)`, taken as new variables): the trace of
/// `N/D` in `K[t]/(p)`, `K` the field of these variables, is `c M**(-1)
/// e_0` with `M` the matrix of the multiplication by `D` in the basis `1, t,
/// ..., t**(n - 1)` and `c_k` the trace of `N t**k` (Newton's power sums),
/// computed without fractions over the polynomials in the variables
/// (Bareiss), where the inverse of `D` modulo `p` over `EX` took minutes
/// (the derivative of a sum of logarithms of algebraic functions of degree
/// six over the roots); the variables are put back at the end, and the
/// value is kept only when its denominator is proved nonzero at a point
/// (the variables are not independent: `sqrt(x**2 + 1)**2` is `x**2 + 1`)
/// (`_typed_trace`).
fn typed_trace(p: &Polynomial, var: &Basic, body: &Basic) -> PolyResult<TypedTrace> {
    if !p.back.is_empty() || p.coefficients.iter().any(|c| !c.is_rational_class()) {
        return Ok(TypedTrace::Other);
    }
    let Some((e, Generic { back, names, .. })) = generic_form(body, var)? else {
        return Ok(TypedTrace::Other);
    };
    if back.values().all(is_symbol) {
        // rational functions of symbols: the factored trace of EX
        return Ok(TypedTrace::Other);
    }
    let t: Basic = crate::core::Symbol::new(&names[0], &[]).0;
    let n: usize = p.degree();
    if let Some((top, bottom)) = degree_bounds(&e, &names) {
        // the size of the determinant before the fractions are put
        // together (which took half a minute on the sum that is too large)
        let mut estimate: i64 = 1;
        for i in 1..names.len() {
            let factor: i64 = (n as i64).saturating_mul(top[i].max(bottom[i])).saturating_add(1);
            estimate = estimate.saturating_mul(factor);
        }
        if estimate > TYPED_TRACE_ESTIMATE {
            return Ok(TypedTrace::TooLarge);
        }
    }
    let canceled: Basic = crate::polys::polytools::cancel(&e, &[])?;
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&canceled)?;
    let r = SparsePolynomialRing::sympy(QQ, names[1..].to_vec());
    type E = PolyElement<crate::polys::domains::RationalField>;
    let in_ring =
        |f: &Basic| -> PolyResult<Vec<E>> { polynomial_coefficients(f, &t)?.iter().map(|c| r.from_expr(c)).collect() };
    let (big_n, big_d): (Vec<E>, Vec<E>) = match (in_ring(&numerator), in_ring(&denominator)) {
        (Ok(big_n), Ok(big_d)) => (big_n, big_d),
        (Err(PolyError::Value(_)), _) | (_, Err(PolyError::Value(_))) => return Ok(TypedTrace::Other),
        (Err(error), _) | (_, Err(error)) => return Err(error),
    };
    // the monic q
    let rationals: Vec<Rat> = p.coefficients.iter().filter_map(|c| c.as_rational().cloned()).collect();
    let monic: Vec<Rat> = rationals.iter().map(|a| a / &rationals[0]).collect();
    let ground = |a: &Rat| -> PolyResult<E> { r.from_expr(&Basic::from_rational(a.clone())) };
    let q: Vec<E> = monic.iter().map(ground).collect::<PolyResult<_>>()?;
    // Newton's power sums p_0, ..., p_(2n - 2) of the monic q
    let mut sums: Vec<Rat> = vec![Rat::from(n as i64)];
    for k in 1..(2 * n).saturating_sub(1) {
        let mut total: Rat = if k <= n {
            Rat::from(k as i64) * &monic[k]
        } else {
            Rat::ZERO
        };
        for i in 1..k.min(n + 1) {
            total += &monic[i] * &sums[k - i];
        }
        sums.push(-total);
    }
    let big_n: Vec<E> = dup_rem(&dup_strip(&big_n, &r), &q, &r)?;
    let big_d: Vec<E> = dup_rem(&dup_strip(&big_d, &r), &q, &r)?;
    if big_d.is_empty() {
        return Ok(TypedTrace::Other);
    }
    let mut columns: Vec<Vec<E>> = Vec::with_capacity(n);
    let mut power: Vec<E> = big_d;
    for _ in 0..n {
        let mut reduced: Vec<E> = dup_rem(&power, &q, &r)?;
        // low degree first
        let mut coordinates: Vec<E> = reduced.iter().rev().cloned().collect();
        coordinates.resize(n, r.zero());
        columns.push(coordinates);
        reduced.push(r.zero());
        power = reduced;
    }
    let m: Vec<Vec<E>> = (0..n)
        .map(|i| columns.iter().map(|column| column[i].clone()).collect())
        .collect();
    let mut c: Vec<E> = Vec::with_capacity(n);
    for k in 0..n {
        let mut total: E = r.zero();
        for (i, a) in big_n.iter().rev().enumerate() {
            if !r.is_zero(a) {
                total = r.add(&total, &r.mul(a, &ground(&sums[i + k])?));
            }
        }
        c.push(total);
    }
    let mut bound: i64 = 1;
    for i in 0..names.len() - 1 {
        let degree: i64 = m
            .iter()
            .flatten()
            .chain(&c)
            .filter(|a| !r.is_zero(a))
            .map(|a| a.degree_in(i))
            .max()
            .unwrap_or(0);
        bound = bound.saturating_mul((n as i64).saturating_mul(degree).saturating_add(1));
    }
    if bound > TYPED_TRACE_TERMS {
        return Ok(TypedTrace::TooLarge);
    }
    let Some((a, b)) = bordered_ratio(&m, &c, &r)? else {
        return Ok(TypedTrace::Other);
    };
    let (top, bottom) = r.cancel(&a, &b);
    let value_bottom: Basic = xreplace(&r.to_expr(&bottom)?, &back)?;
    if !proved_nonzero(&value_bottom)? {
        return Ok(TypedTrace::Other);
    }
    Ok(TypedTrace::Found(mul(&[
        xreplace(&r.to_expr(&top)?, &back)?,
        pow(&value_bottom, &Basic::negative_one())?,
    ])?))
}

/// Whether `e` is proved to be no zero function: a nonzero value at one of a
/// few rational points (a value which no rounding error decides)
/// (`_proved_nonzero`).
fn proved_nonzero(e: &Basic) -> PolyResult<bool> {
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().collect();
    if symbols.is_empty() {
        return Ok(*e != Basic::zero());
    }
    symbols.sort_by_key(symbol_name);
    for (k, point) in [rat(3, 7), rat(-5, 3), rat(11, 13), rat(-2, 9)].iter().enumerate() {
        let values: Vec<(Basic, Basic)> = symbols
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let value: Rat = point + rat(i as i64, 17 + k as i64);
                (s.clone(), Basic::from_rational(value))
            })
            .collect();
        if let Some((re, im)) = crate::numeric::reliable_complex(e, 15, &values) {
            if re.hypot(im) > 1e-10 {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The sum of a rational function over the roots of an irreducible `p`:
/// its trace in `K[t]/(p)` by Newton's sums. A polynomial with rational
/// coefficients and a function whose coefficients have subexpressions with
/// symbols which are not rational (`sqrt(x**2 + 1)`) go through the typed
/// trace of [`typed_trace`] (not factored); `None` too when that trace is
/// too large (the sum then stays a `RootSum`) (`_rational_case`).
fn rational_case(p: &Polynomial, var: &Basic, body: &Basic) -> PolyResult<Option<Basic>> {
    // (the bug: the inverse over the coefficients of an antiderivative of 1/((t**2 - a*t + 1)*sqrt(t**2 + b)) went
    // over 10 GB; the sum over the roots is kept instead)
    Ok(crate::core::function::within_expansion_limit(MAX_TRACE_TERMS, || trace_case(p, var, body))?.flatten())
}

/// The terms of a product of two sums from which on [`rational_case`] keeps
/// the sum over the roots.
const MAX_TRACE_TERMS: usize = 200_000;

fn trace_case(p: &Polynomial, var: &Basic, body: &Basic) -> PolyResult<Option<Basic>> {
    match typed_trace(p, var, body)? {
        TypedTrace::Found(value) => return Ok(Some(value)),
        TypedTrace::TooLarge => return Ok(None),
        TypedTrace::Other => {}
    }
    if p.coefficients
        .iter()
        .any(|c| c.preorder().iter().any(|n| n.is_pow() && is_radical_number(n)))
    {
        if let Some(value) = linear_denominator_case(p, var, body)? {
            return Ok(Some(value));
        }
    }
    let n: usize = p.degree();
    let canceled: Basic = crate::polys::polytools::cancel(body, std::slice::from_ref(var))?;
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&canceled)?;
    let (Ok(big_n), Ok(big_d)) = (
        polynomial_coefficients(&numerator, var),
        polynomial_coefficients(&denominator, var),
    ) else {
        return Ok(None);
    };
    let k = EX;
    let elements = |coefficients: Vec<Basic>| -> PolyResult<Option<Vec<Basic>>> {
        match coefficients.iter().map(|c| k.from_expr(c)).collect() {
            Ok(elements) => Ok(Some(elements)),
            Err(PolyError::Value(_)) => Ok(None),
            Err(e) => Err(e),
        }
    };
    let (Some(big_n), Some(big_d)) = (elements(big_n)?, elements(big_d)?) else {
        return Ok(None);
    };
    let lc: Basic = p.coefficients[0].clone();
    let q: Vec<Basic> = crate::polys::densebasic::dup_strip(
        &p.coefficients
            .iter()
            .map(|c| k.exquo(c, &lc))
            .collect::<PolyResult<Vec<Basic>>>()?,
        &k,
    );
    let reduced: Vec<Basic> = crate::polys::densearith::dup_rem(&big_d, &q, &k)?;
    let inverse: Vec<Basic> = match crate::polys::euclidtools::dup_invert(&reduced, &q, &k) {
        Ok(v) => v,
        Err(PolyError::Value(_)) | Err(PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let s: Vec<Basic> =
        crate::polys::densearith::dup_rem(&crate::polys::densearith::dup_mul(&big_n, &inverse, &k), &q, &k)?;
    let c: &Vec<Basic> = &q;
    let mut sums: Vec<Basic> = vec![Basic::int(n as i64)];
    for kk in 1..n {
        let mut total: Basic = mul(&[Basic::int(kk as i64), c[kk].clone()])?;
        for i in 1..kk {
            total = k.add(&total, &k.mul(&c[i], &sums[kk - i]));
        }
        sums.push(if total != Basic::zero() {
            k.neg(&total)
        } else {
            Basic::zero()
        });
    }
    let mut trace: Basic = Basic::zero();
    let m: isize = crate::polys::densebasic::dup_degree(&s);
    for (i, si) in s.iter().enumerate() {
        trace = k.add(&trace, &k.mul(si, &sums[(m - i as isize) as usize]));
    }
    Ok(Some(crate::polys::polytools::factor(
        &crate::polys::domains::expressiondomain::ex_normal(&trace)?,
        &[],
        false,
        true,
    )?))
}

/// SymPy's `RootSum.new`: a function free of the variable times the
/// degree, the rational case, or the node (`_root_sum`).
fn root_sum_new(poly: &Polynomial, var: &Basic, body: &Basic, auto: bool) -> R {
    if !body.has(var) {
        return mul(&[Basic::int(poly.degree() as i64), body.clone()]);
    }
    if auto && is_rational_function(body, var) {
        if let Some(value) = rational_case(poly, var, body)? {
            return Ok(value);
        }
    }
    Ok(node(&poly.as_expr()?, var, body, &poly.t))
}

/// The sum of `Lambda(var, body)` (the identity without one) over the
/// roots of the polynomial `f` in `t` (the one symbol of `f` without it),
/// evaluated as SymPy's `RootSum` (`root_sum`).
pub fn root_sum(f: &Basic, fun: Option<(&Basic, &Basic)>, t: Option<&Basic>, auto: bool, quadratic: bool) -> R {
    let t: Basic = match t {
        Some(t) => t.clone(),
        None => {
            let mut free: Vec<Basic> = f.free_symbols().into_iter().collect();
            free.sort_by_cached_key(crate::core::sorting::sort_key);
            if free.len() != 1 {
                return Err(value_error(format!("the variable of {} is needed", f)));
            }
            free.remove(0)
        }
    };
    let (coeff, poly) = transformed(f, &t)?;
    let (var, mut expr): (Basic, Basic) = match fun {
        Some((v, b)) => (v.clone(), b.clone()),
        None => (t.clone(), t.clone()),
    };
    if coeff != Basic::one() {
        expr = crate::core::subs::subs(&expr, &var, &mul(&[coeff, var.clone()])?)?;
    }
    let deg: Basic = Basic::int(poly.degree() as i64);
    if !expr.has(&var) {
        return mul(&[deg, expr]);
    }
    let (mut add_const, mut mul_const) = (Basic::zero(), Basic::one());
    if expr.is_add() {
        (add_const, expr) = crate::core::expr::as_independent(&expr, &var, true)?;
    }
    if expr.is_mul() {
        (mul_const, expr) = crate::core::expr::as_independent(&expr, &var, false)?;
    }
    let rational: bool = is_rational_function(&expr, &var);
    let mut terms: Vec<Basic> = Vec::new();
    for (factor_poly, k) in pure_factors(&poly)? {
        let term: Basic = if factor_poly.degree() == 1 {
            call(&var, &expr, &linear_root(&factor_poly)?)?
        } else if quadratic && factor_poly.degree() == 2 {
            let mut values: Vec<Basic> = vec![Basic::zero()];
            for r in quadratic_roots(&factor_poly)? {
                values.push(call(&var, &expr, &r)?);
            }
            add(&values)?
        } else {
            let value: Option<Basic> = if rational && auto {
                rational_case(&factor_poly, &var, &expr)?
            } else {
                None
            };
            match value {
                Some(v) => v,
                None => node(&factor_poly.as_expr()?, &var, &expr, &t),
            }
        };
        terms.push(mul(&[Basic::int(k as i64), term])?);
    }
    add(&[mul(&[mul_const, add(&terms)?])?, mul(&[deg, add_const])?])
}

/// The free symbols of a node: those of the polynomial but its variable,
/// and those of the function but its variable.
pub fn free_symbols(e: &Basic) -> std::collections::BTreeSet<Basic> {
    let (f, var, body, t) = parts(e);
    let mut result: std::collections::BTreeSet<Basic> = f.free_symbols().into_iter().filter(|s| s != t).collect();
    result.extend(body.free_symbols().into_iter().filter(|s| s != var));
    result
}

fn replaced(e: &Basic, f: Basic, body: Basic, evaluated: bool) -> R {
    let (f0, var, body0, t) = parts(e);
    if f == *f0 && body == *body0 {
        return Ok(e.clone());
    }
    if evaluated {
        root_sum(&f, Some((var, &body)), Some(t), true, false)
    } else {
        Ok(node(&f, var, &body, t))
    }
}

/// The sum with `replace` applied to its polynomial and to its function,
/// kept a node, not written in the coefficients as the substitution of the
/// class writes it: for the numerical values, which take the sum at the
/// numerical roots (`substituted_node`).
pub fn substituted_node(e: &Basic, replace: &mut dyn FnMut(&Basic) -> R) -> R {
    let (f, _, body, _) = parts(e);
    let (f2, body2) = (replace(f)?, replace(body)?);
    replaced(e, f2, body2, false)
}

/// A dummy for the bound variable `var` of the `scope` when a substitution
/// of `new` for `old` in it would capture the free `var` of `new`; `None`
/// when nothing is to be renamed (`Basic._without_capture`).
pub(crate) fn captured(scope: &[Basic], var: &Basic, old: &Basic, new: &Basic) -> Option<Basic> {
    if old == var
        || !new.free_symbols().contains(var)
        || old.free_symbols().contains(var)
        || !scope.iter().any(|part| part.preorder().contains(old))
    {
        return None;
    }
    let (Head::Symbol(data) | Head::Dummy(data, _)) = var.head() else {
        return None;
    };
    Some(Dummy::new(&data.name, &data.given).0)
}

/// `subs`: the bound variables left alone, and renamed where `new`
/// contains them; the result evaluated.
pub fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    if e == old {
        return Ok(new.clone());
    }
    let (f, var, body, t) = parts(e);
    let safe_t: Option<Basic> = captured(std::slice::from_ref(f), t, old, new);
    let safe_var: Option<Basic> = captured(std::slice::from_ref(body), var, old, new);
    if safe_t.is_some() || safe_var.is_some() {
        let (f1, t1) = match safe_t {
            Some(d) => (xreplace(f, &HashMap::from([(t.clone(), d.clone())]))?, d),
            None => (f.clone(), t.clone()),
        };
        let (body1, var1) = match safe_var {
            Some(d) => (xreplace(body, &HashMap::from([(var.clone(), d.clone())]))?, d),
            None => (body.clone(), var.clone()),
        };
        return subs(&node(&f1, &var1, &body1, &t1), old, new);
    }
    let f2: Basic = if old == t {
        f.clone()
    } else {
        crate::core::subs::subs(f, old, new)?
    };
    let body2: Basic = if old == var {
        body.clone()
    } else {
        crate::core::subs::subs(body, old, new)?
    };
    replaced(e, f2, body2, true)
}

/// `_xreplace_evaluated`.
pub fn xreplace_evaluated(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    if let Some(v) = rule.get(e) {
        return Ok(v.clone());
    }
    let (f, _, body, _) = parts(e);
    replaced(e, xreplace(f, rule)?, xreplace(body, rule)?, true)
}

/// `_xreplace` (unevaluated).
pub fn xreplace_plain(e: &Basic, rule: &HashMap<Basic, Basic>) -> Basic {
    if let Some(v) = rule.get(e) {
        return v.clone();
    }
    let (f, var, body, t) = parts(e);
    let (f2, body2) = (f.xreplace(rule), body.xreplace(rule));
    if f2 == *f && body2 == *body {
        return e.clone();
    }
    node(&f2, var, &body2, t)
}

/// The rebuild evaluated (`_evaluated`).
pub fn evaluated(args: &[Basic]) -> R {
    root_sum(
        &args[0],
        Some((&args[1].args()[0], &args[2])),
        Some(&args[3]),
        true,
        false,
    )
}

/// The sum written with the roots when they are all found (`doit`).
pub fn doit(e: &Basic) -> R {
    let (f, var, body, t) = parts(e);
    let degree: usize = polynomial_coefficients(f, t)?.len().saturating_sub(1);
    let found: Vec<Basic> = match crate::polys::polyroots::roots_list(f, std::slice::from_ref(t), true, true, None) {
        Ok(found) => found,
        Err(err) if is_failure(&err) => return Ok(e.clone()),
        Err(err) => return Err(err),
    };
    if found.len() < degree {
        return Ok(e.clone());
    }
    let values: Vec<Basic> = found.iter().map(|r| call(var, body, r)).collect::<PolyResult<_>>()?;
    add(&values)
}

/// The derivative of the sum, the roots moving with `s` when the polynomial
/// depends on it: at a simple root of `P(t, s)`, `r' = -P_s(r)/P_t(r)`, so the
/// summand is `f_s - f_t P_s/P_t` (SymPy differentiates the summand only,
/// sympy/sympy#31179); an unevaluated derivative for a polynomial whose roots
/// are not simple for a generic `s`. The sum of a rational function is
/// written in the coefficients unless that is too large (see
/// [`typed_trace`]): it stays a sum over the roots then
/// (`_eval_derivative_node`).
pub fn derivative(e: &Basic, s: &Basic) -> R {
    use crate::polys::polytools::{cancel, gcd_expr};
    let (f, var, body, t) = parts(e);
    let mut d: Basic = crate::core::function::derivative(body, s)?;
    let p_s: Basic = crate::core::function::derivative(f, s)?;
    if p_s != Basic::zero() {
        let p_t: Basic = crate::core::function::derivative(f, t)?;
        let unevaluated = || crate::core::function::derivative_node(e, &[(s.clone(), 1)]);
        let common: Basic = match gcd_expr(f, &p_t, std::slice::from_ref(t)) {
            Ok(common) => common,
            Err(PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_)) => return Ok(unevaluated()),
            Err(error) => return Err(error),
        };
        if common.has(t) {
            return Ok(unevaluated());
        }
        let rate: Basic = cancel(&mul(&[p_s, pow(&p_t, &Basic::negative_one())?])?, &[])?;
        let moving: Basic = rate.xreplace(&HashMap::from([(t.clone(), var.clone())]));
        let slope: Basic = crate::core::function::derivative(body, var)?;
        d = add(&[d, mul(&[Basic::negative_one(), slope, moving])?])?;
    }
    let poly: Polynomial = Polynomial::new(None, polynomial_coefficients(f, t)?, t, HashMap::new())?;
    root_sum_new(&poly, var, &d, true)
}

fn rat_of_real(r: &Real) -> Rat {
    let repr = r.repr();
    let significand: Int = repr.significand().clone();
    let exponent: isize = repr.exponent();
    if exponent >= 0 {
        Rat::from(significand << (exponent as usize))
    } else {
        rat_from_parts(significand, Int::ONE << ((-exponent) as usize))
    }
}

/// The value of a node without free symbols: the sum of the function at
/// the numerical roots (`_numeric_node`).
pub fn numeric_value(e: &Basic, prec: usize) -> Option<Complex> {
    if !free_symbols(e).is_empty() {
        return None;
    }
    let (f, var, body, t) = parts(e);
    let working: usize = prec + 30;
    let coefficients: Vec<Basic> = polynomial_coefficients(f, t).ok()?;
    let mut values: Vec<Complex> = Vec::new();
    for c in &coefficients {
        values.push(crate::core::evalf::numeric_value(c, working)?);
    }
    if values.len() < 2 {
        return Some(crate::core::evalf::complex_real(
            crate::core::evalf::real_rat(&Rat::ZERO, prec),
            prec,
        ));
    }
    let found: Vec<Complex> =
        crate::polys::regularchains::solutions::polyroots_complex(&values, 500, 2 * working, working)?;
    let mut total: Option<Complex> = None;
    for z in found {
        let (re, im) = crate::core::evalf::parts(&z);
        let point: Basic = add(&[
            Basic::from_rational(rat_of_real(&re)),
            mul(&[Basic::from_rational(rat_of_real(&im)), Basic::imaginary_unit()]).ok()?,
        ])
        .ok()?;
        let value: Complex = crate::core::evalf::numeric_value(&call(var, body, &point).ok()?, working)?;
        total = Some(match total {
            None => value,
            Some(t) => t + value,
        });
    }
    total
}

/// `str` of a node.
pub fn print(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let (f, var, body, _) = parts(e);
    format!("RootSum({}, Lambda({}, {}))", doprint(f), doprint(var), doprint(body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;
    use crate::core::printing::sstr;

    fn sum(f: &str, body: &str) -> (Basic, Basic) {
        let (t, x): (Basic, Basic) = (parse("t", true).unwrap(), parse("x", true).unwrap());
        (node(&parse(f, true).unwrap(), &t, &parse(body, true).unwrap(), &t), x)
    }

    /// The derivatives of sums of logarithms of algebraic functions, as in
    /// Python.
    #[test]
    fn typed_traces() {
        for (f, body, expected) in [
            (
                "t**3 - t - 1",
                "t*log(x + t*sqrt(x**2 + 1))",
                "(2*x**3/sqrt(x**2 + 1) - 2*x*sqrt(x**2 + 1) + 3)/(x**3 - x*(x**2 + 1) + (x**2 + 1)**(3/2))",
            ),
            (
                "3*t**3 - t + 1",
                "t*log(sqrt(x**2 + 1) + t)",
                "(-2*x - 3*x/sqrt(x**2 + 1))/(3*(x**2 + 1)**(3/2) - sqrt(x**2 + 1) - 1)",
            ),
            (
                "t**4 + 1",
                "log(x - t*sqrt(x**2 + 1))",
                "(4*x**3 + 4*x*(x**2 + 1))/(x**4 + (x**2 + 1)**2)",
            ),
            (
                "961*t**6 - 279*t**4 + 28*t**2 - 1",
                "t*log(sqrt(x**2 + 1) + t*x)/2",
                "(-3*x**6/sqrt(x**2 + 1) + 59*x**4*sqrt(x**2 + 1) - 335*x**2*(x**2 + 1)**(3/2) + 279*(x**2 + 1)**(5/2))/(-x**6 + 28*x**4*(x**2 + 1) - 279*x**2*(x**2 + 1)**2 + 961*(x**2 + 1)**3)",
            ),
        ] {
            let (s, x) = sum(f, body);
            assert_eq!(sstr(&crate::core::function::derivative(&s, &x).unwrap()), expected);
        }
    }

    /// A sum whose trace is a determinant with too many terms stays a node,
    /// also when its variables get values.
    #[test]
    fn large_sums_stay_nodes() {
        let (s, x) = sum(
            "t**8 - t**3 + 2",
            "t*log(t**5*x**(3/2) + x**2*(1 - sqrt(x))**(3/2) + sqrt(1 - sqrt(x))*(t**3*sqrt(x) + t*sqrt(1 - sqrt(x)) + x) + 1)",
        );
        let derivative: Basic = crate::core::function::derivative(&s, &x).unwrap();
        assert!(derivative.preorder().iter().any(|n| matches!(n.head(), Head::RootSum)));
        let rule: HashMap<Basic, Basic> = [(x, Basic::from_rational(rat(3, 10)))].into_iter().collect();
        let value: Basic = crate::numeric::substituted(&s, &rule, &mut HashMap::new()).unwrap();
        assert!(matches!(value.head(), Head::RootSum) && value.free_symbols().is_empty());
        let (re, im) = crate::numeric::reliable_complex(
            &derivative,
            15,
            &[(parse("x", true).unwrap(), Basic::from_rational(rat(3, 10)))],
        )
        .unwrap();
        assert!((re - 3.0538636580283938).abs() < 1e-12 && im.abs() < 1e-12);
    }
}
