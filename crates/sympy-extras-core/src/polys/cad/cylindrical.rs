//! Port of `sympy_extras/polys/cad/cylindrical.py`: cylindrical
//! descriptions of semialgebraic sets (`cylindrical_formula`,
//! `cylindrical_set`, `cylindrical_cases`, `cylindrical_counts`, and the
//! last resort of `quantifier_elimination`): the true cells of a
//! decomposition described level by level, each variable between root
//! functions of the ones before.
//!
//! A root function is written explicitly when the polynomial has degree one
//! or two in its variable on the cell (the coefficients of a projection
//! polynomial have constant signs on the cell, which tell its degree there
//! and the branch of the quadratic formula), and as an `IndexedRoot`
//! otherwise. Consecutive cells of a stack with the same description of
//! their higher coordinates are joined (a sector, the section which closes
//! it and the next sector give one interval), and so are the cells of the
//! parameters over which the description of another cell is valid
//! ([`same_over`], decided exactly at the sample points).
//!
//! The coefficients of the projection factors and the factors themselves,
//! which the Python keeps in module dictionaries, are kept with the
//! decomposition here ([`Tables`]).

// References: C. W. Brown, Solution formula construction for truth invariant CAD's, PhD thesis,
// University of Delaware, 1999 (the extended language with indexed roots); G. E. Collins, Quantifier
// elimination for real closed fields by cylindrical algebraic decomposition, LNCS 33, 1975
// (delineability, the stack construction); A. Strzebonski, Cylindrical algebraic decomposition using
// validated numerics, J. Symbolic Comput. 41 (2006) (the form of the output).

#![allow(clippy::mutable_key_type)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Head, RelOp};
use crate::core::expr::{is, is_false};
use crate::core::exprtools::factor_terms;
use crate::core::function::expand_default;
use crate::core::logic::{and_, false_, or_, true_};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::relational::{eq, ge, gt, le, lt, ne};
use crate::core::subs::subs;
use crate::error::{value_error, PolyError, PolyResult, PolysErrorKind};
use crate::numbers::{rat_from_parts, rat_is_negative, Int, Rat};
use crate::polys::polytools::Poly;
use crate::polys::rings::Monomial;
use crate::sets::conditionset::condition_set;
use crate::sets::sets::{empty_set, finite_set, interval, point_set, product_set, reals, union};
use crate::timeout::attempt_within;

use super::indexedroot::{indexed_root, real_number};
use super::lifting::{Cad, CadCell};
use super::projection::Method;
use super::qe::{sign_formula, truth_values, CellTruth, Prune, Quantifier};
use super::samplepoints::{compare_real, order_of, rational, Real, Sign};

/// The seconds given to the core to tell whether two bounds meet
/// (`_PROOF_SECONDS`).
const PROOF_SECONDS: f64 = 2.0;

fn int(n: i64) -> Basic {
    Basic::integer(Int::from(n))
}

/// A real root over a cell: the `index`-th of `poly` (`_Root`), whose
/// expression is `expr`.
#[derive(Clone)]
struct Root {
    poly: Poly,
    expr: Basic,
    index: usize,
    value: Real,
    degree: i64,
}

/// How a root function is written (the `kind` of `_Bound`, and the `form`
/// of a root by radicals).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Number,
    Linear,
    Double,
    Quadratic,
    Indexed,
    Radical,
    Zero,
}

/// The meaning of a root function, for its values over other cells than
/// the one it was written on ([`bound_value`]): a number (a constant,
/// written over a cell of dimension 0), or a root of the projection factor
/// `poly` written by the formula of its `kind`: the one root of a
/// polynomial of degree one (`Linear`), the double root `-b/(2*a)` of a
/// quadratic one (`Double`), the root `(-b + selector*sqrt(b**2 -
/// 4*a*c))/(2*a)` of a quadratic one (`Quadratic`), the `selector`-th
/// distinct real root (`Indexed`, an `IndexedRoot`), or a root by radicals
/// of a polynomial `h(x**power)` with `h` of the `degree` one or two
/// (`Radical`, [`radical_root`]): `sign*(inner_sign*u)**(1/power)` with `u`
/// the root of `deflated` (`h`, or `h/u` when it is `reduced`) given by its
/// `form`, `Linear`, `Double` or `Quadratic` with the branch `selector`; or
/// the root 0 of a polynomial whose constant coefficient vanishes (`Zero`)
/// (`_Bound`).
#[derive(Clone)]
struct Meaning {
    /// The position in the order of creation: the identity of the Python
    /// object, the key of its kept values.
    id: usize,
    /// The polynomial and its expression.
    poly: Option<(Poly, Basic)>,
    kind: Kind,
    selector: i64,
    value: Option<Real>,
    power: usize,
    form: Kind,
    sign: Sign,
    inner_sign: Sign,
    deflated: Option<Basic>,
    degree: usize,
    reduced: bool,
}

impl Meaning {
    fn new(ctx: &Context, root: Option<&Root>, kind: Kind, selector: i64, value: Option<Real>) -> Meaning {
        let id: usize = ctx.tables.created.get();
        ctx.tables.created.set(id + 1);
        Meaning {
            id,
            poly: root.map(|r| (r.poly.clone(), r.expr.clone())),
            kind,
            selector,
            value,
            power: 1,
            form: Kind::Number,
            sign: 1,
            inner_sign: 1,
            deflated: None,
            degree: 1,
            reduced: false,
        }
    }
}

/// A coefficient of a projection factor, a polynomial in the variables
/// below the last, with its expression.
#[derive(Debug, Clone)]
struct Coefficient {
    poly: Poly,
    expr: Basic,
}

/// The coefficients of the polynomials of one level, by polynomial.
type LevelCoefficients = Vec<(Poly, Rc<Vec<Coefficient>>)>;

/// What is kept for a decomposition: the coefficients of the projection
/// factors in their last generator (`_COEFFICIENTS`), by level, the monic
/// forms of the projection factors of the levels up to a cell's
/// (`_KNOWN`), and the number of the meanings created.
#[derive(Default)]
struct Tables {
    coefficients: RefCell<HashMap<usize, LevelCoefficients>>,
    known: RefCell<HashMap<usize, Rc<BTreeSet<Basic>>>>,
    created: Cell<usize>,
}

/// The coefficients of the polynomial in its last generator, the leading
/// one first, as polynomials in the others (at least one)
/// (`_coefficients`).
fn coefficients(ctx: &Context, poly: &Poly, expr: &Basic, gens: &[Basic]) -> PolyResult<Rc<Vec<Coefficient>>> {
    if let Some(level) = ctx.tables.coefficients.borrow().get(&gens.len()) {
        if let Some((_, found)) = level.iter().find(|(p, _)| p == poly) {
            return Ok(found.clone());
        }
    }
    let f: Poly = Poly::new(expr, gens)?;
    let mut groups: BTreeMap<u32, Vec<(Monomial, Rat)>> = BTreeMap::new();
    for (monomial, c) in &f.rep()?.terms {
        let (last, below) = monomial.split_last().expect("a generator");
        groups.entry(*last).or_default().push((below.to_vec(), c.clone()));
    }
    let top: u32 = groups.keys().next_back().copied().unwrap_or(0);
    let lower: &[Basic] = &gens[..gens.len() - 1];
    let mut found: Vec<Coefficient> = Vec::new();
    for d in (0..=top).rev() {
        let c: Poly = Poly::from_dict(groups.get(&d).map_or(&[], |v| v.as_slice()), lower)?;
        let expr: Basic = c.as_expr()?;
        found.push(Coefficient { poly: c, expr });
    }
    let found: Rc<Vec<Coefficient>> = Rc::new(found);
    ctx.tables
        .coefficients
        .borrow_mut()
        .entry(gens.len())
        .or_default()
        .push((poly.clone(), found.clone()));
    Ok(found)
}

/// The degree of the polynomial in the last generator over the parent cell
/// (of at least two generators), with the coefficients, the position of
/// the one of that degree among them and its sign there: the coefficients
/// of a projection polynomial have constant signs on the cell, the sample
/// point tells them (`_degree_over`; the signs of the lower coefficients,
/// which no caller reads, are not computed).
fn degree_over(
    ctx: &Context,
    poly: &Poly,
    expr: &Basic,
    parent: &CadCell,
    gens: &[Basic],
) -> PolyResult<(i64, Rc<Vec<Coefficient>>, usize, Sign)> {
    let all: Rc<Vec<Coefficient>> = coefficients(ctx, poly, expr, gens)?;
    let lower: &[Basic] = &gens[..gens.len() - 1];
    let sample = parent.sample()?;
    for (k, c) in all.iter().enumerate() {
        let sign: Sign = sample.sign(&c.expr, lower)?;
        if sign != 0 {
            return Ok(((all.len() - k) as i64 - 1, all.clone(), k, sign));
        }
    }
    let skipped: usize = all.len();
    Ok((-1, all, skipped, 0))
}

/// The degree of the polynomial in the last generator over the parent cell
/// (`_degree`).
fn degree(ctx: &Context, poly: &Poly, expr: &Basic, parent: &CadCell, gens: &[Basic]) -> PolyResult<i64> {
    if gens.len() == 1 {
        return Poly::new(expr, gens)?.degree(0);
    }
    Ok(degree_over(ctx, poly, expr, parent, gens)?.0)
}

/// The distinct real roots of the polynomials of a level over the parent
/// cell, in increasing order (they are the sections of the stack), each as
/// a root of the polynomial of least degree which has it
/// (`_root_sequence`).
fn root_sequence(ctx: &Context, parent: &CadCell, polys: &[Poly], gens: &[Basic]) -> PolyResult<Vec<Root>> {
    let mut found: Vec<Root> = Vec::new();
    for poly in polys {
        let expr: Basic = poly.as_expr()?;
        let roots: Vec<Real> = parent.sample()?.real_roots(&expr, gens)?.unwrap_or_default();
        if roots.is_empty() {
            continue;
        }
        let degree: i64 = degree(ctx, poly, &expr, parent, gens)?;
        for (index, value) in roots.into_iter().enumerate() {
            found.push(Root {
                poly: poly.clone(),
                expr: expr.clone(),
                index,
                value,
                degree,
            });
        }
    }
    let values: Vec<Real> = found.iter().map(|r| r.value.clone()).collect();
    let mut out: Vec<Root> = Vec::new();
    for group in order_of(&values)? {
        // min returns the first of the least
        let best: usize = *group.iter().min_by_key(|i| found[**i].degree).expect("a root");
        out.push(found[best].clone());
    }
    Ok(out)
}

/// The polynomial over its leading coefficient, expanded (`_monic`).
fn monic(expr: &Basic, gens: &[Basic]) -> PolyResult<Basic> {
    let f: Poly = Poly::new(expr, gens)?;
    expand_default(&div(&f.as_expr()?, &f.LC()?)?)
}

/// The projection factors of the levels of the variables `gens`, monic,
/// kept for the decomposition (`_known_factors`).
fn known_factors(ctx: &Context, gens: &[Basic]) -> PolyResult<Rc<BTreeSet<Basic>>> {
    if let Some(found) = ctx.tables.known.borrow().get(&gens.len()) {
        return Ok(found.clone());
    }
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    for f in ctx.cad.projection[..gens.len()].iter().flatten() {
        found.insert(monic(&f.as_expr()?, gens)?);
    }
    let found: Rc<BTreeSet<Basic>> = Rc::new(found);
    ctx.tables.known.borrow_mut().insert(gens.len(), found.clone());
    Ok(found)
}

/// Whether the polynomial `c` in the variables `gens` of `cell` vanishes on
/// the whole cell: it vanishes at the sample point, and the cell is a
/// point, or `c` is zero, or each irreducible factor of `c` is a projection
/// factor (on which the decomposition is sign-invariant) and one of them
/// vanishes at the sample point (`_vanishes_on`).
fn vanishes_on(ctx: &Context, c: &Coefficient, cell: &CadCell, gens: &[Basic]) -> PolyResult<bool> {
    if cell.sample()?.sign(&c.expr, gens)? != 0 {
        return Ok(false);
    }
    if cell.dimension() == 0 || c.poly.is_zero() {
        return Ok(true);
    }
    let known: Rc<BTreeSet<Basic>> = known_factors(ctx, gens)?;
    for (f, _) in c.poly.factor_list()?.1 {
        if f.is_ground() {
            continue;
        }
        if !known.contains(&monic(&f.as_expr()?, gens)?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A polynomial `h(x**m)`: `m`, the degree of `h` and the coefficients of
/// `h`, the leading one first.
type PowerForm = (usize, usize, Vec<Coefficient>);

/// `(m, d, h)` when the polynomial is `h(x**m)` over the whole cell, `h` of
/// degree `d` (one or two) and `m >= 2`, with the coefficients of `h` from
/// degree `d` down to 0 (those of the polynomial at `d*m`, ..., `m`, 0);
/// `None` otherwise, also when a coefficient which vanishes at the sample
/// point is not known to vanish on the whole cell ([`vanishes_on`]). With
/// `wanted`, whether it is of that form `(m, d)` (a coefficient of `h` other
/// than the leading one may vanish too) (`_power_form`).
fn power_form(
    ctx: &Context,
    poly: &Poly,
    expr: &Basic,
    cell: &CadCell,
    gens: &[Basic],
    wanted: Option<(usize, usize)>,
) -> PolyResult<Option<PowerForm>> {
    let all: Rc<Vec<Coefficient>> = coefficients(ctx, poly, expr, gens)?;
    let lower: &[Basic] = &gens[..gens.len() - 1];
    let top: usize = all.len() - 1;
    let sample = cell.sample()?;
    let mut exponents: Vec<usize> = Vec::new();
    for (i, c) in all.iter().enumerate() {
        if c.poly.is_zero() {
            continue;
        }
        if sample.sign(&c.expr, lower)? != 0 {
            exponents.push(top - i);
        } else if !vanishes_on(ctx, c, cell, lower)? {
            return Ok(None);
        }
    }
    let Some(degree) = exponents.iter().max().copied() else {
        return Ok(None);
    };
    let (m, d): (usize, usize) = if let Some((m, d)) = wanted {
        if degree != m * d || exponents.iter().any(|e| e % m != 0) {
            return Ok(None);
        }
        (m, d)
    } else if degree > 2 && exponents.iter().all(|e| *e == 0 || *e == degree) {
        (degree, 1)
    } else if degree > 2 && degree % 2 == 0 && exponents.iter().all(|e| *e == 0 || *e == degree / 2 || *e == degree) {
        (degree / 2, 2)
    } else {
        return Ok(None);
    };
    Ok(Some((m, d, (0..=d).rev().map(|k| all[top - k * m].clone()).collect())))
}

/// The polynomial `h` in the last generator, from its coefficients
/// (`_deflated`), as an expression.
fn deflated_polynomial(h: &[Coefficient], gens: &[Basic]) -> PolyResult<Basic> {
    let x: &Basic = gens.last().expect("a generator");
    let d: usize = h.len() - 1;
    let mut parts: Vec<Basic> = Vec::new();
    for (k, c) in h.iter().enumerate() {
        parts.push(mul(&[c.expr.clone(), pow(x, &int((d - k) as i64))?])?);
    }
    Poly::new(&add(&parts)?, gens)?.as_expr()
}

/// Whether the root is 0 over the whole cell: it is 0 at the sample point
/// and the constant coefficient of its polynomial vanishes on the cell
/// (`_zero_root`).
fn zero_root(ctx: &Context, root: &Root, parent: &CadCell, gens: &[Basic]) -> PolyResult<bool> {
    if root.value.sign()? != 0 {
        return Ok(false);
    }
    let all: Rc<Vec<Coefficient>> = coefficients(ctx, &root.poly, &root.expr, gens)?;
    let constant: &Coefficient = all.last().expect("a coefficient");
    Ok(constant.poly.is_zero() || vanishes_on(ctx, constant, parent, &gens[..gens.len() - 1])?)
}

/// `sqrt(factor_terms(expand(b**2 - 4*a*c)))`.
fn root_of_discriminant(a: &Basic, b: &Basic, c: &Basic) -> PolyResult<Basic> {
    let discriminant: Basic = sub(&pow(b, &int(2))?, &mul(&[mul(&[int(4), a.clone()])?, c.clone()])?)?;
    let written: Basic = factor_terms(&expand_default(&discriminant)?, false, false, false, true)?;
    pow(&written, &Basic::half())
}

/// `(-b + branch*sqrt(b**2 - 4*a*c))/(2*a)`.
fn quadratic_root(a: &Basic, b: &Basic, c: &Basic, branch: i64) -> PolyResult<Basic> {
    let numerator: Basic = add(&[neg(b)?, mul(&[int(branch), root_of_discriminant(a, b, c)?])?])?;
    div(&numerator, &mul(&[int(2), a.clone()])?)
}

/// The root by radicals when its polynomial is `h(x**m)` over the cell with
/// `h` of degree one or two: `s*(sigma*u)**(1/m)` with `u` the root of `h`
/// (by the quadratic formula, or `-B/A` when the constant coefficient of
/// `h = A*u**2 + B*u + C` vanishes on the cell and `u` is not 0), `sigma`
/// the sign of `u` and `s` that of the root (`u` is `x**m`, the values are
/// compared exactly) (`_radical_root`).
fn radical_root(ctx: &Context, root: &Root, parent: &CadCell, gens: &[Basic]) -> PolyResult<Option<(Basic, Meaning)>> {
    let Some((m, d, h)) = power_form(ctx, &root.poly, &root.expr, parent, gens, None)? else {
        return Ok(None);
    };
    let lower: &[Basic] = &gens[..gens.len() - 1];
    let u_value = root.value.pow(m as i64)?;
    let sign: Sign = if root.value.sign()? < 0 { -1 } else { 1 };
    let sigma: Sign = if u_value.sign()? < 0 { -1 } else { 1 };
    let reduced: bool = d == 2 && vanishes_on(ctx, &h[2], parent, lower)?;
    let used: &[Coefficient] = if reduced { &h[..2] } else { &h };
    let deflated: Basic = deflated_polynomial(used, gens)?;
    let Some(u_roots) = parent.sample()?.real_roots(&deflated, gens)? else {
        return Ok(None);
    };
    let mut matching: Vec<usize> = Vec::new();
    for (k, u) in u_roots.iter().enumerate() {
        if u.equals(&u_value)? {
            matching.push(k);
        }
    }
    let [u] = matching.as_slice() else {
        return Ok(None);
    };
    let (value, form, branch): (Basic, Kind, i64) = if used.len() == 2 {
        (div(&neg(&used[1].expr)?, &used[0].expr)?, Kind::Linear, 0)
    } else if u_roots.len() == 1 {
        let two_a: Basic = mul(&[int(2), used[0].expr.clone()])?;
        (div(&neg(&used[1].expr)?, &two_a)?, Kind::Double, 0)
    } else {
        let lead: Sign = parent.sample()?.sign(&used[0].expr, lower)?;
        let branch: i64 = (if lead > 0 { -1 } else { 1 }) * (if *u == 0 { 1 } else { -1 });
        (
            quadratic_root(&used[0].expr, &used[1].expr, &used[2].expr, branch)?,
            Kind::Quadratic,
            branch,
        )
    };
    let inner: Basic = mul(&[int(i64::from(sigma)), value])?;
    let exponent: Basic = Basic::from_rational(rat_from_parts(Int::ONE, Int::from(m as i64)));
    let radical: Basic = mul(&[int(i64::from(sign)), pow(&inner, &exponent)?])?;
    let mut bound: Meaning = Meaning::new(ctx, Some(root), Kind::Radical, branch, None);
    bound.power = m;
    bound.form = form;
    bound.sign = sign;
    bound.inner_sign = sigma;
    bound.deflated = Some(deflated);
    bound.degree = d;
    bound.reduced = reduced;
    Ok(Some((radical, bound)))
}

/// The value of a root function of [`radical_root`] at the sample point of
/// `cell`: the real root of the polynomial of the sign `bound.sign` whose
/// `m`-th power is the root of `h` which the formula selects, when the
/// polynomial has the same form there (`_radical_value`).
fn radical_value(ctx: &Context, bound: &Meaning, cell: &CadCell, gens: &[Basic]) -> PolyResult<Option<Real>> {
    let (Some((poly, expr)), Some(deflated)) = (&bound.poly, &bound.deflated) else {
        return Ok(None);
    };
    let m: usize = bound.power;
    let Some(form) = power_form(ctx, poly, expr, cell, gens, Some((m, bound.degree)))? else {
        return Ok(None);
    };
    let lower: &[Basic] = &gens[..gens.len() - 1];
    if bound.reduced && !vanishes_on(ctx, &form.2[2], cell, lower)? {
        return Ok(None);
    }
    let sample = cell.sample()?;
    let (Some(u_roots), Some(x_roots)) = (sample.real_roots(deflated, gens)?, sample.real_roots(expr, gens)?) else {
        return Ok(None);
    };
    let u_value: &Real = match (bound.form, u_roots.len()) {
        (_, 1) => &u_roots[0],
        (Kind::Quadratic, 2) => {
            let lead: Sign = sample.sign(&form.2[0].expr, lower)?;
            if bound.selector * i64::from(lead) > 0 {
                &u_roots[1]
            } else {
                &u_roots[0]
            }
        }
        _ => return Ok(None),
    };
    let sigma: Sign = u_value.sign()?;
    if sigma != 0 && sigma != bound.inner_sign {
        return Ok(None);
    }
    for x_value in &x_roots {
        if sigma == 0 {
            if x_value.sign()? == 0 {
                return Ok(Some(x_value.clone()));
            }
        } else if x_value.sign()? == bound.sign && x_value.pow(m as i64)?.equals(u_value)? {
            return Ok(Some(x_value.clone()));
        }
    }
    Ok(None)
}

/// The root as an expression in the variables of the parent cell, and its
/// meaning. Over a cell of dimension 0 (a point: the first level, or the
/// values of the parameters at which a case is isolated) it is the number
/// itself, in radicals when they exist. Over a larger cell a root of a
/// polynomial of degree one or two is written by radicals, and one of a
/// higher degree as an `IndexedRoot`, or with the radicals of the context by
/// radicals when the polynomial is `h(x**m)` with `h` of degree one or two
/// there ([`radical_root`]); a root which is 0 on the whole cell is 0 (the
/// projection factors tell which coefficients vanish on the cell)
/// (`_root_function`).
fn root_function(ctx: &Context, root: &Root, parent: &CadCell, gens: &[Basic]) -> PolyResult<(Basic, Meaning)> {
    let x: &Basic = gens.last().expect("a generator");
    if gens.len() == 1 || parent.dimension() == 0 {
        return Ok((
            real_number(&root.value, &super::indexedroot::variable_name(x))?,
            Meaning::new(ctx, None, Kind::Number, 0, Some(root.value.clone())),
        ));
    }
    let (degree, all, skipped, lead) = degree_over(ctx, &root.poly, &root.expr, parent, gens)?;
    let cs: &[Coefficient] = &all[skipped..];
    if degree == 1 {
        return Ok((
            div(&neg(&cs[1].expr)?, &cs[0].expr)?,
            Meaning::new(ctx, Some(root), Kind::Linear, 0, None),
        ));
    }
    if degree == 2 {
        let (a, b, c) = (&cs[0].expr, &cs[1].expr, &cs[2].expr);
        let roots: Option<Vec<Real>> = parent.sample()?.real_roots(&root.expr, gens)?;
        if roots.is_some_and(|r| r.len() == 1) {
            return Ok((
                div(&neg(b)?, &mul(&[int(2), a.clone()])?)?,
                Meaning::new(ctx, Some(root), Kind::Double, 0, None),
            ));
        }
        // the smaller root has the sign of -a before its square root
        let branch: i64 = (if lead > 0 { -1 } else { 1 }) * (if root.index == 0 { 1 } else { -1 });
        return Ok((
            quadratic_root(a, b, c, branch)?,
            Meaning::new(ctx, Some(root), Kind::Quadratic, branch, None),
        ));
    }
    if zero_root(ctx, root, parent, gens)? {
        return Ok((int(0), Meaning::new(ctx, Some(root), Kind::Zero, 0, None)));
    }
    if ctx.radicals {
        if let Some(found) = radical_root(ctx, root, parent, gens)? {
            return Ok(found);
        }
    }
    Ok((
        indexed_root(&root.expr, x, root.index)?,
        Meaning::new(ctx, Some(root), Kind::Indexed, root.index as i64, None),
    ))
}

/// The value of the root function `bound` (a function of the variables
/// `gens[:-1]`) at the sample point of `cell`, as its formula gives it
/// there; `None` where the formula is not defined or not real (a
/// denominator which vanishes, a negative radicand, an index beyond the
/// roots).
///
/// The polynomial of a bound is a projection factor of its level, which is
/// delineable over every cell of the level below: over such a cell its
/// distinct real roots are continuous functions which do not meet, and its
/// degree and the sign of its leading coefficient are constant (they are
/// among the projection factors, or a constant coefficient comes first), so
/// that the formula of a bound which is defined at the sample point of a
/// cell is defined on the whole cell and is the same root there. Two such
/// functions which are equal at the sample point are equal on the cell:
/// this is how [`same_over`] compares the descriptions of different cells.
/// A number is a constant function: it is compared over a point only
/// (`_bound_value`).
fn bound_value(ctx: &Context, bound: &Meaning, cell: &CadCell, gens: &[Basic]) -> PolyResult<Option<Real>> {
    if bound.kind == Kind::Number {
        return Ok(if cell.dimension() == 0 {
            bound.value.clone()
        } else {
            None
        });
    }
    let Some((poly, expr)) = &bound.poly else {
        return Ok(None);
    };
    if bound.kind == Kind::Radical {
        return radical_value(ctx, bound, cell, gens);
    }
    if bound.kind == Kind::Zero {
        // a root, not a polynomial which vanishes identically over the cell
        let all: Rc<Vec<Coefficient>> = coefficients(ctx, poly, expr, gens)?;
        let lower: &[Basic] = &gens[..gens.len() - 1];
        let sample = cell.sample()?;
        let mut identically: bool = true;
        for c in all.iter() {
            if sample.sign(&c.expr, lower)? != 0 {
                identically = false;
                break;
            }
        }
        if identically {
            return Ok(None);
        }
        let constant: &Coefficient = all.last().expect("a coefficient");
        let vanishes: bool = constant.poly.is_zero() || vanishes_on(ctx, constant, cell, lower)?;
        return Ok(if vanishes { Some(rational(&Rat::ZERO)) } else { None });
    }
    let (degree, _, _, lead) = degree_over(ctx, poly, expr, cell, gens)?;
    let roots: Vec<Real> = cell.sample()?.real_roots(expr, gens)?.unwrap_or_default();
    if roots.is_empty() {
        return Ok(None);
    }
    Ok(match bound.kind {
        Kind::Linear if degree == 1 => Some(roots[0].clone()),
        Kind::Double if degree == 2 && roots.len() == 1 => Some(roots[0].clone()),
        Kind::Quadratic if degree == 2 => {
            let upper: bool = roots.len() > 1 && bound.selector * i64::from(lead) > 0;
            Some(roots[usize::from(upper)].clone())
        }
        Kind::Indexed => roots.get(bound.selector as usize).cloned(),
        _ => None,
    })
}

/// Consecutive cells of a stack with one description of the higher
/// coordinates: the variable between two root functions (`None` for an
/// infinite end), or equal to one (a point); the meanings of the bounds
/// serve the comparisons with other cells (`_Run`).
#[derive(Clone)]
struct Run {
    lower: Option<Basic>,
    lower_closed: bool,
    upper: Option<Basic>,
    upper_closed: bool,
    inner: Description,
    lower_bound: Option<Rc<Meaning>>,
    upper_bound: Option<Rc<Meaning>>,
}

impl PartialEq for Run {
    /// Equal when written alike (the `key` of the Python): the meanings are
    /// not compared.
    fn eq(&self, other: &Run) -> bool {
        self.lower == other.lower
            && self.lower_closed == other.lower_closed
            && self.upper == other.upper
            && self.upper_closed == other.upper_closed
            && self.inner == other.inner
    }
}

impl Run {
    fn point(&self) -> bool {
        self.lower.is_some() && self.lower == self.upper
    }
}

/// The true cells over a cell: all of the stack, none, or runs
/// (`_Description`).
#[derive(Clone, PartialEq)]
enum Description {
    All(bool),
    Runs(Vec<Run>),
}

const NOTHING: Description = Description::All(false);

fn has_head(e: &Basic, test: &dyn Fn(&Head) -> bool) -> bool {
    test(e.head()) || e.args().iter().any(|a| has_head(a, test))
}

fn has_indexed_root(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::IndexedRoot))
}

type Children = HashMap<Vec<usize>, Vec<Arc<CadCell>>>;

/// A decomposition with the truth values of its cells (`truth`: the cells
/// of the last level, `last`, and the cells of lower levels whose stacks
/// were not built because the formula has one truth value over them) and
/// the stacks over its cells (`children`, which the stacks built later for
/// comparisons join) (`_Context`). A cell is known by its index.
struct Context<'a> {
    cad: &'a Cad,
    truth: HashMap<Vec<usize>, bool>,
    last: usize,
    children: Rc<RefCell<Children>>,
    radicals: bool,
    root: Arc<CadCell>,
    values: RefCell<HashMap<(usize, Vec<usize>), Option<Real>>>,
    tables: Rc<Tables>,
}

impl<'a> Context<'a> {
    fn new(cad: &'a Cad, cells: &[CellTruth], last: usize, radicals: bool) -> PolyResult<Context<'a>> {
        let mut children: Children = HashMap::new();
        for level in 1..=cad.gens.len() {
            for cell in cad.cells_at(level)? {
                let parent: &Arc<CadCell> = cell.parent.as_ref().expect("a parent");
                children.entry(parent.index.clone()).or_default().push(cell.clone());
            }
        }
        Ok(Context {
            cad,
            truth: cells.iter().map(|(c, v)| (c.index.clone(), *v)).collect(),
            last,
            children: Rc::new(RefCell::new(children)),
            radicals,
            root: cad.cells_at(1)?[0].parent.clone().expect("the root"),
            values: RefCell::new(HashMap::new()),
            tables: Rc::new(Tables::default()),
        })
    }

    /// The same decomposition with other truth values, those of the cells
    /// of level `last`.
    fn with_truth(&self, truth: HashMap<Vec<usize>, bool>, last: usize) -> Context<'a> {
        Context {
            cad: self.cad,
            truth,
            last,
            children: self.children.clone(),
            radicals: self.radicals,
            root: self.root.clone(),
            values: RefCell::new(HashMap::new()),
            tables: self.tables.clone(),
        }
    }

    /// The cells over `cell`, built when a partial decomposition did not
    /// (`None` when they cannot be).
    fn stack(&self, cell: &Arc<CadCell>) -> PolyResult<Option<Vec<Arc<CadCell>>>> {
        if let Some(found) = self.children.borrow().get(&cell.index) {
            return Ok(Some(found.clone()));
        }
        let Some(lifting) = &self.cad.lifting else {
            return Ok(None);
        };
        if cell.level() >= self.cad.gens.len() {
            return Ok(None);
        }
        let found: Vec<Arc<CadCell>> = match lifting.stack(cell) {
            Ok(found) => found,
            Err(PolyError::Polys(PolysErrorKind::NotWellOriented, _)) => return Ok(None),
            Err(e) => return Err(e),
        };
        self.children.borrow_mut().insert(cell.index.clone(), found.clone());
        Ok(Some(found))
    }

    /// [`bound_value`] over `cell`, kept.
    fn value(&self, bound: &Meaning, cell: &CadCell) -> PolyResult<Option<Real>> {
        let key: (usize, Vec<usize>) = (bound.id, cell.index.clone());
        if let Some(found) = self.values.borrow().get(&key) {
            return Ok(found.clone());
        }
        let found: Option<Real> = bound_value(self, bound, cell, &self.cad.gens[..cell.level() + 1])?;
        self.values.borrow_mut().insert(key, found.clone());
        Ok(found)
    }
}

/// The description of the cells over `cell`, a cell of the stack over
/// `parent`, which `description` (of that stack) gives: the inner
/// description of the run which contains it, `nothing` when none does;
/// `None` when a bound has no value over `parent` (`_inner_at`).
fn inner_at<'d>(
    ctx: &Context,
    description: &'d Description,
    cell: &CadCell,
    parent: &CadCell,
    nothing: &'d Description,
) -> PolyResult<Option<&'d Description>> {
    let Description::Runs(runs) = description else {
        return Ok(Some(description));
    };
    let here: &Real = cell.point.last().expect("a coordinate");
    for run in runs {
        if run.lower.is_some() {
            let Some(bound) = &run.lower_bound else {
                return Ok(None);
            };
            let Some(low) = ctx.value(bound, parent)? else {
                return Ok(None);
            };
            let order: Sign = compare_real(here, &low)?;
            if order < 0 || (order == 0 && !run.lower_closed) {
                continue;
            }
        }
        if run.upper.is_some() {
            let Some(bound) = &run.upper_bound else {
                return Ok(None);
            };
            let Some(high) = ctx.value(bound, parent)? else {
                return Ok(None);
            };
            let order: Sign = compare_real(here, &high)?;
            if order > 0 || (order == 0 && !run.upper_closed) {
                continue;
            }
        }
        return Ok(Some(&run.inner));
    }
    Ok(Some(nothing))
}

/// Whether two descriptions of the stack over `cell` describe the same set
/// there, their bounds evaluated as functions over the cell
/// ([`bound_value`]): the cells of the stack (and of the stacks above them,
/// up to the last level) are each in the same run of both descriptions, or
/// in none, and their bounds are equal at the sample points, hence on the
/// cells. A description written for another cell which is the same over
/// `cell` as its own is valid there.
///
/// The value of every bound over `cell` must be a section of the stack: the
/// runs are then unions of cells of the stack, whose sample points decide. A
/// number written over another point of the parameters, or the root 0 of a
/// polynomial which vanishes identically over `cell`, may fall inside a
/// sector, whose sample point alone tells nothing (`x = 1` and `0 < x < 2`
/// agree at the sample point 1) (`_same_over`).
fn same_over(ctx: &Context, first: &Description, second: &Description, cell: &Arc<CadCell>) -> PolyResult<bool> {
    crate::timeout::check()?;
    if let (Description::All(one), Description::All(other)) = (first, second) {
        return Ok(one == other);
    }
    if first == second {
        return Ok(true);
    }
    let Some(stack) = ctx.stack(cell)? else {
        return Ok(false);
    };
    let sections: Vec<&Real> = stack
        .iter()
        .filter(|child| child.is_section())
        .map(|child| child.point.last().expect("a coordinate"))
        .collect();
    for description in [first, second] {
        let Description::Runs(runs) = description else {
            continue;
        };
        for run in runs {
            for (written, bound) in [(&run.lower, &run.lower_bound), (&run.upper, &run.upper_bound)] {
                if written.is_none() {
                    continue;
                }
                let Some(bound) = bound else {
                    return Ok(false);
                };
                let Some(value) = ctx.value(bound, cell)? else {
                    return Ok(false);
                };
                let mut is_section: bool = false;
                for section in &sections {
                    if compare_real(&value, section)? == 0 {
                        is_section = true;
                        break;
                    }
                }
                if !is_section {
                    return Ok(false);
                }
            }
        }
    }
    let nothing: Description = NOTHING;
    for child in &stack {
        let (Some(one), Some(other)) = (
            inner_at(ctx, first, child, cell, &nothing)?,
            inner_at(ctx, second, child, cell, &nothing)?,
        ) else {
            return Ok(false);
        };
        if child.level() >= ctx.last {
            match (one, other) {
                (Description::All(one), Description::All(other)) if one == other => {}
                _ => return Ok(false),
            }
        } else if !same_over(ctx, one, other, child)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The description at `x = value`, a point of the closure of the cell it
/// was made on: the bounds are continuous functions there when they are
/// written explicitly and stay finite, a run whose bounds meet is a point
/// when both are closed and empty otherwise. `None` when this is not
/// decided. The index of an `IndexedRoot` is that of the root on the cell,
/// not at its boundary, where roots may meet: such a bound is specialized on
/// its `own` cell only. The meanings of the bounds are kept: they do not
/// depend on how the bounds are written (`_specialized`).
fn specialized(description: &Description, x: &Basic, value: &Basic, own: bool) -> PolyResult<Option<Description>> {
    let runs_in: &[Run] = match description {
        Description::All(b) => return Ok(Some(Description::All(*b))),
        Description::Runs(r) => r,
    };
    let mut runs: Vec<Run> = Vec::new();
    for run in runs_in {
        let mut ends: Vec<Option<Basic>> = Vec::new();
        for end in [&run.lower, &run.upper] {
            let Some(end) = end else {
                ends.push(None);
                continue;
            };
            if !own && has_indexed_root(end) && end.has(x) {
                return Ok(None);
            }
            let moved: Basic = subs(end, x, value)?;
            let bad = |h: &Head| {
                matches!(
                    h,
                    Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
                )
            };
            if has_head(&moved, &bad) || is_false(&moved, Predicate::extended_real) {
                return Ok(None);
            }
            ends.push(Some(moved));
        }
        let (lower, mut upper) = (ends[0].clone(), ends[1].clone());
        let mut upper_bound: Option<Rc<Meaning>> = run.upper_bound.clone();
        let Some(inner) = specialized(&run.inner, x, value, own)? else {
            return Ok(None);
        };
        if let (Some(l), Some(u)) = (&lower, &upper) {
            if l != u {
                let gap: Basic = sub(u, l)?;
                if gap.free_symbols().is_empty() {
                    let met: Option<bool> =
                        attempt_within(Some(PROOF_SECONDS), || Ok(is(&gap, Predicate::zero)))?.flatten();
                    match met {
                        None => return Ok(None),
                        Some(true) => {
                            upper = lower.clone();
                            upper_bound = run.lower_bound.clone();
                        }
                        Some(false) => {}
                    }
                }
            }
        }
        if lower.is_some() && lower == upper && !(run.lower_closed && run.upper_closed) {
            continue;
        }
        if inner == NOTHING {
            continue;
        }
        let moved_run = Run {
            lower,
            lower_closed: run.lower_closed,
            upper,
            upper_closed: run.upper_closed,
            inner,
            lower_bound: run.lower_bound.clone(),
            upper_bound,
        };
        // two branches which meet at the boundary give one point
        if moved_run.point() && runs.contains(&moved_run) {
            continue;
        }
        runs.push(moved_run);
    }
    Ok(Some(if runs.is_empty() {
        NOTHING
    } else {
        Description::Runs(runs)
    }))
}

/// The description of the true cells over `parent` (the cells of `level`
/// and above) (`_stack`).
fn stack(ctx: &Context, parent: &Arc<CadCell>, level: usize) -> PolyResult<Description> {
    let gens: &[Basic] = &ctx.cad.gens[..level];
    let x: &Basic = &gens[level - 1];
    let cells: Vec<Arc<CadCell>> = ctx.children.borrow().get(&parent.index).cloned().unwrap_or_default();
    let mut descriptions: Vec<Description> = Vec::new();
    for cell in &cells {
        match ctx.truth.get(&cell.index) {
            // a cell of the last level, or one which a partial decomposition
            // did not lift: the formula has one truth value over it
            Some(v) => descriptions.push(Description::All(*v)),
            None => descriptions.push(stack(ctx, cell, level + 1)?),
        }
    }
    if descriptions.iter().all(|d| *d == NOTHING) {
        return Ok(NOTHING);
    }
    let roots: Vec<Root> = root_sequence(ctx, parent, &ctx.cad.projection[level - 1], gens)?;
    let mut functions: HashMap<usize, (Basic, Rc<Meaning>)> = HashMap::new();
    // the section at `position` of the stack (the odd positions, from 0)
    let mut bound = |position: usize| -> PolyResult<(Basic, Rc<Meaning>)> {
        if let Some(f) = functions.get(&position) {
            return Ok(f.clone());
        }
        let (value, meaning) = root_function(ctx, &roots[(position - 1) / 2], parent, gens)?;
        let found: (Basic, Rc<Meaning>) = (value, Rc::new(meaning));
        functions.insert(position, found.clone());
        Ok(found)
    };
    // a section whose description is that of a neighbour, its bounds taken
    // over the section, joins it: the closed disc is one run, not an open
    // one and two points
    for i in 0..cells.len() {
        if !cells[i].is_section() || descriptions[i] == NOTHING {
            continue;
        }
        for j in [i.wrapping_sub(1), i + 1] {
            if j < cells.len()
                && descriptions[j] != NOTHING
                && descriptions[j] != descriptions[i]
                && same_over(ctx, &descriptions[j], &descriptions[i], &cells[i])?
            {
                descriptions[i] = descriptions[j].clone();
                break;
            }
        }
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut i: usize = 0;
    while i < cells.len() {
        if descriptions[i] == NOTHING {
            i += 1;
            continue;
        }
        let mut j: usize = i;
        while j + 1 < cells.len() && descriptions[j + 1] == descriptions[i] {
            j += 1;
        }
        let mut inner: Description = descriptions[i].clone();
        if i == j && cells[i].is_section() {
            let (value, meaning) = bound(i)?;
            // at a number, the higher bounds are written there
            if is_number(&value) && !has_indexed_root(&value) {
                if let Some(at_value) = specialized(&inner, x, &value, true)? {
                    inner = at_value;
                }
            }
            runs.push(Run {
                lower: Some(value.clone()),
                lower_closed: true,
                upper: Some(value),
                upper_closed: true,
                inner,
                lower_bound: Some(meaning.clone()),
                upper_bound: Some(meaning),
            });
        } else {
            let lower: Option<(Basic, Rc<Meaning>)> = if cells[i].is_section() {
                Some(bound(i)?)
            } else if i > 0 {
                Some(bound(i - 1)?)
            } else {
                None
            };
            let upper: Option<(Basic, Rc<Meaning>)> = if cells[j].is_section() {
                Some(bound(j)?)
            } else if j + 1 < cells.len() {
                Some(bound(j + 1)?)
            } else {
                None
            };
            let (lower, lower_bound) = lower.unzip();
            let (upper, upper_bound) = upper.unzip();
            runs.push(Run {
                lower,
                lower_closed: cells[i].is_section(),
                upper,
                upper_closed: cells[j].is_section(),
                inner,
                lower_bound,
                upper_bound,
            });
        }
        i = j + 1;
    }
    if runs.len() == 1 && runs[0].lower.is_none() && runs[0].upper.is_none() && runs[0].inner == Description::All(true)
    {
        return Ok(Description::All(true));
    }
    Ok(Description::Runs(runs))
}

/// `_formula`.
fn formula_of(description: &Description, gens: &[Basic], level: usize) -> PolyResult<Basic> {
    let runs: &[Run] = match description {
        Description::All(b) => return Ok(if *b { true_() } else { false_() }),
        Description::Runs(r) => r,
    };
    let x: &Basic = &gens[level - 1];
    let mut parts: Vec<Basic> = Vec::new();
    for run in runs {
        let mut conditions: Vec<Basic> = Vec::new();
        if run.point() {
            conditions.push(eq(x, run.lower.as_ref().expect("a bound"))?);
        } else {
            if let Some(l) = &run.lower {
                conditions.push(if run.lower_closed { ge(x, l)? } else { gt(x, l)? });
            }
            if let Some(u) = &run.upper {
                conditions.push(if run.upper_closed { le(x, u)? } else { lt(x, u)? });
            }
        }
        conditions.push(formula_of(&run.inner, gens, level + 1)?);
        parts.push(and_(&conditions));
    }
    Ok(or_(&parts))
}

/// The description of the true cells of the space of the first `last`
/// variables of a decomposition (`_described`).
fn described(cad: &Cad, last: usize, cells: &[CellTruth], radicals: bool) -> PolyResult<Description> {
    let ctx: Context = Context::new(cad, cells, last, radicals)?;
    let root: Arc<CadCell> = ctx.root.clone();
    stack(&ctx, &root, 1)
}

/// The cylindrical formula of the true cells of the space of the free
/// variables of a decomposition (for `quantifier_elimination`, when the
/// signs of the projection factors do not describe them)
/// (`described_by_root_functions`).
pub fn described_by_root_functions(cad: &Cad, free: &[Basic], cells: &[CellTruth]) -> PolyResult<Basic> {
    formula_of(&described(cad, free.len(), cells, false)?, free, 1)
}

fn check_symbols(symbols: &[Basic]) -> PolyResult<()> {
    for g in symbols {
        if !g.is_symbol() {
            return Err(PolyError::Type(format!("expected a symbol, got {}", g)));
        }
    }
    Ok(())
}

fn description_of(
    formula: &Basic,
    gens: &[Basic],
    prefix: &[(Quantifier, Basic)],
    method: Option<Method>,
    partial: bool,
    radicals: bool,
) -> PolyResult<(Vec<Basic>, Description)> {
    check_symbols(gens)?;
    // a cell over which the formula has one truth value is not lifted: the
    // description of the stack over it is that truth value
    let (cad, free, _, cells) = truth_values(formula, Some(gens), prefix, method, partial, Prune::Both)?;
    if free.is_empty() {
        let shown: Vec<String> = gens.iter().map(|g| g.to_string()).collect();
        return Err(value_error(format!(
            "the formula has no free variable among [{}]",
            shown.join(", ")
        )));
    }
    let d: Description = described(&cad, free.len(), &cells, radicals)?;
    Ok((free, d))
}

/// A cylindrical description of the set of the real points `gens` at which
/// the formula (with its quantifiers, over other variables) holds: a
/// disjunction of conjunctions which bound the first variable by numbers,
/// the second by root functions of the first, and so on; `true` for the
/// whole space and `false` for the empty set (`cylindrical_formula`).
pub fn cylindrical_formula(
    formula: &Basic,
    gens: &[Basic],
    prefix: &[(Quantifier, Basic)],
    method: Option<Method>,
    partial: bool,
) -> PolyResult<Basic> {
    cylindrical_formula_with(formula, gens, prefix, method, partial, false)
}

/// [`cylindrical_formula`] with the option `radicals` (root functions of
/// degree above two by radicals where [`cylindrical_cases_with`] explains,
/// `IndexedRoot` otherwise).
pub fn cylindrical_formula_with(
    formula: &Basic,
    gens: &[Basic],
    prefix: &[(Quantifier, Basic)],
    method: Option<Method>,
    partial: bool,
    radicals: bool,
) -> PolyResult<Basic> {
    let (free, d) = description_of(formula, gens, prefix, method, partial, radicals)?;
    formula_of(&d, &free, 1)
}

/// `_all_points`.
fn all_points(description: &Description) -> bool {
    match description {
        Description::All(b) => *b,
        Description::Runs(runs) => runs
            .iter()
            .all(|r| r.point() && r.lower.as_ref().is_some_and(is_number) && all_points(&r.inner)),
    }
}

/// The points of a description whose runs are all points: a coordinate is a
/// function of the ones before, whose values are put in it. A description
/// `True` before the last variable leaves the variables after it free: they
/// stand for themselves (`x = 0` then `True` of `(x, y)` is `(0, y)`, not the
/// point `(0,)`) (`_points`).
fn points(description: &Description, gens: &[Basic]) -> PolyResult<Vec<Vec<Basic>>> {
    let runs: &[Run] = match description {
        Description::All(_) => return Ok(vec![gens.to_vec()]),
        Description::Runs(r) => r,
    };
    let mut found: Vec<Vec<Basic>> = Vec::new();
    for run in runs {
        let value: Basic = run.lower.clone().expect("a point");
        for tail in points(&run.inner, &gens[1..])? {
            let mut point: Vec<Basic> = vec![value.clone()];
            for coordinate in tail {
                point.push(subs(&coordinate, &gens[0], &value)?);
            }
            found.push(point);
        }
    }
    Ok(found)
}

/// The isolated points with numbers for coordinates, and the rest
/// (`_isolated`).
fn isolated(description: &Description, gens: &[Basic]) -> PolyResult<(Vec<Vec<Basic>>, Description)> {
    let runs: &[Run] = match description {
        Description::All(b) => {
            return Ok((if *b { vec![Vec::new()] } else { Vec::new() }, Description::All(false)));
        }
        Description::Runs(r) => r,
    };
    let mut found: Vec<Vec<Basic>> = Vec::new();
    let mut rest: Vec<Run> = Vec::new();
    for run in runs {
        if run.point() && run.lower.as_ref().is_some_and(is_number) && run.inner != Description::All(true) {
            let value: Basic = run.lower.clone().expect("a point");
            if let Some(inner) = specialized(&run.inner, &gens[0], &value, true)? {
                if all_points(&inner) {
                    for tail in points(&inner, &gens[1..])? {
                        let mut point: Vec<Basic> = vec![value.clone()];
                        point.extend(tail);
                        found.push(point);
                    }
                    continue;
                }
            }
        }
        rest.push(run.clone());
    }
    Ok((
        found,
        if rest.is_empty() {
            Description::All(false)
        } else {
            Description::Runs(rest)
        },
    ))
}

fn space(n: usize) -> PolyResult<Basic> {
    product_set(&vec![reals(); n])
}

fn tuple(items: &[Basic]) -> Basic {
    Basic::new(Head::Tuple, items.to_vec())
}

/// The set of the real points at which the formula holds
/// (`cylindrical_set`).
pub fn cylindrical_set(formula: &Basic, gens: &[Basic], method: Option<Method>, partial: bool) -> PolyResult<Basic> {
    cylindrical_set_quantified(formula, gens, method, partial, &[])
}

/// [`cylindrical_set`] with quantifiers over the other variables of the
/// formula, as in [`cylindrical_formula`].
pub fn cylindrical_set_quantified(
    formula: &Basic,
    gens: &[Basic],
    method: Option<Method>,
    partial: bool,
    quantifiers: &[(Quantifier, Basic)],
) -> PolyResult<Basic> {
    cylindrical_set_with(formula, gens, method, partial, quantifiers, false)
}

/// [`cylindrical_set_quantified`] with the option `radicals`.
pub fn cylindrical_set_with(
    formula: &Basic,
    gens: &[Basic],
    method: Option<Method>,
    partial: bool,
    quantifiers: &[(Quantifier, Basic)],
    radicals: bool,
) -> PolyResult<Basic> {
    let (free, d) = description_of(formula, gens, quantifiers, method, partial, radicals)?;
    let whole: Basic = space(free.len())?;
    if d == Description::All(true) {
        return Ok(whole);
    }
    let (found, rest) = isolated(&d, &free)?;
    let finite: Basic = if found.is_empty() {
        empty_set()
    } else {
        point_set(&found.iter().map(|p| tuple(p)).collect::<Vec<_>>())?
    };
    if rest == Description::All(false) {
        return Ok(finite);
    }
    let region: Basic = condition_set(&tuple(&free), &formula_of(&rest, &free, 1)?, &whole)?;
    if found.is_empty() {
        Ok(region)
    } else {
        union(&[finite, region])
    }
}

fn every_run_is_a_point(description: &Description) -> bool {
    match description {
        Description::All(b) => *b,
        Description::Runs(runs) => runs.iter().all(|r| r.point() && every_run_is_a_point(&r.inner)),
    }
}

/// The set of the points of a description (`_as_set`).
fn as_set(description: &Description, gens: &[Basic]) -> PolyResult<Basic> {
    let whole: Basic = if gens.len() == 1 { reals() } else { space(gens.len())? };
    let runs: &[Run] = match description {
        Description::All(b) => return Ok(if *b { whole } else { empty_set() }),
        Description::Runs(r) => r,
    };
    if every_run_is_a_point(description) {
        let found: Vec<Vec<Basic>> = points(description, gens)?;
        if gens.len() == 1 {
            return Ok(finite_set(&found.iter().map(|p| p[0].clone()).collect::<Vec<_>>()));
        }
        return point_set(&found.iter().map(|p| tuple(p)).collect::<Vec<_>>());
    }
    if gens.len() == 1 {
        let mut pieces: Vec<Basic> = Vec::new();
        for run in runs {
            if run.point() {
                pieces.push(finite_set(&[run.lower.clone().expect("a point")]));
            } else {
                pieces.push(interval(
                    &run.lower.clone().unwrap_or_else(Basic::negative_oo),
                    &run.upper.clone().unwrap_or_else(Basic::oo),
                    !run.lower_closed,
                    !run.upper_closed,
                )?);
            }
        }
        return union(&pieces);
    }
    condition_set(&tuple(gens), &formula_of(description, gens, 1)?, &whole)
}
/// A cell of the space of the parameters with the description of the
/// solutions over it.
type ParameterCell = (Arc<CadCell>, Description);

/// The cells of the space of the first `k` variables (the parameters), in
/// lexicographic order, with the descriptions of the solutions over them; a
/// cell over which the formula has one truth value is lifted to that level
/// when its stacks can be built, and stands for the cells over it otherwise
/// (`_parameter_cells`).
fn parameter_cells(ctx: &Context, k: usize) -> PolyResult<Vec<ParameterCell>> {
    fn walk(
        ctx: &Context,
        k: usize,
        cell: &Arc<CadCell>,
        value: Option<bool>,
        found: &mut Vec<ParameterCell>,
    ) -> PolyResult<()> {
        let value: Option<bool> = value.or_else(|| ctx.truth.get(&cell.index).copied());
        if cell.level() == k {
            let description: Description = match value {
                None => stack(ctx, cell, k + 1)?,
                Some(v) => Description::All(v),
            };
            found.push((cell.clone(), description));
            return Ok(());
        }
        let Some(stack) = ctx.stack(cell)? else {
            let Some(v) = value else {
                return Err(value_error("a stack of the decomposition is missing".to_string()));
            };
            found.push((cell.clone(), Description::All(v)));
            return Ok(());
        };
        for child in &stack {
            walk(ctx, k, child, value, found)?;
        }
        Ok(())
    }
    let mut found: Vec<ParameterCell> = Vec::new();
    walk(ctx, k, &ctx.root, None, &mut found)?;
    Ok(found)
}

/// Cells of the space of the parameters with one description of the
/// solutions: the one of `home`, valid on the others (`_Group`).
struct Group {
    home: Arc<CadCell>,
    description: Description,
    members: Vec<Arc<CadCell>>,
}

/// The rounds of the grouping of the cells ([`groups`]) (`_ROUNDS`).
const ROUNDS: usize = 4;

/// The cells with solutions grouped by their descriptions: first those
/// written alike, then a cell of a lower dimension joins a group of a higher
/// dimension (or a larger one) whose description is the same over it
/// ([`same_over`]): the solutions `(-b +- sqrt(b**2 - 4*a*c))/(2*a)` of
/// `a*x**2 + b*x + c = 0` are those of `b = 0` too, and of `b = c = 0`, while
/// at `a = 0` the formula is not defined and the case stays (`_groups`).
fn groups(ctx: &Context, cells: &[ParameterCell], k: usize) -> PolyResult<Vec<Group>> {
    let mut groups: Vec<Group> = Vec::new();
    for (cell, description) in cells {
        if *description == NOTHING {
            continue;
        }
        match groups.iter_mut().find(|g| g.description == *description) {
            None => groups.push(Group {
                home: cell.clone(),
                description: description.clone(),
                members: vec![cell.clone()],
            }),
            Some(group) => {
                group.members.push(cell.clone());
                if cell.dimension() > group.home.dimension() {
                    group.home = cell.clone();
                }
            }
        }
    }
    let own: HashMap<&[usize], &Description> = cells.iter().map(|(c, d)| (c.index.as_slice(), d)).collect();
    // the groups of the highest dimensions first, the largest of them first:
    // a cell joins the first one whose description is valid on it; the
    // order changes as the groups grow, and the rounds go on while cells move
    for _ in 0..ROUNDS {
        groups.sort_by_key(|g| std::cmp::Reverse((g.home.dimension(), g.members.len())));
        let mut moved: bool = false;
        for position in 0..groups.len() {
            for cell in groups[position].members.clone() {
                if cell.level() != k {
                    continue;
                }
                for other in 0..position {
                    if !groups[other].members.is_empty()
                        && same_over(ctx, &groups[other].description, own[cell.index.as_slice()], &cell)?
                    {
                        groups[position].members.retain(|c| c.index != cell.index);
                        groups[other].members.push(cell.clone());
                        moved = true;
                        break;
                    }
                }
            }
        }
        groups.retain(|g| !g.members.is_empty());
        for group in &mut groups {
            if !group.members.iter().any(|c| c.index == group.home.index) {
                // (max gives the first of the greatest)
                let mut home: &Arc<CadCell> = &group.members[0];
                for c in &group.members {
                    if c.dimension() > home.dimension() {
                        home = c;
                    }
                }
                group.home = home.clone();
                group.description = own[group.home.index.as_slice()].clone();
            }
        }
        if !moved {
            break;
        }
    }
    Ok(groups)
}

/// The parameters which are constant on the cell (its sections whose root
/// functions are numbers), with their values (`_constant_values`).
fn constant_values(ctx: &Context, cell: &Arc<CadCell>, names: &[Basic]) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    let mut current: Arc<CadCell> = cell.clone();
    while let Some(parent) = current.parent.clone() {
        if current.is_section() {
            let level: usize = current.level();
            let gens: &[Basic] = &ctx.cad.gens[..level];
            let here: &Real = current.point.last().expect("a coordinate");
            for root in root_sequence(ctx, &parent, &ctx.cad.projection[level - 1], gens)? {
                if compare_real(&root.value, here)? == 0 {
                    let value: Basic = root_function(ctx, &root, &parent, gens)?.0;
                    if value.free_symbols().is_empty() {
                        values.push((names[level - 1].clone(), value));
                    }
                    break;
                }
            }
        }
        current = parent;
    }
    Ok(values)
}

/// `_atoms`.
fn atoms(formula: &Basic) -> Vec<Basic> {
    match formula.head() {
        Head::And | Head::Or | Head::Not => formula.args().iter().flat_map(atoms).collect(),
        _ if *formula == true_() || *formula == false_() => Vec::new(),
        _ => vec![formula.clone()],
    }
}

/// How complicated a condition is: its relations, then the root functions
/// in them (`_cost`).
fn cost(formula: &Basic) -> (usize, usize) {
    let found: Vec<Basic> = atoms(formula);
    (found.len(), found.iter().filter(|a| has_indexed_root(a)).count())
}

/// The relations of a polynomial of degree one in one symbol solved for it:
/// `a + 1 > 0` is `a > -1` (`_solved`).
fn solved(formula: &Basic) -> PolyResult<Basic> {
    let op: RelOp = match formula.head() {
        Head::And => {
            return Ok(and_(
                &formula.args().iter().map(solved).collect::<PolyResult<Vec<_>>>()?,
            ))
        }
        Head::Or => {
            return Ok(or_(&formula
                .args()
                .iter()
                .map(solved)
                .collect::<PolyResult<Vec<_>>>()?))
        }
        Head::Relational(op) => *op,
        _ => return Ok(formula.clone()),
    };
    let (lhs, rhs) = (&formula.args()[0], &formula.args()[1]);
    let symbols: BTreeSet<Basic> = lhs.free_symbols();
    let (Some(s), true, true) = (symbols.first(), symbols.len() == 1, *rhs == int(0)) else {
        return Ok(formula.clone());
    };
    let poly: Poly = Poly::new(lhs, std::slice::from_ref(s))?;
    if poly.degree(0)? != 1 {
        return Ok(formula.clone());
    }
    let cs: Vec<Basic> = poly.all_coeffs()?;
    let Some(slope) = cs[0].as_rational() else {
        return Ok(formula.clone());
    };
    let value: Basic = div(&neg(&cs[1])?, &cs[0])?;
    // (an inequality is reversed by a negative slope)
    let op: RelOp = if rat_is_negative(slope) { op.reversed() } else { op };
    match op {
        RelOp::Eq => eq(s, &value),
        RelOp::Ne => ne(s, &value),
        RelOp::Lt => lt(s, &value),
        RelOp::Le => le(s, &value),
        RelOp::Gt => gt(s, &value),
        RelOp::Ge => ge(s, &value),
    }
}

/// The condition on the parameters of a case, true on the cells `members`
/// and false on the others: the cylindrical description of the cells (the
/// parameters bounded one after the other by root functions), or the sign
/// conditions on the projection factors of the parameters which hold there
/// (prime implicants, a minimum cover, [`sign_formula`]), whichever has
/// fewer relations, then fewer root functions; the cylindrical one, solved
/// for the parameters, when they tie (`a < -3*2**(1/3)/2` rather than
/// `4*a**3 + 27 < 0`) (`_condition`).
fn condition(
    ctx: &Context,
    members: &HashSet<Vec<usize>>,
    cells: &[ParameterCell],
    names: &[Basic],
) -> PolyResult<Basic> {
    let k: usize = names.len();
    let truth: Vec<CellTruth> = cells
        .iter()
        .map(|(c, _)| (c.clone(), members.contains(&c.index)))
        .collect();
    let region: Context = ctx.with_truth(truth.iter().map(|(c, v)| (c.index.clone(), *v)).collect(), k);
    let cylindrical: Basic = formula_of(&stack(&region, &region.root, 1)?, names, 1)?;
    if cells.iter().all(|(c, _)| c.level() == k) {
        if let Some(signs) = sign_formula(ctx.cad, &truth, k)? {
            let signs: Basic = solved(&signs)?;
            if cost(&signs) < cost(&cylindrical) {
                return Ok(signs);
            }
        }
    }
    Ok(cylindrical)
}

/// The (partial) decomposition of the space of the parameters and the
/// unknowns, the parameters first, with the truth values of its cells
/// (`_decomposed`).
fn decomposed(
    formula: &Basic,
    parameters: &[Basic],
    unknowns: &[Basic],
    method: Option<Method>,
    partial: bool,
    quantifiers: &[(Quantifier, Basic)],
) -> PolyResult<(Cad, Vec<CellTruth>)> {
    check_symbols(parameters)?;
    check_symbols(unknowns)?;
    if unknowns.is_empty() {
        return Err(value_error("no unknown".to_string()));
    }
    let mut gens: Vec<Basic> = parameters.to_vec();
    gens.extend(unknowns.iter().cloned());
    let (cad, free, _, cells) = truth_values(formula, Some(&gens), quantifiers, method, partial, Prune::Both)?;
    if free != gens {
        return Err(value_error(
            "the parameters and the unknowns are the symbols of the formula".to_string(),
        ));
    }
    Ok((cad, cells))
}

/// The real solutions in the unknowns of a formula in polynomial relations
/// for every real value of its parameters: [`cylindrical_cases_with`]
/// without quantifiers or radicals.
pub fn cylindrical_cases(
    formula: &Basic,
    parameters: &[Basic],
    unknowns: &[Basic],
    method: Option<Method>,
    partial: bool,
) -> PolyResult<Vec<(Basic, Basic)>> {
    cylindrical_cases_with(formula, parameters, unknowns, method, partial, &[], false)
}

/// [`cylindrical_cases`] with quantifiers over other variables of the
/// formula (`cylindrical_cases(..., quantifiers=...)`).
pub fn cylindrical_cases_quantified(
    formula: &Basic,
    parameters: &[Basic],
    unknowns: &[Basic],
    method: Option<Method>,
    partial: bool,
    quantifiers: &[(Quantifier, Basic)],
) -> PolyResult<Vec<(Basic, Basic)>> {
    cylindrical_cases_with(formula, parameters, unknowns, method, partial, quantifiers, false)
}

/// The real solutions in the unknowns of a formula in polynomial relations,
/// for every real value of its parameters: pairs of a condition on the
/// parameters and of the set of the solutions under it, in terms of the
/// parameters. The conditions exclude each other; the values of the
/// parameters for which there is no solution are in no pair
/// (`cylindrical_cases`).
///
/// The cases are those of the cells of a cylindrical decomposition of the
/// space of the parameters (the parameters first), grouped: the cells whose
/// solutions are written alike, and a cell of lower dimension on which the
/// solutions of a group are valid (their formulas defined and equal to its
/// own solutions, [`same_over`]) with that group. The values of the
/// parameters at which the formulas of a group are not defined are cases of
/// their own (`a = 0` for `a*x**2 + x + 1`). The condition of a case is the
/// shorter of the cylindrical description of its cells and of a formula in
/// the signs of the projection factors of the parameters ([`condition`]).
/// Where all the parameters are numbers (an isolated case) the solutions are
/// numbers, in radicals when their minimal polynomials allow. Elsewhere a
/// root of a polynomial of degree one or two in the unknown is written by
/// radicals, one of a higher degree as an `IndexedRoot` (Mathematica's
/// `Root`), or with `radicals` by radicals when the polynomial is `h(x**m)`
/// over the cell with `h` of degree one or two (Cardano's formulas are not
/// used); a root which is 0 on a whole cell is 0.
pub fn cylindrical_cases_with(
    formula: &Basic,
    parameters: &[Basic],
    unknowns: &[Basic],
    method: Option<Method>,
    partial: bool,
    quantifiers: &[(Quantifier, Basic)],
    radicals: bool,
) -> PolyResult<Vec<(Basic, Basic)>> {
    let (cad, truth) = decomposed(formula, parameters, unknowns, method, partial, quantifiers)?;
    let k: usize = parameters.len();
    let ctx: Context = Context::new(&cad, &truth, k + unknowns.len(), radicals)?;
    if k == 0 {
        let found: Basic = as_set(&stack(&ctx, &ctx.root, 1)?, unknowns)?;
        return Ok(if matches!(found.head(), Head::EmptySet) {
            Vec::new()
        } else {
            vec![(true_(), found)]
        });
    }
    let cells: Vec<ParameterCell> = parameter_cells(&ctx, k)?;
    // the sets of the groups, the constant parameters of all their cells put in;
    // the groups with one set of solutions are one group
    let mut joined: Vec<(HashSet<Vec<usize>>, Basic)> = Vec::new();
    for group in groups(&ctx, &cells, k)? {
        let mut shared: Option<Vec<(Basic, Basic)>> = None;
        for cell in &group.members {
            let values: Vec<(Basic, Basic)> = constant_values(&ctx, cell, parameters)?;
            shared = Some(match shared {
                None => values,
                Some(mut shared) => {
                    shared.retain(|entry| values.contains(entry));
                    shared
                }
            });
        }
        let mut description: Option<Description> = Some(group.description.clone());
        for (name, value) in shared.unwrap_or_default() {
            if let Some(d) = description {
                description = specialized(&d, &name, &value, true)?;
            }
        }
        let found: Basic = as_set(description.as_ref().unwrap_or(&group.description), unknowns)?;
        let members = group.members.iter().map(|c| c.index.clone());
        match joined.iter_mut().find(|(_, same)| *same == found) {
            Some((known, _)) => known.extend(members),
            None => joined.push((members.collect(), found)),
        }
    }
    joined.sort_by_key(|(members, _)| cells.iter().position(|(c, _)| members.contains(&c.index)));
    joined
        .into_iter()
        .map(|(members, found)| Ok((condition(&ctx, &members, &cells, parameters)?, found)))
        .collect()
}

/// The number of points which a description of the stack of `level` gives,
/// `None` when they are infinitely many (`_count_points`).
fn count_points(description: &Description, level: usize, last: usize) -> Option<usize> {
    let runs: &[Run] = match description {
        Description::All(false) => return Some(0),
        Description::All(true) => return if level > last { Some(1) } else { None },
        Description::Runs(runs) => runs,
    };
    let mut total: usize = 0;
    for run in runs {
        if !run.point() {
            return None;
        }
        total += count_points(&run.inner, level + 1, last)?;
    }
    Some(total)
}

/// The number of distinct real solutions in the unknowns of a formula in
/// polynomial relations for every real value of its parameters: pairs of a
/// condition on the parameters and of the count (`None` for infinitely
/// many), in increasing order of the counts (`None` last). The conditions
/// exclude each other and cover the space of the parameters: the count 0 is
/// a case too. They are written as in [`cylindrical_cases`]
/// (`cylindrical_counts`).
pub fn cylindrical_counts(
    formula: &Basic,
    parameters: &[Basic],
    unknowns: &[Basic],
    method: Option<Method>,
    partial: bool,
    quantifiers: &[(Quantifier, Basic)],
) -> PolyResult<Vec<(Basic, Option<usize>)>> {
    let (cad, truth) = decomposed(formula, parameters, unknowns, method, partial, quantifiers)?;
    let k: usize = parameters.len();
    let ctx: Context = Context::new(&cad, &truth, k + unknowns.len(), false)?;
    if k == 0 {
        let count: Option<usize> = count_points(&stack(&ctx, &ctx.root, 1)?, 1, ctx.last);
        return Ok(vec![(true_(), count)]);
    }
    let cells: Vec<ParameterCell> = parameter_cells(&ctx, k)?;
    // the key orders the counts, infinitely many last
    let mut by_count: BTreeMap<(bool, Option<usize>), HashSet<Vec<usize>>> = BTreeMap::new();
    for (cell, description) in &cells {
        // (a cell of a lower level with one truth value stands for the cells over it)
        let count: Option<usize> = count_points(description, k + 1, ctx.last);
        by_count
            .entry((count.is_none(), count))
            .or_default()
            .insert(cell.index.clone());
    }
    by_count
        .iter()
        .map(|((_, count), members)| Ok((condition(&ctx, members, &cells, parameters)?, *count)))
        .collect()
}
