//! Port of `sympy_extras/integrals/definite.py`, the definite integrals
//! under assumptions on the parameters.
//!
//! This first part holds the numerical verification of the values found:
//! the quadrature of the integrand by mpmath's rules (two tanh-sinh
//! subdivisions and Gauss–Legendre, trusted when they agree, with
//! `quadosc` for an oscillatory half-line), the crossings of the branch
//! cuts of a complex segment, the check of a claimed divergence, and
//! `verify_numerically` at samples of the parameters, every branch of a
//! `Piecewise` value in its own region and the isolated values of the
//! parameters.

#![allow(clippy::mutable_key_type)]
#![allow(clippy::too_many_arguments)]

use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, numeric_value, parts, Complex, Real};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::Values;
use crate::integrals::quadrature::{modulus, quad_rule, quad_to_degree, Point, Rule, Value};
use crate::numbers::{Int, Rat};
use crate::random::PyRandom;

mod branches;
pub mod exponentials;
mod integrands;
mod orders;
mod parameter_cases;

use crate::integrals::{
    branchcuts, gaussian_laurent, plainparameters, principalvalues, realparts, residues, segments, series_values,
    symbolic_order,
};
use branches::nested_complex_powers;
use integrands::atoms_outside_integrals;
pub use integrands::set_integral;
pub use orders::absolute_value_orders;

type R = PolyResult<Basic>;
/// Substitutions of symbols, for [`xr`].
type Rules = Vec<(Basic, Basic)>;

/// The precision of the checks: mpmath's `workdps(20)`.
const PREC: usize = 70;

/// The branches of a `Piecewise` value checked at a sample of their own
/// region (`_BRANCHES_CHECKED`).
const BRANCHES_CHECKED: usize = 4;
/// The samples tried in the region of a branch (`_BRANCH_SAMPLES`).
const BRANCH_SAMPLES: usize = 3;

fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
fn neg_oo() -> Basic {
    Basic::atom(Head::NegativeInfinity)
}
fn infinite(e: &Basic) -> bool {
    *e == oo() || *e == neg_oo()
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn has_head(e: &Basic, f: &dyn Fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| f(n.head()))
}
fn has_function(e: &Basic, fs: &[Function]) -> bool {
    has_head(e, &|h| matches!(h, Head::Function(f) if fs.contains(f)))
}
fn has_nan_or_zoo(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN | Head::ComplexInfinity))
}

/// `e` with the symbols replaced by values, the rebuilt nodes evaluated
/// (`_xr`).
pub(super) fn xr(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

/// Symbols sorted by name (`_sorted_symbols`).
fn sorted_symbols(symbols: BTreeSet<Basic>) -> Vec<Basic> {
    let mut v: Vec<Basic> = symbols.into_iter().collect();
    v.sort_by_key(crate::core::symbol::name_key);
    v
}

fn parameters_of(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> Vec<Basic> {
    let mut s: BTreeSet<Basic> = f.free_symbols();
    s.extend(a.free_symbols());
    s.extend(b.free_symbols());
    s.remove(x);
    sorted_symbols(s)
}

/// Whether both bounds are real or infinite (`_real_bounds`).
pub fn real_bounds(a: &Basic, b: &Basic) -> bool {
    for bound in [a, b] {
        if infinite(bound) {
            continue;
        }
        match is(bound, Predicate::extended_real) {
            Some(false) => return false,
            None if bound.free_symbols().is_empty() => return false,
            _ => {}
        }
    }
    true
}

// -- numbers

fn rreal(n: i64) -> Real {
    crate::core::evalf::real_int(&Int::from(n), PREC)
}

fn at_prec(x: &Real) -> Real {
    x.clone().with_precision(PREC).value()
}

fn to_f64(x: &Real) -> f64 {
    x.to_f64().value()
}

fn c64(v: &Value) -> (f64, f64) {
    (to_f64(&v.0), to_f64(&v.1))
}

fn cabs64(z: (f64, f64)) -> f64 {
    z.0.hypot(z.1)
}

fn csub64(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 - b.0, a.1 - b.1)
}

fn finite64(z: (f64, f64)) -> bool {
    z.0.is_finite() && z.1.is_finite()
}

/// A real number at 20 digits, the infinities as points (`_mpf`).
fn mpf(e: &Basic) -> Option<Point> {
    if *e == oo() {
        return Some(Point::PosInf);
    }
    if *e == neg_oo() {
        return Some(Point::NegInf);
    }
    let value: Complex = numeric_value(e, PREC)?;
    Some(Point::Finite(at_prec(&parts(&value).0)))
}

fn point_value(p: &Point) -> Option<&Real> {
    match p {
        Point::Finite(r) => Some(r),
        _ => None,
    }
}

/// `f` at the real `u` as a pair of reals; `None` where it has no
/// finite value.
fn value_at(f: &Basic, x: &Basic, u: &Real, prec: usize) -> Option<Value> {
    let z: Complex = complex(u.clone(), Real::ZERO);
    let found: Complex = crate::integrals::evalf::value_at(f, x, z, prec)?;
    let (re, im) = parts(&found);
    if re.repr().is_infinite() || im.repr().is_infinite() {
        return None;
    }
    Some((re, im))
}

// -- the quadrature

/// The Gauss-Legendre rule between the `points` (finite but for the first
/// and the last) in variables `v` of `(0, 1)` in which an integrand with
/// half-integer powers at the points and at infinity is analytic: `x = p +
/// (q - p) v**2 (3 - 2 v)` on a finite piece, `x = c + 1/(1 - v**2)**2 - 1`
/// on `(c, oo)`. (The rule in `x`, and in mpmath's own variable at infinity,
/// was off by a hundredth for `sqrt(x**3 - a)/(x + 2)**3` over `(101, oo)`,
/// after four hundred values of the integrand.) (`_gauss_legendre`)
fn gauss_legendre(f: &mut dyn FnMut(&Real) -> Option<Value>, points: &[Point]) -> Option<Value> {
    let unit: [Point; 2] = [Point::Finite(rreal(0)), Point::Finite(rreal(1))];
    let mut total: Value = (rreal(0), rreal(0));
    for window in points.windows(2) {
        let found: (Value, Real) = match (&window[0], &window[1]) {
            (Point::Finite(p), Point::Finite(q)) => {
                let width: Real = q - p;
                let mut piece = |v: &Real| -> Option<Value> {
                    let x: Real = p + &width * v * v * (rreal(3) - rreal(2) * v);
                    let weight: Real = rreal(6) * v * (rreal(1) - v) * &width;
                    let (re, im) = f(&x)?;
                    Some((&weight * &re, &weight * &im))
                };
                quad_to_degree(&mut piece, &unit, PREC, Rule::GaussLegendre, Some(5))?
            }
            (p, q) => {
                // (x from c to oo, or from -oo to c)
                let (start, sign): (&Real, Real) = match (p, q) {
                    (Point::Finite(p), _) => (p, rreal(1)),
                    (_, Point::Finite(q)) => (q, rreal(-1)),
                    _ => return None,
                };
                let mut piece = |v: &Real| -> Option<Value> {
                    let w: Real = rreal(1) - v * v;
                    let x: Real = start + &sign * (rreal(1) / (&w * &w) - rreal(1));
                    let weight: Real = rreal(4) * v / (&w * &w * &w);
                    let (re, im) = f(&x)?;
                    Some((&weight * &re, &weight * &im))
                };
                quad_to_degree(&mut piece, &unit, PREC, Rule::GaussLegendre, Some(5))?
            }
        };
        total = (&total.0 + &found.0 .0, &total.1 + &found.0 .1);
    }
    Some(total)
}

/// `Integral(f, (x, a, b))` by mpmath's quadrature, trusted only when the
/// rules agree; a complex bound means the straight segment from `a` to
/// `b`; the numeric points `inside` subdivide a finite real range; `None`
/// for an infinite or untrusted value (`_quadrature`).
pub fn quadrature(f: &Basic, x: &Basic, a: &Basic, b: &Basic, inside: &[Basic]) -> PolyResult<Option<(f64, f64)>> {
    quadrature_with(f, x, a, b, inside, false)
}

/// [`quadrature`] with `integrable`: the nodes are known to be integrable
/// singularities, and the two subdivisions of the tanh-sinh rule decide
/// alone (the Gauss-Legendre rule does not resolve `1/sqrt(x**2 - 1/2)` at
/// `sqrt(2)/2`, a node which is not a binary number) (`_quadrature`).
pub fn quadrature_with(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    inside: &[Basic],
    integrable: bool,
) -> PolyResult<Option<(f64, f64)>> {
    // tried again with the kinks of the integrand which numeric_kinks finds as further nodes when it is not trusted
    // over a finite real range (the bug: sqrt(2 + 2*sin(x)) over (0, 2*pi), whose kink at 3*pi/2 no caller passed,
    // was not trusted, so that its value 8 was not checked and the integral stayed unevaluated, sympy/sympy#5677). A
    // node is only a point where the range is cut: one which is not a kink changes nothing but the work
    let mut breaks: Vec<Real> = Vec::new();
    if has_head(f, &|h| matches!(h, Head::Piecewise)) && real_bounds(a, b) {
        if let (Some(lo), Some(hi)) = (mpf(a), mpf(b)) {
            let reversed: bool = match (&lo, &hi) {
                (Point::Finite(l), Point::Finite(h)) => h < l,
                (Point::PosInf, _) | (_, Point::NegInf) => true,
                _ => false,
            };
            let (low, high) = if reversed { (&hi, &lo) } else { (&lo, &hi) };
            if point_value(low) != point_value(high) || point_value(low).is_none() {
                breaks = piecewise_nodes(f, x, low, high)?;
            }
        }
    }
    let found: Option<(f64, f64)> = quadrature_of_pieces(f, x, a, b, inside, integrable, &breaks)?;
    if found.is_some() || !real_bounds(a, b) {
        return Ok(found);
    }
    let (Some(Point::Finite(lo)), Some(Point::Finite(hi))) = (mpf(a), mpf(b)) else {
        return Ok(None);
    };
    if lo == hi {
        return Ok(None);
    }
    let known: Vec<Real> = inside
        .iter()
        .filter(|q| is(q, Predicate::real) == Some(true) && q.free_symbols().is_empty())
        .filter_map(|q| match mpf(q) {
            Some(Point::Finite(node)) => Some(node),
            _ => None,
        })
        .collect();
    let (low, high) = if hi < lo { (&hi, &lo) } else { (&lo, &hi) };
    let extra: Vec<Real> = numeric_kinks(f, x, low, high)?
        .into_iter()
        .filter(|k| !known.iter().any(|p| nearly(k, p)))
        .collect();
    if extra.is_empty() {
        return Ok(None);
    }
    quadrature_of_pieces(f, x, a, b, inside, integrable, &extra)
}

/// The points of `(lo, hi)` where a condition of a `Piecewise` of `f` (a function of `x`
/// alone) may change: the real roots of the differences of the sides of its relations,
/// exactly for polynomials with rational coefficients, numerically otherwise
/// ([`numeric_kinks`], on a finite range). Nodes of the subdivision of the quadrature: the
/// indicator of a short interval came out `0`, the nodes of both rules missing it, and the
/// check refuted the chord `2*sqrt(1 - (y - 5)**2)` of a disc at `y = 47/8`
/// (sympy/sympy#32181 PI5) (`_piecewise_nodes`).
fn piecewise_nodes(f: &Basic, x: &Basic, lo: &Point, hi: &Point) -> PolyResult<Vec<Real>> {
    let mut differences: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        if !matches!(node.head(), Head::Piecewise) {
            continue;
        }
        for (_, condition) in pairs(&node) {
            for atom in condition.atoms(Some(&|n: &Basic| rel_op(n).is_some())) {
                let difference: Basic = s2(&atom.args()[0], &atom.args()[1])?;
                let free = difference.free_symbols();
                if free.len() == 1 && free.contains(x) && !differences.contains(&difference) {
                    differences.push(difference);
                }
            }
        }
    }
    let inside = |u: &Real| {
        let above: bool = match lo {
            Point::Finite(l) => l < u,
            Point::NegInf => true,
            Point::PosInf => false,
        };
        above
            && match hi {
                Point::Finite(h) => u < h,
                Point::PosInf => true,
                Point::NegInf => false,
            }
    };
    let mut nodes: Vec<Real> = Vec::new();
    let mut numeric: Vec<Basic> = Vec::new();
    for difference in differences {
        let found = parameter_cases::soft(crate::polys::complexrootof::real_roots(&difference, Some(x), true))?;
        let Some(roots) = found else {
            numeric.push(unevaluated(Function::Heaviside, &difference));
            continue;
        };
        for root in roots {
            if let Some(Point::Finite(point)) = mpf(&root) {
                if inside(&point) && !nodes.contains(&point) {
                    nodes.push(point);
                }
            }
        }
    }
    if let (false, Point::Finite(low), Point::Finite(high)) = (numeric.is_empty(), lo, hi) {
        for k in numeric_kinks(&add_all(&numeric)?, x, low, high)? {
            if !nodes.contains(&k) {
                nodes.push(k);
            }
        }
    }
    nodes.sort_by(|u, v| u.partial_cmp(v).expect("finite"));
    Ok(nodes)
}

/// The points of the grid on which [`numeric_kinks`] looks for the zeros of an
/// argument (`_KINK_GRID`).
const KINK_GRID: i64 = 96;
/// The most arguments it looks at (`_KINK_ARGUMENTS`).
const KINK_ARGUMENTS: usize = 6;
/// The most minima of the modulus of one which it refines (`_KINK_MINIMA`).
const KINK_MINIMA: usize = 16;

/// Whether `k` is `p` up to `1e-12`, relatively.
fn nearly(k: &Real, p: &Real) -> bool {
    let (one, zero): (Real, Real) = (rreal(1), Real::ZERO);
    let small: Real = &one / crate::core::evalf::real_int(&Int::from(10u8).pow(12), PREC);
    modulus(&(k - p, zero.clone())) <= small * (one + modulus(&(p.clone(), zero)))
}

/// The points of `(lo, hi)` (finite, `lo < hi`) where an argument of `Abs`,
/// `sign`, `Heaviside` or `log`, or the base of a power whose exponent is not
/// an integer, vanishes, found numerically: the sign changes of a real argument
/// on a grid, refined by bisection, and the local minima of its modulus on the
/// grid, refined by a golden section search and kept when the modulus is
/// negligible there (a double zero, `1 + sin(x)` at `3*pi/2`, changes no sign).
/// Only nodes of a subdivision come out of here, never a value: a point which
/// is not quite a zero (or a zero which is missed) costs work, not correctness
/// (`_numeric_kinks`).
pub fn numeric_kinks(f: &Basic, x: &Basic, lo: &Real, hi: &Real) -> PolyResult<Vec<Real>> {
    let mut arguments: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        let argument: Basic = if node.is_pow() {
            if is(&node.args()[1], Predicate::integer) == Some(true) {
                continue;
            }
            node.args()[0].clone()
        } else if [Function::Abs, Function::Sign, Function::Heaviside, Function::Log]
            .iter()
            .any(|g| node.is_function(*g))
        {
            node.args()[0].clone()
        } else {
            continue;
        };
        if argument.has(x) && !arguments.contains(&argument) {
            arguments.push(argument);
        }
    }
    let prec: usize = crate::numeric::dps_to_prec(30);
    let whole = |n: i64| -> Real { crate::core::evalf::real_int(&Int::from(n), prec) };
    let tenth_to = |n: usize| -> Real { whole(1) / crate::core::evalf::real_int(&Int::from(10u8).pow(n), prec) };
    let (lo, hi): (Real, Real) = (
        lo.clone().with_precision(prec).value(),
        hi.clone().with_precision(prec).value(),
    );
    let mut found: Vec<Real> = Vec::new();
    for u in arguments.iter().take(KINK_ARGUMENTS) {
        crate::timeout::check()?;
        let value = |t: &Real| -> Option<Value> { value_at(u, x, t, prec) };
        let grid: Vec<Real> = (0..KINK_GRID + 2)
            .map(|k| &lo + (&hi - &lo) * whole(k) / whole(KINK_GRID + 1))
            .collect();
        let values: Vec<Option<Value>> = grid.iter().map(value).collect();
        let sizes: Vec<Option<Real>> = values.iter().map(|v| v.as_ref().map(modulus)).collect();
        let Some(scale) = sizes.iter().flatten().fold(None, |most: Option<&Real>, m| match most {
            Some(other) if other >= m => Some(other),
            _ => Some(m),
        }) else {
            continue;
        };
        if *scale == Real::ZERO {
            continue;
        }
        let imaginary: Real = scale * tenth_to(25);
        for i in 0..grid.len() - 1 {
            let (Some(v), Some(w)) = (&values[i], &values[i + 1]) else {
                continue;
            };
            if modulus(&(v.1.clone(), Real::ZERO)) > imaginary || modulus(&(w.1.clone(), Real::ZERO)) > imaginary {
                continue;
            }
            if v.0 == Real::ZERO {
                found.push(grid[i].clone());
            } else if w.0 != Real::ZERO && (v.0 < Real::ZERO) != (w.0 < Real::ZERO) {
                // (a sign change: bisection, to the precision of the work)
                let negative: bool = v.0 < Real::ZERO;
                let (mut left, mut right): (Real, Real) = (grid[i].clone(), grid[i + 1].clone());
                for _ in 0..100 {
                    crate::timeout::check()?;
                    let middle: Real = (&left + &right) / whole(2);
                    let Some(m) = value(&middle) else {
                        break;
                    };
                    if m.0 != Real::ZERO && (m.0 < Real::ZERO) == negative {
                        left = middle;
                    } else {
                        right = middle;
                    }
                }
                found.push((left + right) / whole(2));
            }
        }
        // (the golden ratio's inverse; |2 + I| is sqrt(5))
        let ratio: Real = (modulus(&(whole(2), whole(1))) - whole(1)) / whole(2);
        let mut minima: usize = 0;
        for i in 1..grid.len() - 1 {
            let (Some(previous), Some(here), Some(following)) = (&sizes[i - 1], &sizes[i], &sizes[i + 1]) else {
                continue;
            };
            if *here == Real::ZERO || here > previous || here > following {
                continue;
            }
            minima += 1;
            if minima > KINK_MINIMA {
                break;
            }
            // (a local minimum of the modulus: a golden section search)
            let (mut left, mut right): (Real, Real) = (grid[i - 1].clone(), grid[i + 1].clone());
            for _ in 0..150 {
                crate::timeout::check()?;
                let step: Real = &ratio * (&right - &left);
                let (c, d): (Real, Real) = (&right - &step, &left + &step);
                let (Some(vc), Some(vd)) = (value(&c), value(&d)) else {
                    break;
                };
                if modulus(&vc) < modulus(&vd) {
                    right = d;
                } else {
                    left = c;
                }
            }
            let point: Real = (left + right) / whole(2);
            if value(&point).is_some_and(|least| modulus(&least) <= scale * tenth_to(12)) {
                found.push(point);
            }
        }
    }
    found.sort_by(|u, v| u.partial_cmp(v).expect("finite"));
    let mut kinks: Vec<Real> = Vec::new();
    for k in found {
        if lo < k && k < hi && !kinks.iter().any(|p| nearly(&k, p)) {
            kinks.push(k);
        }
    }
    Ok(kinks)
}

/// The quadrature of [`quadrature_with`] on the pieces between the numeric
/// points `inside` a real range and the numbers `extra` (`_quadrature_of_pieces`).
fn quadrature_of_pieces(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    inside: &[Basic],
    integrable: bool,
    extra: &[Real],
) -> PolyResult<Option<(f64, f64)>> {
    if !real_bounds(a, b) {
        if infinite(a) || infinite(b) || !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
            return Ok(None);
        }
        let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::real, true)]).0;
        let width: Basic = s2(b, a)?;
        let g: Basic = m2(&subs(f, x, &a2(a, &m2(&width, &t)?)?)?, &width)?;
        let crossings: Vec<Basic> = axis_crossings(&g, &t)?;
        return quadrature(&g, &t, &Basic::zero(), &Basic::one(), &crossings);
    }
    let (Some(lo), Some(hi)) = (mpf(a), mpf(b)) else {
        return Ok(None);
    };
    let below = |u: &Real, bound: &Point| -> bool {
        match bound {
            Point::NegInf => false,
            Point::PosInf => true,
            Point::Finite(v) => u < v,
        }
    };
    let above = |u: &Real, bound: &Point| -> bool {
        match bound {
            Point::NegInf => true,
            Point::PosInf => false,
            Point::Finite(v) => u > v,
        }
    };
    let reversed: bool = match (&lo, &hi) {
        (Point::Finite(l), Point::Finite(h)) => h < l,
        (Point::PosInf, _) | (_, Point::NegInf) => true,
        _ => false,
    };
    let (low, high) = if reversed { (&hi, &lo) } else { (&lo, &hi) };
    let mut nodes: Vec<Real> = Vec::new();
    for q in inside {
        if is(q, Predicate::real) == Some(true) && q.free_symbols().is_empty() {
            if let Some(Point::Finite(node)) = mpf(q) {
                if above(&node, low) && below(&node, high) && !nodes.contains(&node) {
                    nodes.push(node);
                }
            }
        }
    }
    for node in extra {
        let node: Real = at_prec(node);
        if above(&node, low) && below(&node, high) && !nodes.contains(&node) {
            nodes.push(node);
        }
    }
    let sorted_set = |mut v: Vec<Real>| -> Vec<Real> {
        v.sort_by(|u, w| u.partial_cmp(w).expect("finite"));
        v.dedup();
        v
    };
    let points: Vec<Point> = match (&lo, &hi) {
        (Point::NegInf, Point::PosInf) => {
            // (the bug: the points were left out on the whole line alone, and 1/sqrt(t*(t**2 + a)) at a = -2 was
            // not resolved at -sqrt(2) and sqrt(2): its value for a < 0 was right and was not confirmed)
            let mut fixed: Vec<Real> = [-10, -1, 0, 1, 10].iter().map(|k| rreal(*k)).collect();
            fixed.extend(nodes.iter().cloned());
            let mut v: Vec<Point> = vec![lo.clone()];
            v.extend(sorted_set(fixed).into_iter().map(Point::Finite));
            v.push(hi.clone());
            v
        }
        (Point::Finite(l), Point::PosInf) => {
            // (the points inside a half-line are nodes too: an integrable singularity between two of the
            // fixed nodes was not resolved)
            let mut fixed: Vec<Real> = [1, 10, 100].iter().map(|k| at_prec(&(l + rreal(*k)))).collect();
            fixed.extend(nodes.iter().cloned());
            let mut v: Vec<Point> = vec![lo.clone()];
            v.extend(sorted_set(fixed).into_iter().map(Point::Finite));
            v.push(hi.clone());
            v
        }
        (Point::NegInf, Point::Finite(h)) => {
            let mut fixed: Vec<Real> = [100, 10, 1].iter().map(|k| at_prec(&(h - rreal(*k)))).collect();
            fixed.extend(nodes.iter().cloned());
            let mut v: Vec<Point> = vec![lo.clone()];
            v.extend(sorted_set(fixed).into_iter().map(Point::Finite));
            v.push(hi.clone());
            v
        }
        (Point::Finite(l), Point::Finite(h)) => {
            nodes.sort_by(|u, v| u.partial_cmp(v).expect("finite"));
            if h < l {
                nodes.reverse();
            }
            let mut v: Vec<Point> = vec![lo.clone()];
            v.extend(nodes.into_iter().map(Point::Finite));
            v.push(hi.clone());
            v
        }
        _ => vec![lo.clone(), hi.clone()],
    };
    let mut finer: Vec<Point> = Vec::new();
    for w in points.windows(2) {
        finer.push(w[0].clone());
        if let (Point::Finite(p), Point::Finite(q)) = (&w[0], &w[1]) {
            finer.push(Point::Finite(at_prec(&((p + q) / rreal(2)))));
        }
    }
    finer.push(points.last().expect("two points").clone());
    let mut singular: Vec<Real> = Vec::new();
    let mut finite = |u: &Real| -> Option<Value> {
        crate::timeout::check().ok()?;
        match value_at(f, x, u, PREC) {
            Some(v) => Some(v),
            None => {
                singular.push(u.clone());
                Some((Real::ZERO, Real::ZERO))
            }
        }
    };
    let Some((first, e1)) = quad_rule(&mut finite, &points, PREC, Rule::TanhSinh) else {
        crate::timeout::check()?;
        return Ok(None);
    };
    let Some(third) = gauss_legendre(&mut finite, &points) else {
        crate::timeout::check()?;
        return Ok(None);
    };
    // two rules of different kinds which agree to ten digits, the first
    // with such an error too, need no other one: a smooth integrand, most of
    // the work being in the second
    let least: f64 = 1e-10 * (1.0 + cabs64(c64(&first)));
    let apart: f64 = to_f64(&modulus(&(&first.0 - &third.0, &first.1 - &third.1)));
    let settled: bool = apart <= least && to_f64(&e1) <= least;
    // the same rule on a finer subdivision: an endpoint singularity (a
    // logarithm, a fractional power) which the Gauss-Legendre rule cannot
    // resolve is confirmed this way
    let second: Value = if settled {
        first.clone()
    } else {
        let Some((second, _)) = quad_rule(&mut finite, &finer, PREC, Rule::TanhSinh) else {
            return Ok(None);
        };
        second
    };
    crate::timeout::check()?;
    let ends: Vec<f64> = finer.iter().filter_map(point_value).map(to_f64).collect();
    let bounded: bool = lo.is_finite() && hi.is_finite();
    if !singular.is_empty() {
        if let (Point::Finite(l), Point::Finite(h)) = (&lo, &hi) {
            if l == h {
                // every node of an empty range is its singular point, where mpmath's integrand raises
                // ZeroDivisionError: nothing is checked (the bug: 1/sqrt((x - a)*(b - x)) at the sample a = b
                // gave 0, against which the value of the integral has no number)
                return Ok(None);
            }
        }
    }
    for u in &singular {
        let u: f64 = to_f64(u);
        if !ends.iter().any(|p| (u - p).abs() < 1e-10 * (1.0 + p.abs())) && !(u.abs() > 1e10 && !bounded) {
            return Ok(None);
        }
    }
    let (v1, e1) = (c64(&first), to_f64(&e1).abs());
    let (v2, v3) = (c64(&second), c64(&third));
    if !(finite64(v1) && finite64(v2)) {
        return Ok(None);
    }
    let scale: f64 = 1.0 + cabs64(v1).max(cabs64(v2));
    if cabs64(csub64(v1, v2)) > 1e-8 * scale || e1 > 1e-6 * scale {
        return oscillatory_quadrature(f, x, &lo, &hi);
    }
    // the error of the first rule measured against the smallest of the three numbers: a rule which does not
    // converge gives a huge number, which made its own error small (the bug: the tanh-sinh rule gave -9.3e20 with
    // the error 1 for x**(-1/8)*sin(x) over (0, oo), the Gauss-Legendre rule -4.5e5, and the value
    // gamma(7/8)*sin(7*pi/16) = 1.07 of the Mellin method was refuted by the first)
    let least_scale: f64 = if finite64(v3) {
        1.0 + cabs64(v1).min(cabs64(v2)).min(cabs64(v3))
    } else {
        scale
    };
    if !integrable
        && cabs64(csub64(v1, v3)) > 1e-6 * scale
        && cabs64(csub64(v2, v3)) > 1e-6 * scale
        && e1 > 1e-12 * least_scale
    {
        return oscillatory_quadrature(f, x, &lo, &hi);
    }
    Ok(Some(v1))
}

/// The limit of `F` at an end `point` of the segment to `other` in the complex
/// plane when the end lies on the cut of a logarithm, on whose other side the
/// principal value is: `log(z)` tends to `-I*pi` from `-I` to `-1`
/// (`Integral(log(z)/z**2, (z, -I, -1))` was left unevaluated, sympy/sympy#31017
/// W5). `None` when no logarithm needs it, or when the side is not decided
/// (`_beside_the_cuts`).
fn beside_the_cuts(big_f: &Basic, x: &Basic, point: &Basic, other: &Basic) -> PolyResult<Option<Basic>> {
    let mut replaced: HashMap<Basic, Basic> = HashMap::new();
    for node in big_f.preorder() {
        if !node.is_function(Function::Log) || !node.args()[0].has(x) || replaced.contains_key(&node) {
            continue;
        }
        let argument: &Basic = &node.args()[0];
        let value: Basic = expand(&subs(argument, x, point)?)?;
        if is(&value, Predicate::extended_negative) != Some(true) {
            continue;
        }
        let slope: Basic = subs(&crate::core::function::derivative(argument, x)?, x, point)?;
        let slope: Basic = expand(&m2(&slope, &s2(other, point)?)?)?;
        let Some((_, slope)) = crate::functions::elementary::complexes::as_real_imag(&slope, true, None)? else {
            return Ok(None);
        };
        if is(&slope, Predicate::extended_negative) == Some(true) {
            let turn: Basic = m2(&Basic::atom(Head::ImaginaryUnit), &Basic::pi())?;
            let log: Basic = crate::functions::elementary::exponential::log(&ng(&value)?)?;
            replaced.insert(node.clone(), s2(&log, &turn)?);
        } else if is(&slope, Predicate::extended_positive) != Some(true) {
            return Ok(None);
        }
    }
    if replaced.is_empty() {
        return Ok(None);
    }
    subs(&big_f.xreplace(&replaced), x, point).map(Some)
}

/// The integral of `k*(x - c)**(-2*m)` over `(a, b)` with symbols in `a`, `b`
/// or `c`, with all its cases: the antiderivative where the pole is outside,
/// `oo` (for `k > 0`) where it is in the range, the opposite over a reversed
/// range (the bug: `1/x**2` over `(a, b)` was unevaluated for `a < 0 < b`, and
/// `oo` over `(0, b)` for `b < 0` too). `None` for another integrand, a `k`
/// whose sign is not that of a number, or symbols which are not real
/// (`_even_pole`).
fn even_pole(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::core::logic::{and_, or_};
    use crate::core::relational as rl;
    let zero: Basic = int(0);
    let (k, power) = crate::core::expr::as_independent(f, x, false)?;
    if !power.is_pow() || !power.args()[1].is_integer_value() {
        return Ok(None);
    }
    let exponent: Int = crate::numbers::numer(power.args()[1].as_rational().expect("an integer"));
    if exponent >= Int::ZERO
        || &exponent % Int::from(2) != Int::ZERO
        || !is_number(&k)
        || is(&k, Predicate::real) != Some(true)
        || k == zero
    {
        return Ok(None);
    }
    let base: &Basic = &power.args()[0];
    let slope: Basic = crate::core::function::derivative(base, x)?;
    if !is_number(&slope) || is(&slope, Predicate::real) != Some(true) || slope == zero {
        return Ok(None);
    }
    if infinite(a) || infinite(b) {
        return Ok(None);
    }
    let c: Basic = expand(&d2(&ng(&subs(base, x, &zero)?)?, &slope)?)?;
    let mut free: BTreeSet<Basic> = a.free_symbols();
    free.extend(b.free_symbols());
    free.extend(c.free_symbols());
    let unusable = |e: &Basic| {
        has_head(e, &|h| {
            matches!(h, Head::ImaginaryUnit | Head::NaN | Head::ComplexInfinity)
        })
    };
    if free.is_empty() || [a, b, &c].into_iter().any(unusable) {
        return Ok(None);
    }
    let symbols: Vec<Basic> = sorted_symbols(free);
    if symbols.iter().any(|s| is(s, Predicate::extended_real) == Some(false)) {
        return Ok(None);
    }
    let value: Basic = d2(&m2(f, &s2(x, &c)?)?, &a2(&power.args()[1], &int(1))?)?;
    let outside: Basic = s2(&subs(&value, x, b)?, &subs(&value, x, a)?)?;
    let infinity: Basic = if is_true_b(&rl::gt(&k, &zero)?) { oo() } else { neg_oo() };
    let cases: [(Basic, Basic); 4] = [
        (zero, rl::eq(a, b)?),
        (
            crate::polys::rationaltools::together(&outside, false, true)?,
            or_(&[
                and_(&[rl::lt(&c, a)?, rl::lt(&c, b)?]),
                and_(&[rl::gt(&c, a)?, rl::gt(&c, b)?]),
            ]),
        ),
        (infinity.clone(), and_(&[rl::lt(a, b)?, rl::le(a, &c)?, rl::le(&c, b)?])),
        (ng(&infinity)?, and_(&[rl::lt(b, a)?, rl::le(b, &c)?, rl::le(&c, a)?])),
    ];
    let mut kept: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in cases {
        if is_false_b(&condition) {
            continue;
        }
        match ask_quickly(&condition, assumptions)? {
            Some(true) => {
                kept.push((value, true_b()));
                break;
            }
            None => kept.push((value, condition)),
            Some(false) => {}
        }
    }
    let Some(last) = kept.last_mut() else {
        return Ok(None);
    };
    if !is_true_b(&last.1) {
        let mut real: bool = true;
        for s in &symbols {
            let statement: Basic = crate::assumptions::facts::element(s, &crate::sets::sets::reals())?;
            if crate::assumptions::ask::ask(&statement, assumptions, None)? != Some(true) {
                real = false;
                break;
            }
        }
        if real {
            // (the cases are all there are for real symbols)
            last.1 = true_b();
        } else {
            kept.push((crate::integrals::integral::integral(f, x, Some((a, b)))?, true_b()));
        }
    }
    crate::functions::elementary::piecewise::piecewise(&kept).map(Some)
}

/// The integral which diverges at a finite end which is a number, the other
/// end having symbols which may be on either side of it: the infinity for each
/// side, and 0 for the range of length 0 (the bug: `exp(x)/x**2` over `(0, b)`
/// was `oo` for every real `b`, and it is `-oo` for `b < 0`). `None` when
/// nothing diverges there or the order of the ends is known
/// (`_divergent_by_orientation`).
fn divergent_by_orientation(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    compute: &dyn Fn(&[Basic]) -> R,
) -> PolyResult<Option<Basic>> {
    use crate::core::relational as rl;
    if is_number(a) == is_number(b) || infinite(a) || infinite(b) {
        return Ok(None);
    }
    let end: &Basic = if is_number(a) { a } else { b };
    let (forward, backward) = (rl::lt(a, b)?, rl::lt(b, a)?);
    if finite_at(f, x, end)?
        || ask_quickly(&forward, assumptions)?.is_some()
        || ask_quickly(&backward, assumptions)?.is_some()
    {
        return Ok(None);
    }
    let integrator: Integrator = Integrator::new(assumptions, false, false, false, false, true);
    if integrator.divergence_at(f, x, end, "+")?.is_none() && integrator.divergence_at(f, x, end, "-")?.is_none() {
        return Ok(None);
    }
    let under = |statement: &Basic| -> R {
        let mut statements: Vec<Basic> = vec![statement.clone()];
        statements.extend(assumptions.iter().cloned());
        compute(&statements)
    };
    let (before, after) = (under(&forward)?, under(&backward)?);
    if !infinite(&before) || !infinite(&after) {
        return Ok(None);
    }
    let mut cases: Vec<(Basic, Basic)> = vec![(int(0), rl::eq(a, b)?)];
    if before != after {
        cases.push((before, forward));
    }
    cases.push((after, true_b()));
    crate::functions::elementary::piecewise::piecewise(&cases).map(Some)
}

fn ask_quickly(statement: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    Ok(
        crate::timeout::attempt_within(Some(2.0), || crate::assumptions::ask::ask(statement, assumptions, None))?
            .flatten(),
    )
}

/// The real roots in `(0, 1)` of a polynomial over `QQ` of degree one to
/// four (`_unit_roots`).
fn unit_roots(p: &crate::polys::polytools::Poly) -> PolyResult<Vec<Basic>> {
    let degree: i64 = p.degree(0)?;
    let candidates: Vec<Basic> = if degree == 1 {
        crate::polys::polyroots::roots_linear(p)?
    } else if degree == 2 {
        crate::polys::polyroots::roots_quadratic(p)?
    } else {
        let mut coefficients: Vec<Rat> = Vec::new();
        for c in p.all_coeffs()? {
            let Some(r) = c.as_rational() else {
                return Ok(Vec::new());
            };
            coefficients.push(r.clone());
        }
        crate::polys::cad::samplepoints::real_roots_of(&coefficients)?
            .iter()
            .map(|r| crate::polys::cad::indexedroot::real_root(r, "t"))
            .collect::<PolyResult<_>>()?
    };
    let mut found: Vec<Basic> = Vec::new();
    for root in candidates {
        if is(&root, Predicate::extended_real) != Some(true) {
            continue;
        }
        if let Some(Point::Finite(v)) = mpf(&root) {
            if v > Real::ZERO && v < rreal(1) && !found.contains(&root) {
                found.push(root);
            }
        }
    }
    Ok(found)
}

/// The points of `(0, 1)` where the argument of a function in `g`, or the
/// base of a fractional power, polynomial in the real `t`, crosses the real
/// or the imaginary axis (`_axis_crossings`).
pub fn axis_crossings(g: &Basic, t: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    let nodes: Vec<Basic> = g.atoms(Some(&|n: &Basic| {
        n.is_pow() || matches!(n.head(), Head::Function(_) | Head::Undefined(_))
    }));
    for node in nodes {
        let arguments: Vec<Basic> = if node.is_pow() {
            if is(&node.args()[1], Predicate::integer) == Some(true) {
                continue;
            }
            vec![node.args()[0].clone()]
        } else {
            node.args().to_vec()
        };
        for u in arguments {
            if !u.free_symbols().contains(t)
                || crate::core::expr::polynomial_like(
                    &u,
                    std::slice::from_ref(t),
                    crate::core::expr::PolynomialKind::Polynomial,
                ) != Some(true)
            {
                continue;
            }
            let expanded: Basic = crate::core::function::expand_default(&u)?;
            let (re, im) = match crate::functions::elementary::complexes::as_real_imag(&expanded, true, None)? {
                Some(p) => p,
                None => (
                    crate::functions::elementary::complexes::re(&expanded)?,
                    crate::functions::elementary::complexes::im(&expanded)?,
                ),
            };
            for part in [re, im] {
                let Ok(p) = crate::polys::polytools::Poly::new(&part, std::slice::from_ref(t)) else {
                    continue;
                };
                if p.is_zero() {
                    continue;
                }
                let degree: i64 = p.degree(0)?;
                if !(1..=4).contains(&degree) || !matches!(p.domain.name().as_str(), "QQ" | "ZZ") {
                    continue;
                }
                for root in unit_roots(&p)? {
                    if !found.contains(&root) {
                        found.push(root);
                    }
                }
            }
        }
    }
    Ok(found)
}

/// `Integral(f, (x, lo, hi))` over a half-line by `quadosc` when `f`
/// oscillates (a sine or cosine of `k*x`, or of an argument which grows as `k*x`,
/// `sqrt(x**2 + 1)`), trusted when two choices of the period agree
/// (`_oscillatory_quadrature`).
fn oscillatory_quadrature(f: &Basic, x: &Basic, lo: &Point, hi: &Point) -> PolyResult<Option<(f64, f64)>> {
    let minus_x = || crate::core::mul::neg(x);
    match (lo, hi) {
        (Point::NegInf, Point::PosInf) => {
            let zero: Point = Point::Finite(rreal(0));
            let left = oscillatory_quadrature(&subs(f, x, &minus_x()?)?, x, &zero, hi)?;
            let right = oscillatory_quadrature(f, x, &zero, hi)?;
            return Ok(match (left, right) {
                (Some(l), Some(r)) => Some((l.0 + r.0, l.1 + r.1)),
                _ => None,
            });
        }
        (Point::NegInf, Point::Finite(h)) => {
            return oscillatory_quadrature(&subs(f, x, &minus_x()?)?, x, &Point::Finite(-h.clone()), &Point::PosInf);
        }
        (_, Point::PosInf) => {}
        _ => return Ok(None),
    }
    let Point::Finite(lo) = lo else {
        return Ok(None);
    };
    let mut frequencies: Vec<Rat> = Vec::new();
    // the frequencies of the arguments which are not monomials, numbers: sin(sqrt(x**2 + 1))/sqrt(x**2 + 1) oscillates
    // as sin(x)/x (the bug: its value pi*besselj(0, 1)/2 was not checked, and the driver left the integral)
    let mut approximate: Vec<Real> = Vec::new();
    let mut chirps: bool = false;
    for node in f.atoms(Some(&|n: &Basic| {
        n.is_function(Function::Sin) || n.is_function(Function::Cos)
    })) {
        let Some((c, e)) = crate::integrals::mellin::monomial(&node.args()[0], x)? else {
            let Some(frequency) = asymptotic_frequency(&node.args()[0], x)? else {
                return Ok(None);
            };
            approximate.push(frequency);
            continue;
        };
        let Some(k) = c.as_rational() else {
            return Ok(None);
        };
        if e != Basic::one() {
            chirps = true;
            continue;
        }
        frequencies.push(k.clone());
    }
    if chirps {
        return if approximate.is_empty() {
            chirp_quadrature(f, x, lo)
        } else {
            Ok(None)
        };
    }
    if frequencies.is_empty() && approximate.is_empty() {
        return Ok(None);
    }
    let (mut numerator, mut denominator) = (Int::ZERO, Int::ONE);
    for k in &frequencies {
        let p: Int = crate::numbers::numer(k);
        let p: Int = if p < Int::ZERO { -p } else { p };
        numerator = gcd(&numerator, &p);
        let q: Int = crate::numbers::denom(k);
        denominator = &denominator / gcd(&denominator, &q) * &q;
    }
    let pi: Real = Real::pi(PREC + 20);
    let period: Real = if approximate.is_empty() {
        at_prec(
            &(rreal(2) * pi * crate::core::evalf::real_int(&denominator, PREC)
                / crate::core::evalf::real_int(&numerator, PREC)),
        )
    } else {
        let Some(least) = common_frequency(&approximate, &frequencies) else {
            return Ok(None);
        };
        at_prec(&(rreal(2) * pi / least))
    };
    let mut g = |u: &Real, p: usize| -> Option<Value> {
        crate::timeout::check().ok()?;
        value_at(f, x, u, p)
    };
    // the integrand must decay for the integral to converge: quadosc sums the periods of cos(x) - cos(2*x) to 0
    // (the bug: its integral over (0, oo), which oscillates without converging, came out 0 from the regularised
    // Mellin method, which this check confirmed)
    let near = envelope(&mut g, &(lo + rreal(100)), &period);
    let far = envelope(&mut g, &(lo + rreal(1_000_000)), &period);
    crate::timeout::check()?;
    match (near, far) {
        (Some(near), Some(far)) if far < near * 0.9 => {}
        _ => return Ok(None),
    }
    let Some(first) = crate::integrals::extrapolation::quadosc(&mut g, lo, &period, PREC) else {
        crate::timeout::check()?;
        return Ok(None);
    };
    let double: Real = at_prec(&(rreal(2) * &period));
    let Some(second) = crate::integrals::extrapolation::quadosc(&mut g, lo, &double, PREC) else {
        crate::timeout::check()?;
        return Ok(None);
    };
    let (first, second) = (c64(&first), c64(&second));
    if cabs64(csub64(first, second)).partial_cmp(&(1e-8 * (1.0 + cabs64(first)))) != Some(std::cmp::Ordering::Less)
        && cabs64(csub64(first, second)) != 1e-8 * (1.0 + cabs64(first))
    {
        return split_oscillatory_quadrature(f, x, lo, &period);
    }
    Ok(Some(first))
}

fn magnitude(x: &Real) -> Real {
    if *x < Real::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

/// The least of the frequencies when every other one is an integer multiple of
/// it: `2*pi` divided by it is one common period (in `_oscillatory_quadrature`).
fn common_frequency(approximate: &[Real], frequencies: &[Rat]) -> Option<Real> {
    let mut every: Vec<Real> = approximate.iter().map(|k| at_prec(&magnitude(k))).collect();
    let zero: Rat = Rat::from(Int::ZERO);
    every.extend(
        frequencies
            .iter()
            .filter(|k| **k != zero)
            .map(|k| magnitude(&crate::core::evalf::real_rat(k, PREC))),
    );
    let mut least: Real = every.first()?.clone();
    for k in &every {
        if *k < least {
            least = k.clone();
        }
    }
    if least == Real::ZERO {
        return None;
    }
    let multiple = |k: &Real| -> bool {
        let ratio: Real = k / &least;
        to_f64(&magnitude(&(&ratio - ratio.round()))) <= 1e-12
    };
    every.iter().all(multiple).then_some(least)
}

/// The limit `k` of `argument/x` at infinity, numerically, when the argument is
/// real and grows as `k*x + c + O(1/x)` (`sqrt(x**2 + 1)`, `a*sqrt(x**2 +
/// b**2)`, `x + 1/x`): its differences over `(X, 2*X)` divided by `X` agree at
/// three far points `X`; `None` otherwise (`sqrt(x)`, `x*log(x)`, `x + log(x)`)
/// (`_asymptotic_frequency`).
pub fn asymptotic_frequency(argument: &Basic, x: &Basic) -> PolyResult<Option<Real>> {
    let prec: usize = crate::numeric::dps_to_prec(30);
    let mut slopes: Vec<Real> = Vec::new();
    for power in [6_usize, 9, 12] {
        let place: Int = Int::from(10).pow(power);
        let at = |place: &Int| -> PolyResult<Option<Real>> {
            let point: Real = crate::core::evalf::real_int(place, prec);
            let found: Option<Value> = value_at(argument, x, &point, prec);
            crate::timeout::check()?;
            let Some((re, im)) = found else {
                return Ok(None);
            };
            let size: f64 = to_f64(&re).hypot(to_f64(&im));
            Ok((size.is_finite() && to_f64(&im).abs() <= size * 1e-20).then_some(re))
        };
        let (Some(lower), Some(upper)) = (at(&place)?, at(&(&place * Int::from(2)))?) else {
            return Ok(None);
        };
        slopes.push((upper - lower) / crate::core::evalf::real_int(&place, prec));
    }
    let k: Real = magnitude(&slopes[2]);
    let size: f64 = to_f64(&k);
    if k == Real::ZERO || !size.is_finite() {
        return Ok(None);
    }
    // (k*x + c + O(1/x): the slopes differ by O(1/X**2); a logarithm, by log(2)/X)
    let gap = |slope: &Real| to_f64(&magnitude(&(slope - &slopes[2])));
    if gap(&slopes[0]) > size * 1e-9 || gap(&slopes[1]) > size * 1e-15 {
        return Ok(None);
    }
    Ok(Some(k))
}

/// `Integral(f, (x, lo, oo))` for a sum of terms oscillating as
/// `cos(k*x**n)`, `n` positive and not 1: the head `(lo, c)` by
/// [`quadrature`], the tail from `c > 0` term by term, each in `u = x**n`,
/// where it oscillates with a fixed period ([`oscillatory_quadrature`], which
/// checks that the term decays); trusted when two choices of `c` agree (the
/// bug: `(cos(x**2) - cos(x))/x**2` over `(0, oo)`, whose plain rules
/// disagree, checked nothing, sympy/sympy#22487) (`_chirp_quadrature`).
fn chirp_quadrature(f: &Basic, x: &Basic, lo: &Real) -> PolyResult<Option<(f64, f64)>> {
    let low: f64 = to_f64(lo);
    if !low.is_finite() || low.abs() > 1e15 {
        return Ok(None);
    }
    let terms: Vec<Basic> = add_args(&expand(f)?);
    let start: i64 = (low.floor() as i64).max(0);
    let from: Basic = Basic::from_rational(crate::integrals::evalf::exact(lo));
    let u: Basic = fresh("u", &[(Predicate::positive, true)]);
    let mut values: Vec<(f64, f64)> = Vec::new();
    for c in [start + 1, start + 2] {
        let Some(mut total) = quadrature(f, x, &from, &int(c), &[])? else {
            return Ok(None);
        };
        for term in &terms {
            let mut powers: Vec<Basic> = Vec::new();
            for node in term.atoms(Some(&|n: &Basic| {
                n.is_function(Function::Sin) || n.is_function(Function::Cos)
            })) {
                let Some((_, power)) = crate::integrals::mellin::monomial(&node.args()[0], x)? else {
                    return Ok(None);
                };
                if !powers.contains(&power) {
                    powers.push(power);
                }
            }
            if powers.len() > 1 {
                return Ok(None);
            }
            let tail: Option<(f64, f64)> = match powers.first() {
                None => quadrature(term, x, &int(c), &oo(), &[])?,
                Some(n) => {
                    if n.as_rational().is_none() || !yes(n, Predicate::positive) {
                        return Ok(None);
                    }
                    // x = u**(1/n), dx = u**(1/n - 1)/n du
                    let inverse: Basic = d2(&Basic::one(), n)?;
                    let slope: Basic = d2(&p2(&u, &s2(&inverse, &Basic::one())?)?, n)?;
                    let moved: Basic = m2(&subs(term, x, &p2(&u, &inverse)?)?, &slope)?;
                    let Some(at) = mpf(&p2(&int(c), n)?) else {
                        return Ok(None);
                    };
                    oscillatory_quadrature(&moved, &u, &at, &Point::PosInf)?
                }
            };
            let Some(tail) = tail else {
                return Ok(None);
            };
            total = (total.0 + tail.0, total.1 + tail.1);
        }
        values.push(total);
    }
    if cabs64(csub64(values[0], values[1])) > 1e-8 * (1.0 + cabs64(values[0])) {
        return Ok(None);
    }
    Ok(Some(values[0]))
}

/// The largest modulus of `g` at 64 points of the period from `start`;
/// `None` when `g` has no value at one of them (`_envelope`).
fn envelope(g: &mut dyn FnMut(&Real, usize) -> Option<Value>, start: &Real, period: &Real) -> Option<f64> {
    let mut largest: f64 = 0.0;
    for k in 0..64 {
        let at: Real = at_prec(&(start + period * rreal(k) / rreal(64)));
        largest = largest.max(cabs64(c64(&g(&at, PREC)?)));
    }
    largest.is_finite().then_some(largest)
}

/// `Integral(f, (x, lo, oo))` as the quadrature of a head `(lo, c)`
/// ([`quadrature`], which resolves a singularity at `lo` or gives nothing)
/// plus `quadosc` of the tail from `c` with the period of `f`, trusted when
/// two choices of `c` agree: the sums over twice the period do not converge
/// for a slow decay (the bug: `x**(-1/8)*sin(x)` over `(0, oo)` gave 1.0687
/// and 0.8224 with the two periods, and nothing was checked)
/// (`_split_oscillatory_quadrature`).
fn split_oscillatory_quadrature(f: &Basic, x: &Basic, lo: &Real, period: &Real) -> PolyResult<Option<(f64, f64)>> {
    let low: f64 = to_f64(lo);
    if !low.is_finite() || low.abs() > 1e15 || *lo != rreal(low as i64) {
        return Ok(None);
    }
    let start: i64 = low as i64;
    let mut g = |u: &Real, p: usize| -> Option<Value> {
        crate::timeout::check().ok()?;
        value_at(f, x, u, p)
    };
    // the extrapolation of quadosc is trusted for an integrand whose periods nearly cancel: a part which does not
    // oscillate gives sums of one sign, which it gets wrong in the fifth digit, the same for every start ((1 -
    // cos(9*x/8))/x**2 over (0, oo) came out 1.767082 rather than 9*pi/16 = 1.767146)
    let far: Real = rreal(start + 100);
    let points: [Point; 2] = [Point::Finite(far.clone()), Point::Finite(at_prec(&(&far + period)))];
    let one_period = quad_rule(&mut |u: &Real| g(u, PREC), &points, PREC, Rule::TanhSinh);
    let height = envelope(&mut g, &far, period);
    crate::timeout::check()?;
    let (Some((one_period, _)), Some(height)) = (one_period, height) else {
        return Ok(None);
    };
    let one_period: f64 = cabs64(c64(&one_period));
    let size: f64 = to_f64(period) * height;
    if !(one_period.is_finite() && size.is_finite()) || one_period > size / 10.0 {
        return Ok(None);
    }
    let mut values: Vec<(f64, f64)> = Vec::new();
    for c in [start + 1, start + 2] {
        let Some(head) = quadrature(f, x, &Basic::int(start), &Basic::int(c), &[])? else {
            return Ok(None);
        };
        let Some(tail) = crate::integrals::extrapolation::quadosc(&mut g, &rreal(c), period, PREC) else {
            crate::timeout::check()?;
            return Ok(None);
        };
        let tail: (f64, f64) = c64(&tail);
        values.push((head.0 + tail.0, head.1 + tail.1));
    }
    if !values.iter().all(|v| finite64(*v)) || cabs64(csub64(values[0], values[1])) > 1e-8 * (1.0 + cabs64(values[0])) {
        return Ok(None);
    }
    Ok(Some(values[0]))
}

fn gcd(a: &Int, b: &Int) -> Int {
    let (mut a, mut b) = (a.clone(), b.clone());
    while b != Int::ZERO {
        let r: Int = &a % &b;
        a = b;
        b = r;
    }
    if a < Int::ZERO {
        -a
    } else {
        a
    }
}

/// Whether the quadrature gives a number of a plausible size at some
/// sample of the parameters (`_quadrature_converges`).
pub fn quadrature_converges(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if has_function(f, &[Function::DiracDelta]) {
        return Ok(false);
    }
    let parameters: Vec<Basic> = parameters_of(f, x, a, b);
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {}, {})", f, a, b));
    for _ in 0..(if parameters.is_empty() { 1 } else { 2 }) {
        let Some(values) = sample(&parameters, assumptions, &mut rng)? else {
            return Ok(false);
        };
        let (g, lower, upper) = (xr(f, &values)?, xr(a, &values)?, xr(b, &values)?);
        if grows_like_a_pole(&g, x, &lower, true)?
            || grows_like_a_pole(&g, x, &upper, false)?
            || decays_too_slowly(&g, x, &lower)?
            || decays_too_slowly(&g, x, &upper)?
        {
            // a logarithmic divergence is slow: the quadrature of -sin(x)**2*cot(x - 1) over (0, 1) gives a
            // moderate number, and so does that of atan(x)/x over (0, oo)
            continue;
        }
        if let Some(found) = quadrature(&g, x, &lower, &upper, &[])? {
            if cabs64(found) < 1e8 {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether `|g(point + h)| h` does not shrink with `h` on the given side
/// of a finite `point` (`_grows_like_a_pole`).
fn grows_like_a_pole(g: &Basic, x: &Basic, point: &Basic, right: bool) -> PolyResult<bool> {
    grows_like_a_pole_with(g, x, point, right, false)
}

/// [`grows_like_a_pole`] where complex values of `g` decide too when
/// `complex_values` is set (`(x**2 - 2)**(-3/2)` below `sqrt(2)`).
fn grows_like_a_pole_with(g: &Basic, x: &Basic, point: &Basic, right: bool, complex_values: bool) -> PolyResult<bool> {
    if infinite(point) || !crate::core::assumptions::is_number(point) {
        return Ok(false);
    }
    let prec: usize = if complex_values {
        crate::numeric::dps_to_prec(30)
    } else {
        PREC
    };
    let mut sizes: Vec<f64> = Vec::new();
    for k in [3u32, 5, 7] {
        let h: Basic = Basic::from_rational(Rat::from_parts(
            Int::from(if right { 1 } else { -1 }),
            dashu_int::UBig::from(10u8).pow(k as usize),
        ));
        let at: Basic = subs(g, x, &a2(point, &h)?)?;
        let Some(value) = numeric_value(&at, prec) else {
            if with_huge_exponentials(&at, prec) {
                sizes.push(f64::INFINITY);
                continue;
            }
            return Ok(false);
        };
        let (re, im) = parts(&value);
        // (a finite value beyond the doubles is an infinite size, as in Python: exp(2/t) at 1/1000)
        if (im != Real::ZERO && !complex_values) || re.repr().is_infinite() || im.repr().is_infinite() {
            return Ok(false);
        }
        let size: f64 = to_f64(&re).hypot(to_f64(&im));
        sizes.push(size * 10f64.powi(-(k as i32)));
    }
    Ok(sizes[0] > 0.0 && sizes[1] >= 0.9 * sizes[0] && sizes[2] >= 0.9 * sizes[1])
}

/// Whether `|g(X)| * |X|` does not shrink as `X` tends to the infinite
/// `end` (`g` free of parameters), as it does for an integrable tail
/// `X**(-p)` with `p > 1`: the integrand is then not integrable there,
/// whatever a quadrature says (`atan(x)/x`). Complex values decide nothing
/// (`_decays_too_slowly`).
fn decays_too_slowly(g: &Basic, x: &Basic, end: &Basic) -> PolyResult<bool> {
    if *end != oo() && *end != neg_oo() {
        return Ok(false);
    }
    let step: i64 = if *end == oo() { 1 } else { -1 };
    let mut sizes: Vec<f64> = Vec::new();
    for k in [3u32, 5, 7] {
        let Some(value) = numeric_value(&subs(g, x, &Basic::int(step * 10i64.pow(k)))?, PREC) else {
            return Ok(false);
        };
        let (re, im) = parts(&value);
        if im != Real::ZERO || re.repr().is_infinite() {
            return Ok(false);
        }
        sizes.push(to_f64(&re).abs() * 10f64.powi(k as i32));
    }
    Ok(sizes[0] > 0.0 && sizes[1] >= 0.9 * sizes[0] && sizes[2] >= 0.9 * sizes[1])
}

/// Whether a number is a product of exponentials `exp(u)`, `u` larger than
/// a machine word, and of factors which are finite and not zero: a value
/// beyond the exponents of the floats of this code (mpmath's have no
/// bound: `exp(2/h**3)` at `h = 10**(-7)`).
fn with_huge_exponentials(e: &Basic, prec: usize) -> bool {
    let mut huge: bool = false;
    for factor in crate::core::expr::factors_of(e) {
        let exponential: bool = factor.is_function(Function::Exp);
        let part: &Basic = if exponential { &factor.args()[0] } else { &factor };
        let Some(value) = numeric_value(part, prec) else {
            return false;
        };
        let (re, im) = parts(&value);
        if exponential {
            if to_f64(&re) < -1e12 {
                return false;
            }
            huge = huge || to_f64(&re) > 1e12;
        } else if re == Real::ZERO && im == Real::ZERO {
            return false;
        }
    }
    huge
}

// -- verification

/// The sample values of the parameters with the roots of linear and
/// quadratic polynomials in radicals (`_sample_values`).
fn sample(symbols: &[Basic], assumptions: &[Basic], rng: &mut PyRandom) -> PolyResult<Option<Values>> {
    let Some(values) = crate::integrals::conditions::sample_values(symbols, assumptions, rng)? else {
        return Ok(None);
    };
    let mut out: Values = Vec::new();
    for (s, v) in values {
        out.push((s, radical_sample(&v)?));
    }
    Ok(Some(out))
}

fn radical_sample(v: &Basic) -> R {
    if !matches!(v.head(), Head::IndexedRoot) {
        return Ok(v.clone());
    }
    let (expr, variable, _) = crate::polys::cad::indexedroot::parts(v);
    let Some(coefficients) = coefficients(expr, variable)? else {
        return Ok(v.clone());
    };
    if coefficients.len() > 3 {
        return Ok(v.clone());
    }
    match crate::polys::roots::radical_form(v)? {
        Some(found) if !found.has(&Basic::atom(Head::ImaginaryUnit)) => Ok(found),
        _ => Ok(v.clone()),
    }
}

/// The coefficients of `q` as a polynomial in `x` by the power, the
/// leading one nonzero (`_coefficients`).
pub fn coefficients(q: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if crate::core::expr::polynomial_like(
        q,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) != Some(true)
    {
        return Ok(None);
    }
    let expanded: Basic = crate::core::function::expand_default(q)?;
    let terms_list: Vec<Basic> = if expanded.is_add() {
        expanded.args().to_vec()
    } else {
        vec![expanded.clone()]
    };
    let mut terms: std::collections::BTreeMap<usize, Basic> = std::collections::BTreeMap::new();
    for term in terms_list {
        let (c, rest) = crate::core::expr::as_independent(&term, x, false)?;
        let k: usize = if rest == Basic::one() {
            0
        } else if rest == *x {
            1
        } else if rest.is_pow()
            && rest.args()[0] == *x
            && rest.args()[1]
                .as_rational()
                .is_some_and(|r| r.is_int() && *r > Rat::ZERO)
        {
            usize::try_from(&crate::numbers::numer(rest.args()[1].as_rational().expect("checked"))).unwrap_or(0)
        } else {
            return Ok(None);
        };
        let old: Basic = terms.get(&k).cloned().unwrap_or_else(Basic::zero);
        terms.insert(k, a2(&old, &c)?);
    }
    let top: usize = terms
        .iter()
        .filter(|(_, c)| **c != Basic::zero())
        .map(|(k, _)| *k)
        .max()
        .unwrap_or(0);
    Ok(Some(
        (0..=top)
            .map(|k| terms.get(&k).cloned().unwrap_or_else(Basic::zero))
            .collect(),
    ))
}

/// Whether `value` at the sample agrees with the quadrature; `None` when
/// its number cannot be trusted or computed (`_agrees`).
fn agrees(value: &Basic, expected: (f64, f64), values: &Values) -> Option<bool> {
    let number: Complex = crate::numeric::reliable_value(value, 20, values)?;
    let (re, im) = parts(&number);
    let ours: (f64, f64) = (to_f64(&re), to_f64(&im));
    // (a number beyond the floats is an infinite one here: not the expected one)
    if cabs64(csub64(ours, expected)) <= 1e-6 * (1.0 + cabs64(expected)) {
        return Some(true);
    }
    refuted_for_good(&xr(value, values).ok()?, &number, expected)
}

/// The verdict on a constant `value` whose number `computed` is not the
/// `expected` one: `Some(false)` when the number has its digits, and the one
/// of a much higher precision where the terms cancel beyond the precision of
/// the first (the bug: `exp(a**3)*(1 - erf(a**(3/2)))` at `a = 11`, where
/// the error function is 1 but for the 579th digit, was an exact 0, and the
/// value of `sqrt(t + a)*exp(-a**2*t)` over `(0, oo)` was refuted); `None`
/// when that one has no digits either (`_refuted_for_good`).
fn refuted_for_good(value: &Basic, computed: &Complex, expected: (f64, f64)) -> Option<bool> {
    if *value == Basic::zero() {
        return Some(false);
    }
    let same = |u: &Complex, v: &Complex| -> bool {
        let (u, v) = (parts(u), parts(v));
        let (size, apart) = (modulus(&u), modulus(&(&u.0 - &v.0, &u.1 - &v.1)));
        let scale: Real = rreal(1 << 30);
        size != Real::ZERO && apart * scale <= size
    };
    let Some(again) = numeric_value(value, 150) else {
        return second_opinion(value, expected, &same);
    };
    if same(&again, computed) {
        return Some(false);
    }
    second_opinion(value, expected, &same)
}

/// The verdict of the numbers of `value` at 4000 and 6000 bits.
fn second_opinion(value: &Basic, expected: (f64, f64), same: &dyn Fn(&Complex, &Complex) -> bool) -> Option<bool> {
    let (first, second) = (numeric_value(value, 4000)?, numeric_value(value, 6000)?);
    if !same(&first, &second) {
        return None;
    }
    let (re, im) = parts(&second);
    let ours: (f64, f64) = (to_f64(&re), to_f64(&im));
    Some(finite64(ours) && cabs64(csub64(ours, expected)) <= 1e-6 * (1.0 + cabs64(expected)))
}

/// The `(value, condition)` pairs of a `Piecewise` (`_pairs`).
pub fn pairs(node: &Basic) -> Vec<(Basic, Basic)> {
    node.args()
        .iter()
        .filter(|p| matches!(p.head(), Head::ExprCondPair))
        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
        .collect()
}

/// The assumptions together with `extra` (`_with`).
pub fn with(assumptions: &[Basic], extra: &[Basic]) -> Vec<Basic> {
    let mut items: Vec<Basic> = extra.to_vec();
    items.extend(assumptions.iter().cloned());
    items
}

/// The regions of the parameters in which each branch of a `Piecewise`
/// value is taken (`_branch_regions`).
pub fn branch_regions(value: &Basic, parameters: &[Basic]) -> PolyResult<Vec<Basic>> {
    Ok(branches(value, parameters)?
        .into_iter()
        .map(|(region, _)| region)
        .collect())
}

/// The regions of [`branch_regions`] with the values of their branches
/// (`_branches`).
fn branches(value: &Basic, parameters: &[Basic]) -> PolyResult<Vec<(Basic, Basic)>> {
    if !has_head(value, &|h| matches!(h, Head::Piecewise)) {
        return Ok(Vec::new());
    }
    let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(value, None)?;
    if !matches!(folded.head(), Head::Piecewise) {
        return Ok(Vec::new());
    }
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    let mut earlier: Vec<Basic> = Vec::new();
    for (branch, condition) in pairs(&folded).into_iter().take(BRANCHES_CHECKED) {
        let mut parts: Vec<Basic> = vec![condition.clone()];
        parts.extend(earlier.iter().map(crate::core::logic::not_));
        let region: Basic = crate::core::logic::and_(&parts);
        // (a branch at isolated values, Eq(y, 1), has no region to sample: its points are checked apart)
        if region.free_symbols().iter().any(|s| parameters.contains(s)) && !isolated(&condition)? {
            found.push((region, branch));
        }
        earlier.push(condition);
    }
    Ok(found)
}

/// Whether [`branches`] lists every branch of the value with a region (no
/// more of them than are checked) (`_every_branch_listed`).
fn every_branch_listed(value: &Basic) -> PolyResult<bool> {
    let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(value, None)?;
    Ok(matches!(folded.head(), Head::Piecewise) && pairs(&folded).len() <= BRANCHES_CHECKED)
}

/// Whether the branch of a value claims something to check: not an
/// unevaluated integral, nor `nan` or an infinity (`_gives_a_value`).
fn gives_a_value(branch: &Basic) -> bool {
    !has_head(branch, &|h| {
        matches!(h, Head::Integral | Head::NaN | Head::ComplexInfinity | Head::Infinity)
    })
}

/// Whether a condition holds at isolated points only (`_isolated`).
fn isolated(condition: &Basic) -> PolyResult<bool> {
    let disjuncts: Vec<Basic> = if matches!(condition.head(), Head::Or) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    for d in disjuncts {
        match crate::special_values::condition_point(&d)? {
            Some(p) if !p.is_empty() => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// Whether `value` agrees with a numerical quadrature of `Integral(f, (x,
/// a, b))` at `samples` random values of the parameters satisfying the
/// assumptions: `Some(false)` when they disagree where the quadrature is
/// trusted, `Some(true)` when they agree, `None` when nothing could be
/// checked (`verify_numerically`).
pub fn verify_numerically(
    value: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    samples: usize,
    inside: &[Basic],
) -> PolyResult<Option<bool>> {
    if has_function(f, &[Function::DiracDelta]) {
        return Ok(None);
    }
    let parameters: Vec<Basic> = parameters_of(f, x, a, b);
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {}, {})", f, a, b));
    let at = |values: &Values| -> PolyResult<Option<(f64, f64)>> {
        let points: Vec<Basic> = inside.iter().map(|p| xr(p, values)).collect::<PolyResult<_>>()?;
        quadrature(&xr(f, values)?, x, &xr(a, values)?, &xr(b, values)?, &points)
    };
    let mut verdict: Option<bool> = None;
    let cases: Vec<(Basic, Basic)> = branches(value, &parameters)?;
    for _ in 0..(if parameters.is_empty() { 1 } else { samples }) {
        let Some(values) = sample(&parameters, assumptions, &mut rng)? else {
            if !cases.is_empty() {
                break;
            }
            return Ok(None);
        };
        let Some(expected) = at(&values)? else {
            continue;
        };
        match agrees(value, expected, &values) {
            None => {
                if !cases.is_empty() {
                    // the sample falls in a branch which claims nothing (the unevaluated integral): the
                    // branches which give a value are checked below, each in its own region
                    break;
                }
                return Ok(None);
            }
            Some(false) => return Ok(Some(false)),
            Some(true) => verdict = Some(true),
        }
    }
    let mut confirmed: usize = 0;
    let mut unconfirmed: usize = 0;
    for (region, branch) in cases {
        let claims: bool = gives_a_value(&branch);
        let mut settled: bool = !claims;
        for _ in 0..BRANCH_SAMPLES {
            let within: Vec<Basic> = with(assumptions, std::slice::from_ref(&region));
            let Some(values) = sample(&parameters, &within, &mut rng)? else {
                // no sample of the region of a branch which gives a value: unless the region is empty the
                // branch is not verified, and a wrong answer is worse than an unevaluated integral (the
                // bug: the branch -(acot(1/sqrt(-a)) + pi/2)/sqrt(-a) of Integral(1/(t**2 - a), (t, 0, 1))
                // for -1 < a < 0 under Abs(arg(-1/a)) < pi, which no sample was found for)
                if claims && crate::integrals::conditions::satisfiable_region(&parameters, &within)? != Some(false) {
                    return Ok(Some(false));
                }
                // (an empty region: nothing to confirm)
                settled = true;
                break;
            };
            let found: Option<bool> = match at(&values)? {
                None => None,
                Some(expected) => agrees(value, expected, &values),
            };
            if found == Some(false) {
                return Ok(Some(false));
            }
            if found == Some(true) {
                if claims {
                    confirmed += 1;
                }
                settled = true;
                break;
            }
        }
        if !settled {
            unconfirmed += 1;
        }
    }
    if verdict.is_none() && confirmed > 0 && unconfirmed == 0 && every_branch_listed(value)? {
        // every branch which gives a value agrees at a sample of its own region, where the samples under the
        // assumptions alone fell in the unevaluated branch and checked nothing
        verdict = Some(true);
    }
    let points = crate::special_values::equality_points(value, &parameters)?;
    for point in points.into_iter().take(BRANCHES_CHECKED) {
        let Some(at_point) = crate::special_values::point_assumptions(&point, assumptions)? else {
            continue;
        };
        let g: Basic = xr(f, &point)?;
        if has_nan_or_zoo(&g) {
            continue;
        }
        let Ok(special) = xr(value, &point) else {
            continue;
        };
        let points: Vec<Basic> = inside.iter().map(|p| xr(p, &point)).collect::<PolyResult<_>>()?;
        let there: Option<bool> =
            verify_numerically(&special, &g, x, &xr(a, &point)?, &xr(b, &point)?, &at_point, 1, &points)?;
        if there == Some(false) {
            return Ok(Some(false));
        }
    }
    // ends with parameters: a sample in each order of the ends (the bug: the antiderivative of 1/sqrt((x - a)*(b -
    // x)) between the ends, I*(log(I*sqrt(a - b)) - log(-I*sqrt(a - b))), is -pi for every a and b, right for a > b
    // alone; the two samples of real a and b were a = b and a > b, and it was the value for a < b too, where the
    // integral is pi)
    if verdict != Some(false)
        && (!a.free_symbols().is_empty() || !b.free_symbols().is_empty())
        && !infinite(a)
        && !infinite(b)
        && real_bounds(a, b)
        && !matches!(value.head(), Head::Piecewise)
    {
        for order in [crate::core::relational::lt(a, b)?, crate::core::relational::gt(a, b)?] {
            if !matches!(order.head(), Head::Relational(_)) {
                continue;
            }
            let Some(values) = sample(&parameters, &with(assumptions, std::slice::from_ref(&order)), &mut rng)? else {
                continue;
            };
            if let Some(expected) = at(&values)? {
                if agrees(value, expected, &values) == Some(false) {
                    return Ok(Some(false));
                }
            }
        }
    }
    Ok(verdict)
}

// -- the helpers of the integrator

thread_local! {
    static COUNTER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A dummy with a name of its own (`_fresh`).
pub fn fresh(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    let n: usize = COUNTER.with(|c| {
        let n = c.get();
        c.set(n + 1);
        n
    });
    crate::core::symbol::Dummy::new(&format!("{}{}", name, n), assumptions).0
}

fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn p2(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn ng(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn rat(p: i64, q: i64) -> Basic {
    Basic::from_rational(crate::numbers::rat(p, q))
}
fn mul_all(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn apply(f: Function, args: &[Basic]) -> R {
    crate::functions::apply_function(f, args)
}
fn unevaluated(f: Function, arg: &Basic) -> Basic {
    Basic::new(Head::Function(f), vec![arg.clone()])
}
fn add_args(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn is_true_b(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanTrue)
}
fn is_false_b(e: &Basic) -> bool {
    matches!(e.head(), Head::BooleanFalse)
}
fn true_b() -> Basic {
    crate::core::logic::true_()
}
fn rel_op(e: &Basic) -> Option<crate::core::basic::RelOp> {
    match e.head() {
        Head::Relational(op) => Some(*op),
        _ => None,
    }
}
fn is_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e)
}
fn integer_of(e: &Basic) -> Option<i64> {
    let r: &Rat = e.as_rational()?;
    if !r.is_int() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(r)).ok()
}
fn rational_of(e: &Basic) -> Option<(i64, i64)> {
    let r: &Rat = e.as_rational()?;
    Some((
        i64::try_from(&crate::numbers::numer(r)).ok()?,
        i64::try_from(&crate::numbers::denom(r)).ok()?,
    ))
}
fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn sorted_by_str(mut v: Vec<Basic>) -> Vec<Basic> {
    v.sort_by_cached_key(|e| e.to_string());
    v
}
fn replace_where(e: &Basic, query: &dyn Fn(&Basic) -> bool, value: &dyn Fn(&Basic) -> R) -> R {
    crate::core::function::replace_where(e, query, value)
}
fn to_float(e: &Basic) -> Option<f64> {
    let v: Complex = numeric_value(e, 53)?;
    let (re, im) = parts(&v);
    if im != Real::ZERO {
        return None;
    }
    Some(to_f64(&re))
}
fn has_any_function(e: &Basic, fs: &[Function]) -> bool {
    has_function(e, fs)
}
const TRIGONOMETRIC: [Function; 6] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
];
const HYPERBOLIC: [Function; 6] = [
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
];
const INVERSE_HYPERBOLIC: [Function; 6] = [
    Function::Asinh,
    Function::Acosh,
    Function::Atanh,
    Function::Acoth,
    Function::Asech,
    Function::Acsch,
];

/// Whether `f` has a trigonometric function (`_has_trigonometric`).
pub fn has_trigonometric(f: &Basic) -> bool {
    has_any_function(f, &TRIGONOMETRIC)
}

/// `value`, an antiderivative at an endpoint, with its powers `0**e` of an exponent which
/// is not a number written `0`, and the condition `re(e) > 0` under which `x**e` tends to
/// `0` there (MH3 of sympy/sympy#32173, known bugs batch 39: the integral of `x**(s -
/// 1)*exp(x)` over `(0, 1)` was `-0**s*hyper((s,), (s + 1,), 0)/s + hyper((s,), (s + 1,),
/// 1)/s` under `Ne(s, floor(s)) | (re(s) > -1)`, which takes in the divergent `re(s) <= 0`):
/// `1 + 0**s` is `(1, re(s) > 0)` (`_powers_of_zero`).
pub fn powers_of_zero(value: &Basic) -> PolyResult<(Basic, Basic)> {
    let powers: Vec<Basic> = value.atoms(Some(&|n: &Basic| {
        n.is_pow() && n.args()[0] == Basic::zero() && !is_number(&n.args()[1])
    }));
    let rule: Rules = powers.iter().map(|node| (node.clone(), Basic::zero())).collect();
    let changed: Basic = crate::core::subs::subs_mapping(value, &rule)?;
    let mut conditions: Vec<Basic> = Vec::new();
    for node in &powers {
        let real_part: Basic = crate::functions::elementary::complexes::re(&node.args()[1])?;
        conditions.push(crate::core::relational::gt(&real_part, &Basic::zero())?);
    }
    Ok((changed, crate::core::logic::and_(&conditions)))
}

/// `F` at an endpoint: its value when finite there, the limit from
/// inside the range otherwise (`_endpoint`).
pub fn endpoint(big_f: &Basic, x: &Basic, point: &Basic, direction: &str) -> PolyResult<Option<Basic>> {
    let bad = |v: &Basic| {
        has_head(v, &|h| {
            matches!(
                h,
                Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
            )
        })
    };
    let mut big_f: Basic = big_f.clone();
    if !infinite(point) {
        let value: Basic = subs(&big_f, x, point)?;
        if !bad(&value) {
            return Ok(Some(value));
        }
    } else {
        // a delta function of a polynomial in x is 0 beyond its last zero (the limit of DiracDelta(t - 1) at oo was not
        // found, and the Laplace integral of DiracDelta(t - 1, 1), u*exp(-u), stayed unevaluated: known bugs batch 39)
        let vanishing = |n: &Basic| {
            n.is_function(Function::DiracDelta) && n.args()[0].has(x) && integrands::is_polynomial(&n.args()[0], x)
        };
        let far: Vec<(Basic, Basic)> = big_f
            .atoms(Some(&vanishing))
            .into_iter()
            .map(|n| (n, Basic::zero()))
            .collect();
        if !far.is_empty() {
            big_f = xr(&big_f, &far)?;
        }
    }
    let dir: &str = if infinite(point) || is(point, Predicate::extended_real) != Some(true) {
        "+"
    } else {
        direction
    };
    let value: Basic = crate::core::limits::limit(&big_f, x, point, dir)?;
    if matches!(value.head(), Head::Limit) || has_nan_or_zoo(&value) {
        return Ok(None);
    }
    Ok(Some(value))
}

const NOWHERE_POINTS: usize = 8;
const OUTSIDE_SAMPLES: usize = 2;

fn random_values(symbols: &[Basic], rng: &mut PyRandom) -> Values {
    symbols
        .iter()
        .map(|s| {
            let sign: i64 = if rng.randbelow(2) == 0 { -1 } else { 1 };
            let p: i64 = sign * rng.randint(1, 19);
            let q: i64 = rng.randint(1, 4);
            (s.clone(), rat(p, q))
        })
        .collect()
}

fn facts_hold(facts: &[Basic], values: &Values, plain: &[(Basic, Basic)]) -> PolyResult<bool> {
    let at: Values = values
        .iter()
        .map(|(s, v)| {
            let key: Basic = plain
                .iter()
                .find(|(k, _)| k == s)
                .map(|(_, p)| p.clone())
                .unwrap_or_else(|| s.clone());
            (key, v.clone())
        })
        .collect();
    for fact in facts {
        if !is_true_b(&xr(fact, &at)?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `condition` is false at random real points satisfying the
/// assumptions, at `_NOWHERE_POINTS` of them at least (`_holds_nowhere`).
pub fn holds_nowhere(condition: &Basic, symbols: &[Basic], assumptions: &[Basic]) -> PolyResult<bool> {
    if is_true_b(condition) || symbols.is_empty() {
        return Ok(false);
    }
    let plain = crate::integrals::conditions::plain_symbols(symbols);
    let facts: Vec<Basic> = crate::integrals::conditions::with_symbol_facts(assumptions, symbols, &plain)?;
    let mut rng: PyRandom = PyRandom::from_string(&condition.to_string());
    let mut tested: usize = 0;
    for _ in 0..4 * NOWHERE_POINTS {
        let values: Values = random_values(symbols, &mut rng);
        if !facts_hold(&facts, &values, &plain)? {
            continue;
        }
        if !is_false_b(&xr(condition, &values)?) {
            return Ok(false);
        }
        tested += 1;
    }
    Ok(tested >= NOWHERE_POINTS)
}

/// Whether `value` agrees with the quadrature at random samples where
/// `condition` is false (`_holds_outside`).
pub fn holds_outside(
    value: &Basic,
    condition: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    let parameters: Vec<Basic> = parameters_of(f, x, a, b);
    if parameters.is_empty() {
        return Ok(true);
    }
    let plain = crate::integrals::conditions::plain_symbols(&parameters);
    let facts: Vec<Basic> = crate::integrals::conditions::with_symbol_facts(assumptions, &parameters, &plain)?;
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {})", f, condition));
    let mut checked: usize = 0;
    for _ in 0..4 * NOWHERE_POINTS {
        let values: Values = random_values(&parameters, &mut rng);
        let outside: bool = match (facts_hold(&facts, &values, &plain), xr(condition, &values)) {
            (Ok(true), Ok(c)) => is_false_b(&c),
            (Err(e), _) | (_, Err(e)) if matches!(e, crate::error::PolyError::Type(_)) => false,
            (Err(e), _) | (_, Err(e)) => return Err(e),
            _ => false,
        };
        if !outside {
            continue;
        }
        let expected = quadrature(&xr(f, &values)?, x, &xr(a, &values)?, &xr(b, &values)?, &[])?;
        match expected {
            None => return Ok(false),
            Some(e) if agrees(value, e, &values) == Some(false) => return Ok(false),
            _ => {}
        }
        checked += 1;
        if checked >= OUTSIDE_SAMPLES {
            break;
        }
    }
    Ok(true)
}

/// The points without repetitions, in their order (`_distinct`).
pub fn distinct(points: &[Basic]) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for p in points {
        if !found.contains(p) {
            found.push(p.clone());
        }
    }
    found
}

/// The zeros of a polynomial `u` in `x` with parameters in its
/// coefficients which can be real, on the whole line: by the formulas for a
/// linear or quadratic one with a numeric leading coefficient, by the
/// solver without the bounds of the range otherwise; `None` when `u` is not
/// such a polynomial or its zeros are not listed
/// (`_parametric_polynomial_zeros`: under the bounds the solver only answers
/// a `ConditionSet` on them, after seconds spent on their position against
/// the range).
fn parametric_polynomial_zeros(u: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if u.free_symbols().iter().all(|s| s == x) || !u.has(x) {
        return Ok(None);
    }
    let Some(found_coefficients) = coefficients(u, x)? else {
        return Ok(None);
    };
    let mut points: Option<Vec<Basic>> = None;
    let n: usize = found_coefficients.len();
    let last: &Basic = &found_coefficients[n - 1];
    if (n == 2 || n == 3) && last.is_number_node() && last.as_rational().is_some() {
        let roots = (|| -> PolyResult<Vec<Basic>> {
            let p = crate::polys::polytools::Poly::new(u, std::slice::from_ref(x))?;
            if n == 2 {
                crate::polys::polyroots::roots_linear(&p)
            } else {
                crate::polys::polyroots::roots_quadratic(&p)
            }
        })();
        points = match roots {
            Ok(found) => Some(found),
            Err(PolyError::TimeLimit(m)) => return Err(PolyError::TimeLimit(m)),
            Err(_) => None,
        };
    }
    let points: Vec<Basic> = match points {
        Some(points) => points,
        None => {
            let reals: Basic = crate::sets::sets::reals();
            let found = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                crate::assumptions::solve::solve(
                    std::slice::from_ref(u),
                    Some(std::slice::from_ref(x)),
                    &[],
                    Some(&reals),
                    false,
                )
            });
            let found = match found {
                Ok(found) => found,
                Err(PolyError::TimeLimit(m)) => return Err(PolyError::TimeLimit(m)),
                Err(PolyError::Value(_)) | Err(PolyError::Type(_)) => return Ok(None),
                Err(e) => return Err(e),
            };
            // (with the solutions which are real at some values of the parameters only, in an intersection
            // with the reals or under a condition on the parameters)
            let Some(found) = found else {
                return Ok(None);
            };
            let Some(points) = crate::integrals::antiderivative::real_candidates(&found, x) else {
                return Ok(None);
            };
            points
        }
    };
    let mut kept: Vec<Basic> = Vec::new();
    for point in points {
        if !complex_for_real_parameters(&point)? {
            kept.push(point);
        }
    }
    Ok(Some(kept))
}

/// The candidate singularities of `f` on `(a, b)` (`_singular_points`).
pub fn singular_points(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut bounds: Vec<Basic> = Vec::new();
    if *a != neg_oo() {
        bounds.push(crate::core::relational::gt(x, a)?);
    }
    if *b != oo() {
        bounds.push(crate::core::relational::lt(x, b)?);
    }
    // the zeros of sin(w*x + c) and cos(w*x + c) on a numeric range enumerated: the native signs of the solver
    // spent seconds on them
    let zeros = |u: &Basic| -> PolyResult<Option<Vec<Basic>>> {
        match trigonometric_zeros(u, x, a, b)? {
            None => parametric_polynomial_zeros(u, x),
            found => Ok(found),
        }
    };
    let mut found = crate::integrals::antiderivative::singularities(f, x, &bounds, Some(&zeros))?;
    if found.is_none() {
        let Some(all) = crate::integrals::antiderivative::singularities(f, x, &[], None)? else {
            return Ok(None);
        };
        let mut kept: Vec<Basic> = Vec::new();
        for p in all {
            if !complex_for_real_parameters(&p)? {
                kept.push(p);
            }
        }
        found = Some(kept);
    }
    let points: Vec<Basic> = found
        .expect("found")
        .iter()
        .map(real_odd_roots)
        .collect::<PolyResult<_>>()?;
    Ok(Some(distinct(&points)))
}

fn real_symbols_rule(p: &Basic) -> Values {
    sorted_symbols(p.free_symbols())
        .into_iter()
        .map(|s| {
            let name: String = s.to_string();
            (s, fresh(&name, &[(Predicate::real, true)]))
        })
        .collect()
}

/// Whether `p` has the imaginary unit and is not known real for real
/// symbols (`_complex_for_real_parameters`).
pub fn complex_for_real_parameters(p: &Basic) -> PolyResult<bool> {
    if !p.has(&Basic::atom(Head::ImaginaryUnit)) {
        return Ok(false);
    }
    Ok(is(&xr(p, &real_symbols_rule(p))?, Predicate::extended_real) != Some(true))
}

/// Whether `p` is real once its symbols are taken real
/// (`_real_for_real_parameters`).
pub fn real_for_real_parameters(p: &Basic) -> PolyResult<bool> {
    Ok(is(&xr(p, &real_symbols_rule(p))?, Predicate::extended_real) == Some(true))
}

/// The points of a set of zeros on the range (`_candidate_points`).
pub fn candidate_points(found: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: Basic = found.clone();
    if matches!(found.head(), Head::Intersection) && found.args().len() == 2 {
        let finite: Vec<&Basic> = found
            .args()
            .iter()
            .filter(|p| matches!(p.head(), Head::FiniteSet))
            .collect();
        let intervals: usize = found
            .args()
            .iter()
            .filter(|p| matches!(p.head(), Head::Interval))
            .count();
        if finite.len() == 1 && intervals == 1 {
            found = finite[0].clone();
        }
    }
    if crate::integrals::antiderivative::at_fixed_parameters(&found, x) {
        // (the case of the solver in which the leading coefficient vanishes: the candidates are those
        // of the other values of the parameters)
        return Ok(Some(Vec::new()));
    }
    if matches!(found.head(), Head::ConditionSet) && !found.args()[1].free_symbols().contains(x) {
        // a set under a condition on the parameters, ConditionSet(x, (c > 0) & (c - 1 < 0), {c}) (the
        // answer of the solver for a zero c on (0, 1): the bounds at the candidate; the placement finds
        // the cases of the position again, with the points on the endpoints)
        return candidate_points(&found.args()[2], x, a, b);
    }
    if matches!(found.head(), Head::ConditionSet) && matches!(found.args()[2].head(), Head::FiniteSet) {
        let mut free: BTreeSet<Basic> = found.args()[1].free_symbols();
        free.remove(x);
        for s in a.free_symbols().union(&b.free_symbols()) {
            free.remove(s);
        }
        if free.is_empty() {
            found = found.args()[2].clone();
        }
    }
    if matches!(found.head(), Head::Union) {
        let mut points: Vec<Basic> = Vec::new();
        for part in found.args() {
            let Some(listed) = candidate_points(part, x, a, b)? else {
                return Ok(None);
            };
            for p in listed {
                if !points.contains(&p) {
                    points.push(p);
                }
            }
        }
        return Ok(Some(points));
    }
    if matches!(found.head(), Head::FiniteSet) {
        return Ok(Some(
            found.args().iter().map(real_odd_roots).collect::<PolyResult<_>>()?,
        ));
    }
    if matches!(found.head(), Head::EmptySet) {
        return Ok(Some(Vec::new()));
    }
    Ok(None)
}

/// The point with every real odd root `Abs(w)**(1/n)*sign(w)` of a
/// perfect power `w = v**n` written `v` (`_real_odd_roots`).
pub fn real_odd_roots(p: &Basic) -> R {
    fn root(node: &Basic) -> PolyResult<Option<Basic>> {
        if !node.is_mul() {
            return Ok(None);
        }
        let factors: Vec<Basic> = node.args().to_vec();
        let signs: Vec<&Basic> = factors.iter().filter(|f| f.is_function(Function::Sign)).collect();
        for power in &factors {
            if !(power.is_pow() && power.args()[0].is_function(Function::Abs)) {
                continue;
            }
            let Some((pn, q)) = rational_of(&power.args()[1]) else {
                continue;
            };
            if !(pn == 1 && q % 2 == 1) {
                continue;
            }
            let w: Basic = power.args()[0].args()[0].clone();
            let sign_w: Basic = apply(Function::Sign, std::slice::from_ref(&w))?;
            if !signs.contains(&&sign_w) {
                continue;
            }
            for s in [Basic::one(), int(-1)] {
                let v: Basic = crate::simplify::powsimp::powdenest(&p2(&m2(&s, &w)?, &rat(1, q))?, true, false)?;
                let pows: Vec<Basic> = v.atoms(Some(&|n: &Basic| n.is_pow()));
                if pows.is_empty() || pows.iter().all(|e| is(&e.args()[1], Predicate::integer) == Some(true)) {
                    let mut rest: Vec<Basic> = vec![m2(&s, &v)?];
                    rest.extend(factors.iter().filter(|f| *f != power && **f != sign_w).cloned());
                    return Ok(Some(mul_all(&rest)?));
                }
            }
        }
        Ok(None)
    }
    replace_where(p, &|node: &Basic| matches!(root(node), Ok(Some(_))), &|node: &Basic| {
        Ok(root(node)?.unwrap_or_else(|| node.clone()))
    })
}

/// Whether `e` is built from `x` by sums, products, powers with nonnegative
/// integer exponents, `exp`, `sin`, `cos`, `sinh` and `cosh` (an entire
/// function of `x`) (`_entire_in`).
pub fn entire_in(e: &Basic, x: &Basic) -> bool {
    if e == x || !e.has(x) {
        return true;
    }
    let all = |args: &[Basic]| args.iter().all(|t| crate::core::expr::is_expr(t) && entire_in(t, x));
    match e.head() {
        Head::Add | Head::Mul => all(e.args()),
        Head::Pow => {
            let exponent: &Basic = &e.args()[1];
            crate::core::expr::is_integer_class(exponent)
                && is(exponent, Predicate::nonnegative) == Some(true)
                && entire_in(&e.args()[0], x)
        }
        Head::Function(Function::Exp | Function::Sin | Function::Cos | Function::Sinh | Function::Cosh) => {
            all(e.args())
        }
        _ => false,
    }
}

/// Whether `f`, written `N/D` in lowest terms with `D` a polynomial in `x`
/// and `N` an entire function ([`entire_in`]), has a point of `inside` at which
/// `D` is zero and `N` is not identically zero as an expression of the
/// parameters: a pole at which `|f|` is of the order of `1/|x - s|` or more,
/// which no integral over a range around it survives but at the zeros of
/// `N(s)`, a set of lower dimension (`x*sin(a*x)/(x**2 - b**2)` at `x = b`,
/// where `N` is `b*sin(a*b)`). With `simple`, a simple pole only (`D'(s)` not
/// identically zero), whose sides diverge with opposite signs: the integral has
/// no signed infinite value either. `false` when this is not decided
/// (`_pole_of_an_entire_quotient`).
pub fn pole_of_an_entire_quotient(f: &Basic, x: &Basic, inside: &[Basic], simple: bool) -> PolyResult<bool> {
    use crate::core::expr::{as_numer_denom, polynomial_like, PolynomialKind};
    let cancel = |e: &Basic| -> R { crate::polys::polytools::cancel(e, &[]) };
    if inside.is_empty() {
        return Ok(false);
    }
    let (numerator, denominator) = match cancel(f).and_then(|quotient| as_numer_denom(&quotient)) {
        Ok(found) => found,
        Err(e) if caught(&e, true) => return Ok(false),
        Err(e) => return Err(e),
    };
    if !denominator.has(x)
        || polynomial_like(&denominator, std::slice::from_ref(x), PolynomialKind::Polynomial) != Some(true)
        || !entire_in(&numerator, x)
    {
        return Ok(false);
    }
    let vanishes = |e: &Basic, s: &Basic| -> PolyResult<bool> { Ok(cancel(&subs(e, x, s)?)? == Basic::zero()) };
    let pole = |s: &Basic| -> PolyResult<bool> {
        if !vanishes(&denominator, s)? || vanishes(&numerator, s)? {
            return Ok(false);
        }
        let slope: Basic = crate::core::function::diff(&denominator, &[(x.clone(), 1)])?;
        Ok(!(simple && vanishes(&slope, s)?))
    };
    for s in inside {
        if s.has(x) || is(s, Predicate::finite) == Some(false) {
            continue;
        }
        match pole(s) {
            Ok(true) => return Ok(true),
            Ok(false) => {}
            Err(e) if caught(&e, true) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(false)
}

/// The positions of the point `s` against the endpoints of `(a, b)`
/// (`_positions`).
pub fn positions(s: &Basic, a: &Basic, b: &Basic, singular: bool) -> PolyResult<Vec<(Basic, i32)>> {
    use crate::core::relational as rl;
    let below_a: Basic = if singular { rl::lt(s, a)? } else { rl::le(s, a)? };
    let below_b: Basic = if singular { rl::lt(s, b)? } else { rl::le(s, b)? };
    let above_a: Basic = if singular { rl::gt(s, a)? } else { rl::ge(s, a)? };
    let above_b: Basic = if singular { rl::gt(s, b)? } else { rl::ge(s, b)? };
    let and = |v: Vec<Basic>| crate::core::logic::and_(&v);
    let mut found: Vec<(Basic, i32)> = Vec::new();
    if *a != neg_oo() {
        found.push((and(vec![below_a, if *b == oo() { true_b() } else { below_b }]), 0));
    }
    if *b != oo() {
        found.push((and(vec![if *a == neg_oo() { true_b() } else { above_a }, above_b]), 0));
    }
    found.push((
        and(vec![
            if *a == neg_oo() { true_b() } else { rl::gt(s, a)? },
            if *b == oo() { true_b() } else { rl::lt(s, b)? },
        ]),
        1,
    ));
    if *a != neg_oo() && *b != oo() {
        found.push((and(vec![rl::lt(s, a)?, rl::gt(s, b)?]), -1));
    }
    found
        .into_iter()
        .map(|(c, p)| Ok((canonical_relations(&c)?, p)))
        .collect()
}

/// The condition with a closed linear bound made strict where `value` is
/// not defined on it (`_strict_where_undefined`).
pub fn strict_where_undefined(condition: &Basic, value: &Basic) -> R {
    use crate::core::basic::RelOp;
    let mut replacements: HashMap<Basic, Basic> = HashMap::new();
    for atom in condition.atoms(Some(&|n: &Basic| matches!(rel_op(n), Some(RelOp::Le | RelOp::Ge)))) {
        let (lhs, rhs) = (&atom.args()[0], &atom.args()[1]);
        let difference: Basic = s2(lhs, rhs)?;
        let symbols: Vec<Basic> = sorted_symbols(difference.free_symbols());
        if symbols.len() != 1 {
            continue;
        }
        let Some(cs) = coefficients(&difference, &symbols[0])? else {
            continue;
        };
        if cs.len() != 2 {
            continue;
        }
        let point: Basic = ng(&d2(&cs[0], &cs[1])?)?;
        let at: Basic = subs(value, &symbols[0], &point)?;
        if has_head(&at, &|h| {
            matches!(
                h,
                Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
            )
        }) {
            let strict: Basic = if rel_op(&atom) == Some(RelOp::Le) {
                crate::core::relational::lt(lhs, rhs)?
            } else {
                crate::core::relational::gt(lhs, rhs)?
            };
            replacements.insert(atom.clone(), strict);
        }
    }
    if replacements.is_empty() {
        return Ok(condition.clone());
    }
    crate::core::function::xreplace_evaluated(condition, &replacements)
}

/// The disjunction of two relations between the same sides as one
/// relation (`_union_of_relations`).
fn union_of_relations(r: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::basic::RelOp::*;
    if r.args() != s.args() {
        return Ok(None);
    }
    let (Some(p), Some(q)) = (rel_op(r), rel_op(s)) else {
        return Ok(None);
    };
    let kinds = |x: crate::core::basic::RelOp, y: crate::core::basic::RelOp| (p == x && q == y) || (p == y && q == x);
    let (lhs, rhs) = (&r.args()[0], &r.args()[1]);
    if kinds(Lt, Gt) {
        return Ok(Some(crate::core::relational::ne(lhs, rhs)?));
    }
    if kinds(Le, Gt) || kinds(Lt, Ge) || kinds(Le, Ge) || kinds(Eq, Ne) {
        return Ok(Some(true_b()));
    }
    if kinds(Lt, Eq) {
        return Ok(Some(crate::core::relational::le(lhs, rhs)?));
    }
    if kinds(Gt, Eq) {
        return Ok(Some(crate::core::relational::ge(lhs, rhs)?));
    }
    Ok(None)
}

/// A disjunction of conjunctions of relations with the disjuncts which
/// differ in one relation merged (`_merged_disjunction`).
pub fn merged_disjunction(condition: &Basic) -> R {
    if !matches!(condition.head(), Head::Or) {
        return Ok(condition.clone());
    }
    let mut terms: Vec<BTreeSet<Basic>> = condition
        .args()
        .iter()
        .map(|d| {
            if matches!(d.head(), Head::And) {
                d.args().iter().cloned().collect()
            } else {
                std::iter::once(d.clone()).collect()
            }
        })
        .collect();
    let mut changed: bool = true;
    while changed && terms.len() > 1 {
        changed = false;
        'outer: for i in 0..terms.len() {
            for j in 0..terms.len() {
                if i == j {
                    continue;
                }
                if terms[i].is_subset(&terms[j]) {
                    terms.remove(j);
                    changed = true;
                    break 'outer;
                }
                let only_i: Vec<&Basic> = terms[i].difference(&terms[j]).collect();
                let only_j: Vec<&Basic> = terms[j].difference(&terms[i]).collect();
                if only_i.len() != 1 || only_j.len() != 1 {
                    continue;
                }
                let (r, s) = (only_i[0], only_j[0]);
                if rel_op(r).is_none() || rel_op(s).is_none() {
                    continue;
                }
                let Some(union) = union_of_relations(r, s)? else {
                    continue;
                };
                let mut merged: BTreeSet<Basic> = terms[i].intersection(&terms[j]).cloned().collect();
                if !is_true_b(&union) {
                    merged.insert(union);
                }
                let mut next: Vec<BTreeSet<Basic>> = terms
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != i && *k != j)
                    .map(|(_, t)| t.clone())
                    .collect();
                next.push(merged);
                terms = next;
                changed = true;
                break 'outer;
            }
        }
    }
    if terms.iter().any(|t| t.is_empty()) {
        return Ok(true_b());
    }
    let disjuncts: Vec<Basic> = terms
        .iter()
        .map(|t| crate::core::logic::and_(&sorted_by_str(t.iter().cloned().collect())))
        .collect();
    Ok(crate::core::logic::or_(&disjuncts))
}

/// The relations of a condition in their canonical form
/// (`_canonical_relations`).
pub fn canonical_relations(condition: &Basic) -> R {
    replace_where(condition, &|n: &Basic| rel_op(n).is_some(), &|n: &Basic| {
        crate::core::relational::canonical(n)
    })
}

/// Whether `e` has an unevaluated integral (`is_unevaluated`).
pub fn is_unevaluated(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::Integral | Head::NonElementaryIntegral))
}

/// A result of `integrate` as a conditional value (`_from_integrate`).
pub fn from_integrate(value: &Basic, x: &Basic) -> Option<crate::integrals::conditions::ConditionalValue> {
    use crate::integrals::conditions::ConditionalValue;
    if is_unevaluated(value) {
        if matches!(value.head(), Head::Piecewise) && value.args().len() == 2 {
            let (first, condition) = pairs(value).into_iter().next()?;
            if !is_unevaluated(&first) && !condition.has(x) {
                return Some(ConditionalValue::new(first, condition));
            }
        }
        return None;
    }
    if value.has(x) {
        return None;
    }
    Some(ConditionalValue::new(value.clone(), true_b()))
}

/// The integrand in the forms the Mellin table reads (`_forms`).
pub fn forms(g: &Basic, t: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let _ = t;
    let mut found: Vec<Basic> = vec![g.clone()];
    let mut add_form = |e: Basic| {
        if !found.contains(&e) {
            found.push(e);
        }
    };
    let mut hints = crate::core::function::Hints::DEFAULT;
    hints.power_exp = false;
    add_form(combined_exponentials(
        &crate::core::function::expand_with_hints(g, Some(&hints), None)?,
        None,
    )?);
    add_form(denest(g, assumptions)?);
    if has_any_function(g, &[Function::Sin, Function::Cos]) {
        add_form(expand(&crate::simplify::fu::tr8(g, true)?)?);
    }
    let hints_r = crate::core::rewriting::RewriteHints::default();
    if has_any_function(g, &HYPERBOLIC) {
        add_form(expand(&crate::core::rewriting::rewrite(g, &[], "exp", &hints_r)?)?);
    }
    if has_any_function(g, &[Function::Exp]) {
        add_form(crate::polys::polytools::cancel(g, &[])?);
    }
    if has_any_function(g, &INVERSE_HYPERBOLIC) {
        let rewritten: Basic = expand(&crate::core::rewriting::rewrite(g, &[], "log", &hints_r)?)?;
        add_form(rewritten.clone());
        add_form(crate::core::function::expand_log(&rewritten, true, true, false)?);
    }
    let orthogonal: bool = has_head(g, &|h| {
        matches!(
            h,
            Head::Function(
                Function::Jacobi
                    | Function::Gegenbauer
                    | Function::ChebyshevT
                    | Function::ChebyshevU
                    | Function::Legendre
                    | Function::AssocLegendre
                    | Function::Hermite
                    | Function::HermiteProb
                    | Function::Laguerre
                    | Function::AssocLaguerre
            )
        )
    });
    if orthogonal {
        add_form(expand(&crate::functions::expand_func::expand_func(g, true)?)?);
        let laguerre: Basic = replace_where(
            g,
            &|n: &Basic| n.is_function(Function::Laguerre) && integer_of(&n.args()[0]).is_none(),
            &|n: &Basic| {
                let (k, u) = (&n.args()[0], &n.args()[1]);
                m2(
                    &apply(Function::Exp, std::slice::from_ref(u))?,
                    &crate::functions::special::hyper::hyper(&[a2(k, &Basic::one())?], &[Basic::one()], &ng(u)?)?,
                )
            },
        )?;
        add_form(combined_exponentials(&laguerre, None)?);
        if has_any_function(g, &[Function::Hermite]) {
            let hermite: Basic = replace_where(
                g,
                &|n: &Basic| n.is_function(Function::Hermite) && integer_of(&n.args()[0]).is_none(),
                &|n: &Basic| hermite_as_kummer(n, assumptions),
            )?;
            add_form(combined_exponentials(&hermite, None)?);
        }
    }
    Ok(found)
}

/// A number with a root of higher order written through the square roots
/// it contains when it is such a combination, checked to 50 digits
/// (`_simplest_root`): `(sqrt(5) - 2)**(1/3)` is `(sqrt(5) - 1)/2`.
pub fn simplest_root(e: &Basic) -> R {
    if !is_number(e) || !e.preorder().iter().any(|n| n.is_pow()) {
        return Ok(e.clone());
    }
    let pows: Vec<Basic> = e.atoms(Some(&|n: &Basic| n.is_pow()));
    let square_roots: Vec<Basic> = pows
        .iter()
        .filter(|n| n.args()[1] == Basic::half() && integer_of(&n.args()[0]).is_some())
        .cloned()
        .collect();
    let is_higher = |n: &Basic| n.is_pow() && rational_of(&n.args()[1]).is_some_and(|(_, q)| q > 2);
    let higher: Vec<Basic> = pows.iter().filter(|n| is_higher(n)).cloned().collect();
    if higher.is_empty() || square_roots.is_empty() {
        return Ok(e.clone());
    }
    let candidate: Basic =
        match crate::simplify::nsimplify::nsimplify(e, &square_roots, Some(1e-30), true, None, "base10") {
            Ok(c) => c,
            Err(
                crate::error::PolyError::Type(_)
                | crate::error::PolyError::Value(_)
                | crate::error::PolyError::Recursion(_)
                | crate::error::PolyError::ZeroDivision(_),
            ) => return Ok(e.clone()),
            Err(other) => return Err(other),
        };
    if higher.iter().any(|h| candidate.has(h)) || candidate.preorder().iter().any(is_higher) {
        return Ok(e.clone());
    }
    let Some(difference) = crate::numeric::reliable_value(&crate::core::add::sub(&candidate, e)?, 50, &[]) else {
        return Ok(e.clone());
    };
    let (re, im) = crate::core::evalf::parts(&difference);
    let prec: usize = crate::numeric::dps_to_prec(60);
    let re: Real = re.with_precision(prec).value();
    let im: Real = im.with_precision(prec).value();
    let modulus: Real = (&re * &re + &im * &im).sqrt();
    let bound: Real = crate::core::evalf::real_rat(&Rat::from(1u8), prec)
        / crate::core::evalf::real_int(&crate::numbers::Int::from(10u8).pow(45), prec);
    if modulus < bound {
        return Ok(candidate);
    }
    Ok(e.clone())
}

/// Whether `log(x)` sits inside another function or a denominator
/// (`_logarithm_inside`).
pub fn logarithm_inside(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let logarithms: [Basic; 2] = [log(x)?, log(&d2(&Basic::one(), x)?)?];
    for node in f.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Function(_) | Head::Undefined(_))
    })) {
        if logarithms.iter().any(|l| node.has(l)) && !logarithms.contains(&node) {
            return Ok(true);
        }
    }
    for node in f.atoms(Some(&|n: &Basic| n.is_pow())) {
        let exponent: &Basic = &node.args()[1];
        if logarithms.contains(&node.args()[0])
            && (yes(exponent, Predicate::negative) || is(exponent, Predicate::integer) == Some(false))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

/// `zeta(s)` replaced by its Laurent expansion about 1 to the second
/// order (`_zeta_about_one`).
pub fn zeta_about_one(e: &Basic, s: &Basic) -> R {
    let sm1: Basic = s2(s, &Basic::one())?;
    let mut expansion: Basic = d2(&Basic::one(), &sm1)?;
    for n in 0..3i64 {
        let term: Basic = d2(
            &m2(
                &m2(
                    &p2(&int(-1), &int(n))?,
                    &crate::functions::special::zeta_functions::stieltjes(&int(n), None)?,
                )?,
                &p2(&sm1, &int(n))?,
            )?,
            &apply(Function::Factorial, &[int(n)])?,
        )?;
        expansion = a2(&expansion, &term)?;
    }
    replace_where(
        e,
        &|n: &Basic| n.is_function(Function::Zeta) && n.args() == std::slice::from_ref(s),
        &|_| Ok(expansion.clone()),
    )
}

/// The signed infinity to which the integral of `f`, a rational function of `x` with
/// rational coefficients, diverges at `end` from the `side` ('+' or '-'), where `end` is a
/// pole of it given as a `CRootOf` or an `IndexedRoot`; `None` for another integrand or
/// point. The series of `f` there does not see the zero `M(end)` of the minimal polynomial
/// `M` of `end`, so the leading term was not found and the divergent integral of `1/(x**3 -
/// 3*x + 1)` over `(0, 1)` (a pole at a root of the casus irreducibilis) was not recognised
/// (sympy/sympy#32193 RT3). Exactly: with `f = N/D` in lowest terms and `D = M**m*R`, `M` not
/// dividing `R`, `f` is `c*(x - end)**(-m)` near `end` with `c = N(end)/(M'(end)**m*R(end))`, a
/// nonzero algebraic number whose sign its value decides (`_rational_pole_divergence`).
pub fn rational_pole_divergence(f: &Basic, x: &Basic, end: &Basic, side: &str) -> PolyResult<Option<Basic>> {
    use crate::polys::polytools::{cancel, Poly, PolyOrExpr};
    let free = f.free_symbols();
    if !matches!(end.head(), Head::IndexedRoot | Head::ComplexRootOf(_))
        || !matches!(side, "+" | "-")
        || free.len() != 1
        || !free.contains(x)
    {
        return Ok(None);
    }
    let Some((minimal, _)) = crate::polys::roots::polynomial_root(end)? else {
        return Ok(None);
    };
    let leading = || -> PolyResult<Option<(Basic, i64)>> {
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&cancel(f, &[])?)?;
        let gens: &[Basic] = std::slice::from_ref(x);
        let (n, mut d) = (Poly::new(&numerator, gens)?, Poly::new(&denominator, gens)?);
        let m_: Poly = Poly::new(&xr(&minimal.as_expr()?, &[(minimal.gens[0].clone(), x.clone())])?, gens)?;
        if !n.domain.is_numerical() || !d.domain.is_numerical() || m_.degree(0)? < 1 {
            return Ok(None);
        }
        if !d.rem(&m_)?.is_zero() {
            return Ok(None);
        }
        let mut m: i64 = 0;
        while d.rem(&m_)?.is_zero() {
            d = d.quo(&m_)?;
            m += 1;
        }
        let mut values: Vec<Basic> = Vec::new();
        for polynomial in [&n, &m_.diff(0), &d] {
            match polynomial.eval(0, end)? {
                PolyOrExpr::Expr(at) => values.push(at),
                PolyOrExpr::Poly(_) => return Ok(None),
            }
        }
        let below: Basic = m2(&p2(&values[1], &int(m))?, &values[2])?;
        Ok(Some((d2(&values[0], &below)?, m)))
    };
    let Some((c, m)) = parameter_cases::soft(leading())?.flatten() else {
        return Ok(None);
    };
    let Some(value) = crate::numeric::reliable_value(&c, 15, &[]) else {
        return Ok(None);
    };
    let (re, im) = parts(&value);
    if im != Real::ZERO || re == Real::ZERO {
        return Ok(None);
    }
    let mut positive: bool = re > Real::ZERO;
    if side == "-" && m % 2 == 1 {
        positive = !positive;
    }
    Ok(Some(if positive { oo() } else { neg_oo() }))
}

/// Whether `f` takes a finite value at `point` (`_finite_at`). A pole at a root given as
/// a `CRootOf` or an `IndexedRoot` is seen exactly: the value there is the reciprocal of a
/// hidden zero, which evaluates to a large finite number (sympy/sympy#32193 RT3).
pub fn finite_at(f: &Basic, x: &Basic, point: &Basic) -> PolyResult<bool> {
    if rational_pole_divergence(f, x, point, "+")?.is_some() {
        return Ok(false);
    }
    let value: Basic = match subs(f, x, point) {
        Ok(v) => v,
        Err(crate::error::PolyError::Type(_) | crate::error::PolyError::Value(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    if has_head(&value, &|h| {
        matches!(
            h,
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    }) {
        return Ok(false);
    }
    if is_number(&value) {
        return Ok(match numeric_value(&value, 53) {
            None => false,
            Some(n) => {
                let (re, im) = parts(&n);
                !re.repr().is_infinite() && !im.repr().is_infinite()
            }
        });
    }
    Ok(yes(&value, Predicate::finite))
}

/// `(u**p)**q` written `u**(p*q)` for a base positive on the range
/// (`_flattened_powers`).
pub fn flattened_powers(h: &Basic, t: &Basic, lower: &Basic, upper: &Basic) -> R {
    let mut facts: Vec<Basic> = Vec::new();
    if !infinite(lower) {
        facts.push(crate::core::relational::gt(t, lower)?);
    }
    if !infinite(upper) {
        facts.push(crate::core::relational::lt(t, upper)?);
    }
    let positive = |u: &Basic| -> PolyResult<bool> {
        if yes(u, Predicate::positive) {
            return Ok(true);
        }
        Ok(crate::assumptions::ask::ask(&crate::core::relational::gt(u, &Basic::zero())?, &facts, None)? == Some(true))
    };
    let flatten = |node: &Basic| -> R {
        let (mut base, exponent) = (node.args()[0].clone(), node.args()[1].clone());
        if base.is_mul() && base.args().len() == 2 && base.args()[0] == int(-1) {
            let inner: Basic = base.args()[1].clone();
            if inner.is_pow()
                && integer_of(&inner.args()[1]).is_some_and(|k| k.rem_euclid(2) == 1)
                && inner.args()[0].is_add()
            {
                base = p2(&expand(&ng(&inner.args()[0])?)?, &inner.args()[1])?;
            }
        }
        if base.is_pow()
            && exponent.as_rational().is_some()
            && base.args()[1].as_rational().is_some()
            && positive(&base.args()[0])?
        {
            return p2(&base.args()[0], &m2(&base.args()[1], &exponent)?);
        }
        Ok(node.clone())
    };
    replace_where(
        h,
        &|n: &Basic| n.is_pow() && (n.args()[0].is_pow() || n.args()[0].is_mul()),
        &flatten,
    )
}

fn rational_function(e: &Basic, gens: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, gens, crate::core::expr::PolynomialKind::Rational) == Some(true)
}

/// Whether `h` is a rational function of `t` and of powers of
/// polynomials in `t` with rational exponents (`_algebraic`).
pub fn algebraic(h: &Basic, t: &Basic) -> PolyResult<bool> {
    let mut replacement: HashMap<Basic, Basic> = HashMap::new();
    let mut placeholders: Vec<Basic> = vec![t.clone()];
    for node in h.atoms(Some(&|n: &Basic| n.is_pow())) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if base.has(t) && rational_of(exponent).is_some_and(|(_, q)| q != 1) {
            if !rational_function(base, std::slice::from_ref(t)) {
                return Ok(false);
            }
            let r: Basic = fresh("r", &[]);
            placeholders.push(r.clone());
            replacement.insert(node.clone(), r);
        }
    }
    let replaced: Basic = crate::core::function::xreplace_evaluated(h, &replacement)?;
    Ok(rational_function(&replaced, &placeholders))
}

/// `tan(v)`, the infinities at `+-pi/2` (`_tangent_of`).
pub fn tangent_of(v: &Basic) -> R {
    let half_pi: Basic = d2(&Basic::pi(), &int(2))?;
    if *v == half_pi {
        return Ok(oo());
    }
    if *v == ng(&half_pi)? {
        return Ok(neg_oo());
    }
    apply(Function::Tan, std::slice::from_ref(v))
}

/// The distinct bases of the non-integer rational powers of `f` depending
/// on `x` (`_radical_bases`).
pub fn radical_bases(f: &Basic, x: &Basic) -> Vec<Basic> {
    let mut bases: Vec<Basic> = Vec::new();
    for node in f.atoms(Some(&|n: &Basic| n.is_pow())) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if base.has(x) && rational_of(exponent).is_some_and(|(_, q)| q != 1) && !bases.contains(base) {
            bases.push(base.clone());
        }
    }
    bases
}

/// `(q, n)` for the substitution `u = q**(1/n)` (`_radical_base`).
pub fn radical_base(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let polynomial: Vec<Basic> = radical_bases(f, x)
        .into_iter()
        .filter(|b| {
            crate::core::expr::polynomial_like(
                b,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Polynomial,
            ) == Some(true)
        })
        .collect();
    if polynomial.len() != 1 {
        return Ok(None);
    }
    let q: Basic = polynomial[0].clone();
    let Some(cs) = coefficients(&q, x)? else {
        return Ok(None);
    };
    if cs.len() > 3 {
        return Ok(None);
    }
    let mut n: i64 = 1;
    for node in f.atoms(Some(&|n: &Basic| n.is_pow())) {
        if node.args()[0] == q {
            if let Some((_, d)) = rational_of(&node.args()[1]) {
                n = n / gcd_i64(n, d) * d;
            }
        }
    }
    Ok(if n > 1 { Some((q, n)) } else { None })
}

fn gcd_i64(a: i64, b: i64) -> i64 {
    if b == 0 {
        a.abs()
    } else {
        gcd_i64(b, a % b)
    }
}

/// `powdenest(g, force=True)` with the signs of the parameters respected
/// (`_denest`).
pub fn denest(g: &Basic, assumptions: &[Basic]) -> R {
    let mut replacement: Values = Vec::new();
    let mut back: Values = Vec::new();
    for p in sorted_symbols(g.free_symbols()) {
        if yes(&p, Predicate::positive) {
            continue;
        }
        let name: String = p.to_string();
        if crate::assumptions::ask::ask(&crate::core::relational::gt(&p, &Basic::zero())?, assumptions, None)?
            == Some(true)
        {
            let d: Basic = fresh(&name, &[(Predicate::positive, true)]);
            replacement.push((p.clone(), d.clone()));
            back.push((d, p));
        } else if crate::assumptions::ask::ask(&crate::core::relational::lt(&p, &Basic::zero())?, assumptions, None)?
            == Some(true)
        {
            let d: Basic = fresh(&name, &[(Predicate::positive, true)]);
            replacement.push((p.clone(), ng(&d)?));
            back.push((d, ng(&p)?));
        } else {
            return crate::simplify::powsimp::powdenest(g, false, false);
        }
    }
    let denested: Basic = crate::simplify::powsimp::powdenest(&xr(g, &replacement)?, true, false)?;
    xr(&denested, &back)
}

/// `f` at `x = asin(sqrt(u))` with its trigonometric functions written in
/// `u` (`_arcsine_substitution`).
pub fn arcsine_substitution(f: &Basic, x: &Basic, u: &Basic) -> R {
    let s: Basic = p2(u, &Basic::half())?;
    let c: Basic = p2(&s2(&Basic::one(), u)?, &Basic::half())?;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(unevaluated(Function::Sin, x), s.clone());
    rule.insert(unevaluated(Function::Cos, x), c.clone());
    rule.insert(unevaluated(Function::Tan, x), d2(&s, &c)?);
    rule.insert(unevaluated(Function::Cot, x), d2(&c, &s)?);
    rule.insert(unevaluated(Function::Sec, x), d2(&Basic::one(), &c)?);
    rule.insert(unevaluated(Function::Csc, x), d2(&Basic::one(), &s)?);
    let replaced: Basic = crate::core::function::xreplace_evaluated(f, &rule)?;
    subs(&replaced, x, &apply(Function::Asin, &[s])?)
}

/// `f` with `x = t + a` (`_shift`).
pub fn shift(f: &Basic, x: &Basic, t: &Basic, a: &Basic) -> R {
    subs(f, x, &a2(t, a)?)
}

/// `k` when `e == k*pi/2` (`_quarter`).
pub fn quarter(e: &Basic) -> PolyResult<Option<i64>> {
    let k: Basic = d2(&m2(&int(2), e)?, &Basic::pi())?;
    Ok(integer_of(&k))
}

/// The common generator `c` of the exponentials `exp(c_i x)` of `f`
/// (`_exponential_generator`).
pub fn exponential_generator(f: &Basic, x: &Basic, negative: bool) -> PolyResult<Option<Basic>> {
    let mut coefficients: Vec<Rat> = Vec::new();
    let mut symbolic: usize = 0;
    for node in f.atoms(Some(&|n: &Basic| n.is_function(Function::Exp))) {
        let argument: &Basic = &node.args()[0];
        if argument
            .atoms(Some(&|n: &Basic| n.is_function(Function::Exp)))
            .iter()
            .any(|inner| inner.has(x))
        {
            continue;
        }
        let Some((c, e)) = crate::integrals::mellin::monomial(argument, x)? else {
            return Ok(None);
        };
        if e != Basic::one() {
            return Ok(None);
        }
        match c.as_rational() {
            Some(r) => coefficients.push(r.clone()),
            None => symbolic += 1,
        }
    }
    if coefficients.is_empty() && symbolic == 0 {
        return Ok(None);
    }
    let (mut numerator, mut denominator) = (Int::ZERO, Int::ONE);
    for c in &coefficients {
        numerator = gcd(&numerator, &crate::numbers::numer(c));
        let q: Int = crate::numbers::denom(c);
        denominator = &denominator / gcd(&denominator, &q) * &q;
    }
    let generator: Basic = if coefficients.is_empty() {
        Basic::one()
    } else {
        Basic::from_rational(Rat::from(numerator) / Rat::from(denominator))
    };
    if !coefficients.is_empty() && coefficients.iter().all(|k| *k < Rat::ZERO) {
        return Ok(Some(ng(&generator)?));
    }
    if !coefficients.is_empty() && coefficients.iter().all(|k| *k > Rat::ZERO) {
        return Ok(Some(generator));
    }
    Ok(Some(if negative { ng(&generator)? } else { generator }))
}

/// `exp(c*log(u) + rest)` written `u**c*exp(rest)` (`_powers_of_logarithms`).
pub fn powers_of_logarithms(g: &Basic, u: &Basic) -> R {
    let logarithm: Basic = log(u)?;
    let rewrite = |node: &Basic| -> R {
        let mut power: Basic = Basic::one();
        let mut rest: Vec<Basic> = Vec::new();
        for term in add_args(&node.args()[0]) {
            let (coefficient, factor) = crate::core::expr::as_independent(&term, &logarithm, false)?;
            if factor == logarithm && !coefficient.has(u) {
                power = m2(&power, &p2(u, &coefficient)?)?;
            } else {
                rest.push(term);
            }
        }
        m2(&power, &exp(&add_all(&rest)?)?)
    };
    replace_where(
        g,
        &|n: &Basic| n.is_function(Function::Exp) && n.has(&logarithm),
        &rewrite,
    )
}

/// Whether `log(u)` occurs only as `log(u)**n` (`_log_powers_only`).
pub fn log_powers_only(g: &Basic, u: &Basic) -> PolyResult<bool> {
    let logarithm: Basic = log(u)?;
    Ok(g.atoms(Some(&|n: &Basic| n.is_function(Function::Log)))
        .iter()
        .all(|n| !n.has(u) || *n == logarithm))
}

/// The zeros of `sin(w*x + c)` or `cos(w*x + c)` inside a bounded numeric
/// range, enumerated (`_trigonometric_zeros`).
pub fn trigonometric_zeros(u: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let sine: bool = u.is_function(Function::Sin);
    if !(sine || u.is_function(Function::Cos)) || !(is_number(a) && is_number(b)) || infinite(a) || infinite(b) {
        return Ok(None);
    }
    let Some(cs) = coefficients(&u.args()[0], x)? else {
        return Ok(None);
    };
    if cs.len() != 2 {
        return Ok(None);
    }
    let (w, c) = (cs[1].clone(), cs[0].clone());
    if !(is_number(&w) && is_number(&c) && yes(&w, Predicate::real) && yes(&c, Predicate::real)) || w == Basic::zero() {
        return Ok(None);
    }
    let shift_: Basic = if sine {
        Basic::zero()
    } else {
        d2(&Basic::pi(), &int(2))?
    };
    let end = |p: &Basic| -> PolyResult<Option<f64>> {
        Ok(to_float(&d2(&s2(&a2(&m2(&w, p)?, &c)?, &shift_)?, &Basic::pi())?))
    };
    let (Some(e0), Some(e1)) = (end(a)?, end(b)?) else {
        return Ok(None);
    };
    let (lo, hi) = if e0 <= e1 { (e0, e1) } else { (e1, e0) };
    if hi - lo > 1000.0 {
        return Ok(None);
    }
    let mut zeros: Vec<Basic> = Vec::new();
    for k in (lo.trunc() as i64 - 1)..(hi.trunc() as i64 + 2) {
        let point: Basic = d2(&s2(&a2(&m2(&int(k), &Basic::pi())?, &shift_)?, &c)?, &w)?;
        let above: Option<bool> = is(&s2(&point, a)?, Predicate::positive);
        let below: Option<bool> = is(&s2(b, &point)?, Predicate::positive);
        let (Some(above), Some(below)) = (above, below) else {
            return Ok(None);
        };
        if above && below {
            zeros.push(point);
        }
    }
    let mut keyed: Vec<(f64, Basic)> = zeros
        .into_iter()
        .map(|z| (to_float(&z).unwrap_or(f64::NAN), z))
        .collect();
    keyed.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(Some(keyed.into_iter().map(|(_, z)| z).collect()))
}

/// `hermite(2n, u)` or `hermite(2n + 1, u)` through Kummer's function of a
/// negative argument (`_hermite_as_kummer`).
pub fn hermite_as_kummer(node: &Basic, assumptions: &[Basic]) -> R {
    let (degree, u) = (&node.args()[0], &node.args()[1]);
    let gamma = |e: &Basic| apply(Function::Gamma, std::slice::from_ref(e));
    for shift_ in [0i64, 1] {
        let n: Basic = d2(&s2(degree, &int(shift_))?, &int(2))?;
        let integer: bool = is(&n, Predicate::integer) == Some(true)
            || crate::assumptions::ask::ask(
                &crate::assumptions::facts::element(&n, &Basic::atom(Head::Integers))?,
                assumptions,
                None,
            )? == Some(true);
        if !integer {
            continue;
        }
        let u2: Basic = p2(u, &int(2))?;
        let sign: Basic = p2(&int(-1), &n)?;
        if shift_ == 0 {
            let factor: Basic = d2(
                &m2(&sign, &gamma(&a2(&m2(&int(2), &n)?, &int(1))?)?)?,
                &gamma(&a2(&n, &int(1))?)?,
            )?;
            let kummer: Basic =
                crate::functions::special::hyper::hyper(&[a2(&n, &Basic::half())?], &[Basic::half()], &ng(&u2)?)?;
            return m2(&m2(&factor, &exp(&u2)?)?, &kummer);
        }
        let factor: Basic = d2(
            &m2(&sign, &gamma(&a2(&m2(&int(2), &n)?, &int(2))?)?)?,
            &gamma(&a2(&n, &int(1))?)?,
        )?;
        let kummer: Basic = crate::functions::special::hyper::hyper(&[a2(&n, &rat(3, 2))?], &[rat(3, 2)], &ng(&u2)?)?;
        return m2(&m2(&m2(&m2(&factor, &int(2))?, u)?, &exp(&u2)?)?, &kummer);
    }
    Ok(node.clone())
}

/// Whether an error is one of `BasePolynomialError`, `ValueError`,
/// `TypeError` and `NotImplementedError` (`polynomial`) or one of
/// `TypeError` and `ValueError`, which the Python catches: a time limit
/// and a gap of the port go on.
fn caught(e: &PolyError, polynomial: bool) -> bool {
    match e {
        PolyError::Value(_) | PolyError::Type(_) => true,
        PolyError::NotImplemented(m) => polynomial && !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_) => polynomial,
        _ => false,
    }
}

/// `f(u) + f(1/u)/u**2` for a positive `u`, whose integral over `(0, 1)`
/// is that of `f` over `(0, oo)`, when the denominator of `f` has a simple
/// zero at 1 and its numerator vanishes there (a removable singularity);
/// `None` otherwise. Only then: at a pole the two halves diverge and the
/// sum need not (it is the principal value, which is not the integral)
/// (`_folded_at_one`).
pub fn folded_at_one(f: &Basic, x: &Basic, u: &Basic) -> PolyResult<Option<Basic>> {
    let (numerator, denominator) =
        crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(f, false, true)?)?;
    let one: Basic = Basic::one();
    let at_one = || -> PolyResult<(Basic, Basic, Basic)> {
        let above: Basic = subs(&numerator, x, &one)?;
        let below: Basic = subs(&denominator, x, &one)?;
        let slope: Basic = subs(&crate::core::function::diff(&denominator, &[(x.clone(), 1)])?, x, &one)?;
        Ok((above, below, slope))
    };
    let (above, below, slope) = match at_one() {
        Ok(found) => found,
        Err(e) if caught(&e, false) => return Ok(None),
        Err(e) => return Err(e),
    };
    if is(&above, Predicate::zero) != Some(true)
        || is(&below, Predicate::zero) != Some(true)
        || is(&slope, Predicate::zero) != Some(false)
    {
        return Ok(None);
    }
    // no other zero of the denominator on the half-line: two poles at t and 1/t can cancel in the sum
    let free: BTreeSet<Basic> = denominator.free_symbols();
    if free.len() != 1
        || !free.contains(x)
        || crate::core::expr::polynomial_like(
            &denominator,
            std::slice::from_ref(x),
            crate::core::expr::PolynomialKind::Polynomial,
        ) != Some(true)
    {
        return Ok(None);
    }
    let others: Vec<Basic> = match crate::polys::complexrootof::real_roots(&denominator, Some(x), true) {
        Ok(roots) => roots.into_iter().filter(|r| *r != one).collect(),
        Err(e) if caught(&e, true) => return Ok(None),
        Err(e) => return Err(e),
    };
    if others.iter().any(|r| is(r, Predicate::positive) != Some(false)) {
        return Ok(None);
    }
    let inverted: Basic = d2(
        &crate::core::function::expand_log(&subs(f, x, &d2(&one, u)?)?, true, false, false)?,
        &p2(u, &int(2))?,
    )?;
    let sum = || -> R { crate::polys::polytools::cancel(&a2(&subs(f, x, u)?, &inverted)?, &[]) };
    match sum() {
        Ok(folded) => Ok(Some(folded)),
        Err(e) if caught(&e, true) || matches!(e, PolyError::ZeroDivision(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `log(x**n)` as `n*log(x)` for a rational `n`, on a range of positive
/// `x` (there the identity holds: `log(t**2)/(t**2 - 1)` over `(0, 1)` is
/// twice `log(t)/(t**2 - 1)`, and came back unevaluated)
/// (`_logarithms_of_powers`).
pub fn logarithms_of_powers(f: &Basic, x: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in f.preorder() {
        if !node.is_function(Function::Log) || rule.iter().any(|(k, _)| *k == node) {
            continue;
        }
        let argument: &Basic = &node.args()[0];
        if argument.is_pow()
            && argument.args()[0] == *x
            && argument.args()[1].is_number_node()
            && argument.args()[1].as_rational().is_some()
        {
            let value: Basic = m2(&argument.args()[1], &log(x)?)?;
            rule.push((node.clone(), value));
        }
    }
    if rule.is_empty() {
        return Ok(f.clone());
    }
    // (Python's xreplace: the rebuilt nodes are not evaluated)
    let map: HashMap<Basic, Basic> = rule.into_iter().collect();
    Ok(f.xreplace(&map))
}

/// The exponential factors of each product combined into one
/// (`_combined_exponentials`).
pub fn combined_exponentials(f: &Basic, x: Option<&Basic>) -> R {
    if !has_any_function(f, &[Function::Exp]) {
        return Ok(f.clone());
    }
    let combine = |node: &Basic| -> R {
        let exponentials: Vec<Basic> = node
            .args()
            .iter()
            .filter(|p| p.is_function(Function::Exp) && x.map_or(true, |x| p.has(x)))
            .cloned()
            .collect();
        if exponentials.len() < 2 {
            return Ok(node.clone());
        }
        let rest: Vec<Basic> = node
            .args()
            .iter()
            .filter(|p| !exponentials.contains(p))
            .cloned()
            .collect();
        let arguments: Vec<Basic> = exponentials.iter().map(|e| e.args()[0].clone()).collect();
        m2(&mul_all(&rest)?, &exp(&add_all(&arguments)?)?)
    };
    replace_where(f, &|n: &Basic| n.is_mul(), &combine)
}

/// A quotient of sums of sines and cosines with the sums written as
/// products and cancelled (`_sums_to_products`).
pub fn sums_to_products(f: &Basic, x: &Basic) -> R {
    let (numerator, denominator) = crate::core::expr::as_numer_denom(f)?;
    let trigonometric_sum = |e: &Basic| -> PolyResult<bool> {
        if !e.is_add() {
            return Ok(false);
        }
        for term in e.args() {
            let (_, rest) = crate::core::expr::as_independent(term, x, false)?;
            if !(rest.is_function(Function::Sin) || rest.is_function(Function::Cos))
                || crate::core::expr::polynomial_like(
                    &rest.args()[0],
                    std::slice::from_ref(x),
                    crate::core::expr::PolynomialKind::Polynomial,
                ) != Some(true)
            {
                return Ok(false);
            }
        }
        Ok(true)
    };
    if !(trigonometric_sum(&numerator)? || trigonometric_sum(&denominator)?) {
        return Ok(f.clone());
    }
    let rewritten: Basic = crate::polys::polytools::cancel(
        &d2(
            &crate::simplify::fu::tr9(&numerator)?,
            &crate::simplify::fu::tr9(&denominator)?,
        )?,
        &[],
    )?;
    Ok(if ops(&rewritten)? < ops(f)? {
        rewritten
    } else {
        f.clone()
    })
}

/// The trigonometric sums which are squares written as such
/// (`_trigonometric_squares`).
pub fn trigonometric_squares(base: &Basic) -> R {
    fn half_angle(node: &Basic) -> R {
        if !node.is_add() || node.args().len() != 2 {
            return Ok(node.clone());
        }
        let terms: Vec<Basic> = node.args().to_vec();
        for (constant, other) in [(&terms[0], &terms[1]), (&terms[1], &terms[0])] {
            if has_trigonometric(constant) {
                continue;
            }
            let cosines: Vec<Basic> = mul_args(other)
                .into_iter()
                .filter(|p| p.is_function(Function::Cos))
                .collect();
            if cosines.len() != 1 {
                continue;
            }
            let coefficient: Basic = d2(other, &cosines[0])?;
            let half: Basic = d2(&cosines[0].args()[0], &int(2))?;
            if coefficient == *constant {
                return m2(&m2(&int(2), constant)?, &p2(&apply(Function::Cos, &[half])?, &int(2))?);
            }
            if coefficient == ng(constant)? {
                return m2(&m2(&int(2), constant)?, &p2(&apply(Function::Sin, &[half])?, &int(2))?);
            }
        }
        Ok(node.clone())
    }
    fn squares(node: &Basic) -> R {
        if node.is_add() && has_trigonometric(node) {
            let simplified: Basic =
                crate::simplify::trigsimp::trigsimp(node, crate::simplify::trigsimp::Method::Matching)?;
            let found: Basic = replace_where(&simplified, &|n: &Basic| n.is_add(), &half_angle)?;
            if !found.is_add() {
                return Ok(found);
            }
        }
        if node.args().is_empty() {
            return Ok(node.clone());
        }
        let args: Vec<Basic> = node.args().iter().map(squares).collect::<PolyResult<_>>()?;
        crate::core::function::rebuild_evaluated(node, args)
    }
    replace_where(&squares(base)?, &|n: &Basic| n.is_add(), &half_angle)
}

/// The largest base of a power factored for its signs (`_FACTOR_LIMIT`).
const FACTOR_LIMIT: i64 = 200;

/// The factored argument of a power or a logarithm: the constant, the
/// factors with their multiplicities, whether a square appeared
/// (`_Factored`).
pub type Factored = (Basic, Vec<(Basic, Basic)>, bool);

/// `base` as a constant times powers of continuous factors depending on
/// `x` (`_factored`).
pub fn factored(base: &Basic, x: &Basic) -> PolyResult<Option<Factored>> {
    if ops(base)? > FACTOR_LIMIT {
        return Ok(None);
    }
    let g: Basic = if has_trigonometric(base) {
        trigonometric_squares(base)?
    } else {
        base.clone()
    };
    let mut squares: bool = g != *base;
    let attempted = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::polys::polytools::factor(
            &crate::polys::rationaltools::together(&g, false, true)?,
            &[],
            false,
            true,
        )
    });
    let factored: Basic = match attempted {
        Ok(Some(f)) => f,
        Ok(None) => return Ok(None),
        Err(
            crate::error::PolyError::Polys(..) | crate::error::PolyError::Value(_) | crate::error::PolyError::Type(_),
        ) => return Ok(None),
        Err(e) => return Err(e),
    };
    let (constant, rest) = crate::core::expr::as_independent(&factored, x, false)?;
    let mut factors: Vec<(Basic, Basic)> = Vec::new();
    let excluded: [Function; 8] = [
        Function::Tan,
        Function::Cot,
        Function::Sec,
        Function::Csc,
        Function::Floor,
        Function::Ceiling,
        Function::Frac,
        Function::Sign,
    ];
    for part in mul_args(&rest) {
        let (mut b_, mut e_) = crate::core::expr::as_base_exp(&part)?;
        if e_.as_rational().is_none() {
            b_ = part.clone();
            e_ = Basic::one();
        }
        if has_any_function(&b_, &excluded)
            || has_any_function(&b_, &[Function::Heaviside])
            || has_head(&b_, &|h| matches!(h, Head::Piecewise))
            || b_
                .atoms(Some(&|n: &Basic| n.is_pow()))
                .iter()
                .any(|n| n.args()[0].has(x) && yes(&n.args()[1], Predicate::negative))
        {
            return Ok(None);
        }
        squares = squares || integer_of(&e_).is_some_and(|k| k.abs() >= 2);
        factors.push((b_, e_));
    }
    Ok(Some((constant, factors, squares)))
}

/// Whether a multiplicity is an even integer (`_even`).
pub fn even(e: &Basic) -> bool {
    integer_of(e).is_some_and(|k| k % 2 == 0)
}

/// The powers with a non-integer exponent and the logarithms whose
/// argument depends on `x` (`_signed_nodes`).
pub fn signed_nodes(f: &Basic, x: &Basic) -> Vec<Basic> {
    let nodes: Vec<Basic> = sorted_by_str(f.atoms(Some(&|n: &Basic| n.is_pow() || n.is_function(Function::Log))));
    nodes
        .into_iter()
        .filter(|node| {
            if node.is_pow() {
                integer_of(&node.args()[1]).is_none() && node.args()[0].has(x)
            } else {
                node.args()[0].has(x)
            }
        })
        .collect()
}

// -- the integrator

use crate::integrals::conditions::ConditionalValue;
use std::cell::RefCell;

type OptCV = PolyResult<Option<ConditionalValue>>;

/// The points strictly inside a range, sorted, and those whose position
/// against an endpoint the assumptions do not settle (`_Placement`).
pub type Placement = (Vec<Basic>, Vec<Basic>);

/// The depth of the recursive splitting (`_MAX_DEPTH`).
const MAX_DEPTH: usize = 6;
/// The points whose positions make the cases (`_MAX_CASE_POINTS`).
const MAX_CASE_POINTS: usize = 2;
/// The integer levels a function may cross (`_MAX_LEVELS`).
const MAX_LEVELS: i64 = 64;

const KINKS: [Function; 5] = [
    Function::Abs,
    Function::Sign,
    Function::Heaviside,
    Function::Max,
    Function::Min,
];

fn has_kinks(f: &Basic) -> bool {
    has_any_function(f, &KINKS) || has_head(f, &|h| matches!(h, Head::Piecewise))
}

/// Whether a condition of a `Piecewise` of `f` (outside the unevaluated integrals) has `x`
/// and another symbol. (The kinks of `Abs`, `sign` and the others keep the methods on the
/// whole range, where the periodic ones, `Abs(sin(k*t))`, are handled.)
/// (`_moving_conditions`)
fn moving_conditions(f: &Basic, x: &Basic) -> bool {
    atoms_outside_integrals(f, &|n: &Basic| matches!(n.head(), Head::Piecewise))
        .iter()
        .flat_map(pairs)
        .any(|(_, condition)| {
            let free = condition.free_symbols();
            free.contains(x) && free.len() > 1
        })
}

/// Whether every part of `condition` with `x` is a relation or a connective of such
/// (`Contains(x, Interval(0, 1))` is not: the branch it gives changes where no relation
/// says) (`_relations_in`).
fn relations_in(condition: &Basic, x: &Basic) -> bool {
    if rel_op(condition).is_some() || !condition.free_symbols().contains(x) {
        return true;
    }
    matches!(condition.head(), Head::And | Head::Or | Head::Not) && condition.args().iter().all(|a| relations_in(a, x))
}

fn zero_cv() -> ConditionalValue {
    ConditionalValue::new(Basic::zero(), true_b())
}

fn has_bad(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN | Head::ComplexInfinity))
}

fn has_infinity(e: &Basic) -> bool {
    has_head(e, &|h| {
        matches!(
            h,
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    })
}

/// The growth of an integrand `rest*exp(exponent)` at a pole of the
/// exponent with the leading `coefficient`
/// ([`Integrator::exponential_growth`]).
struct Growth {
    exponent: Basic,
    coefficient: Basic,
    rest: Basic,
}

/// The coefficient and the exponent of the lowest power of `h` in the
/// polynomial `p` whose coefficient is not identically zero; `None` for a
/// coefficient not recognised as zero or not zero (`_lowest_term`).
fn lowest_term(p: &Basic, h: &Basic) -> PolyResult<Option<(Basic, i64)>> {
    let mut coefficients: std::collections::BTreeMap<i64, Basic> = std::collections::BTreeMap::new();
    for term in add_args(&expand(p)?) {
        let (coefficient, power) = crate::core::expr::as_independent(&term, h, false)?;
        let k: i64 = if power == Basic::one() {
            0
        } else {
            let (base, exponent) = crate::core::expr::as_base_exp(&power)?;
            match integer_of(&exponent) {
                Some(k) if base == *h => k,
                _ => return Ok(None),
            }
        };
        let total: Basic = match coefficients.get(&k) {
            Some(before) => a2(before, &coefficient)?,
            None => coefficient,
        };
        coefficients.insert(k, total);
    }
    for (k, coefficient) in coefficients {
        let options = crate::simplify::simplify::Options::default();
        let coefficient: Basic = crate::simplify::simplify::simplify(&coefficient, &options)?;
        if coefficient == Basic::zero() {
            continue;
        }
        if is_number(&coefficient) && is(&coefficient, Predicate::zero) != Some(false) {
            return Ok(None);
        }
        return Ok(Some((coefficient, k)));
    }
    Ok(None)
}

/// The strategies, sharing the assumptions (`_Integrator`).
pub struct Integrator {
    pub assumptions: Vec<Basic>,
    pub parametric: bool,
    pub principal_value: bool,
    pub finite_part: bool,
    pub regularize: bool,
    /// whether an unsettled singularity or kink splits the parameters into
    /// cases
    pub cases: bool,
    factored_cache: RefCell<HashMap<Basic, Option<Factored>>>,
    zero_cache: RefCell<HashMap<(Basic, Basic, Basic), Option<Placement>>>,
    singular_cache: RefCell<HashMap<(Basic, Basic, Basic), Option<Placement>>>,
    /// the singularities themselves, before they are placed
    singular_points: RefCell<HashMap<(Basic, Basic, Basic), Option<Vec<Basic>>>>,
    /// whether the value found is a case analysis in the parameters which
    /// leaves nothing to another method (`cases_found`)
    cases_found: std::cell::Cell<bool>,
    /// whether a value came from an analytic continuation in the parameters
    /// (the Marichev–Adamchik method and Slater's theorem, a Mellin
    /// transform taken at a point): such a value is checked numerically even
    /// when it holds without a condition (`continued`)
    continued: std::cell::Cell<bool>,
    /// the integrands of which the cases of the parameters found no
    /// antiderivative under these assumptions (their own set, which they
    /// fill while their cells are computed) (`without_antiderivative`)
    without_antiderivative: RefCell<SearchedInVain>,
}

/// The integrands of which no antiderivative was found, shared by the cases
/// of the parameters which fill it and the integrator which reads it.
pub(crate) type SearchedInVain = std::rc::Rc<RefCell<std::collections::HashSet<Basic>>>;

impl Integrator {
    pub fn new(
        assumptions: &[Basic],
        parametric: bool,
        principal_value: bool,
        finite_part: bool,
        regularize: bool,
        cases: bool,
    ) -> Integrator {
        Integrator {
            assumptions: assumptions.to_vec(),
            parametric,
            principal_value,
            finite_part,
            regularize,
            cases,
            factored_cache: RefCell::new(HashMap::new()),
            cases_found: std::cell::Cell::new(false),
            continued: std::cell::Cell::new(false),
            without_antiderivative: RefCell::new(SearchedInVain::default()),
            zero_cache: RefCell::new(HashMap::new()),
            singular_cache: RefCell::new(HashMap::new()),
            singular_points: RefCell::new(HashMap::new()),
        }
    }

    pub fn ask(&self, query: &Basic) -> PolyResult<Option<bool>> {
        crate::assumptions::ask::ask(query, &self.assumptions, None)
    }

    /// Whether the cases of the parameters found no antiderivative of `f`.
    fn searched_in_vain(&self, f: &Basic) -> bool {
        self.without_antiderivative.borrow().borrow().contains(f)
    }

    /// The set the cases of the parameters fill (`integrator.without_antiderivative = ...`).
    fn share_searched_in_vain(&self, shared: &SearchedInVain) {
        *self.without_antiderivative.borrow_mut() = shared.clone();
    }

    fn holds(&self, query: PolyResult<Basic>) -> PolyResult<Option<bool>> {
        self.ask(&query?)
    }

    fn factors_of(&self, base: &Basic, x: &Basic) -> PolyResult<Option<Factored>> {
        if let Some(found) = self.factored_cache.borrow().get(base) {
            return Ok(found.clone());
        }
        let found: Option<Factored> = factored(base, x)?;
        self.factored_cache.borrow_mut().insert(base.clone(), found.clone());
        Ok(found)
    }

    /// The powers and logarithms of `f` to split, with the constant and
    /// the factors of their arguments (`_nodes`).
    #[allow(clippy::type_complexity)]
    fn nodes(&self, f: &Basic, x: &Basic, full: bool) -> PolyResult<Vec<(Basic, Basic, Vec<(Basic, Basic)>)>> {
        let mut found = Vec::new();
        for node in signed_nodes(f, x) {
            let base: Basic = node.args()[0].clone();
            if let Some((constant, factors, squares)) = self.factors_of(&base, x)? {
                if full || squares {
                    found.push((node, constant, factors));
                }
            }
        }
        Ok(found)
    }

    /// The points of `(a, b)` where `u` takes an integer value
    /// (`_integer_crossings`).
    fn integer_crossings(&self, u: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        let Some(singular) = self.singular_placement(u, x, a, b)? else {
            return Ok(None);
        };
        if !singular.0.is_empty() || !singular.1.is_empty() {
            return Ok(None);
        }
        let derivative: Basic = crate::core::function::derivative(u, x)?;
        let mut critical: Vec<Basic> = Vec::new();
        if derivative.has(x) {
            let Some(zeros) = self.zeros(&derivative, x, a, b)? else {
                return Ok(None);
            };
            critical = zeros;
        }
        let mut values: Vec<f64> = Vec::new();
        let mut points: Vec<Basic> = vec![a.clone(), b.clone()];
        points.extend(critical);
        for point in &points {
            let Some(number) = crate::numeric::reliable_value(&subs(u, x, point)?, 30, &[]) else {
                return Ok(None);
            };
            let (re, im) = parts(&number);
            let (re, im) = (to_f64(&re), to_f64(&im));
            if im.abs() > 1e-20 * (1.0 + re.abs()) {
                return Ok(None);
            }
            values.push(re);
        }
        let min: f64 = values.iter().cloned().fold(f64::INFINITY, f64::min);
        let max: f64 = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let (lowest, highest) = ((min - 1e-9).ceil() as i64, (max + 1e-9).floor() as i64);
        if highest - lowest > MAX_LEVELS {
            return Ok(None);
        }
        let mut found: Vec<Basic> = Vec::new();
        for level in lowest..=highest {
            let Some(zeros) = self.zeros(&s2(u, &int(level))?, x, a, b)? else {
                return Ok(None);
            };
            found.extend(zeros);
        }
        Ok(Some(found))
    }

    /// The points inside `(a, b)`, sorted (`_points_in`).
    fn points_in(&self, points: &[Basic], a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        match self.place(points, a, b)? {
            Some((inside, undecided)) if undecided.is_empty() => Ok(Some(inside)),
            _ => Ok(None),
        }
    }

    /// The points strictly inside `(a, b)`, sorted, and the undecided
    /// ones (`_place`).
    pub fn place(&self, points: &[Basic], a: &Basic, b: &Basic) -> PolyResult<Option<Placement>> {
        use crate::core::relational as rl;
        let mut inside: Vec<Basic> = Vec::new();
        let mut undecided: Vec<Basic> = Vec::new();
        for p in points {
            if is(p, Predicate::real) == Some(false) || inside.contains(p) || undecided.contains(p) {
                continue;
            }
            if is(p, Predicate::extended_real) != Some(true)
                && !real_for_real_parameters(p)?
                && self.ask(&crate::assumptions::facts::element(p, &Basic::atom(Head::Reals))?)? != Some(true)
            {
                return Ok(None);
            }
            let below: Option<bool> = if *a != neg_oo() {
                self.holds(rl::gt(p, a))?
            } else {
                Some(true)
            };
            let above: Option<bool> = if *b != oo() {
                self.holds(rl::lt(p, b))?
            } else {
                Some(true)
            };
            if below == Some(false) || above == Some(false) {
                continue;
            }
            if below.is_none() || above.is_none() {
                undecided.push(p.clone());
            } else {
                inside.push(p.clone());
            }
        }
        for i in 0..inside.len() {
            for j in i + 1..inside.len() {
                if self.holds(rl::lt(&inside[i], &inside[j]))?.is_none() {
                    return Ok(None);
                }
            }
        }
        let mut keyed: Vec<(Vec<u8>, Basic)> = Vec::new();
        for p in &inside {
            let mut key: Vec<u8> = Vec::new();
            for q in &inside {
                key.push(if self.holds(rl::lt(p, q))? == Some(true) { 0 } else { 1 });
            }
            keyed.push((key, p.clone()));
        }
        keyed.sort_by(|u, v| u.0.cmp(&v.0));
        Ok(Some((keyed.into_iter().map(|(_, p)| p).collect(), undecided)))
    }

    /// The zeros of `u` in `(a, b)` (`_zeros`).
    fn zeros(&self, u: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        match self.zero_placement(u, x, a, b)? {
            Some((inside, undecided)) if undecided.is_empty() => Ok(Some(inside)),
            _ => Ok(None),
        }
    }

    fn zero_placement(&self, u: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Placement>> {
        let key = (u.clone(), a.clone(), b.clone());
        if let Some(found) = self.zero_cache.borrow().get(&key) {
            return Ok(found.clone());
        }
        let found: Option<Placement> = self.solve_zeros(u, x, a, b)?;
        self.zero_cache.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    fn solve_zeros(&self, u: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Placement>> {
        if let Some(zeros) = trigonometric_zeros(u, x, a, b)? {
            return Ok(Some((zeros, Vec::new())));
        }
        let mut bounds: Vec<Basic> = Vec::new();
        if *a != neg_oo() {
            bounds.push(crate::core::relational::gt(x, a)?);
        }
        if *b != oo() {
            bounds.push(crate::core::relational::lt(x, b)?);
        }
        let free: BTreeSet<Basic> = u.free_symbols();
        let relevant: Vec<Basic> = self
            .assumptions
            .iter()
            .filter(|item| item.free_symbols().iter().any(|s| free.contains(s)))
            .cloned()
            .collect();
        let assumptions: Vec<Basic> = with(&relevant, &bounds);
        let reals: Basic = Basic::atom(Head::Reals);
        let found = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            crate::assumptions::solve::solve(
                std::slice::from_ref(u),
                Some(std::slice::from_ref(x)),
                &assumptions,
                Some(&reals),
                false,
            )
        });
        let found: Basic = match found {
            Ok(Some(v)) => v,
            Ok(None) => return Ok(None),
            Err(crate::error::PolyError::Value(_) | crate::error::PolyError::Type(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let Some(candidates) = candidate_points(&found, x, a, b)? else {
            return Ok(None);
        };
        self.place(&candidates, a, b)
    }

    /// The singularities of `f` placed against `(a, b)`
    /// (`_singular_placement`).
    fn singular_placement(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Placement>> {
        let key = (f.clone(), a.clone(), b.clone());
        if let Some(found) = self.singular_cache.borrow().get(&key) {
            return Ok(found.clone());
        }
        let found: Option<Vec<Basic>> =
            crate::timeout::attempt_within(crate::settings::settings().timeout, || singular_points(f, x, a, b))?
                .flatten();
        self.singular_points.borrow_mut().insert(key.clone(), found.clone());
        let placed: Option<Placement> = match found {
            None => None,
            Some(points) => self.place(&points, a, b)?,
        };
        self.singular_cache.borrow_mut().insert(key, placed.clone());
        Ok(placed)
    }

    /// The points where a branch of a kink of `f` changes, placed
    /// (`_kink_placement`).
    fn kink_placement(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Placement>> {
        let mut arguments: Vec<Basic> = Vec::new();
        for node in atoms_outside_integrals(f, &|n: &Basic| {
            n.is_function(Function::Abs) || n.is_function(Function::Sign) || n.is_function(Function::Heaviside)
        }) {
            arguments.push(node.args()[0].clone());
        }
        for node in atoms_outside_integrals(f, &|n: &Basic| {
            n.is_function(Function::Max) || n.is_function(Function::Min)
        }) {
            if node.args().len() == 2 {
                arguments.push(s2(&node.args()[0], &node.args()[1])?);
            }
        }
        for node in atoms_outside_integrals(f, &|n: &Basic| matches!(n.head(), Head::Piecewise)) {
            for (_, condition) in pairs(&node) {
                if !relations_in(&condition, x) {
                    // (a condition in x which is not made of relations has no zeros to cut at: Contains(x,
                    // Interval(0, 1)) was decided at the midpoint of (0, 2) for the whole range, the integral of
                    // Piecewise((1, Contains(x, Interval(0, 1))), (0, True)) 2 for 1, sympy/sympy#32181 PC13)
                    return Ok(None);
                }
                for atom in condition.atoms(Some(&|n: &Basic| rel_op(n).is_some())) {
                    arguments.push(s2(&atom.args()[0], &atom.args()[1])?);
                }
            }
        }
        let mut inside: Vec<Basic> = Vec::new();
        let mut undecided: Vec<Basic> = Vec::new();
        for u in arguments {
            if !u.has(x) {
                continue;
            }
            let Some((i, un)) = self.zero_placement(&u, x, a, b)? else {
                return Ok(None);
            };
            inside.extend(i);
            for p in un {
                if !undecided.contains(&p) {
                    undecided.push(p);
                }
            }
        }
        Ok(Some((inside, undecided)))
    }

    /// Whether `f` has a kink or a singularity whose position the
    /// assumptions do not settle (`_parametric_points`).
    pub fn parametric_points(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
        if !self.cases || parameters_of(f, x, a, b).is_empty() {
            return Ok(false);
        }
        if let Some((_, undecided)) = self.kink_placement(f, x, a, b)? {
            if !undecided.is_empty() {
                return Ok(true);
            }
        }
        if has_kinks(f) {
            return Ok(false);
        }
        Ok(self.singular_placement(f, x, a, b)?.is_some_and(|(_, u)| !u.is_empty()))
    }

    fn sample(&self, a: &Basic, b: &Basic) -> R {
        if *a == neg_oo() && *b == oo() {
            return Ok(Basic::zero());
        }
        if *a == neg_oo() {
            return s2(b, &Basic::one());
        }
        if *b == oo() {
            return a2(a, &Basic::one());
        }
        d2(&a2(a, b)?, &int(2))
    }

    fn sign_at(&self, u: &Basic, x: &Basic, sample: &Basic) -> PolyResult<Option<i64>> {
        use crate::core::relational as rl;
        let value: Basic = subs(u, x, sample)?;
        let zero: Basic = Basic::zero();
        if self.holds(rl::gt(&value, &zero))? == Some(true) {
            return Ok(Some(1));
        }
        if self.holds(rl::lt(&value, &zero))? == Some(true) {
            return Ok(Some(-1));
        }
        if self.holds(rl::ge(&value, &zero))? == Some(true) {
            return Ok(Some(1));
        }
        if self.holds(rl::le(&value, &zero))? == Some(true) {
            return Ok(Some(-1));
        }
        Ok(None)
    }

    /// `f` with its kinks replaced by their branch on `(a, b)` and its
    /// powers and logarithms split over the factors of known sign
    /// (`_branch`).
    pub fn branch(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        unplaced: &[Basic],
        full: bool,
    ) -> PolyResult<Option<Basic>> {
        let sample: Basic = self.sample(a, b)?;
        let mut result: Basic = f.clone();
        let sign_of = |u: &Basic| self.sign_at(u, x, &sample);
        for (node, constant, factors) in self.nodes(&result, x, full)? {
            if let Some(rewritten) = self.signed(&node, &constant, &factors, &sign_of, unplaced, full)? {
                result = replaced_node(&result, &node, &rewritten)?;
            }
        }
        let kinks: Vec<Basic> = sorted_by_str(atoms_outside_integrals(&result, &|n: &Basic| {
            n.is_function(Function::Abs) || n.is_function(Function::Sign) || n.is_function(Function::Heaviside)
        }));
        for kink in kinks {
            let u: Basic = kink.args()[0].clone();
            if !u.has(x) {
                continue;
            }
            let Some(s) = sign_of(&u)? else {
                return Ok(None);
            };
            let replacement: Basic = if kink.is_function(Function::Abs) {
                m2(&int(s), &u)?
            } else if kink.is_function(Function::Sign) {
                int(s)
            } else if s > 0 {
                Basic::one()
            } else {
                Basic::zero()
            };
            result = replaced_node(&result, &kink, &replacement)?;
        }
        let extrema: Vec<Basic> = sorted_by_str(atoms_outside_integrals(&result, &|n: &Basic| {
            n.is_function(Function::Max) || n.is_function(Function::Min)
        }));
        for extremum in extrema {
            if !extremum.has(x) || extremum.args().len() != 2 {
                continue;
            }
            let (u, v) = (extremum.args()[0].clone(), extremum.args()[1].clone());
            let Some(s) = sign_of(&s2(&u, &v)?)? else {
                return Ok(None);
            };
            let (larger, smaller) = if s > 0 { (u, v) } else { (v, u) };
            let chosen: Basic = if extremum.is_function(Function::Max) {
                larger
            } else {
                smaller
            };
            result = replaced_node(&result, &extremum, &chosen)?;
        }
        for branches in atoms_outside_integrals(&result, &|n: &Basic| matches!(n.head(), Head::Piecewise)) {
            if !branches.has(x) {
                continue;
            }
            let mut chosen: Option<Basic> = None;
            for (value, cond) in pairs(&branches) {
                if is_true_b(&cond) {
                    chosen = Some(value);
                    break;
                }
                match self.ask(&subs(&cond, x, &sample)?)? {
                    None => return Ok(None),
                    Some(true) => {
                        chosen = Some(value);
                        break;
                    }
                    Some(false) => {}
                }
            }
            let Some(chosen) = chosen else {
                return Ok(None);
            };
            result = replaced_node(&result, &branches, &chosen)?;
        }
        Ok(Some(result))
    }

    /// A power or a logarithm of a product split over the factors of known
    /// sign (`_signed`).
    fn signed(
        &self,
        node: &Basic,
        constant: &Basic,
        factors: &[(Basic, Basic)],
        sign_of: &dyn Fn(&Basic) -> PolyResult<Option<i64>>,
        unplaced: &[Basic],
        full: bool,
    ) -> PolyResult<Option<Basic>> {
        let exponent: Basic = if node.is_pow() {
            node.args()[1].clone()
        } else {
            Basic::one()
        };
        let mut positive: Vec<(Basic, Basic)> = Vec::new();
        let mut remainder: Vec<Basic> = Vec::new();
        let mut total_sign: Basic = Basic::one();
        for (g, e) in factors {
            if unplaced.contains(g) || (!full && !even(e)) {
                remainder.push(p2(g, e)?);
                continue;
            }
            let Some(s) = sign_of(g)? else {
                remainder.push(p2(g, e)?);
                continue;
            };
            positive.push((m2(&int(s), g)?, e.clone()));
            total_sign = m2(&total_sign, &p2(&int(s), e)?)?;
        }
        if *constant != Basic::one() {
            use crate::core::relational as rl;
            if self.holds(rl::gt(constant, &Basic::zero()))? == Some(true) {
                positive.push((constant.clone(), Basic::one()));
            } else if self.holds(rl::lt(constant, &Basic::zero()))? == Some(true) {
                positive.push((ng(constant)?, Basic::one()));
                total_sign = ng(&total_sign)?;
            } else {
                remainder.push(constant.clone());
            }
        }
        if positive.is_empty() {
            return Ok(None);
        }
        let rest: Basic = m2(&total_sign, &mul_all(&remainder)?)?;
        let rewritten: Basic = if node.is_pow() {
            let powers: Vec<Basic> = positive
                .iter()
                .map(|(g, e)| p2(g, &m2(e, &exponent)?))
                .collect::<PolyResult<_>>()?;
            let tail: Basic = if rest != Basic::one() {
                p2(&rest, &exponent)?
            } else {
                Basic::one()
            };
            m2(&mul_all(&powers)?, &tail)?
        } else {
            let logs: Vec<Basic> = positive
                .iter()
                .map(|(g, e)| m2(e, &log(g)?))
                .collect::<PolyResult<_>>()?;
            let tail: Basic = if rest != Basic::one() {
                log(&rest)?
            } else {
                Basic::zero()
            };
            a2(&add_all(&logs)?, &tail)?
        };
        Ok(if rewritten == *node { None } else { Some(rewritten) })
    }

    /// The points where a branch of `f` changes, the unplaced factors and
    /// the undecided kinks (`_breakpoints`).
    #[allow(clippy::type_complexity)]
    fn breakpoints(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        full: bool,
    ) -> PolyResult<Option<(Vec<Basic>, Vec<Basic>, Vec<Basic>)>> {
        let Some((kinks_inside, kinks_undecided)) = self.kink_placement(f, x, a, b)? else {
            return Ok(None);
        };
        let mut points: Vec<Basic> = kinks_inside;
        let mut unplaced: Vec<Basic> = Vec::new();
        for (_, _, factors) in self.nodes(f, x, full)? {
            for (g, e) in factors {
                if !full && !even(&e) {
                    continue;
                }
                match self.zeros(&g, x, a, b)? {
                    None => {
                        if !unplaced.contains(&g) {
                            unplaced.push(g)
                        }
                    }
                    Some(z) => points.extend(z),
                }
            }
        }
        let placed: Vec<Basic> = if points.is_empty() {
            Vec::new()
        } else {
            match self.points_in(&distinct(&points), a, b)? {
                None => return Ok(None),
                Some(p) => p,
            }
        };
        Ok(Some((placed, unplaced, kinks_undecided)))
    }

    fn split_at(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        points: &[Basic],
        depth: usize,
        branch: bool,
        unplaced: &[Basic],
        full: bool,
    ) -> OptCV {
        let mut bounds: Vec<Basic> = vec![a.clone()];
        bounds.extend(points.iter().cloned());
        bounds.push(b.clone());
        let mut total: ConditionalValue = zero_cv();
        for w in bounds.windows(2) {
            let (lo, hi) = (&w[0], &w[1]);
            let piece: Basic = if branch {
                match self.branch(f, x, lo, hi, unplaced, full)? {
                    None => return Ok(None),
                    Some(p) => p,
                }
            } else {
                f.clone()
            };
            let Some(found) = self.integrate(&piece, x, lo, hi, depth + 1, !full, full)? else {
                return Ok(None);
            };
            if has_bad(&found.value) {
                return Ok(None);
            }
            total = total.add(&found)?;
        }
        if has_bad(&total.value) {
            return Ok(None);
        }
        Ok(Some(total))
    }

    fn split_signs(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        depth: usize,
        full: bool,
    ) -> PolyResult<(bool, Option<ConditionalValue>)> {
        if !has_kinks(f) && self.nodes(f, x, full)?.is_empty() {
            return Ok((false, None));
        }
        let Some((points, unplaced, undecided)) = self.breakpoints(f, x, a, b, full)? else {
            if full || !moving_conditions(f, x) {
                return Ok((false, None));
            }
            // conditions of a Piecewise which move with the parameters at points which are not found
            // (x**2 + y**2 <= 1, whose points exist for |y| <= 1 only): no method on the whole range, which
            // reads the integrand as one analytic function of the parameters (creative telescoping, from the
            // derivatives of the branches, gave 0 for the chord of the unit disc, sympy/sympy#32181 PI5 with
            // sympy/sympy#27358), but the cells of the cylindrical decomposition
            return Ok((true, self.piecewise_by_ranges(f, x, a, b)?));
        };
        if !undecided.is_empty() {
            if !self.cases || full {
                return Ok((false, None));
            }
            let marked: Vec<(Basic, bool)> = undecided.into_iter().map(|p| (p, false)).collect();
            return Ok((true, self.cases_of(f, x, a, b, &marked, depth)?));
        }
        if points.is_empty() {
            let Some(piece) = self.branch(f, x, a, b, &unplaced, full)? else {
                return Ok((false, None));
            };
            if piece == *f {
                return Ok((false, None));
            }
            return Ok((false, self.integrate(&piece, x, a, b, depth + 1, !full, full)?));
        }
        Ok((false, self.split_at(f, x, a, b, &points, depth, true, &unplaced, full)?))
    }

    /// A `Piecewise` whose conditions put `x` against the parameters, defined everywhere
    /// (its last condition true): each branch integrated over the part of the range where it
    /// applies, its condition and none before it, by the cylindrical decomposition with the
    /// parameters first ([`crate::integrals::regions::integrate_by_ranges`]), which gives the
    /// cases of the parameters; the range taken in both orders when the order of its ends is
    /// not known. `None` when a part is not integrated (a condition which is not polynomial,
    /// an inner integral not found, the time limit) (`_piecewise_by_ranges`).
    fn piecewise_by_ranges(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        use crate::core::logic::{and_, not_};
        use crate::core::relational as rl;
        if !matches!(f.head(), Head::Piecewise) {
            return Ok(None);
        }
        let branches: Vec<(Basic, Basic)> = pairs(f);
        if !branches.last().is_some_and(|(_, condition)| is_true_b(condition)) {
            // (undefined where no condition holds: the value has a condition on the measure of that set)
            return Ok(None);
        }
        let parameters: Vec<Basic> = parameters_of(f, x, a, b);
        if parameters.is_empty() {
            return Ok(None);
        }
        let mut ranges: Vec<(i64, &Basic, &Basic)> = Vec::new();
        if self.holds(rl::ge(a, b))? != Some(true) {
            ranges.push((1, a, b));
        }
        if self.holds(rl::le(a, b))? != Some(true) {
            ranges.push((-1, b, a));
        }
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 2.0);
        let mut total: Basic = Basic::zero();
        let mut outside: Vec<Basic> = Vec::new();
        for (value, condition) in branches {
            let mut all: Vec<Basic> = vec![condition.clone()];
            all.extend(outside.iter().cloned());
            let place: Basic = and_(&all);
            outside.push(not_(&condition));
            if is_false_b(&place) || value == Basic::zero() {
                continue;
            }
            for (orientation, lower, upper) in &ranges {
                let mut region: Vec<Basic> = vec![place.clone()];
                if **lower != neg_oo() {
                    region.push(rl::gt(x, lower)?);
                }
                if **upper != oo() {
                    region.push(rl::lt(x, upper)?);
                }
                let region: Basic = and_(&region);
                let part = crate::timeout::attempt_within(budget, || {
                    crate::integrals::regions::integrate_by_ranges_with(
                        &value,
                        &region,
                        Some(std::slice::from_ref(x)),
                        &self.assumptions,
                        None,
                        "lebesgue",
                        None,
                        Some(&parameters),
                    )
                })?;
                let Some(part) = part.filter(|p| {
                    !is_unevaluated(p) && !has_bad(p) && !has_head(p, &|h| matches!(h, Head::IntegralByRanges))
                }) else {
                    return Ok(None);
                };
                total = a2(&total, &m2(&int(*orientation), &part)?)?;
            }
        }
        Ok(Some(ConditionalValue::new(total, true_b())))
    }

    /// `f` split by the signs of its factors when none changes sign inside
    /// (`_signed_form`).
    pub fn signed_form(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> R {
        if self.nodes(f, x, true)?.is_empty() {
            return Ok(f.clone());
        }
        let Some((points, unplaced, undecided)) = self.breakpoints(f, x, a, b, true)? else {
            return Ok(f.clone());
        };
        if !points.is_empty() || !undecided.is_empty() {
            return Ok(f.clone());
        }
        Ok(self.branch(f, x, a, b, &unplaced, true)?.unwrap_or_else(|| f.clone()))
    }

    fn split_branches(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        depth: usize,
    ) -> PolyResult<(bool, Option<ConditionalValue>)> {
        self.split_signs(f, x, a, b, depth, false)
    }

    fn split_powers(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        Ok(self.split_signs(f, x, a, b, depth, true)?.1)
    }

    fn split_singularities(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        depth: usize,
    ) -> PolyResult<(bool, Option<ConditionalValue>)> {
        if has_kinks(f) {
            return Ok((false, None));
        }
        let Some((points, undecided)) = self.singular_placement(f, x, a, b)? else {
            return Ok((false, None));
        };
        if !undecided.is_empty() {
            if !self.cases {
                return Ok((false, None));
            }
            let marked: Vec<(Basic, bool)> = undecided.into_iter().map(|p| (p, true)).collect();
            return Ok((true, self.cases_of(f, x, a, b, &marked, depth)?));
        }
        if points.is_empty() {
            return Ok((false, None));
        }
        if !(self.principal_value || self.finite_part || self.regularize)
            && pole_of_an_entire_quotient(f, x, &points, true)?
        {
            // a simple pole of entire/polynomial inside the range, where the numerator is not zero: no value, finite or
            // infinite, but at the zeros of that value (x*sin(a*x)/(x**2 - b**2) over (0, oo) for positive a and b
            // spent 120 s on the pieces)
            return Ok((true, None));
        }
        Ok((true, self.split_at(f, x, a, b, &points, depth, false, &[], false)?))
    }

    // -- the cases of the parameters

    /// The integral for every position of the points against the
    /// endpoints which the assumptions do not settle (`_cases`).
    fn cases_of(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, points: &[(Basic, bool)], depth: usize) -> OptCV {
        if points.len() > MAX_CASE_POINTS {
            return Ok(None);
        }
        let alternatives: Vec<Vec<(Basic, i32)>> = points
            .iter()
            .map(|(p, singular)| positions(p, a, b, *singular))
            .collect::<PolyResult<_>>()?;
        // the product of the alternatives, the first varying slowest
        let mut combinations: Vec<Vec<(Basic, i32)>> = vec![Vec::new()];
        for options in &alternatives {
            let mut next: Vec<Vec<(Basic, i32)>> = Vec::new();
            for c in &combinations {
                for o in options {
                    let mut d = c.clone();
                    d.push(o.clone());
                    next.push(d);
                }
            }
            combinations = next;
        }
        let mut cases: Vec<(Basic, Vec<Basic>, bool)> = Vec::new();
        for combination in &combinations {
            let mut conjuncts: Vec<Basic> = Vec::new();
            for (c, _) in combination {
                if matches!(c.head(), Head::And) {
                    conjuncts.extend(c.args().iter().cloned());
                } else {
                    conjuncts.push(c.clone());
                }
            }
            let squared: Vec<Basic> = conjuncts.iter().map(|c| self.squared(c)).collect::<PolyResult<_>>()?;
            let Some(condition) = self.reduced(&squared)? else {
                continue;
            };
            let inside: Vec<Basic> = points
                .iter()
                .zip(combination)
                .filter(|(_, (_, position))| *position != 0)
                .map(|((p, _), _)| p.clone())
                .collect();
            if !(self.principal_value || self.finite_part || self.regularize)
                && pole_of_an_entire_quotient(f, x, &inside, false)?
            {
                // a pole of entire/polynomial inside, where the numerator is not zero: divergent in the whole case but
                // for the zeros of that value (x*sin(a*x)/(x**2 - b**2) over (0, oo) with real a, b came back
                // unevaluated after 95-190 s, the antiderivative and the methods of each case spent on a divergent
                // integral)
                continue;
            }
            cases.push((condition, inside, combination.iter().any(|(_, p)| *p < 0)));
        }
        if cases.is_empty() {
            return Ok(None);
        }
        let known: Option<Basic> = if self.searched_in_vain(f) {
            None
        } else {
            crate::integrals::antiderivative::antiderivative(f, x, &self.assumptions, false)?
        };
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 4.0);
        let mut results: Vec<(Basic, Basic)> = Vec::new();
        // the condition of the method with each value found (a candidate of another case holds under it alone)
        let mut conditions_of: HashMap<Basic, Basic> = HashMap::new();
        for (condition, inside, reversed) in &cases {
            let mut ordered: Vec<(i64, Basic)> = Vec::new();
            for (_, value) in &results {
                ordered.push((ops(value)?, value.clone()));
            }
            ordered.sort_by_key(|item| item.0);
            let candidates: Vec<(Basic, Basic)> = ordered
                .into_iter()
                .map(|(_, v)| {
                    let holds: Basic = conditions_of.get(&v).cloned().unwrap_or_else(true_b);
                    (v, holds)
                })
                .collect();
            let assumptions: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(condition));
            let found: Option<ConditionalValue> = crate::timeout::attempt_within(budget, || {
                self.case_value(
                    f,
                    x,
                    a,
                    b,
                    inside,
                    *reversed,
                    &assumptions,
                    depth,
                    known.as_ref(),
                    &candidates,
                )
            })?
            .flatten();
            let Some(found) = found else {
                continue;
            };
            if has_infinity(&found.value) {
                continue;
            }
            let mut case: Basic =
                canonical_relations(&crate::core::logic::and_(&[condition.clone(), found.condition.clone()]))?;
            if !is_true_b(&found.condition) && matches!(case.head(), Head::And) {
                let mut parts: Vec<(i64, Basic)> = Vec::new();
                for part in case.args() {
                    parts.push((ops(part)?, part.clone()));
                }
                // sorted by the number of operations, the largest first (stable)
                parts.sort_by_key(|p| std::cmp::Reverse(p.0));
                let parts: Vec<Basic> = parts.into_iter().map(|(_, p)| p).collect();
                let Some(reduced) = self.reduced(&parts)? else {
                    continue;
                };
                case = canonical_relations(&reduced)?;
            }
            case = strict_where_undefined(&case, &found.value)?;
            if crate::settings::settings().numerical_checks
                && verify_numerically(
                    &found.value,
                    f,
                    x,
                    a,
                    b,
                    &with(&self.assumptions, std::slice::from_ref(&case)),
                    2,
                    inside,
                )? == Some(false)
            {
                continue;
            }
            conditions_of
                .entry(found.value.clone())
                .or_insert_with(|| found.condition.clone());
            results.push((case, found.value));
        }
        let mut joined: Vec<(Basic, Basic)> = Vec::new();
        for (condition, value) in self.joined(&results, f, x, a, b)? {
            joined.push((merged_disjunction(&condition)?, value));
        }
        if joined.is_empty() {
            return Ok(None);
        }
        if joined.len() == 1 {
            let (c, v) = joined.remove(0);
            return Ok(Some(ConditionalValue::new(v, c)));
        }
        let pieces: Vec<Basic> = joined
            .iter()
            .map(|(c, v)| Basic::new(Head::ExprCondPair, vec![v.clone(), c.clone()]))
            .collect();
        let conditions: Vec<Basic> = joined.iter().map(|(c, _)| c.clone()).collect();
        Ok(Some(ConditionalValue::new(
            Basic::new(Head::Piecewise, pieces),
            crate::core::logic::or_(&conditions),
        )))
    }

    /// A relation `k*sqrt(u) > e` written without the root (`_squared`).
    fn squared(&self, condition: &Basic) -> R {
        use crate::core::basic::RelOp;
        use crate::core::relational as rl;
        let Some(op) = rel_op(condition).filter(|op| matches!(op, RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge))
        else {
            return Ok(condition.clone());
        };
        let (lhs, rhs) = (&condition.args()[0], &condition.args()[1]);
        for (side, other, flipped) in [(lhs, rhs, false), (rhs, lhs, true)] {
            let (k, root) = crate::core::expr::as_coeff_mul(side);
            if !(root.is_pow() && root.args()[1] == Basic::half() && k.as_rational().is_some_and(|r| *r != Rat::ZERO))
                || other.has(&root)
            {
                continue;
            }
            let bound: Basic = d2(other, &k)?;
            let mut greater: bool = matches!(op, RelOp::Gt | RelOp::Ge) != flipped;
            if k.as_rational().is_some_and(|r| *r < Rat::ZERO) {
                greater = !greater;
            }
            let strict: bool = matches!(op, RelOp::Gt | RelOp::Lt);
            let u: Basic = root.args()[0].clone();
            if self.holds(rl::lt(&bound, &Basic::zero()))? == Some(true) {
                return Ok(crate::core::logic::boolean(greater));
            }
            if self.holds(rl::ge(&bound, &Basic::zero()))? != Some(true) {
                return Ok(condition.clone());
            }
            let square: Basic = p2(&bound, &int(2))?;
            return match (greater, strict) {
                (true, true) => rl::gt(&u, &square),
                (true, false) => rl::ge(&u, &square),
                (false, true) => rl::lt(&u, &square),
                (false, false) => rl::le(&u, &square),
            };
        }
        Ok(condition.clone())
    }

    /// The conjunction without the conditions which follow from the
    /// others, `None` when unsatisfiable (`_reduced`).
    fn reduced(&self, conjuncts: &[Basic]) -> PolyResult<Option<Basic>> {
        use crate::assumptions::sat::{satisfiable, Sat};
        let mut kept: Vec<Basic> = conjuncts.to_vec();
        for part in &kept {
            if self.ask(part)? == Some(false) {
                return Ok(None);
            }
        }
        if matches!(
            satisfiable(&crate::core::logic::and_(&kept), &self.assumptions, None)?,
            Sat::Unsatisfiable
        ) {
            return Ok(None);
        }
        for part in kept.clone() {
            let others: Vec<Basic> = kept.iter().filter(|q| **q != part).cloned().collect();
            let mut related: BTreeSet<Basic> = BTreeSet::new();
            for q in others.iter().chain(self.assumptions.iter()) {
                related.extend(q.free_symbols());
            }
            if !part.free_symbols().iter().any(|s| related.contains(s)) {
                continue;
            }
            if matches!(
                satisfiable(
                    &crate::core::logic::not_(&part),
                    &with(&self.assumptions, &others),
                    None
                )?,
                Sat::Unsatisfiable
            ) {
                kept.retain(|q| *q != part);
            }
        }
        Ok(Some(crate::core::logic::and_(&kept)))
    }

    /// The integral in one case, under its assumptions; the values of the
    /// earlier cases (`candidates`), each with the condition under which it
    /// was found, are tried under it (`_case_value`).
    #[allow(clippy::too_many_arguments)]
    fn case_value(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        inside: &[Basic],
        reversed: bool,
        assumptions: &[Basic],
        depth: usize,
        known: Option<&Basic>,
        candidates: &[(Basic, Basic)],
    ) -> OptCV {
        use crate::integrals::antiderivative::{one_sided_limit, real_logarithms};
        let mut f: Basic = f.clone();
        if !inside.is_empty() && rational_function(&f, std::slice::from_ref(x)) {
            let cancelled: Basic = crate::polys::polytools::cancel(&f, &[])?;
            let denominator: Basic = crate::core::expr::as_numer_denom(&cancelled)?.1;
            for s in inside {
                if crate::polys::polytools::cancel(&subs(&denominator, x, s)?, &[])? == Basic::zero() {
                    return Ok(None);
                }
            }
        }
        let integrator: Integrator = Integrator::new(
            assumptions,
            self.parametric,
            self.principal_value,
            self.finite_part,
            self.regularize,
            false,
        );
        let (lower, upper) = if reversed { (b, a) } else { (a, b) };
        let ordered: Option<Placement> = integrator.place(inside, lower, upper)?;
        if let (Some((points, _)), Some(known)) = (&ordered, known) {
            if !points.is_empty() {
                let real: Basic = real_logarithms(known, x)?;
                for s in points {
                    for side in ["-", "+"] {
                        if let Some(v) = one_sided_limit(&real, x, s, side, assumptions)? {
                            if v == oo() || v == neg_oo() {
                                return Ok(None);
                            }
                        }
                    }
                }
            }
        }
        for (candidate, holds) in candidates {
            // (under the condition of the method which found it: the value of x**a/(x + b) over (0, 1) for a > -1
            // and b > 0 was taken for b < -1 with no condition on a, the samples a <= -1, where the integral
            // diverges, checking nothing, and it was a finite value of the divergent integral at a = -3/2, b = -2)
            let under: Vec<Basic> = if is_true_b(holds) {
                assumptions.to_vec()
            } else {
                with(assumptions, std::slice::from_ref(holds))
            };
            if crate::settings::settings().numerical_checks
                && verify_numerically(candidate, &f, x, a, b, &under, 3, inside)? == Some(true)
            {
                return Ok(Some(ConditionalValue::new(candidate.clone(), holds.clone())));
            }
        }
        if inside.is_empty() && has_kinks(&f) {
            if let Some((i, u)) = integrator.kink_placement(&f, x, lower, upper)? {
                if i.is_empty() && u.is_empty() {
                    if let Some(branch) = integrator.branch(&f, x, lower, upper, &[], false)? {
                        f = branch;
                    }
                }
            }
        }
        if let Some(found) = integrator.last(&f, x, a, b, depth)? {
            if !has_head(&found.value, &|h| matches!(h, Head::Piecewise)) {
                return Ok(Some(found));
            }
        }
        if let (Some((points, undecided)), Some(known)) = (&ordered, known) {
            if undecided.is_empty() {
                let mut bounds: Vec<Basic> = vec![lower.clone()];
                bounds.extend(points.iter().cloned());
                bounds.push(upper.clone());
                let mut total: Option<ConditionalValue> = Some(zero_cv());
                for w in bounds.windows(2) {
                    let piece: Option<ConditionalValue> =
                        integrator.antiderivative_method(&f, x, &w[0], &w[1], depth, false, Some(known))?;
                    if let Some(p) = &piece {
                        if has_infinity(&p.value) {
                            return Ok(None);
                        }
                    }
                    total = match (total, piece) {
                        (Some(t), Some(p)) => Some(t.add(&p)?),
                        _ => None,
                    };
                }
                if let Some(total) = total {
                    return Ok(Some(if reversed { total.scaled(&int(-1))? } else { total }));
                }
            }
        }
        integrator.integrate(&f, x, a, b, depth, true, false)
    }

    /// The cases with equal values joined (`_joined`).
    fn joined(
        &self,
        results: &[(Basic, Basic)],
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
    ) -> PolyResult<Vec<(Basic, Basic)>> {
        let agrees = |value: &Basic, condition: &Basic| -> PolyResult<bool> {
            Ok(crate::settings::settings().numerical_checks
                && verify_numerically(
                    value,
                    f,
                    x,
                    a,
                    b,
                    &with(&self.assumptions, std::slice::from_ref(condition)),
                    3,
                    &[],
                )? == Some(true))
        };
        let mut sorted: Vec<(i64, String, Basic, Basic)> = Vec::new();
        for (c, v) in results {
            sorted.push((ops(v)?, v.to_string(), c.clone(), v.clone()));
        }
        sorted.sort_by(|p, q| (p.0, &p.1).cmp(&(q.0, &q.1)));
        let mut joined: Vec<(Vec<Basic>, Basic)> = Vec::new();
        for (_, _, condition, value) in sorted {
            let mut placed: bool = false;
            for entry in joined.iter_mut() {
                if entry.1 == value || agrees(&entry.1, &condition)? {
                    entry.0.push(condition.clone());
                    placed = true;
                    break;
                }
            }
            if !placed {
                joined.push((vec![condition], value));
            }
        }
        let mut merged: Vec<(Vec<Basic>, Basic)> = Vec::new();
        for (conditions, value) in joined.into_iter().rev() {
            let mut placed: bool = false;
            for entry in merged.iter_mut() {
                let mut all: bool = true;
                for c in &conditions {
                    if !agrees(&entry.1, c)? {
                        all = false;
                        break;
                    }
                }
                if all {
                    entry.0.extend(conditions.iter().cloned());
                    placed = true;
                    break;
                }
            }
            if !placed {
                merged.push((conditions, value));
            }
        }
        Ok(merged
            .into_iter()
            .rev()
            .map(|(cs, v)| (crate::core::logic::or_(&cs), v))
            .collect())
    }

    // -- the methods on a plain piece

    fn finish(&self, found: Option<ConditionalValue>) -> OptCV {
        let Some(found) = found else {
            return Ok(None);
        };
        if has_bad(&found.value) {
            return Ok(None);
        }
        let Some(condition) = crate::integrals::conditions::decide(&found.condition, &self.assumptions)? else {
            return Ok(None);
        };
        Ok(Some(ConditionalValue::new(found.value, condition)))
    }

    fn mellin_on(&self, g: &Basic, t: &Basic, cutoff: Option<&str>) -> OptCV {
        for candidate in forms(g, t, &self.assumptions)? {
            if let Some(found) =
                crate::integrals::marichev::mellin_integrate(&candidate, t, &self.assumptions, cutoff, self.regularize)?
            {
                self.continued.set(true);
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    // -- the strategies

    fn canonical(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        let t: Basic = fresh("t", &[(Predicate::positive, true)]);
        let (zero, one) = (Basic::zero(), Basic::one());
        let g = || subs(f, x, &t);
        if *a == zero && *b == oo() {
            let mut found: Option<ConditionalValue> = self.mellin_on(&g()?, &t, None)?;
            if found.is_none() && has_any_function(f, &[Function::Exp]) {
                found = self.exponential_substitution(f, x, a, b)?;
            }
            if found.is_none() {
                found = self.series_mellin(&g()?, &t)?;
            }
            return self.finish(found);
        }
        if *a == zero && *b == one {
            return self.finish(self.mellin_on(&g()?, &t, Some("lower"))?);
        }
        if *a == one && *b == oo() {
            return self.finish(self.mellin_on(&g()?, &t, Some("upper"))?);
        }
        if *a == neg_oo() && *b == oo() && has_any_function(f, &[Function::Exp]) {
            return self.finish(self.exponential_substitution(f, x, a, b)?);
        }
        Ok(None)
    }

    fn mapped(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let t: Basic = fresh("t", &[(Predicate::positive, true)]);
        let zero: Basic = Basic::zero();
        if *a == neg_oo() && *b == oo() {
            let Some(right) = self.integrate(f, x, &zero, &oo(), depth + 1, false, true)? else {
                return Ok(None);
            };
            let Some(left) = self.integrate(f, x, &neg_oo(), &zero, depth + 1, false, true)? else {
                return Ok(None);
            };
            let total: ConditionalValue = left.add(&right)?;
            let mut symbols: BTreeSet<Basic> = f.free_symbols();
            symbols.extend(total.condition.free_symbols());
            symbols.remove(x);
            if holds_nowhere(&total.condition, &sorted_symbols(symbols), &self.assumptions)? {
                return Ok(None);
            }
            return Ok(Some(total));
        }
        if *a == neg_oo() {
            return self.integrate(&subs(f, x, &s2(b, &t)?)?, &t, &zero, &oo(), depth + 1, false, true);
        }
        if *b == oo() {
            if *a == zero {
                return Ok(None);
            }
            return self.integrate(&shift(f, x, &t, a)?, &t, &zero, &oo(), depth + 1, false, true);
        }
        if *a == zero {
            if *b == Basic::one() {
                return Ok(None);
            }
            if self.holds(crate::core::relational::gt(b, &zero))? != Some(true) {
                return Ok(None);
            }
            let g: Basic = m2(&subs(f, x, &m2(b, &t)?)?, b)?;
            return self.integrate(&g, &t, &zero, &Basic::one(), depth + 1, false, true);
        }
        let length: Basic = s2(b, a)?;
        let g: Basic = m2(&subs(f, x, &a2(a, &m2(&length, &t)?)?)?, &length)?;
        if let Some(found) = self.integrate(&g, &t, &zero, &Basic::one(), depth + 1, false, true)? {
            return Ok(Some(found));
        }
        let g: Basic = m2(&subs(f, x, &s2(b, &m2(&length, &t)?)?)?, &length)?;
        self.integrate(&g, &t, &zero, &Basic::one(), depth + 1, false, true)
    }

    fn series_mellin(&self, g: &Basic, t: &Basic) -> OptCV {
        let s: Basic = fresh("s", &[]);
        let Some(found) = crate::integrals::brackets::mellin_transform_series(g, t, &s, &[])? else {
            return Ok(None);
        };
        let transform: Basic = found.transform.clone();
        let mut value: Basic = subs(&transform, &s, &Basic::one())?;
        if has_infinity(&value) {
            let limited: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                crate::core::limits::limit(&transform, &s, &Basic::one(), "+")
            })?;
            // (an unevaluated limit is no value: the integral of sin(a*x)*sin(b*x)/x over (0, oo) was the Limit of
            // a Piecewise in the transform's variable at 1, whose evaluation for |a| > |b| had -I*pi/2 besides
            // log((a + b)/(a - b))/2)
            match limited {
                Some(l) if !has_infinity(&l) && !has_head(&l, &|h| matches!(h, Head::Limit)) && !l.has(&s) => value = l,
                _ => return Ok(None),
            }
        }
        let (lower, upper) = &found.strip;
        let mut parts: Vec<Basic> = Vec::new();
        if *lower != neg_oo() {
            parts.push(crate::core::relational::lt(lower, &Basic::one())?);
        }
        if *upper != oo() {
            parts.push(crate::core::relational::gt(upper, &Basic::one())?);
        }
        parts.push(found.condition.clone());
        self.continued.set(true);
        Ok(Some(ConditionalValue::new(value, crate::core::logic::and_(&parts))))
    }

    fn exponential_substitution(&self, f: &Basic, x: &Basic, a: &Basic, _b: &Basic) -> OptCV {
        let Some(c) = exponential_generator(f, x, *a == Basic::zero())? else {
            return Ok(None);
        };
        let u: Basic = fresh("u", &[(Predicate::positive, true)]);
        let log_u: Basic = log(&u)?;
        let at: Basic = d2(&subs(f, x, &d2(&log_u, &c)?)?, &m2(&c, &u)?)?;
        let g: Basic = denest(&powers_of_logarithms(&at, &u)?, &self.assumptions)?;
        if g.has(&log_u) && !log_powers_only(&g, &u)? {
            return Ok(None);
        }
        let negative: bool = yes(&c, Predicate::negative);
        let sign: Basic = if negative { int(-1) } else { Basic::one() };
        let cutoff: Option<&str> = if *a == Basic::zero() {
            Some(if negative { "lower" } else { "upper" })
        } else {
            None
        };
        let found: Option<ConditionalValue> = self.mellin_on(&g, &u, cutoff)?;
        match found {
            None => Ok(None),
            Some(v) => Ok(Some(v.scaled(&sign)?)),
        }
    }

    fn inversion(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let (zero, one) = (Basic::zero(), Basic::one());
        if !((*a == one && *b == oo()) || (*a == zero && *b == one)) {
            return Ok(None);
        }
        let u: Basic = fresh("u", &[(Predicate::positive, true)]);
        let g: Basic = denest(&d2(&subs(f, x, &d2(&one, &u)?)?, &p2(&u, &int(2))?)?, &self.assumptions)?;
        let cutoff: &str = if *b == oo() { "lower" } else { "upper" };
        let mut found: Option<ConditionalValue> = self.finish(self.mellin_on(&g, &u, Some(cutoff))?)?;
        if found.is_none() && *b == oo() {
            // the other methods on (0, 1), where the Mellin transform is not found: log(t)/(t**2 - 1) over (1, oo)
            // is log(u)/(u**2 - 1) over (0, 1), pi**2/8 (it came back unevaluated, and with it the integral over
            // (0, oo), cut at the removable singularity 1)
            found = self.integrate(&g, &u, &zero, &one, depth + 1, false, true)?;
        }
        Ok(found)
    }

    fn trigonometric(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if !has_trigonometric(f) || infinite(a) || infinite(b) {
            return Ok(None);
        }
        let (Some(ka), Some(kb)) = (quarter(a)?, quarter(b)?) else {
            return Ok(None);
        };
        let half_pi: Basic = d2(&Basic::pi(), &int(2))?;
        let zero: Basic = Basic::zero();
        if kb - ka > 1 {
            let t: Basic = fresh("t", &[]);
            let mut total: ConditionalValue = zero_cv();
            for k in ka..kb {
                let shifted: Basic = subs(f, x, &a2(&t, &m2(&int(k), &half_pi)?)?)?;
                let Some(piece) = self.integrate(&shifted, &t, &zero, &half_pi, depth + 1, false, true)? else {
                    return Ok(None);
                };
                total = total.add(&piece)?;
            }
            return Ok(Some(total));
        }
        if ka != 0 {
            let t: Basic = fresh("t", &[]);
            let shifted: Basic = subs(f, x, &a2(&t, &m2(&int(ka), &half_pi)?)?)?;
            return self.integrate(&shifted, &t, &zero, &half_pi, depth + 1, false, true);
        }
        let u: Basic = fresh("u", &[(Predicate::positive, true)]);
        let f: Basic = self.signed_form(f, x, &zero, &half_pi)?;
        let jacobian: Basic = m2(
            &m2(&int(2), &p2(&u, &Basic::half())?)?,
            &p2(&s2(&Basic::one(), &u)?, &Basic::half())?,
        )?;
        let g: Basic = d2(&arcsine_substitution(&f, x, &u)?, &jacobian)?;
        let g: Basic = denest(&g, &self.assumptions)?;
        let g: Basic = self.signed_form(&g, &u, &zero, &Basic::one())?;
        if has_any_function(&g, &[Function::Asin]) {
            return Ok(None);
        }
        if let Some(found) = self.finish(self.mellin_on(&g, &u, Some("lower"))?)? {
            return Ok(Some(found));
        }
        self.integrate(&g, &u, &zero, &Basic::one(), depth + 1, false, true)
    }

    fn mean_value(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        if !has_trigonometric(f) || infinite(a) || infinite(b) {
            return Ok(None);
        }
        self.finish(crate::integrals::periodic::mean_value_integral(f, x, a, b)?)
    }

    fn partial_period(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let found = self.finish(crate::integrals::residues::partial_period_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
        )?)?;
        if found.is_some() && depth == 0 {
            self.cases_found.set(true);
        }
        Ok(found)
    }

    fn residues(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        self.finish(crate::integrals::residues::residue_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
        )?)
    }

    fn real_parts(&self, condition: &Basic) -> R {
        let mut replacement: HashMap<Basic, Basic> = HashMap::new();
        for node in condition.atoms(Some(&|n: &Basic| {
            n.is_function(Function::Re) || n.is_function(Function::Im)
        })) {
            let p: &Basic = &node.args()[0];
            if matches!(p.head(), Head::Symbol(_) | Head::Dummy(..))
                && (yes(p, Predicate::extended_real)
                    || self.ask(&crate::assumptions::facts::element(p, &Basic::atom(Head::Reals))?)? == Some(true))
            {
                replacement.insert(
                    node.clone(),
                    if node.is_function(Function::Re) {
                        p.clone()
                    } else {
                        Basic::zero()
                    },
                );
            }
        }
        if replacement.is_empty() {
            return Ok(condition.clone());
        }
        crate::core::function::xreplace_evaluated(condition, &replacement)
    }

    fn radicals(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if a.has(x) || b.has(x) {
            return Ok(None);
        }
        if let Some(between) = self.radical_between_ends(f, x, a, b)? {
            return Ok(Some(between));
        }
        if crate::integrals::radicals::quadratic_radical_antiderivative(f, x, &[], true, true)?.is_none() {
            return Ok(None);
        }
        self.under_budget(|| self.antiderivative_method(f, x, a, b, depth, false, None), 4.0)
    }

    /// A polynomial with the square root of a quadratic between ends with
    /// parameters ([`crate::integrals::quadraticradicals`]), when the
    /// assumptions prove every sign its form depends on
    /// ([`Self::has_one_radical_form`]): the form is then the one at any
    /// sample (the bug: `2*sqrt(1 - x**2 - y**2)` for `y` from 0 to `sqrt(1
    /// - x**2)` and `0 < x < 1` had a value with logarithms at complex
    /// numbers after the general antiderivative, which is not integrated in
    /// `x`: a quarter of the unit ball took two minutes)
    /// (`_radical_between_ends`).
    fn radical_between_ends(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        if !crate::settings::settings().numerical_checks || (a.free_symbols().is_empty() && b.free_symbols().is_empty())
        {
            return Ok(None);
        }
        if !self.has_one_radical_form(f, x, a, b)? {
            return Ok(None);
        }
        let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {}, {})", f, a, b));
        let Some(values) = sample(&parameters_of(f, x, a, b), &self.assumptions, &mut rng)? else {
            return Ok(None);
        };
        let value: Option<Basic> = crate::timeout::attempt_within(Some(1.0), || {
            crate::integrals::quadraticradicals::quadratic_radical_integral(f, x, a, b, Some(&values))
        })?
        .flatten();
        let Some(value) = value else {
            return Ok(None);
        };
        if verify_numerically(&value, f, x, a, b, &self.assumptions, 2, &[])? != Some(true) {
            return Ok(None);
        }
        self.finish(Some(ConditionalValue::new(value, true_b())))
    }

    /// Whether the signs which the form of a square root of a quadratic
    /// between the ends reads at a sample are the same for all the
    /// parameters under the assumptions: `f` is a polynomial times
    /// half-integer powers of polynomials `u` of degree one, or of degree
    /// two and concave, nonnegative at both ends and so on the whole range;
    /// the product of the `u` has a leading coefficient of one sign, and its
    /// derivative one sign at an end with a root (`_has_one_radical_form`).
    pub fn has_one_radical_form(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
        use crate::core::expr::{polynomial_like, PolynomialKind};
        use crate::core::function::derivative;
        use crate::core::relational as rl;
        if infinite(a) || infinite(b) || self.holds(rl::le(a, b))? != Some(true) {
            return Ok(false);
        }
        let zero: Basic = Basic::zero();
        let is_polynomial =
            |e: &Basic| polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Polynomial) == Some(true);
        let second = |e: &Basic| -> R { derivative(&derivative(e, x)?, x) };
        let mut product: Basic = Basic::one();
        for part in mul_args(f) {
            if is_polynomial(&part) {
                continue;
            }
            let half: bool = part.is_pow()
                && part.args()[1]
                    .as_rational()
                    .is_some_and(|r| crate::numbers::denom(r) == Int::from(2));
            if !half {
                return Ok(false);
            }
            let u: Basic = expand(&part.args()[0])?;
            if !is_polynomial(&u) || derivative(&second(&u)?, x)? != zero {
                return Ok(false);
            }
            let bend: Basic = expand(&second(&u)?)?;
            if bend != zero && self.holds(rl::lt(&bend, &zero))? != Some(true) {
                return Ok(false);
            }
            for end in [a, b] {
                if self.holds(rl::ge(&expand(&subs(&u, x, end)?)?, &zero))? != Some(true) {
                    return Ok(false);
                }
            }
            product = m2(&product, &u)?;
        }
        let product: Basic = expand(&product)?;
        if !product.has(x) || derivative(&second(&product)?, x)? != zero {
            return Ok(false);
        }
        let mut signs: Vec<Basic> = vec![expand(&second(&product)?)?];
        for end in [a, b] {
            let symbols: Vec<Basic> = end.free_symbols().into_iter().collect();
            if !end.is_rational_class() && polynomial_like(end, &symbols, PolynomialKind::Rational) != Some(true) {
                signs.push(expand(&subs(&derivative(&product, x)?, x, end)?)?);
            }
        }
        for e in &signs {
            if *e != zero && self.holds(rl::gt(e, &zero))? != Some(true) && self.holds(rl::lt(e, &zero))? != Some(true)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// `atan(u) + atan(1/u)` written `pi/2` where `u` is positive on the range
    /// (`-pi/2` where negative): `(atan(x**(1/3)) + atan(x**(-1/3)))*log(x)/(x**2
    /// + 1)` over `(0, oo)` is `pi/2*log(x)/(x**2 + 1)`, which is 0 (Maxima's
    /// `rtestint` 75). On a finite range `atan(1/u)` alone, `u` a polynomial of
    /// one sign there, is written `pi/2 - atan(u)` (`-pi/2 - atan(u)`)
    /// (`_arctangent_pairs`).
    fn arctangent_pairs(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> R {
        use crate::core::expr::{polynomial_like, PolynomialKind};
        use crate::core::relational as rl;
        if !has_any_function(f, &[Function::Atan]) {
            return Ok(f.clone());
        }
        let orientation: i64 = if self.holds(rl::ge(a, &Basic::zero()))? == Some(true) {
            1
        } else if self.holds(rl::le(b, &Basic::zero()))? == Some(true) {
            -1
        } else {
            return Ok(f.clone());
        };
        let signed: Basic = fresh(&x.to_string(), &[(Predicate::positive, true)]);
        let pairs_of = |node: &Basic| -> R {
            let terms: Vec<Basic> = node.args().to_vec();
            for (i, first) in terms.iter().enumerate() {
                if !first.is_function(Function::Atan) || !first.has(x) {
                    continue;
                }
                let u: &Basic = &first.args()[0];
                for (j, second) in terms.iter().enumerate() {
                    if j <= i || !second.is_function(Function::Atan) {
                        continue;
                    }
                    let v: &Basic = &second.args()[0];
                    if crate::polys::polytools::cancel(&s2(&m2(u, v)?, &Basic::one())?, &[])? != Basic::zero() {
                        continue;
                    }
                    let Some(positive) = is(&subs(u, x, &m2(&int(orientation), &signed)?)?, Predicate::positive) else {
                        continue;
                    };
                    let mut rest: Vec<Basic> = terms
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != i && *k != j)
                        .map(|(_, t)| t.clone())
                        .collect();
                    let half_pi: Basic = d2(&Basic::pi(), &int(2))?;
                    rest.push(if positive { half_pi } else { ng(&half_pi)? });
                    return add_all(&rest);
                }
            }
            Ok(node.clone())
        };
        let paired: Basic = replace_where(
            f,
            &|n: &Basic| n.is_add() && has_any_function(n, &[Function::Atan]),
            &pairs_of,
        )?;
        if infinite(a) || infinite(b) {
            return Ok(paired);
        }
        let reciprocal = |node: &Basic| -> bool {
            if !node.is_function(Function::Atan) {
                return false;
            }
            let argument: &Basic = &node.args()[0];
            argument.is_pow()
                && argument.args()[1] == Basic::negative_one()
                && argument.args()[0].has(x)
                && polynomial_like(&argument.args()[0], std::slice::from_ref(x), PolynomialKind::Polynomial)
                    == Some(true)
        };
        let complement = |node: &Basic| -> R {
            // (known bugs, batch 31) atan(1/u) of a polynomial u of one sign on a finite range: pi/2 - atan(u) (or
            // -pi/2 - atan(u)), bounded terms which the antiderivatives take at once: atan(1/x) over (0, 1), the
            // case c = 0 of atan(1/(x - c)), spent 10 s on the Mellin route, beyond the budget of the case
            let u: &Basic = &node.args()[0].args()[0];
            let inside: Basic = subs(u, x, &m2(&int(orientation), &signed)?)?;
            let half_pi: Basic = d2(&Basic::pi(), &int(2))?;
            if is(&inside, Predicate::positive) == Some(true) {
                return s2(&half_pi, &apply(Function::Atan, std::slice::from_ref(u))?);
            }
            if is(&inside, Predicate::negative) == Some(true) {
                return s2(&ng(&half_pi)?, &apply(Function::Atan, std::slice::from_ref(u))?);
            }
            Ok(node.clone())
        };
        replace_where(&paired, &reciprocal, &complement)
    }

    fn quick_antiderivative(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        use crate::integrals::antiderivative::{by_parts_shape, quick_shape};
        if a.has(x) || b.has(x) || !quick_shape(f, x)? {
            return Ok(None);
        }
        if (infinite(a) || infinite(b)) && !by_parts_shape(f, x)? {
            return Ok(None);
        }
        self.under_budget(|| self.generic_antiderivative(f, x, a, b, depth), 4.0)
    }

    fn generic_antiderivative(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if a.has(x) || b.has(x) {
            return Ok(None);
        }
        let Some(big_f) = crate::integrals::antiderivative::antiderivative(f, x, &self.assumptions, false)? else {
            return Ok(None);
        };
        let generic: Basic = crate::integrals::antiderivative::generic_antiderivative(&big_f, x)?;
        if generic == big_f {
            return self.antiderivative_method(f, x, a, b, depth, false, Some(&big_f));
        }
        let Some(found) = self.evaluated_antiderivative(&generic, f, x, a, b)? else {
            return Ok(None);
        };
        if found.value.has(&oo()) || found.value.has(&neg_oo()) {
            return Ok(None);
        }
        if crate::settings::settings().numerical_checks
            && verify_numerically(&found.value, f, x, a, b, &self.assumptions, 2, &[])? != Some(true)
        {
            return Ok(None);
        }
        let Some(hidden) = self.hidden_isolated_values(&big_f, &found.value, f, x, a, b)? else {
            return Ok(None);
        };
        if hidden.is_empty() {
            return self.finish(Some(found));
        }
        let mut pieces: Vec<Basic> = hidden
            .into_iter()
            .map(|(v, c)| Basic::new(Head::ExprCondPair, vec![v, c]))
            .collect();
        pieces.push(Basic::new(Head::ExprCondPair, vec![found.value.clone(), true_b()]));
        self.finish(Some(ConditionalValue::new(
            Basic::new(Head::Piecewise, pieces),
            found.condition,
        )))
    }

    /// The cases of the isolated values of the parameters which the
    /// generic branch of the antiderivative `big_f` drops and at which the
    /// generic `value` of the integral is defined, so that the driver,
    /// which looks for the points where the value is undefined, does not
    /// find them; each from `big_f` at its point. Under the flags of an
    /// integer parameter the value can lose its singular points
    /// (`-4*sin(pi*n)/(n*(n**2 - 4))` is `0`). `None` when the integral at
    /// such a point is not found. The bug: the integral of
    /// `sin(x)**2*cos(n*x)` over `(-pi, pi)` for a positive integer `n` was
    /// `0`, without its value `-pi/2` at `n = 2`, and the Fourier series of
    /// `sin(x)**2` had no terms but its constant
    /// (`_hidden_isolated_values`).
    fn hidden_isolated_values(
        &self,
        big_f: &Basic,
        value: &Basic,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
    ) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
        use crate::special_values::{
            condition_point, equality_points, point_assumptions, point_condition, undefined_at,
        };
        let mut symbols: BTreeSet<Basic> = big_f.free_symbols();
        symbols.remove(x);
        let parameters: Vec<Basic> = sorted_symbols(symbols);
        let mut points: Vec<crate::special_values::Point> = Vec::new();
        for node in big_f.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Piecewise))) {
            let mut found: Vec<crate::special_values::Point> = equality_points(&node, &parameters)?;
            let node_pairs: Vec<(Basic, Basic)> = pairs(&node);
            if node.args().len() == 2 && node_pairs.len() == 2 {
                // (the form of the rules for a single value,
                // Piecewise((generic, Ne(n, 2)), (special, True)))
                let first: &Basic = &node_pairs[0].1;
                if matches!(first.head(), Head::Relational(crate::core::basic::RelOp::Ne)) {
                    let equation: Basic = crate::core::relational::eq(&first.args()[0], &first.args()[1])?;
                    if let Some(point) = condition_point(&equation)? {
                        if !point.is_empty() && point.iter().all(|(p, _)| parameters.contains(p)) {
                            found.push(point);
                        }
                    }
                }
            }
            for point in found {
                if !points.contains(&point) {
                    points.push(point);
                }
            }
        }
        let mut cases: Vec<(Basic, Basic)> = Vec::new();
        for point in points {
            if point_assumptions(&point, &self.assumptions)?.is_none() || undefined_at(value, &point)? {
                continue;
            }
            let g: Basic = xr(f, &point)?;
            let (lower, upper): (Basic, Basic) = (xr(a, &point)?, xr(b, &point)?);
            let Some(at) = self.evaluated_antiderivative(&xr(big_f, &point)?, &g, x, &lower, &upper)? else {
                return Ok(None);
            };
            if !is_true_b(&at.condition)
                || has_head(&at.value, &|h| {
                    matches!(
                        h,
                        Head::Infinity | Head::NegativeInfinity | Head::NaN | Head::ComplexInfinity
                    )
                })
            {
                return Ok(None);
            }
            if crate::settings::settings().numerical_checks
                && verify_numerically(&at.value, &g, x, &lower, &upper, &self.assumptions, 2, &[])? != Some(true)
            {
                return Ok(None);
            }
            if at.value != xr(value, &point)? {
                cases.push((at.value, point_condition(&point)?));
            }
        }
        Ok(Some(cases))
    }

    #[allow(clippy::too_many_arguments)]
    fn antiderivative_method(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        _depth: usize,
        late: bool,
        known: Option<&Basic>,
    ) -> OptCV {
        if a.has(x) || b.has(x) {
            return Ok(None);
        }
        if known.is_none() && !late && self.searched_in_vain(f) {
            // the cases of the parameters looked for it under the same assumptions, an eighth of the time limit
            // ago (the bug: the search which failed for the regions of log(t**2 + a)/(t**2 + b) over (0, oo) was
            // made again here, four seconds each)
            return Ok(None);
        }
        let Some(found) = crate::integrals::antiderivative::antiderivative_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
            late,
            known,
            None,
        )?
        else {
            return Ok(None);
        };
        if found.value == oo() || found.value == neg_oo() {
            if crate::settings::settings().numerical_checks && quadrature_converges(f, x, a, b, &self.assumptions)? {
                return Ok(None);
            }
            return self.finish(Some(found));
        }
        if crate::settings::settings().numerical_checks
            && verify_numerically(&found.value, f, x, a, b, &self.assumptions, 2, &[])? != Some(true)
        {
            return Ok(None);
        }
        self.finish(Some(found))
    }

    fn radical_substitution(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if f.is_add() {
            return Ok(None);
        }
        let Some((q, n)) = radical_base(f, x)? else {
            return Ok(None);
        };
        let u: Basic = fresh("u", &[(Predicate::positive, true)]);
        let Some((x_u, lower, upper)) = self.radical_inverse(&q, n, x, &u, a, b)? else {
            return Ok(None);
        };
        let jacobian: Basic = crate::core::function::derivative(&x_u, &u)?;
        let g: Basic = denest(
            &crate::core::function::expand_log(&m2(&subs(f, x, &x_u)?, &jacobian)?, true, false, false)?,
            &self.assumptions,
        )?;
        if g.has(x) || radical_bases(&g, &u).len() >= radical_bases(f, x).len() {
            return Ok(None);
        }
        self.under_budget(|| self.integrate(&g, &u, &lower, &upper, depth + 1, false, true), 2.0)
    }

    fn under_budget(&self, compute: impl FnOnce() -> OptCV, share: f64) -> OptCV {
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / share);
        Ok(crate::timeout::attempt_within(budget, compute)?.flatten())
    }

    #[allow(clippy::type_complexity)]
    fn radical_inverse(
        &self,
        q: &Basic,
        n: i64,
        x: &Basic,
        u: &Basic,
        a: &Basic,
        b: &Basic,
    ) -> PolyResult<Option<(Basic, Basic, Basic)>> {
        use crate::core::relational as rl;
        let Some(cs) = coefficients(q, x)? else {
            return Ok(None);
        };
        let zero: Basic = Basic::zero();
        if cs.len() == 2 {
            let (p, r) = (cs[1].clone(), cs[0].clone());
            let mut ends: Vec<Basic> = Vec::new();
            for end in [a, b] {
                if infinite(end) {
                    if self.holds(rl::gt(&m2(&p, end)?, &zero))? != Some(true) {
                        return Ok(None);
                    }
                    ends.push(oo());
                    continue;
                }
                let value: Basic = subs(q, x, end)?;
                if self.holds(rl::ge(&value, &zero))? != Some(true) {
                    return Ok(None);
                }
                ends.push(simplest_root(&p2(&value, &rat(1, n))?)?);
            }
            let x_u: Basic = d2(&s2(&p2(u, &int(n))?, &r)?, &p)?;
            return Ok(Some((x_u, ends[0].clone(), ends[1].clone())));
        }
        if cs.len() != 3 || n != 2 || !(is_number(a) && is_number(b)) {
            return Ok(None);
        }
        let (big_a, big_b, big_c) = (cs[2].clone(), cs[1].clone(), cs[0].clone());
        let vertex: Basic = ng(&d2(&big_b, &m2(&int(2), &big_a)?)?)?;
        if !(self.holds(rl::ge(a, &vertex))? == Some(true) || self.holds(rl::le(b, &vertex))? == Some(true)) {
            return Ok(None);
        }
        let mut ends: Vec<Basic> = Vec::new();
        for end in [a, b] {
            if infinite(end) {
                if self.holds(rl::gt(&big_a, &zero))? != Some(true) {
                    return Ok(None);
                }
                ends.push(oo());
                continue;
            }
            let value: Basic = subs(q, x, end)?;
            if self.holds(rl::ge(&value, &zero))? != Some(true) {
                return Ok(None);
            }
            ends.push(p2(&value, &Basic::half())?);
        }
        let sample: Basic = self.sample(a, b)?;
        for sign in [Basic::one(), int(-1)] {
            let discriminant: Basic = s2(
                &p2(&big_b, &int(2))?,
                &m2(&m2(&int(4), &big_a)?, &s2(&big_c, &p2(u, &int(2))?)?)?,
            )?;
            let x_u: Basic = d2(
                &a2(&ng(&big_b)?, &m2(&sign, &p2(&discriminant, &Basic::half())?)?)?,
                &m2(&int(2), &big_a)?,
            )?;
            let back: Basic = subs(&x_u, u, &p2(&subs(q, x, &sample)?, &Basic::half())?)?;
            if self.holds(rl::eq(&back, &sample))? == Some(true) {
                return Ok(Some((x_u, ends[0].clone(), ends[1].clone())));
            }
        }
        Ok(None)
    }

    fn completed_square(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if f.is_add() || (!infinite(a) && !infinite(b)) {
            return Ok(None);
        }
        let Some((q, _)) = radical_base(f, x)? else {
            return Ok(None);
        };
        let Some(cs) = coefficients(&q, x)? else {
            return Ok(None);
        };
        if cs.len() != 3 {
            return Ok(None);
        }
        let (big_a, big_b) = (cs[2].clone(), cs[1].clone());
        if big_b == Basic::zero() {
            return Ok(None);
        }
        let c: Basic = d2(&big_b, &m2(&int(2), &big_a)?)?;
        let u: Basic = fresh("u", &[(Predicate::real, true)]);
        let g: Basic = expand(&subs(f, x, &s2(&u, &c)?)?)?;
        let g: Basic = replace_where(&g, &|n: &Basic| n.is_pow() && n.has(&u), &|n: &Basic| {
            p2(&expand(&n.args()[0])?, &n.args()[1])
        })?;
        let lower: Basic = if !infinite(a) { a2(a, &c)? } else { a.clone() };
        let upper: Basic = if !infinite(b) { a2(b, &c)? } else { b.clone() };
        self.under_budget(|| self.integrate(&g, &u, &lower, &upper, depth + 1, false, true), 2.0)
    }

    fn tangent_substitution(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        use crate::core::relational as rl;
        if f.is_add() || !has_trigonometric(f) || infinite(a) || infinite(b) {
            return Ok(None);
        }
        let trig = |n: &Basic| matches!(n.head(), Head::Function(g) if TRIGONOMETRIC.contains(g));
        let mut placeholders: HashMap<Basic, Basic> = HashMap::new();
        let mut names: Vec<Basic> = vec![x.clone()];
        for node in f.atoms(Some(&trig)) {
            if node.has(x) {
                let w: Basic = fresh("w", &[]);
                names.push(w.clone());
                placeholders.insert(node.clone(), w);
            }
        }
        let replaced: Basic = crate::core::function::xreplace_evaluated(f, &placeholders)?;
        if rational_function(&replaced, &names) {
            return Ok(None);
        }
        let mut g: Basic = f.clone();
        let mut needs_expansion: bool = false;
        for node in f.atoms(Some(&trig)) {
            if node.has(x) && crate::integrals::mellin::monomial(&node.args()[0], x)?.is_none() {
                needs_expansion = true;
            }
        }
        if needs_expansion {
            let mut hints = crate::core::function::Hints::DEFAULT;
            hints.mul = false;
            hints.multinomial = false;
            hints.power_base = false;
            hints.power_exp = false;
            hints.log = false;
            hints.trig = true;
            g = crate::core::function::expand_with_hints(f, Some(&hints), None)?;
        }
        let mut k: Option<Basic> = None;
        for node in g.atoms(Some(&trig)) {
            if !node.has(x) {
                continue;
            }
            let Some((c, e)) = crate::integrals::mellin::monomial(&node.args()[0], x)? else {
                return Ok(None);
            };
            if e != Basic::one() || k.as_ref().is_some_and(|k| *k != c) {
                return Ok(None);
            }
            k = Some(c);
        }
        let Some(frequency) = k else {
            return Ok(None);
        };
        if self.holds(rl::gt(&frequency, &Basic::zero()))? != Some(true) {
            return Ok(None);
        }
        for half in [false, true] {
            let width: Basic = if half { Basic::pi() } else { d2(&Basic::pi(), &int(2))? };
            if self.holds(rl::ge(&m2(&frequency, a)?, &ng(&width)?))? != Some(true)
                || self.holds(rl::le(&m2(&frequency, b)?, &width))? != Some(true)
            {
                continue;
            }
            let t: Basic = if self.holds(rl::ge(a, &Basic::zero()))? == Some(true) {
                fresh("t", &[(Predicate::positive, true)])
            } else {
                fresh("t", &[(Predicate::real, true)])
            };
            let one: Basic = Basic::one();
            let t2: Basic = p2(&t, &int(2))?;
            let (sine, cosine, jacobian) = if half {
                (
                    d2(&m2(&int(2), &t)?, &a2(&one, &t2)?)?,
                    d2(&s2(&one, &t2)?, &a2(&one, &t2)?)?,
                    d2(&int(2), &m2(&frequency, &a2(&one, &t2)?)?)?,
                )
            } else {
                let root: Basic = p2(&a2(&one, &t2)?, &Basic::half())?;
                (
                    d2(&t, &root)?,
                    d2(&one, &root)?,
                    d2(&one, &m2(&frequency, &a2(&one, &t2)?)?)?,
                )
            };
            let mut replacement: HashMap<Basic, Basic> = HashMap::new();
            for node in g.atoms(Some(&trig)) {
                if !node.has(x) {
                    continue;
                }
                let Head::Function(fun) = node.head() else {
                    unreachable!()
                };
                let value: Basic = match fun {
                    Function::Sin => sine.clone(),
                    Function::Cos => cosine.clone(),
                    Function::Tan => d2(&sine, &cosine)?,
                    Function::Cot => d2(&cosine, &sine)?,
                    Function::Sec => d2(&one, &cosine)?,
                    Function::Csc => d2(&one, &sine)?,
                    _ => return Ok(None),
                };
                replacement.insert(node.clone(), value);
            }
            let at = |e: &Basic| -> R {
                if half {
                    tangent_of(&d2(&m2(&frequency, e)?, &int(2))?)
                } else {
                    tangent_of(&m2(&frequency, e)?)
                }
            };
            let (lower, upper) = (at(a)?, at(b)?);
            let h: Basic = m2(&crate::core::function::xreplace_evaluated(&g, &replacement)?, &jacobian)?;
            let h: Basic = replace_where(
                &h,
                &|n: &Basic| n.is_pow() && rational_of(&n.args()[1]).is_some_and(|(_, q)| q != 1) && n.has(&t),
                &|n: &Basic| {
                    p2(
                        &crate::polys::polytools::factor(
                            &crate::polys::rationaltools::together(&n.args()[0], false, true)?,
                            &[],
                            false,
                            true,
                        )?,
                        &n.args()[1],
                    )
                },
            )?;
            let h: Basic = denest(&h, &self.assumptions)?;
            let h: Basic = flattened_powers(&h, &t, &lower, &upper)?;
            if h.has(x) || !algebraic(&h, &t)? {
                continue;
            }
            if let Some(value) =
                self.under_budget(|| self.integrate(&h, &t, &lower, &upper, depth + 1, false, true), 2.0)?
            {
                return Ok(Some(value));
            }
        }
        Ok(None)
    }

    fn asymptotic_divergence(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        if has_head(f, &|h| matches!(h, Head::Piecewise))
            || has_any_function(f, &[Function::Heaviside, Function::Abs, Function::Sign])
            || self.regularize
            || self.finite_part
        {
            return Ok(None);
        }
        let mut verdicts: Vec<Basic> = Vec::new();
        for (end, side) in [(a, "+"), (b, "-")] {
            if infinite(end) {
                // the tail by its leading term in 1/x (the bug: atan(a*x)/x over (0, oo), the integral of
                // atan(a*x)/(x*(1 + b**2*x**2)) at b = 0, spent 15 s of methods and came back unevaluated)
                if let Some(verdict) = self.divergence_at_infinity(f, x, end)? {
                    verdicts.push(verdict);
                }
                continue;
            }
            if !is_number(end) || finite_at(f, x, end)? {
                continue;
            }
            if let Some(verdict) = self.divergence_at(f, x, end, side)? {
                verdicts.push(verdict);
            }
        }
        if verdicts.is_empty() || verdicts.iter().any(|v| *v != verdicts[0]) {
            return Ok(None);
        }
        let Some(singular) =
            crate::timeout::attempt_within(crate::settings::settings().timeout.map(|t| t / 8.0), || {
                singular_points(f, x, a, b)
            })?
            .flatten()
        else {
            return Ok(None);
        };
        match self.place(&singular, a, b)? {
            Some((inside, undecided)) if inside.is_empty() && undecided.is_empty() => {}
            _ => return Ok(None),
        }
        if crate::settings::settings().numerical_checks && quadrature_converges(f, x, a, b, &self.assumptions)? {
            return Ok(None);
        }
        Ok(Some(ConditionalValue::new(verdicts.remove(0), true_b())))
    }

    /// The infinity of the product of an exponential and an algebraic
    /// function which keeps one sign on the range, where the exponent tends
    /// to `oo` at a finite end of it or at a singularity inside, `exp(-c/x)`
    /// over `(-1, 1)` for `c > 0`. For `c >= 0` the condition is `Ne(c, 0)`
    /// (the bug: the antiderivative of `exp(-x**2/y)` in exponential
    /// integrals and its limits spent the time limit on an integral with no
    /// value) (`_exponential_divergence`).
    pub fn exponential_divergence(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        use crate::assumptions::ask::ask;
        use crate::core::relational as rl;
        if self.finite_part || self.regularize || !has_any_function(f, &[Function::Exp]) {
            return Ok(None);
        }
        for (point, side) in self.approaches(f, x, a, b)? {
            let Some(growth) = self.exponential_growth(f, x, &point, side)? else {
                continue;
            };
            let inside: Vec<Basic> = with(&self.assumptions, &[rl::gt(x, a)?, rl::lt(x, b)?]);
            let (above, below) = crate::core::expr::as_numer_denom(&growth.exponent)?;
            for part in [&above, &below] {
                let real: Basic = crate::assumptions::facts::element(part, &Basic::atom(Head::Reals))?;
                if ask(&real, &inside, None)? != Some(true) {
                    return Ok(None);
                }
            }
            for unit in [1i64, -1] {
                let signed: Basic = m2(&int(unit), &growth.rest)?;
                if ask(&rl::ge(&signed, &Basic::zero())?, &inside, None)? != Some(true) {
                    continue;
                }
                let infinity: Basic = if unit == 1 { oo() } else { neg_oo() };
                if self.holds(rl::gt(&growth.coefficient, &Basic::zero()))? == Some(true) {
                    return Ok(Some(ConditionalValue::new(infinity, true_b())));
                }
                // the isolated values of the parameters where c is 0 are
                // for the special values of the caller
                self.cases_found.set(true);
                let condition: Basic = rl::ne(&growth.coefficient, &Basic::zero())?;
                return Ok(Some(ConditionalValue::new(infinity, condition)));
            }
        }
        Ok(None)
    }

    /// The ends of the range and the singularities of `f` inside, each with
    /// the sides from which the range reaches them (`_approaches`).
    fn approaches(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Vec<(Basic, &'static str)>> {
        let mut found: Vec<(Basic, &'static str)> = vec![(a.clone(), "+"), (b.clone(), "-")];
        if let Some((inside, _)) = self.singular_placement(f, x, a, b)? {
            for point in inside {
                found.push((point.clone(), "-"));
                found.push((point, "+"));
            }
        }
        Ok(found)
    }

    /// For `f = g*exp(u)` with `u` rational in `x` and `g` a product of
    /// rational powers of polynomials in `x`, `u`, the coefficient `c` of
    /// its pole `c/h**k` at the finite point `end` (`h` the distance to it
    /// on the `side`) and `g`, when `c >= 0` is known and `c` is not zero:
    /// where `c > 0`, `Abs(f)` grows faster than every power of `1/h` and is
    /// not integrable there. `None` otherwise (`exponential_growth`).
    fn exponential_growth(&self, f: &Basic, x: &Basic, end: &Basic, side: &str) -> PolyResult<Option<Growth>> {
        use crate::core::expr::{as_numer_denom, polynomial_like, PolynomialKind};
        use crate::core::relational as rl;
        if infinite(end) {
            return Ok(None);
        }
        let of_kind = |e: &Basic, kind: PolynomialKind| polynomial_like(e, std::slice::from_ref(x), kind) == Some(true);
        let (exponentials, others): (Vec<Basic>, Vec<Basic>) = mul_args(&combined_exponentials(f, Some(x))?)
            .into_iter()
            .partition(|e| e.is_function(Function::Exp) && e.has(x));
        let [exponential] = exponentials.as_slice() else {
            return Ok(None);
        };
        let exponent: &Basic = &exponential.args()[0];
        if !of_kind(exponent, PolynomialKind::Rational) {
            return Ok(None);
        }
        for part in &others {
            let base: &Basic = if part.is_pow() && part.args()[1].is_rational_class() {
                &part.args()[0]
            } else {
                part
            };
            if !of_kind(base, PolynomialKind::Polynomial) {
                return Ok(None);
            }
        }
        let together = |e: &Basic| crate::polys::rationaltools::together(e, false, true);
        let h: Basic = fresh("h", &[(Predicate::positive, true)]);
        let point: Basic = if side == "+" { a2(end, &h)? } else { s2(end, &h)? };
        let (numerator, denominator) = as_numer_denom(&together(&subs(exponent, x, &point)?)?)?;
        let (Some(above), Some(below)) = (lowest_term(&numerator, &h)?, lowest_term(&denominator, &h)?) else {
            return Ok(None);
        };
        if above.1 >= below.1 {
            return Ok(None);
        }
        let coefficient: Basic = d2(&above.0, &below.0)?;
        if self.holds(rl::ge(&coefficient, &Basic::zero()))? != Some(true)
            || self.holds(rl::eq(&coefficient, &Basic::zero()))? == Some(true)
        {
            return Ok(None);
        }
        Ok(Some(Growth {
            exponent: together(exponent)?,
            coefficient,
            rest: mul_all(&others)?,
        }))
    }

    /// Whether `f` is not absolutely integrable over `(a, b)` except at
    /// isolated values of its parameters, since it grows like `exp(c/h**k)`
    /// at an end of the range or at a singularity inside
    /// (`diverges_exponentially`).
    pub(crate) fn diverges_exponentially(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
        if !has_any_function(f, &[Function::Exp]) {
            return Ok(false);
        }
        for (point, side) in self.approaches(f, x, a, b)? {
            if self.exponential_growth(f, x, &point, side)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The signed infinity the integral of `f` diverges to at `end` by its
    /// leading term there, `None` for an integrable end or an undecided sign
    /// (`_divergence_at`).
    pub fn divergence_at(&self, f: &Basic, x: &Basic, end: &Basic, side: &str) -> PolyResult<Option<Basic>> {
        if let Some(exact) = rational_pole_divergence(f, x, end, side)? {
            return Ok(Some(exact));
        }
        let h: Basic = fresh("h", &[(Predicate::positive, true)]);
        let point: Basic = if side == "+" { a2(end, &h)? } else { s2(end, &h)? };
        self.leading_divergence(&subs(f, x, &point)?, &h)
    }

    /// The signed infinity the integral of `f` diverges to at the infinite
    /// `end`: that of `f(1/h)/h**2` (`f(-1/h)/h**2` at `-oo`) at `h = 0` from
    /// above, read off its leading term; `None` for an integrable tail or an
    /// undecided one (an oscillating one has no leading term)
    /// (`_divergence_at_infinity`).
    fn divergence_at_infinity(&self, f: &Basic, x: &Basic, end: &Basic) -> PolyResult<Option<Basic>> {
        use crate::core::relational as rl;
        let h: Basic = fresh("h", &[(Predicate::positive, true)]);
        let point: Basic = d2(&int(if *end == oo() { 1 } else { -1 }), &h)?;
        let g: Basic = d2(&subs(f, x, &point)?, &p2(&h, &int(2))?)?;
        if !g.has(&h) {
            return Ok(None);
        }
        // the parameters of known sign as symbols with that sign, which the series uses (atan(a/h)/h for a > 0
        // leads with pi/(2*h); under the statement a > 0 the coefficient is I*log(-I*a)/2 - I*log(I*a)/2)
        let mut signed: Vec<(Basic, Basic)> = Vec::new();
        let mut symbols: BTreeSet<Basic> = g.free_symbols();
        symbols.remove(&h);
        for p in sorted_symbols(symbols) {
            let name: String = crate::integrals::antiderivative::symbol_name(&p);
            if self.holds(rl::gt(&p, &Basic::zero()))? == Some(true) {
                signed.push((p, fresh(&name, &[(Predicate::positive, true)])));
            } else if self.holds(rl::lt(&p, &Basic::zero()))? == Some(true) {
                signed.push((p, fresh(&name, &[(Predicate::negative, true)])));
            }
        }
        self.leading_divergence(&xr(&g, &signed)?, &h)
    }

    /// The signed infinity of the integral of `g` at `h = 0` from above by
    /// the leading term `c*h**p` of `g`, `p <= -1` (`_leading_divergence`).
    fn leading_divergence(&self, g: &Basic, h: &Basic) -> PolyResult<Option<Basic>> {
        use crate::core::relational as rl;
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 8.0);
        let found =
            crate::timeout::attempt_within(budget, || crate::core::series::leadterm(g, h, None, &Basic::zero()));
        let (coefficient, exponent) = match found {
            Ok(Some(found)) => found,
            Ok(None) => return Ok(None),
            // a part which is not ported yet is no answer: it propagates
            Err(crate::error::PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
                return Err(crate::error::PolyError::NotImplemented(m))
            }
            Err(
                crate::error::PolyError::Value(_)
                | crate::error::PolyError::NotImplemented(_)
                | crate::error::PolyError::Pole(_)
                | crate::error::PolyError::Type(_),
            ) => return Ok(None),
            Err(e) => return Err(e),
        };
        if coefficient.has(h)
            || !is_number(&exponent)
            || is(&exponent, Predicate::extended_real) != Some(true)
            || !is_true_b(&rl::le(&exponent, &int(-1))?)
        {
            return Ok(None);
        }
        if exponent == int(-1) && has_any_function(&coefficient, &[Function::Log]) {
            return Ok(None);
        }
        for (relation, infinity) in [
            (rl::gt(&coefficient, &Basic::zero()), oo()),
            (rl::lt(&coefficient, &Basic::zero()), neg_oo()),
        ] {
            match self.holds(relation) {
                Ok(Some(true)) => return Ok(Some(infinity)),
                Ok(_) => {}
                // a coefficient which is not real has no signed infinity (the
                // bug: -(2/5 + 4*I/5), at the pole 1/2 of 1/((x - 1/2)*(x -
                // I)), raised out of the method)
                Err(e) if crate::error::is_non_real_comparison(&e) => return Ok(None),
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    /// A sum, or a product which expands to one, of binomial differentials
    /// with non-elementary integrals ([`Self::binomial_differential`]) and a
    /// rational function, the parts integrated separately, before the range
    /// is mapped to `(0, 1)`, which hides the binomials: `x + 3 - sqrt(x**4 +
    /// 2*x)/x` over `(-3, -3/2)` spent the whole time limit on its mapped
    /// form and stayed unevaluated. The value is kept only when every part is
    /// finite (`_binomial_terms`).
    fn binomial_terms(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        use crate::integrals::algebraic::{binomial_exponents, chebyshev_elementary};
        let free: BTreeSet<Basic> = f.free_symbols();
        if free.len() != 1 || !free.contains(x) {
            return Ok(None);
        }
        let is_rational = |t: &Basic| rational_function(t, std::slice::from_ref(x));
        let mut terms: Vec<Basic> = add_args(f);
        for t in &terms {
            if !is_rational(t) && binomial_exponents(t, x)?.is_none() {
                terms = add_args(&expand(f)?);
                break;
            }
        }
        let (rational, binomials): (Vec<Basic>, Vec<Basic>) = terms.iter().cloned().partition(is_rational);
        if terms.len() < 2 || binomials.is_empty() {
            return Ok(None);
        }
        for t in &binomials {
            match binomial_exponents(t, x)? {
                Some(binomial) if !chebyshev_elementary(&binomial) => {}
                _ => return Ok(None),
            }
        }
        let mut total: Option<ConditionalValue> =
            self.integrate(&add_all(&rational)?, x, a, b, depth + 1, false, false)?;
        for t in &binomials {
            let Some(before) = total.filter(|v| yes(&v.value, Predicate::finite)) else {
                return Ok(None);
            };
            let (constant, rest) = crate::core::expr::as_independent(t, x, false)?;
            total = match self.binomial_differential(&rest, x, a, b, depth)? {
                None => None,
                Some(found) => Some(before.add(&found.scaled(&constant)?)?),
            };
        }
        match total {
            Some(total) if !has_infinity(&total.value) && !has_bad(&total.value) => self.finish(Some(total)),
            _ => Ok(None),
        }
    }

    fn binomial_differential(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        use crate::integrals::algebraic::{binomial_exponents, chebyshev_elementary};
        if f.free_symbols() != std::iter::once(x.clone()).collect::<BTreeSet<Basic>>()
            || a.has(x)
            || b.has(x)
            || !yes(a, Predicate::finite)
            || !yes(b, Predicate::finite)
        {
            return Ok(None);
        }
        let radical: bool = f
            .atoms(Some(&|n: &Basic| n.is_pow()))
            .iter()
            .any(|n| n.args()[1].as_rational().is_some_and(|r| !r.is_int()) && n.args()[0].has(x));
        if !radical {
            return Ok(None);
        }
        let Some(binomial) = binomial_exponents(f, x)? else {
            return Ok(None);
        };
        if chebyshev_elementary(&binomial) {
            return Ok(None);
        }
        let ratio: Basic = ng(&d2(&binomial.b, &binomial.a)?)?;
        if is(&ratio, Predicate::extended_real) != Some(true) {
            return Ok(None);
        }
        let n_basic: Basic = Basic::from_rational(binomial.n.clone());
        let boundary: Basic = p2(
            &crate::functions::elementary::complexes::abs_(&ratio)?,
            &d2(&int(-1), &n_basic)?,
        )?;
        let n_integer: bool = binomial.n.is_int();
        let mut candidates: Vec<Basic> = Vec::new();
        for side in [1i64, -1] {
            if (side == 1 || n_integer) && yes(&m2(&ratio, &p2(&int(side), &n_basic)?)?, Predicate::extended_positive) {
                candidates.push(m2(&int(side), &boundary)?);
            }
        }
        let Some(cuts) = self.points_in(&distinct(&candidates), a, b)? else {
            return Ok(None);
        };
        for cheap in 0..3 {
            let found: Option<ConditionalValue> = match cheap {
                0 => self.table(f, x, a, b, depth)?,
                1 => self.canonical(f, x, a, b, depth)?,
                _ => self.elliptic(f, x, a, b, depth)?,
            };
            if found.is_some() {
                return Ok(found);
            }
        }
        let compute = || -> OptCV {
            let Some(known) =
                crate::integrals::indefinite::verified_antiderivative(f, x, &self.assumptions, Some(&["binomial"]))?
            else {
                return Ok(None);
            };
            let mut bounds: Vec<Basic> = vec![a.clone()];
            bounds.extend(cuts.iter().cloned());
            bounds.push(b.clone());
            let mut total: ConditionalValue = zero_cv();
            for w in bounds.windows(2) {
                let Some(piece) = self.antiderivative_method(f, x, &w[0], &w[1], depth, false, Some(&known.0))? else {
                    return Ok(None);
                };
                total = total.add(&piece)?;
            }
            self.finish(Some(total))
        };
        self.under_budget(compute, 2.0)
    }

    /// (`_branch_cuts`)
    fn branch_cuts(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        let compute = || -> OptCV {
            Ok(
                branchcuts::continuous_definite_integral(f, x, a, b, None, &self.assumptions)?
                    .map(|value| ConditionalValue::new(value, true_b())),
            )
        };
        self.finish(self.under_budget(compute, 2.0)?)
    }

    /// (`_oscillatory`)
    fn oscillatory(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        self.finish(self.under_budget(|| residues::oscillatory_integral(f, x, a, b, &self.assumptions), 2.0)?)
    }

    /// (`_symbolic_order`)
    fn symbolic_order(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        self.finish(self.under_budget(
            || symbolic_order::symbolic_order_integral(f, x, a, b, &self.assumptions),
            2.0,
        )?)
    }

    /// (`_half_integer_bessel`)
    fn half_integer_bessel(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        self.finish(self.under_budget(
            || symbolic_order::half_integer_bessel_integral(f, x, a, b, &self.assumptions),
            4.0,
        )?)
    }

    /// (`_gaussian_laurent`)
    fn gaussian_laurent(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        self.finish(self.under_budget(
            || gaussian_laurent::gaussian_laurent_integral(f, x, a, b, &self.assumptions),
            2.0,
        )?)
    }

    /// (`_series_values`)
    fn series_values(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        let found: Option<ConditionalValue> =
            self.finish(self.under_budget(|| series_values::series_value(f, x, a, b, &self.assumptions), 4.0)?)?;
        // an unevaluated Sum is not a closed form: definite_integral returns one only when asked for (series, a
        // decision of 2027-01-01, docs/conventions.md)
        Ok(found.filter(|found| !has_head(&found.value, &|h| matches!(h, Head::Sum))))
    }

    fn late_antiderivative(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        self.antiderivative_method(f, x, a, b, depth, true, None)
    }

    fn termwise(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let mut terms: Vec<Basic> = add_args(f);
        if terms.len() < 2 {
            terms = add_args(&expand(f)?);
            if terms.len() < 2 || terms.len() > TERMWISE_LIMIT {
                return Ok(None);
            }
        } else if terms.len() > TERMWISE_LIMIT {
            return Ok(None);
        }
        let mut total: Option<ConditionalValue> = None;
        for term in &terms {
            let Some(found) = self.integrate(term, x, a, b, depth + 1, false, false)? else {
                return Ok(None);
            };
            if has_infinity(&found.value) {
                return Ok(None);
            }
            total = Some(match total {
                None => found,
                Some(t) => t.add(&found)?,
            });
        }
        let Some(total) = total else {
            return Ok(None);
        };
        if crate::settings::settings().numerical_checks
            && verify_numerically(&total.value, f, x, a, b, &self.assumptions, 2, &[])? == Some(false)
        {
            return Ok(None);
        }
        self.finish(Some(total))
    }

    /// An integrand of period `T`, `2*pi/T` an integer, over a range of whole
    /// periods shorter than `2*pi`: `(b - a)/(2*pi)` times the integral over
    /// `(0, 2*pi)`, where the residues apply (the bug: `1/(1 -
    /// p**2*cos(x)**2)` over `(0, pi)` under `0 < p < 1` was left unevaluated,
    /// `2*pi/sqrt(1 - p**2)` over `(0, 2*pi)`; the derivative in
    /// sympy/sympy#30869) (`_whole_shorter_periods`).
    fn whole_shorter_periods(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if !orders::numerical_range(a, b) {
            return Ok(None);
        }
        // the periods pi/2 and pi, which the shifted sines and cosines show at once (periodicity took 4 s on
        // 1/(1 - p**2*cos(x)**2))
        for per_turn in [4i64, 2] {
            let period: Basic = d2(&m2(&int(2), &Basic::pi())?, &int(per_turn))?;
            let Some(count) = integer_of(&d2(&s2(b, a)?, &period)?).filter(|k| 0 < *k && *k < per_turn) else {
                continue;
            };
            let shifted: Basic = s2(&subs(f, x, &a2(x, &period)?)?, f)?;
            if crate::polys::polytools::cancel(&expand(&shifted)?, &[])? != Basic::zero() {
                continue;
            }
            let turn: Basic = m2(&int(2), &Basic::pi())?;
            return match self.integrate(f, x, &Basic::zero(), &turn, depth + 1, true, false)? {
                None => Ok(None),
                Some(found) => found.scaled(&rat(count, per_turn)).map(Some),
            };
        }
        Ok(None)
    }

    fn regularized_termwise(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        if *a != Basic::zero() || *b != oo() {
            return Ok(None);
        }
        let mut hints = crate::core::function::Hints::DEFAULT;
        hints.power_exp = false;
        let terms: Vec<Basic> = add_args(&crate::core::function::expand_with_hints(f, Some(&hints), None)?);
        if terms.len() < 2 || terms.len() > TERMWISE_LIMIT {
            return Ok(None);
        }
        let t: Basic = fresh("t", &[(Predicate::positive, true)]);
        let mut total: Option<ConditionalValue> = None;
        for term in &terms {
            let mut found: Option<ConditionalValue> = None;
            for candidate in forms(&subs(term, x, &t)?, &t, &self.assumptions)? {
                found = crate::integrals::marichev::mellin_integrate(&candidate, &t, &self.assumptions, None, true)?;
                if found.is_some() {
                    self.continued.set(true);
                    break;
                }
            }
            let Some(found) = found else {
                total = None;
                break;
            };
            total = Some(match total {
                None => found,
                Some(acc) => acc.add(&found)?,
            });
        }
        let mut at_one: bool = false;
        if total.as_ref().is_none_or_infinite() {
            total = self.transforms_at_one(&terms, x, &t)?;
            if total.is_none() {
                return Ok(None);
            }
            at_one = true;
        }
        let total: ConditionalValue = total.expect("found");
        if !crate::settings::settings().numerical_checks {
            return Ok(None);
        }
        let verdict: Option<bool> = verify_numerically(&total.value, f, x, a, b, &self.assumptions, 2, &[])?;
        if verdict != Some(true) && !(at_one && verdict.is_none()) {
            return Ok(None);
        }
        self.finish(Some(total))
    }

    fn transforms_at_one(&self, terms: &[Basic], x: &Basic, t: &Basic) -> OptCV {
        let s: Basic = fresh("s", &[]);
        let mut summed: Basic = Basic::zero();
        let mut condition: Basic = true_b();
        for term in terms {
            let mut transform = None;
            for candidate in forms(&subs(term, x, t)?, t, &self.assumptions)? {
                transform = crate::integrals::mellin::mellin_transform(&candidate, t, &s)?;
                if transform.is_some() {
                    break;
                }
            }
            let Some(transform) = transform else {
                return Ok(None);
            };
            summed = a2(&summed, &transform.transform)?;
            condition = crate::core::logic::and_(&[condition, transform.condition.clone()]);
        }
        let expanded: Basic = zeta_about_one(&summed, &s)?;
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 4.0);
        let value: Option<Basic> =
            crate::timeout::attempt_within(budget, || crate::core::limits::limit(&expanded, &s, &Basic::one(), "+"))?;
        match value {
            Some(v)
                if !has_infinity(&v)
                    && !matches!(v.head(), Head::Limit)
                    && !has_head(&v, &|h| matches!(h, Head::Limit))
                    && !v.has(&s) =>
            {
                self.continued.set(true);
                Ok(Some(ConditionalValue::new(v, condition)))
            }
            _ => Ok(None),
        }
    }

    fn logarithmic_substitution(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if *a != Basic::zero() || *b != Basic::one() || !logarithm_inside(f, x)? {
            return Ok(None);
        }
        let u: Basic = fresh("u", &[(Predicate::positive, true)]);
        let e_u: Basic = exp(&ng(&u)?)?;
        let g: Basic = crate::core::function::expand_log(&m2(&subs(f, x, &e_u)?, &e_u)?, true, true, false)?;
        let Some(found) = self.under_budget(
            || self.integrate(&g, &u, &Basic::zero(), &oo(), depth + 1, false, true),
            2.0,
        )?
        else {
            return Ok(None);
        };
        if crate::settings::settings().numerical_checks
            && verify_numerically(&found.value, f, x, a, b, &self.assumptions, 2, &[])? == Some(false)
        {
            return Ok(None);
        }
        Ok(Some(found))
    }

    fn parameter_exponentials(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let hints = crate::core::rewriting::RewriteHints::default();
        let g: Basic = replace_where(
            f,
            &|n: &Basic| matches!(n.head(), Head::Function(h) if HYPERBOLIC.contains(h)) && !n.has(x),
            &|n: &Basic| crate::core::rewriting::rewrite(n, &[], "exp", &hints),
        )?;
        let exponentials: Vec<Basic> = g
            .atoms(Some(&|n: &Basic| n.is_function(Function::Exp)))
            .into_iter()
            .filter(|n| !n.has(x))
            .collect();
        if exponentials.is_empty() || !rational_function(&g, std::slice::from_ref(x)) {
            return Ok(None);
        }
        let arguments: Vec<Basic> = exponentials.iter().map(|n| n.args()[0].clone()).collect();
        let mut symbols: BTreeSet<Basic> = BTreeSet::new();
        for argument in &arguments {
            symbols.extend(argument.free_symbols());
        }
        let parameters: Vec<Basic> = sorted_symbols(symbols);
        if parameters.len() != 1 {
            return Ok(None);
        }
        let p: Basic = parameters[0].clone();
        let mut coefficients: Vec<Rat> = Vec::new();
        for argument in &arguments {
            let c: Basic = d2(argument, &p)?;
            if c.has(&p) {
                return Ok(None);
            }
            let Some(r) = c.as_rational() else {
                return Ok(None);
            };
            coefficients.push(r.clone());
        }
        let (mut numerator, mut denominator) = (Int::ZERO, Int::ONE);
        for c in &coefficients {
            numerator = gcd(&numerator, &crate::numbers::numer(c));
            let q: Int = crate::numbers::denom(c);
            denominator = &denominator / gcd(&denominator, &q) * &q;
        }
        let generator: Rat = Rat::from(numerator) / Rat::from(denominator);
        let y: Basic = fresh("y", &[(Predicate::positive, true)]);
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for (node, c) in exponentials.iter().zip(&coefficients) {
            rule.insert(node.clone(), p2(&y, &Basic::from_rational(c / &generator))?);
        }
        let h: Basic = crate::core::function::xreplace_evaluated(&g, &rule)?;
        if h.has(&p) {
            return Ok(None);
        }
        let Some(found) = self.under_budget(|| self.integrate(&h, x, a, b, depth + 1, false, true), 2.0)? else {
            return Ok(None);
        };
        let real: Option<bool> = self.ask(&crate::assumptions::facts::element(&p, &Basic::atom(Head::Reals))?)?;
        let extra: Basic = if real == Some(true) {
            true_b()
        } else {
            crate::assumptions::facts::element(&p, &Basic::atom(Head::Reals))?
        };
        let condition: Basic = crate::core::logic::and_(&[found.condition.clone(), extra]);
        let value: Basic = subs(&found.value, &y, &exp(&m2(&Basic::from_rational(generator), &p)?)?)?;
        Ok(Some(ConditionalValue::new(value, condition)))
    }

    fn dirichlet(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        let zero: Basic = Basic::zero();
        if !(*a == zero || *a == neg_oo())
            || !(*b == zero || *b == oo())
            || !has_any_function(f, &[Function::Sin, Function::Cos, Function::Exp])
        {
            return Ok(None);
        }
        self.finish(crate::integrals::dirichlet::dirichlet_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
        )?)
    }

    fn table(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        self.finish(crate::integrals::tables::table_integral(f, x, a, b, &self.assumptions)?)
    }

    fn table_termwise(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        let mut hints = crate::core::function::Hints::DEFAULT;
        hints.power_exp = false;
        let terms: Vec<Basic> = add_args(&crate::core::function::expand_with_hints(f, Some(&hints), None)?);
        if terms.len() < 2 || terms.len() > TERMWISE_LIMIT {
            return Ok(None);
        }
        let mut total: ConditionalValue = zero_cv();
        for term in &terms {
            let (constant, rest) = crate::core::expr::as_independent(&combined_exponentials(term, Some(x))?, x, false)?;
            let Some(found) = crate::integrals::tables::table_integral(&rest, x, a, b, &self.assumptions)? else {
                return Ok(None);
            };
            total = total.add(&found.scaled(&constant)?)?;
        }
        self.finish(Some(total))
    }

    /// The complete elliptic integrals `K` and `E` as kernels
    /// ([`crate::integrals::elliptickernels`]): times a polynomial over a
    /// finite range by the antiderivative `A*K + B*E`, times powers of `x`
    /// and `1 - x` over `(0, 1)` by the series at one (`_elliptic_kernel`).
    fn elliptic_kernel(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        if !has_any_function(f, &[Function::EllipticK, Function::EllipticE]) {
            return Ok(None);
        }
        let mut value: Option<Basic> = crate::integrals::elliptickernels::kernel_integral(f, x, a, b)?;
        if value.is_none() {
            value = crate::integrals::elliptickernels::beta_weight_integral(f, x, a, b)?;
        }
        match value {
            None => Ok(None),
            Some(value) => self.finish(Some(ConditionalValue::new(value, true_b()))),
        }
    }

    /// Legendre's normal forms over `(0, b)`, `0 < b <= 1`, with a modulus in
    /// the parameters, by `x = sin(theta)`
    /// ([`crate::integrals::elliptic::sine_substitution`]), before the Mellin
    /// method, whose condition on the G-function of `(1 - m x**2)**(+-1/2)`,
    /// `|arg(-m)| < pi`, shuts out every real `m` (`_sine_elliptic`).
    fn sine_elliptic(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        let parameters: bool = f.free_symbols().iter().any(|s| s != x);
        if *a != Basic::zero() || !parameters || !f.preorder().iter().any(|n| n.is_pow()) {
            return Ok(None);
        }
        let found = crate::integrals::elliptic::sine_substitution(f, x, a, b, &self.assumptions)?;
        self.finish(found)
    }

    fn elliptic(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        let square_root: bool = f
            .atoms(Some(&|n: &Basic| n.is_pow()))
            .iter()
            .any(|n| rational_of(&n.args()[1]).is_some_and(|(_, q)| q == 2));
        if !square_root {
            return Ok(None);
        }
        self.finish(crate::integrals::elliptic::elliptic_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
        )?)
    }

    fn algebraic_method(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let radical: bool = f
            .atoms(Some(&|n: &Basic| n.is_pow()))
            .iter()
            .any(|n| n.args()[1].as_rational().is_some_and(|r| !r.is_int()) && n.args()[0].has(x));
        if depth > 1 || !radical {
            return Ok(None);
        }
        self.finish(algebraic_integral(f, x, a, b, &self.assumptions)?)
    }

    fn series(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if depth > 0 {
            return Ok(None);
        }
        if *a != Basic::zero() {
            if infinite(a) || infinite(b) || !(has_any_function(f, &[Function::Log]) || has_trigonometric(f)) {
                return Ok(None);
            }
        } else if *b != Basic::one() && *b != oo() && !yes(b, Predicate::positive) {
            return Ok(None);
        }
        self.finish(crate::integrals::series::series_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
            None,
        )?)
    }

    fn laplace(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if depth > 1 || *a != Basic::zero() || *b != oo() || !has_any_function(f, &[Function::Exp]) {
            return Ok(None);
        }
        self.finish(crate::integrals::laplace::laplace_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
        )?)
    }

    fn contours(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        self.finish(crate::integrals::contours::contour_integral(
            f,
            x,
            a,
            b,
            &self.assumptions,
        )?)
    }

    fn transformations(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if depth > 1 {
            return Ok(None);
        }
        self.finish(transformation_integral(f, x, a, b, &self.assumptions)?)
    }

    fn one_parameter(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> Vec<Basic> {
        let mut s: BTreeSet<Basic> = f.free_symbols();
        s.remove(x);
        for t in a.free_symbols().union(&b.free_symbols()) {
            s.remove(t);
        }
        sorted_symbols(s)
    }

    fn holonomic(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if !self.parametric || depth > 1 {
            return Ok(None);
        }
        let parameters: Vec<Basic> = self.one_parameter(f, x, a, b);
        if parameters.len() != 1 || !crate::integrals::telescoping::is_hyperexponential(f, x, &parameters[0])? {
            return Ok(None);
        }
        // the reduction-based telescoper first (minimal order, no bound on
        // the certificate), the ansatz as the fallback
        let t: &Basic = &parameters[0];
        let mut found: Option<ConditionalValue> =
            crate::integrals::reduction::reduction_integral(f, x, a, b, t, &self.assumptions)?;
        if found.is_none() {
            found = crate::integrals::telescoping::holonomic_integral(f, x, a, b, t, &self.assumptions)?;
        }
        self.finish(found)
    }

    fn dfinite(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if !self.parametric || depth > 1 {
            return Ok(None);
        }
        let parameters: Vec<Basic> = self.one_parameter(f, x, a, b);
        if parameters.len() != 1 || crate::integrals::telescoping::is_hyperexponential(f, x, &parameters[0])? {
            return Ok(None);
        }
        self.finish(crate::integrals::dfinite::dfinite_integral(
            f,
            x,
            a,
            b,
            &parameters[0],
            &self.assumptions,
        )?)
    }

    fn parametric_method(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        if !self.parametric || depth > 1 {
            return Ok(None);
        }
        let integrator: DefiniteIntegrator = DefiniteIntegrator::new(&self.assumptions);
        for p in crate::integrals::parametric::candidate_parameters(f, x) {
            if let Some(found) = crate::integrals::parametric::parametric_integral(
                f,
                x,
                a,
                b,
                &p,
                &self.assumptions,
                depth,
                Some(&integrator),
            )? {
                return self.finish(Some(found));
            }
        }
        Ok(None)
    }

    // -- the last of the methods

    /// The Meijer G-function theorems and an antiderivative at the
    /// endpoints, each under a quarter of the time limit and checked
    /// numerically (`_last`).
    pub fn last(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        self.last_routes(f, x, a, b, true, 4.0)
    }

    /// An integrand without parameters with a logarithm or an inverse tangent
    /// of a function with a rational coefficient `r`: `r` replaced by a
    /// parameter `p` between `0` and `r`, the integral by differentiation
    /// under the integral sign ([`crate::integrals::parametric`], anchored at
    /// `p = 0`) and read at `p = r` (the bug: `log((1 + cos(x)/2)/(1 -
    /// cos(x)/2))/cos(x)` over `(0, pi)` was left unevaluated after 42 s; with
    /// `p` it is `2*pi*asin(p)`, `pi**2/3` at `1/2`, sympy/sympy#30869)
    /// (`_generalised_constant`).
    fn generalised_constant(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let kernel = |n: &Basic| n.is_function(Function::Log) || n.is_function(Function::Atan);
        if !self.parametric
            || f.free_symbols().iter().any(|s| s != x)
            || !has_any_function(f, &[Function::Log, Function::Atan])
            || !(is_number(a) && is_number(b))
        {
            return Ok(None);
        }
        let mut coefficients: Vec<Rat> = Vec::new();
        for node in f.atoms(Some(&kernel)) {
            for inner in node.preorder().iter().filter(|n| n.is_mul() || n.is_add()) {
                for r in inner.args().iter().filter_map(|argument| argument.as_rational()) {
                    let size: Rat = if *r < Rat::ZERO { -r.clone() } else { r.clone() };
                    if !size.is_int() && !coefficients.contains(&size) {
                        coefficients.push(size);
                    }
                }
            }
        }
        for r in coefficients.into_iter().take(2) {
            // (r and -r together: (1 + cos(x)/2)/(1 - cos(x)/2))
            let r: Basic = Basic::from_rational(r);
            let p: Basic = fresh("p", &[(Predicate::positive, true)]);
            let replaced: [(Basic, Basic); 2] = [(r.clone(), p.clone()), (ng(&r)?, ng(&p)?)];
            let value_of = |e: &Basic| replaced.iter().find(|(k, _)| k == e).map(|(_, v)| v.clone());
            let mut rule: HashMap<Basic, Basic> = HashMap::new();
            for node in f.preorder() {
                if (node.is_mul() || node.is_add()) && node.args().iter().any(|e| value_of(e).is_some()) {
                    let arguments: Vec<Basic> = node
                        .args()
                        .iter()
                        .map(|e| value_of(e).unwrap_or_else(|| e.clone()))
                        .collect();
                    let rebuilt: Basic = if node.is_mul() {
                        mul_all(&arguments)?
                    } else {
                        add_all(&arguments)?
                    };
                    rule.insert(node, rebuilt);
                }
            }
            let g: Basic = f.xreplace(&rule);
            if !g.has(&p) {
                continue;
            }
            let bound: Basic = crate::core::relational::le(&p, &r)?;
            let under: Vec<Basic> = with(&self.assumptions, std::slice::from_ref(&bound));
            let integrator: DefiniteIntegrator = DefiniteIntegrator::new(&under);
            let Some(found) = crate::integrals::parametric::parametric_integral(
                &g,
                x,
                a,
                b,
                &p,
                &under,
                depth + 1,
                Some(&integrator),
            )?
            else {
                continue;
            };
            let condition: Basic = subs(&found.condition, &p, &r)?;
            let value: Basic = subs(&found.value, &p, &r)?;
            if !is_true_b(&condition) || has_infinity(&value) || !value.free_symbols().is_empty() {
                continue;
            }
            if crate::settings::settings().numerical_checks
                && verify_numerically(&value, f, x, a, b, &self.assumptions, 2, &[])? != Some(true)
            {
                continue;
            }
            return self.finish(Some(ConditionalValue::new(value, true_b())));
        }
        Ok(None)
    }

    /// `exp(-s*x)*g(x)` over `(0, oo)` by the theorems on Meijer
    /// G-functions (the first route of `last`), under a sixteenth of the
    /// time limit (`_laplace_theorems`).
    fn laplace_theorems(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, _depth: usize) -> OptCV {
        let exponential = |n: &Basic| n.is_function(Function::Exp) && n.has(x);
        if *a != Basic::zero() || *b != oo() || f.atoms(Some(&exponential)).is_empty() {
            return Ok(None);
        }
        self.last_routes(f, x, a, b, false, 16.0)
    }

    fn last_routes(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, endpoints: bool, share: f64) -> OptCV {
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / share);
        let infinite_range: bool = infinite(a) || infinite(b);
        let mut routes: Vec<u8> = if endpoints { vec![0, 1] } else { vec![0] };
        if !infinite_range {
            routes.reverse();
        }
        let delta: bool = has_any_function(f, &[Function::DiracDelta]);
        // the jumps of an integrand on the cut of a branch, nodes of the quadrature which checks the values
        // (exp(I*x)**I at x = pi)
        let mut jumps: Vec<Basic> = Vec::new();
        if crate::settings::settings().numerical_checks && nested_complex_powers(f) {
            jumps = crate::timeout::attempt_within(budget, || {
                crate::integrals::antiderivative::discontinuities(f, x, a, b, &self.assumptions)
            })?
            .flatten()
            .unwrap_or_default();
        }
        for route in routes {
            let value = crate::timeout::attempt_within(budget, || {
                if route == 0 {
                    self.meijer_value(f, x, a, b)
                } else {
                    self.endpoint_value(f, x, a, b)
                }
            });
            let value: Option<ConditionalValue> = match value {
                Ok(v) => v.flatten(),
                Err(crate::error::PolyError::Index(_)) => None,
                Err(e) => return Err(e),
            };
            let Some(value) = value else {
                continue;
            };
            if has_bad(&value.value) || value.condition.has(x) {
                continue;
            }
            let Some(found) = self.finish(Some(ConditionalValue::new(
                value.value.clone(),
                self.real_parts(&value.condition)?,
            )))?
            else {
                continue;
            };
            if crate::settings::settings().numerical_checks && !delta {
                if found.value.has(&oo()) || found.value.has(&neg_oo()) {
                    continue;
                }
                // (under the budget of the route: the number of a Meijer G-function at a sample of the
                // parameter took 150 s for log(a*t**2 + 1)/(t + 1)**2 over (0, oo), five times the time limit)
                let verdict = crate::timeout::attempt_within(budget, || {
                    verify_numerically(&found.value, f, x, a, b, &self.assumptions, 2, &jumps)
                })?;
                if verdict != Some(Some(true)) {
                    continue;
                }
            }
            let mut tidied: Basic = crate::integrals::marichev::tidy(&found.value, &self.assumptions, &true_b(), None)?;
            if tidied != found.value
                && crate::settings::settings().numerical_checks
                && !delta
                && crate::timeout::attempt_within(budget, || {
                    verify_numerically(&tidied, f, x, a, b, &self.assumptions, 2, &jumps)
                })? == Some(Some(false))
            {
                tidied = found.value.clone();
            }
            return Ok(Some(ConditionalValue::new(tidied, found.condition)));
        }
        Ok(None)
    }

    /// The integral by the theorems on Meijer G-functions, with their
    /// convergence condition (`_meijer_value`).
    fn meijer_value(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        let (forward, back) = self.signed_parameters(f, x, a, b)?;
        let found = crate::integrals::meijerint::meijerint_definite(
            &xr(f, &forward)?,
            x,
            &xr(a, &forward)?,
            &xr(b, &forward)?,
        )?;
        let Some((value, condition)) = found else {
            return Ok(None);
        };
        if is_false_b(&condition) {
            return Ok(None);
        }
        if back.is_empty() {
            return Ok(Some(ConditionalValue::new(value, condition)));
        }
        Ok(Some(ConditionalValue::new(xr(&value, &back)?, xr(&condition, &back)?)))
    }

    /// The parameters of `f`, `a` and `b` whose properties (`real`, `positive`,
    /// `integer`, ...) follow from the assumptions with dummies carrying them,
    /// and the substitution back (Python returns the replaced `f`, `a` and `b`
    /// with the latter): the theorems on Meijer G-functions read the assumptions
    /// of the symbols only (the bug: the integral of `sin(a*sqrt(x**2 +
    /// b**2))/sqrt(x**2 + b**2)` over `(0, oo)` under `a > 0` and `b > 0` was
    /// unevaluated, `pi*besselj(0, a*b)/2` for positive symbols)
    /// (`_with_signed_parameters`).
    fn signed_parameters(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<(Rules, Rules)> {
        let mut forward: Rules = Vec::new();
        let mut back: Rules = Vec::new();
        let statements: &[Basic] = &self.assumptions;
        let mut parameters: Vec<Basic> = parameters_of(f, x, a, b);
        parameters.retain(Basic::is_symbol);
        if statements.is_empty() || parameters.is_empty() {
            return Ok((forward, back));
        }
        let mentioned: BTreeSet<Basic> = statements.iter().flat_map(Basic::free_symbols).collect();
        let refiner =
            crate::assumptions::refine::Refiner::new(crate::assumptions::ask::facts_of(statements, None, &parameters)?);
        for s in parameters {
            if !mentioned.contains(&s) {
                continue;
            }
            let Some(dummy) = refiner.dummy_for(&s)? else {
                continue;
            };
            if dummy.symbol_facts() == s.symbol_facts() {
                continue;
            }
            forward.push((s.clone(), dummy.clone()));
            back.push((dummy, s));
        }
        Ok((forward, back))
    }

    fn endpoint_value(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        if has_any_function(f, &[Function::DiracDelta]) {
            let Some(big_f) = crate::integrals::deltafunctions::deltaintegrate(f, x)? else {
                return Ok(None);
            };
            return self.evaluated_antiderivative(&big_f, f, x, a, b);
        }
        let exact: Vec<&str> = crate::integrals::antiderivative::METHODS
            .iter()
            .copied()
            .filter(|n| *n != "meijer")
            .collect();
        let heuristics: Vec<&str> = crate::integrals::indefinite::METHODS
            .iter()
            .copied()
            .filter(|n| *n != "meijer" && !exact.contains(n))
            .collect();
        let mut free: BTreeSet<Basic> = f.free_symbols();
        free.remove(x);
        let passes: Vec<Vec<&str>> = if real_bounds(a, b) && !free.is_empty() {
            vec![exact]
        } else {
            vec![exact, heuristics]
        };
        for names in passes {
            let Some(found) =
                crate::integrals::indefinite::verified_antiderivative(f, x, &self.assumptions, Some(&names))?
            else {
                continue;
            };
            if let Some(value) = self.evaluated_antiderivative(&found.0, f, x, a, b)? {
                return Ok(Some(value));
            }
        }
        Ok(None)
    }

    pub fn evaluated_antiderivative(&self, big_f: &Basic, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
        use crate::core::relational as rl;
        if is_unevaluated(big_f) {
            return Ok(None);
        }
        let piecewise = |e: &Basic| has_head(e, &|h| matches!(h, Head::Piecewise));
        if piecewise(big_f) && !piecewise(f) {
            return Ok(None);
        }
        if real_bounds(a, b) && !has_any_function(f, &[Function::DiracDelta]) {
            if let Some(found) = crate::integrals::antiderivative::antiderivative_integral(
                f,
                x,
                a,
                b,
                &self.assumptions,
                false,
                Some(big_f),
                None,
            )? {
                if !found.value.has(&oo()) && !found.value.has(&neg_oo()) {
                    return Ok(Some(found));
                }
            }
            let Some(inside) = crate::integrals::antiderivative::singularities(f, x, &self.assumptions, None)? else {
                return Ok(None);
            };
            let (lower, upper) = (
                crate::polys::polytools::cancel(a, &[])?,
                crate::polys::polytools::cancel(b, &[])?,
            );
            for point in &inside {
                if self.holds(rl::lt(&lower, point))? != Some(false)
                    && self.holds(rl::lt(point, &upper))? != Some(false)
                {
                    return Ok(None);
                }
            }
        }
        let finite_number = |e: &Basic| is_number(e) && !infinite(e);
        if !real_bounds(a, b) && finite_number(a) && finite_number(b) {
            // (checked by the quadrature along the segment)
            let (top, bottom) = (beside_the_cuts(big_f, x, b, a)?, beside_the_cuts(big_f, x, a, b)?);
            if top.is_some() || bottom.is_some() {
                let top: Basic = top.map_or_else(|| subs(big_f, x, b), Ok)?;
                let bottom: Basic = bottom.map_or_else(|| subs(big_f, x, a), Ok)?;
                return Ok(Some(ConditionalValue::new(s2(&top, &bottom)?, true_b())));
            }
        }
        let mut values: Vec<Basic> = Vec::new();
        let mut conditions: Vec<Basic> = Vec::new();
        for (point, direction) in [(b, "-"), (a, "+")] {
            let Some(value) = endpoint(big_f, x, point, direction)? else {
                return Ok(None);
            };
            let (value, condition) = powers_of_zero(&value)?;
            values.push(value);
            conditions.push(condition);
        }
        let total: Basic = s2(&values[0], &values[1])?;
        if total.has(&oo()) || total.has(&neg_oo()) {
            return Ok(None);
        }
        let left = |n: &Basic| n.is_function(Function::DiracDelta) && is_number(&n.args()[0]);
        if total.preorder().iter().any(left) {
            // a delta function left at an end of the range, infinite there: half of the derivative DiracDelta(t, 1) at
            // the end t = 0 diverges (known bugs, batch 39: its Laplace integral was u/2 - DiracDelta(0), the
            // antiderivative at the end)
            return Ok(None);
        }
        Ok(Some(ConditionalValue::new(
            total,
            crate::core::logic::and_(&conditions),
        )))
    }

    // -- the entry point

    /// `(c, g)` with `f(x) = c*g(q*x)*q` for a parameter `p` of known sign
    /// and `q = |p|` or `1/|p|`, `g` free of `p`, over `(0, oo)` and the real
    /// line, which the map `x -> x/q` keeps: the integral is `c` times that
    /// of `g`; `None` when no parameter scales `f` that way (`_scaled`).
    fn scaled(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
        use crate::core::relational as rl;
        if *b != oo() || (*a != Basic::zero() && *a != neg_oo()) {
            return Ok(None);
        }
        let mut symbols: BTreeSet<Basic> = f.free_symbols();
        symbols.remove(x);
        for p in sorted_symbols(symbols) {
            let scales: [Basic; 2] = if self.holds(rl::gt(&p, &Basic::zero()))? == Some(true) {
                [p.clone(), d2(&int(1), &p)?]
            } else if self.holds(rl::lt(&p, &Basic::zero()))? == Some(true) {
                [ng(&p)?, d2(&int(-1), &p)?]
            } else {
                continue;
            };
            for q in &scales {
                let moved: Basic = d2(&subs(f, x, &d2(x, q)?)?, q)?;
                let (constant, rest) = crate::core::expr::as_independent(
                    &crate::core::exprtools::factor_terms(&moved, false, false, false, true)?,
                    x,
                    false,
                )?;
                if rest.has(x) && !rest.free_symbols().contains(&p) && rest != *f {
                    return Ok(Some((constant, rest)));
                }
            }
        }
        Ok(None)
    }

    /// A finite range `(c*p, d*p)`, `c` and `d` real numbers, with an integrand
    /// which depends on `x` through `x/p` only: the map `x = p*t` gives `p`
    /// times the integral of `f(p*t)` over `(c, d)`, which is free of `p`. The
    /// map holds for every `p`, of either sign or complex (the integral along
    /// the segment from `c*p` to `d*p`), and at `p = 0`, where both are 0: no
    /// condition and no case (the bug: `sqrt(1 + x**2/p**2)` over `(0, p)` for a
    /// plain `p` spent the time limit on the limits of an antiderivative of
    /// Euler's substitution, unevaluated, where it is
    /// `p*(sqrt(2) + log(1 + sqrt(2)))/2`) (`_scaled_ends`).
    #[allow(clippy::too_many_arguments)]
    fn scaled_ends(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        depth: usize,
        fallback: bool,
        mapped: bool,
    ) -> OptCV {
        if infinite(a) || infinite(b) || a.has(x) || b.has(x) {
            return Ok(None);
        }
        let mut symbols: BTreeSet<Basic> = a.free_symbols();
        symbols.extend(b.free_symbols());
        symbols.remove(x);
        for p in sorted_symbols(symbols) {
            let lower: Basic = crate::polys::polytools::cancel(&d2(a, &p)?, &[])?;
            let upper: Basic = crate::polys::polytools::cancel(&d2(b, &p)?, &[])?;
            let real_number = |c: &Basic| -> bool {
                crate::core::assumptions::is_number(c)
                    && is(c, Predicate::extended_real) == Some(true)
                    && is(c, Predicate::finite) == Some(true)
            };
            if !real_number(&lower) || !real_number(&upper) {
                continue;
            }
            // (a positive t where the range is: sqrt(p*t) is sqrt(p)*sqrt(t))
            let nonnegative: bool =
                is(&lower, Predicate::nonnegative) == Some(true) && is(&upper, Predicate::nonnegative) == Some(true);
            let sign: Predicate = if nonnegative {
                Predicate::positive
            } else {
                Predicate::real
            };
            let t: Basic = fresh("t", &[(sign, true)]);
            let g: Basic = subs(f, x, &m2(&p, &t)?)?;
            if g.free_symbols().contains(&p) || !g.has(&t) {
                continue;
            }
            return Ok(match self.integrate(&g, &t, &lower, &upper, depth, fallback, mapped)? {
                None => None,
                Some(r) => Some(r.scaled(&p)?),
            });
        }
        Ok(None)
    }

    /// `Integral(f, (x, a, b))` (`integrate`): without `fallback` the last
    /// method is not tried, inside a `mapped` range the slow methods are
    /// skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate(
        &self,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        depth: usize,
        fallback: bool,
        mapped: bool,
    ) -> OptCV {
        use crate::core::relational as rl;
        crate::timeout::check()?;
        if depth > MAX_DEPTH {
            return Ok(None);
        }
        if a == b {
            return Ok(Some(zero_cv()));
        }
        if self.holds(rl::gt(a, b))? == Some(true) {
            return Ok(match self.integrate(f, x, b, a, depth, fallback, mapped)? {
                None => None,
                Some(r) => Some(r.scaled(&int(-1))?),
            });
        }
        if *f == Basic::zero() {
            return Ok(Some(zero_cv()));
        }
        if !f.has(x) {
            if infinite(a) || infinite(b) {
                if self.holds(rl::gt(f, &Basic::zero()))? == Some(true) {
                    return Ok(Some(ConditionalValue::new(oo(), true_b())));
                }
                if self.holds(rl::lt(f, &Basic::zero()))? == Some(true) {
                    return Ok(Some(ConditionalValue::new(neg_oo(), true_b())));
                }
                return Ok(None);
            }
            return Ok(Some(ConditionalValue::new(m2(f, &s2(b, a)?)?, true_b())));
        }
        let mut f: Basic = if has_head(f, &|h| matches!(h, Head::Piecewise)) {
            crate::functions::elementary::piecewise::piecewise_fold(f, None)?
        } else {
            f.clone()
        };
        if has_any_function(&f, &[Function::DiracDelta]) {
            if f.is_add() {
                // term by term: deltaintegrate takes one delta function (sympy/sympy#31320: the written-out
                // Sum(DiracDelta(x - y), (y, 1, 3)))
                let mut total: Option<ConditionalValue> = None;
                for term in f.args() {
                    let Some(found) = self.integrate(term, x, a, b, depth + 1, fallback, mapped)? else {
                        return Ok(None);
                    };
                    total = Some(match total {
                        None => found,
                        Some(total) => total.add(&found)?,
                    });
                }
                return self.finish(total);
            }
            return self.last(&f, x, a, b, depth);
        }
        f = combined_exponentials(&f, Some(x))?;
        f = sums_to_products(&f, x)?;
        f = self.arctangent_pairs(&f, x, a, b)?;
        if has_any_function(&f, &[Function::Log])
            && self.holds(rl::ge(a, &Basic::zero()))? == Some(true)
            && (*b == oo() || self.holds(rl::ge(b, &Basic::zero()))? == Some(true))
        {
            f = logarithms_of_powers(&f, x)?;
        }
        let (constant, rest) = crate::core::expr::as_independent(
            // Python's factor_terms(f): radical, clear and fraction off, sign on
            &crate::core::exprtools::factor_terms(&f, false, false, false, true)?,
            x,
            false,
        )?;
        if constant != Basic::one() {
            return Ok(match self.integrate(&rest, x, a, b, depth, fallback, mapped)? {
                None => None,
                Some(r) => Some(r.scaled(&constant)?),
            });
        }
        if let Some((scale, g)) = self.scaled(&f, x, a, b)? {
            // a positive parameter which only scales the variable taken out: the integral without it is faster
            // for every method (the bug: atan(b*x)/(x*(1 + b**2*x**2)) over (0, oo), the case a = b of
            // atan(a*x)/(x*(1 + b**2*x**2)), took 7 s, beyond the budget of the isolated values, where
            // atan(x)/(x*(1 + x**2)) is in the table)
            return Ok(match self.integrate(&g, x, a, b, depth, fallback, mapped)? {
                None => None,
                Some(r) => Some(r.scaled(&scale)?),
            });
        }
        if let Some(found) = self.scaled_ends(&f, x, a, b, depth, fallback, mapped)? {
            return Ok(Some(found));
        }
        if is_parametric_complex_rational(&f, x, a, b)? {
            // complex coefficients with parameters, first: the partial
            // fractions with the cases of the parameters at which a pole
            // meets the range, before the range is cut where the poles may
            // be (the bug: 1/(x - 1/2 - a*I) over (0, 1) was
            // -log(-2*I*a - 1) + log(1 - 2*I*a) from the Mellin method, I*pi
            // at a = 0, where the integral diverges; 1/(x - a*I) spent 6 s
            // in the other methods, and 1/((x - a)*(x - I)) for a > 0 8 s
            // in the cases of the pole x = a, unevaluated)
            if let Some(found) = self.residues(&f, x, a, b, depth)? {
                return Ok(Some(found));
            }
        }
        if let Some(found) = self.split_integer_parts(&f, x, a, b, depth)? {
            return Ok(Some(found));
        }
        if !mapped {
            if let Some(found) = self.binomial_differential(&f, x, a, b, depth)? {
                return Ok(Some(found));
            }
        }
        let (parametric, found) = self.split_branches(&f, x, a, b, depth)?;
        if found.is_some() {
            return Ok(found);
        }
        if parametric {
            return Ok(None);
        }
        if !mapped {
            if let Some(found) = self.transformations(&f, x, a, b, depth)? {
                return Ok(Some(found));
            }
        }
        if !mapped && has_trigonometric(&f) && !whole_periods(a, b)? {
            if let Some(found) = self.whole_shorter_periods(&f, x, a, b, depth)? {
                return Ok(Some(found));
            }
            // a rational function of sin and cos with a parameter over a
            // part of a period: the cases of the parameter in real forms,
            // before the range is cut at poles which move with it
            if let Some(found) = self.partial_period(&f, x, a, b, depth)? {
                return Ok(Some(found));
            }
        }
        if depth == 0
            && *a == Basic::zero()
            && *b == oo()
            && has_any_function(&f, &[Function::Log])
            && !(self.finite_part || self.principal_value)
        {
            // a logarithm over a denominator with a zero at 1 which the numerator removes: the part over (1, oo)
            // folded onto (0, 1) by x = 1/u, the two as one integrand, before the range is cut at 1
            // (log(t)/(t**2 - 1) over (0, oo) is 2*log(u)/(u**2 - 1) over (0, 1), pi**2/4: the pieces of the cut
            // spent the budget, and it came back unevaluated)
            let u: Basic = fresh("u", &[(Predicate::positive, true)]);
            if let Some(folded) = folded_at_one(&f, x, &u)? {
                if let Some(found) =
                    self.integrate(&folded, &u, &Basic::zero(), &Basic::one(), depth, fallback, mapped)?
                {
                    return Ok(Some(found));
                }
            }
        }
        if let Some(found) = self.exponential_divergence(&f, x, a, b)? {
            return Ok(Some(found));
        }
        if depth == 0 && !mapped {
            // (before the range is cut at the removable singularity of log((1 + cos(x)/2)/(1 -
            // cos(x)/2))/cos(x) at pi/2)
            let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 4.0);
            let found: Option<ConditionalValue> =
                crate::timeout::attempt_within(budget, || self.generalised_constant(&f, x, a, b, depth))?.flatten();
            if found.is_some() {
                return Ok(found);
            }
        }
        let (singular, found) = self.split_singularities(&f, x, a, b, depth)?;
        if singular
            && depth == 0
            && (self.finite_part || self.principal_value)
            && found.as_ref().is_none_or_infinite_or_zoo()
        {
            let regular: Option<ConditionalValue> = if self.finite_part {
                self.finish(crate::integrals::antiderivative::finite_part_integral(
                    &f,
                    x,
                    a,
                    b,
                    &self.assumptions,
                    None,
                )?)?
            } else {
                self.finish(crate::integrals::antiderivative::principal_value_integral(
                    &f,
                    x,
                    a,
                    b,
                    &self.assumptions,
                    None,
                )?)?
            };
            if regular.is_some() {
                return Ok(regular);
            }
        }
        if found.is_some() {
            return Ok(found);
        }
        if singular {
            return Ok(None);
        }
        let mut allowed: BTreeSet<Basic> = f.free_symbols();
        allowed.extend(a.free_symbols());
        allowed.extend(b.free_symbols());
        allowed.remove(x);
        if let Some(found) = self.asymptotic_divergence(&f, x, a, b)? {
            return Ok(Some(found));
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum S {
            Table,
            TableTermwise,
            EllipticKernel,
            Dirichlet,
            Radicals,
            Quick,
            SineElliptic,
            Canonical,
            Regularized,
            MeanValue,
            Elliptic,
            Trigonometric,
            LogarithmOverPoles,
            Residues,
            Logarithmic,
            ParameterExponentials,
            RadicalSubstitution,
            CompletedSquare,
            Tangent,
            Mapped,
            Inversion,
            BinomialTerms,
            Contours,
            Algebraic,
            SplitPowers,
            LaplaceTheorems,
            Antiderivative,
            Holonomic,
            Laplace,
            Parametric,
            Series,
            Dfinite,
            Termwise,
            Late,
            GaussianLaurent,
            Oscillatory,
            SymbolicOrder,
            BranchCuts,
            SeriesValues,
            HalfIntegerBessel,
        }
        let mut strategies: Vec<S> = vec![
            S::Table,
            S::TableTermwise,
            S::EllipticKernel,
            S::Dirichlet,
            S::Radicals,
            S::Quick,
            S::SineElliptic,
            S::Canonical,
            S::Regularized,
            S::MeanValue,
            S::Elliptic,
            S::Trigonometric,
            S::LogarithmOverPoles,
        ];
        let half_line: bool = *a == Basic::zero() && *b == oo();
        // integrals of erf(beta/x)*exp(-(alpha*x)**2) times a Laurent polynomial by their antiderivative (integration
        // round 32, task SE)
        let at: usize = strategies.iter().position(|s| *s == S::Quick).expect("antiderivative");
        strategies.insert(at, S::GaussianLaurent);
        let oscillates =
            |e: &Basic| matches!(e.head(), Head::Function(Function::Exp | Function::Sin | Function::Cos)) && e.has(x);
        if (half_line || (*a == neg_oo() && *b == oo())) && f.preorder().iter().any(oscillates) {
            // products of oscillatory factors and rational functions by the residues, before Dirichlet's integral and
            // the canonical forms, which have sin(a*x)/x for a > 0 alone (integration round 32, task CR1)
            let at: usize = strategies.iter().position(|s| *s == S::Dirichlet).expect("dirichlet");
            strategies.insert(at, S::Oscillatory);
        }
        if half_line {
            // Laplace transforms of families of symbolic order, hermite(2*n, x), sin(a*x)**(2*n), before the tables,
            // which have numerical orders only (integration round 32, task MG2)
            strategies.insert(0, S::SymbolicOrder);
        }
        if depth == 0 && !mapped && branchcuts::complex_valued(&f, x, a, b)? {
            // a complex integrand without parameters: the antiderivative made continuous along the range across the
            // branch cuts, first (integration round 32, task CP1; the substitutions spent the budget before the
            // antiderivative was reached)
            strategies.insert(0, S::BranchCuts);
        }
        if has_trigonometric(&f) && whole_periods(a, b)? {
            let at: usize = strategies.iter().position(|s| *s == S::MeanValue).expect("mean value");
            strategies.insert(at, S::Residues);
        }
        strategies.extend([S::Logarithmic, S::ParameterExponentials]);
        if !mapped && depth == 0 {
            strategies.extend([S::RadicalSubstitution, S::CompletedSquare, S::Tangent]);
        }
        let rational: bool = rational_function(&f, std::slice::from_ref(x));
        // numerical coefficients which are not all real, over a finite range:
        // partial fractions at the poles, with logarithms continuous along
        // the real path, and nothing else (1/((x - 2)*(x - I)) over (0, 1)
        // spent 15 s of the other methods unevaluated; where the poles
        // cannot be had, 1/(x**13 + x + I), the other methods had nothing
        // either, in 12 s)
        let complex_rational: bool = rational && is_complex_rational(&f, x, a, b)?;
        if rational {
            strategies.push(S::Residues);
        }
        if !mapped {
            strategies.push(S::BinomialTerms);
        }
        if !rational && *a == neg_oo() && *b == oo() {
            // a rational function times exp(I*k*x), cos or sin over the real
            // line by Jordan's lemma before the line is cut at 0: the halves
            // of (x + I)*exp(I*x)/(x**2 + 1)**3 spent 15 s of antiderivatives
            // with complex logarithms where the residues answer at once
            strategies.push(S::Residues);
        }
        strategies.extend([S::Mapped, S::Inversion]);
        if !rational && !strategies.contains(&S::Residues) {
            strategies.push(S::Residues);
        }
        strategies.extend([S::Contours, S::Algebraic]);
        if *a == neg_oo() && *b == oo() && has_any_function(&f, &HYPERBOLIC) {
            strategies.retain(|s| *s != S::Contours);
            strategies.insert(0, S::Contours);
        }
        strategies.push(S::SplitPowers);
        if !mapped && depth == 0 {
            // exp(-s*x)*g(x) over (0, oo) by the theorems on Meijer
            // G-functions before the antiderivatives (g = log(x + a), Shi,
            // Chi spent the first half of the time limit otherwise)
            strategies.push(S::LaplaceTheorems);
        }
        strategies.push(S::Antiderivative);
        if !mapped {
            // creative telescoping before the Laplace, parametric and series
            // methods, whose time is spent before Chyzak's algorithm is
            // reached otherwise (integration round 31, task D4)
            strategies.extend([S::Holonomic, S::Dfinite, S::Laplace, S::Parametric, S::Series]);
        }
        strategies.push(S::Termwise);
        if depth == 0 {
            strategies.push(S::Late);
            // a convergent series summed in closed form (integration round 32, task SE): only a closed form, never an
            // unevaluated Sum
            strategies.push(S::SeriesValues);
            if half_line {
                // Bessel functions of half-odd-integer order written out, last: in front of the other methods
                // besselj(3/2, x)**2/x lost its value (integration round 32, task MG2)
                strategies.push(S::HalfIntegerBessel);
            }
        }
        if complex_rational {
            strategies = vec![S::Residues];
        }
        for strategy in strategies {
            let found: PolyResult<Option<ConditionalValue>> = match strategy {
                S::Table => self.table(&f, x, a, b, depth),
                S::TableTermwise => self.table_termwise(&f, x, a, b, depth),
                S::EllipticKernel => self.elliptic_kernel(&f, x, a, b, depth),
                S::Dirichlet => self.dirichlet(&f, x, a, b, depth),
                S::Radicals => self.radicals(&f, x, a, b, depth),
                S::Quick => self.quick_antiderivative(&f, x, a, b, depth),
                S::SineElliptic => self.sine_elliptic(&f, x, a, b, depth),
                S::Canonical => self.canonical(&f, x, a, b, depth),
                S::Regularized => self.regularized_termwise(&f, x, a, b, depth),
                S::MeanValue => self.mean_value(&f, x, a, b, depth),
                S::Elliptic => self.elliptic(&f, x, a, b, depth),
                S::Trigonometric => self.trigonometric(&f, x, a, b, depth),
                S::LogarithmOverPoles => logarithm_over_the_poles(&f, x, a, b),
                S::Residues => self.residues(&f, x, a, b, depth),
                S::Logarithmic => self.logarithmic_substitution(&f, x, a, b, depth),
                S::ParameterExponentials => self.parameter_exponentials(&f, x, a, b, depth),
                S::RadicalSubstitution => self.radical_substitution(&f, x, a, b, depth),
                S::CompletedSquare => self.completed_square(&f, x, a, b, depth),
                S::Tangent => self.tangent_substitution(&f, x, a, b, depth),
                S::Mapped => self.mapped(&f, x, a, b, depth),
                S::Inversion => self.inversion(&f, x, a, b, depth),
                S::BinomialTerms => self.binomial_terms(&f, x, a, b, depth),
                S::Contours => self.contours(&f, x, a, b, depth),
                S::Algebraic => self.algebraic_method(&f, x, a, b, depth),
                S::SplitPowers => self.split_powers(&f, x, a, b, depth),
                S::LaplaceTheorems => self.laplace_theorems(&f, x, a, b, depth),
                S::Antiderivative => self.antiderivative_method(&f, x, a, b, depth, false, None),
                S::Holonomic => self.holonomic(&f, x, a, b, depth),
                S::Laplace => self.laplace(&f, x, a, b, depth),
                S::Parametric => self.parametric_method(&f, x, a, b, depth),
                S::Series => self.series(&f, x, a, b, depth),
                S::Dfinite => self.dfinite(&f, x, a, b, depth),
                S::Termwise => self.termwise(&f, x, a, b, depth),
                S::Late => self.late_antiderivative(&f, x, a, b, depth),
                S::GaussianLaurent => self.gaussian_laurent(&f, x, a, b),
                S::Oscillatory => self.oscillatory(&f, x, a, b),
                S::SymbolicOrder => self.symbolic_order(&f, x, a, b),
                S::BranchCuts => self.branch_cuts(&f, x, a, b),
                S::SeriesValues => self.series_values(&f, x, a, b),
                S::HalfIntegerBessel => self.half_integer_bessel(&f, x, a, b),
            };
            // Python skips a method on ZeroDivisionError, AttributeError,
            // AssertionError, OverflowError
            let found: Option<ConditionalValue> = match found {
                Ok(v) => v,
                Err(crate::error::PolyError::ZeroDivision(_)) => None,
                Err(e) => return Err(e),
            };
            if let Some(found) = found {
                let leaked = |e: &Basic| e.free_symbols().iter().any(|s| !allowed.contains(s));
                if leaked(&found.value) || leaked(&found.condition) {
                    continue;
                }
                return Ok(Some(found));
            }
        }
        if fallback && !complex_rational {
            return self.last(&f, x, a, b, depth);
        }
        Ok(None)
    }

    /// `floor`, `ceiling` and `frac` of real functions of `x` over a
    /// finite numeric range, cut at the integer crossings
    /// (`_split_integer_parts`).
    fn split_integer_parts(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        let integer_part = |n: &Basic| {
            (n.is_function(Function::Floor) || n.is_function(Function::Ceiling) || n.is_function(Function::Frac))
                && n.has(x)
        };
        let nodes: Vec<Basic> = sorted_by_str(f.atoms(Some(&integer_part)));
        if nodes.is_empty() || infinite(a) || infinite(b) {
            return Ok(None);
        }
        if is_number(a) && is_number(b) {
            if let Some(found) = self.cut_integer_parts(f, x, a, b, depth, &nodes)? {
                return Ok(Some(found));
            }
        }
        self.polynomial_integer_parts(f, x, a, b, &nodes)
    }

    /// A polynomial in `x` and in `floor`, `ceiling` and `frac` of one
    /// argument `u = c*x + d` (`c` a rational number, `d` real) between
    /// real ends: with `t = u`, `k = floor(t)`, `A` an antiderivative of
    /// `p(t, k)` in `t` and `S` the polynomial with `S(0) = 0` and `S(m) -
    /// S(m - 1) = A(m, m - 1) - A(m - 1, m - 1)`, `P(y) = S(floor(y)) +
    /// A(y, floor(y)) - A(floor(y), floor(y))` and the integral is
    /// `(P(u(b)) - P(u(a)))` (`_polynomial_integer_parts`).
    fn polynomial_integer_parts(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, nodes: &[Basic]) -> OptCV {
        use crate::core::add::{add, sub};
        use crate::core::mul::{div, mul};
        use crate::core::power::pow;
        use crate::functions::elementary::integers::floor;
        let arguments: Vec<Basic> = distinct(&nodes.iter().map(|n| n.args()[0].clone()).collect::<Vec<Basic>>());
        if arguments.len() != 1 {
            return Ok(None);
        }
        let u: &Basic = &arguments[0];
        let Some(linear) = coefficients(u, x)? else {
            return Ok(None);
        };
        if linear.len() != 2 || !linear[1].is_rational_class() {
            return Ok(None);
        }
        let (d, c) = (linear[0].clone(), linear[1].clone());
        for e in [a, b, &d] {
            if is(e, Predicate::real) != Some(true)
                && self.ask(&crate::assumptions::facts::element(e, &Basic::atom(Head::Reals))?)? != Some(true)
            {
                return Ok(None);
            }
        }
        let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::real, true)]).0;
        let k: Basic = crate::core::symbol::Dummy::new("k", &[(Predicate::integer, true)]).0;
        let m: Basic = crate::core::symbol::Dummy::new("m", &[(Predicate::integer, true)]).0;
        let one: Basic = Basic::one();
        let mut piece: Basic = f.clone();
        for node in nodes {
            let replacement: Basic = if node.is_function(Function::Ceiling) {
                add(&[k.clone(), one.clone()])?
            } else if node.is_function(Function::Frac) {
                sub(&t, &k)?
            } else {
                k.clone()
            };
            piece = replaced_node(&piece, node, &replacement)?;
        }
        piece = expand(&div(&subs(&piece, x, &div(&sub(&t, &d)?, &c)?)?, &c)?)?;
        let polynomial = |e: &Basic, symbols: &[Basic]| {
            crate::core::expr::polynomial_like(e, symbols, crate::core::expr::PolynomialKind::Polynomial) == Some(true)
        };
        if piece.has(x) || !polynomial(&piece, &[t.clone(), k.clone()]) {
            return Ok(None);
        }
        let Some(powers) = coefficients(&piece, &t)? else {
            return Ok(None);
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (j, coefficient) in powers.iter().enumerate() {
            let j1: Basic = int(j as i64 + 1);
            terms.push(div(&mul(&[coefficient.clone(), pow(&t, &j1)?])?, &j1)?);
        }
        let antiderivative: Basic = add(&terms)?;
        let step: Basic = expand(&sub(
            &subs(&antiderivative, &t, &add(&[k.clone(), one.clone()])?)?,
            &subs(&antiderivative, &t, &k)?,
        )?)?;
        let limit: crate::concrete::karr::Limit = (k.clone(), Basic::zero(), sub(&m, &one)?);
        let total: Basic = expand(&crate::concrete::summations::summation(&step, &limit)?)?;
        let previous: Basic = subs(&total, &m, &sub(&m, &one)?)?;
        if !polynomial(&total, std::slice::from_ref(&m))
            || total.has(&k)
            || subs(&total, &m, &Basic::zero())? != Basic::zero()
            || expand(&sub(&sub(&total, &previous)?, &subs(&step, &k, &sub(&m, &one)?)?)?)? != Basic::zero()
        {
            return Ok(None);
        }
        let primitive = |y: &Basic| -> R {
            let level: Basic = floor(y)?;
            let inside: Basic = sub(
                &subs(&subs(&antiderivative, &t, y)?, &k, &level)?,
                &subs(&subs(&antiderivative, &t, &level)?, &k, &level)?,
            )?;
            add(&[subs(&total, &m, &level)?, inside])
        };
        let upper: Basic = add(&[mul(&[c.clone(), b.clone()])?, d.clone()])?;
        let lower: Basic = add(&[mul(&[c.clone(), a.clone()])?, d.clone()])?;
        let value: Basic = crate::core::exprtools::factor_terms(
            &expand(&sub(&primitive(&upper)?, &primitive(&lower)?)?)?,
            false,
            false,
            false,
            true,
        )?;
        if crate::settings::settings().numerical_checks {
            // the integers which the argument can take at the samples of
            // the parameters are the nodes of the quadrature
            let mut levels: Vec<Basic> = Vec::new();
            for j in -MAX_LEVELS..=MAX_LEVELS {
                levels.push(div(&sub(&int(j), &d)?, &c)?);
            }
            if verify_numerically(&value, f, x, a, b, &self.assumptions, 2, &levels)? == Some(false) {
                return Ok(None);
            }
        }
        Ok(Some(ConditionalValue::new(value, true_b())))
    }

    /// `split_integer_parts` over a range with numeric ends
    /// (`_cut_integer_parts`).
    fn cut_integer_parts(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize, nodes: &[Basic]) -> OptCV {
        let integer_part = |n: &Basic| {
            (n.is_function(Function::Floor) || n.is_function(Function::Ceiling) || n.is_function(Function::Frac))
                && n.has(x)
        };
        let nodes: Vec<Basic> = nodes.to_vec();
        let mut points: Vec<Basic> = Vec::new();
        for node in &nodes {
            let u: &Basic = &node.args()[0];
            if u.free_symbols() != std::iter::once(x.clone()).collect::<BTreeSet<Basic>>() {
                return Ok(None);
            }
            let Some(found) = self.integer_crossings(u, x, a, b)? else {
                return Ok(None);
            };
            points.extend(found);
        }
        let placed: Vec<Basic> = if points.is_empty() {
            Vec::new()
        } else {
            match self.points_in(&distinct(&points), a, b)? {
                None => return Ok(None),
                Some(p) => p,
            }
        };
        let mut bounds: Vec<Basic> = vec![a.clone()];
        bounds.extend(placed);
        bounds.push(b.clone());
        let mut total: ConditionalValue = zero_cv();
        for w in bounds.windows(2) {
            let middle: Basic = d2(&a2(&w[0], &w[1])?, &int(2))?;
            let mut piece: Basic = f.clone();
            for node in &nodes {
                let u: &Basic = &node.args()[0];
                let level: Basic = apply(Function::Floor, &[subs(u, x, &middle)?])?;
                if integer_of(&level).is_none() {
                    return Ok(None);
                }
                let replacement: Basic = if node.is_function(Function::Floor) {
                    level
                } else if node.is_function(Function::Ceiling) {
                    a2(&level, &Basic::one())?
                } else {
                    s2(u, &level)?
                };
                piece = replaced_node(&piece, node, &replacement)?;
            }
            if !piece.atoms(Some(&integer_part)).is_empty() {
                return Ok(None);
            }
            let Some(value) = self.integrate(&piece, x, &w[0], &w[1], depth + 1, true, false)? else {
                return Ok(None);
            };
            if has_bad(&value.value) {
                return Ok(None);
            }
            total = total.add(&value)?;
        }
        Ok(Some(total))
    }
}

trait OptionalValue {
    fn is_none_or_infinite(&self) -> bool;
    fn is_none_or_infinite_or_zoo(&self) -> bool;
}

impl OptionalValue for Option<&ConditionalValue> {
    fn is_none_or_infinite(&self) -> bool {
        match self {
            None => true,
            Some(v) => has_infinity(&v.value),
        }
    }
    fn is_none_or_infinite_or_zoo(&self) -> bool {
        match self {
            None => true,
            Some(v) => v.value.has(&oo()) || v.value.has(&neg_oo()) || v.value.has(&Basic::atom(Head::ComplexInfinity)),
        }
    }
}

/// The terms a sum may have to be integrated term by term
/// (`_TERMWISE_LIMIT`).
const TERMWISE_LIMIT: usize = 8;

/// `k` when `b - a == 2*pi*k` for a positive integer `k` (`_periods` of
/// `integrals/residues`).
pub fn periods(a: &Basic, b: &Basic) -> PolyResult<Option<i64>> {
    let k: Basic = m2(&a2(b, &m2(&int(-1), a)?)?, &p2(&m2(&int(2), &Basic::pi())?, &int(-1))?)?;
    Ok(integer_of(&k).filter(|k| *k > 0))
}

/// Whether `b - a` is a positive integer multiple of `2*pi`
/// (`_whole_periods`).
pub fn whole_periods(a: &Basic, b: &Basic) -> PolyResult<bool> {
    Ok(is_number(a) && is_number(b) && periods(a, b)?.is_some())
}

/// The integrator without differentiation under the integral sign and its
/// numerical check, under the assumptions (`DefiniteIntegrator`).
pub struct DefiniteIntegrator {
    assumptions: Vec<Basic>,
    integrator: Integrator,
}

impl DefiniteIntegrator {
    pub fn new(assumptions: &[Basic]) -> DefiniteIntegrator {
        DefiniteIntegrator {
            assumptions: assumptions.to_vec(),
            integrator: Integrator::new(assumptions, false, false, false, false, true),
        }
    }
}

impl crate::integrals::parametric::ParametricIntegrator for DefiniteIntegrator {
    fn integrate(&self, f: &Basic, x: &Basic, a: &Basic, b: &Basic, depth: usize) -> OptCV {
        self.integrator.integrate(f, x, a, b, depth, true, false)
    }

    fn verify(
        &self,
        value: &Basic,
        f: &Basic,
        x: &Basic,
        a: &Basic,
        b: &Basic,
        condition: &Basic,
    ) -> PolyResult<Option<bool>> {
        verify_numerically(
            value,
            f,
            x,
            a,
            b,
            &with(&self.assumptions, std::slice::from_ref(condition)),
            2,
            &[],
        )
    }
}

use crate::integrals::transformations::transformation_integral;

use crate::integrals::algebraic::algebraic_integral;

/// `e` with the subtree `old` replaced by `new`, the rebuilt nodes
/// evaluated (`_replaced`).
fn replaced_node(e: &Basic, old: &Basic, new: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(old.clone(), new.clone());
    crate::core::function::xreplace_evaluated(e, &rule)
}

// -- the entry points

/// The options of [`definite_integral`].
#[derive(Clone, Debug)]
pub struct Options {
    /// `'piecewise'` (true) or `'none'` (false)
    pub piecewise: bool,
    pub recognize: bool,
    pub principal_value: bool,
    pub finite_part: bool,
    pub numeric: bool,
    pub digits: usize,
    pub regularize: bool,
    pub summability: Option<String>,
    pub special_values: bool,
    /// When every method fails, the value as a convergent infinite series
    /// whose terms are in closed form ([`series_values::series_value`]:
    /// `x**x` over `(0, 1)` is `Sum((-1)**(n + 1)/n**n, (n, 1, oo))`), given
    /// only where the interchange of the sum and the integral is proved. Off
    /// by default, so that the value is a closed form or the unevaluated
    /// integral (a decision of 2027-01-01, `docs/conventions.md`); a series
    /// which a summation algorithm closes is returned in closed form either
    /// way.
    pub series: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            piecewise: true,
            recognize: false,
            principal_value: false,
            finite_part: false,
            numeric: false,
            digits: 15,
            regularize: false,
            summability: None,
            special_values: true,
            series: false,
        }
    }
}

/// Whether `Integral(f, (x, a, b))` diverges in every cell of the line of
/// its one real parameter (for the tests:
/// `_parameter_cases(...).diverges_everywhere()`); `None` without a line.
pub fn line_diverges(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<bool>> {
    match parameter_cases::parameter_cases(f, x, a, b, &[])? {
        None => Ok(None),
        Some(mut line) => line.diverges_everywhere().map(Some),
    }
}

/// The cells of the walls of the space of the real parameters of
/// `Integral(f, (x, a, b))` on which a parameter is a polynomial in the
/// others, by their signs, with whether the integral diverges on them (for
/// the tests: `_parameter_regions(...)._diverges_on(...)`); `None` without a
/// space.
#[allow(clippy::type_complexity)]
pub fn walls_diverge(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Vec<(Vec<i32>, bool)>>> {
    match parameter_cases::parameter_regions(f, x, a, b, &[], false)? {
        None => Ok(None),
        Some(regions) => regions.divergence_on_walls().map(Some),
    }
}

/// How the cases of the line of the one real parameter of an integral
/// begin (for the tests: `_parameter_cases(...)._legendre_first()`,
/// `len(..._binomial_cubics())`, `..._has_half_powers()`).
pub struct LineMethods {
    pub legendre_first: bool,
    pub binomial_cubics: usize,
    pub half_powers: bool,
}

/// [`LineMethods`] of `Integral(f, (x, a, b))`; `None` when it has no line
/// of one real parameter (`_parameter_cases` is `None`).
pub fn line_methods(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<LineMethods>> {
    let Some(line) = parameter_cases::parameter_cases(f, x, a, b, assumptions)? else {
        return Ok(None);
    };
    Ok(Some(LineMethods {
        legendre_first: line.legendre_first(),
        binomial_cubics: line.binomial_cubics()?.len(),
        half_powers: line.has_half_powers(),
    }))
}

/// The vain search for an antiderivative made once (for the tests, the
/// steps of `test_a_vain_search_for_an_antiderivative_is_made_once`): the
/// regions of `Integral(f, (x, a, b))` look for an antiderivative at their
/// first sample, and an integrator which shares their set looks for `f`
/// and `other` (whose antiderivative is `known`) in turn. `None` without
/// regions; otherwise whether the set was empty, whether the regions found
/// an antiderivative, the set after the search, whether the integrator
/// found a value for `f`, for `other`, for `other` once it is in the set,
/// and for `other` with its `known` antiderivative.
pub fn searched_in_vain_steps(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    other: &Basic,
    known: &Basic,
) -> PolyResult<Option<(bool, bool, Vec<Basic>, [bool; 4])>> {
    let Some(mut regions) = parameter_cases::parameter_regions(f, x, a, b, &[], false)? else {
        return Ok(None);
    };
    let empty: bool = regions.searched_in_vain.borrow().is_empty();
    let Some(sample) = regions.first_sample() else {
        return Ok(None);
    };
    let values: Values = regions.values(&sample);
    let found: bool = regions.antiderivative(&values)?.is_some();
    let mut searched: Vec<Basic> = regions.searched_in_vain.borrow().iter().cloned().collect();
    searched.sort_by_key(|e| e.to_string());
    let integrator: Integrator = Integrator::new(&[], true, false, false, false, true);
    integrator.share_searched_in_vain(&regions.searched_in_vain);
    let first: bool = integrator.antiderivative_method(f, x, a, b, 0, false, None)?.is_some();
    let second: bool = integrator
        .antiderivative_method(other, x, a, b, 0, false, None)?
        .is_some();
    regions.searched_in_vain.borrow_mut().insert(other.clone());
    let third: bool = integrator
        .antiderivative_method(other, x, a, b, 0, false, None)?
        .is_some();
    let fourth: bool = integrator
        .antiderivative_method(other, x, a, b, 0, false, Some(known))?
        .is_some();
    Ok(Some((empty, found, searched, [first, second, third, fourth])))
}

/// The value with `function` applied, case by case for a `Piecewise` of
/// cases (`ConditionalValue.mapped`).
fn mapped(found: &ConditionalValue, function: &mut dyn FnMut(&Basic, &Basic) -> R) -> PolyResult<ConditionalValue> {
    match found.cases() {
        None => Ok(ConditionalValue::new(
            function(&found.value, &found.condition)?,
            found.condition.clone(),
        )),
        Some(branches) => {
            // the class, unevaluated (Python's Piecewise(*...))
            let pieces: Vec<Basic> = branches
                .iter()
                .map(|(v, c)| Ok(Basic::new(Head::ExprCondPair, vec![function(v, c)?, c.clone()])))
                .collect::<PolyResult<_>>()?;
            Ok(ConditionalValue::new(
                Basic::new(Head::Piecewise, pieces),
                found.condition.clone(),
            ))
        }
    }
}

fn has_nan(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN))
}

/// The rational number which the float is written as (`0.5` is `1/2`), its
/// shortest decimal digits at its precision (`Fraction(str(node))`).
fn written_rational(value: &Rat, prec: u32) -> PolyResult<Basic> {
    let text: String = crate::core::float::float_str(value, prec);
    let malformed = || PolyError::Value(format!("could not convert string to a fraction: {:?}", text));
    let (mantissa, exponent): (&str, i64) = match text.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i64>().map_err(|_| malformed())?),
        None => (text.as_str(), 0),
    };
    let (whole, decimals): (&str, &str) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits: Int = format!("{}{}", whole, decimals)
        .parse::<Int>()
        .map_err(|_| malformed())?;
    let scale: i64 = exponent - decimals.len() as i64;
    let power: Rat = crate::numbers::rat_from_int(&Int::from(10).pow(scale.unsigned_abs() as usize));
    let digits: Rat = crate::numbers::rat_from_int(&digits);
    Ok(Basic::from_rational(if scale >= 0 {
        digits * power
    } else {
        digits / power
    }))
}

/// The integral of `f` over `(a, b)` without parameters and with decimal
/// numbers (`Float`): computed with each decimal replaced by the rational
/// number it is written as (`0.5` by `1/2`, as SymPy's
/// `nsimplify(rational=True)`), and the exact value evaluated at the precision
/// of the decimals; `None` when there is no decimal, when there are
/// parameters, or when the exact integral is not found (the decimals are kept
/// then). A closed form with decimals in it loses its digits when its terms
/// cancel: `v**2*exp(-1.0*v**2)` over `(10, oo)` was `1.86e-43 -
/// 2.16e-14*sqrt(pi)`, about `-3.8e-14`, where the integral is `1.87e-43`
/// (sympy/sympy#14637), and `(1 - x**2)**0.5/(4*x)` over `(1/sqrt(2), 1)` was
/// left unevaluated, which with `1/2` is `-sqrt(2)/8 + log(1 + sqrt(2))/4`
/// (sympy/sympy#23494) (`_with_exact_floats`).
fn with_exact_floats(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    integrate: &dyn Fn(&Basic, &Basic, &Basic) -> R,
) -> PolyResult<Option<Basic>> {
    let mut exact: Vec<(Basic, Basic)> = Vec::new();
    let mut precision: u32 = 0;
    for e in [f, a, b] {
        for node in e.preorder() {
            if let Head::Float { value, prec } = node.head() {
                if !exact.iter().any(|(k, _)| *k == node) {
                    exact.push((node.clone(), written_rational(value, *prec)?));
                    precision = precision.max(*prec);
                }
            }
        }
    }
    if exact.is_empty()
        || f.free_symbols().iter().any(|s| s != x)
        || !a.free_symbols().is_empty()
        || !b.free_symbols().is_empty()
    {
        return Ok(None);
    }
    let value: Basic = match integrands::with_symbolic_floats(f, a, b, &exact, integrate)? {
        Some(value) => value,
        None => {
            let rule: HashMap<Basic, Basic> = exact.into_iter().collect();
            integrate(&f.xreplace(&rule), &a.xreplace(&rule), &b.xreplace(&rule))?
        }
    };
    if is_unevaluated(&value) || !value.free_symbols().is_empty() {
        return Ok(None);
    }
    // (evaluated exactly to the precision of the decimals: their terms
    // cancel, (1 - erf(15.6...))*exp(243.29...) is of size 1e-107)
    let digits: usize = crate::core::float::prec_to_dps(precision).max(1) as usize;
    Ok(Some(crate::core::evalf::evalf(&value, digits, &[])?))
}

/// `Integral(f, (x, a, b))` under assumptions on the parameters
/// (`definite_integral`). An integral without parameters with decimals in it
/// is a decimal number.
///
/// Half of a `DiracDelta` at an end of the range counts (`DiracDelta(x)` over
/// `(0, oo)` is `1/2`); the derivatives of known functions are evaluated first
/// (`Derivative(Heaviside(x - 1), x)` is its delta), and a value which keeps a
/// delta function at an end, as the derivative `DiracDelta(x, 1)` at `x = 0`
/// does, is refused ("A delta at an end of the range" in
/// `docs/conventions.md`).
pub fn definite_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic], options: &Options) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    if a.has(x) || b.has(x) {
        // an end with the variable itself, Integral(1/z, (z, 1, z)): the bound variable renamed, the z of the end
        // being free (integration round 32, task CP2; it gave log(Abs(z)) for every z before the segment
        // convention of task DP)
        if let Some((g, t)) = realparts::bound_variable_renamed(f, x, a, b)? {
            return definite_integral(&g, &t, a, b, assumptions, options);
        }
    }
    let written: Basic = integrands::finite_sums_written_out(&integrands::derivatives_evaluated(f)?, x)?;
    let written: Basic = integrands::null_conditions_dropped(&written, x)?;
    let written: Basic = integrands::cosine_integrals_as_series(&written, x, a, b)?;
    let f: &Basic = &written;
    let unevaluated = || crate::integrals::integral::integral(f, x, Some((a, b)));
    if matches!(f.head(), Head::Piecewise) && !a.has(x) && !b.has(x) && !pairs(f).iter().any(|(_, c)| c.has(x)) {
        // cases on the parameters alone: the integral of each branch under its case (the y-integral of
        // Piecewise((0, Eq(z, 0)), ((1 - cos(pi*y*z))/(y*z), True)), sympy/sympy#5741, was left unevaluated)
        let mut branches: Vec<(Basic, Basic)> = Vec::new();
        for (value, condition) in pairs(f) {
            branches.push((definite_integral(&value, x, a, b, assumptions, options)?, condition));
        }
        if branches.iter().all(|(value, _)| is_unevaluated(value)) {
            return unevaluated();
        }
        return crate::functions::elementary::piecewise::piecewise(&branches);
    }
    let exact: Option<Basic> = with_exact_floats(f, x, a, b, &|g, lower, upper| {
        definite_integral(g, x, lower, upper, assumptions, options)
    })?;
    if let Some(value) = exact {
        return Ok(value);
    }
    let listed: Vec<Basic> = listed_assumptions(assumptions);
    let assumptions: &[Basic] = &listed;
    let plain: bool = !(options.principal_value || options.finite_part || options.regularize)
        && options.summability.is_none()
        && options.piecewise;
    if plain {
        if let Some(pole) = even_pole(f, x, a, b, assumptions)? {
            return Ok(pole);
        }
        let compute = |statements: &[Basic]| definite_integral(f, x, a, b, statements, options);
        if let Some(oriented) = divergent_by_orientation(f, x, a, b, assumptions, &compute)? {
            return Ok(oriented);
        }
    }
    let started: f64 = crate::timeout::clock();
    let mut open_cells: Vec<Basic> = Vec::new();
    let mut settled: Vec<Basic> = Vec::new();
    let mut found: Option<ConditionalValue> = match &options.summability {
        Some(method) => crate::integrals::summability::summable_integral(f, x, a, b, method, assumptions)?,
        None => conditional_integral_with_cells(
            f,
            x,
            a,
            b,
            assumptions,
            options.principal_value,
            options.finite_part,
            options.regularize,
            &mut open_cells,
            &mut settled,
        )?,
    };
    let missing = |found: &Option<ConditionalValue>| found.as_ref().is_none_or_nan();
    if missing(&found) && options.series && options.summability.is_none() {
        // the value as a convergent series, asked for (a decision of 2027-01-01: an unevaluated Sum is an answer
        // only on request), before the guesses and the decimals, an exact value being better
        found = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            series_values::series_value(f, x, a, b, assumptions)
        })?
        .flatten();
    }
    if missing(&found) && options.recognize {
        let constants: Vec<Basic> = crate::integrals::recognize::default_constants()?;
        if let Some(guessed) = crate::integrals::recognize::recognize_integral(f, x, a, b, &constants, 30)? {
            return Ok(guessed);
        }
    }
    if missing(&found) && options.numeric {
        if let Some((value, _)) = crate::integrals::validated::validated_integral(f, x, a, b, options.digits)? {
            return Ok(value);
        }
    }
    if missing(&found) {
        if plain && assumptions.is_empty() {
            let integral = |g: &Basic, statements: &[Basic]| definite_integral(g, x, a, b, statements, options);
            if let Some(found) = integrands::with_abstract_exponent(f, x, a, b, &integral)? {
                return Ok(found);
            }
        }
        return unevaluated();
    }
    let found_value: ConditionalValue = found.take().expect("found");
    // the last step, checked like the ones before it: the simplification is kept unless it is found to change
    // the value (case by case for the cases of the parameters) (within what the time limit has left, shared by
    // the cases, a tenth of it at least and a tenth of it kept for the checks of the tidied forms and for the
    // isolated values: the rewritings which a value needs to be read take no time, the simplifications of a case
    // took seconds each)
    use crate::integrals::marichev::{takes_time, SharedTime};
    let mut shared: Option<SharedTime> = None;
    if let Some(timeout) = crate::settings::settings().timeout {
        let values: Vec<Basic> = match found_value.cases() {
            None => vec![found_value.value.clone()],
            Some(cases) => cases.into_iter().map(|(value, _)| value).collect(),
        };
        let spent: f64 = (crate::timeout::clock() - started) / crate::settings::settings().time_scale;
        shared = Some(SharedTime::new(
            (timeout * 9.0 / 10.0 - spent).max(timeout / 10.0),
            values.iter().filter(|value| takes_time(value)).count(),
        ));
    }
    let mut tidied = |value: &Basic, condition: &Basic| -> R {
        if let Some(shared) = shared.as_mut() {
            if takes_time(value) {
                shared.next_case();
            }
        }
        crate::integrals::marichev::checked_tidy(value, assumptions, condition, shared.as_ref())
    };
    let found_value: ConditionalValue = mapped(&found_value, &mut tidied)?;
    let found_value: ConditionalValue = if options.piecewise {
        found_value.restricted(&|value, condition| hypergeometric_condition(value, condition, assumptions))?
    } else {
        found_value
    };
    let result: Basic = if options.piecewise {
        crate::integrals::conditions::without_reciprocals(&found_value.as_piecewise(&unevaluated()?)?, assumptions)?
    } else {
        found_value.value.clone()
    };
    if !options.special_values {
        return Ok(with_open_cases(&result, &open_cells));
    }
    let parameters: Vec<Basic> = parameters_of(f, x, a, b);
    let failure: RefCell<Option<crate::error::PolyError>> = RefCell::new(None);
    let at_point = |point: &crate::special_values::Point, at: &[Basic]| -> PolyResult<Option<Basic>> {
        use crate::special_values::replaced;
        let (g, lower, upper) = (replaced(f, point)?, replaced(a, point)?, replaced(b, point)?);
        let mut inner: Options = options.clone();
        inner.special_values = true;
        // half of what is left of the budget of the cases for the integral at the point, the limit of the value
        // checked by quadrature when it takes longer, and the other points their share (the bug: the integral of
        // atan(a*x)/(x*(1 + b**2*x**2)) at a = b took the whole budget, unevaluated in the end, and b = 0, where
        // it is oo, was not reached)
        let share: Option<f64> = crate::timeout::remaining_time().map(|left| left / 2.0);
        let computed: Option<Basic> =
            crate::timeout::attempt_within(share, || definite_integral(&g, x, &lower, &upper, at, &inner))?;
        let Some(value) = computed else {
            return checked_limit(&result, point, &g, x, &lower, &upper, at);
        };
        if !is_unevaluated(&value) {
            return Ok(Some(value));
        }
        if matches!(value.head(), Head::Piecewise) && pairs(&value).iter().any(|(e, _)| gives_a_value(e)) {
            // a value with cases at the point, the integral left unevaluated in the others: the value, without
            // the limit of the generic one (the bug: the limit of the value of sin(x)*x**(a - 1)*exp(-b*x) over
            // (0, oo) at a = 0, whose integral there is atan(1/b) for b > 0, took the budget of the case, which
            // was left out)
            return Ok(Some(value));
        }
        Ok(Some(
            checked_limit(&result, point, &g, x, &lower, &upper, at)?.unwrap_or(value),
        ))
    };
    // (a value of the exact rule of plainparameters converges exactly where its condition holds: the candidate points
    // where the integral is proved to diverge are skipped, their integrals taking seconds each to come back
    // unevaluated (exp(-u*v)*cosh(7*u) at v = 7 and v = -7, 13 s each by the G-functions))
    let exact_rule: bool = *a == Basic::zero()
        && *b == oo()
        && assumptions.is_empty()
        && !is_true_b(&found_value.condition)
        && plainparameters::exponential_polynomial_integral(f, x, a, b, &[])?.is_some();
    let defined = |point: &crate::special_values::Point| -> bool {
        if failure.borrow().is_some() {
            return false;
        }
        let check = || -> PolyResult<bool> {
            use crate::special_values::replaced;
            let g: Basic = replaced(f, point)?;
            if !crate::special_values::defined_problem(&g, std::slice::from_ref(x)) {
                return Ok(false);
            }
            for e in [a, b] {
                if has_nan_or_zoo(&replaced(e, point)?) {
                    return Ok(false);
                }
            }
            Ok(!(exact_rule && plainparameters::divergent_exponential_polynomial(&g, x, a, b)?))
        };
        match check() {
            Ok(v) => v,
            Err(e) => {
                *failure.borrow_mut() = Some(e);
                false
            }
        }
    };
    let value: R = crate::special_values::with_special_values_and_algebraic_points(
        &result,
        &parameters,
        assumptions,
        &at_point,
        Some(&defined),
        false,
        None,
        true,
        None,
        true,
        &settled,
        crate::special_values::MAX_POINTS,
        true,
    );
    if let Some(e) = failure.into_inner() {
        return Err(e);
    }
    let at_kernel = |at: &[Basic], statements: &[Basic]| -> PolyResult<Option<Basic>> {
        let mut inner: Options = options.clone();
        inner.special_values = true;
        Ok(Some(definite_integral(&at[0], x, &at[1], &at[2], statements, &inner)?))
    };
    // (and at the zeros of functions of the parameters: exp(x*sin(a)) over (0, 1) at sin(a) = 0)
    let value: Basic = crate::special_values::with_kernel_values(
        &value?,
        &[f.clone(), a.clone(), b.clone()],
        &parameters,
        assumptions,
        &at_kernel,
        &|at: &[Basic]| {
            crate::special_values::defined_problem(&at[0], std::slice::from_ref(x))
                && !at[1..].iter().any(has_nan_or_zoo)
        },
        false,
        None,
        true,
    )?;
    Ok(with_open_cases(&exhausted_by_points(&value, assumptions)?, &open_cells))
}

/// The statements of
/// [`lower_parameters_defined`](crate::integrals::conditions::lower_parameters_defined)
/// for `value` which the `condition` and the assumptions leave open
/// (`_hypergeometric_condition`).
fn hypergeometric_condition(value: &Basic, condition: &Basic, assumptions: &[Basic]) -> R {
    let mut conditions: Vec<Basic> = Vec::new();
    for statement in crate::integrals::conditions::lower_parameters_defined(value)? {
        let known: Vec<Basic> = with(assumptions, std::slice::from_ref(condition));
        let verdict: Option<Option<bool>> =
            crate::timeout::attempt_within(Some(2.0), || crate::assumptions::ask::ask(&statement, &known, None))?;
        if verdict.flatten() != Some(true) {
            conditions.push(statement);
        }
    }
    Ok(crate::core::logic::and_(&conditions))
}

/// A conjunction of assumptions as the list of its terms, the form the
/// methods read (the bug: `1/((x + a)*(x + b))` over `(0, 1)` under
/// `element(a, Reals) & element(b, Reals)` had no case `a = b` and other
/// values than under the list of the two statements)
/// (`_listed_assumptions`).
fn listed_assumptions(assumptions: &[Basic]) -> Vec<Basic> {
    match assumptions {
        [only] if matches!(only.head(), Head::And) => only.args().to_vec(),
        _ => assumptions.to_vec(),
    }
}

/// The cases of `value` with those of the cells in which the integral
/// converges and no value was found (`open_cells`, as conditions on the
/// parameters), each with the unevaluated integral of the last case, before
/// that case: `Piecewise((v, a < 0), (Integral(...), a > 1), (Integral(...),
/// True))` says that the case `a > 1` is one of the integral and has no
/// value yet, which the last case alone does not (it holds where the
/// integral diverges too). A value whose last case is not the unevaluated
/// integral without a condition is left as it is, as is a cell whose
/// condition has a case already. (The unevaluated node, not the function
/// `piecewise`, which gives the cases of one value one case.)
///
/// The bug: a cell whose computation ran out of its time was left out
/// without a trace, so that the same integral had more or fewer cases as the
/// machine was loaded, and nothing in the value told a cell which was not
/// finished from one where the integral diverges (`_with_open_cases`).
fn with_open_cases(value: &Basic, open_cells: &[Basic]) -> Basic {
    use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
    if open_cells.is_empty() || !matches!(value.head(), Head::Piecewise) {
        return value.clone();
    }
    let mut cases: Vec<(Basic, Basic)> = pairs(value);
    let Some((otherwise, last)) = cases.pop() else {
        return value.clone();
    };
    if !is_true_b(&last) || !matches!(otherwise.head(), Head::Integral) {
        return value.clone();
    }
    let given: usize = cases.len();
    for condition in open_cells {
        if *condition != last && !cases.iter().any(|(_, named)| named == condition) {
            cases.push((otherwise.clone(), condition.clone()));
        }
    }
    if cases.len() == given {
        return value.clone();
    }
    cases.push((otherwise, last));
    piecewise_node(cases.iter().map(|(v, c)| expr_cond_pair(v, c)).collect())
}

/// The cases beside the isolated values which may exhaust the others
/// together (`_EXHAUSTING_CASES`).
const EXHAUSTING_CASES: usize = 4;

/// Whether one of the `conditions`, built from relations of one real
/// parameter with real numbers, holds at every value of the parameter which
/// the assumptions (relations of this kind too) admit: each is constant
/// between two neighbouring bounds, so that the bounds and a rational number
/// between each two of them decide. `None` for other conditions. (The
/// general `ask` took two seconds for each of the cases of `sqrt(t**3 -
/// a)/(t + 2)**3` over `(1, oo)`.) (`_covers_the_line`)
pub fn covers_the_line(conditions: &[Basic], assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    let symbols: BTreeSet<Basic> = conditions
        .iter()
        .chain(assumptions)
        .flat_map(|e| e.free_symbols())
        .collect();
    if symbols.len() != 1 {
        return Ok(None);
    }
    let p: Basic = symbols.into_iter().next().expect("one symbol");
    if !matches!(p.head(), Head::Symbol(_) | Head::Dummy(..)) {
        return Ok(None);
    }
    let real: Basic = crate::assumptions::facts::element(&p, &crate::sets::sets::reals())?;
    let within: Vec<Basic> = assumptions
        .iter()
        .filter(|statement| **statement != real)
        .cloned()
        .collect();
    if is(&p, Predicate::extended_real) != Some(true) && within.len() == assumptions.len() {
        return Ok(None);
    }
    let mut bounds: Vec<(Rat, Basic)> = Vec::new();
    for condition in conditions.iter().chain(&within) {
        let relational = |n: &Basic| matches!(n.head(), Head::Relational(_));
        let atoms: Vec<Basic> = condition.atoms(Some(&relational));
        let rest: Basic = replace_where(condition, &relational, &|_: &Basic| Ok(true_b()))?;
        if !rest.free_symbols().is_empty() || atoms.is_empty() {
            return Ok(None);
        }
        for atom in &atoms {
            let (lhs, rhs) = (&atom.args()[0], &atom.args()[1]);
            let bound: &Basic = if *lhs == p { rhs } else { lhs };
            if (*lhs != p && *rhs != p) || !bound.free_symbols().is_empty() {
                return Ok(None);
            }
            if infinite(bound) {
                continue;
            }
            let number: Option<Complex> = numeric_value(bound, crate::numeric::dps_to_prec(40));
            let (Some(number), Some(true)) = (number, is(bound, Predicate::real)) else {
                return Ok(None);
            };
            if bounds.iter().all(|(_, other)| other != bound) {
                bounds.push((
                    crate::assumptions::ivarith::real_to_rat(&parts(&number).0),
                    bound.clone(),
                ));
            }
        }
    }
    bounds.sort_by(|u, v| u.0.cmp(&v.0));
    // (bounds which are not told apart decide nothing)
    let ten: Int = Int::from(10u8);
    let close: Rat = Rat::ONE / Rat::from(ten.pow(20));
    for w in bounds.windows(2) {
        let above: &Rat = &w[1].0;
        let size: Rat = if *above < Rat::ZERO {
            -above.clone()
        } else {
            above.clone()
        };
        if above - &w[0].0 < &close * (Rat::ONE + size) {
            return Ok(None);
        }
    }
    let mut points: Vec<Basic> = bounds.iter().map(|(_, bound)| bound.clone()).collect();
    match (bounds.first(), bounds.last()) {
        (Some((lowest, _)), Some((highest, _))) => {
            points.push(Basic::from_rational(Rat::from(lowest.floor() - Int::ONE)));
            points.push(Basic::from_rational(Rat::from(highest.ceil() + Int::ONE)));
            let two: Rat = Rat::from(Int::from(2));
            for w in bounds.windows(2) {
                points.push(Basic::from_rational((&w[0].0 + &w[1].0) / &two));
            }
        }
        _ => points.push(Basic::zero()),
    }
    for point in points {
        let rule: [(Basic, Basic); 1] = [(p.clone(), point)];
        let mut admitted: Vec<Basic> = Vec::new();
        for statement in &within {
            admitted.push(xr(statement, &rule)?);
        }
        if admitted.iter().any(is_false_b) {
            continue;
        }
        let mut truths: Vec<Basic> = Vec::new();
        for condition in conditions {
            truths.push(xr(condition, &rule)?);
        }
        if truths.iter().any(is_true_b) {
            continue;
        }
        if !truths.iter().all(is_false_b) || !admitted.iter().all(is_true_b) {
            return Ok(None);
        }
        return Ok(Some(false));
    }
    Ok(Some(true))
}

/// A value whose cases are isolated values of the parameters (`Eq(p, v)`)
/// and a case whose condition holds everywhere else under the assumptions
/// (or a few cases whose conditions do together), with the case which
/// completes them as the last one, without a condition, and the cases after
/// it (the unevaluated integral) left out: `Piecewise((0, Eq(a, 0)), (v, a**(-2) >
/// 0), (Integral(...), True))` for a real `a` is `Piecewise((0, Eq(a, 0)),
/// (v, True))`. The isolated values come first or among the others (the bug:
/// the cases `a <= 0`, `a < 2`, `Eq(a, 2)` and `a > 2` of `1/(sqrt((t + 1)*(t
/// + a))*(t + 2))` over `(0, oo)` for a real `a` were followed by the
/// unevaluated integral) (`_exhausted_by_points`).
pub fn exhausted_by_points(value: &Basic, assumptions: &[Basic]) -> R {
    if !matches!(value.head(), Head::Piecewise) {
        return Ok(value.clone());
    }
    let pairs_found: Vec<(Basic, Basic)> = pairs(value);
    let is_point = |condition: &Basic| -> PolyResult<bool> {
        Ok(crate::special_values::condition_point(condition)?.is_some_and(|p| !p.is_empty()))
    };
    // the first `i` cases, then the last one without a condition
    let finished = |i: usize, isolated: Option<&(Basic, Basic)>, last: &Basic| -> Basic {
        use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
        let mut kept: Vec<Basic> = pairs_found[..i]
            .iter()
            .chain(isolated)
            .map(|(v, c)| expr_cond_pair(v, c))
            .collect();
        kept.push(expr_cond_pair(last, &true_b()));
        piecewise_node(kept)
    };
    let mut points: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for (i, (e, condition)) in pairs_found.iter().enumerate() {
        if is_true_b(condition) || (!gives_a_value(e) && (!others.is_empty() || !is_point(condition)?)) {
            return Ok(value.clone());
        }
        let pointed: bool = is_point(condition)?;
        if pointed {
            points.push(condition.clone());
        } else {
            others.push(condition.clone());
        }
        if others.is_empty() {
            continue;
        }
        let mut all: Vec<Basic> = points.clone();
        all.extend(others.iter().cloned());
        let on_the_line: Option<bool> = covers_the_line(&all, assumptions)?;
        if on_the_line == Some(true) {
            if pointed && !is_point(&pairs_found[i - 1].1)? {
                // (the isolated value, at which no case before it holds,
                // first: (0, Eq(a, 0)), (v, True))
                return Ok(finished(i - 1, Some(&pairs_found[i]), &pairs_found[i - 1].0));
            }
            return Ok(finished(i, None, e));
        }
        if on_the_line == Some(false) || points.is_empty() {
            continue;
        }
        if others.len() > EXHAUSTING_CASES {
            return Ok(value.clone());
        }
        // (the cases together: b < 0 and b > 0 after Eq(b, 0))
        let together: Basic = crate::core::logic::or_(&others);
        let negated: Vec<Basic> = points.iter().map(crate::core::logic::not_).collect();
        let under: Vec<Basic> = with(assumptions, &negated);
        let verdict: Option<bool> =
            match crate::timeout::attempt_within(Some(2.0), || crate::assumptions::ask::ask(&together, &under, None)) {
                Ok(found) => found.flatten(),
                Err(PolyError::Type(_)) => None,
                Err(e) => return Err(e),
            };
        if verdict == Some(true) {
            return Ok(finished(i, None, e));
        }
    }
    Ok(value.clone())
}

trait NanCheck {
    fn is_none_or_nan(&self) -> bool;
}
impl NanCheck for Option<&ConditionalValue> {
    fn is_none_or_nan(&self) -> bool {
        match self {
            None => true,
            Some(v) => has_nan(&v.value),
        }
    }
}

/// The limit of the branch of `value` taken at the point (one
/// parameter), when finite and confirmed by the quadrature. The condition of
/// the branch which is left on the other parameters at the point stays that
/// of the value (the bug: `(a - 1)/((t - a)*(t - b))` over `(0, 1)` was 0 at
/// `b = 0` for every `a`, where it diverges, the limit of the branch of `a =
/// b = 1` or `a = 1` checked at the one sample `a = 1`) (`_checked_limit`).
fn checked_limit(
    value: &Basic,
    point: &crate::special_values::Point,
    g: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    if point.len() != 1 || !crate::settings::settings().numerical_checks {
        return Ok(None);
    }
    let (p, v) = &point[0];
    let branches: Vec<(Basic, Basic)> = if matches!(value.head(), Head::Piecewise) {
        pairs(value)
    } else {
        vec![(value.clone(), true_b())]
    };
    for (e, condition) in branches {
        let holds: Basic = xr(&condition, point)?;
        if is_unevaluated(&e) || is_false_b(&holds) {
            continue;
        }
        let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 4.0);
        let found: Option<Basic> =
            crate::timeout::attempt_within(budget, || crate::core::limits::limit(&e, p, v, "+-"))?;
        let Some(found) = found else {
            return Ok(None);
        };
        if is(&found, Predicate::finite) != Some(true) || has_head(&found, &|h| matches!(h, Head::Limit)) {
            return Ok(None);
        }
        if is_true_b(&holds) {
            let verdict: Option<bool> = verify_numerically(&found, g, x, a, b, assumptions, 2, &[])?;
            return Ok((verdict == Some(true)).then_some(found));
        }
        let under: Vec<Basic> = with(assumptions, std::slice::from_ref(&holds));
        if verify_numerically(&found, g, x, a, b, &under, 2, &[])? != Some(true) {
            return Ok(None);
        }
        let unevaluated: Basic = crate::integrals::integral::integral(g, x, Some((a, b)))?;
        return Ok(Some(parameter_cases::unevaluated_piecewise(&[
            (found, holds),
            (unevaluated, true_b()),
        ])));
    }
    Ok(None)
}

/// The integrand and bounds with the equalities among the assumptions
/// substituted (`_with_equalities`).
fn with_equalities(
    f: &Basic,
    a: &Basic,
    b: &Basic,
    x: &Basic,
    assumptions: &[Basic],
) -> PolyResult<(Basic, Basic, Basic)> {
    use crate::core::basic::RelOp;
    let mut replacement: Values = Vec::new();
    let is_symbol = |e: &Basic| matches!(e.head(), Head::Symbol(_) | Head::Dummy(..));
    for item in assumptions {
        let atoms: Vec<Basic> = if rel_op(item) == Some(RelOp::Eq) {
            vec![item.clone()]
        } else if matches!(item.head(), Head::And) {
            item.atoms(Some(&|n: &Basic| rel_op(n) == Some(RelOp::Eq)))
        } else {
            Vec::new()
        };
        for atom in atoms {
            let (lhs, rhs) = (&atom.args()[0], &atom.args()[1]);
            if is_symbol(lhs) && lhs != x && !rhs.has(lhs) && !rhs.has(x) {
                replacement.retain(|(k, _)| k != lhs);
                replacement.push((lhs.clone(), rhs.clone()));
            } else if is_symbol(rhs) && rhs != x && !lhs.has(rhs) && !lhs.has(x) {
                replacement.retain(|(k, _)| k != rhs);
                replacement.push((rhs.clone(), lhs.clone()));
            }
        }
    }
    if replacement.is_empty() {
        return Ok((f.clone(), a.clone(), b.clone()));
    }
    Ok((xr(f, &replacement)?, xr(a, &replacement)?, xr(b, &replacement)?))
}

/// The value of `Integral(f, (x, a, b))` with the condition under which it
/// holds (`conditional_integral`).
///
/// A plain (complex) parameter in the exponents of the integrand is taken
/// first by [`super::plainparameters`]: the value under the exact condition
/// of absolute convergence, an open region written with `re` and `im` (its
/// boundary and the isolated zeros of the coefficients outside it are left to
/// the other methods and to the cases of the isolated values; see
/// `docs/conventions.md`, "Plain parameters in the conditions of definite
/// integrals"). An end not known to be real makes the integral the one along
/// the straight segment ([`super::segments`], "Ends not known to be real"
/// there).
#[allow(clippy::too_many_arguments)]
pub fn conditional_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    principal_value: bool,
    finite_part: bool,
    regularize: bool,
) -> OptCV {
    conditional_integral_with_cells(
        f,
        x,
        a,
        b,
        assumptions,
        principal_value,
        finite_part,
        regularize,
        &mut Vec::new(),
        &mut Vec::new(),
    )
}

/// [`conditional_integral`] which adds to `open_cells` the cells of the case
/// analysis on the real parameters in which the integral converges and no
/// value was found, as conditions on the parameters ([`definite_integral`]
/// names them in its cases), and to `settled` the conditions of the cases
/// which leave out every isolated value of the parameter at which their
/// value is not defined (`conditional_integral(..., open_cells=...,
/// settled=...)`).
#[allow(clippy::too_many_arguments)]
fn conditional_integral_with_cells(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    principal_value: bool,
    finite_part: bool,
    regularize: bool,
    open_cells: &mut Vec<Basic>,
    settled: &mut Vec<Basic>,
) -> OptCV {
    let listed: Vec<Basic> = listed_assumptions(assumptions);
    let assumptions: &[Basic] = &listed;
    let (f, a, b) = with_equalities(&integrands::derivatives_evaluated(f)?, a, b, x, assumptions)?;
    let special: bool = principal_value || finite_part || regularize;
    if principal_value && !(finite_part || regularize) {
        // the principal value, asked for: the limits of the symmetric excisions at the poles inside the range and at
        // the infinite ends (integration round 32, task CR2)
        let value: Option<ConditionalValue> =
            crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                principalvalues::cauchy_principal_value(&f, x, &a, &b, assumptions)
            })?
            .flatten();
        if value.is_some() {
            return Ok(value);
        }
    }
    if !special {
        if let Some(smooth) = integrands::of_undefined_functions(&f, x, &a, &b, assumptions)? {
            return Ok(Some(smooth));
        }
        // plain (complex) parameters in the exponents: the value under the exact condition of absolute convergence, a
        // half-plane re(v) > 7 rather than Abs(arg(v - 7)) < pi/2 (the bugs: t**(I*v)*exp(-s*t) over (0, oo) had the
        // condition I*v > -1, which holds for no real v; exp(-a*exp(u) - u*v) was unevaluated after 90 s)
        if let Some(plain) = plainparameters::plain_parameter_integral(&f, x, &a, &b, assumptions)? {
            return Ok(Some(plain));
        }
        // Fourier integrals whose poles cross the real line as the plain parameters vary: one case per half plane of
        // the poles (gaps round, task IC; x*sin(a*x)/(x**2 - b**2) over (0, oo) stopped at the parametric poles after
        // 90-210 s before any method ran)
        let crossing: Option<ConditionalValue> =
            crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                crate::integrals::residues::crossing_oscillatory_integral(&f, x, &a, &b, assumptions)
            })?
            .flatten();
        if crossing.is_some() {
            return Ok(crossing);
        }
        // an end not known to be real: the integral along the segment (the bug: 1/x over (1, b) was log(Abs(b)) for
        // every b, the antiderivative of the real line)
        if let Some(along) = segments::segment_rational_integral(&f, x, &a, &b, assumptions)? {
            return Ok(Some(along));
        }
        if let Some(rooted) = parameter_cases::by_the_real_root(&f, x, &a, &b, assumptions, open_cells, settled)? {
            return Ok(Some(rooted));
        }
    }
    let mut found: Option<ConditionalValue> = conditional_integral_on_range(
        &f,
        x,
        &a,
        &b,
        assumptions,
        principal_value,
        finite_part,
        regularize,
        open_cells,
        settled,
    )?;
    if found.as_ref().is_none_or_nan() && !special {
        // no value for a plain parameter alone in an exponent: the value for positive parameters continued
        // analytically (the bug: exp(-t*cosh(x)) over (0, oo) was besselk(0, t) for a positive t and unevaluated after
        // 12 s for a plain one)
        let integrate = |g: &Basic, y: &Basic, lower: &Basic, upper: &Basic, statements: &[Basic]| -> OptCV {
            conditional_integral(g, y, lower, upper, statements, false, false, false)
        };
        let continued: Option<ConditionalValue> =
            plainparameters::continued_plain_integral(&f, x, &a, &b, assumptions, &integrate)?;
        if continued.is_some() {
            found = continued;
        }
    }
    let symbolic_ends: bool = !a.free_symbols().is_empty() || !b.free_symbols().is_empty();
    let checked: bool = symbolic_ends
        && !special
        && crate::settings::settings().numerical_checks
        && real_bounds(&a, &b)
        && !nested_complex_powers(&f);
    if !found.as_ref().is_some_and(|value| is_true_b(&value.condition)) && checked {
        // ends with parameters, where the methods have no value: the regions of the space of the parameters of
        // the integrand and of the ends (the bug: 1/(t**2 - a) over (0, b) came back unevaluated; the pole
        // sqrt(a) lies in the range, where the integral diverges, for b**2 >= a > 0 only); or have one under a
        // condition, which leaves out the walls where a singularity is at an end: the cases of the regions come
        // first, and the value of the methods where they claim nothing (the bug: 1/sqrt(t - a) over (0, b) had
        // its value for Ne(a, 0) & Ne(a, b) alone, and the unevaluated integral at a = 0 and a = b, where the
        // singularity is integrable and the same formula holds)
        if let Some(mut regions) = parameter_cases::parameter_regions(&f, x, &a, &b, assumptions, true)? {
            let first: Option<ConditionalValue> = regions.complete(&mut || Ok(None))?;
            found = parameter_cases::cases_before(first, found)?;
        }
    } else if found.as_ref().is_some_and(|value| value.cases().is_none()) && checked {
        // a value of the methods for every value of the parameters of the ends: checked in each region of their
        // space, the samples of the other checks falling in some of them only, and replaced by the cases of the
        // regions when one refutes it (the bug: log(t) over (0, b) with a real b was b*log(Abs(b)) - b, the
        // integral of log(Abs(t)), which lacks I*pi*b for b < 0; log(b - t) over (0, b) was b*(log(-b) - 1 -
        // I*pi), right for b > 0 alone)
        if let Some(mut regions) = parameter_cases::parameter_regions(&f, x, &a, &b, assumptions, true)? {
            let value: Basic = found.as_ref().expect("found").value.clone();
            if regions.refutes(&value)? {
                let kept: Option<ConditionalValue> = found.clone();
                found = regions.complete(&mut || Ok(kept.clone()))?;
            }
        }
    }
    if !special {
        found = parameter_cases::with_removable_singularities(found, &f, x, &a, &b, assumptions)?;
        found = exponentials::with_zero_integrand(found, &f, x, &a, &b, assumptions)?;
    }
    if let Some(value) = &found {
        if !is_true_b(&value.condition)
            && value.cases().is_none()
            && has_head(&value.condition, &|h| matches!(h, Head::Function(Function::Arg)))
        {
            // a condition on an argument which the last method leaves as it is, in its real form under the
            // assumptions (Abs(arg(a**(-2))) <= 0 for a real a is a**(-2) > 0)
            let condition: Basic = value.condition.clone();
            let real_condition: Option<Basic> = crate::timeout::attempt_within(Some(2.0), || {
                crate::integrals::conditions::decide(&condition, assumptions)
            })?
            .flatten();
            if let Some(real_condition) = real_condition {
                found = Some(ConditionalValue::new(value.value.clone(), real_condition));
            }
        }
    }
    if !special {
        // the methods read the range as real: for an end not known to be real, a value along the segment which avoids
        // the singular points (the bug: log(x)/x over (1, b) was log(b)**2/2 for every b, the segment passing through
        // the pole 0 for a negative b)
        found = segments::checked_on_segment(found, &f, x, &a, &b, assumptions)?;
    }
    Ok(found)
}

thread_local! {
    /// How many calls of [`real_parts_value`] are running
    /// (`_REAL_PARTS_DEPTH`).
    static REAL_PARTS_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One running call of [`real_parts_value`], counted until it is dropped
/// (the `finally` of the Python, also when a time limit unwinds).
struct RealPartsCall;

impl RealPartsCall {
    fn start() -> RealPartsCall {
        REAL_PARTS_DEPTH.with(|depth| depth.set(depth.get() + 1));
        RealPartsCall
    }
}

impl Drop for RealPartsCall {
    fn drop(&mut self) {
        REAL_PARTS_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

/// `realparts::real_parts_integral` under half the time limit, when
/// `realparts::needs_real_parts` says it applies, and not inside another
/// call: the method integrates its pieces by [`definite_integral`], which
/// came back to it on every piece (20 levels, each with half the time left:
/// the complete elliptic integral of `1/sqrt((1 - x**2)*(1 - t**2*x**2))`
/// went from 3 s to 38 s, and to its time limit under load)
/// (`_real_parts_value`).
fn real_parts_value(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic], negative_bases: bool) -> OptCV {
    if REAL_PARTS_DEPTH.with(|depth| depth.get()) > 0 || !realparts::needs_real_parts(f, x, a, b, negative_bases)? {
        return Ok(None);
    }
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 2.0);
    let _running = RealPartsCall::start();
    Ok(
        crate::timeout::attempt_within(budget, || realparts::real_parts_integral(f, x, a, b, assumptions, None))?
            .flatten(),
    )
}

/// Whether `f` is a rational function of `x` with numbers for coefficients,
/// `I` among them, over a finite range with numerical ends: the integrals
/// which [`crate::integrals::residues::finite_rational_integral`] computes
/// when the poles can be had, and nothing else does when they cannot
/// (`_complex_rational`).
fn is_complex_rational(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let free: BTreeSet<Basic> = f.free_symbols();
    if !f.has(&Basic::atom(Head::ImaginaryUnit))
        || free.len() != 1
        || !free.contains(x)
        || [a, b].iter().any(|end| !is_number(end) || !yes(end, Predicate::finite))
        || !rational_function(f, std::slice::from_ref(x))
    {
        return Ok(false);
    }
    let Some(fraction) = crate::integrals::residues::rational_function(f, x)? else {
        return Ok(false);
    };
    // I in a factor whose product is real, 1/((x - I)**2*(x + I)**2), is
    // not one (the other methods have its real forms)
    let mut coefficients: Vec<Basic> = fraction.numerator.coeffs();
    coefficients.extend(fraction.denominator.coeffs());
    Ok(coefficients.iter().any(|c| !yes(c, Predicate::extended_real)))
}

/// Whether `f` is a rational function of `x` with parameters and `I` in its
/// coefficients over a finite range with numerical ends: the integrals which
/// [`crate::integrals::residues::finite_rational_integral`] tries first, the
/// other methods following when it has no value
/// (`_parametric_complex_rational`).
fn is_parametric_complex_rational(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
    let free: BTreeSet<Basic> = f.free_symbols();
    if !f.has(&i_unit)
        || free.len() < 2
        || !free.contains(x)
        || [a, b].iter().any(|end| !is_number(end) || !yes(end, Predicate::finite))
        || !rational_function(f, std::slice::from_ref(x))
    {
        return Ok(false);
    }
    let Some(fraction) = crate::integrals::residues::rational_function(f, x)? else {
        return Ok(false);
    };
    let mut coefficients: Vec<Basic> = fraction.numerator.coeffs();
    coefficients.extend(fraction.denominator.coeffs());
    Ok(coefficients.iter().any(|c| c.has(&i_unit)))
}

/// [`conditional_integral`] by the methods on the range as it is given, the
/// equalities of the assumptions applied (`_conditional_integral`).
///
/// Integrands with `re`, `im`, `conjugate`, `Abs`, `sign` or `arg` of complex
/// functions of `x`, on a real range or a segment, go first through the
/// pieces where they are analytic (integration round 32, task CP2). An answer
/// of that method under a condition waits for the other methods, which may
/// hold everywhere, and is given only when they find none: the complete
/// elliptic integral of `1/sqrt((1 - x**2)*(1 - t**2*x**2))` is
/// `elliptic_k(t**2)` for every `t`, and the real parts gave it for a real
/// `t` only.
#[allow(clippy::too_many_arguments)]
fn conditional_integral_on_range(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    principal_value: bool,
    finite_part: bool,
    regularize: bool,
    open_cells: &mut Vec<Basic>,
    settled: &mut Vec<Basic>,
) -> OptCV {
    let mut conditional_parts: Option<ConditionalValue> = None;
    if !(principal_value || finite_part || regularize) {
        conditional_parts = real_parts_value(f, x, a, b, assumptions, false)?;
        if conditional_parts
            .as_ref()
            .is_some_and(|parts| is_true_b(&parts.condition))
        {
            return Ok(conditional_parts);
        }
    }
    let found: Option<ConditionalValue> = conditional_integral_by_methods(
        f,
        x,
        a,
        b,
        assumptions,
        principal_value,
        finite_part,
        regularize,
        open_cells,
        settled,
    )?;
    Ok(found.or(conditional_parts))
}

/// The methods of [`conditional_integral_on_range`] in turn
/// (`_conditional_integral_by_methods`).
#[allow(clippy::too_many_arguments)]
fn conditional_integral_by_methods(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    principal_value: bool,
    finite_part: bool,
    regularize: bool,
    open_cells: &mut Vec<Basic>,
    settled: &mut Vec<Basic>,
) -> OptCV {
    let (f, a, b) = (f.clone(), a.clone(), b.clone());
    let integrator: Integrator = Integrator::new(assumptions, true, principal_value, finite_part, regularize, true);
    let special: bool = principal_value || finite_part || regularize;
    let nested: bool = nested_complex_powers(&f);
    if real_bounds(&a, &b) && nested && !special {
        if let Some(found) = integrator.branchwise(&f, x, &a, &b)? {
            return Ok(Some(found));
        }
    }
    if !real_bounds(&a, &b) || nested {
        return integrator.last(&f, x, &a, &b, 0);
    }
    if a == b {
        return Ok(Some(ConditionalValue::new(Basic::zero(), true_b())));
    }
    if !special {
        // an odd rational integrand over a symmetric range: 0 where it
        // converges, under the exact condition (known bugs, batch 37)
        if let Some(odd) = crate::integrals::oddintegrands::odd_rational_integral(&f, x, &a, &b, assumptions)? {
            return Ok(Some(odd));
        }
    }
    let mut computed: Option<Option<ConditionalValue>> = None;
    let mut generic = || -> OptCV {
        if computed.is_none() {
            let parametric: bool = integrator.parametric_points(&f, x, &a, &b)?;
            let budget: Option<f64> = crate::settings::settings()
                .timeout
                .map(|t| t / if parametric { 1.0 } else { 2.0 });
            computed = Some(
                crate::timeout::attempt_within(budget, || integrator.integrate(&f, x, &a, &b, 0, false, false))?
                    .flatten(),
            );
        }
        Ok(computed.clone().flatten())
    };
    // one real parameter in an integrand built from polynomials by powers and logarithms: the integral case by
    // case on the line of the parameter, cut where a singularity enters or leaves the range (the bug: 1/(t**2 -
    // a) over (0, 1) had the value for a < 0 only, and was left unevaluated for a > 1, where it converges)
    if !special {
        if let Some(mapped) = absolute_value_orders(&f, x, &a, &b, assumptions)? {
            return Ok(Some(mapped));
        }
        if let Some(mapped) = orders::linear_denominator_cases(&f, x, &a, &b, assumptions)? {
            return Ok(Some(mapped));
        }
        if let Some(mapped) = cosine_cases(&f, x, &a, &b, assumptions)? {
            return Ok(Some(mapped));
        }
        if let Some(mapped) = exponentials::exponential_cases(&f, x, &a, &b, assumptions, open_cells)? {
            return Ok(Some(mapped));
        }
    }
    let mut line: Option<parameter_cases::ParameterCases> = if special {
        None
    } else {
        parameter_cases::parameter_cases(&f, x, &a, &b, assumptions)?
    };
    if let Some(cases) = line.as_ref() {
        integrator.share_searched_in_vain(&cases.searched_in_vain);
    }
    if let Some(cases) = line.as_mut() {
        if cases.admissible.len() > 1 {
            if let Some(completed) = cases.complete(&mut generic)? {
                open_cells.extend(cases.open_cells().iter().cloned());
                settled.extend(cases.settled.iter().cloned());
                return Ok(Some(completed));
            }
            if cases.diverges_everywhere()? {
                // the integral diverges in every cell of the line and at every cut: the methods on the whole line
                // have no value, and what they found was left out by the guard of the cells (the bug: log(t**2 +
                // a)/t**2 over (0, oo), the wall b = 0 of log(t**2 + a)/(t**2 + b), spent an eighth of the time
                // limit in them and a second in the last method before its one value, at the isolated a = 1 where
                // the singularity is removable, which the caller finds)
                return Ok(None);
            }
        }
    }
    // several real parameters: the integral region by region of their space, cut by the same polynomials (the
    // bug: 1/(a*t + b) over (0, 1) was log((a + b)/b)/a for every real a and b); a value of the methods on the
    // whole space which no region confirms is not returned
    let regions: Option<parameter_cases::ParameterRegions> = if line.is_some() || special {
        None
    } else {
        parameter_cases::parameter_regions(&f, x, &a, &b, assumptions, false)?
    };
    if let Some(mut regions) = regions {
        if crate::settings::settings().numerical_checks {
            integrator.share_searched_in_vain(&regions.searched_in_vain);
            let in_regions: Option<ConditionalValue> = regions.complete(&mut generic)?;
            if in_regions.is_some() {
                open_cells.extend(regions.open_cells().iter().cloned());
            }
            return Ok(in_regions);
        }
    }
    let mut found: Option<ConditionalValue> = generic()?;
    let parametric: bool = integrator.parametric_points(&f, x, &a, &b)?;
    let guard: Basic = pole_guard(&integrator, &f, x, &a, &b, assumptions, line.as_mut())?;
    found = guarded(found, &guard, assumptions)?;
    if let Some(value) = &found {
        if refuted(value, &f, x, &a, &b, assumptions, integrator.continued.get())? {
            // (a refuted value of the whole line: the cells of the line of the parameter by the antiderivative,
            // when there is a line)
            if let Some(cases) = line.as_mut() {
                if cases.admissible.len() == 1 && is_true_b(&value.condition) {
                    if let Some(completed) = cases.complete(&mut || Ok(None))? {
                        return Ok(Some(completed));
                    }
                }
            }
            found = None;
        }
    }
    if let Some(found) = &found {
        if is_true_b(&found.condition) {
            return Ok(Some(found.clone()));
        }
    }
    if parametric || (found.is_some() && integrator.cases_found.get()) {
        return Ok(found);
    }
    if found.is_none() && is_complex_rational(&f, x, &a, &b)? {
        // the partial fractions at the poles are the whole method there
        // ([`Integrator::integrate`]); the last one spent 8 s on the
        // antiderivative of 1/(x**13 + x + I) in RootSum
        return Ok(None);
    }
    if found.is_some() && is_parametric_complex_rational(&f, x, &a, &b)? {
        // the condition is that of the values of the parameters at which a
        // pole lies on the range and the integral has no value (Ne(a, 0)
        // for 1/(x - 1/2 - a*I) over (0, 1)): the last method's value there
        // cannot be checked, and it was I*pi at a = 0
        return Ok(found);
    }
    if found.is_none() && !special {
        // powers of bases which are negative on the range, on their principal branches: (sin(z)/(cos(z) - 1))**(1/3)
        // over (0, pi) (integration round 32, task CP2)
        let parts: Option<ConditionalValue> = real_parts_value(&f, x, &a, &b, assumptions, true)?;
        if parts.is_some() {
            return Ok(parts);
        }
    }
    let fallback: Option<ConditionalValue> = guarded(integrator.last(&f, x, &a, &b, 0)?, &guard, assumptions)?;
    if let (Some(fb), Some(fd)) = (&fallback, &found) {
        if is_true_b(&fb.condition)
            && crate::settings::settings().numerical_checks
            && !holds_outside(&fb.value, &fd.condition, &f, x, &a, &b, assumptions)?
        {
            return Ok(found);
        }
        if is_true_b(&fb.condition)
            && crate::settings::settings().numerical_checks
            && !holds_outside(
                &fb.value,
                &crate::core::logic::not_(&fd.condition),
                &f,
                x,
                &a,
                &b,
                assumptions,
            )?
        {
            // an unconditional answer of the last method which is wrong where the condition of the methods of
            // the package holds: it holds where that condition fails (checked above), the value of the package
            // where it holds (the bug: exp(-(x - x0)**2)/sqrt(x) over (0, oo) was the value for x0 > 0 alone,
            // complex for x0 < 0, where the methods had found the other one, sympy/sympy#12626)
            let cases: Basic = crate::functions::elementary::piecewise::piecewise(&[
                (fd.value.clone(), fd.condition.clone()),
                (fb.value.clone(), crate::core::logic::true_()),
            ])?;
            return Ok(Some(ConditionalValue::new(cases, crate::core::logic::true_())));
        }
    }
    if let Some(fb) = &fallback {
        if found.is_none() || is_true_b(&fb.condition) {
            return Ok(fallback);
        }
    }
    Ok(found)
}

/// A function of `cos(x)` alone with parameters under a square root, over a
/// range within `[0, pi]` at whose ends the cosine is rational, as the
/// algebraic integral in `u = cos(x)` ([`crate::integrals::elliptic::cosine_substitution`]),
/// whose cases on the line of the parameter are those of the position of the
/// zeros of the radicand against the range (the bug: `1/sqrt(a - cos(t))`
/// over `(0, pi)` had the value for `a > 1` alone, where the radicand is
/// positive; for `-1 < a < 1` it changes its sign at `acos(a)` and the
/// integral is complex, for `a < -1` it is negative). `None` when the
/// integrand is of another kind or the algebraic integral has no value
/// (`_cosine_cases`).
fn cosine_cases(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let half_root = |node: &Basic| {
        node.is_pow()
            && node.args()[1].is_number_node()
            && node.args()[1]
                .as_rational()
                .is_some_and(|r| crate::numbers::denom(r) == Int::from(2))
            && node.has(x)
    };
    if !has_function(f, &[Function::Cos])
        || f.free_symbols().iter().all(|s| s == x)
        || !f.preorder().iter().any(half_root)
    {
        return Ok(None);
    }
    let Some((h, u, lower, upper)) = crate::integrals::elliptic::cosine_substitution(f, x, a, b, assumptions)? else {
        return Ok(None);
    };
    let rational = |e: &Basic| e.is_number_node() && e.as_rational().is_some();
    if !rational(&lower) || !rational(&upper) {
        return Ok(None);
    }
    let Some(mut line) = parameter_cases::parameter_cases(&h, &u, &lower, &upper, assumptions)? else {
        return Ok(None);
    };
    if line.admissible.len() < 2 {
        return Ok(None);
    }
    let Some(value) = line.complete(&mut || Ok(None))? else {
        return Ok(None);
    };
    if value.value.has(&u) || value.condition.has(&u) || is_unevaluated(&value.value) {
        return Ok(None);
    }
    Ok(Some(value))
}

/// Logarithms of rational functions over simple poles, in real dilogarithms
/// ([`crate::integrals::dilogarithms::logarithm_over_poles`]), when the
/// signs the form depends on are known without a sample of the parameters
/// (the bug: `log(t**2 + 2)/(t + 1)` over `(0, 1)` came back unevaluated
/// after 24 seconds) (`_Integrator._logarithm_over_poles`).
fn logarithm_over_the_poles(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptCV {
    use crate::integrals::dilogarithms::logarithm_over_poles;
    if has_function(f, &[Function::Log])
        && crate::integrals::logarithmic::logarithm_power_times_rational(f, x)?.is_some()
    {
        // (its antiderivative in polylogarithms has the shorter forms)
        return Ok(None);
    }
    let mut value: Option<Basic> = logarithm_over_poles(f, x, a, b, None)?;
    if value.is_none() {
        // (x over a function of exp(x) is a logarithm over the poles in u = exp(x))
        if let Some((g, u, lower, upper)) = exponentials::in_the_exponential(f, x, a, b)? {
            value = logarithm_over_poles(&g, &u, &lower, &upper, None)?;
        }
    }
    Ok(value.map(|value| ConditionalValue::new(value, true_b())))
}

/// The condition on the parameters which keeps out of `[a, b]` the
/// singularities of `f` which could not be placed against the range, not
/// being real for all real parameters (the zeros `a/2 +- sqrt(a**2 - 4)/2`
/// of `x**2 - a*x + 1`): for each point a sample of the parameters is looked
/// for at which it is real and in the range; when the integrand grows like
/// a pole there, the values of the parameters which put the point in the
/// range are excluded; `true` when there is nothing to exclude
/// (`_pole_guard`; the bug: `Integral(1/(x**2 - a*x + 1), (x, 0, 1))` was a
/// finite complex value for `a > 2`).
///
/// With one real parameter and singularities which are zeros of polynomials
/// (the `line` of the parameter, computed here when it is not given) the
/// condition is exact and written on the parameter: the cells of the line
/// in which the integral does not diverge, each decided at a sample.
fn pole_guard(
    integrator: &Integrator,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    line: Option<&mut parameter_cases::ParameterCases>,
) -> R {
    use crate::core::relational as rl;
    let parameters: Vec<Basic> = parameters_of(f, x, a, b);
    if !crate::settings::settings().numerical_checks || parameters.is_empty() {
        return Ok(crate::core::logic::true_());
    }
    if integrator.singular_placement(f, x, a, b)?.is_some() {
        return Ok(crate::core::logic::true_());
    }
    let key = (f.clone(), a.clone(), b.clone());
    let Some(Some(points)) = integrator.singular_points.borrow().get(&key).cloned() else {
        return Ok(crate::core::logic::true_());
    };
    let mut computed_line: Option<parameter_cases::ParameterCases>;
    let line: Option<&mut parameter_cases::ParameterCases> = match line {
        Some(line) => Some(line),
        None => {
            computed_line = parameter_cases::parameter_cases(f, x, a, b, assumptions)?;
            computed_line.as_mut()
        }
    };
    if let Some(line) = line {
        if let Some(exact) = line.guard()? {
            return Ok(exact);
        }
    }
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {}, {}, 'poles')", f, a, b));
    let mut excluded: Vec<Basic> = Vec::new();
    for point in points {
        if point.free_symbols().is_empty()
            || point.has(x)
            || is(&point, Predicate::extended_real) == Some(true)
            || is(&point, Predicate::real) == Some(false)
        {
            continue;
        }
        // (the nodes, not their values: im of a root of a parameter is written with atan2)
        let imaginary: Basic = Basic::new(Head::Function(Function::Im), vec![point.clone()]);
        let real: Basic = Basic::new(Head::Function(Function::Re), vec![point.clone()]);
        let mut inside: Vec<Basic> = vec![rl::eq(&imaginary, &Basic::zero())?];
        let mut outside: Vec<Basic> = vec![rl::ne(&imaginary, &Basic::zero())?];
        if *a != neg_oo() {
            inside.push(rl::ge(&real, a)?);
            outside.push(rl::lt(&real, a)?);
        }
        if *b != oo() {
            inside.push(rl::le(&real, b)?);
            outside.push(rl::gt(&real, b)?);
        }
        let Some(values) = sample(&parameters, &with(assumptions, &inside), &mut rng)? else {
            continue;
        };
        let (g, at) = (xr(f, &values)?, xr(&point, &values)?);
        if has_nan_or_zoo(&g) || !at.free_symbols().is_empty() || is(&at, Predicate::real) != Some(true) {
            continue;
        }
        if grows_like_a_pole(&g, x, &at, true)? || grows_like_a_pole(&g, x, &at, false)? {
            excluded.push(crate::core::logic::or_(&outside));
        }
    }
    Ok(crate::core::logic::and_(&excluded))
}

/// A finite value under the condition of [`pole_guard`] as well; `None`
/// when the assumptions refute it (`_guarded`).
fn guarded(found: Option<ConditionalValue>, guard: &Basic, assumptions: &[Basic]) -> OptCV {
    let Some(found) = found else { return Ok(None) };
    let infinite: bool = has_head(&found.value, &|h| {
        matches!(h, Head::Infinity | Head::ComplexInfinity | Head::NaN)
    });
    if is_true_b(guard) || infinite {
        return Ok(Some(found));
    }
    let both: Basic = crate::core::logic::and_(&[found.condition.clone(), guard.clone()]);
    Ok(crate::integrals::conditions::decide(&both, assumptions)?.map(|c| ConditionalValue::new(found.value, c)))
}

/// Whether a value of the methods of the package which holds under a
/// condition, or has cases in the parameters, disagrees with the
/// quadrature at samples of the parameters under its condition, each case
/// in its own region (`verify_numerically`, under a quarter of the time
/// limit; a case which no sample is found for counts) (`_refuted`).
///
/// A plain value is checked as well when it was `continued` in the
/// parameters (the Marichev–Adamchik method, Slater's theorem, a Mellin
/// transform at a point), under an eighth of the time limit; a value which
/// cannot be checked there is kept.
fn refuted(
    found: &ConditionalValue,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    continued: bool,
) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks || has_function(f, &[Function::DiracDelta]) {
        return Ok(false);
    }
    let plain: bool = is_true_b(&found.condition) && !has_head(&found.value, &|h| matches!(h, Head::Piecewise));
    let infinities: bool = has_head(&found.value, &|h| {
        matches!(
            h,
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    });
    if plain && (!continued || infinities) {
        return Ok(false);
    }
    if parameters_of(f, x, a, b).is_empty() {
        return Ok(false);
    }
    let under: Vec<Basic> = with(assumptions, std::slice::from_ref(&found.condition));
    let budget: Option<f64> = crate::settings::settings()
        .timeout
        .map(|t| t / if plain { 8.0 } else { 4.0 });
    let verdict =
        crate::timeout::attempt_within(budget, || verify_numerically(&found.value, f, x, a, b, &under, 2, &[]))?;
    Ok(verdict == Some(Some(false)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    #[test]
    fn oscillation_of_asymptotically_linear_arguments() {
        // Python: test_oscillation_of_asymptotically_linear_arguments
        let read = |text: &str| parse(text, true).expect("an expression");
        let x: Basic = read("x");
        let frequency = |text: &str| {
            asymptotic_frequency(&read(text), &x)
                .expect("a frequency")
                .map(|k| to_f64(&k))
        };
        for (text, expected) in [("sqrt(x**2 + 1)", 1.0), ("2*sqrt(x**2 + 9)", 2.0)] {
            assert!((frequency(text).expect("linear") - expected).abs() < 1e-12, "{text}");
        }
        for text in ["x**2", "log(x)", "sqrt(x)", "x*log(x)", "x + log(x)"] {
            assert_eq!(frequency(text), None, "{text}");
        }
        let f: Basic = read("sin(sqrt(x**2 + 1))/sqrt(x**2 + 1)");
        for (value, agrees) in [("pi*besselj(0, 1)/2", true), ("pi*besselj(0, 1)/3", false)] {
            let found = verify_numerically(&read(value), &f, &x, &Basic::zero(), &oo(), &[], 2, &[]);
            assert_eq!(found.expect("a check"), Some(agrees), "{value}");
        }
    }
}
