//! Port of `sympy_extras/solvers/_special_values.py`: the cases of the
//! isolated values of the parameters of a differential equation at which
//! its general solution (or the basis of a linear homogeneous equation) is
//! undefined or not general, with the helpers ported from SymPy it needs
//! (`ode_order`, the Berkowitz determinant, `dotprodsimp`).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::error::{PolyError, PolyResult};
use crate::special_values::Point;

type R = PolyResult<Basic>;

/// The seconds given to the proof that the residual of a solution at a
/// point vanishes identically (`_PROOF_SECONDS`).
const PROOF_SECONDS: f64 = 10.0;
/// The digits of the numerical check of a solution which is not proved
/// (`_CHECK_DIGITS`).
const CHECK_DIGITS: usize = 50;
/// The seconds given to the inversion of an implicit relation
/// (`_CHECK_SECONDS`).
const CHECK_SECONDS: f64 = 2.0;
/// The most points of the parameters which get cases in the solution of a
/// system (`_MAX_SYSTEM_POINTS`).
const MAX_SYSTEM_POINTS: usize = 8;
/// The share of the time limit given to the cases of the solution of a
/// system (that of a scalar value is a tenth) (`_SYSTEM_BUDGET_SHARE`).
const SYSTEM_BUDGET_SHARE: f64 = 0.3;
/// The most equations in a condition which is simplified
/// (`_MAX_LOGIC_ATOMS`).
const MAX_LOGIC_ATOMS: usize = 6;
/// The digits of the numerical checks (`_DIGITS`).
const DIGITS: usize = 30;

/// The general solution of an equation (with a point substituted), or
/// `None` (`SolveAt`).
pub type SolveAt<'a> = &'a dyn Fn(&Basic) -> PolyResult<Option<Basic>>;
/// The independent solutions of a linear equation (with a point
/// substituted), or `None` (`BasisAt`).
pub type BasisAt<'a> = &'a dyn Fn(&Basic) -> PolyResult<Option<Vec<Basic>>>;
/// The explicit branches of the solution of an equation (with a point
/// substituted).
pub type BranchesAt<'a> = &'a dyn Fn(&Basic) -> PolyResult<Vec<Basic>>;
/// The components of the general solution of a system at a point of the
/// parameters (with the cases of the parameters left), or `None` when it is
/// not found or not checked (`VectorAt`).
pub type VectorAt<'a> = &'a dyn Fn(&Point) -> PolyResult<Option<Vec<Basic>>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn rat(p: i64, q: i64) -> Basic {
    Basic::rational(crate::numbers::Int::from(p), crate::numbers::Int::from(q)).expect("a nonzero denominator")
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    let value: Basic = crate::core::function::xreplace_evaluated(e, &map)?;
    if !is_expr(&value) {
        return Err(PolyError::Type(format!("{} is not an expression", value)));
    }
    Ok(value)
}
fn is_expr(b: &Basic) -> bool {
    !crate::core::logic::is_boolean(b) && !crate::sets::sets::is_set(b) && !matches!(b.head(), Head::Tuple)
}
fn symbols_of(e: &Basic) -> BTreeSet<Basic> {
    e.free_symbols()
}
fn sorted(symbols: BTreeSet<Basic>) -> Vec<Basic> {
    let mut v: Vec<Basic> = symbols.into_iter().collect();
    v.sort_by_key(crate::core::symbol::name_key);
    v
}

/// The variable of `f(x)` (`_variable`).
fn variable(f: &Basic) -> PolyResult<Basic> {
    match f.args().first() {
        Some(x) if x.is_symbol() => Ok(x.clone()),
        _ => Err(PolyError::Value("the function must depend on a symbol".to_string())),
    }
}

/// The number of variables of a derivative, with their counts
/// (`len(Derivative.variables)`).
fn derivative_count(d: &Basic) -> usize {
    d.args()[1..]
        .iter()
        .map(|pair| {
            if matches!(pair.head(), Head::Tuple) && pair.args().len() == 2 {
                pair.args()[1]
                    .as_rational()
                    .and_then(|r| usize::try_from(&crate::numbers::numer(r)).ok())
                    .unwrap_or(1)
            } else {
                1
            }
        })
        .sum()
}

/// The order of the highest derivative of `func` in `expr` (SymPy's
/// `ode_order`).
pub fn ode_order(expr: &Basic, func: &Basic) -> usize {
    if !expr.has(func) {
        return 0;
    }
    if matches!(expr.head(), Head::Derivative) {
        if expr.args()[0] == *func {
            return derivative_count(expr);
        }
        let inner: &[Basic] = expr.args()[0].args();
        let mut order: usize = derivative_count(expr);
        if !inner.is_empty() {
            order += inner.iter().map(|a| ode_order(a, func)).max().unwrap_or(0);
        }
        return order;
    }
    expr.args().iter().map(|a| ode_order(a, func)).max().unwrap_or(0)
}

/// The determinant of a square matrix of expressions as SymPy's
/// `det(method='berkowitz')` computes it (`determinant`).
pub fn determinant(rows: &[Vec<Basic>]) -> R {
    let n: usize = rows.len();
    if rows.iter().any(|row| row.len() != n) {
        return Err(PolyError::Value("the matrix is not square".to_string()));
    }
    let m = |i: usize, j: usize| rows[i][j].clone();
    match n {
        0 => Ok(Basic::one()),
        1 => Ok(m(0, 0)),
        2 => dotprodsimp(&sub(&mul(&[m(0, 0), m(1, 1)])?, &mul(&[m(0, 1), m(1, 0)])?)?),
        3 => dotprodsimp(&add(&[
            mul(&[m(0, 0), m(1, 1), m(2, 2)])?,
            mul(&[m(0, 1), m(1, 2), m(2, 0)])?,
            mul(&[m(0, 2), m(1, 0), m(2, 1)])?,
            neg(&mul(&[m(0, 2), m(1, 1), m(2, 0)])?)?,
            neg(&mul(&[m(0, 0), m(1, 2), m(2, 1)])?)?,
            neg(&mul(&[m(0, 1), m(1, 0), m(2, 2)])?)?,
        ])?),
        _ => {
            let vector: Vec<Basic> = berkowitz_vector(rows)?;
            let last: Basic = vector.last().expect("nonempty").clone();
            if n % 2 == 0 {
                Ok(last)
            } else {
                neg(&last)
            }
        }
    }
}

/// SymPy's `dotprodsimp` (`dotprodsimp`).
pub fn dotprodsimp(expr: &Basic) -> R {
    if !expr.is_add() && !expr.is_mul() && !expr.is_pow() {
        return Ok(expr.clone());
    }
    let hints = crate::core::function::Hints {
        mul: true,
        multinomial: true,
        power_base: false,
        power_exp: false,
        log: false,
        ..crate::core::function::Hints::DEFAULT
    };
    let mut expr: Basic = crate::core::function::expand_with(expr, true, hints)?;
    let (exprops, ratfunc) = count_ops_alg(&expr)?;
    if crate::core::expr::is_false(&expr, crate::core::assumptions::Predicate::commutative) {
        // (SymPy replaces the noncommutative functions by commutative
        // dummies: their commutators were 0)
        return Ok(expr);
    }
    if exprops >= 6 {
        // SymPy's empirical cutoff for the expensive simplification
        if ratfunc {
            let mut dummies: Vec<(Basic, Basic)> = Vec::new();
            let expr2: Basic = nonalgebraic_dummies(&expr, &mut dummies)?;
            if expr2.ptr_eq(&expr) || count_ops_alg(&expr2)?.0 >= 6 {
                let expr3: Basic = cancel(&expr2)?;
                if expr3 != expr2 {
                    let back: Vec<(Basic, Basic)> = dummies.iter().map(|(e, d)| (d.clone(), e.clone())).collect();
                    let restored: Basic = crate::core::subs::subs_pairs(&expr3, &back)?;
                    if !is_expr(&restored) {
                        return Err(PolyError::Type(format!("{} is not an expression", restored)));
                    }
                    expr = restored;
                }
            }
        }
    } else if exprops == 5 && expr.is_add() && special_quotient(&expr) {
        // the very special case x/(x - 1) - 1/(x - 1) = 1
        let expr2: Basic = crate::polys::rationaltools::together(&expr, false, true)?;
        if count_ops_alg(&expr2)?.0 < exprops {
            expr = expr2;
        }
    }
    Ok(expr)
}

fn special_quotient(expr: &Basic) -> bool {
    let args: &[Basic] = expr.args();
    if args.len() < 2 || !args[0].is_mul() || !args[1].is_mul() {
        return false;
    }
    let reciprocal = |m: &Basic| {
        let last: &Basic = m.args().last().expect("a product has factors");
        last.is_pow() && last.args()[1] == int(-1)
    };
    reciprocal(&args[0]) && reciprocal(&args[1])
}

/// `(m.args[0], Mul(*m.args[1:]))` (`as_two_terms`).
fn as_two_terms(m: &Basic) -> PolyResult<(Basic, Basic)> {
    let args: &[Basic] = m.args();
    Ok((args[0].clone(), mul(&args[1..])?))
}

/// The algebraic operations of `expr` without recursion into its
/// non-algebraic parts, and whether it may be a rational function
/// (`_count_ops_alg`).
fn count_ops_alg(expr: &Basic) -> PolyResult<(usize, bool)> {
    let mut ops: usize = 0;
    let mut pending: Vec<Basic> = vec![expr.clone()];
    let mut ratfunc: bool = false;
    while let Some(a) = pending.pop() {
        if let Head::Rational { value, .. } = a.head() {
            if a != Basic::one() {
                // -1/3 = NEG + DIV
                ops += usize::from(*value < crate::numbers::Rat::ZERO) + usize::from(!value.is_int());
            }
        } else if a.is_mul() {
            let mut m: Basic = a.clone();
            if crate::core::printing::could_extract_minus_sign(&m) {
                ops += 1;
                if m.args()[0] == int(-1) {
                    m = as_two_terms(&m)?.1;
                } else {
                    m = neg(&m)?;
                }
            }
            let (n, d) = crate::simplify::radsimp::fraction(&m)?;
            let integer_n: Option<i64> =
                n.as_rational()
                    .filter(|r| r.is_int())
                    .map(|r| if *r < crate::numbers::Rat::ZERO { -1 } else { 1 });
            if let Some(sign) = integer_n {
                ops += 1 + usize::from(sign < 0);
                pending.push(d); // won't be -Mul but could be Add
            } else if d != Basic::one() {
                if !d.as_rational().is_some_and(|r| r.is_int()) {
                    pending.push(d);
                    ratfunc = true;
                }
                ops += 1;
                pending.push(n); // could be -Mul
            } else {
                ops += m.args().len().saturating_sub(1);
                pending.extend(m.args().iter().filter(|e| is_expr(e)).cloned());
            }
        } else if a.is_add() {
            let count: usize = a.args().len();
            let mut negatives: usize = 0;
            for term in a.args() {
                if !is_expr(term) {
                    continue;
                }
                if crate::core::printing::could_extract_minus_sign(term) {
                    negatives += 1;
                    pending.push(neg(term)?);
                } else {
                    pending.push(term.clone());
                }
            }
            ops += count - usize::from(negatives != count); // -x - y = NEG + SUB
        } else if a.is_pow() {
            ops += 1;
            pending.push(a.args()[0].clone());
            if !ratfunc {
                ratfunc =
                    crate::core::expr::is(&a.args()[1], crate::core::assumptions::Predicate::negative) != Some(false);
            }
        }
    }
    Ok((ops, ratfunc))
}

/// `expr` with dummies for its non-algebraic parts
/// (`_nonalgebraic_dummies`).
fn nonalgebraic_dummies(expr: &Basic, dummies: &mut Vec<(Basic, Basic)>) -> R {
    if expr.args().is_empty() {
        return Ok(expr.clone());
    }
    if expr.is_add() || expr.is_mul() || expr.is_pow() {
        let mut args: Option<Vec<Basic>> = None;
        for (i, a) in expr.args().iter().enumerate() {
            if !is_expr(a) {
                continue;
            }
            let c: Basic = nonalgebraic_dummies(a, dummies)?;
            if c.ptr_eq(a) {
                continue;
            }
            let list: &mut Vec<Basic> = args.get_or_insert_with(|| expr.args().to_vec());
            list[i] = c;
        }
        let Some(args) = args else {
            return Ok(expr.clone());
        };
        return crate::core::function::rebuild_evaluated(expr, args);
    }
    if let Some((_, d)) = dummies.iter().find(|(e, _)| e == expr) {
        return Ok(d.clone());
    }
    let d: Basic = crate::core::symbol::Dummy::new("Dummy", &[]).0;
    dummies.push((expr.clone(), d.clone()));
    Ok(d)
}

/// The coefficients of the characteristic polynomial by Berkowitz's
/// recursion (`_berkowitz_vector`).
fn berkowitz_vector(m: &[Vec<Basic>]) -> PolyResult<Vec<Basic>> {
    let n: usize = m.len();
    if n == 0 {
        return Ok(vec![Basic::one()]);
    }
    if n == 1 {
        return Ok(vec![Basic::one(), neg(&m[0][0])?]);
    }
    let a: &Basic = &m[0][0];
    let r: &[Basic] = &m[0][1..];
    let c: Vec<Basic> = m[1..].iter().map(|row| row[0].clone()).collect();
    let sub_matrix: Vec<Vec<Basic>> = m[1..].iter().map(|row| row[1..].to_vec()).collect();
    // the first column of the Toeplitz matrix: 1, -a, -R C, -R A C, ...
    let mut diags: Vec<Vec<Basic>> = vec![c];
    for _ in 0..n - 2 {
        let previous: Vec<Basic> = diags.last().expect("nonempty").clone();
        let next: Vec<Basic> = sub_matrix
            .iter()
            .map(|row| dot(row, &previous))
            .collect::<PolyResult<_>>()?;
        diags.push(next);
    }
    let mut column: Vec<Basic> = vec![Basic::one(), neg(a)?];
    for d in &diags {
        column.push(neg(&dot(r, d)?)?);
    }
    let below: Vec<Basic> = berkowitz_vector(&sub_matrix)?;
    // the Toeplitz matrix (n + 1) x n times the vector of the submatrix
    let mut result: Vec<Basic> = Vec::new();
    for i in 0..=n {
        let mut total: Basic = Basic::zero();
        for j in 0..(i + 1).min(below.len()) {
            total = add(&[total, mul(&[column[i - j].clone(), below[j].clone()])?])?;
        }
        result.push(total);
    }
    Ok(result)
}

fn dot(u: &[Basic], v: &[Basic]) -> R {
    let mut total: Basic = Basic::zero();
    for (a, b) in u.iter().zip(v) {
        total = add(&[total, mul(&[a.clone(), b.clone()])?])?;
    }
    Ok(total)
}

/// The Jacobian determinant of `(y, y', ..., y^(m-1))` with respect to the
/// `m` constants for the family `y = solution` (`solution_jacobian`).
pub fn solution_jacobian(solution: &Basic, constants: &[Basic], x: &Basic) -> R {
    let columns: Vec<Basic> = constants
        .iter()
        .map(|c| diff(solution, c, 1))
        .collect::<PolyResult<_>>()?;
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for i in 0..constants.len() {
        rows.push(
            columns
                .iter()
                .map(|column| diff(column, x, i as u64))
                .collect::<PolyResult<_>>()?,
        );
    }
    determinant(&rows)
}

/// The generic branch of a value with cases (`_generic`).
pub(crate) fn generic(value: &Basic) -> Basic {
    if matches!(value.head(), Head::Piecewise) {
        return value.args().last().expect("a branch").args()[0].clone();
    }
    value.clone()
}

/// The sample values of the variable and of the constants in the
/// numerical checks (`_SAMPLES`).
fn samples() -> [[Basic; 5]; 2] {
    [
        [rat(7, 5), rat(3, 7), rat(5, 11), rat(-2, 3), rat(9, 13)],
        [rat(23, 9), rat(-4, 5), rat(7, 3), rat(3, 8), rat(-5, 7)],
    ]
}

/// The sample values of the variable and of the constants of the
/// numerical check of a solution: six points in general position
/// (distinct primes in the numerators and denominators, both signs for the
/// constants), away from the usual singular points (`_CHECK_SAMPLES`).
fn check_samples() -> [[Basic; 5]; 6] {
    [
        [rat(7, 5), rat(3, 7), rat(5, 11), rat(-2, 3), rat(9, 13)],
        [rat(23, 9), rat(-4, 5), rat(7, 3), rat(3, 8), rat(-5, 7)],
        [rat(31, 17), rat(13, 19), rat(-11, 23), rat(29, 6), rat(-17, 4)],
        [rat(47, 13), rat(-19, 29), rat(37, 31), rat(-41, 43), rat(53, 10)],
        [rat(59, 37), rat(61, 53), rat(-67, 59), rat(71, 47), rat(-73, 61)],
        [rat(83, 19), rat(-89, 71), rat(97, 67), rat(101, 73), rat(103, 79)],
    ]
}

/// The sample values of `x` and of the other `symbols` (`_values`).
fn values(x: &Basic, symbols: &[Basic], sample: &[Basic; 5]) -> PolyResult<Point> {
    let mut point: Point = vec![(x.clone(), sample[0].clone())];
    for (i, c) in symbols.iter().enumerate() {
        let k: usize = sample.len() - 1;
        point.push((c.clone(), add(&[sample[1 + i % k].clone(), int((i / k) as i64)])?));
    }
    Ok(point)
}

/// Whether `e` is zero at the sample points of its symbols
/// (`_zero_at_samples`).
pub fn zero_at_samples(e: &Basic, x: &Basic) -> PolyResult<Option<bool>> {
    let mut tested: usize = 0;
    let mut others: BTreeSet<Basic> = symbols_of(e);
    others.remove(x);
    let others: Vec<Basic> = sorted(others);
    let all = samples();
    for sample in &all {
        let Some(number) = crate::numeric::reliable_value(e, DIGITS, &values(x, &others, sample)?) else {
            continue;
        };
        let (re_part, im_part) = crate::core::evalf::parts(&number);
        let magnitude: f64 = re_part.to_f64().value().hypot(im_part.to_f64().value());
        if !magnitude.is_finite() {
            continue;
        }
        if magnitude > 1e-20 {
            return Ok(Some(false));
        }
        tested += 1;
    }
    Ok(if tested == all.len() { Some(true) } else { None })
}

/// `e` with the Bessel functions `J`, `Y`, `I`, `K` of one argument whose
/// orders differ by integers written with the two of the lowest orders,
/// by the recurrences `F(nu + 1) = 2*nu/z*F(nu) - F(nu - 1)` of `J` and
/// `Y`, `I(nu + 1) = I(nu - 1) - 2*nu/z*I(nu)` and `K(nu + 1) = K(nu - 1)
/// + 2*nu/z*K(nu)` (NIST DLMF 10.6.1 and 10.29.1). The derivatives of
/// these functions are written with the orders `nu - 1` and `nu + 1`, so
/// that an expression which vanishes by Bessel's equation is a rational
/// function of the two which vanishes identically (`contiguous_bessel`).
pub fn contiguous_bessel(e: &Basic) -> R {
    use crate::functions::special::bessel::{besseli, besselj, besselk, bessely};
    type Make = fn(&Basic, &Basic) -> R;
    /// A group of Bessel functions of one argument with orders which
    /// differ by integers: the first order met, the argument, and the
    /// members with their offsets from the first order.
    struct Group {
        first: Basic,
        z: Basic,
        members: Vec<(i64, Basic)>,
    }
    let families: [(Function, Make, i64, i64); 4] = [
        (Function::BesselJ, besselj, 1, -1),
        (Function::BesselY, bessely, 1, -1),
        (Function::BesselI, besseli, -1, 1),
        (Function::BesselK, besselk, 1, 1),
    ];
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (family, function, s1, s2) in families {
        let mut groups: Vec<Group> = Vec::new();
        let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| n.is_function(family)));
        nodes.sort_by_key(|n| n.to_string());
        for node in nodes {
            if node.args().len() != 2 {
                continue;
            }
            let (order, argument) = (&node.args()[0], &node.args()[1]);
            if !is_expr(order) || !is_expr(argument) {
                continue;
            }
            let mut placed: bool = false;
            for group in groups.iter_mut() {
                let difference: Basic = crate::core::function::expand_default(&sub(order, &group.first)?)?;
                if group.z == *argument && difference.is_integer_value() {
                    let offset: i64 = difference
                        .as_rational()
                        .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
                        .ok_or_else(|| PolyError::Value("an offset too large".to_string()))?;
                    group.members.push((offset, node.clone()));
                    placed = true;
                    break;
                }
            }
            if !placed {
                groups.push(Group {
                    first: order.clone(),
                    z: argument.clone(),
                    members: vec![(0, node.clone())],
                });
            }
        }
        for group in &groups {
            let lowest: i64 = group.members.iter().map(|(o, _)| *o).min().expect("a member");
            let highest: i64 = group.members.iter().map(|(o, _)| *o).max().expect("a member");
            if highest - lowest < 2 {
                continue;
            }
            let base: Basic = add(&[group.first.clone(), int(lowest)])?;
            let z: &Basic = &group.z;
            let (f0, f1): (Basic, Basic) = (function(&base, z)?, function(&add(&[base.clone(), int(1)])?, z)?);
            // F(base + k) = p[k]*F(base) + q[k]*F(base + 1)
            let mut p: Vec<Basic> = vec![int(1), int(0)];
            let mut q: Vec<Basic> = vec![int(0), int(1)];
            for k in 1..(highest - lowest) as usize {
                let factor: Basic = mul(&[
                    int(s1 * 2),
                    add(&[base.clone(), int(k as i64)])?,
                    crate::core::power::pow(z, &int(-1))?,
                ])?;
                let next_p: Basic = cancel(&add(&[
                    mul(&[factor.clone(), p[k].clone()])?,
                    mul(&[int(s2), p[k - 1].clone()])?,
                ])?)?;
                let next_q: Basic = cancel(&add(&[
                    mul(&[factor.clone(), q[k].clone()])?,
                    mul(&[int(s2), q[k - 1].clone()])?,
                ])?)?;
                p.push(next_p);
                q.push(next_q);
            }
            for (offset, node) in &group.members {
                let k: usize = (offset - lowest) as usize;
                if k >= 2 {
                    let value: Basic = add(&[mul(&[p[k].clone(), f0.clone()])?, mul(&[q[k].clone(), f1.clone()])?])?;
                    rule.push((node.clone(), value));
                }
            }
        }
    }
    if rule.is_empty() {
        return Ok(e.clone());
    }
    replaced(e, &rule)
}

/// Whether `e` is proved to vanish identically in its symbols, within
/// `seconds` (each step a share of them): with the Bessel functions of
/// contiguous orders written with two of them ([`contiguous_bessel`]), by
/// the normal form modulo the relations of the trigonometric functions,
/// the roots and the exponentials, of the expression and of the expression
/// over one denominator, and by the normal form of a rational function of
/// its kernels (`cancel`), with the products of exponentials joined and as
/// they are; by the structure theorem for the elementary functions (its
/// `True` only); then by `simplify`, of `e` and of `e` with its special
/// functions expanded. `false` proves nothing (`proved_identically_zero`).
pub fn proved_identically_zero(e: &Basic, seconds: f64) -> PolyResult<bool> {
    use crate::simplify::powsimp::{powsimp, Combine};
    if *e == Basic::zero() {
        return Ok(true);
    }
    let reduced: Basic =
        crate::timeout::attempt_within(Some(seconds / 2.0), || contiguous_bessel(e))?.unwrap_or_else(|| e.clone());
    let zero: Basic = Basic::zero();
    let count = |x: &Basic| crate::core::function::count_ops(x);
    // (the share of the seconds each step may take, and the step)
    let steps: Vec<(f64, Box<dyn Fn() -> PolyResult<bool> + '_>)> = vec![
        (
            2.0 / 3.0,
            Box::new(|| Ok(crate::simplify::normalform::normal_form(&reduced)? == zero)),
        ),
        (
            1.0 / 3.0,
            Box::new(|| {
                Ok(
                    crate::simplify::normalform::normal_form(&crate::polys::rationaltools::together(
                        &reduced, false, true,
                    )?)? == zero,
                )
            }),
        ),
        (
            1.0 / 2.0,
            Box::new(|| Ok(cancel(&powsimp(&reduced, true, Combine::Exp, false, &count)?)? == zero)),
        ),
        (1.0 / 3.0, Box::new(|| Ok(cancel(&reduced)? == zero))),
        (
            1.0 / 2.0,
            Box::new(|| Ok(crate::simplify::structure::is_zero(e, &[])? == Some(true))),
        ),
        (1.0 / 2.0, Box::new(|| Ok(simplify(e)? == zero))),
        (
            1.0 / 2.0,
            Box::new(|| Ok(simplify(&crate::functions::expand_func::expand_func(e, true)?)? == zero)),
        ),
    ];
    // (the clock runs in real seconds, the limits in those of the settings)
    let time_scale: f64 = crate::settings::settings().time_scale;
    let scale: f64 = if time_scale > 0.0 { time_scale } else { 1.0 };
    let started: f64 = crate::timeout::clock();
    for (share, step) in &steps {
        let left: f64 = seconds - (crate::timeout::clock() - started) / scale;
        if left <= 0.0 {
            return Ok(false);
        }
        if crate::timeout::attempt_within(Some(left.min(share * seconds)), step)? == Some(true) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `f = solution` satisfies `equation = 0`: its residual proved
/// to vanish identically ([`proved_identically_zero`]), or, where no proof
/// is found, negligible at every sample point of the numerical check
/// ([`vanishes_numerically`]) (`_solves`).
pub fn solves(equation: &Basic, f: &Basic, solution: &Basic) -> PolyResult<bool> {
    let x: Basic = variable(f)?;
    let substituted: Basic = crate::core::subs::subs(equation, f, solution)?;
    if !is_expr(&substituted) {
        return Ok(false);
    }
    let residual: Basic = crate::core::function::doit(&substituted)?;
    if residual.preorder().iter().any(|n| matches!(n.head(), Head::Derivative)) {
        return Ok(false);
    }
    if proved_identically_zero(&residual, PROOF_SECONDS)? {
        return Ok(true);
    }
    vanishes_numerically(&residual, &x)
}

/// The square of the modulus of a reliable value, exactly.
fn squared_modulus(z: &crate::core::evalf::Complex) -> crate::numbers::Rat {
    let (re_part, im_part) = crate::core::evalf::parts(z);
    let (a, b) = (
        crate::assumptions::ivarith::real_to_rat(&re_part),
        crate::assumptions::ivarith::real_to_rat(&im_part),
    );
    &a * &a + &b * &b
}

/// Whether `e` is negligible at every point of the check samples, by the
/// reliable values with `CHECK_DIGITS` digits: against the size of its
/// terms there (a residual which vanishes is lost in their rounding
/// errors, one which does not stands out by many orders of magnitude). No
/// proof. `false` when a point cannot be evaluated: nothing is accepted
/// without all of them (`_vanishes_numerically`).
pub fn vanishes_numerically(e: &Basic, x: &Basic) -> PolyResult<bool> {
    use crate::numbers::{Int, Rat};
    let mut others: BTreeSet<Basic> = symbols_of(e);
    others.remove(x);
    let others: Vec<Basic> = sorted(others);
    // the terms of the expanded sum: the size to compare with is theirs, and never 1 (a residual of
    // terms of size 1e-45 was negligible beside 1); an expression which is one term cancels nothing,
    // and is accepted only for a value which is exactly zero
    let expanded: Basic =
        crate::timeout::attempt_within(Some(PROOF_SECONDS), || crate::core::function::expand_default(e))?
            .unwrap_or_else(|| e.clone());
    if expanded == Basic::zero() {
        return Ok(true);
    }
    let e: Basic = expanded;
    let terms: Vec<Basic> = if e.is_add() { e.args().to_vec() } else { vec![e.clone()] };
    let terms: Vec<Basic> = terms.into_iter().filter(is_expr).collect();
    let negligible: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(10u8).pow(CHECK_DIGITS - 10));
    for sample in &check_samples() {
        let point: Point = values(x, &others, sample)?;
        let Some(number) = crate::numeric::reliable_value(&e, CHECK_DIGITS, &point) else {
            return Ok(false);
        };
        let magnitude: Rat = squared_modulus(&number);
        // (squares compared: the largest size of a term, squared)
        let mut scale: Rat = Rat::ZERO;
        for term in &terms {
            let Some(size) = crate::numeric::reliable_value(term, CHECK_DIGITS, &point) else {
                return Ok(false);
            };
            let size: Rat = squared_modulus(&size);
            if size > scale {
                scale = size;
            }
        }
        if magnitude > scale * &negligible * &negligible {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the family has all its constants (`_is_general`).
fn is_general(solution: &Basic, constants: &[Basic], x: &Basic) -> PolyResult<bool> {
    if constants.is_empty() {
        return Ok(true);
    }
    Ok(zero_at_samples(&solution_jacobian(solution, constants, x)?, x)? == Some(false))
}

/// Whether an equation with a point of its parameters substituted is still
/// defined as a function of `x` (`defined_equation`).
pub fn defined_equation(equation: &Basic, x: &Basic) -> bool {
    for node in equation.preorder() {
        if matches!(node.head(), Head::NaN | Head::ComplexInfinity) {
            return false;
        }
        if node.is_pow()
            && crate::core::expr::is(&node.args()[0], crate::core::assumptions::Predicate::zero) == Some(true)
        {
            return false;
        }
        if node.is_function(Function::DiracDelta) && !node.args()[0].free_symbols().contains(x) {
            return false;
        }
    }
    true
}

/// The branch, among the explicit `branches` of the solution at `point`,
/// nearest to `general` at a point next to it (the parameters moved by
/// `10**-6`), at a sample of `x` and of the constants; the first branch when
/// they cannot be told apart, `None` when there is none. The case of `y' =
/// 2*k*x*y + y**3/x` at `k = 0` is the branch `1/sqrt(...)` of the generic
/// `1/sqrt(...)`, not `-1/sqrt(...)` (`_nearest_branch`).
fn nearest_branch(general: &Basic, point: &Point, branches: &[Basic], x: &Basic) -> PolyResult<Option<Basic>> {
    let Some(first) = branches.first() else {
        return Ok(None);
    };
    if branches.len() == 1 {
        return Ok(Some(first.clone()));
    }
    let near: Point = point
        .iter()
        .map(|(p, v)| Ok((p.clone(), add(&[v.clone(), rat(1, 1_000_000)])?)))
        .collect::<PolyResult<_>>()?;
    let moved: Basic = replaced(general, &near)?;
    let mut others: BTreeSet<Basic> = symbols_of(&moved);
    for branch in branches {
        others.extend(symbols_of(branch));
    }
    others.remove(x);
    let sample: Point = values(x, &sorted(others), &samples()[0])?;
    let Some(reference) = crate::numeric::reliable_value(&moved, DIGITS, &sample) else {
        return Ok(Some(first.clone()));
    };
    let exact = |z: &crate::core::evalf::Complex| {
        let (re_part, im_part) = crate::core::evalf::parts(z);
        (
            crate::assumptions::ivarith::real_to_rat(&re_part),
            crate::assumptions::ivarith::real_to_rat(&im_part),
        )
    };
    let (re_reference, im_reference) = exact(&reference);
    // (the squares of the distances are compared)
    let mut best: Option<(crate::numbers::Rat, &Basic)> = None;
    for branch in branches {
        let Some(value) = crate::numeric::reliable_value(branch, DIGITS, &sample) else {
            continue;
        };
        let (re_part, im_part) = exact(&value);
        let (dx, dy) = (re_part - &re_reference, im_part - &im_reference);
        let gap: crate::numbers::Rat = &dx * &dx + &dy * &dy;
        if !best.as_ref().is_some_and(|(distance, _)| gap >= *distance) {
            best = Some((gap, branch));
        }
    }
    Ok(Some(best.map_or(first, |(_, branch)| branch).clone()))
}

/// For the equation at each point, the branch given to each general solution.
pub type TakenBranches = std::cell::RefCell<HashMap<Basic, Vec<(Basic, Basic)>>>;

/// The errors after which a characteristic polynomial is given up.
fn algebra_failure(error: &PolyError) -> bool {
    matches!(
        error,
        PolyError::Polys(..)
            | PolyError::NotImplemented(_)
            | PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_)
    )
}

/// The discriminant of the characteristic polynomial of a linear `equation =
/// 0` of order two or more with coefficients free of the variable
/// (polynomial in the parameters), `None` for another equation: its zeros
/// are the points where two characteristic roots coincide, those where the
/// Wronskian of the fundamental system `exp(r*x)` vanishes, found without
/// that determinant (of the Cardano roots of `y''' + (a - 1)*y' + y = 0` it
/// took longer than the budget of the candidates, and the double root at `a
/// = 1 - 3*2**(1/3)/2` had no case) (`characteristic_discriminant`).
pub fn characteristic_discriminant(equation: &Basic, f: &Basic) -> PolyResult<Option<Basic>> {
    let x: Basic = variable(f)?;
    let Some((coefficients, _)) = crate::solvers::dsolve::linear_coefficients(equation, f)? else {
        return Ok(None);
    };
    if coefficients.len() < 3 || coefficients.iter().any(|c| symbols_of(c).contains(&x)) {
        return Ok(None);
    }
    let m: Basic = crate::core::symbol::Dummy::new("m", &[]).0;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in coefficients.iter().enumerate() {
        terms.push(mul(&[c.clone(), crate::core::power::pow(&m, &int(i as i64))?])?);
    }
    let (numerator, _) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(&add(&terms)?, false, true)?)?;
    let expand = crate::core::function::expand_default;
    let discriminant = || -> R {
        expand(&crate::polys::polytools::discriminant_expr(
            &expand(&numerator)?,
            std::slice::from_ref(&m),
        )?)
    };
    match discriminant() {
        Ok(found) => Ok(Some(found)),
        Err(error) if algebra_failure(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The fundamental system `x**j*exp(r*x)` of a homogeneous linear `equation
/// = 0` with coefficients free of the variable at a `point` of its
/// parameters which fixes them all, one of its values an algebraic number
/// written with a `CRootOf` or cosines
/// ([`crate::special_values::algebraic_value`]): the characteristic
/// polynomial is factored over the number field of that value (`QQ(alpha)`),
/// each factor of degree one or two giving its roots (a conjugate pair as
/// `exp(u*x)*cos(w*x)`, `exp(u*x)*sin(w*x)`), a factor of multiplicity `k`
/// the powers `x**j` below `k`. `None` when the point is of another form or
/// a factor is of a higher degree (`constant_coefficient_basis_at`).
pub fn constant_coefficient_basis_at(equation: &Basic, f: &Basic, point: &Point) -> PolyResult<Option<Vec<Basic>>> {
    use crate::core::power::pow;
    use crate::functions::elementary::exponential::exp;
    use crate::numbers::Rat;
    use crate::polys::densearith::{dup_mul, dup_pow};
    use crate::polys::densetools::dup_monic;
    use crate::polys::domains::{AlgebraicField, Domain};
    type Element = Vec<Rat>;
    let x: Basic = variable(f)?;
    let algebraic: Vec<&(Basic, Basic)> = point
        .iter()
        .filter(|(_, v)| crate::special_values::algebraic_value(v))
        .collect();
    let [(p, v)] = algebraic.as_slice() else {
        return Ok(None);
    };
    let plain: Vec<(Basic, Basic)> = point.iter().filter(|(s, _)| s != p).cloned().collect();
    let Some((coefficients, inhomogeneity)) =
        crate::solvers::dsolve::linear_coefficients(&replaced(equation, &plain)?, f)?
    else {
        return Ok(None);
    };
    if inhomogeneity != Basic::zero() || coefficients.iter().any(|c| symbols_of(c).iter().any(|s| s != p)) {
        return Ok(None);
    }
    let Some(minimal) = crate::special_values::minimal_coefficients(v)? else {
        return Ok(None);
    };
    let Some(degree) = minimal.iter().map(|(k, _)| *k).max() else {
        return Ok(None);
    };
    let mut dense: Vec<Rat> = Vec::new();
    for k in (0..=degree).rev() {
        match minimal.iter().find(|(d, _)| *d == k) {
            None => dense.push(Rat::ZERO),
            Some((_, c)) => match c.as_rational() {
                Some(q) => dense.push(q.clone()),
                None => return Ok(None),
            },
        }
    }
    let monic: Vec<Rat> = dup_monic(&dense, &crate::polys::domains::QQ)?;
    let factored = || -> PolyResult<Option<(AlgebraicField, Vec<(Vec<Element>, usize)>)>> {
        let k: AlgebraicField = AlgebraicField::new(monic, p.clone())?;
        let mut polynomial: Vec<Element> = Vec::new();
        for c in coefficients.iter().rev() {
            polynomial.push(k.from_expr(&crate::core::function::expand_default(c)?)?);
        }
        let (_, factors) = k.factor_dense(&polynomial)?;
        // (the factorisation checked exactly: the product of the factors is the monic polynomial)
        let mut product: Vec<Element> = vec![k.one()];
        for (g, n) in &factors {
            product = dup_mul(&product, &dup_pow(g, *n, &k), &k);
        }
        if product != dup_monic(&polynomial, &k)? {
            return Ok(None);
        }
        Ok(Some((k, factors)))
    };
    let (k, factors) = match factored() {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(error) if algebra_failure(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    let at: Point = vec![(p.clone(), v.clone())];
    let element = |e: &Element| -> R { crate::special_values::replaced(&k.to_expr(e)?, &at) };
    let mut basis: Vec<Basic> = Vec::new();
    for (g, n) in &factors {
        let functions: Vec<Basic> = if g.len() == 2 {
            vec![exp(&mul(&[neg(&element(&g[1])?)?, x.clone()])?)?]
        } else if g.len() == 3 {
            let half: Basic = mul(&[rat(-1, 2), element(&g[1])?])?;
            let d: Basic = element(&k.sub(&k.mul(&g[1], &g[1]), &k.mul(&k.from_int(4), &g[2])))?;
            let Some((re, im)) =
                crate::numeric::reliable_value(&d, CHECK_DIGITS, &[]).map(|z| crate::core::evalf::parts(&z))
            else {
                return Ok(None);
            };
            let zero = crate::core::evalf::Real::ZERO;
            if im != zero || re == zero {
                return Ok(None);
            }
            let root = |e: &Basic| -> R { mul(&[Basic::half(), pow(e, &Basic::half())?]) };
            if re < zero {
                use crate::functions::elementary::trigonometric::{cos, sin};
                let w: Basic = root(&neg(&d)?)?;
                let (envelope, phase): (Basic, Basic) = (exp(&mul(&[half, x.clone()])?)?, mul(&[w, x.clone()])?);
                vec![mul(&[envelope.clone(), cos(&phase)?])?, mul(&[envelope, sin(&phase)?])?]
            } else {
                let w: Basic = root(&d)?;
                vec![
                    exp(&mul(&[sub(&half, &w)?, x.clone()])?)?,
                    exp(&mul(&[add(&[half, w])?, x.clone()])?)?,
                ]
            }
        } else {
            return Ok(None);
        };
        for j in 0..*n {
            for u in &functions {
                basis.push(mul(&[pow(&x, &int(j as i64))?, u.clone()])?);
            }
        }
    }
    if basis.len() != coefficients.len() - 1 {
        return Ok(None);
    }
    Ok(Some(basis))
}

/// `general`, the general solution of `equation = 0` for `f`, with a case
/// for each isolated value of the parameters at which it is undefined or
/// not general; when `solve_at` finds no single solution at a point,
/// `branches_at` (if given) gives the explicit branches there, and the one
/// nearest to `general` next to the point is taken; `taken` (shared by the
/// branches of one solution) records, for the equation at each point, the
/// branch given to each general solution, so that another general solution
/// takes another branch when there is one left (`general_solution_cases`).
pub fn general_solution_cases(
    general: &Basic,
    equation: &Basic,
    f: &Basic,
    solve_at: SolveAt,
    branches_at: Option<BranchesAt>,
    taken: Option<&TakenBranches>,
) -> R {
    let x: Basic = variable(f)?;
    let mut parameter_set: BTreeSet<Basic> = symbols_of(equation);
    parameter_set.remove(&x);
    let parameters: Vec<Basic> = sorted(parameter_set);
    if parameters.is_empty() {
        return Ok(general.clone());
    }
    let equation_symbols: BTreeSet<Basic> = symbols_of(equation);
    let constants: Vec<Basic> = sorted(symbols_of(general).difference(&equation_symbols).cloned().collect());
    let order: usize = ode_order(equation, f);
    let characteristic: Option<Basic> =
        characteristic_discriminant(equation, f)?.filter(|c| symbols_of(c).iter().any(|s| parameters.contains(s)));
    let defined = |point: &Point| -> bool {
        match crate::special_values::replaced(equation, point) {
            Ok(at) => defined_equation(&at, &x) && ode_order(&at, f) == order,
            Err(_) => false,
        }
    };
    let compute = |point: &Point, _assumptions: &[Basic]| -> PolyResult<Option<Basic>> {
        let at: Basic = crate::special_values::replaced(equation, point)?;
        if characteristic.is_some() && point.iter().any(|(_, v)| crate::special_values::algebraic_value(v)) {
            // (the roots at a point written with a CRootOf, over its number field: the solvers would get the
            // CRootOf in the coefficients; the system is exact, and the numerical check of its residual took
            // longer than the budget)
            let Some(basis) = constant_coefficient_basis_at(equation, f, point)?.filter(|b| b.len() == constants.len())
            else {
                return Ok(None);
            };
            let mut terms: Vec<Basic> = Vec::new();
            for (c, g) in constants.iter().zip(&basis) {
                terms.push(mul(&[c.clone(), g.clone()])?);
            }
            return add(&terms).map(Some);
        }
        let mut value: Option<Basic> = solve_at(&at)?;
        if let (None, Some(branches_at)) = (&value, branches_at) {
            let candidates: Vec<Basic> = branches_at(&at)?;
            let given: Vec<(Basic, Basic)> =
                taken.map_or_else(Vec::new, |t| t.borrow().get(&at).cloned().unwrap_or_default());
            value = given.iter().find(|(g, _)| g == general).map(|(_, v)| v.clone());
            if value.is_none() {
                // (the branches -1/sqrt(v) and 1/sqrt(v) of y' = y**3/x + 2*k*x*y both had the case 1/sqrt(...)
                // at k = 0, at the same distance from them: the branch -1/sqrt(...) was missing there)
                let left: Vec<Basic> = candidates
                    .iter()
                    .filter(|b| !given.iter().any(|(g, v)| g != general && v == *b))
                    .cloned()
                    .collect();
                value = nearest_branch(general, point, if left.is_empty() { &candidates } else { &left }, &x)?;
                if let (Some(value), Some(taken)) = (&value, taken) {
                    let entry: (Basic, Basic) = (general.clone(), value.clone());
                    taken.borrow_mut().entry(at.clone()).or_default().push(entry);
                }
            }
        }
        let Some(value) = value else {
            return Ok(None);
        };
        let generic_value: Basic = generic(&value);
        let at_symbols: BTreeSet<Basic> = symbols_of(&at);
        let found: BTreeSet<Basic> = symbols_of(&generic_value).difference(&at_symbols).cloned().collect();
        let expected: BTreeSet<Basic> = constants.iter().cloned().collect();
        if found != expected {
            // other constants, or fewer: no specialisation of the family
            return Ok(None);
        }
        if !solves(&at, f, &generic_value)? || !is_general(&generic_value, &constants, &x)? {
            return Ok(None);
        }
        Ok(Some(value))
    };
    let degenerate = |branch: &Basic| -> PolyResult<Vec<Basic>> {
        let present: usize = constants.iter().filter(|c| branch.has(c)).count();
        if present != constants.len() || constants.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(characteristic) = &characteristic {
            return Ok(vec![characteristic.clone()]);
        }
        let (numerator, _) = crate::simplify::radsimp::fraction(&cancel(&solution_jacobian(branch, &constants, &x)?)?)?;
        Ok(vec![numerator])
    };
    crate::special_values::with_special_values_and_algebraic_points(
        general,
        &parameters,
        &[],
        &compute,
        Some(&defined),
        false,
        None,
        true,
        Some(&degenerate),
        false,
        &[],
        crate::special_values::MAX_POINTS,
        characteristic.is_some(),
    )
}

/// The independent solutions `basis` of a homogeneous linear `equation =
/// 0`, each with the cases of [`general_solution_cases`] (`basis_cases`).
pub fn basis_cases(basis: &[Basic], equation: &Basic, f: &Basic, solve_at: BasisAt) -> PolyResult<Vec<Basic>> {
    if basis.is_empty() {
        return Ok(Vec::new());
    }
    let constants: Vec<Basic> = (0..basis.len())
        .map(|i| crate::core::symbol::Dummy::new(&format!("C{}", i + 1), &[]).0)
        .collect();
    let combination = |functions: &[Basic]| -> R {
        let mut total: Basic = Basic::zero();
        for (c, g) in constants.iter().zip(functions) {
            total = add(&[total, mul(&[c.clone(), g.clone()])?])?;
        }
        crate::functions::elementary::piecewise::piecewise_fold(&total, None)
    };
    let combined_at = |at: &Basic| -> PolyResult<Option<Basic>> {
        let Some(functions) = solve_at(at)? else {
            return Ok(None);
        };
        if functions.len() != basis.len() {
            return Ok(None);
        }
        Ok(Some(combination(&functions)?))
    };
    let value: Basic = general_solution_cases(&combination(basis)?, equation, f, &combined_at, None, None)?;
    if !matches!(value.head(), Head::Piecewise) {
        return Ok(basis.to_vec());
    }
    let mut result: Vec<Basic> = Vec::new();
    for c in &constants {
        let mut cases: Vec<(Basic, Basic)> = Vec::new();
        for pair in value.args() {
            cases.push((diff(&pair.args()[0], c, 1)?, pair.args()[1].clone()));
        }
        result.push(function_cases(cases)?);
    }
    Ok(result)
}

/// Whether the `residual` of a solution (the solution substituted into its
/// equation, the derivatives done) vanishes: proved to vanish identically
/// ([`proved_identically_zero`]), or, where no proof is found, negligible at
/// every sample point ([`vanishes_numerically`]) (`solves_identically`).
pub fn solves_identically(residual: &Basic, x: &Basic) -> PolyResult<bool> {
    if residual.preorder().iter().any(|n| matches!(n.head(), Head::Derivative)) {
        return Ok(false);
    }
    if proved_identically_zero(residual, PROOF_SECONDS)? {
        return Ok(true);
    }
    vanishes_numerically(residual, x)
}

/// Whether the determinant of the square matrix `rows` (a matrix of
/// solutions, whose determinant is their Wronskian) is not zero at a sample
/// point of `x` and of its other symbols (`nonsingular_at_samples`).
pub fn nonsingular_at_samples(rows: &[Vec<Basic>], x: &Basic) -> PolyResult<bool> {
    Ok(zero_at_samples(&determinant(rows)?, x)? == Some(false))
}

/// The subsets of `0..n` with `r` elements, in lexicographic order
/// (`itertools.combinations`).
pub(crate) fn combinations(n: usize, r: usize) -> Vec<Vec<usize>> {
    let mut found: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..r {
        found = found
            .into_iter()
            .flat_map(|chosen| {
                let start: usize = chosen.last().map_or(0, |last| last + 1);
                (start..n).map(move |i| {
                    let mut longer: Vec<usize> = chosen.clone();
                    longer.push(i);
                    longer
                })
            })
            .collect();
    }
    found
}

/// A maximal minor of the `n x r` matrix `rows` (`n >= r`) which is not zero
/// identically, the rows taken in order; `None` when all are
/// (`_maximal_minor`).
fn maximal_minor(rows: &[Vec<Basic>]) -> PolyResult<Option<Basic>> {
    let Some(first) = rows.first() else {
        return Ok(None);
    };
    for chosen in combinations(rows.len(), first.len()) {
        let of_rows: Vec<Vec<Basic>> = chosen.iter().map(|i| rows[*i].clone()).collect();
        let minor: Basic = cancel(&determinant(&of_rows)?)?;
        if minor != Basic::zero() {
            return Ok(Some(minor));
        }
    }
    Ok(None)
}

/// The general solution of a system of differential equations, the components
/// `solution` in the `constants`, with its cases at the isolated values of
/// the `parameters` where it is undefined or no longer general: the Jacobian
/// matrix of the components with respect to the constants loses its rank
/// there (for a linear system, the fundamental matrix becomes singular:
/// `[[1, exp(a*x)], [-a, 0]]` at `a = 0`). The components at a point are
/// `solve_at` of it (which checks them), at the points where `defined`
/// holds. The result is the list of the branches, the components and their
/// condition, the cases first and the generic solution last (with the
/// condition `true`) (`vector_solution_cases`).
pub fn vector_solution_cases(
    solution: &[Basic],
    constants: &[Basic],
    parameters: &[Basic],
    solve_at: VectorAt,
    defined: &dyn Fn(&Point) -> bool,
) -> PolyResult<Vec<(Vec<Basic>, Basic)>> {
    let unchanged = || vec![(solution.to_vec(), crate::core::logic::true_())];
    if parameters.is_empty() {
        return Ok(unchanged());
    }
    let markers: Vec<Basic> = (0..solution.len())
        .map(|i| crate::core::symbol::Dummy::new(&format!("z{}", i), &[]).0)
        .collect();
    let encoded = |components: &[Basic]| -> R {
        let mut total: Basic = Basic::zero();
        for (z, e) in markers.iter().zip(components) {
            total = add(&[total, mul(&[z.clone(), e.clone()])?])?;
        }
        crate::functions::elementary::piecewise::piecewise_fold(&total, None)
    };
    let degenerate = |branch: &Basic| -> PolyResult<Vec<Basic>> {
        let present: BTreeSet<Basic> = branch.free_symbols();
        if constants.is_empty() || constants.iter().any(|c| !present.contains(c)) {
            return Ok(Vec::new());
        }
        let mut rows: Vec<Vec<Basic>> = Vec::new();
        for z in &markers {
            let component: Basic = diff(branch, z, 1)?;
            rows.push(
                constants
                    .iter()
                    .map(|c| diff(&component, c, 1))
                    .collect::<PolyResult<_>>()?,
            );
        }
        let Some(minor) = maximal_minor(&rows)? else {
            return Ok(Vec::new());
        };
        Ok(vec![crate::simplify::radsimp::fraction(&minor)?.0])
    };
    let compute = |point: &Point, _assumptions: &[Basic]| -> PolyResult<Option<Basic>> {
        match solve_at(point)? {
            Some(found) if found.len() == solution.len() => Ok(Some(encoded(&found)?)),
            _ => Ok(None),
        }
    };
    let start: Basic = encoded(solution)?;
    // (more points than for a scalar value: the zeros of the denominators of the particular solution come
    // before those of the Wronskian; a larger budget too: the problem at a point is a whole system, with the
    // cases of the parameters left, which get half of what is left)
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| SYSTEM_BUDGET_SHARE * t);
    let value: Basic = crate::special_values::with_special_values_up_to(
        &start,
        parameters,
        &[],
        &compute,
        Some(defined),
        false,
        budget,
        true,
        Some(&degenerate),
        false,
        &[],
        MAX_SYSTEM_POINTS,
    )?;
    if value == start || !matches!(value.head(), Head::Piecewise) {
        return Ok(unchanged());
    }
    let mut branches: Vec<(Vec<Basic>, Basic)> = Vec::new();
    for pair in value.args() {
        let components: Vec<Basic> = markers
            .iter()
            .map(|z| diff(&pair.args()[0], z, 1))
            .collect::<PolyResult<_>>()?;
        branches.push((components, pair.args()[1].clone()));
    }
    Ok(branches)
}

/// The `Piecewise` of the cases of one function, the conditions of
/// consecutive cases with the same value joined and simplified
/// (`_function_cases`).
pub(crate) fn function_cases(cases: Vec<(Basic, Basic)>) -> R {
    let mut joined: Vec<(Basic, Basic)> = Vec::new();
    for (e, condition) in cases {
        match joined.last_mut() {
            Some(last) if last.0 == e => {
                let mut combined: Basic = crate::core::logic::or_(&[last.1.clone(), condition]);
                let equations: usize = combined
                    .atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(RelOp::Eq))))
                    .len();
                if combined != crate::core::logic::true_() && equations <= MAX_LOGIC_ATOMS {
                    combined = crate::logic::boolalg::simplify_logic(&combined, None, false, None)?;
                }
                last.1 = combined;
            }
            _ => joined.push((e, condition)),
        }
    }
    crate::functions::elementary::piecewise::piecewise(&joined)
}

/// The expression which is zero: `lhs - rhs` for an `Eq` (`as_zero`).
pub fn as_zero(equation: &Basic) -> R {
    if matches!(equation.head(), Head::Relational(RelOp::Eq)) {
        return sub(&equation.args()[0], &equation.args()[1]);
    }
    if !is_expr(equation) {
        return Err(PolyError::Type(format!("{} is not an equation", equation)));
    }
    Ok(equation.clone())
}

/// The right-hand side of the only solution, when there is one and it is
/// explicit (`explicit_solution`).
pub fn explicit_solution(solutions: &[Basic], f: &Basic) -> Option<Basic> {
    if solutions.len() != 1 {
        return None;
    }
    let solution: &Basic = &solutions[0];
    if matches!(solution.head(), Head::Relational(RelOp::Eq)) && solution.args()[0] == *f && !solution.args()[1].has(f)
    {
        return Some(solution.args()[1].clone());
    }
    None
}

/// The right-hand sides of the solutions, when there are some and every one
/// is explicit, `Eq(f, rhs)` with `rhs` free of `f`; `None` otherwise
/// (`explicit_solutions`).
pub fn explicit_solutions(solutions: &[Basic], f: &Basic) -> Option<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for solution in solutions {
        if !is_explicit(solution, f) {
            return None;
        }
        found.push(solution.args()[1].clone());
    }
    (!found.is_empty()).then_some(found)
}

/// Whether `solution` is `Eq(f, rhs)` with `rhs` free of `f`.
fn is_explicit(solution: &Basic, f: &Basic) -> bool {
    is_equation(solution) && solution.args()[0] == *f && !solution.args()[1].has(f)
}

/// Whether `solution` is an `Eq` of expressions.
fn is_equation(solution: &Basic) -> bool {
    matches!(solution.head(), Head::Relational(RelOp::Eq)) && solution.args().iter().all(is_expr)
}

fn has_derivative(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::Derivative))
}

/// The explicit branches `f = g_i` of a solution: its right-hand side when it
/// is explicit, the inversion of an implicit relation `F = G` by elementary
/// steps (`x + log(x - y - 1) = C1` is `y = x - 1 - exp(C1 - x)`), none when
/// it is not inverted so (`_inverted`).
pub(crate) fn inverted(solution: &Basic, f: &Basic) -> PolyResult<Vec<Basic>> {
    if !is_equation(solution) {
        return Ok(Vec::new());
    }
    if is_explicit(solution, f) {
        return Ok(vec![solution.args()[1].clone()]);
    }
    let relation: Basic = sub(&solution.args()[0], &solution.args()[1])?;
    if !relation.has(f) || has_derivative(&relation) {
        return Ok(Vec::new());
    }
    let u: Basic = crate::core::symbol::Dummy::new("y", &[]).0;
    let value: Basic = replaced(&relation, &[(f.clone(), u.clone())])?;
    if value.has(f) {
        return Ok(Vec::new());
    }
    let branches: Vec<Basic> = crate::timeout::attempt_within(Some(CHECK_SECONDS), || {
        crate::solvers::dsolve::invert(&value, &u, &Basic::zero())
    })?
    .unwrap_or_default();
    Ok(branches.into_iter().filter(|b| !b.has(&u)).collect())
}

/// The explicit solutions `Eq(f, rhs)` of `equation`, each with the cases of
/// [`general_solution_cases`] (the branches `y = +-sqrt(...)` each get
/// theirs), the equation at a point solved by `solve`: its only explicit
/// solution, else the branch of its solutions nearest to the generic one (an
/// implicit relation there is inverted by elementary steps; with several
/// branches or an inverted relation, each candidate must be proved by
/// `check_ode_solution_locally`); an only implicit solution of a first order
/// equation, `Eq(F, G)`, becomes `[Eq(relation with cases, 0)]`
/// ([`implicit_solution_cases`]). `None` when the solutions are neither
/// explicit nor a single implicit one, or nothing changes
/// (`solution_cases`).
pub fn solution_cases(
    solutions: &[Basic],
    equation: &Basic,
    f: &Basic,
    solve: &dyn Fn(&Basic) -> PolyResult<Vec<Basic>>,
) -> PolyResult<Option<Vec<Basic>>> {
    let Some(generals) = explicit_solutions(solutions, f) else {
        let Some(relation) = implicit_relation(solutions, f)? else {
            return Ok(None);
        };
        let cased: Basic = implicit_solution_cases(&relation, &as_zero(equation)?, f, solve)?;
        if cased == relation {
            return Ok(None);
        }
        return Ok(Some(vec![crate::core::relational::rel(
            RelOp::Eq,
            &cased,
            &Basic::zero(),
        )]));
    };
    let found_at: std::cell::RefCell<HashMap<Basic, Vec<Basic>>> = std::cell::RefCell::new(HashMap::new());
    let branches_found: std::cell::RefCell<HashMap<Basic, Vec<Basic>>> = std::cell::RefCell::new(HashMap::new());
    let solutions_at = |at: &Basic| -> PolyResult<Vec<Basic>> {
        if let Some(known) = found_at.borrow().get(at) {
            return Ok(known.clone());
        }
        let found: Vec<Basic> = solve(at)?;
        found_at.borrow_mut().insert(at.clone(), found.clone());
        Ok(found)
    };
    let proved = |at: &Basic, value: &Basic| -> PolyResult<bool> {
        let candidate: Basic = crate::core::relational::rel(RelOp::Eq, f, value);
        Ok(
            crate::solvers::ode::check_ode_solution_locally(at, &candidate, f, Some(PROOF_SECONDS), true)?
                == Some(true),
        )
    };
    let several: bool = generals.len() > 1;
    let solve_at = |at: &Basic| -> PolyResult<Option<Basic>> {
        match explicit_solution(&solutions_at(at)?, f) {
            // the case of each branch y = +-sqrt(...) is proved
            Some(value) if several && !proved(at, &value)? => Ok(None),
            value => Ok(value),
        }
    };
    let branches_at = |at: &Basic| -> PolyResult<Vec<Basic>> {
        // the explicit branches f = g_i of the solution at the point (the separable y' = y**3/x there has
        // y = +-1/sqrt(...)), or those of an implicit relation inverted (y' = x - y has x + log(x - y - 1) =
        // C1 from the first order solvers): the one nearest to the generic solution is the case, each proved
        // to solve the equation
        if let Some(known) = branches_found.borrow().get(at) {
            return Ok(known.clone());
        }
        let mut candidates: Vec<Basic> = Vec::new();
        for solution in solutions_at(at)? {
            for branch in inverted(&solution, f)? {
                if !candidates.contains(&branch) {
                    candidates.push(branch);
                }
            }
        }
        let mut kept: Vec<Basic> = Vec::new();
        for b in candidates {
            if proved(at, &b)? {
                kept.push(b);
            }
        }
        branches_found.borrow_mut().insert(at.clone(), kept.clone());
        Ok(kept)
    };
    let mut results: Vec<Basic> = Vec::new();
    let mut changed: bool = false;
    let taken: TakenBranches = TakenBranches::default();
    for general in &generals {
        let zero: Basic = as_zero(equation)?;
        let value: Basic = general_solution_cases(general, &zero, f, &solve_at, Some(&branches_at), Some(&taken))?;
        changed = changed || value != *general;
        results.push(crate::core::relational::rel(RelOp::Eq, f, &value));
    }
    Ok(changed.then_some(results))
}

/// `F - G` of the only solution, when there is one and it is an implicit
/// relation `Eq(F, G)` (`f` in it, not solved for `f`); `None` otherwise
/// (`implicit_relation`).
pub fn implicit_relation(solutions: &[Basic], f: &Basic) -> PolyResult<Option<Basic>> {
    let [solution] = solutions else {
        return Ok(None);
    };
    if !is_equation(solution) || is_explicit(solution, f) {
        return Ok(None);
    }
    let relation: Basic = sub(&solution.args()[0], &solution.args()[1])?;
    if !relation.has(f) || has_derivative(&relation) {
        return Ok(None);
    }
    Ok(Some(relation))
}

/// The implicit general solution `relation = 0` of the first order `equation
/// = 0` (its constants are the symbols not in the equation) with a case,
/// first, for each isolated value of the parameters of the equation at which
/// the relation is undefined while the equation is defined and of the same
/// order (`log(y)/(2*k + 2) + x - C1` of `y' + (2*k + 2)*y = 0` at `k = -1`):
/// the equation there is solved by `solve`, whose only solution, explicit or
/// implicit, or whose explicit branches, must carry the same constants and
/// are checked (`check_ode_solution_locally` proves them); the case is the relation
/// (`y - C1` for `f = C1`, the product of the `f - g_i` for the branches `f =
/// g_i`). The relation itself when it has no such point, or at another order
/// (`implicit_solution_cases`).
pub fn implicit_solution_cases(
    relation: &Basic,
    equation: &Basic,
    f: &Basic,
    solve: &dyn Fn(&Basic) -> PolyResult<Vec<Basic>>,
) -> R {
    let x: Basic = variable(f)?;
    let in_equation: BTreeSet<Basic> = symbols_of(equation);
    let mut parameter_set: BTreeSet<Basic> = in_equation.clone();
    parameter_set.remove(&x);
    let parameters: Vec<Basic> = sorted(parameter_set);
    let order: usize = ode_order(equation, f);
    if parameters.is_empty() || order != 1 {
        return Ok(relation.clone());
    }
    let constants: BTreeSet<Basic> = symbols_of(relation).difference(&in_equation).cloned().collect();
    let u: Basic = crate::core::symbol::Dummy::new("y", &[]).0;
    let to_dummy: [(Basic, Basic); 1] = [(f.clone(), u.clone())];
    let value: Basic = replaced(relation, &to_dummy)?;
    if value.has(f) {
        return Ok(relation.clone());
    }
    let defined = |point: &Point| -> bool {
        match replaced(equation, point) {
            Ok(at) => defined_equation(&at, &x) && ode_order(&at, f) == order,
            Err(_) => false,
        }
    };
    let at_point = |point: &Point, _assumptions: &[Basic]| -> PolyResult<Option<Basic>> {
        let at: Basic = replaced(equation, point)?;
        let found: Vec<Basic> = solve(&at)?;
        if found.is_empty() {
            return Ok(None);
        }
        let of_equation: BTreeSet<Basic> = symbols_of(&at);
        // one solution, or the explicit branches f = g_i (the relation is the product of the f - g_i:
        // y' = x*y**3 has y = +-1/sqrt(...))
        let mut product: Basic = Basic::one();
        for solution in &found {
            if !is_equation(solution) || (found.len() > 1 && !is_explicit(solution, f)) {
                return Ok(None);
            }
            let local: Basic = sub(&solution.args()[0], &solution.args()[1])?;
            if !local.has(f)
                || has_derivative(&local)
                || local.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise))
            {
                return Ok(None);
            }
            let carried: BTreeSet<Basic> = symbols_of(&local).difference(&of_equation).cloned().collect();
            if carried != constants {
                return Ok(None);
            }
            let timeout: Option<f64> = crate::solvers::ode::default_timeout();
            if crate::solvers::ode::check_ode_solution_locally(&at, solution, f, timeout, true)? != Some(true) {
                return Ok(None);
            }
            product = mul(&[product, local])?;
        }
        Ok(Some(replaced(&product, &to_dummy)?))
    };
    let cased: Basic = crate::special_values::with_special_values(
        &value,
        &parameters,
        &[],
        &at_point,
        Some(&defined),
        false,
        None,
        true,
        None,
        false,
        &[],
    )?;
    replaced(&cased, &[(u, f.clone())])
}
