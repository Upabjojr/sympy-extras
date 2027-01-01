//! Port of `sympy_extras/solvers/transcendental.py`: transcendental
//! equations and inequalities in one real unknown reduced to polynomial
//! problems in a kernel variable (`t = exp(u) > 0`, `w = tan(u/2)`,
//! `l = log(u)`, `y = u**(1/q) >= 0`), solved by the cylindrical algebraic
//! decomposition and pulled back through the inverse images of the
//! kernels.

#![allow(clippy::mutable_key_type, clippy::type_complexity)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is, terms_of};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::numbers::*;
use crate::sets::sets::{empty_set, finite_elements, finite_set, intersection, interval, interval_parts, union};
use crate::solvers::domainrule::{pieces_by_domain_rule, DomainRule};

type R = PolyResult<Basic>;

fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn add2(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), b.clone()])
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn mul2(a: &Basic, b: &Basic) -> R {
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
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn sin(e: &Basic) -> R {
    crate::functions::elementary::trigonometric::sin(e)
}
fn cos(e: &Basic) -> R {
    crate::functions::elementary::trigonometric::cos(e)
}
fn tan(e: &Basic) -> R {
    crate::functions::elementary::trigonometric::tan(e)
}
fn atan(e: &Basic) -> R {
    crate::functions::elementary::inverse::atan(e)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}
fn is_false(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanFalse)
}
fn true_() -> Basic {
    crate::core::logic::boolean(true)
}
fn false_() -> Basic {
    crate::core::logic::boolean(false)
}
fn xreplace(b: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    crate::core::function::xreplace_evaluated(b, rule)
}
fn rule(pairs: &[(Basic, Basic)]) -> HashMap<Basic, Basic> {
    pairs.iter().cloned().collect()
}
fn dummy(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    Dummy::new(name, assumptions).0
}
fn hints() -> crate::core::function::Hints {
    crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    }
}

/// The kernel family: `exp(u)`, `tan(u/2)`, `log(u)`, `u**(1/q)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Exp,
    Trig,
    Log,
    Root,
}

/// A formula in the kernel variable equivalent to a transcendental
/// formula in `x`, with the way back (`Reduction`).
#[derive(Clone, Debug)]
pub struct Reduction {
    pub formula: Basic,
    pub variable: Basic,
    pub argument: Basic,
    pub family: Family,
    pub order: i64,
    pub special: Basic,
}

impl Reduction {
    /// The transcendental expression the variable stands for.
    pub fn kernel(&self) -> R {
        let u: &Basic = &self.argument;
        match self.family {
            Family::Exp => exp(u),
            Family::Trig => tan(&div(u, &int(2))?),
            Family::Log => log(u),
            Family::Root => pow(u, &Basic::rational(Int::ONE, Int::from(self.order))?),
        }
    }
}

fn rel_op(e: &Basic) -> Option<RelOp> {
    match e.head() {
        Head::Relational(op) => Some(*op),
        _ => None,
    }
}

/// `atom.func(lhs, rhs)`: the relation, evaluated (`_relation`).
pub(crate) fn relation(op: RelOp, lhs: &Basic, rhs: &Basic) -> R {
    use crate::core::relational as rl;
    match op {
        RelOp::Lt => rl::lt(lhs, rhs),
        RelOp::Le => rl::le(lhs, rhs),
        RelOp::Gt => rl::gt(lhs, rhs),
        RelOp::Ge => rl::ge(lhs, rhs),
        RelOp::Eq => rl::eq(lhs, rhs),
        RelOp::Ne => rl::ne(lhs, rhs),
    }
}

/// The nonzero coefficients of `e` as a polynomial in `v`, by degree in
/// the order met (`_coefficients`); `None` when it is not one.
pub fn coefficients(e: &Basic, v: &Basic) -> PolyResult<Option<Vec<(i64, Basic)>>> {
    let ex: Basic = expand(e)?;
    let mut gathered: Vec<(i64, Vec<Basic>)> = Vec::new();
    for t in terms_of(&ex) {
        let (c, k) = crate::solvers::solvers::as_coeff_exponent(&t, v)?;
        let kv: Option<i64> = if k.is_integer_value() {
            k.as_rational().and_then(|r| i64::try_from(&numer(r)).ok())
        } else {
            None
        };
        let Some(kv) = kv.filter(|d| *d >= 0) else {
            return Ok(None);
        };
        if c.has(v) {
            return Ok(None);
        }
        match gathered.iter().position(|(d, _)| *d == kv) {
            Some(i) => gathered[i].1.push(c),
            None => gathered.push((kv, vec![c])),
        }
    }
    let mut result: Vec<(i64, Basic)> = Vec::new();
    for (degree, cs) in gathered {
        let coefficient: Basic = add(&cs)?;
        if coefficient != Basic::zero() {
            result.push((degree, coefficient));
        }
    }
    Ok(Some(result))
}

fn coefficient_at(cs: &[(i64, Basic)], k: i64) -> Option<&Basic> {
    cs.iter().find(|(d, _)| *d == k).map(|(_, c)| c)
}

/// `Poly.as_expr` of the coefficients (`_polynomial_expr`).
fn polynomial_expr(cs: &[(i64, Basic)], v: &Basic) -> R {
    let terms: Vec<Basic> = cs
        .iter()
        .map(|(k, c)| mul2(c, &pow(v, &int(*k))?))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

fn operations(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

// -- rewriting with the functional relations

fn argument(a: &Basic) -> Basic {
    a.args()[0].clone()
}

fn is_function(a: &Basic, fs: &[Function]) -> bool {
    matches!(a.head(), Head::Function(f) if fs.contains(f))
}

/// Hyperbolic functions and general powers as exponentials, the other
/// trigonometric functions as sines and cosines, the exponentials of sums
/// expanded (`_rewrite`).
pub(crate) fn rewrite(e: &Basic, x: &Basic) -> R {
    use crate::core::function::replace_where;
    let hyperbolic =
        |a: &Basic| is_function(a, &[Function::Sinh, Function::Cosh, Function::Tanh, Function::Coth]) && a.has(x);
    let as_exp =
        |a: &Basic| crate::core::rewriting::rewrite(a, &[], "exp", &crate::core::rewriting::RewriteHints::default());
    let in_exponentials = |a: &Basic| {
        // the function alone, not the powers in its argument (the bug: the
        // rewritten x**2 of sinh(x**2) = 2 was exp(2*log(x)), defined for
        // x > 0 only, and the negative solution was lost)
        let t: Basic = dummy("t", &[]);
        let alone: Basic = as_exp(&a.rebuild(vec![t.clone()]))?;
        xreplace(&alone, &rule(&[(t, argument(a))]))
    };
    let mut e: Basic = replace_where(e, &hyperbolic, &in_exponentials)?;
    let general_power =
        |a: &Basic| a.is_pow() && a.args()[1].has(x) && !a.args()[0].has(x) && yes(&a.args()[0], Predicate::positive);
    let as_exponential = |a: &Basic| exp(&mul2(&a.args()[1], &log(&a.args()[0])?)?);
    e = replace_where(&e, &general_power, &as_exponential)?;
    e = replace_where(&e, &|a| is_function(a, &[Function::Tan]) && a.has(x), &|a| {
        div(&sin(&argument(a))?, &cos(&argument(a))?)
    })?;
    e = replace_where(&e, &|a| is_function(a, &[Function::Cot]) && a.has(x), &|a| {
        div(&cos(&argument(a))?, &sin(&argument(a))?)
    })?;
    e = replace_where(&e, &|a| is_function(a, &[Function::Sec]) && a.has(x), &|a| {
        div(&Basic::one(), &cos(&argument(a))?)
    })?;
    e = replace_where(&e, &|a| is_function(a, &[Function::Csc]) && a.has(x), &|a| {
        div(&Basic::one(), &sin(&argument(a))?)
    })?;
    crate::core::function::expand_with(
        &e,
        true,
        crate::core::function::Hints {
            power_exp: true,
            ..hints()
        },
    )
}

/// The relations of a formula (`_atoms`).
fn atoms(formula: &Basic) -> Vec<Basic> {
    formula.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Relational(_))))
}

fn is_compound(b: &Basic) -> bool {
    matches!(
        b.head(),
        Head::And | Head::Or | Head::Not | Head::Implies | Head::Equivalent | Head::Xor | Head::Ite
    )
}

/// The formula with every relation mapped (`_map_atoms`).
fn map_atoms(formula: &Basic, f: &mut dyn FnMut(&Basic) -> R) -> R {
    if rel_op(formula).is_some() {
        return f(formula);
    }
    if is_compound(formula) {
        let mut args: Vec<Basic> = Vec::new();
        for a in formula.args() {
            args.push(map_atoms(a, f)?);
        }
        return crate::core::function::rebuild_evaluated(formula, args);
    }
    Ok(formula.clone())
}

/// The maximal transcendental subexpressions containing `x`
/// (`_kernels`).
fn kernels(e: &Basic, x: &Basic) -> Vec<Basic> {
    fn visit(a: &Basic, x: &Basic, found: &mut Vec<Basic>) {
        if !a.has(x) {
            return;
        }
        let rational_power: bool = a.is_pow() && a.args()[1].is_rational_class() && !a.args()[1].is_integer_value();
        if is_function(a, &[Function::Exp, Function::Log, Function::Sin, Function::Cos]) || rational_power {
            if !found.contains(a) {
                found.push(a.clone());
            }
            return;
        }
        for b in a.args() {
            visit(b, x, found);
        }
    }
    let mut found: Vec<Basic> = Vec::new();
    visit(e, x, &mut found);
    found
}

fn lcm(values: &[Int]) -> Int {
    crate::core::intfunc::ilcm(values)
}

fn ratio(a: &Basic, b: &Basic) -> PolyResult<Option<Rat>> {
    let r: Basic = cancel(&div(a, b)?)?;
    Ok(if r.is_rational_class() {
        r.as_rational().cloned()
    } else {
        None
    })
}

/// `u` and the integers `m_i` with `arguments[i] == m_i*u`
/// (`_common_argument`).
fn common_argument(arguments: &[Basic]) -> PolyResult<Option<(Basic, Vec<Int>)>> {
    let first: &Basic = &arguments[0];
    let mut ratios: Vec<Rat> = Vec::new();
    for a in arguments {
        let Some(r) = ratio(a, first)? else { return Ok(None) };
        ratios.push(r);
    }
    let mut dens: Vec<Int> = vec![Int::ONE];
    dens.extend(ratios.iter().map(|r| Int::from(denom(r))));
    let d: Int = lcm(&dens);
    let u: Basic = div(first, &Basic::integer(d.clone()))?;
    let multiples: Vec<Int> = ratios
        .iter()
        .map(|r| numer(r) * d.clone() / Int::from(denom(r)))
        .collect();
    Ok(Some((u, multiples)))
}

fn rel_parts(atom: &Basic) -> (RelOp, Basic, Basic) {
    (
        rel_op(atom).expect("a relation"),
        atom.args()[0].clone(),
        atom.args()[1].clone(),
    )
}

/// The formula as a polynomial formula in a kernel variable, when `x`
/// occurs only inside elementary functions of one family with
/// proportional arguments (`polynomialize`).
pub fn polynomialize(formula: &Basic, x: &Basic) -> PolyResult<Option<Reduction>> {
    if formula
        .preorder()
        .iter()
        .any(|p| matches!(p.head(), Head::Piecewise) && p.has(x))
    {
        // (a pair is the value where its condition holds only: the root of x in Piecewise((sqrt(x), x > -1), (x,
        // True)) < 1, x = _y**2, lost the solutions x <= -1; the cases are solved one by one)
        return Ok(None);
    }
    let rewritten: Basic = map_atoms(formula, &mut |a| {
        let (op, l, r) = rel_parts(a);
        relation(op, &rewrite(&l, x)?, &rewrite(&r, x)?)
    })?;
    let mut ks: Vec<Basic> = Vec::new();
    for atom in atoms(&rewritten) {
        let (_, l, r) = rel_parts(&atom);
        for k in kernels(&sub(&l, &r)?, x) {
            if !ks.contains(&k) {
                ks.push(k);
            }
        }
    }
    if ks.is_empty() {
        return Ok(None);
    }
    let family_of = |k: &Basic| match k.head() {
        Head::Function(Function::Exp) => Family::Exp,
        Head::Function(Function::Log) => Family::Log,
        Head::Function(Function::Sin) | Head::Function(Function::Cos) => Family::Trig,
        _ => Family::Root,
    };
    let family: Family = family_of(&ks[0]);
    if ks.iter().any(|k| family_of(k) != family) {
        return Ok(None);
    }
    if family == Family::Root {
        return polynomialize_roots(&rewritten, &ks, x);
    }
    if family == Family::Log {
        let arguments: Vec<Basic> = ks.iter().map(argument).collect();
        if arguments.iter().any(|a| *a != arguments[0]) {
            return Ok(None);
        }
        let variable: Basic = dummy("l", &[(Predicate::real, true)]);
        let reduced: Basic = xreplace(&rewritten, &ks.iter().map(|k| (k.clone(), variable.clone())).collect())?;
        if reduced.has(x) {
            return Ok(None);
        }
        return Ok(Some(Reduction {
            formula: reduced,
            variable,
            argument: arguments[0].clone(),
            family: Family::Log,
            order: 1,
            special: false_(),
        }));
    }
    let arguments: Vec<Basic> = ks.iter().map(argument).collect();
    let Some((u, multiples)) = common_argument(&arguments)? else {
        if family == Family::Trig {
            // (cos(x/2)*cos(x + pi/4)*cot(x/2) < 2 was a ConditionSet, sympy/sympy#32063 IT15)
            if let Some(shifted) = shifts_expanded(&rewritten, &ks, x)? {
                return polynomialize(&shifted, x);
            }
        }
        if family == Family::Exp {
            // (several bases, 4**x + 6**x = 9**x: left unsolved)
            return divided_by_exponential(&rewritten, &ks, x);
        }
        return Ok(None);
    };
    if family == Family::Exp {
        let t: Basic = dummy("t", &[(Predicate::positive, true)]);
        let mut rep: HashMap<Basic, Basic> = HashMap::new();
        for (k, m) in ks.iter().zip(&multiples) {
            rep.insert(k.clone(), pow(&t, &Basic::integer(m.clone()))?);
        }
        let reduced: Basic = xreplace(&rewritten, &rep)?;
        if reduced.has(x) {
            return Ok(None);
        }
        return clear(&reduced, &t, Family::Exp, &u, 1, &false_());
    }
    // sines and cosines of integer multiples of u, then the half-angle
    // substitution
    let w: Basic = dummy("w", &[(Predicate::real, true)]);
    let c: Basic = dummy("c", &[]);
    let s: Basic = dummy("s", &[]);
    let v: Basic = dummy("v", &[]);
    let mut reduced: Basic = rewritten.clone();
    for (k, m) in ks.iter().zip(&multiples) {
        let multiple: Basic = mul2(&Basic::integer(m.clone()), &v)?;
        let base: Basic = if is_function(k, &[Function::Sin]) {
            sin(&multiple)?
        } else {
            cos(&multiple)?
        };
        let image: Basic =
            crate::core::function::expand_with(&base, true, crate::core::function::Hints { trig: true, ..hints() })?;
        let image: Basic = xreplace(&image, &rule(&[(cos(&v)?, c.clone()), (sin(&v)?, s.clone())]))?;
        reduced = xreplace(&reduced, &rule(&[(k.clone(), image)]))?;
    }
    if reduced.has(x) {
        return Ok(None);
    }
    // (a condition on the parameters at the points missed, -b = c for a*sin(x) + b*cos(x) = c: that formula was
    // left unsolved)
    let mut special: Basic = xreplace(
        &reduced,
        &rule(&[(c.clone(), Basic::negative_one()), (s.clone(), Basic::zero())]),
    )?;
    if !(is_true(&special) || is_false(&special)) {
        if special.preorder().iter().any(|n| {
            matches!(
                n.head(),
                Head::ComplexInfinity | Head::NaN | Head::Infinity | Head::NegativeInfinity
            )
        }) {
            // (undefined at these points: a*cot(x) = b at x = pi)
            special = false_();
        } else if special.has(&c) || special.has(&s) {
            return Ok(None);
        }
    }
    let w2: Basic = pow(&w, &int(2))?;
    let one_plus: Basic = add2(&Basic::one(), &w2)?;
    let cv: Basic = div(&sub(&Basic::one(), &w2)?, &one_plus)?;
    let sv: Basic = div(&mul2(&int(2), &w)?, &one_plus)?;
    reduced = xreplace(&reduced, &rule(&[(c, cv), (s, sv)]))?;
    clear(&reduced, &w, Family::Trig, &u, 1, &special)
}

/// `e` with the logarithms of positive rational numbers written with those of
/// primes (`log(6)` as `log(2) + log(3)`), so that the exponents of `4**x`,
/// `6**x` and `9**x` are combinations of `log(2)` and `log(3)`
/// (`_prime_logarithms`).
fn prime_logarithms(e: &Basic) -> R {
    let bound: Int = Int::from(1_000_000_000_000_i64);
    let rational = |a: &Basic| {
        is_function(a, &[Function::Log])
            && a.args()[0].is_rational_class()
            && a.args()[0].as_rational().is_some_and(|r| {
                *r > Rat::ZERO && *r != Rat::ONE && numer(r).max(denom(r)) < bound
            })
    };
    let split = |a: &Basic| -> R {
        let Some(r) = a.args()[0].as_rational() else {
            return Err(PolyError::Type(format!("expected a rational number, got {}", a.args()[0])));
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (n, sign) in [(numer(r), 1_i64), (denom(r), -1)] {
            if n > Int::ONE {
                for (p, m) in crate::ntheory::factor_::factorint(&n, None) {
                    terms.push(mul2(
                        &Basic::integer(Int::from(sign) * Int::from(m)),
                        &log(&Basic::integer(p))?,
                    )?);
                }
            }
        }
        add(&terms)
    };
    expand(&crate::core::function::replace_where(e, &rational, &split)?)
}

/// The reduction of a formula whose relations are sums of terms with one
/// exponential `exp(u_i)` each, divided by one of them, `exp(u_r)`
/// (positive), when the differences `u_i - u_r` are integer multiples
/// `m_i*u` of one `u`: `4**x + 6**x - 9**x` is `9**x*(t**2 + t - 1)` with
/// `t = exp(x*(log(2) - log(3)))`. `None` when no exponential gives such
/// differences, or a term has no exponential (`_divided_by_exponential`).
fn divided_by_exponential(formula: &Basic, ks: &[Basic], x: &Basic) -> PolyResult<Option<Reduction>> {
    if ks.len() < 2 {
        return Ok(None);
    }
    let arguments: Vec<Basic> = ks
        .iter()
        .map(|k| prime_logarithms(&argument(k)))
        .collect::<PolyResult<_>>()?;
    let e_: Basic = dummy("E", &[(Predicate::positive, true)]);
    let t: Basic = dummy("t", &[(Predicate::positive, true)]);
    let zero: Basic = Basic::zero();
    for reference in &arguments {
        let differences: Vec<Basic> = arguments
            .iter()
            .map(|u| expand(&sub(u, reference)?))
            .collect::<PolyResult<_>>()?;
        let nonzero: Vec<Basic> = differences.iter().filter(|d| **d != zero).cloned().collect();
        if nonzero.is_empty() {
            continue;
        }
        let Some((u, _)) = common_argument(&nonzero)? else {
            continue;
        };
        let mut rep: HashMap<Basic, Basic> = HashMap::new();
        for (k, d) in ks.iter().zip(&differences) {
            let m: Option<Rat> = if *d == zero { Some(Rat::ZERO) } else { ratio(d, &u)? };
            let Some(m) = m.filter(|m| m.is_int()) else { break };
            rep.insert(k.clone(), mul2(&pow(&t, &Basic::from_rational(m))?, &e_)?);
        }
        if rep.len() < ks.len() {
            continue;
        }
        let mut not_polynomial: bool = false;
        let reduced: Basic = map_atoms(formula, &mut |atom| {
            let (op, l, r) = rel_parts(atom);
            let g: Basic = expand(&xreplace(&sub(&l, &r)?, &rep)?)?;
            match coefficients(&g, &e_)? {
                Some(cs) if cs.iter().all(|(d, _)| *d == 1) => relation(
                    op,
                    &coefficient_at(&cs, 1).cloned().unwrap_or_else(Basic::zero),
                    &Basic::zero(),
                ),
                _ => {
                    not_polynomial = true;
                    Ok(atom.clone())
                }
            }
        })?;
        if not_polynomial || reduced.has(x) {
            continue;
        }
        return clear(&reduced, &t, Family::Exp, &u, 1, &false_());
    }
    Ok(None)
}

/// The sines and cosines of `q*x + c`, with `c` a rational multiple of `pi`
/// whose sine and cosine are written in radicals, expanded into those of `q*x`
/// (`cos(x + pi/4)` is `sqrt(2)*(cos(x) - sin(x))/2`), so that their arguments
/// become proportional; `None` when there is no such shift, or another one
/// (`_shifts_expanded`).
fn shifts_expanded(formula: &Basic, ks: &[Basic], x: &Basic) -> PolyResult<Option<Basic>> {
    let mut replacements: HashMap<Basic, Basic> = HashMap::new();
    for k in ks {
        let Some(line) = coefficients(&argument(k), x)? else {
            return Ok(None);
        };
        if line.iter().any(|(d, _)| !matches!(d, 0 | 1)) {
            return Ok(None);
        }
        let Some(slope) = coefficient_at(&line, 1) else {
            return Ok(None);
        };
        // (a zero coefficient is not kept)
        let Some(shift) = coefficient_at(&line, 0) else {
            continue;
        };
        if !cancel(&div(shift, &Basic::pi())?)?.is_rational_class() {
            return Ok(None);
        }
        let (c, s): (Basic, Basic) = (cos(shift)?, sin(shift)?);
        let in_radicals = |e: &Basic| {
            !e.preorder()
                .iter()
                .any(|n| is_function(n, &[Function::Sin, Function::Cos]))
        };
        if !in_radicals(&c) || !in_radicals(&s) {
            return Ok(None);
        }
        let angle: Basic = mul2(slope, x)?;
        let (sin_angle, cos_angle): (Basic, Basic) = (sin(&angle)?, cos(&angle)?);
        let expanded: Basic = if is_function(k, &[Function::Sin]) {
            add2(&mul2(&sin_angle, &c)?, &mul2(&cos_angle, &s)?)?
        } else {
            sub(&mul2(&cos_angle, &c)?, &mul2(&sin_angle, &s)?)?
        };
        replacements.insert(k.clone(), expanded);
    }
    if replacements.is_empty() {
        return Ok(None);
    }
    Ok(Some(xreplace(formula, &replacements)?))
}

fn polynomialize_roots(formula: &Basic, ks: &[Basic], x: &Basic) -> PolyResult<Option<Reduction>> {
    let mut bases: Vec<Basic> = Vec::new();
    let mut orders: Vec<Int> = Vec::new();
    for k in ks {
        if !k.is_pow() || !k.args()[1].is_rational_class() {
            return Ok(None);
        }
        bases.push(k.args()[0].clone());
        orders.push(Int::from(denom(k.args()[1].as_rational().expect("a rational"))));
    }
    if bases.iter().any(|b| *b != bases[0]) {
        return Ok(None);
    }
    let u: Basic = bases[0].clone();
    let mut all: Vec<Int> = vec![Int::ONE];
    all.extend(orders);
    let q: Int = lcm(&all);
    let y: Basic = dummy("y", &[(Predicate::nonnegative, true)]);
    let mut rep: HashMap<Basic, Basic> = HashMap::new();
    for k in ks {
        let e: &Rat = k.args()[1].as_rational().expect("a rational");
        let p_: Int = numer(e) * q.clone() / Int::from(denom(e));
        rep.insert(k.clone(), pow(&y, &Basic::integer(p_))?);
    }
    let mut reduced: Basic = xreplace(formula, &rep)?;
    if reduced.has(x) {
        let Some(linear) = coefficients(&u, x)? else {
            return Ok(None);
        };
        let degrees: Vec<i64> = linear.iter().map(|(d, _)| *d).collect();
        let shape_ok: bool = {
            let mut sorted = degrees.clone();
            sorted.sort();
            sorted == vec![0, 1] || sorted == vec![1]
        };
        if !shape_ok || !linear.iter().all(|(_, c)| c.is_rational_class()) {
            return Ok(None);
        }
        let a: Basic = coefficient_at(&linear, 1).expect("a linear term").clone();
        let b: Basic = coefficient_at(&linear, 0).cloned().unwrap_or_else(Basic::zero);
        reduced = xreplace(
            &reduced,
            &rule(&[(x.clone(), div(&sub(&pow(&y, &Basic::integer(q.clone()))?, &b)?, &a)?)]),
        )?;
        if reduced.has(x) {
            return Ok(None);
        }
    }
    let order: i64 = i64::try_from(&q).unwrap_or(1);
    clear(&reduced, &y, Family::Root, &u, order, &false_())
}

/// The denominators of the atoms cleared: divided out when positive,
/// otherwise by a case distinction on their sign (`_clear`).
fn clear(
    formula: &Basic,
    variable: &Basic,
    family: Family,
    u: &Basic,
    order: i64,
    special: &Basic,
) -> PolyResult<Option<Reduction>> {
    let polynomial = |e: &Basic| -> PolyResult<Option<Basic>> {
        match coefficients(e, variable)? {
            Some(cs) => Ok(Some(polynomial_expr(&cs, variable)?)),
            None => Ok(None),
        }
    };
    let mut not_polynomial: bool = false;
    let cleared: Basic = map_atoms(formula, &mut |atom| {
        let (op, l, r) = rel_parts(atom);
        let e: Basic = cancel(&sub(&l, &r)?)?;
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&e)?;
        let Some(f) = polynomial(&numerator)? else {
            not_polynomial = true;
            return Ok(atom.clone());
        };
        if positive_denominator(&denominator, variable, family)? {
            let cleared_atom: Basic = relation(op, &f, &Basic::zero())?;
            if family == Family::Root
                && denominator.has(variable)
                && crate::core::expr::is(
                    &crate::core::subs::subs(&denominator, variable, &Basic::zero())?,
                    Predicate::positive,
                ) != Some(true)
            {
                // the kernel of a root is nonnegative, not positive: the
                // relation is not defined where the denominator vanishes
                return Ok(crate::core::logic::and_(&[
                    cleared_atom,
                    crate::core::relational::gt(variable, &Basic::zero())?,
                ]));
            }
            return Ok(cleared_atom);
        }
        let Some(g) = polynomial(&denominator)? else {
            not_polynomial = true;
            return Ok(atom.clone());
        };
        use crate::core::logic::{and_, or_};
        use crate::core::relational as rl;
        Ok(match op {
            RelOp::Eq => and_(&[rl::eq(&f, &Basic::zero())?, rl::ne(&g, &Basic::zero())?]),
            RelOp::Ne => and_(&[rl::ne(&f, &Basic::zero())?, rl::ne(&g, &Basic::zero())?]),
            _ => or_(&[
                and_(&[relation(op, &f, &Basic::zero())?, rl::gt(&g, &Basic::zero())?]),
                and_(&[relation(op, &neg(&f)?, &Basic::zero())?, rl::lt(&g, &Basic::zero())?]),
            ]),
        })
    })?;
    if not_polynomial {
        return Ok(None);
    }
    Ok(Some(Reduction {
        formula: cleared,
        variable: variable.clone(),
        argument: u.clone(),
        family,
        order,
        special: special.clone(),
    }))
}

/// Whether the denominator is a positive constant times a power of
/// `1 + w**2` (trig) or of the positive kernel variable (exp, root)
/// (`_positive_denominator`).
fn positive_denominator(d: &Basic, variable: &Basic, family: Family) -> PolyResult<bool> {
    if !d.has(variable) {
        return Ok(yes(d, Predicate::positive));
    }
    let Some(cs) = coefficients(d, variable)? else {
        return Ok(false);
    };
    match family {
        Family::Trig => {
            let mut degree: i64 = cs.iter().map(|(k, _)| *k).max().unwrap_or(0);
            let mut dense: Vec<Basic> = (0..=degree)
                .map(|k| coefficient_at(&cs, k).cloned().unwrap_or_else(Basic::zero))
                .collect();
            while degree > 0 {
                if degree == 1 {
                    return Ok(false);
                }
                let mut quotient: Vec<Basic> = vec![Basic::zero(); (degree - 1) as usize];
                for k in (2..=degree as usize).rev() {
                    quotient[k - 2] = dense[k].clone();
                    dense[k - 2] = expand(&sub(&dense[k - 2], &dense[k])?)?;
                }
                if dense[0] != Basic::zero() || dense[1] != Basic::zero() {
                    return Ok(false);
                }
                dense = quotient;
                degree = dense.len() as i64 - 1;
            }
            Ok(yes(&dense[0], Predicate::positive))
        }
        Family::Exp | Family::Root => {
            let values: Vec<&Basic> = cs.iter().map(|(_, c)| c).collect();
            Ok(values.iter().all(|c| yes(c, Predicate::nonnegative))
                && values.iter().any(|c| yes(c, Predicate::positive)))
        }
        Family::Log => Ok(false),
    }
}

// -- inverse images

/// Solves a formula polynomial in the given variable (`Solver`).
pub type Solver<'a> = &'a dyn Fn(&Basic, &Basic) -> PolyResult<Option<Basic>>;
/// Decides a condition on the parameters (`Decider`).
pub type Decider<'a> = &'a dyn Fn(&Basic) -> PolyResult<Option<bool>>;

/// The solver, the decider and the depth of the recursion (`_Context`).
#[derive(Clone, Copy)]
pub struct Context<'a> {
    pub solver: Option<Solver<'a>>,
    pub decide: Option<Decider<'a>>,
    pub depth: usize,
    pub lambert: bool,
}

impl<'a> Context<'a> {
    fn truth(&self, condition: &Basic) -> PolyResult<Option<bool>> {
        if is_true(condition) {
            return Ok(Some(true));
        }
        if is_false(condition) {
            return Ok(Some(false));
        }
        match self.decide {
            Some(d) => d(condition),
            None => Ok(None),
        }
    }
    fn deeper(&self) -> Context<'a> {
        Context {
            depth: self.depth + 1,
            ..*self
        }
    }
}

/// A set of values with the condition under which they are solutions.
type Conditioned = (Basic, Basic);

fn integer_dummy(name: &str) -> Basic {
    dummy(name, &[(Predicate::integer, true)])
}

fn image(expr: &Basic, k: &Basic) -> R {
    crate::sets::fancysets::image_set(
        &Basic::new(Head::Tuple, vec![k.clone()]),
        expr,
        &[Basic::atom(Head::Integers)],
    )
}

/// `log(8)/log(2)` as `3`, when expanding the logarithms makes the
/// expression smaller (`_simplify`).
fn simplify_logs(e: &Basic) -> R {
    let expanded: Basic = crate::core::function::expand_with(
        e,
        true,
        crate::core::function::Hints {
            log: true,
            force: true,
            ..hints()
        },
    )?;
    let candidate: Basic = cancel(&expanded)?;
    Ok(if operations(&candidate)? < operations(e)? {
        candidate
    } else {
        e.clone()
    })
}

/// `pi + 2*pi*k` for the integers `k`, the points at which `tan(u/2)` has no
/// value.
fn odd_multiples_of_pi(k: &Basic) -> R {
    let pi: Basic = Basic::pi();
    image(&add2(&pi, &mul2(&mul2(&int(2), &pi)?, k)?)?, k)
}

fn set_parts(values: &Basic) -> Vec<Basic> {
    values.args().to_vec()
}

fn kernel_preimage(reduction: &Reduction, values: &Basic, ctx: &Context) -> PolyResult<Option<Vec<Conditioned>>> {
    use crate::core::relational as rl;
    let family: Family = reduction.family;
    if family == Family::Trig {
        let k: Basic = integer_dummy("k");
        let Some(mut result) = trig_preimage(values, ctx)? else {
            return Ok(None);
        };
        if !is_false(&reduction.special) {
            result.push((odd_multiples_of_pi(&k)?, reduction.special.clone()));
        }
        return Ok(Some(result));
    }
    if matches!(values.head(), Head::EmptySet) {
        return Ok(Some(vec![]));
    }
    if matches!(values.head(), Head::Union) {
        let mut parts: Vec<Conditioned> = Vec::new();
        for a in set_parts(values) {
            let Some(part) = kernel_preimage(reduction, &a, ctx)? else {
                return Ok(None);
            };
            parts.extend(part);
        }
        return Ok(Some(parts));
    }
    if matches!(values.head(), Head::Intersection) {
        let mut members: Vec<Option<Vec<Conditioned>>> = Vec::new();
        for a in set_parts(values) {
            if !matches!(a.head(), Head::Reals) {
                members.push(kernel_preimage(reduction, &a, ctx)?);
            }
        }
        return intersected(members);
    }
    if matches!(values.head(), Head::ConditionSet) {
        let inner = kernel_preimage(reduction, &values.args()[2], ctx)?;
        return Ok(under_condition(values, inner));
    }
    let interval_like: bool = matches!(values.head(), Head::Interval | Head::Reals);
    if family == Family::Log {
        if let Some(elements) = finite_elements(values) {
            let mut found: Vec<(Basic, Basic)> = Vec::new();
            for v in &elements {
                found.push((exp(v)?, real_value(v, ctx)?));
            }
            return Ok(Some(conditioned_values(&found)));
        }
        if interval_like {
            let (a, b, lo, ro) = interval_parts(values);
            // (an end sqrt(a) is a real number for some values of the parameter only)
            let real: Vec<Basic> = [&a, &b]
                .into_iter()
                .filter(|end| !yes(end, Predicate::infinite))
                .map(|end| real_value(end, ctx))
                .collect::<PolyResult<_>>()?;
            let real: Basic = crate::core::logic::and_(&real);
            if is_false(&real) {
                return Ok(Some(vec![]));
            }
            return Ok(Some(vec![(interval(&exp(&a)?, &exp(&b)?, lo, ro)?, real)]));
        }
        return Ok(None);
    }
    let lower: Basic = Basic::zero();
    let strict: bool = family == Family::Exp;
    let q: i64 = reduction.order;
    let inverse = |v: &Basic| -> R {
        if strict {
            log(v)
        } else {
            pow(v, &int(q))
        }
    };
    if let Some(elements) = finite_elements(values) {
        let mut conditioned: Vec<Conditioned> = Vec::new();
        for v in elements {
            let condition: Basic = match is(&v, Predicate::real) {
                Some(false) => continue,
                Some(true) => {
                    if strict {
                        rl::gt(&v, &lower)?
                    } else {
                        rl::ge(&v, &lower)?
                    }
                }
                // (an inequality of a number which is not real is an error of the core: the value is real
                // first)
                None => sign_condition(&v, strict, ctx)?,
            };
            let truth: Option<bool> = ctx.truth(&condition)?;
            if truth == Some(false) {
                continue;
            }
            conditioned.push((
                finite_set(&[inverse(&v)?]),
                if truth == Some(true) { true_() } else { condition },
            ));
        }
        return Ok(Some(conditioned));
    }
    if interval_like {
        return Ok(Some(cut_preimage(values, &inverse, strict, ctx)?));
    }
    Ok(None)
}

/// The lower end of the values of the argument under a condition on the
/// parameters.
struct LowerEnd {
    condition: Basic,
    end: Basic,
    open: bool,
}

/// The inverse image of an interval under an increasing function onto the
/// positive numbers (`strict`: the exponential) or onto the nonnegative
/// ones (a root): the interval is cut at 0, by cases on the parameters where
/// the signs of its ends are not decided. `exp(x) > a` is `x > log(a)` for
/// `a > 0` and holds everywhere for `a <= 0`, `sqrt(x) > a` is `x > a**2`
/// for `a >= 0` and `x >= 0` for `a < 0` (these were left unsolved)
/// (`_cut_preimage`).
fn cut_preimage(
    values: &Basic,
    inverse: &dyn Fn(&Basic) -> R,
    strict: bool,
    ctx: &Context,
) -> PolyResult<Vec<Conditioned>> {
    use crate::core::relational as rl;
    let (start, end, values_left_open, right_open) = interval_parts(values);
    let zero: Basic = Basic::zero();
    // the lower end: the one of the values where it is in the range, the end of the range otherwise
    let mut lowers: Vec<LowerEnd> = Vec::new();
    let bottom: Basic = if strict { Basic::negative_oo() } else { zero.clone() };
    let at_bottom = |condition: Basic, open: bool| LowerEnd {
        condition,
        end: bottom.clone(),
        open,
    };
    if start == zero {
        lowers.push(at_bottom(true_(), strict || values_left_open));
    } else if yes(&start, Predicate::infinite) {
        lowers.push(at_bottom(true_(), strict));
    } else {
        let inside: Option<bool> = if yes(&start, Predicate::real) {
            ctx.truth(&rl::gt(&start, &zero)?)?
        } else {
            None
        };
        match inside {
            None => {
                let within: Basic = sign_condition(&start, strict, ctx)?;
                let decided: Option<bool> = ctx.truth(&within)?;
                if decided != Some(false) {
                    lowers.push(LowerEnd {
                        condition: if decided == Some(true) { true_() } else { within },
                        end: inverse(&start)?,
                        open: values_left_open,
                    });
                }
                if decided != Some(true) {
                    lowers.push(at_bottom(complementary_sign(&start, strict, ctx)?, strict));
                }
            }
            Some(true) => lowers.push(LowerEnd {
                condition: true_(),
                end: inverse(&start)?,
                open: values_left_open,
            }),
            Some(false) => lowers.push(at_bottom(true_(), strict)),
        }
    }
    // the upper end: nothing where it is below the range
    let mut reached: Basic = true_();
    let unbounded: bool = yes(&end, Predicate::infinite);
    if !unbounded {
        let strictly: bool = strict || right_open;
        reached = if yes(&end, Predicate::real) {
            if strictly {
                rl::gt(&end, &zero)?
            } else {
                rl::ge(&end, &zero)?
            }
        } else {
            sign_condition(&end, strictly, ctx)?
        };
        match ctx.truth(&reached)? {
            Some(false) => return Ok(Vec::new()),
            Some(true) => reached = true_(),
            None => {}
        }
    }
    let top: Basic = if unbounded { end } else { inverse(&end)? };
    let mut found: Vec<Conditioned> = Vec::new();
    for low in lowers {
        let both: Basic = crate::core::logic::and_(&[low.condition, reached.clone()]);
        if !is_false(&both) {
            found.push((interval(&low.end, &top, low.open, right_open)?, both));
        }
    }
    Ok(found)
}

/// `v <= 0` (`v < 0` when not `strict`), where [`sign_condition`] is `v >
/// 0` (`v >= 0`): the values at which the number `v` is real and that fails
/// (`_complementary_sign`).
fn complementary_sign(v: &Basic, strict: bool, ctx: &Context) -> R {
    let opposite: Basic = sign_condition(&neg(v)?, !strict, ctx)?;
    map_atoms(&opposite, &mut |a| {
        let (op, l, r) = rel_parts(a);
        if is_inequality(op) && r == Basic::zero() && crate::core::printing::could_extract_minus_sign(&l) {
            relation(flipped(op), &neg(&l)?, &r)
        } else {
            Ok(a.clone())
        }
    })
}

/// The condition under which a value of a kernel is a real number:
/// decided by the assumptions or by the context, written in a natural form
/// otherwise (`Eq(im(a), 0)`, `a >= 0` for `sqrt(a)`); the kernels are
/// real functions of a real argument (`_real_value`).
fn real_value(v: &Basic, ctx: &Context) -> R {
    match is(v, Predicate::real) {
        Some(true) => return Ok(true_()),
        Some(false) => return Ok(false_()),
        None => {}
    }
    let membership: Basic = Basic::new(Head::Contains, vec![v.clone(), Basic::atom(Head::Reals)]);
    if let Some(truth) = ctx.truth(&membership)? {
        return Ok(if truth { true_() } else { false_() });
    }
    super::solvers::real_condition(v)
}

/// `v > 0` (`v >= 0`) for a value which is not known to be real: the
/// inequality itself where the symbols of the value are real, or the
/// context says that the value is real or decides the inequality (which
/// does not remain in the result then), and `im(v) = 0` with the
/// inequality on `re(v)` otherwise (the inequality of a number which is
/// not real is an error of the core, not a false statement: `a > 0` could
/// not be substituted at `a = I`) (`_sign_condition`).
fn sign_condition(v: &Basic, strict: bool, ctx: &Context) -> R {
    use crate::core::relational as rl;
    let zero: Basic = Basic::zero();
    let relation: Basic = if strict { rl::gt(v, &zero)? } else { rl::ge(v, &zero)? };
    let membership: Basic = Basic::new(Head::Contains, vec![v.clone(), Basic::atom(Head::Reals)]);
    if v.free_symbols().iter().all(|s| yes(s, Predicate::real)) || ctx.truth(&membership)? == Some(true) {
        return Ok(relation);
    }
    if ctx.decide.is_some() && ctx.truth(&relation)?.is_some() {
        return Ok(relation);
    }
    let r: Basic = super::solvers::part(v, false)?;
    let sign: Basic = if strict { rl::gt(&r, &zero)? } else { rl::ge(&r, &zero)? };
    Ok(crate::core::logic::and_(&[super::solvers::real_condition(v)?, sign]))
}

/// The values which hold unconditionally as one set, the others as one
/// set for each condition; none for a false condition
/// (`_conditioned_values`).
fn conditioned_values(found: &[(Basic, Basic)]) -> Vec<Conditioned> {
    let mut conditions: Vec<Basic> = Vec::new();
    for (_, c) in found {
        if !is_false(c) && !conditions.contains(c) {
            conditions.push(c.clone());
        }
    }
    // (true first, the others in their order)
    conditions.sort_by_key(|c| !is_true(c));
    conditions
        .into_iter()
        .map(|condition| {
            let values: Vec<Basic> = found
                .iter()
                .filter(|(_, c)| *c == condition)
                .map(|(v, _)| v.clone())
                .collect();
            (finite_set(&values), condition)
        })
        .collect()
}

/// The inverse image of values which hold under a condition on the
/// parameters: that of the values, under the condition too; `None` for a
/// condition on the variable (`_under_condition`).
fn under_condition(values: &Basic, inner: Option<Vec<Conditioned>>) -> Option<Vec<Conditioned>> {
    let (sym, condition) = (&values.args()[0], &values.args()[1]);
    let inner = inner?;
    if condition.free_symbols().contains(sym) {
        return None;
    }
    Some(
        inner
            .into_iter()
            .map(|(found, c)| (found, crate::core::logic::and_(&[condition.clone(), c])))
            .collect(),
    )
}

/// Whether `e` is a real number wherever the condition holds, by the signs
/// which its conjuncts give to the subexpressions of `e` (`_real_under`).
fn real_under(e: &Basic, condition: &Basic) -> PolyResult<bool> {
    if yes(e, Predicate::real) {
        return Ok(true);
    }
    let conjuncts: Vec<Basic> = if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    // (Eq(im(a), 0) & (re(a) > 0), the form of a sign for an a which is not known to be real)
    let real: Vec<Basic> = conjuncts
        .iter()
        .filter(|c| {
            matches!(c.head(), Head::Relational(RelOp::Eq))
                && c.args()[1] == Basic::zero()
                && c.args()[0].is_function(Function::Im)
        })
        .map(|c| c.args()[0].args()[0].clone())
        .collect();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for c in &conjuncts {
        let Head::Relational(op) = c.head() else { continue };
        if !matches!(op, RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le) {
            continue;
        }
        let (mut w, op): (Basic, RelOp) = if c.args()[1] == Basic::zero() {
            (c.args()[0].clone(), *op)
        } else if c.args()[0] == Basic::zero() {
            let flipped: RelOp = match op {
                RelOp::Gt => RelOp::Lt,
                RelOp::Ge => RelOp::Le,
                RelOp::Lt => RelOp::Gt,
                _ => RelOp::Ge,
            };
            (c.args()[1].clone(), flipped)
        } else {
            continue;
        };
        if crate::core::assumptions::is_number(&w) {
            continue;
        }
        if w.is_function(Function::Re) {
            if !real.contains(&w.args()[0]) {
                continue;
            }
            w = w.args()[0].clone();
        }
        let predicate: Predicate = match op {
            RelOp::Gt => Predicate::positive,
            RelOp::Ge => Predicate::nonnegative,
            RelOp::Lt => Predicate::negative,
            _ => Predicate::nonpositive,
        };
        rule.insert(w, dummy("w", &[(predicate, true)]));
    }
    for w in real {
        rule.entry(w).or_insert_with(|| dummy("w", &[(Predicate::real, true)]));
    }
    if rule.is_empty() {
        return Ok(false);
    }
    Ok(yes(&xreplace(e, &rule)?, Predicate::real))
}

/// `Intersection({e, ...}, Reals)` as `{e, ...}` where the condition the
/// set holds under makes the elements real (`_without_reals`).
fn without_reals(result: &Basic, condition: &Basic) -> R {
    let reals: Basic = Basic::atom(Head::Reals);
    if matches!(result.head(), Head::Intersection) && result.args().len() == 2 && result.args().contains(&reals) {
        let other: &Basic = result.args().iter().find(|a| **a != reals).unwrap_or(&reals);
        if let Some(elements) = finite_elements(other) {
            let mut all_real: bool = true;
            for e in &elements {
                if !real_under(e, condition)? {
                    all_real = false;
                    break;
                }
            }
            if all_real {
                return Ok(other.clone());
            }
        }
    }
    Ok(result.clone())
}

/// The inverse image of an intersection, the intersection of the inverse
/// images, of members with one conditioned set each (`_intersected`).
fn intersected(members: Vec<Option<Vec<Conditioned>>>) -> PolyResult<Option<Vec<Conditioned>>> {
    if members.is_empty() {
        return Ok(None);
    }
    if members.len() == 1 {
        return Ok(members.into_iter().next().flatten());
    }
    let mut sets: Vec<Basic> = Vec::new();
    let mut conditions: Vec<Basic> = Vec::new();
    for member in members {
        let Some(member) = member else { return Ok(None) };
        if member.is_empty() {
            return Ok(Some(vec![]));
        }
        if member.len() != 1 {
            return Ok(None);
        }
        let (s, c) = member.into_iter().next().expect("one member");
        sets.push(s);
        conditions.push(c);
    }
    let set: Basic = if sets.len() == 1 {
        sets.remove(0)
    } else {
        intersection(&sets)?
    };
    Ok(Some(vec![(set, crate::core::logic::and_(&conditions))]))
}

/// `tan(u/2) = v  <=>  u = 2 atan(v) + 2 pi k` for a real `v`
/// (`_trig_preimage`).
fn trig_preimage(values: &Basic, ctx: &Context) -> PolyResult<Option<Vec<Conditioned>>> {
    if matches!(values.head(), Head::EmptySet) {
        return Ok(Some(vec![]));
    }
    if matches!(values.head(), Head::Union) {
        let mut parts: Vec<Conditioned> = Vec::new();
        for a in set_parts(values) {
            let Some(part) = trig_preimage(&a, ctx)? else {
                return Ok(None);
            };
            parts.extend(part);
        }
        return Ok(Some(parts));
    }
    if matches!(values.head(), Head::Intersection) {
        let mut members: Vec<Option<Vec<Conditioned>>> = Vec::new();
        for a in set_parts(values) {
            if !matches!(a.head(), Head::Reals) {
                members.push(trig_preimage(&a, ctx)?);
            }
        }
        return intersected(members);
    }
    if matches!(values.head(), Head::ConditionSet) {
        let inner = trig_preimage(&values.args()[2], ctx)?;
        return Ok(under_condition(values, inner));
    }
    if matches!(values.head(), Head::Reals) {
        // every value of tan(u/2): every u but the odd multiples of pi (a*sin(x) + b*cos(x) = c at a = b = c = 0)
        let k: Basic = integer_dummy("k");
        return Ok(Some(vec![(
            crate::sets::sets::complement(&crate::sets::sets::reals(), &odd_multiples_of_pi(&k)?)?,
            true_(),
        )]));
    }
    if let Some(elements) = finite_elements(values) {
        let k: Basic = integer_dummy("k");
        let pi: Basic = Basic::pi();
        let preimage = |v: &Basic| -> R {
            let e: Basic = add2(&mul2(&int(2), &atan(v)?)?, &mul2(&mul2(&int(2), &pi)?, &k)?)?;
            image(&e, &k)
        };
        let mut found: Vec<(Basic, Basic)> = Vec::new();
        for v in &elements {
            found.push((v.clone(), real_value(v, ctx)?));
        }
        let mut certain: Vec<Basic> = Vec::new();
        for (v, c) in &found {
            if is_true(c) {
                certain.push(preimage(v)?);
            }
        }
        let mut result: Vec<Conditioned> = Vec::new();
        if !certain.is_empty() {
            result.push((union(&certain)?, true_()));
        }
        for (v, c) in &found {
            if !is_true(c) && !is_false(c) {
                result.push((preimage(v)?, c.clone()));
            }
        }
        return Ok(Some(result));
    }
    Ok(None)
}

/// The slope `p` and the offset `q` of `e = p*v + q`, `None` for another
/// expression or one without `v`.
fn slope_and_offset(e: &Basic, v: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(line) = coefficients(e, v)? else {
        return Ok(None);
    };
    if line.iter().any(|(d, _)| !matches!(d, 0 | 1)) {
        return Ok(None);
    }
    Ok(coefficient_at(&line, 1).map(|p| {
        (
            p.clone(),
            coefficient_at(&line, 0).cloned().unwrap_or_else(Basic::zero),
        )
    }))
}

/// The variable and the expression of an image of the integers by a function
/// of one variable, `None` for another set.
fn image_of_integers(s: &Basic) -> Option<(Basic, Basic)> {
    if !matches!(s.head(), Head::ImageSet) {
        return None;
    }
    let variables: &[Basic] = s.args()[0].args();
    let of_integers: bool = s.args().len() == 3 && matches!(s.args()[2].head(), Head::Integers);
    (variables.len() == 1 && of_integers && crate::core::expr::is_expr(&s.args()[1]))
        .then(|| (variables[0].clone(), s.args()[1].clone()))
}

/// The condition on the parameters under which the real number `d` is one of
/// the values: a finite set, or the images `p*k + q` of the integers `k`;
/// `None` for other sets (`_membership_condition`).
fn membership_condition(d: &Basic, values: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(values.head(), Head::FiniteSet) {
        let equal: Vec<Basic> = values
            .args()
            .iter()
            .map(|v| relation(RelOp::Eq, d, v))
            .collect::<PolyResult<_>>()?;
        return Ok(Some(crate::core::logic::or_(&equal)));
    }
    let Some((k, expr)) = image_of_integers(values) else {
        return Ok(None);
    };
    let Some((p, q)) = slope_and_offset(&expr, &k)? else {
        return Ok(None);
    };
    if !crate::core::assumptions::is_number(&p) || is(&p, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    Ok(Some(crate::sets::sets::contains(
        &integers(),
        &cancel(&div(&sub(d, &q)?, &p)?)?,
    )?))
}

/// The `x` at which `u = s*x + d` takes one of the values (a finite set or
/// the images of the integers), for a real slope `s` with parameters which may
/// vanish: `(v - d)/s` where `s != 0`, and every real `x` where `s = 0` and
/// `d` is one of the values. (The bug: the real solutions of `sin(a*x) = 0`
/// were the images `pi*k/a` alone, without the whole real line at `a = 0`.)
/// `None` for another argument, or a slope which is a number or not real
/// (`_vanishing_slope`).
fn vanishing_slope(u: &Basic, x: &Basic, values: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::relational as rl;
    use crate::sets::conditionset::condition_set;
    let Some((s, d)) = slope_and_offset(u, x)? else {
        return Ok(None);
    };
    if crate::core::assumptions::is_number(&s) || !yes(&s, Predicate::real) || !yes(&d, Predicate::real) {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let nonzero: Option<bool> = ctx.truth(&rl::ne(&s, &zero)?)?;
    if nonzero == Some(true) {
        return Ok(None);
    }
    let generic: Basic = if matches!(values.head(), Head::FiniteSet) {
        let solved: Vec<Basic> = values
            .args()
            .iter()
            .map(|v| simplify_logs(&cancel(&div(&sub(v, &d)?, &s)?)?))
            .collect::<PolyResult<_>>()?;
        finite_set(&solved)
    } else if let Some((k, expr)) = image_of_integers(values) {
        image(&cancel(&div(&sub(&expr, &d)?, &s)?)?, &k)?
    } else {
        return Ok(None);
    };
    let Some(member) = membership_condition(&d, values)? else {
        return Ok(None);
    };
    let mut pieces: Vec<Basic> = Vec::new();
    if nonzero.is_none() {
        pieces.push(condition_set(x, &rl::ne(&s, &zero)?, &generic)?);
    }
    let at_zero: Basic = crate::core::logic::and_(&[rl::eq(&s, &zero)?, member]);
    if ctx.truth(&at_zero)? != Some(false) && !is_false(&at_zero) {
        pieces.push(condition_set(x, &at_zero, &crate::sets::sets::reals())?);
    }
    Ok(Some(union(&pieces)?))
}

/// The set of `x` with `u(x)` in the set of values (`_argument_preimage`).
fn argument_preimage(u: &Basic, x: &Basic, values: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::relational as rl;
    if u == x {
        if let Some(elements) = finite_elements(values) {
            let simplified: Vec<Basic> = elements.iter().map(simplify_logs).collect::<PolyResult<_>>()?;
            return Ok(Some(finite_set(&simplified)));
        }
        return Ok(Some(values.clone()));
    }
    if matches!(values.head(), Head::EmptySet) {
        return Ok(Some(empty_set()));
    }
    if matches!(values.head(), Head::FiniteSet | Head::ImageSet) {
        if let Some(sloped) = vanishing_slope(u, x, values, ctx)? {
            return Ok(Some(sloped));
        }
    }
    if matches!(values.head(), Head::Union | Head::Intersection) {
        let mut members: Vec<Basic> = Vec::new();
        for a in set_parts(values) {
            let Some(m) = argument_preimage(u, x, &a, ctx)? else {
                return Ok(None);
            };
            members.push(m);
        }
        return Ok(Some(if matches!(values.head(), Head::Union) {
            union(&members)?
        } else {
            intersection(&members)?
        }));
    }
    if let Some(elements) = finite_elements(values) {
        let mut pieces: Vec<Basic> = Vec::new();
        for v in elements {
            let relation_: Basic = rl::eq(u, &v)?;
            // (sin(x) = log(2) for exp(sin(x)) = 2 by asin, not by the arctangent of half the angle)
            let mut piece: Option<Basic> =
                if is_function(u, &[Function::Sin, Function::Cos, Function::Tan, Function::Cot]) {
                    inverse_function(&relation_, x, ctx)?
                } else {
                    None
                };
            if piece.is_none() {
                piece = solve_real(&relation_, x, ctx)?;
            }
            let Some(mut piece) = piece else {
                return Ok(None);
            };
            if let Some(es) = finite_elements(&piece) {
                let simplified: Vec<Basic> = es.iter().map(simplify_logs).collect::<PolyResult<_>>()?;
                piece = finite_set(&simplified);
            }
            pieces.push(piece);
        }
        return Ok(Some(if pieces.is_empty() {
            empty_set()
        } else {
            union(&pieces)?
        }));
    }
    if matches!(values.head(), Head::Interval | Head::Reals) {
        let (start, end, lo, ro) = interval_parts(values);
        let mut conditions: Vec<Basic> = Vec::new();
        if !matches!(start.head(), Head::NegativeInfinity) {
            conditions.push(if lo { rl::gt(u, &start)? } else { rl::ge(u, &start)? });
        }
        if !matches!(end.head(), Head::Infinity) {
            conditions.push(if ro { rl::lt(u, &end)? } else { rl::le(u, &end)? });
        }
        if conditions.is_empty() {
            return where_real(u, x, ctx);
        }
        return solve_real(&crate::core::logic::and_(&conditions), x, ctx);
    }
    if matches!(values.head(), Head::ImageSet) {
        let (variables, image_expr, base_sets) = (
            values.args()[0].args().to_vec(),
            values.args()[1].clone(),
            values.args()[2..].to_vec(),
        );
        if variables.len() != 1 || base_sets.len() != 1 || !matches!(base_sets[0].head(), Head::Integers) {
            return Ok(None);
        }
        let k: Basic = variables[0].clone();
        let Some(inner) = solve_real(&rl::eq(u, &image_expr)?, x, ctx)? else {
            return Ok(None);
        };
        return parametric_union(&inner, &k);
    }
    Ok(None)
}

/// The real `x` at which the argument of a kernel is a real number (`[0,
/// oo)` for `sqrt(x)`: `exp(sqrt(x)) > -1` was the whole real line)
/// (`_where_real`).
fn where_real(u: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::relational as rl;
    let mut real: HashMap<Basic, Basic> = HashMap::new();
    if !yes(x, Predicate::real) {
        real.insert(x.clone(), dummy(&symbol_name(x), &[(Predicate::real, true)]));
    }
    if yes(&xreplace(u, &real)?, Predicate::real) {
        return Ok(Some(crate::sets::sets::reals()));
    }
    let zero: Basic = Basic::zero();
    let relations: [Basic; 2] = [rl::ge(u, &zero)?, rl::lt(u, &zero)?];
    let mut parts: Vec<Option<Basic>> = Vec::new();
    for relation in &relations {
        parts.push(solve_real(relation, x, ctx)?);
    }
    let Some(found) = parts.into_iter().collect::<Option<Vec<Basic>>>() else {
        return Ok(None);
    };
    Ok(Some(union(&found)?))
}

/// A condition on `k` for `e` to be real: `b >= 0` for a real nonzero number
/// times the square root of `b` (`-sqrt(2)*sqrt(k)*sqrt(pi)`: its condition was
/// written `-oo < -sqrt(2)*sqrt(k)*sqrt(pi) < oo`, which is no condition on a
/// number which is not real) (`_real_condition`).
fn real_condition(e: &Basic, k: &Basic) -> R {
    let (mut base, mut power) = crate::core::expr::as_base_exp(e)?;
    if crate::core::printing::could_extract_minus_sign(e) {
        (base, power) = crate::core::expr::as_base_exp(&neg(e)?)?;
    }
    if power.as_rational().is_some_and(|r| denom(r) == Int::from(2u8)) && !base.has(&Basic::imaginary_unit()) {
        return crate::core::relational::ge(&base, &Basic::zero());
    }
    let (factor, dependent) = crate::core::expr::as_independent(e, k, false)?;
    if crate::core::assumptions::is_number(&factor)
        && yes(&factor, Predicate::real)
        && is(&factor, Predicate::zero) == Some(false)
        && dependent != *e
    {
        return real_condition(&dependent, k);
    }
    crate::sets::sets::contains(&crate::sets::sets::reals(), e)
}

/// The least and the greatest integer (`None` for no bound).
type IntegerBounds = (Option<Int>, Option<Int>);

/// The least and the greatest integer `k` at which a conjunction of
/// inequalities linear in `k` with real numbers for coefficients holds; `None`
/// for another condition (`_integer_bounds`).
fn integer_bounds(condition: &Basic, k: &Basic) -> PolyResult<Option<IntegerBounds>> {
    use crate::core::assumptions::is_number;
    let mut low: Option<Int> = None;
    let mut high: Option<Int> = None;
    for c in conjuncts_of(condition) {
        let Some(op) = rel_op(&c).filter(|op| is_inequality(*op)) else {
            return Ok(None);
        };
        let free = c.free_symbols();
        if free.len() != 1 || !free.contains(k) {
            return Ok(None);
        }
        let Some((p, q)) = slope_and_offset(&sub(&c.args()[0], &c.args()[1])?, k)? else {
            return Ok(None);
        };
        if !(is_number(&p) && is_number(&q) && yes(&p, Predicate::real) && yes(&q, Predicate::real))
            || is(&p, Predicate::zero) != Some(false)
        {
            return Ok(None);
        }
        let op: RelOp = if yes(&p, Predicate::positive) { op } else { flipped(op) };
        let bound: Basic = div(&neg(&q)?, &p)?;
        let rounded: Basic = if matches!(op, RelOp::Gt | RelOp::Le) {
            crate::functions::elementary::integers::floor(&bound)?
        } else {
            crate::functions::elementary::integers::ceiling(&bound)?
        };
        let Some(value) = integer_value(&rounded) else {
            return Ok(None);
        };
        match op {
            RelOp::Gt | RelOp::Ge => {
                let value: Int = if op == RelOp::Gt { value + Int::ONE } else { value };
                low = Some(low.map_or(value.clone(), |known| known.max(value)));
            }
            _ => {
                let value: Int = if op == RelOp::Lt { value - Int::ONE } else { value };
                high = Some(high.map_or(value.clone(), |known| known.min(value)));
            }
        }
    }
    Ok(Some((low, high)))
}

/// The value of an `Integer`, `None` for another node.
fn integer_value(e: &Basic) -> Option<Int> {
    if !e.is_integer_value() {
        return None;
    }
    e.as_rational().map(numer)
}

/// The images of the integers `k` at which the condition holds: a half-line of
/// them as the natural numbers (`log(2*pi*k)` for `k >= 1` over `Naturals`,
/// shifted otherwise), a bounded range as a finite set, `ConditionSet(k,
/// condition, Integers)` for another condition (`_integer_images`).
fn integer_images(expr: &Basic, k: &Basic, condition: &Basic) -> R {
    let over = |e: &Basic, base: Basic| {
        crate::sets::fancysets::image_set(&Basic::new(Head::Tuple, vec![k.clone()]), e, &[base])
    };
    let at = |value: Basic| xreplace(expr, &rule(&[(k.clone(), value)]));
    if is_true(condition) {
        return over(expr, integers());
    }
    if is_false(condition) {
        return Ok(empty_set());
    }
    let under = || over(expr, crate::sets::conditionset::condition_set(k, condition, &integers())?);
    let Some((low, high)) = integer_bounds(condition, k)? else {
        return under();
    };
    match (low, high) {
        (Some(low), Some(high)) => {
            if high < low {
                return Ok(empty_set());
            }
            if &high - &low <= Int::from(32u8) {
                let mut members: Vec<Basic> = Vec::new();
                let mut i: Int = low;
                while i <= high {
                    members.push(at(Basic::integer(i.clone()))?);
                    i += Int::ONE;
                }
                return Ok(finite_set(&members));
            }
            under()
        }
        (Some(low), None) => {
            if low == Int::ZERO {
                return over(expr, Basic::atom(Head::Naturals0));
            }
            if low == Int::ONE {
                return over(expr, Basic::atom(Head::Naturals));
            }
            over(&at(add2(k, &Basic::integer(low))?)?, Basic::atom(Head::Naturals0))
        }
        (None, Some(high)) => over(&at(sub(&Basic::integer(high), k)?)?, Basic::atom(Head::Naturals0)),
        (None, None) => over(expr, integers()),
    }
}

/// The union over the integers `k` of a set depending on `k`
/// (`_parametric_union`).
fn parametric_union(solutions: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
    if let Some(elements) = finite_elements(solutions) {
        let images: Vec<Basic> = elements.iter().map(|e| image(e, k)).collect::<PolyResult<_>>()?;
        return Ok(Some(union(&images)?));
    }
    if matches!(solutions.head(), Head::EmptySet) {
        return Ok(Some(solutions.clone()));
    }
    if matches!(solutions.head(), Head::Union) {
        let mut members: Vec<Basic> = Vec::new();
        for a in set_parts(solutions) {
            let Some(m) = parametric_union(&a, k)? else {
                return Ok(None);
            };
            members.push(m);
        }
        return Ok(Some(union(&members)?));
    }
    if matches!(solutions.head(), Head::ConditionSet)
        && solutions.args()[1].free_symbols().iter().all(|s| s == k)
        && matches!(solutions.args()[2].head(), Head::FiniteSet)
    {
        // (the values for some integers only: exp(x) = 2*pi*k for k > 0, for sin(exp(x)) = 0, which was
        // left unsolved)
        let images: Vec<Basic> = solutions.args()[2]
            .args()
            .iter()
            .map(|e| integer_images(e, k, &solutions.args()[1]))
            .collect::<PolyResult<_>>()?;
        return Ok(Some(union(&images)?));
    }
    let reals: Basic = crate::sets::sets::reals();
    if matches!(solutions.head(), Head::Intersection)
        && solutions.args().len() == 2
        && solutions.args().contains(&reals)
    {
        let other: Basic = solutions
            .args()
            .iter()
            .find(|a| **a != reals)
            .expect("the other set")
            .clone();
        if let Some(elements) = finite_elements(&other) {
            let mut images: Vec<Basic> = Vec::new();
            for e in elements {
                images.push(integer_images(&e, k, &real_condition(&e, k)?)?);
            }
            return Ok(Some(union(&images)?));
        }
    }
    Ok(None)
}

/// Polynomial in `x` with rational coefficients (`_polynomial`).
fn polynomial(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    for atom in atoms(formula) {
        let (_, l, r) = rel_parts(&atom);
        match coefficients(&sub(&l, &r)?, x)? {
            Some(cs) if cs.iter().all(|(_, c)| yes(c, Predicate::rational)) => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// The real solutions of a relation linear in `x` with a real leading
/// coefficient of known sign (`_linear_solution`).
pub fn linear_solution(rel: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (op, l, r) = rel_parts(rel);
    let e: Basic = sub(&l, &r)?;
    let Some(cs) = coefficients(&e, x)? else {
        return Ok(None);
    };
    if cs.iter().any(|(d, _)| *d != 0 && *d != 1) || coefficient_at(&cs, 1).is_none() {
        return Ok(None);
    }
    let a: Basic = coefficient_at(&cs, 1).expect("linear").clone();
    let b: Basic = crate::core::subs::subs(&e, x, &Basic::zero())?;
    if !(crate::core::assumptions::is_number(&a) && yes(&a, Predicate::real) && yes(&b, Predicate::real)) {
        return Ok(None);
    }
    let op: RelOp = if yes(&a, Predicate::positive) {
        op
    } else if yes(&a, Predicate::negative) {
        match op {
            RelOp::Lt => RelOp::Gt,
            RelOp::Le => RelOp::Ge,
            RelOp::Gt => RelOp::Lt,
            RelOp::Ge => RelOp::Le,
            other => other,
        }
    } else {
        return Ok(None);
    };
    let root: Basic = div(&neg(&b)?, &a)?;
    let (oo, moo) = (Basic::oo(), Basic::negative_oo());
    Ok(Some(match op {
        RelOp::Eq => finite_set(&[root]),
        RelOp::Ne => union(&[interval(&moo, &root, true, true)?, interval(&root, &oo, true, true)?])?,
        RelOp::Gt | RelOp::Ge => interval(&root, &oo, op == RelOp::Gt, true)?,
        _ => interval(&moo, &root, true, op == RelOp::Lt)?,
    }))
}

/// `q` with `d = q**2` for a polynomial `d` in its symbols with rational
/// coefficients which is a square of one (`r - 1` for `r**2 - 2*r + 1`);
/// `None` otherwise (`_polynomial_square_root`).
fn polynomial_square_root(d: &Basic) -> PolyResult<Option<Basic>> {
    let symbols: Vec<Basic> = sorted_by_name(&d.free_symbols());
    if symbols.is_empty() || !is_polynomial_in_all(d, &symbols) {
        return Ok(None);
    }
    let (constant, factors) = match crate::polys::polytools::factor_list(d, &[]) {
        Ok(found) => found,
        // (BasePolynomialError, NotImplementedError, TypeError, ValueError: no square root)
        Err(PolyError::Polys(..) | PolyError::Type(_) | PolyError::Value(_)) => return Ok(None),
        Err(PolyError::NotImplemented(m)) if !m.starts_with("not ported") => return Ok(None),
        Err(error) => return Err(error),
    };
    if constant.as_rational().is_none() || !yes(&constant, Predicate::positive) {
        return Ok(None);
    }
    let root: Basic = pow(&constant, &Basic::rational(Int::ONE, Int::from(2))?)?;
    if root.as_rational().is_none() {
        return Ok(None);
    }
    let mut found: Basic = root;
    for (base, multiplicity) in &factors {
        let Some(k) = multiplicity
            .as_rational()
            .filter(|m| m.is_int())
            .and_then(|m| i64::try_from(&numer(m)).ok())
        else {
            return Ok(None);
        };
        if k % 2 != 0 {
            return Ok(None);
        }
        found = mul2(&found, &pow(base, &int(k / 2))?)?;
    }
    Ok(Some(expand(&found)?))
}

/// The symbols sorted by their names.
fn sorted_by_name(symbols: &std::collections::BTreeSet<Basic>) -> Vec<Basic> {
    let mut sorted: Vec<Basic> = symbols.iter().cloned().collect();
    sorted.sort_by_key(symbol_name);
    sorted
}

/// `e.is_polynomial(*symbols)`.
fn is_polynomial_in_all(e: &Basic, symbols: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, symbols, crate::core::expr::PolynomialKind::Polynomial) == Some(true)
}

/// The inequality with its sides turned (`_FLIPPED`).
fn flipped(op: RelOp) -> RelOp {
    match op {
        RelOp::Lt => RelOp::Gt,
        RelOp::Le => RelOp::Ge,
        RelOp::Gt => RelOp::Lt,
        RelOp::Ge => RelOp::Le,
        other => other,
    }
}

/// Whether the relation is one of `<`, `<=`, `>`, `>=`.
fn is_inequality(op: RelOp) -> bool {
    matches!(op, RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge)
}

/// A condition on the parameters with the set of the real `x` under it.
type Piece = (Basic, Basic);

/// The roots of a quadratic under a condition on the parameters, in their
/// order.
struct TwoRoots {
    condition: Basic,
    low: Basic,
    high: Basic,
}

/// The real solutions of an inequality which is quadratic in `x` with
/// real parameters in the other coefficients and a number of known sign
/// for the leading one, by cases on the sign of the discriminant: for
/// `x**2 + b*x + c` and `d = b**2/4 - c`, the polynomial is negative
/// between the roots `-b/2 - sqrt(d)` and `-b/2 + sqrt(d)` where `d > 0`
/// and nowhere otherwise, and it vanishes at the roots where `d >= 0`.
/// Where `d` is the square of a polynomial `q` in the parameters the roots
/// are `-b/2 - q` and `-b/2 + q`, in this order for `q > 0` and in the
/// other for `q < 0`. `None` for another formula. (These inequalities were
/// left unsolved: `x**2 - 1 < r` was `ConditionSet(x, r > x**2 - 1,
/// Reals)`.) (`_quadratic_inequality`)
fn quadratic_inequality(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let Some(op) = rel_op(formula).filter(|op| is_inequality(*op)) else {
        return Ok(None);
    };
    let (_, l, r) = rel_parts(formula);
    let Some(cs) = coefficients(&sub(&l, &r)?, x)? else {
        return Ok(None);
    };
    if cs.iter().any(|(d, _)| !(0..=2).contains(d)) || coefficient_at(&cs, 2).is_none() {
        return Ok(None);
    }
    let lead: Basic = coefficient_at(&cs, 2).expect("a quadratic").clone();
    if !lead.free_symbols().is_empty() || !yes(&lead, Predicate::real) {
        return Ok(None);
    }
    let op: RelOp = if yes(&lead, Predicate::negative) {
        flipped(op)
    } else if yes(&lead, Predicate::positive) {
        op
    } else {
        return Ok(None);
    };
    let zero: Basic = Basic::zero();
    let b: Basic = expand(&div(coefficient_at(&cs, 1).unwrap_or(&zero), &lead)?)?;
    let c: Basic = expand(&div(coefficient_at(&cs, 0).unwrap_or(&zero), &lead)?)?;
    if (b.free_symbols().is_empty() && c.free_symbols().is_empty())
        || !yes(&b, Predicate::real)
        || !yes(&c, Predicate::real)
    {
        return Ok(None);
    }
    let middle: Basic = expand(&neg(&div(&b, &int(2))?)?)?;
    let quarter: Basic = expand(&sub(&div(&pow(&b, &int(2))?, &int(4))?, &c)?)?;
    let statement = |op_: RelOp, e: &Basic| -> R { tidy(&parameter_statement(&relation(op_, e, &Basic::zero())?)?) };
    // the conditions under which there are two roots, with the roots in their order; one root; none
    let two: Vec<TwoRoots>;
    let mut double: Basic = false_();
    let mut none: Basic = false_();
    let q: Option<Basic> = polynomial_square_root(&quarter)?;
    let half: Basic = Basic::rational(Int::ONE, Int::from(2))?;
    if quarter.free_symbols().is_empty() {
        if !yes(&quarter, Predicate::positive) {
            // (no real root, or a double one, for every value of the parameters: left to the others)
            return Ok(None);
        }
        let root: Basic = pow(&quarter, &half)?;
        two = vec![TwoRoots {
            condition: true_(),
            low: expand(&sub(&middle, &root)?)?,
            high: expand(&add2(&middle, &root)?)?,
        }];
    } else if let Some(q) = &q {
        two = vec![
            TwoRoots {
                condition: statement(RelOp::Gt, q)?,
                low: expand(&sub(&middle, q)?)?,
                high: expand(&add2(&middle, q)?)?,
            },
            TwoRoots {
                condition: statement(RelOp::Lt, q)?,
                low: expand(&add2(&middle, q)?)?,
                high: expand(&sub(&middle, q)?)?,
            },
        ];
        double = statement(RelOp::Eq, q)?;
    } else {
        let root: Basic = pow(&quarter, &half)?;
        two = vec![TwoRoots {
            condition: statement(RelOp::Gt, &quarter)?,
            low: sub(&middle, &root)?,
            high: add2(&middle, &root)?,
        }];
        double = statement(RelOp::Eq, &quarter)?;
        none = statement(RelOp::Lt, &quarter)?;
    }
    let (below, above) = (Basic::negative_oo(), Basic::oo());
    let built = || -> PolyResult<Vec<Piece>> {
        let mut pieces: Vec<Piece> = Vec::new();
        for roots in &two {
            let (low, high) = (&roots.low, &roots.high);
            let members: Basic = match op {
                RelOp::Lt => interval(low, high, true, true)?,
                RelOp::Le => interval(low, high, false, false)?,
                RelOp::Gt => union(&[interval(&below, low, true, true)?, interval(high, &above, true, true)?])?,
                _ => union(&[
                    interval(&below, low, true, false)?,
                    interval(high, &above, false, true)?,
                ])?,
            };
            pieces.push((roots.condition.clone(), members));
        }
        match op {
            RelOp::Le => pieces.push((double.clone(), finite_set(std::slice::from_ref(&middle)))),
            RelOp::Gt => {
                pieces.push((
                    double.clone(),
                    union(&[
                        interval(&below, &middle, true, true)?,
                        interval(&middle, &above, true, true)?,
                    ])?,
                ));
                pieces.push((none.clone(), crate::sets::sets::reals()));
            }
            RelOp::Ge => {
                let condition: Basic = if q.is_some() || quarter.free_symbols().is_empty() {
                    tidy(&crate::core::logic::or_(&[double.clone(), none.clone()]))?
                } else {
                    statement(RelOp::Le, &quarter)?
                };
                pieces.push((condition, crate::sets::sets::reals()));
            }
            _ => {}
        }
        Ok(pieces)
    };
    let pieces: Vec<Piece> = match built() {
        Ok(pieces) => pieces,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut found: Vec<Basic> = Vec::new();
    for (whole, members) in pieces {
        // (a condition which is a union of intervals of the parameter, r**2/4 - 1 > 0, one by one)
        for condition in alternatives(&whole) {
            let truth: Option<bool> = ctx.truth(&condition)?;
            if truth == Some(false) || matches!(members.head(), Head::EmptySet) {
                continue;
            }
            found.push(if truth == Some(true) {
                members.clone()
            } else {
                crate::sets::conditionset::condition_set(x, &condition, &members)?
            });
        }
    }
    Ok(Some(if found.is_empty() { empty_set() } else { union(&found)? }))
}

/// The real `x` with `x op bound` (`_half_line`).
fn half_line(op: RelOp, bound: &Basic) -> R {
    if matches!(op, RelOp::Gt | RelOp::Ge) {
        return interval(bound, &Basic::oo(), op == RelOp::Gt, true);
    }
    interval(&Basic::negative_oo(), bound, true, op == RelOp::Lt)
}

/// The conditions of which a condition on the parameters is the
/// disjunction: each is a condition of its own in the answers (`r > 2` and
/// `r < -2` for `(r > 2) | (r < -2)`) (`alternatives`).
pub fn alternatives(condition: &Basic) -> Vec<Basic> {
    if matches!(condition.head(), Head::Or) {
        return condition.args().to_vec();
    }
    vec![condition.clone()]
}

/// `r >= 2` for `2 <= r` (`_parameter_on_the_left`).
fn parameter_on_the_left(condition: &Basic) -> R {
    map_atoms(condition, &mut |a| {
        let (op, l, r) = rel_parts(a);
        if crate::core::assumptions::is_number(&l) && !crate::core::assumptions::is_number(&r) {
            relation(flipped(op), &r, &l)
        } else {
            Ok(a.clone())
        }
    })
}

thread_local! {
    /// The solved conditions, kept (the `lru_cache` of `_solved_condition`).
    static SOLVED_CONDITIONS: std::cell::RefCell<HashMap<(Basic, Basic), Basic>> =
        std::cell::RefCell::new(HashMap::new());
}

/// The most solved conditions kept (`maxsize` of the `lru_cache`).
const SOLVED_CONDITIONS_KEPT: usize = 2048;

/// The solution set in the real parameter of a condition made of
/// polynomial relations with rational coefficients in it, in radicals
/// (kept: the same conditions are met again and again, in the cases of one
/// inequality and from one inequality to the next) (`_solved_condition`).
fn solved_condition(condition: &Basic, parameter: &Basic) -> R {
    let key: (Basic, Basic) = (condition.clone(), parameter.clone());
    if let Some(found) = SOLVED_CONDITIONS.with(|kept| kept.borrow().get(&key).cloned()) {
        return Ok(found);
    }
    let solved: Basic = cad_solution(condition, parameter)?;
    SOLVED_CONDITIONS.with(|kept| {
        let mut kept = kept.borrow_mut();
        if kept.len() >= SOLVED_CONDITIONS_KEPT {
            kept.clear();
        }
        kept.insert(key, solved.clone());
    });
    Ok(solved)
}

/// Whether a condition on the parameters is decided by solving it, and
/// then whether it holds ([`truth_alone`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TruthAlone {
    pub solved: bool,
    pub truth: Option<bool>,
}

/// Whether a condition on the parameters is decided by solving it
/// (polynomial relations with rational coefficients in one parameter, a
/// real symbol without another flag, and bounds of it by real algebraic
/// numbers: [`tidy`]), and then whether it holds: `True` or `False` for
/// every value of the parameter, `None` when it holds at some values and
/// fails at others. No assumption on the parameter is read: for the
/// conditions which the assumptions say nothing about, which were asked of
/// them at 0.1 s each (`truth_alone`).
pub fn truth_alone(condition: &Basic) -> PolyResult<TruthAlone> {
    let undecided = TruthAlone {
        solved: false,
        truth: None,
    };
    if is_true(condition) {
        return Ok(TruthAlone {
            solved: true,
            truth: Some(true),
        });
    }
    if is_false(condition) {
        return Ok(TruthAlone {
            solved: true,
            truth: Some(false),
        });
    }
    let symbols = condition.free_symbols();
    if symbols.len() != 1 || !relations_only(condition) {
        return Ok(undecided);
    }
    let parameter: Basic = symbols.into_iter().next().expect("one symbol");
    if !yes(&parameter, Predicate::real) || has_other_flags(&parameter) {
        return Ok(undecided);
    }
    // (with the bounds which are not rational numbers, the ends of the conditions tidied before)
    let tidied: Tidied = tidy_rewritten(condition)?;
    if is_true(&tidied.condition) {
        return Ok(TruthAlone {
            solved: true,
            truth: Some(true),
        });
    }
    if is_false(&tidied.condition) {
        return Ok(TruthAlone {
            solved: true,
            truth: Some(false),
        });
    }
    if !tidied.rewritten {
        return Ok(undecided);
    }
    Ok(TruthAlone {
        solved: true,
        truth: None,
    })
}

/// Whether a symbol was given flags other than `real` and `commutative`
/// (`set(parameter.given_assumptions) - {'real', 'commutative'}`).
fn has_other_flags(symbol: &Basic) -> bool {
    match symbol.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d
            .given
            .iter()
            .any(|(p, _)| !matches!(p, Predicate::real | Predicate::commutative)),
        _ => false,
    }
}

/// A condition on the parameters as conditions which exclude each other
/// and whose disjunction it is: for polynomial relations with rational
/// coefficients in one real parameter, the relations of the intervals and
/// the equations of the points of its solution set (`[r < -2, r > 2]` for
/// `r**2 - 4 > 0`, `[]` for a contradiction); the condition itself
/// otherwise (`_condition_parts`).
fn condition_parts(condition: &Basic) -> PolyResult<Vec<Basic>> {
    if is_true(condition) {
        return Ok(vec![true_()]);
    }
    if is_false(condition) {
        return Ok(Vec::new());
    }
    let symbols = condition.free_symbols();
    if symbols.len() != 1 || !relations_only(condition) {
        return Ok(vec![condition.clone()]);
    }
    let parameter: Basic = symbols.into_iter().next().expect("one symbol");
    if !yes(&parameter, Predicate::real) || !polynomial(condition, &parameter)? {
        return Ok(vec![condition.clone()]);
    }
    let solved: Basic = solved_condition(condition, &parameter)?;
    let members: Vec<Basic> = if matches!(solved.head(), Head::Union) {
        solved.args().to_vec()
    } else {
        vec![solved]
    };
    let mut parts: Vec<Basic> = Vec::new();
    for member in &members {
        match member.head() {
            Head::EmptySet => {}
            Head::Reals => parts.push(true_()),
            Head::FiniteSet => {
                for e in member.args() {
                    parts.push(crate::core::relational::eq(&parameter, e)?);
                }
            }
            Head::Interval => parts.push(parameter_on_the_left(&crate::sets::sets::as_relational(
                member, &parameter,
            )?)?),
            _ => return Ok(vec![condition.clone()]),
        }
    }
    Ok(parts)
}

/// The parts ([`condition_parts`]) of the condition `e op 0` on the
/// parameters (`_sign_parts`).
fn sign_parts(op: RelOp, e: &Basic) -> PolyResult<Vec<Basic>> {
    condition_parts(&parameter_statement(&relation(op, e, &Basic::zero())?)?)
}

/// The parts of a conjunction of two conditions on the parameters
/// (`_both`).
fn both(first: &Basic, second: &Basic) -> PolyResult<Vec<Basic>> {
    if is_true(first) {
        return condition_parts(second);
    }
    if is_true(second) {
        return condition_parts(first);
    }
    condition_parts(&crate::core::logic::and_(&[first.clone(), second.clone()]))
}

/// The parameter and its real values at which an expression vanishes
/// ([`real_zeros`]).
struct RealZeros {
    parameter: Basic,
    zeros: Vec<Basic>,
}

/// The parameter and its real values at which `e` vanishes, for a
/// polynomial with rational coefficients in one real parameter whose real
/// roots are written in radicals; `None` for another expression
/// (`_real_zeros`).
fn real_zeros(e: &Basic) -> PolyResult<Option<RealZeros>> {
    let symbols = e.free_symbols();
    if symbols.len() != 1 {
        return Ok(None);
    }
    let parameter: Basic = symbols.into_iter().next().expect("one symbol");
    let equation: Basic = crate::core::relational::eq(e, &Basic::zero())?;
    if !yes(&parameter, Predicate::real) || rel_op(&equation).is_none() || !polynomial(&equation, &parameter)? {
        return Ok(None);
    }
    let solved: Basic = cad_solution(&equation, &parameter)?;
    if matches!(solved.head(), Head::EmptySet) {
        return Ok(Some(RealZeros {
            parameter,
            zeros: Vec::new(),
        }));
    }
    if !matches!(solved.head(), Head::FiniteSet) {
        return Ok(None);
    }
    let zeros: Vec<Basic> = solved.args().to_vec();
    if zeros
        .iter()
        .any(|v| !v.free_symbols().is_empty() || !yes(v, Predicate::real) || !yes(v, Predicate::algebraic))
    {
        return Ok(None);
    }
    Ok(Some(RealZeros { parameter, zeros }))
}

/// A case in which an expression vanishes, with other expressions there.
struct ZeroCase {
    condition: Basic,
    there: Vec<Basic>,
}

/// The cases in which `e` vanishes with the other expressions there: at
/// each real zero `v` of `e` in its one parameter `p` the condition
/// `Eq(p, v)` and the others at `p = v` ([`real_zeros`]); the condition
/// `Eq(e, 0)` and the others as they are otherwise. `None` when a value
/// there is not a real number (`_at_zeros`).
fn at_zeros(e: &Basic, others: &[Basic]) -> PolyResult<Option<Vec<ZeroCase>>> {
    let Some(found) = real_zeros(e)? else {
        let vanishing: Basic = parameter_statement(&relation(RelOp::Eq, e, &Basic::zero())?)?;
        return Ok(Some(if is_false(&vanishing) {
            Vec::new()
        } else {
            vec![ZeroCase {
                condition: vanishing,
                there: others.to_vec(),
            }]
        }));
    };
    let mut cases: Vec<ZeroCase> = Vec::new();
    for value in &found.zeros {
        let mut there: Vec<Basic> = Vec::new();
        for o in others {
            match crate::core::subs::subs(o, &found.parameter, value) {
                Ok(at_value) => there.push(at_value),
                Err(error) if type_or_value_error(&error) => return Ok(None),
                Err(error) => return Err(error),
            }
        }
        if there.iter().any(|o| !yes(o, Predicate::real)) {
            return Ok(None);
        }
        cases.push(ZeroCase {
            condition: crate::core::relational::eq(&found.parameter, value)?,
            there,
        });
    }
    Ok(Some(cases))
}

/// The real `x` with `b*x + c op 0` as sets under conditions on the
/// parameters which exclude each other, each joined with the condition
/// `under`: the half-line from `-c/b` on the side which the sign of `b`
/// tells, and where `b = 0` the real line under `c op 0`
/// (`_linear_pieces`).
fn linear_pieces(b: &Basic, c: &Basic, op: RelOp, under: &Basic) -> PolyResult<Option<Vec<Piece>>> {
    let mut pieces: Vec<Piece> = Vec::new();
    if *b != Basic::zero() {
        let bound: Basic = cancel(&neg(&div(c, b)?)?)?;
        for positive in sign_parts(RelOp::Gt, b)? {
            for where_ in both(under, &positive)? {
                pieces.push((where_, half_line(op, &bound)?));
            }
        }
        for negative in sign_parts(RelOp::Lt, b)? {
            for where_ in both(under, &negative)? {
                pieces.push((where_, half_line(flipped(op), &bound)?));
            }
        }
    }
    let Some(at_zero) = at_zeros(b, std::slice::from_ref(c))? else {
        return Ok(None);
    };
    for case in at_zero {
        for where_ in both(under, &case.condition)? {
            for holds in sign_parts(op, &case.there[0])? {
                for both_ in both(&where_, &holds)? {
                    pieces.push((both_, crate::sets::sets::reals()));
                }
            }
        }
    }
    Ok(Some(pieces))
}

/// The real `x` with `a*x**2 + b*x + c op 0` as sets under conditions on
/// the parameters which exclude each other, by cases on the signs of `a`
/// and of the discriminant `d = b**2 - 4*a*c`: where `a > 0` the
/// polynomial is negative between the roots `(-b - sqrt(d))/(2*a)` and
/// `(-b + sqrt(d))/(2*a)` for `d > 0` and nowhere otherwise, and vanishes
/// at `-b/(2*a)` for `d = 0`; where `a < 0` the roots are in the other
/// order and the polynomial is positive between them; where `a = 0` the
/// inequality is linear ([`linear_pieces`]). A discriminant which is the
/// square of a polynomial `q` gives the roots `(-b - q)/(2*a)` and `(-b +
/// q)/(2*a)`, ordered by the signs of `q` and `a` (`_quadratic_pieces`).
fn quadratic_pieces(a: &Basic, b: &Basic, c: &Basic, op: RelOp) -> PolyResult<Option<Vec<Piece>>> {
    let (two, half) = (int(2), Basic::rational(Int::ONE, Int::from(2))?);
    let d: Basic = expand(&sub(&pow(b, &two)?, &mul2(&mul2(&int(4), a)?, c)?)?)?;
    let mut all = a.free_symbols();
    all.extend(b.free_symbols());
    all.extend(c.free_symbols());
    let parameters: Vec<Basic> = sorted_by_name(&all);
    let q: Option<Basic> = polynomial_square_root(&d)?;
    // the conditions under which there are two roots, with the nonnegative root of the discriminant
    let mut roots: Vec<(Basic, Basic)> = Vec::new();
    let double: Vec<Basic>;
    let none: Vec<Basic>;
    if let Some(q) = &q {
        for where_ in sign_parts(RelOp::Gt, q)? {
            roots.push((where_, q.clone()));
        }
        for where_ in sign_parts(RelOp::Lt, q)? {
            roots.push((where_, neg(q)?));
        }
        double = sign_parts(RelOp::Eq, q)?;
        none = Vec::new();
    } else {
        for where_ in sign_parts(RelOp::Gt, &d)? {
            roots.push((where_, pow(&d, &half)?));
        }
        double = sign_parts(RelOp::Eq, &d)?;
        none = sign_parts(RelOp::Lt, &d)?;
    }
    let (below, above) = (Basic::negative_oo(), Basic::oo());
    let twice_a: Basic = mul2(&two, a)?;
    let middle: Basic = cancel(&div(&neg(b)?, &twice_a)?)?;
    let mut pieces: Vec<Piece> = Vec::new();
    for positive in [true, false] {
        // (a*x**2 + b*x + c op 0 is x**2 + (b/a)*x + c/a op 0 with the inequality turned for a < 0)
        let turned: RelOp = if positive { op } else { flipped(op) };
        for lead in sign_parts(if positive { RelOp::Gt } else { RelOp::Lt }, a)? {
            for (where_, root) in &roots {
                let (mut low, mut high) = if positive {
                    (
                        div(&sub(&neg(b)?, root)?, &twice_a)?,
                        div(&add2(&neg(b)?, root)?, &twice_a)?,
                    )
                } else {
                    (
                        div(&add2(&neg(b)?, root)?, &twice_a)?,
                        div(&sub(&neg(b)?, root)?, &twice_a)?,
                    )
                };
                if is_polynomial_in_all(root, &parameters) {
                    low = cancel(&low)?;
                    high = cancel(&high)?;
                }
                let members: Basic = match turned {
                    RelOp::Lt => interval(&low, &high, true, true)?,
                    RelOp::Le => interval(&low, &high, false, false)?,
                    RelOp::Gt => union(&[
                        interval(&below, &low, true, true)?,
                        interval(&high, &above, true, true)?,
                    ])?,
                    _ => union(&[
                        interval(&below, &low, true, false)?,
                        interval(&high, &above, false, true)?,
                    ])?,
                };
                for both_ in both(&lead, where_)? {
                    pieces.push((both_, members.clone()));
                }
            }
            for where_ in &double {
                let members: Basic = match turned {
                    RelOp::Le => finite_set(std::slice::from_ref(&middle)),
                    RelOp::Gt => union(&[
                        interval(&below, &middle, true, true)?,
                        interval(&middle, &above, true, true)?,
                    ])?,
                    RelOp::Ge => crate::sets::sets::reals(),
                    _ => continue,
                };
                for both_ in both(&lead, where_)? {
                    pieces.push((both_, members.clone()));
                }
            }
            if matches!(turned, RelOp::Gt | RelOp::Ge) {
                for where_ in &none {
                    for both_ in both(&lead, where_)? {
                        pieces.push((both_, crate::sets::sets::reals()));
                    }
                }
            }
        }
    }
    let Some(at_zero) = at_zeros(a, &[b.clone(), c.clone()])? else {
        return Ok(None);
    };
    for case in at_zero {
        let Some(linear) = linear_pieces(&case.there[0], &case.there[1], op, &case.condition)? else {
            return Ok(None);
        };
        pieces.extend(linear);
    }
    Ok(Some(pieces))
}

/// Sets under conditions on the parameters which exclude each other, those
/// under `Eq(parameter, value)` written at that value, and the conditions
/// of equal sets joined where their disjunction is one interval of the
/// parameter (the real line under `r <= 0` for the real line under `r < 0`
/// and under `Eq(r, 0)`) (`_merged_pieces`).
fn merged_pieces(pieces: Vec<Piece>) -> PolyResult<Vec<Piece>> {
    let mut written: Vec<Piece> = Vec::new();
    for (condition, members) in pieces {
        let mut members: Basic = members;
        if let Some((parameter, value)) = parameter_value(&condition) {
            match crate::core::subs::subs(&members, &parameter, &value) {
                Ok(substituted) => members = substituted,
                Err(error) if type_or_value_error(&error) => {}
                Err(error) => return Err(error),
            }
        }
        // (the intervals of a union one by one: one of them may be the same under several conditions)
        let parts: Vec<Basic> = if matches!(members.head(), Head::Union) {
            members.args().to_vec()
        } else {
            vec![members]
        };
        for part in parts {
            if !matches!(part.head(), Head::EmptySet) {
                written.push((condition.clone(), part));
            }
        }
    }
    let mut merged: Vec<Piece> = Vec::new();
    while !written.is_empty() {
        let (mut condition, members) = written.remove(0);
        let mut changed: bool = true;
        while changed {
            changed = false;
            for index in 0..written.len() {
                if written[index].1 != members {
                    continue;
                }
                let joined: Vec<Basic> =
                    condition_parts(&crate::core::logic::or_(&[condition.clone(), written[index].0.clone()]))?;
                if joined.len() == 1 && !matches!(joined[0].head(), Head::Or) {
                    condition = joined[0].clone();
                    written.remove(index);
                    changed = true;
                    break;
                }
            }
        }
        merged.push((condition, members));
    }
    Ok(merged)
}

/// The real solutions of an inequality which is linear or quadratic in
/// `x` with a leading coefficient which depends on the parameters, the
/// coefficients polynomials in real parameters: by cases on the sign of
/// the leading coefficient (where it vanishes the inequality of the lower
/// degree is solved, at each value of the parameter when it is one
/// parameter) and of the discriminant, each boundary a case of its own
/// ([`quadratic_pieces`], [`linear_pieces`]); so is one with a number for
/// leading coefficient and parameters in the others which
/// [`quadratic_inequality`] leaves. `None` for another formula. (These
/// were left unsolved: `r*x < 1` was `ConditionSet(x, r*x < 1, Reals)`,
/// and so were `r*x**2 - 1 < 0` and `(r - 1)*x**2 + r*x + 1 > 0`.)
/// (`_parametric_inequality`)
fn parametric_inequality(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let Some(op) = rel_op(formula).filter(|op| is_inequality(*op)) else {
        return Ok(None);
    };
    let (_, l, r) = rel_parts(formula);
    let Some(cs) = coefficients(&sub(&l, &r)?, x)? else {
        return Ok(None);
    };
    if cs.iter().any(|(d, _)| !(0..=2).contains(d)) || !cs.iter().any(|(d, _)| *d == 1 || *d == 2) {
        return Ok(None);
    }
    let degree: i64 = cs.iter().map(|(d, _)| *d).max().expect("a coefficient");
    let zero: Basic = Basic::zero();
    let a: Basic = coefficient_at(&cs, 2).unwrap_or(&zero).clone();
    let b: Basic = coefficient_at(&cs, 1).unwrap_or(&zero).clone();
    let c: Basic = coefficient_at(&cs, 0).unwrap_or(&zero).clone();
    let mut all = a.free_symbols();
    all.extend(b.free_symbols());
    all.extend(c.free_symbols());
    let parameters: Vec<Basic> = sorted_by_name(&all);
    // (a leading coefficient which is a number too, where the inequality is not solved before: x > r**2
    // beside a statement on the unknown, (x + r)**2 > 0, of which the discriminant is zero for every r)
    if parameters.is_empty()
        || [&a, &b, &c]
            .iter()
            .any(|e| !yes(e, Predicate::real) || !is_polynomial_in_all(e, &parameters))
    {
        return Ok(None);
    }
    let pieces: PolyResult<Option<Vec<Piece>>> = if degree == 2 {
        quadratic_pieces(&a, &b, &c, op)
    } else {
        linear_pieces(&b, &c, op, &true_())
    };
    let pieces: Vec<Piece> = match pieces {
        Ok(Some(pieces)) => pieces,
        Ok(None) | Err(PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut found: Vec<Basic> = Vec::new();
    for (condition, members) in merged_pieces(pieces)? {
        let truth: Option<bool> = ctx.truth(&condition)?;
        if truth == Some(false) {
            continue;
        }
        found.push(if truth == Some(true) {
            members
        } else {
            crate::sets::conditionset::condition_set(x, &condition, &members)?
        });
    }
    Ok(Some(if found.is_empty() { empty_set() } else { union(&found)? }))
}

/// The real solutions of an inequality `q(x) + c op 0` with `q` a
/// polynomial of odd degree at least 3 with rational coefficients which is
/// monotone on the real line (its derivative has one sign: no real number
/// satisfies `q'(x) < 0`, or none `q'(x) > 0`, which the cylindrical
/// decomposition decides) and `c` a real expression in the parameters: the
/// half-line from the one real root of `q(x) + c`, on the side which the
/// direction of `q` tells. The root is an [`Head::IndexedRoot`], its only
/// real root, for every value of the parameters (a binomial is solved in
/// radicals before, by [`binomial_inequality`]). `None` for another
/// formula. (These were left unsolved: `ConditionSet(x, r - x**3 - x < 0,
/// Reals)` for `x**3 + x - r > 0`.) (`_monotone_inequality`)
fn monotone_inequality(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::relational::{gt, lt};
    let Some(rel) = rel_op(formula).filter(|op| is_inequality(*op)) else {
        return Ok(None);
    };
    let (_, l, r) = rel_parts(formula);
    let Some(cs) = coefficients(&sub(&l, &r)?, x)? else {
        return Ok(None);
    };
    let degree: i64 = cs.iter().map(|(d, _)| *d).max().unwrap_or(0);
    if degree < 3 || degree % 2 == 0 {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let constant: Basic = coefficient_at(&cs, 0).unwrap_or(&zero).clone();
    let powers: Vec<(i64, Basic)> = cs.iter().filter(|(d, _)| *d != 0).cloned().collect();
    if constant.free_symbols().is_empty()
        || !yes(&constant, Predicate::real)
        || powers.iter().any(|(_, c)| c.as_rational().is_none())
    {
        return Ok(None);
    }
    let terms: Vec<Basic> = powers
        .iter()
        .map(|(k, c)| crate::core::mul::mul(&[int(*k), c.clone(), pow(x, &int(*k - 1))?]))
        .collect::<PolyResult<_>>()?;
    let derivative: Basic = add(&terms)?;
    let nowhere = |condition: &Basic| -> PolyResult<bool> {
        let found: Basic = crate::polys::cad::qe::solution_set(condition, x, &[], None, true)?;
        Ok(matches!(found.head(), Head::EmptySet))
    };
    let op: RelOp = if nowhere(&lt(&derivative, &zero)?)? {
        rel
    } else if nowhere(&gt(&derivative, &zero)?)? {
        flipped(rel)
    } else {
        return Ok(None);
    };
    let root: Basic = crate::polys::cad::indexedroot::indexed_root(&polynomial_expr(&cs, x)?, x, 0)?;
    Ok(Some(half_line(op, &root)?))
}

/// The real solutions of an inequality `k*x**n + c op 0` with `n >= 3` and
/// real expressions `k` and `c` in the parameters, by cases on the sign of
/// `k` and of `t = -c/k`, with which `x**n` is compared. For an odd `n` they
/// are the half-line from the real `n`-th root of `t`, written as the roots
/// of the equation are (`t**(1/n)` under `t >= 0`, `-(-t)**(1/n)` under `t <
/// 0`: the principal root of a negative number is not real); for an even `n`
/// the interval between `-t**(1/n)` and `t**(1/n)`, or the two half-lines
/// outside it, where `t > 0`, the point 0 or the line without it at `t = 0`,
/// and nothing or the real line where `t < 0`. Where `k = 0` they are the
/// real line under `c op 0`. `None` for another formula. (`x**4 - r > 0` and
/// `r*x**3 - 1 > 0` were left unsolved: `ConditionSet(x, r*x**3 - 1 > 0,
/// Reals)`.) (`_binomial_inequality`)
fn binomial_inequality(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let Some(rel) = rel_op(formula).filter(|op| is_inequality(*op)) else {
        return Ok(None);
    };
    let (_, l, r) = rel_parts(formula);
    let Some(cs) = coefficients(&sub(&l, &r)?, x)? else {
        return Ok(None);
    };
    let degree: i64 = cs.iter().map(|(d, _)| *d).max().unwrap_or(0);
    if degree < 3 || cs.iter().any(|(d, _)| *d != 0 && *d != degree) {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let k: Basic = coefficient_at(&cs, degree).unwrap_or(&zero).clone();
    let c: Basic = coefficient_at(&cs, 0).unwrap_or(&zero).clone();
    let leading_is_number: bool = k.free_symbols().is_empty();
    if (leading_is_number && c.free_symbols().is_empty()) || !yes(&k, Predicate::real) || !yes(&c, Predicate::real) {
        return Ok(None);
    }
    let t: Basic = cancel(&div(&neg(&c)?, &k)?)?;
    let exponent: Basic = Basic::rational(Int::ONE, Int::from(degree))?;
    let (below, above) = (Basic::negative_oo(), Basic::oo());
    let by_signs = || -> PolyResult<Vec<Piece>> {
        let mut pieces: Vec<Piece> = Vec::new();
        for positive in [true, false] {
            // (k*x**n + c op 0 is x**n op t, with the inequality turned for k < 0)
            let op: RelOp = if positive { rel } else { flipped(rel) };
            // the sign of t under that of k
            let sign: Basic = if leading_is_number {
                t.clone()
            } else {
                expand(&if positive { neg(&c)? } else { c.clone() })?
            };
            for lead in sign_parts(if positive { RelOp::Gt } else { RelOp::Lt }, &k)? {
                let mut found: Vec<(RelOp, Basic)> = Vec::new();
                if degree % 2 == 1 {
                    found.push((RelOp::Ge, half_line(op, &pow(&t, &exponent)?)?));
                    found.push((RelOp::Lt, half_line(op, &neg(&pow(&neg(&t)?, &exponent)?)?)?));
                } else {
                    let root: Basic = pow(&t, &exponent)?;
                    let other: Basic = neg(&root)?;
                    if matches!(op, RelOp::Lt | RelOp::Le) {
                        let open: bool = op == RelOp::Lt;
                        found.push((RelOp::Gt, interval(&other, &root, open, open)?));
                        if op == RelOp::Le {
                            found.push((RelOp::Eq, finite_set(std::slice::from_ref(&zero))));
                        }
                    } else {
                        let open: bool = op == RelOp::Gt;
                        let outside: Basic = union(&[
                            interval(&below, &other, true, open)?,
                            interval(&root, &above, open, true)?,
                        ])?;
                        found.push((RelOp::Gt, outside));
                        if open {
                            let but_zero: Basic = union(&[
                                interval(&below, &zero, true, true)?,
                                interval(&zero, &above, true, true)?,
                            ])?;
                            found.push((RelOp::Eq, but_zero));
                        }
                        found.push((if open { RelOp::Lt } else { RelOp::Le }, crate::sets::sets::reals()));
                    }
                }
                for (side, members) in found {
                    for where_ in sign_parts(side, &sign)? {
                        for condition in both(&lead, &where_)? {
                            pieces.push((condition, members.clone()));
                        }
                    }
                }
            }
        }
        Ok(pieces)
    };
    let mut pieces: Vec<Piece> = match by_signs() {
        Ok(pieces) => pieces,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let at_zero: Vec<ZeroCase> = if leading_is_number {
        Vec::new()
    } else {
        match at_zeros(&k, std::slice::from_ref(&c))? {
            Some(cases) => cases,
            None => return Ok(None),
        }
    };
    for case in at_zero {
        for holds in sign_parts(rel, &case.there[0])? {
            for condition in both(&case.condition, &holds)? {
                pieces.push((condition, crate::sets::sets::reals()));
            }
        }
    }
    Ok(Some(decided_pieces(merged_pieces(pieces)?, x, ctx)?))
}

/// The union of sets under conditions on the parameters, without those
/// whose condition fails and with those whose condition holds for every
/// value of the parameters under no condition (`_decided_pieces`).
fn decided_pieces(pieces: Vec<Piece>, x: &Basic, ctx: &Context) -> R {
    let mut found: Vec<Basic> = Vec::new();
    for (whole, members) in pieces {
        for condition in alternatives(&whole) {
            let truth: Option<bool> = ctx.truth(&condition)?;
            if truth == Some(false) || matches!(members.head(), Head::EmptySet) {
                continue;
            }
            found.push(if truth == Some(true) {
                members.clone()
            } else {
                crate::sets::conditionset::condition_set(x, &condition, &members)?
            });
        }
    }
    if found.is_empty() {
        return Ok(empty_set());
    }
    union(&found)
}

/// The part of the time limit which the cylindrical decomposition of an
/// inequality with parameters may take (`DECOMPOSITION_SHARE`).
pub const DECOMPOSITION_SHARE: f64 = 3.0;

/// The real solutions of an inequality of degree at least 3 in `x` whose
/// coefficients are polynomials with rational coefficients in real
/// parameters, by the cases of the cylindrical decomposition with the
/// parameters first ([`crate::polys::cad::cylindrical::cylindrical_cases`],
/// as `cases=True` writes them): the roots are indexed real roots, whose
/// number is constant in each case (one or three for `x**3 - x - r`, by the
/// side of `2*sqrt(3)/9` on which `Abs(r)` is), and the values of the
/// parameter at which two roots meet are cases of their own. `None` for
/// another formula, or where the decomposition takes more than a part of the
/// time limit. (`x**3 - x - r > 0` was left unsolved: `ConditionSet(x, r -
/// x**3 + x < 0, Reals)`.) (`_decomposed_inequality`)
fn decomposed_inequality(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let Some(rel) = rel_op(formula).filter(|op| is_inequality(*op)) else {
        return Ok(None);
    };
    let (_, l, r) = rel_parts(formula);
    let difference: Basic = sub(&l, &r)?;
    let Some(cs) = coefficients(&difference, x)? else {
        return Ok(None);
    };
    if cs.iter().map(|(d, _)| *d).max().unwrap_or(0) < 3 {
        return Ok(None);
    }
    let mut free = difference.free_symbols();
    free.remove(x);
    let parameters: Vec<Basic> = sorted_by_name(&free);
    if parameters.is_empty() || parameters.iter().any(|p| !yes(p, Predicate::real)) {
        return Ok(None);
    }
    for (_, c) in &cs {
        let numbers: Vec<Basic> = if !c.free_symbols().is_empty() && is_polynomial_in_all(c, &parameters) {
            crate::polys::polytools::Poly::new(c, &parameters)?.coeffs()?
        } else {
            vec![c.clone()]
        };
        if numbers.iter().any(|number| !number.is_rational_class()) {
            return Ok(None);
        }
    }
    let inequality: Basic = relation(rel, &polynomial_expr(&cs, x)?, &Basic::zero())?;
    let limit: Option<f64> = crate::settings::settings().timeout.map(|t| t / DECOMPOSITION_SHARE);
    let cases = crate::timeout::attempt_within(limit, || {
        crate::polys::cad::cylindrical::cylindrical_cases(&inequality, &parameters, std::slice::from_ref(x), None, true)
    })?;
    match cases {
        None => Ok(None),
        Some(cases) => Ok(Some(decided_pieces(cases, x, ctx)?)),
    }
}

/// The real solutions of a polynomial inequality of degree at least 3 with
/// parameters: a binomial in radicals, a monotone polynomial by its one real
/// root, another one by the cases of the cylindrical decomposition
/// (`_higher_inequality`).
fn higher_inequality(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if let Some(found) = binomial_inequality(formula, x, ctx)? {
        return Ok(Some(found));
    }
    if let Some(found) = monotone_inequality(formula, x)? {
        return Ok(Some(found));
    }
    decomposed_inequality(formula, x, ctx)
}

/// The solution set by the CAD of a formula which is polynomial in `x` with
/// rational coefficients once the sides of its relations are subtracted and
/// expanded ([`polynomial`]): its relations as `lhs - rhs op 0`, expanded. The
/// CAD reads the sides as they are written, and refuses `1/x < 1 + 1/x`, whose
/// difference is a number (sympy/sympy#32063 IT2); the domain of the sides is
/// the caller's ([`where_defined`], the conditions of the domain rule)
/// (`_cad_set`).
fn cad_set(formula: &Basic, x: &Basic) -> R {
    let read: Basic = map_atoms(formula, &mut |atom| {
        let (op, l, r) = rel_parts(atom);
        match coefficients(&sub(&l, &r)?, x)? {
            None => Ok(atom.clone()),
            Some(cs) => relation(op, &polynomial_expr(&cs, x)?, &Basic::zero()),
        }
    })?;
    crate::polys::cad::qe::solution_set(&read, x, &[], None, true)
}

/// [`cad_set`] in radicals.
fn cad_solution(formula: &Basic, x: &Basic) -> R {
    crate::polys::roots::in_radicals(&cad_set(formula, x)?)
}

/// The real solutions of a polynomial equation in `x` whose leading
/// coefficient has parameters and may vanish: those of the solver of the
/// context where it does not, and those of the equation of the lower degree
/// where it does, down to an equation free of `x` (every real `x` where its
/// coefficients vanish). The solver of the context gives the generic solutions
/// only: the kernel equation `(b + c)*w**2 - 2*a*w + c - b = 0` of `a*sin(x) +
/// b*cos(x) = c` lost the cases `b + c = 0`. `None` for another formula, or a
/// leading coefficient which is not zero (`_with_vanishing_lead`).
fn with_vanishing_lead(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::relational as rl;
    use crate::sets::conditionset::condition_set;
    let Some(solver) = ctx.solver else { return Ok(None) };
    if rel_op(formula) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let Some(cs) = coefficients(&sub(&formula.args()[0], &formula.args()[1])?, x)? else {
        return Ok(None);
    };
    let degree: i64 = cs.iter().map(|(d, _)| *d).max().unwrap_or(0);
    if degree == 0 {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let lead: Basic = coefficient_at(&cs, degree).expect("the leading term").clone();
    let nonzero: Basic = rl::ne(&lead, &zero)?;
    if crate::core::assumptions::is_number(&lead)
        || !yes(&lead, Predicate::real)
        || ctx.truth(&nonzero)? == Some(true)
    {
        return Ok(None);
    }
    let lower: Vec<(i64, Basic)> = cs.into_iter().filter(|(d, _)| *d != degree).collect();
    let Some(generic) = solver(formula, x)? else {
        return Ok(None);
    };
    let mut pieces: Vec<Basic> = vec![condition_set(x, &nonzero, &generic)?];
    let vanishing: Basic = rl::eq(&lead, &zero)?;
    if ctx.truth(&vanishing)? != Some(false) {
        let reals: Basic = crate::sets::sets::reals();
        let rest: Option<Basic> = if lower.iter().all(|(d, _)| *d == 0) {
            match coefficient_at(&lower, 0) {
                // (a zero coefficient is not kept)
                None => Some(reals),
                Some(constant) => Some(condition_set(x, &rl::eq(constant, &zero)?, &reals)?),
            }
        } else {
            let relation_: Basic = rl::eq(&polynomial_expr(&lower, x)?, &zero)?;
            let found: Option<Basic> = with_vanishing_lead(&relation_, x, ctx)?;
            if found.is_some() {
                found
            } else {
                solve_real(&relation_, x, ctx)?
            }
        };
        let Some(rest) = rest else { return Ok(None) };
        pieces.push(condition_set(x, &vanishing, &rest)?);
    }
    Ok(Some(union(&pieces)?))
}

/// The real solutions of a formula in `x` (`_solve_real`).
fn solve_real(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if is_true(formula) {
        return Ok(Some(crate::sets::sets::reals()));
    }
    if is_false(formula) {
        return Ok(Some(empty_set()));
    }
    if !formula.has(x) {
        return Ok(None);
    }
    if polynomial(formula, x)? {
        return Ok(Some(cad_solution(formula, x)?));
    }
    let all_polynomial: bool = atoms(formula).iter().all(|a| {
        let (_, l, r) = rel_parts(a);
        sub(&l, &r).ok().and_then(|d| {
            crate::core::expr::polynomial_like(
                &d,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Polynomial,
            )
        }) == Some(true)
    });
    if all_polynomial {
        // polynomial in x with transcendental constants or parameters
        if let Some(quadratic) = quadratic_inequality(formula, x, ctx)? {
            return Ok(Some(quadratic));
        }
        if let Some(parametric) = parametric_inequality(formula, x, ctx)? {
            return Ok(Some(parametric));
        }
        if let Some(higher) = higher_inequality(formula, x, ctx)? {
            return Ok(Some(higher));
        }
        if let Some(solver) = ctx.solver {
            if let Some(vanishing) = with_vanishing_lead(formula, x, ctx)? {
                return Ok(Some(vanishing));
            }
            return solver(formula, x);
        }
        if rel_op(formula).is_some() {
            if let Some(linear) = linear_solution(formula, x)? {
                return Ok(Some(linear));
            }
            return Ok(Some(super::solveset::solveset(
                formula,
                x,
                &crate::sets::sets::reals(),
            )?));
        }
        if matches!(formula.head(), Head::And | Head::Or) {
            let mut parts: Vec<Basic> = Vec::new();
            for a in formula.args() {
                let Some(part) = solve_real(a, x, ctx)? else {
                    return Ok(None);
                };
                parts.push(part);
            }
            return Ok(Some(if matches!(formula.head(), Head::And) {
                intersection(&parts)?
            } else {
                union(&parts)?
            }));
        }
        return Ok(None);
    }
    if ctx.depth > 3 {
        return Ok(None);
    }
    solve_transcendental_inner(formula, x, &ctx.deeper())
}

fn lambert_branches(v: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::core::relational as rl;
    let mut result: Vec<Basic> = vec![v.clone()];
    for w in v.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Function(Function::LambertW))
    })) {
        if w.args().len() != 1 {
            continue;
        }
        let a: Basic = w.args()[0].clone();
        let bound: Basic = neg(&exp(&Basic::negative_one())?)?;
        if crate::core::assumptions::is_number(&a)
            && yes(&a, Predicate::real)
            && is_true(&rl::lt(&a, &Basic::zero())?)
            && is_true(&rl::ge(&a, &bound)?)
        {
            let lw: Basic = crate::functions::elementary::exponential::lambertw(&a, Some(&Basic::negative_one()))?;
            result.push(xreplace(v, &rule(&[(w.clone(), lw)]))?);
        }
    }
    Ok(result)
}

/// Whether the candidate is a real root of `e` (`_real_root`).
fn real_root(e: &Basic, x: &Basic, v: &Basic) -> PolyResult<Option<bool>> {
    let settings = crate::settings::settings();
    let mut v: Basic = v.clone();
    if settings.numerical_checks {
        match crate::numeric::reliable_form(&v, settings.precision) {
            Some(f) => v = f,
            None => return Ok(None),
        }
    }
    let mut real: Option<bool> = is(&v, Predicate::real);
    if real.is_none() && settings.numerical_checks {
        real = crate::numeric::reliable_value(&v, settings.precision, &[]).map(|z| {
            let (_, im) = crate::core::evalf::parts(&z);
            crate::assumptions::ivarith::real_to_rat(&im).is_zero()
        });
    }
    if real == Some(false) {
        return Ok(Some(false));
    }
    if !settings.numerical_checks {
        return Ok(None);
    }
    let residual = crate::numeric::reliable_value(&crate::core::subs::subs(e, x, &v)?, settings.precision, &[]);
    if let Some(z) = residual {
        let (re, im) = crate::core::evalf::parts(&z);
        let (a, b) = (
            crate::assumptions::ivarith::real_to_rat(&re),
            crate::assumptions::ivarith::real_to_rat(&im),
        );
        let threshold: Rat = Rat::from_parts(Int::ONE, dashu_int::UBig::from(10u8).pow(settings.precision * 2 / 3));
        // |residual| > threshold, compared squared
        if &a * &a + &b * &b > &threshold * &threshold {
            return Ok(Some(false));
        }
        return Ok(Some(true));
    }
    Ok(None)
}

/// The functions which [`composed`] takes for the variable of a formula
/// (`_COMPOSED`).
const COMPOSED: [Function; 20] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Asin,
    Function::Acos,
    Function::Atan,
    Function::Acot,
    Function::Asinh,
    Function::Acosh,
    Function::Atanh,
    Function::Acoth,
    Function::Asec,
    Function::Acsc,
    Function::Asech,
    Function::Acsch,
];

/// A piece of the real domain of a real inverse function on which it is
/// monotone (`_MonotonePiece`): the ends of the piece, the ends of the range on
/// it with whether each is left out, and whether the function increases there.
/// (The Python tuples also say which ends of the piece are left out, and never
/// read it: an end is left out exactly where its value is.)
struct MonotonePiece {
    low: Basic,
    high: Basic,
    bottom: Basic,
    top: Basic,
    bottom_open: bool,
    top_open: bool,
    increasing: bool,
}

/// The piece from its ends, the ends of the range, its open ends and the
/// direction, in the order of the Python tuples.
fn monotone_piece(
    (low, high): (&Basic, &Basic),
    (bottom, top): (&Basic, &Basic),
    (bottom_open, top_open): (bool, bool),
    increasing: bool,
) -> MonotonePiece {
    MonotonePiece {
        low: low.clone(),
        high: high.clone(),
        bottom: bottom.clone(),
        top: top.clone(),
        bottom_open,
        top_open,
        increasing,
    }
}

/// The inverse of a function of [`monotone_pieces`].
type Inverse = fn(&Basic) -> R;

/// The inverse of the real inverse trigonometric or hyperbolic function of
/// `g` and the pieces of its real domain on which it is monotone. The ends at
/// which the function is infinite are no points of the domain (`acoth(1)`,
/// `atanh(-1)` and `asech(0)` are infinite: SymPy's
/// `solve_univariate_inequality` gave them as solutions, sympy/sympy#32063
/// IT3); `acot(0) = pi/2`, `asec(1) = 0` and `acsc(-1) = -pi/2` are taken, as
/// SymPy defines them (`_monotone_pieces`).
fn monotone_pieces(g: &Basic) -> PolyResult<Option<(Inverse, Vec<MonotonePiece>)>> {
    use crate::functions::elementary::{hyperbolic as hy, trigonometric as tr};
    let Head::Function(function) = g.head() else {
        return Ok(None);
    };
    let pi: &Basic = &Basic::pi();
    let half: &Basic = &div(pi, &int(2))?;
    let minus_half: &Basic = &neg(half)?;
    let (zero, one, minus_one): (&Basic, &Basic, &Basic) = (&int(0), &int(1), &int(-1));
    let (oo, minus_oo): (&Basic, &Basic) = (&Basic::oo(), &Basic::negative_oo());
    let piece = monotone_piece;
    let (closed, open, right_open, left_open) = ((false, false), (true, true), (false, true), (true, false));
    let found: (Inverse, Vec<MonotonePiece>) = match function {
        Function::Asin => (tr::sin, vec![piece((minus_one, one), (minus_half, half), closed, true)]),
        Function::Acos => (tr::cos, vec![piece((minus_one, one), (zero, pi), closed, false)]),
        Function::Atan => (tr::tan, vec![piece((minus_oo, oo), (minus_half, half), open, true)]),
        Function::Acot => (
            tr::cot,
            vec![
                piece((zero, oo), (zero, half), left_open, false),
                piece((minus_oo, zero), (minus_half, zero), open, false),
            ],
        ),
        Function::Asec => (
            tr::sec,
            vec![
                piece((one, oo), (zero, half), right_open, true),
                piece((minus_oo, minus_one), (half, pi), left_open, true),
            ],
        ),
        Function::Acsc => (
            tr::csc,
            vec![
                piece((one, oo), (zero, half), left_open, false),
                piece((minus_oo, minus_one), (minus_half, zero), right_open, false),
            ],
        ),
        Function::Asinh => (hy::sinh, vec![piece((minus_oo, oo), (minus_oo, oo), open, true)]),
        Function::Acosh => (hy::cosh, vec![piece((one, oo), (zero, oo), right_open, true)]),
        Function::Atanh => (hy::tanh, vec![piece((minus_one, one), (minus_oo, oo), open, true)]),
        Function::Acoth => (
            hy::coth,
            vec![
                piece((one, oo), (zero, oo), open, false),
                piece((minus_oo, minus_one), (minus_oo, zero), open, false),
            ],
        ),
        Function::Asech => (hy::sech, vec![piece((zero, one), (zero, oo), right_open, false)]),
        Function::Acsch => (
            hy::csch,
            vec![
                piece((zero, oo), (zero, oo), open, false),
                piece((minus_oo, zero), (minus_oo, zero), open, false),
            ],
        ),
        _ => return Ok(None),
    };
    Ok(Some(found))
}

/// The real `u` at which `g = f(u)`, a real inverse trigonometric or
/// hyperbolic function, takes a value in the interval: on each piece of its
/// real domain where `f` is monotone, the values in its range there, mapped
/// back by the inverse of `f` (the ends swapped where `f` decreases), an end of
/// the range to the end of the piece where `f` takes it (`acoth(u) > 0` at `u >
/// 1`: `acoth(1)` is infinite). `None` when an intersection is not decided (an
/// end with a parameter) (`_monotone_preimage`).
fn monotone_preimage(g: &Basic, values: &Basic) -> PolyResult<Option<Basic>> {
    let Some((inverse, pieces)) = monotone_pieces(g)? else {
        return Ok(None);
    };
    let mut members: Vec<Basic> = Vec::new();
    for p in pieces {
        let range: Basic = interval(&p.bottom, &p.top, p.bottom_open, p.top_open)?;
        let met: Basic = intersection(&[values.clone(), range])?;
        let (start, end, start_open, end_open): (Basic, Basic, bool, bool) = match met.head() {
            Head::EmptySet => continue,
            Head::FiniteSet if met.args().len() == 1 => (met.args()[0].clone(), met.args()[0].clone(), false, false),
            Head::Interval | Head::Reals => interval_parts(&met),
            _ => return Ok(None),
        };
        // the ends of the values mapped back: an end of the range to the end of the piece where f takes it
        let (at_bottom, at_top): (&Basic, &Basic) = if p.increasing {
            (&p.low, &p.high)
        } else {
            (&p.high, &p.low)
        };
        let at_start: Basic = if start == p.bottom {
            at_bottom.clone()
        } else {
            inverse(&start)?
        };
        let at_end: Basic = if end == p.top { at_top.clone() } else { inverse(&end)? };
        members.push(if p.increasing {
            interval(&at_start, &at_end, start_open, end_open)?
        } else {
            interval(&at_end, &at_start, end_open, start_open)?
        });
    }
    Ok(Some(if members.is_empty() {
        empty_set()
    } else {
        union(&members)?
    }))
}

/// The relations `g = v` for a real value `v`, whose disjunction it is: a
/// power with a positive integer exponent by its base, `+-v**(1/n)` where the
/// sign of `v` is known (`_taken_at`).
fn taken_at(g: &Basic, v: &Basic) -> PolyResult<Vec<Basic>> {
    if let Some((base, n)) = integer_power(g) {
        if yes(v, Predicate::zero) {
            return Ok(vec![relation(RelOp::Eq, &base, v)?]);
        }
        let even: bool = (&n % Int::from(2u8)).is_zero();
        let root: Basic = Basic::rational(Int::ONE, n)?;
        if yes(v, Predicate::positive) {
            let u: Basic = pow(v, &root)?;
            let mut relations: Vec<Basic> = vec![relation(RelOp::Eq, &base, &u)?];
            if even {
                relations.push(relation(RelOp::Eq, &base, &neg(&u)?)?);
            }
            return Ok(relations);
        }
        if yes(v, Predicate::negative) {
            if even {
                return Ok(vec![]);
            }
            return Ok(vec![relation(RelOp::Eq, &base, &neg(&pow(&neg(v)?, &root)?)?)?]);
        }
    }
    Ok(vec![relation(RelOp::Eq, g, v)?])
}

/// The base and the exponent of a power with an integer exponent above 1.
fn integer_power(g: &Basic) -> Option<(Basic, Int)> {
    if !g.is_pow() || !g.args()[1].is_integer_value() {
        return None;
    }
    let n: Int = numer(g.args()[1].as_rational()?);
    (n > Int::ONE).then(|| (g.args()[0].clone(), n))
}

/// Whether `formula` is an equation with parameters in which `x` occurs only
/// in one sine, cosine, tangent or cotangent `g(u)` (`sin(x)**2 = a`), or
/// hyperbolic one (`cosh(x) = a`): solved for `g` first by [`composed`], and
/// then `g(u) = v` by the inverse function (`acosh(a)` rather than `log(a +
/// sqrt(a**2 - 1))` under `a + sqrt((a - 1)*(a + 1)) > 0`)
/// (`_one_trigonometric_kernel`).
fn one_trigonometric_kernel(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    const KERNELS: [Function; 8] = [
        Function::Sin,
        Function::Cos,
        Function::Tan,
        Function::Cot,
        Function::Sinh,
        Function::Cosh,
        Function::Tanh,
        Function::Coth,
    ];
    if rel_op(formula) != Some(RelOp::Eq) || formula.free_symbols().iter().all(|s| s == x) {
        return Ok(false);
    }
    let kernels: Vec<Basic> = formula.atoms(Some(&|a: &Basic| is_function(a, &KERNELS) && a.has(x)));
    if kernels.len() != 1 {
        return Ok(false);
    }
    let outer: Basic = xreplace(formula, &rule(&[(kernels[0].clone(), dummy("t", &[]))]))?;
    Ok(rel_op(&outer).is_some() && !outer.has(x))
}

/// A formula in which `x` occurs only in one trigonometric or hyperbolic
/// function `g(x)` (or an inverse one), not polynomial in it (`sin(x) +
/// log(sin(x)) = 0`): solved for the real value `t` of `g`, then `g(x) = t`
/// (`g(x)` in an interval) for `x`. (The bug: the principal inverses alone,
/// `asin(LambertW(1))` and `pi - asin(LambertW(1))` without their periods,
/// were all the real solutions given.) Beside an exponential or a logarithm,
/// `g` may be a power with an integer exponent too (`x**4*exp(x**4) = 1`: the
/// logarithm of the power is that of its positive base only) (`_composed`).
fn composed(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if ctx.depth > 3 {
        return Ok(None);
    }
    let mut kernels: Vec<Basic> = formula.atoms(Some(&|a: &Basic| is_function(a, &COMPOSED)));
    kernels.retain(|a| a.has(x));
    // (an exponential or logarithm of x, not a constant: exp(-x**2) > 1/2 has
    // exp(-log(2)) among its relations, and the powers of x taken for kernels
    // looped until the time limit)
    let has_exp_log: bool = formula
        .atoms(Some(&|a: &Basic| is_function(a, &[Function::Exp, Function::Log])))
        .iter()
        .any(|a| a.has(x));
    if has_exp_log {
        kernels.extend(
            formula
                .atoms(Some(&|a: &Basic| integer_power(a).is_some()))
                .into_iter()
                .filter(|p| p.args()[0].has(x)),
        );
    }
    let mut keyed: Vec<(i64, String, Basic)> = Vec::new();
    for g in kernels {
        keyed.push((-operations(&g)?, g.to_string(), g));
    }
    keyed.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    for (_, _, g) in keyed {
        let t: Basic = dummy("t", &[(Predicate::real, true)]);
        let outer: Basic = xreplace(formula, &rule(&[(g.clone(), t.clone())]))?;
        if outer.has(x) {
            continue;
        }
        let Some(values) = solve_real(&outer, &t, &ctx.deeper())? else {
            return Ok(None);
        };
        let mut pieces: Vec<Basic> = Vec::new();
        for member in union_members(&values) {
            // (the values of g under conditions on the parameters: t**2 = a for sin(x)**2 = a)
            let mut member: Basic = member;
            let mut condition: Basic = true_();
            while is_condition_set(member.head()) {
                if member.args()[0] != t || member.args()[1].free_symbols().contains(&t) {
                    return Ok(None);
                }
                condition = crate::core::logic::and_(&[condition, member.args()[1].clone()]);
                member = member.args()[2].clone();
            }
            for piece in union_members(&member) {
                let Some(found) = composed_piece(&g, &t, &piece, x, ctx)? else {
                    return Ok(None);
                };
                pieces.push(where_(x, &condition, found)?);
            }
        }
        return Ok(Some(union(&pieces)?));
    }
    Ok(None)
}

/// `found` under a condition on the parameters, `found` itself where the
/// condition is true.
fn where_(x: &Basic, condition: &Basic, found: Basic) -> R {
    if is_true(condition) {
        Ok(found)
    } else {
        crate::sets::conditionset::condition_set(x, condition, &found)
    }
}

/// The real `x` at which `g(x)` takes a value of the piece (a finite set or an
/// interval) of the solutions in `t` of [`composed`] (`_composed_piece`).
fn composed_piece(g: &Basic, t: &Basic, piece: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let relations: Vec<Basic> = match piece.head() {
        Head::EmptySet => return Ok(Some(empty_set())),
        Head::FiniteSet => {
            let mut relations: Vec<Basic> = Vec::new();
            for v in piece.args() {
                relations.extend(taken_at(g, v)?);
            }
            relations
        }
        Head::Interval | Head::Reals => {
            // a monotone inverse function: its argument in an interval (acoth(x) > 0 at x > 1)
            if let Some(arguments) = monotone_preimage(g, piece)? {
                return pulled_back(&argument(g), x, vec![(arguments, true_())], &ctx.deeper());
            }
            let inside: Basic = crate::sets::sets::as_relational(piece, t)?;
            vec![xreplace(&inside, &rule(&[(t.clone(), g.clone())]))?]
        }
        _ => return Ok(None),
    };
    let mut pieces: Vec<Basic> = Vec::new();
    for relation_ in relations {
        if is_false(&relation_) {
            continue;
        }
        // (asin(v) rather than the arctangent of half the angle)
        let mut found: Option<Basic> = inverse_function(&relation_, x, &ctx.deeper())?;
        if found.is_none() {
            found = solve_real(&relation_, x, &ctx.deeper())?;
        }
        let Some(found) = found else { return Ok(None) };
        pieces.push(found);
    }
    Ok(Some(union(&pieces)?))
}

/// Equations `x` appears in both inside and outside an exponential or
/// logarithm (`x*exp(x) = 1`, `x + log(x) = 2`): the Lambert W patterns of
/// [`super::solvers::solve_equation`]; its candidates are checked on the
/// equation and kept only when real (`_lambert`).
fn lambert(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if !ctx.lambert || rel_op(formula) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let (_, l, r) = rel_parts(formula);
    let e: Basic = sub(&l, &r)?;
    if e.free_symbols().iter().any(|s| s != x) {
        return Ok(None);
    }
    let exponentials: Vec<Basic> = e.atoms(Some(&|p: &Basic| p.is_pow() && p.args()[1].has(x)));
    if exponentials
        .iter()
        .any(|p| p.args()[0].has(x) || !yes(&p.args()[0], Predicate::positive))
    {
        // (a power of a negative base is real at integers only: (-1)**x = 1 is no Lambert equation, and its
        // candidate 0 alone was the answer)
        return Ok(None);
    }
    if exponentials.is_empty() && !has_function(&e, &[Function::Exp, Function::Log]) {
        return Ok(None);
    }
    if e.atoms(Some(&|a: &Basic| is_function(a, &COMPOSED)))
        .iter()
        .any(|a| a.has(x))
    {
        // (the candidates invert these on their principal range only)
        return Ok(None);
    }
    let timeout: Option<f64> = crate::settings::settings().timeout;
    let found: Option<Vec<Basic>> =
        crate::timeout::attempt_within(timeout, || super::solvers::solve_equation_with(&e, x, true, false))?.flatten();
    let Some(found) = found.filter(|f| !f.is_empty()) else {
        return Ok(None);
    };
    let mut candidates: Vec<Basic> = Vec::new();
    for v in found {
        if v.has(x) {
            continue;
        }
        if !has_function(&v, &[Function::LambertW]) {
            // (a root without Lambert's function, exactly a root: 2 of x = 2**(x/2), whose other root
            // -2*LambertW(-log(2)/2, -1)/log(2) alone was one fewer than the isolated ones)
            if vanishes(&xreplace(&e, &rule(&[(x.clone(), v.clone())]))?)? == Some(true) && !candidates.contains(&v) {
                candidates.push(v);
            }
            continue;
        }
        // SymPy returns the principal branch only; the branch -1 is real
        // too for arguments in [-1/e, 0) and gives the second real root
        for candidate in lambert_branches(&v)? {
            if real_root(&e, x, &candidate)? != Some(false) {
                // (LambertW(-log(2)/2, -1) is -2*log(2): the roots of 2**t = t + 1 are 0 and 1, and the Lambert
                // form left contains(1) undecided)
                let candidate: Basic = exact_lambert(&candidate)?;
                if !candidates.contains(&candidate) {
                    candidates.push(candidate);
                }
            }
        }
    }
    // the patterns take logarithms of powers and invert on principal
    // branches: the candidates are all the real roots when the isolation
    // finds no other one (the bug: (x - 1)**4*exp((x - 1)**4) = 1 had the
    // root 1 + exp(-LambertW(1)/4) only)
    let isolated: Option<Vec<Basic>> = crate::timeout::attempt_within(timeout, || {
        super::isolation::isolate_real_roots(&e, x, &crate::sets::sets::reals(), 4)
    })?
    .flatten();
    if candidates.is_empty() {
        // (no real root, when the isolation proves it: x = exp(x/2), one of the two equations of
        // x**2 = exp(x), was left unsolved)
        return Ok(isolated.filter(|roots| roots.is_empty()).map(|_| empty_set()));
    }
    if isolated.is_some_and(|roots| roots.len() > candidates.len()) {
        return Ok(None);
    }
    Ok(Some(finite_set(&candidates)))
}

/// Whether one of the functions is in the tree.
fn has_function(e: &Basic, fs: &[Function]) -> bool {
    e.preorder().iter().any(|n| is_function(n, fs))
}

/// The real solutions of `(p*x + q)*exp(r*x + s) = c`, or of `c*exp(r*x + s) +
/// p*x + q = 0` (multiplied by `exp(-r*x - s)`), with real parameters in `q`,
/// `s`, `c` and nonzero real numbers `p`, `r`: with `t = r*x + r*q/p` it is
/// `t*exp(t) = z`, `z = c*r/p*exp(r*q/p - s)`, whose real solutions are `W(z)`
/// for `z >= -1/e` and `W(z, -1)` for `-1/e <= z < 0` (the two branches agree
/// at `-1/e`). The numerical candidates of [`lambert`] take no parameters
/// (`x*exp(x) = a` was the real members of the images `LambertW(a, n)` of the
/// integers) (`_parametric_lambert`).
fn parametric_lambert(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::relational as rl;
    use crate::functions::elementary::exponential::lambertw;
    if !ctx.lambert || rel_op(formula) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let (_, l, r_) = rel_parts(formula);
    let f: Basic = sub(&l, &r_)?;
    let parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x).collect();
    if parameters.is_empty() || parameters.iter().any(|p| !yes(p, Predicate::real)) {
        return Ok(None);
    }
    let g: Basic = product_form(&f, x)?.unwrap_or(f);
    let exponentials: Vec<Basic> = g.atoms(Some(&|a: &Basic| is_function(a, &[Function::Exp]) && a.has(x)));
    if exponentials.len() != 1 {
        return Ok(None);
    }
    let e: &Basic = &exponentials[0];
    let t: Basic = dummy("T", &[]);
    let Some((a, c)) = both_coefficients(&xreplace(&g, &rule(&[(e.clone(), t.clone())]))?, &t)? else {
        return Ok(None);
    };
    if c.has(x) {
        return Ok(None);
    }
    let (Some((p, q)), Some((r, s))) = (slope_and_offset(&a, x)?, slope_and_offset(&argument(e), x)?) else {
        return Ok(None);
    };
    if !nonzero_real_number(&p) || !nonzero_real_number(&r) {
        return Ok(None);
    }
    let shift: Basic = div(&mul2(&r, &q)?, &p)?;
    let z: Basic = cancel(&mul2(
        &div(&mul2(&neg(&c)?, &r)?, &p)?,
        &exp(&sub(&shift, &s)?)?,
    )?)?;
    let floor_: Basic = neg(&exp(&Basic::negative_one())?)?;
    let above: Basic = rl::ge(&z, &floor_)?;
    let value = |w: Basic| -> R { Ok(finite_set(&[div(&sub(&w, &shift)?, &r)?])) };
    let found: Vec<Conditioned> = vec![
        (value(lambertw(&z, None)?)?, above.clone()),
        (
            value(lambertw(&z, Some(&Basic::negative_one()))?)?,
            crate::core::logic::and_(&[above, rl::lt(&z, &Basic::zero())?]),
        ),
    ];
    let mut pieces: Vec<Basic> = Vec::new();
    for (values, condition) in decided_not_false(found, ctx)? {
        pieces.push(where_(x, &condition, values)?);
    }
    Ok(Some(union(&pieces)?))
}

/// The coefficients `A`, `C` of `e = A*v + C`, both nonzero.
fn both_coefficients(e: &Basic, v: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    Ok(slope_and_offset(e, v)?.filter(|(_, c)| *c != Basic::zero()))
}

/// The argument and the branch of a value of Lambert's function at a number
/// without symbols on the branch 0 or -1 (`true` for the branch 0).
fn lambert_parts(w: &Basic) -> Option<(Basic, bool)> {
    let z: Basic = argument(w);
    let principal: bool = match w.args().get(1) {
        None => true,
        Some(k) if *k == Basic::zero() => true,
        Some(k) if *k == Basic::negative_one() => false,
        Some(_) => return None,
    };
    (crate::core::assumptions::is_number(&z) && z.free_symbols().is_empty()).then_some((z, principal))
}

/// The numerical value with `digits` digits of a real number as an exact
/// fraction, `None` without a reliable one or for a number which is not real.
fn reliable_fraction(e: &Basic, digits: usize) -> Option<Rat> {
    let value = crate::numeric::reliable_value(e, digits, &[])?;
    let (re, im) = crate::core::evalf::parts(&value);
    crate::assumptions::ivarith::real_to_rat(&im)
        .is_zero()
        .then(|| crate::assumptions::ivarith::real_to_rat(&re))
}

/// `10**n`.
fn power_of_ten(n: usize) -> Int {
    Int::from(dashu_int::UBig::from(10u8).pow(n))
}

fn absolute(r: &Rat) -> Rat {
    if *r < Rat::ZERO {
        -r.clone()
    } else {
        r.clone()
    }
}

/// The exact value of `LambertW(z, k)`, for a real number `z` and the branch 0
/// or -1, when it is `z/R` for a rational `R` with `exp(z/R) = R`
/// (`LambertW(-log(2)/2, -1)` is `-2*log(2)`, `LambertW(5*log(5/6)/6)` is
/// `log(5/6)`): then `(z/R)*exp(z/R)` is `z`, and `z/R` is the value of the
/// branch when it is at least -1 (branch 0) or at most -1 (branch -1), decided
/// by interval arithmetic. `R` is guessed from a numerical value of the
/// function and then checked exactly. `None` for another value
/// (`_lambert_value`).
fn lambert_value(w: &Basic) -> PolyResult<Option<Basic>> {
    let Some((z, principal)) = lambert_parts(w) else {
        return Ok(None);
    };
    if !yes(&z, Predicate::real) {
        return Ok(None);
    }
    let (Some(value), Some(at)) = (reliable_fraction(w, 40), reliable_fraction(&z, 40)) else {
        return Ok(None);
    };
    if value.is_zero() {
        return Ok(None);
    }
    let quotient: Rat = at / value;
    let guess: Rat = crate::simplify::nsimplify::limit_denominator(&quotient, &Int::from(10_000));
    if guess <= Rat::ZERO || absolute(&(&guess - &quotient)) > recip(&Rat::from(power_of_ten(20))) {
        return Ok(None);
    }
    let r: Basic = Basic::from_rational(guess);
    if z.atoms(Some(&|a: &Basic| is_function(a, &[Function::Log])))
        .iter()
        .any(|a| !yes(&a.args()[0], Predicate::positive))
    {
        // (the logarithms are split only where their arguments are positive)
        return Ok(None);
    }
    let split: Basic = prime_logarithms(&crate::core::function::expand_log(&z, true, true, false)?)?;
    let candidate: Basic = expand(&div(&split, &r)?)?;
    if cancel(&sub(&exp(&candidate)?, &r)?)? != Basic::zero() {
        return Ok(None);
    }
    let Some(side) = interval_sign(&add2(&candidate, &int(1))?) else {
        return Ok(None);
    };
    if (principal && side < 0) || (!principal && side > 0) {
        return Ok(None);
    }
    Ok(Some(candidate))
}

/// The sign of a constant by interval arithmetic (a proof), or `None`; 0 for
/// an expression which is exactly zero (`_interval_sign`).
fn interval_sign(e: &Basic) -> Option<i32> {
    if *e == Basic::zero() {
        return Some(0);
    }
    enclosed_sign(e, &[])
}

/// The nonzero sign of `e` on a box by interval arithmetic with 60 digits.
fn enclosed_sign(e: &Basic, b: &[(Basic, (Basic, Basic))]) -> Option<i32> {
    use crate::assumptions::intervals;
    let _precision = intervals::PrecisionGuard::set(crate::numeric::dps_to_prec(60));
    intervals::interval_sign(&intervals::evaluate(e, b)?).filter(|sign| *sign != 0)
}

/// `e` with its values of Lambert's function written exactly where
/// [`lambert_value`] finds them (`_exact_lambert`).
fn exact_lambert(e: &Basic) -> R {
    let mut exact: HashMap<Basic, Basic> = HashMap::new();
    for w in e.atoms(Some(&|n: &Basic| is_function(n, &[Function::LambertW]))) {
        if let Some(value) = lambert_value(&w)? {
            exact.insert(w, value);
        }
    }
    if exact.is_empty() {
        return Ok(e.clone());
    }
    let found: Basic = xreplace(e, &exact)?;
    // (6*log(5/6)/(5*log(5/6)) is 6/5 once the logarithms of rationals are those of primes)
    let simpler: Basic = cancel(&prime_logarithms(&found)?)?;
    Ok(if operations(&simpler)? < operations(&found)? {
        simpler
    } else {
        found
    })
}

/// Rational bounds of the real number `LambertW(z, k)` (`z` a number, `k` 0 or
/// -1), proved by interval arithmetic: `t*exp(t) - z` changes sign between
/// them on the part of the real line where the branch is the inverse of the
/// monotone `t*exp(t)` (increasing from -1 on for the branch 0, decreasing up
/// to -1 for the branch -1) (`_lambert_enclosure`).
fn lambert_enclosure(w: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some((z, principal)) = lambert_parts(w) else {
        return Ok(None);
    };
    let Some(v) = reliable_fraction(w, 40) else {
        return Ok(None);
    };
    let margin: Rat = absolute(&v).max(Rat::ONE) / Rat::from(power_of_ten(25));
    let (low, high): (Rat, Rat) = (&v - &margin, &v + &margin);
    let edge: Rat = -Rat::ONE;
    if (principal && low <= edge) || (!principal && high >= edge) {
        return Ok(None);
    }
    let (low, high) = (Basic::from_rational(low), Basic::from_rational(high));
    let sign_at = |t: &Basic| -> PolyResult<Option<i32>> { Ok(interval_sign(&sub(&mul2(t, &exp(t)?)?, &z)?)) };
    let expected: (Option<i32>, Option<i32>) = if principal {
        (Some(-1), Some(1))
    } else {
        (Some(1), Some(-1))
    };
    Ok(((sign_at(&low)?, sign_at(&high)?) == expected).then_some((low, high)))
}

/// The sign of a real constant with values of Lambert's function at numbers,
/// proved: the values enclosed by [`lambert_enclosure`], then the expression
/// by interval arithmetic on those enclosures; the numerical sign of a value
/// of Lambert's function is no proof (the signs of the real roots of
/// `x**(6/5) = (6/5)**x` were undecided). `None` when undecided
/// (`_lambert_sign`).
fn lambert_sign(e: &Basic) -> PolyResult<Option<i32>> {
    if !e.free_symbols().is_empty() {
        return Ok(None);
    }
    let mut enclosures: Vec<(Basic, (Basic, Basic))> = Vec::new();
    let mut stands: HashMap<Basic, Basic> = HashMap::new();
    for w in e.atoms(Some(&|n: &Basic| is_function(n, &[Function::LambertW]))) {
        let Some(bounds) = lambert_enclosure(&w)? else {
            return Ok(None);
        };
        let stand: Basic = dummy("w", &[(Predicate::real, true)]);
        stands.insert(w, stand.clone());
        enclosures.push((stand, bounds));
    }
    Ok(enclosed_sign(&xreplace(e, &stands)?, &enclosures))
}

/// Absolute values of expressions in `x` removed by case distinctions
/// (`_without_abs`).
fn without_abs(formula: &Basic, x: &Basic) -> R {
    use crate::core::logic::{and_, or_};
    use crate::core::relational as rl;
    let mut formula: Basic = formula.clone();
    loop {
        let found: Vec<Basic> = formula
            .atoms(Some(&|n: &Basic| matches!(n.head(), Head::Function(Function::Abs))))
            .into_iter()
            .filter(|a| a.has(x))
            .collect();
        let Some(a) = found.first() else { return Ok(formula) };
        let inner: Basic = argument(a);
        formula = or_(&[
            and_(&[
                rl::ge(&inner, &Basic::zero())?,
                replaced_where_defined(&formula, a, &inner, x)?,
            ]),
            and_(&[
                rl::lt(&inner, &Basic::zero())?,
                replaced_where_defined(&formula, a, &neg(&inner)?, x)?,
            ]),
        ]);
    }
}

/// `formula` with `value` for `atom`, each relation with the inequations of
/// its denominators in `x` which the replacement cancels: the relation is
/// not defined where they vanish (`x/Abs(x)` is `1` with `x` for `Abs(x)`,
/// `Abs(x - 1)/(x - 1)` is `1` with `x - 1`), and the other relations of a
/// disjunction still hold there (`_replaced_where_defined`).
fn replaced_where_defined(formula: &Basic, atom: &Basic, value: &Basic, x: &Basic) -> R {
    use crate::solvers::inequalities::denominators;
    let replacement: HashMap<Basic, Basic> = rule(&[(atom.clone(), value.clone())]);
    map_atoms(formula, &mut |rel| {
        let result: Basic = xreplace(rel, &replacement)?;
        if !rel.has(atom) {
            return Ok(result);
        }
        let after: Vec<Basic> = denominators(&result)?;
        let mut parts: Vec<Basic> = Vec::new();
        for d in denominators(rel)? {
            if !d.has(x) {
                continue;
            }
            let there: Basic = xreplace(&d, &replacement)?;
            if there.has(x) && !after.contains(&there) {
                parts.push(crate::core::relational::ne(&there, &Basic::zero())?);
            }
        }
        parts.push(result);
        Ok(crate::core::logic::and_(&parts))
    })
}

/// Whether `formula` has an exponential of `x` whose argument is not known to
/// be real for a real `x` (`_complex_exponential`).
pub(crate) fn complex_exponential(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    let real: Basic = dummy("x", &[(Predicate::real, true)]);
    for a in formula.atoms(Some(&|a: &Basic| is_function(a, &[Function::Exp]) && a.has(x))) {
        let argument: Basic = argument(&a);
        if argument.has(&Basic::atom(Head::ImaginaryUnit))
            && !yes(
                &xreplace(&argument, &rule(&[(x.clone(), real.clone())]))?,
                Predicate::extended_real,
            )
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `formula` has a trigonometric or hyperbolic function of `x` whose
/// argument is not known to be real for a real `x` (`cos(x + I)`)
/// (`_complex_argument`).
fn complex_argument(formula: &Basic, x: &Basic) -> PolyResult<bool> {
    let real: Basic = dummy("x", &[(Predicate::real, true)]);
    for a in formula.atoms(Some(&|a: &Basic| is_function(a, &PERIODIC_FUNCTIONS) && a.has(x))) {
        let u: Basic = argument(&a);
        if u.has(&Basic::imaginary_unit())
            && !yes(
                &xreplace(&u, &rule(&[(x.clone(), real.clone())]))?,
                Predicate::extended_real,
            )
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The real solutions of an equation with functions of arguments which are not
/// real for a real `x`: those of its real and imaginary parts together
/// (`cos(x + I) = cosh(1)` is `cos(x)*cosh(1) = cosh(1)` and `sin(x)*sinh(1) =
/// 0`); `None` for an inequality, which compares numbers that are not real, or
/// when the parts are not written without `re` and `im`
/// (`_by_real_and_imaginary_parts`).
fn by_real_and_imaginary_parts(
    formula: &Basic,
    x: &Basic,
    solver: Option<Solver>,
    decide: Option<Decider>,
    lambert: bool,
) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes as cx;
    if rel_op(formula) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let real: Basic = dummy(&symbol_name(x), &[(Predicate::real, true)]);
    let (_, l, r) = rel_parts(formula);
    let difference: Basic = expand(&xreplace(&sub(&l, &r)?, &rule(&[(x.clone(), real.clone())]))?)?;
    let (re, im): (Basic, Basic) = match cx::as_real_imag(&difference, true, None)? {
        Some(parts) => parts,
        None => (cx::re(&difference)?, cx::im(&difference)?),
    };
    let mut equations: Vec<Basic> = Vec::new();
    for part in [re, im] {
        if has_function(&part, &[Function::Re, Function::Im, Function::Arg])
            || part.free_symbols().iter().any(|s| *s != real)
        {
            return Ok(None);
        }
        equations.push(crate::core::relational::eq(&part, &Basic::zero())?);
    }
    let both: Basic = crate::core::logic::and_(&equations);
    match solve_transcendental_by_rule(&both, &real, solver, decide, lambert, None)? {
        None => Ok(None),
        Some(found) => xreplace(&found, &rule(&[(real, x.clone())])).map(Some),
    }
}

/// The real solutions of a transcendental formula in `x`, `None` when it
/// is not reducible to a polynomial one (`solve_transcendental` with its
/// default domain rule, `'formula'`).
pub fn solve_transcendental(
    formula: &Basic,
    x: &Basic,
    solver: Option<Solver>,
    decide: Option<Decider>,
    lambert: bool,
) -> PolyResult<Option<Basic>> {
    solve_transcendental_by_rule(formula, x, solver, decide, lambert, Some(DomainRule::Formula))
}

/// [`solve_transcendental`] with a domain rule: where a Boolean combination
/// holds when one of its relations is undefined
/// ([`crate::solvers::domainrule`]; the parameters are taken for real numbers
/// where their flags say so); `None` takes the formula as it is
/// (`solve_transcendental`).
///
/// The zeros of an equation at its poles are no solutions (`(1 -
/// cos(x)**2)/sin(x) = 0` has none, `0/0` being undefined); an equation in a
/// periodic or hyperbolic function of an argument which is not real for real
/// `x` (`cos(x + I) = cos(I)`) is solved by its real and imaginary parts, and
/// an inequality in one is not solved (sympy/sympy#32176 SS2, SS3;
/// docs/conventions.md, "Systems and single equations (SymPy #32176, group
/// B)").
pub fn solve_transcendental_by_rule(
    formula: &Basic,
    x: &Basic,
    solver: Option<Solver>,
    decide: Option<Decider>,
    lambert: bool,
    domain_rule: Option<DomainRule>,
) -> PolyResult<Option<Basic>> {
    if complex_exponential(formula, x)? {
        // (an exponential of an argument not real for real x, exp(I*x): periodic along the real line, where the
        // kernels here are taken for real exponentials, which lost the solutions 2*pi/3 + 2*pi*n and
        // -2*pi/3 + 2*pi*n of exp(I*x) + 1 + exp(-I*x) = 0)
        return Ok(None);
    }
    if complex_argument(formula, x)? {
        // (cos(x + I) = cos(I) was solved as if x + I were real: EmptySet, for the solutions 2*pi*k,
        // sympy/sympy#32176 SS3)
        return by_real_and_imaginary_parts(formula, x, solver, decide, lambert);
    }
    let real: std::collections::BTreeSet<Basic> = real_symbols(formula, x);
    if let Some(pieces) = pieces_by_domain_rule(formula, domain_rule, &real)? {
        // (the alternatives one by one, each read the same way by every path)
        let mut parts: Vec<Basic> = Vec::new();
        for piece in &pieces {
            match solve_transcendental_by_rule(piece, x, solver, decide, lambert, None)? {
                Some(part) => parts.push(part),
                None => return Ok(None),
            }
        }
        return Ok(Some(union(&parts)?));
    }
    let ctx = Context {
        solver,
        decide,
        depth: 0,
        lambert,
    };
    let mut found: Option<Basic> = with_real_sides(formula, x, &ctx)?;
    if found.is_none() {
        found = solve_transcendental_inner(formula, x, &ctx)?;
    }
    // (2*pi*k and 2*pi*k + pi as pi*k)
    found.map(|s| merged_deep(&s)).transpose()
}

/// [`merged_families`] of a union and of the sets under the conditions of its
/// members (`_merged_deep`).
fn merged_deep(s: &Basic) -> R {
    match s.head() {
        Head::ConditionSet => {
            crate::sets::conditionset::condition_set(&s.args()[0], &s.args()[1], &merged_deep(&s.args()[2])?)
        }
        Head::Union => {
            let members: Vec<Basic> = s.args().iter().map(merged_deep).collect::<PolyResult<_>>()?;
            merged_families(&union(&members)?)
        }
        _ => Ok(s.clone()),
    }
}

/// The real solutions of inequalities with expressions in real parameters
/// which are real numbers for some of their values only.
///
/// One side of `sqrt(x) > log(a)`, `log(x) < log(a)`, `sin(x) > sqrt(a)`: no
/// `x` solves them where it is not real, and where it is it stands for any
/// real number, for which the inequality is solved by cases. The cases are
/// written on the parameters (`log(a) >= 0` is `a >= 1`). A term beside the
/// unknown, as in `sqrt(x) - log(a) > 0`: the same where it is real, and
/// where it is not the `x` at which the imaginary parts cancel
/// ([`where_imaginary_parts_cancel`]: `log(x) - log(a) < 0` holds at `x =
/// -1`, `a = -2`). `None` for another formula: a conjunction of relations has
/// to hold altogether, a disjunction holds beside a side which is not real
/// (`_with_real_sides`).
fn with_real_sides(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let relations: Vec<Basic> = conjuncts_of(formula);
    // the sides and the real numbers which stand for them
    let mut stand_ins: Vec<(Basic, Basic)> = Vec::new();
    let mut replaced: Vec<Basic> = Vec::new();
    let mut mixed: bool = false;
    for part in &relations {
        if rel_op(part).is_none() {
            return Ok(None);
        }
        let (op, l, r) = rel_parts(part);
        let mut sides: [Basic; 2] = [l, r];
        if is_inequality(op) && sides[0].has(x) != sides[1].has(x) {
            let index: usize = usize::from(sides[0].has(x));
            sides[index] = standing(&sides[index], &mut stand_ins);
            let (beside, of_x) = crate::core::expr::as_independent(&sides[1 - index], x, true)?;
            let term: Basic = standing(&beside, &mut stand_ins);
            if term != beside {
                sides[1 - index] = add2(&of_x, &term)?;
                let real_x: Basic = dummy("x", &[(Predicate::real, true)]);
                mixed = mixed || !yes(&xreplace(&of_x, &rule(&[(x.clone(), real_x)]))?, Predicate::real);
            }
        }
        replaced.push(relation(op, &sides[0], &sides[1])?);
    }
    if stand_ins.is_empty() || (mixed && relations.len() > 1) {
        return Ok(None);
    }
    let mut pieces: Vec<Piece> = Vec::new();
    if mixed {
        let Some(cancelling) = where_imaginary_parts_cancel(&relations[0], x, ctx)? else {
            return Ok(None);
        };
        pieces.extend(cancelling);
    }
    let Some(solved) = solve_transcendental_inner(&crate::core::logic::and_(&replaced), x, ctx)? else {
        return Ok(None);
    };
    let back: HashMap<Basic, Basic> = stand_ins
        .iter()
        .map(|(side, symbol)| (symbol.clone(), side.clone()))
        .collect();
    let real: Vec<Basic> = stand_ins
        .iter()
        .map(|(side, _)| real_where(side))
        .collect::<PolyResult<_>>()?;
    let Some(mut found) = pieces_at_values(&solved, x, &back, &crate::core::logic::and_(&real))? else {
        return Ok(None);
    };
    found.extend(pieces);
    Ok(Some(assembled(merged_pieces(found)?, x, ctx)?))
}

/// The real number which stands for an expression in real parameters which is
/// real for some of their values only, `e` itself for another expression.
fn standing(e: &Basic, stand_ins: &mut Vec<(Basic, Basic)>) -> Basic {
    let symbols = e.free_symbols();
    if symbols.is_empty()
        || is(e, Predicate::real).is_some()
        || yes(e, Predicate::infinite)
        || !symbols.iter().all(|s| yes(s, Predicate::real))
    {
        return e.clone();
    }
    if let Some((_, symbol)) = stand_ins.iter().find(|(side, _)| side == e) {
        return symbol.clone();
    }
    let symbol: Basic = dummy("side", &[(Predicate::real, true)]);
    stand_ins.push((e.clone(), symbol.clone()));
    symbol
}

/// `e.has(re, im, arg, atan2)`.
fn on_real_and_imaginary_parts(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| is_function(n, &[Function::Re, Function::Im, Function::Arg, Function::Atan2]))
}

/// A set solved with real symbols for functions of the parameters as sets
/// under conditions on the parameters, the symbols replaced by their values
/// `back`, which are real numbers `under` a condition (`_pieces_at_values`).
fn pieces_at_values(
    solved: &Basic,
    x: &Basic,
    back: &HashMap<Basic, Basic>,
    under: &Basic,
) -> PolyResult<Option<Vec<Piece>>> {
    let written_back = || -> PolyResult<Option<Vec<Piece>>> {
        let mut pieces: Vec<Piece> = Vec::new();
        for member in union_members(solved) {
            let mut members: Basic = member;
            let mut on_parameters: Vec<Basic> = Vec::new();
            let mut of_x: Vec<Basic> = Vec::new();
            if is_condition_set(members.head()) && members.args()[0] == *x {
                for c in conjuncts_of(&members.args()[1]) {
                    if c.free_symbols().contains(x) {
                        of_x.push(c);
                    } else {
                        on_parameters.push(c);
                    }
                }
                members = members.args()[2].clone();
            }
            if has_head(&members, is_condition_set) || of_x.iter().any(|c| matches!(c.head(), Head::Or)) {
                return Ok(None);
            }
            // (the order of the ends while they are real symbols: (-oo, 0) and (-exp(s), oo))
            let cases: Vec<Piece> = if matches!(members.head(), Head::Intersection) {
                interval_cases(&members)?
            } else {
                vec![(true_(), members)]
            };
            for (where_, part) in cases {
                let mut statements: Vec<Basic> = Vec::new();
                for c in on_parameters.iter().cloned().chain(conjuncts_of(&where_)) {
                    statements.push(value_statement(&c, back, under)?);
                }
                // (real numbers where the condition holds: sqrt(a) - log(1 - a) > 0 under (a >= 0) & (a < 1) as it
                // is, and not with the real and imaginary parts of its terms)
                let mut kept: Vec<Basic> = Vec::new();
                let mut others: Vec<Basic> = vec![under.clone()];
                let plain: bool = !on_real_and_imaginary_parts(under);
                for c in statements {
                    if plain && on_real_and_imaginary_parts(&parameter_condition(&c)?) {
                        kept.push(c);
                    } else {
                        others.push(c);
                    }
                }
                let condition: Basic = parameter_condition(&crate::core::logic::and_(&others))?;
                let mut part: Basic = xreplace(&part, back)?;
                if !of_x.is_empty() {
                    // (the arcs of a periodic inequality)
                    let on_arc: Vec<Basic> = of_x.iter().map(|c| xreplace(c, back)).collect::<PolyResult<_>>()?;
                    part = crate::sets::conditionset::condition_set(x, &crate::core::logic::and_(&on_arc), &part)?;
                }
                for c in alternatives(&condition) {
                    if !is_false(&c) {
                        let mut all: Vec<Basic> = vec![c];
                        all.extend(kept.iter().cloned());
                        pieces.push((crate::core::logic::and_(&all), part.clone()));
                    }
                }
            }
        }
        Ok(Some(pieces))
    };
    match written_back() {
        // (an inequality of a number which is not real)
        Err(PolyError::Type(_)) => Ok(None),
        other => other,
    }
}

/// A condition on real symbols at their values: `s >= 0` for `s = sqrt(a) +
/// log(a)`, which increases on `a > 0`, is `a >= exp(-2*LambertW(1/2))` (it
/// was written with `atan2(im(a), re(a))`) (`_value_statement`).
fn value_statement(condition: &Basic, back: &HashMap<Basic, Basic>, under: &Basic) -> R {
    map_atoms(condition, &mut |c: &Basic| -> R {
        let (op, l, r) = rel_parts(c);
        let at: Basic = relation(op, &xreplace(&l, back)?, &xreplace(&r, back)?)?;
        if rel_op(&at).is_some_and(is_inequality) {
            if let Some(monotone) = monotone_statement(&at, under)? {
                return Ok(monotone);
            }
        }
        Ok(at)
    })
}

/// A formula solved without a solver and a decider, within the time limit of
/// the settings.
fn solved_alone(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let ctx = Context {
        solver: None,
        decide: None,
        depth: 0,
        lambert: true,
    };
    let limit: Option<f64> = crate::settings::settings().timeout;
    Ok(crate::timeout::attempt_within(limit, || solve_transcendental_inner(formula, x, &ctx))?.flatten())
}

/// A rational exponent which is no integer.
fn fractional_exponent(e: &Basic) -> bool {
    e.as_rational().is_some() && !e.is_integer_value()
}

/// An inequality between a sum of at least two logarithms, roots and
/// multiples of one real parameter, all increasing or all decreasing in it,
/// and a number, as a bound of the parameter: the one zero of the difference.
/// `None` for another one, or where the zero is not found or is not in the
/// region `under`, where the terms are real (`_monotone_statement`).
fn monotone_statement(relation_: &Basic, under: &Basic) -> PolyResult<Option<Basic>> {
    let (op, l, r) = rel_parts(relation_);
    let difference: Basic = expand(&sub(&l, &r)?)?;
    let symbols: Vec<Basic> = difference.free_symbols().into_iter().filter(is_symbol_like).collect();
    let [parameter] = symbols.as_slice() else {
        return Ok(None);
    };
    if !yes(parameter, Predicate::real) {
        return Ok(None);
    }
    let mut directions: Vec<bool> = Vec::new();
    for term in terms_of(&difference) {
        if !term.has(parameter) {
            if !yes(&term, Predicate::real) {
                return Ok(None);
            }
            continue;
        }
        let (factor, kernel) = crate::core::expr::as_independent(&term, parameter, false)?;
        let (mut argument_, mut rising): (Basic, bool) = (kernel.clone(), true);
        if is_function(&kernel, &[Function::Log]) {
            argument_ = kernel.args()[0].clone();
        } else if kernel.is_pow() && fractional_exponent(&kernel.args()[1]) {
            argument_ = kernel.args()[0].clone();
            rising = yes(&kernel.args()[1], Predicate::positive);
        }
        let slope: Basic = crate::core::function::derivative(&argument_, parameter)?;
        if slope.has(parameter)
            || !yes(&slope, Predicate::real)
            || !yes(&factor, Predicate::real)
            || is(&slope, Predicate::zero) != Some(false)
            || is(&factor, Predicate::zero) != Some(false)
        {
            return Ok(None);
        }
        let (Some(up), Some(positive)) = (is(&slope, Predicate::positive), is(&factor, Predicate::positive)) else {
            return Ok(None);
        };
        // (the chained comparison of Python: both equal)
        directions.push(up == positive && positive == rising);
    }
    if directions.len() < 2 || directions.iter().any(|d| *d != directions[0]) {
        return Ok(None);
    }
    let at_zero: Basic = crate::core::relational::eq(&difference, &Basic::zero())?;
    let Some(zeros) = solved_alone(&at_zero, parameter)? else {
        return Ok(None);
    };
    if !matches!(zeros.head(), Head::FiniteSet) || zeros.args().len() != 1 {
        return Ok(None);
    }
    let zero: Basic = zeros.args()[0].clone();
    if !zero.free_symbols().is_empty() {
        return Ok(None);
    }
    let Some((value, imaginary)) = crate::numeric::reliable_complex(&zero, 30, &[]) else {
        return Ok(None);
    };
    if imaginary != 0.0 {
        return Ok(None);
    }
    let Ok(value) = Rat::try_from(value) else {
        return Ok(None);
    };
    let at_value: Basic = Basic::rational(numer(&value), denom(&value))?;
    if !is_true(&xreplace(under, &rule(&[(parameter.clone(), at_value)]))?) {
        return Ok(None);
    }
    let op: RelOp = if directions[0] { op } else { flipped(op) };
    Ok(Some(relation(op, parameter, &zero)?))
}

/// Expressions in real parameters on a region of them: the region, their real
/// and their imaginary parts there (`_Parts`).
type Parts = (Basic, Vec<(Basic, Basic)>);

/// The real and imaginary parts of expressions which are polynomials in the
/// logarithms and roots of real expressions `w` in the parameters, on the
/// regions given by the signs of the `w`: `log(w)` is `log(-w) + I*pi` and
/// `w**p` is `(-w)**p*(cos(pi*p) + I*sin(pi*p))` for `w < 0`. `None` for other
/// expressions (`_real_and_imaginary_parts`).
fn real_and_imaginary_parts(expressions: &[Basic]) -> PolyResult<Option<Vec<Parts>>> {
    use crate::core::relational as rl;
    let is_log = |k: &Basic| is_function(k, &[Function::Log]);
    let mut kernels_: Vec<Basic> = Vec::new();
    for e in expressions {
        let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| is_function(n, &[Function::Log]) || n.is_pow()));
        nodes.sort_by_cached_key(|n| n.to_string());
        for node in nodes {
            if !node.free_symbols().is_empty()
                && !kernels_.contains(&node)
                && (is_log(&node) || !yes(&node.args()[1], Predicate::integer))
            {
                kernels_.push(node);
            }
        }
    }
    let mut arguments: Vec<Basic> = Vec::new();
    for kernel in &kernels_ {
        let argument_: &Basic = &kernel.args()[0];
        if !yes(argument_, Predicate::real) || (kernel.is_pow() && kernel.args()[1].as_rational().is_none()) {
            return Ok(None);
        }
        if !arguments.contains(argument_) {
            arguments.push(argument_.clone());
        }
    }
    if kernels_.is_empty() || arguments.len() > 3 {
        return Ok(None);
    }
    let plain: Vec<Basic> = kernels_
        .iter()
        .map(|_| dummy("kernel", &[(Predicate::real, true)]))
        .collect();
    let symbols: HashMap<Basic, Basic> = kernels_.iter().cloned().zip(plain.iter().cloned()).collect();
    let mut abstracted: Vec<Basic> = Vec::new();
    for e in expressions {
        let written: Basic = xreplace(e, &symbols)?;
        if !yes(&written, Predicate::real) || !is_polynomial_in_all(&written, &plain) {
            return Ok(None);
        }
        abstracted.push(written);
    }
    let mut found: Vec<Parts> = Vec::new();
    for number in 0..1usize << arguments.len() {
        let negative = |argument_: &Basic| -> bool {
            arguments
                .iter()
                .position(|a| a == argument_)
                .is_some_and(|index| number >> index & 1 == 1)
        };
        let mut signs: Vec<Basic> = Vec::new();
        for argument_ in &arguments {
            let not_at_zero: bool = kernels_.iter().any(|k| {
                k.args()[0] == *argument_ && (is_log(k) || (k.is_pow() && yes(&k.args()[1], Predicate::negative)))
            });
            signs.push(if negative(argument_) {
                rl::lt(argument_, &Basic::zero())?
            } else if not_at_zero {
                rl::gt(argument_, &Basic::zero())?
            } else {
                rl::ge(argument_, &Basic::zero())?
            });
        }
        let mut parts: Vec<(Basic, Basic)> = Vec::new();
        for kernel in &kernels_ {
            let argument_: &Basic = &kernel.args()[0];
            parts.push(if !negative(argument_) {
                (kernel.clone(), Basic::zero())
            } else if kernel.is_pow() {
                let exponent: &Basic = &kernel.args()[1];
                let size: Basic = pow(&neg(argument_)?, exponent)?;
                let turn: Basic = mul2(&Basic::pi(), exponent)?;
                (mul2(&size, &cos(&turn)?)?, mul2(&size, &sin(&turn)?)?)
            } else {
                (log(&neg(argument_)?)?, Basic::pi())
            });
        }
        let region: Basic = crate::core::logic::and_(&signs);
        if is_false(&region) {
            continue;
        }
        let imaginary_unit: Basic = Basic::imaginary_unit();
        let mut both: Vec<(Basic, Basic)> = Vec::new();
        for e in &abstracted {
            let mut split: HashMap<Basic, Basic> = HashMap::new();
            let mut values: HashMap<Basic, Basic> = HashMap::new();
            for (s, (real, imaginary)) in plain.iter().zip(&parts) {
                let first: Basic = dummy("re", &[(Predicate::real, true)]);
                let second: Basic = dummy("im", &[(Predicate::real, true)]);
                split.insert(s.clone(), add2(&first, &mul2(&imaginary_unit, &second)?)?);
                values.insert(first, real.clone());
                values.insert(second, imaginary.clone());
            }
            let whole: Basic = expand(&xreplace(e, &split)?)?;
            let of_i: Basic = crate::core::expr::coeff(&whole, &imaginary_unit)?;
            let rest: Basic = expand(&sub(&whole, &mul2(&imaginary_unit, &of_i)?)?)?;
            both.push((xreplace(&rest, &values)?, xreplace(&of_i, &values)?));
        }
        found.push((region, both));
    }
    Ok(Some(found))
}

/// The condition on one real parameter that `e` is 0 in a `region`, where the
/// logarithms and roots in it are real: `false` where its terms have one
/// sign, the values of the parameter otherwise; `None` when they are not
/// found (`_vanishing`).
fn vanishing(e: &Basic, region: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::logic::{and_, or_};
    if *e == Basic::zero() {
        return Ok(Some(region.clone()));
    }
    let nonzero = |e: &Basic| is(e, Predicate::zero) == Some(false);
    if e.free_symbols().is_empty() {
        return Ok(if nonzero(e) { Some(false_()) } else { None });
    }
    let positive: HashMap<Basic, Basic> = e
        .atoms(Some(&|n: &Basic| {
            n.is_pow() && !n.free_symbols().is_empty() && !yes(&n.args()[1], Predicate::integer)
        }))
        .into_iter()
        .map(|root| (root, dummy("root", &[(Predicate::positive, true)])))
        .collect();
    if nonzero(&xreplace(e, &positive)?) {
        return Ok(Some(false_()));
    }
    let symbols: Vec<Basic> = e.free_symbols().into_iter().filter(is_symbol_like).collect();
    let [parameter] = symbols.as_slice() else {
        return Ok(None);
    };
    if !yes(parameter, Predicate::real) {
        return Ok(None);
    }
    let at_zero: Basic = crate::core::relational::eq(e, &Basic::zero())?;
    let solved: Option<Basic> = match solved_alone(&and_(&[region.clone(), at_zero.clone()]), parameter)? {
        Some(solved) => Some(solved),
        None => solved_alone(&at_zero, parameter)?,
    };
    let Some(solved) = solved else { return Ok(None) };
    if matches!(solved.head(), Head::EmptySet) {
        return Ok(Some(false_()));
    }
    if !matches!(solved.head(), Head::FiniteSet) {
        return Ok(None);
    }
    let mut cases: Vec<Basic> = Vec::new();
    for value in solved.args() {
        cases.push(and_(&[
            xreplace(region, &rule(&[(parameter.clone(), value.clone())]))?,
            crate::core::relational::eq(parameter, value)?,
        ]));
    }
    Ok(Some(or_(&cases)))
}

/// The condition on real parameters that `e` is a real number: for several
/// logarithms and roots by the regions where the imaginary parts vanish (`a >
/// 0` for `sqrt(a) + log(a)`, which is `log(-a) + I*(pi + sqrt(-a))` for `a <
/// 0`) (`_real_where`).
fn real_where(e: &Basic) -> R {
    let stated: Basic = super::solvers::sign_statement(e, super::solvers::SignOp::Real)?;
    let explicit: bool = !stated
        .preorder()
        .iter()
        .any(|n| is_function(n, &[Function::Re, Function::Im, Function::Arg]));
    if explicit {
        return Ok(stated);
    }
    let Some(cases) = real_and_imaginary_parts(std::slice::from_ref(e))? else {
        return Ok(stated);
    };
    let mut found: Vec<Basic> = Vec::new();
    for (region, parts) in cases {
        let Some(where_) = vanishing(&parts[0].1, &region)? else {
            return Ok(stated);
        };
        found.push(where_);
    }
    parameter_condition(&crate::core::logic::or_(&found))
}

/// The slope and the value at 0 of an expression linear in `x`, `None` for
/// another one or a slope which is not a real number.
fn real_line(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(line) = coefficients(u, x)? else {
        return Ok(None);
    };
    if line.iter().any(|(k, _)| !(0..=1).contains(k)) {
        return Ok(None);
    }
    let Some(slope) = coefficient_at(&line, 1).cloned() else {
        return Ok(None);
    };
    let shift: Basic = coefficient_at(&line, 0).cloned().unwrap_or_else(Basic::zero);
    if !crate::core::assumptions::is_number(&slope) || !yes(&slope, Predicate::real) || !yes(&shift, Predicate::real) {
        return Ok(None);
    }
    Ok(Some((slope, shift)))
}

/// Whether `e` is a real number other than 0.
fn nonzero_real_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e) && yes(e, Predicate::real) && is(e, Predicate::zero) == Some(false)
}

/// The real `x` at which an inequality `k*f(u) + g op h` holds, `f` a
/// logarithm or a root of `u` linear in `x` and `g`, `h` expressions in real
/// parameters, where `f(u)` and `g` are not real and their sum is: `log(x) -
/// log(a) < 0` is `log(-x) < log(-a)` for `x < 0`, `a < 0`; `sqrt(x) - log(a)
/// > 0` has the solution `x = -pi**2` for `-1 < a < 0`. `None` for another
/// inequality (`_where_imaginary_parts_cancel`).
fn where_imaginary_parts_cancel(relation_: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Vec<Piece>>> {
    use super::solvers::{sign_statement, SignOp};
    use crate::core::logic::and_;
    if rel_op(relation_).is_none() {
        return Ok(None);
    }
    let (mut op, mut lhs, mut rhs) = rel_parts(relation_);
    if rhs.has(x) {
        (lhs, rhs) = (rhs, lhs);
        op = flipped(op);
    }
    if rhs.has(x) {
        return Ok(None);
    }
    let (beside, of_x) = crate::core::expr::as_independent(&lhs, x, true)?;
    let (factor, kernel) = crate::core::expr::as_independent(&of_x, x, false)?;
    let logarithm: bool = is_function(&kernel, &[Function::Log]);
    if !nonzero_real_number(&factor) || !(logarithm || (kernel.is_pow() && fractional_exponent(&kernel.args()[1]))) {
        return Ok(None);
    }
    let u: &Basic = &kernel.args()[0];
    let Some((slope, shift)) = real_line(u, x)? else {
        return Ok(None);
    };
    let Some(cases) = real_and_imaginary_parts(&[beside, rhs])? else {
        return Ok(None);
    };
    let mut found: Vec<Piece> = Vec::new();
    for (region, parts) in cases {
        let (real, imaginary) = &parts[0];
        let (real_side, imaginary_side) = &parts[1];
        // (f(u) has an imaginary part which is not 0 for every u < 0)
        let Some(mut where_) = vanishing(imaginary_side, &region)? else {
            return Ok(None);
        };
        if is_false(&where_) || *imaginary == Basic::zero() {
            continue;
        }
        let rest: Basic = sub(real, real_side)?;
        if logarithm {
            let Some(cancelled) = vanishing(&add2(&mul2(&factor, &Basic::pi())?, imaginary)?, &region)? else {
                return Ok(None);
            };
            where_ = and_(&[where_, cancelled]);
            if is_false(&where_) {
                continue;
            }
            let mut back: HashMap<Basic, Basic> = HashMap::new();
            let mut beside_x: Basic = rest.clone();
            if !rest.free_symbols().is_empty() {
                beside_x = dummy("side", &[(Predicate::real, true)]);
                back.insert(beside_x.clone(), rest);
            }
            let whole: Basic = add2(&mul2(&factor, &log(&neg(u)?)?)?, &beside_x)?;
            let inequality: Basic = relation(op, &whole, &Basic::zero())?;
            let Some(solved) = solve_transcendental_inner(&inequality, x, &ctx.deeper())? else {
                return Ok(None);
            };
            let Some(pieces) = pieces_at_values(&solved, x, &back, &where_)? else {
                return Ok(None);
            };
            found.extend(pieces);
            continue;
        }
        let exponent: &Basic = &kernel.args()[1];
        let turn: Basic = mul2(&Basic::pi(), exponent)?;
        // (-u)**p
        let size: Basic = div(&neg(imaginary)?, &mul2(&factor, &sin(&turn)?)?)?;
        let at: Basic = pow(&size, &div(&Basic::one(), exponent)?)?;
        let point: Basic = expand(&div(&sub(&neg(&at)?, &shift)?, &slope)?)?;
        let whole: Basic = expand(&add2(&mul2(&mul2(&factor, &size)?, &cos(&turn)?)?, &rest)?)?;
        let Some(sign) = SignOp::of(op) else { return Ok(None) };
        let condition: Basic = parameter_condition(&and_(&[
            where_,
            sign_statement(&size, SignOp::Gt)?,
            sign_statement(&whole, sign)?,
        ]))?;
        for c in alternatives(&condition) {
            if !is_false(&c) {
                found.push((c, finite_set(std::slice::from_ref(&point))));
            }
        }
    }
    Ok(Some(found))
}

/// The real solutions of an inequality between a sine, a cosine, a tangent or
/// a cotangent of `m*x + b` and a real expression `c` in the parameters: an
/// arc of the period, between the two angles at which the function is `c`,
/// for the `c` in its range, everything or nothing for the others. The arc is
/// written with the residue of `x` from its beginning (`0 < Mod(x - asin(c),
/// 2*pi) < pi - 2*asin(c)` for `sin(x) > c`, `-1 <= c < 1`). `None` for
/// another formula. (`sin(x) > r` was `ConditionSet(x, r < sin(x), Reals)`.)
/// (`_trigonometric_inequality`)
fn trigonometric_inequality(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::logic::and_;
    use crate::core::relational::{ge, gt, le, lt};
    use crate::functions::elementary::inverse::{acos, asin};
    if !rel_op(formula).is_some_and(is_inequality) {
        return Ok(None);
    }
    let (op, l, r) = rel_parts(formula);
    let difference: Basic = sub(&l, &r)?;
    let wanted: [Function; 4] = [Function::Sin, Function::Cos, Function::Tan, Function::Cot];
    let functions: Vec<Basic> = difference
        .atoms(Some(&|n: &Basic| is_function(n, &wanted)))
        .into_iter()
        .filter(|f| f.has(x))
        .collect();
    let [function] = functions.as_slice() else {
        return Ok(None);
    };
    let t: Basic = dummy("t", &[(Predicate::real, true)]);
    let linear = coefficients(&xreplace(&difference, &rule(&[(function.clone(), t.clone())]))?, &t)?;
    let Some(linear) = linear.filter(|cs| cs.len() == 2) else {
        return Ok(None);
    };
    let (Some(constant), Some(factor)) = (coefficient_at(&linear, 0), coefficient_at(&linear, 1)) else {
        return Ok(None);
    };
    let Some((slope, shift)) = real_line(&function.args()[0], x)? else {
        return Ok(None);
    };
    if !nonzero_real_number(factor) || is(&slope, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let c: Basic = expand(&div(&neg(constant)?, factor)?)?;
    if c.free_symbols().is_empty() || c.has(x) || !yes(&c, Predicate::real) {
        return Ok(None);
    }
    let op: RelOp = if yes(factor, Predicate::positive) {
        op
    } else {
        flipped(op)
    };
    let above: bool = matches!(op, RelOp::Gt | RelOp::Ge);
    let strict: bool = matches!(op, RelOp::Gt | RelOp::Lt);
    let pi: Basic = Basic::pi();
    let two: Basic = int(2);
    let half_pi: Basic = div(&pi, &two)?;
    let bounded: bool = is_function(function, &[Function::Sin, Function::Cos]);
    let mut period: Basic = if bounded { mul2(&two, &pi)? } else { pi.clone() };
    let (mut left_open, mut right_open): (bool, bool) = (strict, strict);
    let mut pieces: Vec<Piece> = Vec::new();
    let mut arc: Basic = true_();
    let (start, mut length): (Basic, Basic);
    if bounded {
        if is_function(function, &[Function::Sin]) {
            let angle: Basic = asin(&c)?;
            let double: Basic = mul2(&two, &angle)?;
            (start, length) = if above {
                (angle, sub(&pi, &double)?)
            } else {
                (sub(&pi, &angle)?, add2(&pi, &double)?)
            };
        } else {
            let angle: Basic = acos(&c)?;
            let double: Basic = mul2(&two, &angle)?;
            (start, length) = if above {
                (neg(&angle)?, double)
            } else {
                (angle, sub(&period, &double)?)
            };
        }
        let (low, high): (Basic, Basic) = (int(-1), int(1));
        // (the end of the range at which the inequality holds at one angle, or everywhere but there)
        let everywhere: Basic = match (above, strict) {
            (true, true) => lt(&c, &low)?,
            (true, false) => le(&c, &low)?,
            (false, true) => gt(&c, &high)?,
            (false, false) => ge(&c, &high)?,
        };
        arc = if above == strict {
            and_(&[ge(&c, &low)?, lt(&c, &high)?])
        } else {
            and_(&[gt(&c, &low)?, le(&c, &high)?])
        };
        pieces.push((everywhere, crate::sets::sets::reals()));
    } else {
        let angle: Basic = atan(&c)?;
        let (below_angle, above_angle): (Basic, Basic) = (add2(&angle, &half_pi)?, sub(&half_pi, &angle)?);
        if is_function(function, &[Function::Tan]) {
            (start, length) = if above {
                (angle, above_angle)
            } else {
                (half_pi, below_angle)
            };
            (left_open, right_open) = if above { (strict, true) } else { (true, strict) };
        } else {
            (start, length) = if above {
                (Basic::zero(), above_angle)
            } else {
                (above_angle, below_angle)
            };
            (left_open, right_open) = if above { (true, strict) } else { (strict, true) };
        }
    }
    let mut residue: Basic = sub(&function.args()[0], &start)?;
    if yes(&slope, Predicate::positive) {
        residue = add2(x, &expand(&div(&sub(&shift, &start)?, &slope)?)?)?;
        period = div(&period, &slope)?;
        length = expand(&div(&length, &slope)?)?;
    }
    let within_arc: Basic = crate::sets::sets::contains(
        &interval(&Basic::zero(), &length, left_open, right_open)?,
        &crate::core::modulo::modulo(&residue, &period)?,
    )?;
    let on_arc: Basic = crate::sets::conditionset::condition_set(x, &within_arc, &crate::sets::sets::reals())?;
    pieces.push((arc, on_arc));
    let mut written: Vec<Piece> = Vec::new();
    for (condition, members) in pieces {
        written.push((parameter_condition(&condition)?, members));
    }
    Ok(Some(decided_pieces(written, x, ctx)?))
}

/// The members of a union, the set itself otherwise.
fn union_members(s: &Basic) -> Vec<Basic> {
    if matches!(s.head(), Head::Union) {
        s.args().to_vec()
    } else {
        vec![s.clone()]
    }
}

/// A formula rational in `x` with rational coefficients as a polynomial
/// one (`_cleared`).
fn cleared(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let rational = |e: &Basic| -> PolyResult<bool> {
        Ok(matches!(coefficients(e, x)?, Some(cs) if cs.iter().all(|(_, c)| yes(c, Predicate::rational))))
    };
    let mut rep: HashMap<Basic, Basic> = HashMap::new();
    for atom in atoms(formula) {
        let (op, l, r) = rel_parts(&atom);
        let difference: Basic = sub(&l, &r)?;
        let (numerator, denominator) =
            crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(&difference, false, true)?)?;
        if !rational(&numerator)? || !rational(&denominator)? {
            return Ok(None);
        }
        let mut parts: Vec<Basic> = vec![relation(
            op,
            &expand(&mul2(&numerator, &denominator)?)?,
            &Basic::zero(),
        )?];
        // the denominators which together cancelled (x - 1 in
        // (2*x - 2)/(x - 1)) vanish where the relation is not defined, and
        // so does the one left
        for d in crate::solvers::inequalities::denominators(&difference)? {
            if !d.has(x) {
                continue;
            }
            if !rational(&d)? {
                return Ok(None);
            }
            parts.push(crate::core::relational::ne(&d, &Basic::zero())?);
        }
        if denominator.has(x) {
            parts.push(crate::core::relational::ne(&denominator, &Basic::zero())?);
        }
        rep.insert(atom, crate::core::logic::and_(&parts));
    }
    Ok(Some(xreplace(formula, &rep)?))
}

/// A rational point inside an interval with exact ends (`_sample_point`).
fn sample_point(piece: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::integers::{ceiling, floor};
    let (start, end, _, _) = interval_parts(piece);
    let (below, above) = (yes(&start, Predicate::infinite), yes(&end, Predicate::infinite));
    if below && above {
        return Ok(Some(Basic::zero()));
    }
    if below {
        return sub(&floor(&end)?, &int(1)).map(Some);
    }
    if above {
        return add2(&ceiling(&start)?, &int(1)).map(Some);
    }
    crate::solvers::isolation::point_between(&start, &end)
}

/// Whether the number is zero: proved zero, or of a certified sign
/// (`_vanishes`).
fn vanishes(value: &Basic) -> PolyResult<Option<bool>> {
    if crate::numeric::proved_zero(value) {
        return Ok(Some(true));
    }
    Ok(crate::assumptions::analysis::certified_sign(value)?.map(|sign| sign == 0))
}

/// `f` with the value `v` for `x`, evaluated.
fn at_value(f: &Basic, x: &Basic, v: &Basic) -> R {
    xreplace(f, &rule(&[(x.clone(), v.clone())]))
}

/// The numerator and the denominator of `e` over a common denominator.
fn over_common_denominator(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(e, false, true)?)
}

/// The difference `f = lhs - rhs` of an equation whose only symbol is `x`.
fn equation_in_x_alone(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let free = formula.free_symbols();
    if rel_op(formula) != Some(RelOp::Eq) || free.len() != 1 || !free.contains(x) {
        return Ok(None);
    }
    sub(&formula.args()[0], &formula.args()[1]).map(Some)
}

/// The real solutions of an equation `f = 0` without parameters whose
/// derivative is zero (`asin(x) + acos(x) = pi/2`: left unsolved): `f` is
/// constant on each interval of its domain, so that the solutions are the
/// intervals at a point of which `f` is zero (its value decided exactly), and
/// the ends of the domain which belong to it where `f` is zero there. `None`
/// for another equation, or when a value is not decided (`_constant_function`).
fn constant_function(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let Some(f) = equation_in_x_alone(formula, x)? else {
        return Ok(None);
    };
    let zero: Basic = Basic::zero();
    let derivative: Basic = crate::core::function::derivative(&f, x)?;
    if derivative != zero
        && cancel(&crate::polys::rationaltools::together(
            &expand(&derivative)?,
            false,
            true,
        )?)? != zero
    {
        return Ok(None);
    }
    let Some(domain) = where_defined(crate::sets::sets::reals(), formula, x, ctx)? else {
        return Ok(None);
    };
    let mut members: Vec<Basic> = Vec::new();
    for piece in union_members(&domain) {
        if matches!(piece.head(), Head::FiniteSet) {
            let mut kept: Vec<Basic> = Vec::new();
            for point in piece.args() {
                match vanishes(&at_value(&f, x, point)?)? {
                    None => return Ok(None),
                    Some(true) => kept.push(point.clone()),
                    Some(false) => {}
                }
            }
            members.push(finite_set(&kept));
            continue;
        }
        if !matches!(piece.head(), Head::Interval | Head::Reals) {
            return Ok(None);
        }
        let Some(sample) = sample_point(&piece)? else {
            return Ok(None);
        };
        match vanishes(&at_value(&f, x, &sample)?)? {
            None => return Ok(None),
            Some(true) => members.push(piece),
            Some(false) => {}
        }
    }
    Ok(Some(union(&members)?))
}

/// The real solutions of `f = 0` for an `f` without parameters which is a sum
/// of integer multiples of inverse sines, cosines, tangents and cotangents of
/// algebraic functions of `x` and a constant (`atan(x) + atan(2*x) = pi/4`: a
/// numerical root): `f` is an integer multiple of `pi` where `sin(f)`, an
/// algebraic function of `x` by the addition formulas, is zero, and that
/// multiple is 0 where a numerical value of `f` is less than `pi/2` (a
/// rounding error cannot change an integer multiple of `pi` so). `None` for
/// another equation, when `sin(f) = 0` is not solved in finitely many points,
/// or when a value is not decided (`_inverse_trigonometric`).
fn inverse_trigonometric(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    use crate::core::relational::eq;
    const INVERSES: [Function; 4] = [Function::Asin, Function::Acos, Function::Atan, Function::Acot];
    if ctx.depth > 3 {
        return Ok(None);
    }
    let Some(f) = equation_in_x_alone(formula, x)? else {
        return Ok(None);
    };
    let kernels: Vec<Basic> = f.atoms(Some(&|a: &Basic| is_function(a, &INVERSES) && a.has(x)));
    if kernels.is_empty()
        || kernels
            .iter()
            .any(|k| polynomial_like(&k.args()[0], std::slice::from_ref(x), PolynomialKind::Algebraic) != Some(true))
    {
        return Ok(None);
    }
    let stands: Vec<Basic> = kernels.iter().map(|_| dummy("t", &[])).collect();
    let g: Basic = xreplace(&f, &kernels.iter().cloned().zip(stands.iter().cloned()).collect())?;
    if g.has(x) {
        return Ok(None);
    }
    for t in &stands {
        if !is_integer_linear(&g, t)? {
            return Ok(None);
        }
    }
    let sine: Basic = cancel(&crate::integrals::risch::risch::expand_trig(&sin(&f)?)?)?;
    if has_function(
        &sine,
        &[
            Function::Sin,
            Function::Cos,
            Function::Tan,
            Function::Cot,
            Function::Asin,
            Function::Acos,
            Function::Atan,
            Function::Acot,
        ],
    ) {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let is_finite = |s: &Basic| matches!(s.head(), Head::FiniteSet);
    let (candidates, exact): (Basic, bool) = match solve_real(&eq(&sine, &zero)?, x, &ctx.deeper())?.filter(is_finite) {
        Some(found) => (found, true),
        None => {
            // (the zeros of sin(f) among those of a polynomial without the square roots, then checked:
            // asin(2*x) = acos(x))
            let Some(norm) = radical_norm(&sine, x)?.filter(|n| *n != zero) else {
                return Ok(None);
            };
            match solve_real(&eq(&norm, &zero)?, x, &ctx.deeper())?.filter(is_finite) {
                Some(found) => (found, false),
                None => return Ok(None),
            }
        }
    };
    let bound: Rat = rat(3, 2);
    let mut roots: Vec<Basic> = Vec::new();
    for c in candidates.args() {
        if !exact {
            // outside the domain, or a zero of a conjugate only
            let at: Basic = at_value(&sine, x, c)?;
            if is(&at, Predicate::real) == Some(false) || vanishes(&at)? != Some(true) {
                continue;
            }
        }
        let Some(value) = reliable_fraction(&at_value(&f, x, c)?, 30) else {
            return Ok(None);
        };
        let size: Rat = absolute(&value);
        if size < bound {
            roots.push(c.clone());
        } else if size == bound {
            return Ok(None);
        }
    }
    where_defined(finite_set(&roots), formula, x, ctx)
}

/// A polynomial in `x` which is zero where the rational function `e` of `x` and
/// square roots `sqrt(R)` of polynomials is: the resultants of its numerator
/// with `s**2 - R` in the symbols `s` standing for the roots. `None` for
/// another expression (`_radical_norm`).
fn radical_norm(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let half_power = |p: &Basic| {
        p.is_pow()
            && p.args()[1]
                .as_rational()
                .is_some_and(|r| p.args()[1].is_rational_class() && denom(r) == Int::from(2u8))
    };
    let mut bases: Vec<Basic> = Vec::new();
    for p in e.atoms(Some(&|p: &Basic| half_power(p) && p.has(x))) {
        if !bases.contains(&p.args()[0]) {
            bases.push(p.args()[0].clone());
        }
    }
    if bases.is_empty() || bases.len() > 4 || bases.iter().any(|b| !is_polynomial_in(b, x)) {
        return Ok(None);
    }
    let stands: Vec<Basic> = bases.iter().map(|_| dummy("s", &[])).collect();
    let replaced: Basic = crate::core::function::replace_where(
        e,
        &|p: &Basic| half_power(p) && bases.contains(&p.args()[0]),
        &|p: &Basic| {
            let index: Option<usize> = bases.iter().position(|b| *b == p.args()[0]);
            match (index, p.args()[1].as_rational()) {
                (Some(i), Some(r)) => pow(&stands[i], &Basic::integer(numer(r))),
                _ => Err(PolyError::Type(format!("expected a power, got {}", p))),
            }
        },
    )?;
    let (numerator, _) = over_common_denominator(&replaced)?;
    let mut norm: Basic = expand(&numerator)?;
    let mut generators: Vec<Basic> = vec![x.clone()];
    generators.extend(stands.iter().cloned());
    if polynomial_like(&norm, &generators, PolynomialKind::Polynomial) != Some(true) {
        return Ok(None);
    }
    for (s, b) in stands.iter().zip(&bases) {
        if norm.has(s) {
            let modulus: Basic = sub(&pow(s, &int(2))?, b)?;
            norm = expand(&crate::polys::polytools::resultant_expr(
                &norm,
                &modulus,
                std::slice::from_ref(s),
            )?)?;
        }
    }
    Ok((!stands.iter().any(|s| norm.has(s))).then_some(norm))
}

/// Whether `g` is `m*t + r` with an integer `m` (`_is_integer_linear`).
fn is_integer_linear(g: &Basic, t: &Basic) -> PolyResult<bool> {
    let Some(line) = coefficients(g, t)? else {
        return Ok(false);
    };
    Ok(line.iter().all(|(d, _)| matches!(d, 0 | 1))
        && coefficient_at(&line, 1).map_or(true, Basic::is_integer_value))
}

/// The real solutions of an equation `A = B` between products of positive
/// numbers and powers `u**v` of bases `u` positive where the equation is
/// defined, one of them with `x` in the base and the exponent (`x**log(x) =
/// x**2`, `x**x = x**2`: left unsolved): the equation of the logarithms,
/// `log(x)**2 = 2*log(x)`. A power with `x` in its exponent is defined at a
/// positive base only ([`crate::solvers::domainrule::defined_where`]), which
/// the caller keeps. `None` for another equation, or when that one is not
/// solved (`_logarithm_of_sides`).
fn logarithm_of_sides(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if rel_op(formula) != Some(RelOp::Eq) || ctx.depth > 3 {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let (_, l, r) = rel_parts(formula);
    let mut positive: Vec<Basic> = Vec::new();
    for c in crate::solvers::domainrule::defined_where(&sub(&l, &r)?, &real_symbols(formula, x))? {
        if rel_op(&c) == Some(RelOp::Gt) && c.args()[1] == zero && c.args()[0].has(x) {
            positive.push(c.args()[0].clone());
        }
    }
    if positive.is_empty() {
        return Ok(None);
    }
    let at: Basic = dummy("p", &[(Predicate::positive, true)]);
    // (real at a positive x: log(x), sqrt(x); where it is not, neither is the power, nor its logarithm)
    let real_exponent = |v: &Basic| -> PolyResult<bool> {
        Ok(yes(v, Predicate::real) || yes(&at_value(v, x, &at)?, Predicate::real))
    };
    // the logarithm, and whether x is in the base and the exponent of a power
    let logarithm = |side: &Basic| -> PolyResult<Option<(Basic, bool)>> {
        let mut terms: Vec<Basic> = Vec::new();
        let mut both: bool = false;
        for factor in crate::core::expr::factors_of(side) {
            if !factor.has(x) {
                if !positive_number(&factor) {
                    return Ok(None);
                }
                terms.push(log(&factor)?);
            } else if is_function(&factor, &[Function::Exp]) {
                terms.push(argument(&factor));
            } else if factor.is_pow() && positive.contains(&factor.args()[0]) && real_exponent(&factor.args()[1])? {
                terms.push(mul2(&factor.args()[1], &log(&factor.args()[0])?)?);
                both = both || factor.args()[1].has(x);
            } else if positive.contains(&factor) {
                terms.push(log(&factor)?);
            } else {
                return Ok(None);
            }
        }
        Ok(Some((add(&terms)?, both)))
    };
    let (lhs, rhs) = two_sides(formula)?;
    let (Some((left, in_left)), Some((right, in_right))) = (logarithm(&lhs)?, logarithm(&rhs)?) else {
        return Ok(None);
    };
    if !in_left && !in_right {
        return Ok(None);
    }
    solve_real(&crate::core::relational::eq(&left, &right)?, x, &ctx.deeper())
}

/// `e.is_number and e.is_positive is True`.
fn positive_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e) && yes(e, Predicate::positive)
}

/// The sides of an equation, those of `A - B = 0` as `A` and `B` for a
/// difference of two terms (`_two_sides`).
fn two_sides(formula: &Basic) -> PolyResult<(Basic, Basic)> {
    let (_, lhs, rhs) = rel_parts(formula);
    for (side, other) in [(&lhs, &rhs), (&rhs, &lhs)] {
        if *other == Basic::zero() && side.is_add() && side.args().len() == 2 {
            return Ok((side.args()[0].clone(), neg(&side.args()[1])?));
        }
    }
    Ok((lhs, rhs))
}

/// The positive `n`-th root of a product `e` of positive numbers, exponentials
/// and powers of positive numbers with `x` in their exponents (`2**(x/2)` for
/// `2**x` and `n = 2`), `None` for another expression (`_positive_root`).
fn positive_root(e: &Basic, n: &Int, x: &Basic) -> PolyResult<Option<Basic>> {
    let order: Basic = Basic::integer(n.clone());
    let mut factors: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(e) {
        if !factor.has(x) {
            if !positive_number(&factor) {
                return Ok(None);
            }
            factors.push(pow(&factor, &Basic::rational(Int::ONE, n.clone())?)?);
        } else if is_function(&factor, &[Function::Exp]) && is_polynomial_in(&factor.args()[0], x) {
            factors.push(exp(&div(&factor.args()[0], &order)?)?);
        } else if factor.is_pow()
            && !factor.args()[0].has(x)
            && yes(&factor.args()[0], Predicate::positive)
            && is_polynomial_in(&factor.args()[1], x)
        {
            factors.push(pow(&factor.args()[0], &div(&factor.args()[1], &order)?)?);
        } else {
            return Ok(None);
        }
    }
    crate::core::mul::mul(&factors).map(Some)
}

/// The real solutions of `u**n = B` for an even `n` and a positive `B` made of
/// exponentials (`x**2 = 2**x`: the negative root was a numerical root): those
/// of `u = B**(1/n)` and `u = -B**(1/n)`, each in closed form by Lambert's
/// function. `None` for another equation, or when one of the two is not solved
/// (`_even_power_roots`).
fn even_power_roots(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if rel_op(formula) != Some(RelOp::Eq) || ctx.depth > 3 {
        return Ok(None);
    }
    let (lhs, rhs) = two_sides(formula)?;
    for (power, other) in [(&lhs, &rhs), (&rhs, &lhs)] {
        let Some((base, n)) = integer_power(power) else {
            continue;
        };
        if !(&n % Int::from(2u8)).is_zero() || !base.has(x) || !other.has(x) {
            continue;
        }
        let Some(root) = positive_root(other, &n, x)? else {
            continue;
        };
        let mut parts: Vec<Basic> = Vec::new();
        for value in [root.clone(), neg(&root)?] {
            let Some(part) = solve_real(&crate::core::relational::eq(&base, &value)?, x, &ctx.deeper())? else {
                return Ok(None);
            };
            parts.push(part);
        }
        return Ok(Some(union(&parts)?));
    }
    Ok(None)
}

/// The real zeros of the factors of the numerator of an equation `p/q = 0`
/// with more than one factor in `x` or a denominator with `x`, each factor
/// solved on its own (`sin(x)/x = 0`, `x*sin(x) = 0`: left unsolved); the
/// caller removes the points where the equation is not defined. `None` for
/// another formula, or when a factor is not solved (`_by_factors`).
fn by_factors(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    use crate::core::relational as rl;
    if rel_op(formula) != Some(RelOp::Eq) || ctx.depth > 3 {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let (_, l, r) = rel_parts(formula);
    let (numerator, denominator) = over_common_denominator(&sub(&l, &r)?)?;
    let mut factors: Vec<Basic> = Vec::new();
    for m in crate::core::expr::factors_of(&numerator) {
        let factor: Basic = integer_power(&m).map_or(m, |(base, _)| base);
        if !factor.has(x) {
            if ctx.truth(&rl::ne(&factor, &zero)?)? != Some(true) {
                // (a*x*sin(x) = 0 holds everywhere at a = 0: left to the other methods)
                return Ok(None);
            }
        } else if !factors.contains(&factor) {
            factors.push(factor);
        }
    }
    if factors.is_empty() || (factors.len() < 2 && !denominator.has(x)) {
        return Ok(None);
    }
    let mut parts: Vec<Basic> = Vec::new();
    for factor in &factors {
        let Some(part) = solve_real(&rl::eq(factor, &zero)?, x, &ctx.deeper())? else {
            return Ok(None);
        };
        parts.push(part);
    }
    Ok(Some(union(&parts)?))
}

fn solve_transcendental_inner(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let mut found: Option<Basic> = quadratic_inequality(formula, x, ctx)?;
    if found.is_none() {
        found = parametric_inequality(formula, x, ctx)?;
    }
    if found.is_none() {
        found = higher_inequality(formula, x, ctx)?;
    }
    if found.is_none() {
        found = trigonometric_inequality(formula, x, ctx)?;
    }
    if found.is_none() {
        found = solve_reduced(formula, x, ctx)?;
    }
    if found.is_none() {
        // one function of the unknown equal to a value free of it: asin(u) = c, Abs(u) = c, u**b = c
        found = inverse_function(formula, x, ctx)?;
    }
    if found.is_none() {
        // functions defined by cases beside the unknown: Abs(x) + x = c, x*Abs(x) = c
        found = by_cases(formula, x, ctx)?;
    }
    Ok(found)
}

/// `x` and the symbols of `formula` whose flags say that they are real.
fn real_symbols(formula: &Basic, x: &Basic) -> std::collections::BTreeSet<Basic> {
    let mut real: std::collections::BTreeSet<Basic> = formula
        .free_symbols()
        .into_iter()
        .filter(|s| s.is_symbol() && yes(s, Predicate::extended_real))
        .collect();
    real.insert(x.clone());
    real
}

/// `found` met with the real `x` at which every relation of `original` is
/// defined ([`crate::solvers::domainrule::defined_where`]), for a formula
/// which became polynomial once expanded: `log(x) - log(2*x) + log(2)` expands
/// to 0, but it is undefined at `x <= 0` over the reals (sympy/sympy#31254: the
/// whole real line was returned, and `{-1}` for `log(2*x) - log(x) - log(2) +
/// x + 1`). `None` when the set where it is defined is not found
/// (`_where_defined`).
fn where_defined(found: Basic, original: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let real: std::collections::BTreeSet<Basic> = real_symbols(original, x);
    let mut conditions: Vec<Basic> = Vec::new();
    for atom in atoms(original) {
        let (_, l, r) = rel_parts(&atom);
        for c in crate::solvers::domainrule::defined_where(&sub(&l, &r)?, &real)? {
            if c.has(x) && !conditions.contains(&c) {
                conditions.push(c);
            }
        }
    }
    if conditions.is_empty() || matches!(found.head(), Head::EmptySet) {
        return Ok(Some(found));
    }
    // (the zeros of a denominator removed from the solutions: pi*k for k != 0 for sin(x)/x = 0, rather than
    // the families met with (-oo, 0) and (0, oo))
    let mut found: Basic = found;
    let mut others: Vec<Basic> = Vec::new();
    for c in conditions {
        if rel_op(&c) == Some(RelOp::Ne) && free_of_parameters(&found, x) {
            if let Some(removed) = without_zeros(&found, &c, x, ctx)? {
                found = removed;
                continue;
            }
        }
        others.push(c);
    }
    if others.is_empty() {
        return Ok(Some(found));
    }
    let Some(defined) = solve_transcendental_inner(&crate::core::logic::and_(&others), x, ctx)? else {
        return Ok(None);
    };
    let met: Basic = intersection(&[found.clone(), defined.clone()])?;
    if is_intersection(met.head()) && matches!(found.head(), Head::FiniteSet) {
        // (the members whose signs the core does not know, the values of Lambert's function: the real
        // roots of x**(6/5) = (6/5)**x were met with [0, oo), unevaluated)
        if let Some(decided) = members_in(&found, &defined)? {
            return Ok(Some(decided));
        }
    }
    Ok(Some(met))
}

/// Whether the set has no symbol but `x`.
fn free_of_parameters(s: &Basic, x: &Basic) -> bool {
    s.free_symbols().iter().all(|p| p == x)
}

/// `found` without the real zeros of `d` for a condition `d != 0`, `None` when
/// they are not taken out.
fn without_zeros(found: &Basic, condition: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let (_, l, r) = rel_parts(condition);
    let equation: Basic = crate::core::relational::eq(&sub(&l, &r)?, &Basic::zero())?;
    match solve_real(&equation, x, ctx)? {
        None => Ok(None),
        Some(zeros) => without(found, &zeros),
    }
}

/// The sign of a real constant, proved: by interval arithmetic, with the
/// values of Lambert's function enclosed ([`lambert_sign`]) (`_proved_sign`).
fn proved_sign(d: &Basic) -> PolyResult<Option<i32>> {
    if !d.free_symbols().is_empty() {
        return Ok(None);
    }
    if *d == Basic::zero() {
        return Ok(Some(0));
    }
    if has_function(d, &[Function::LambertW]) {
        lambert_sign(d)
    } else {
        Ok(interval_sign(d))
    }
}

/// Whether the real number `e` is in the interval, by proved signs
/// (`_in_interval`).
fn in_interval(e: &Basic, piece: &Basic) -> PolyResult<Option<bool>> {
    let (start, end, left_open, right_open) = interval_parts(piece);
    for (bound, side, open) in [(start, 1, left_open), (end, -1, right_open)] {
        if yes(&bound, Predicate::infinite) {
            continue;
        }
        let Some(sign) = proved_sign(&sub(e, &bound)?)? else {
            return Ok(None);
        };
        if sign == -side || (sign == 0 && open) {
            return Ok(Some(false));
        }
    }
    Ok(Some(true))
}

/// The members of a finite set of numbers in a union of intervals and finite
/// sets, decided by proved signs where the core does not decide them; `None`
/// when one is undecided (`_members_in`).
fn members_in(found: &Basic, where_set: &Basic) -> PolyResult<Option<Basic>> {
    let pieces: Vec<Basic> = union_members(where_set);
    let mut kept: Vec<Basic> = Vec::new();
    for e in found.args() {
        if !e.free_symbols().is_empty() {
            return Ok(None);
        }
        let inside: Basic = crate::sets::sets::contains(where_set, e)?;
        if is_true(&inside) {
            kept.push(e.clone());
            continue;
        }
        if is_false(&inside) {
            continue;
        }
        let mut verdicts: Vec<Option<bool>> = Vec::new();
        for piece in &pieces {
            verdicts.push(match piece.head() {
                Head::Interval | Head::Reals => in_interval(e, piece)?,
                Head::FiniteSet => member_of(e, piece)?,
                _ => None,
            });
        }
        if verdicts.contains(&Some(true)) {
            kept.push(e.clone());
        } else if verdicts.contains(&None) {
            return Ok(None);
        }
    }
    Ok(Some(finite_set(&kept)))
}

/// `found` without the zeros of the denominators of `original` (the conditions
/// `d != 0` of [`crate::solvers::domainrule::defined_where`]), which a kernel
/// may have cancelled; `None` when they are not taken out. The reciprocals of
/// the functions with poles are the functions which vanish there
/// ([`super::solvers::poles_as_zeros`]): `1/tan(x)` is `0` at `pi/2`, where
/// `tan` has a pole, and `1/(tan(x) + 1)` is `cos(x)/(sin(x) + cos(x))`
/// (docs/conventions.md, "Zeros at the poles of a denominator")
/// (`_without_poles`).
fn without_poles(found: Basic, original: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let real: std::collections::BTreeSet<Basic> = real_symbols(original, x);
    let mut found: Basic = found;
    for atom in atoms(original) {
        let (_, l, r) = rel_parts(&atom);
        let difference: Basic = super::solvers::poles_as_zeros(&sub(&l, &r)?, std::slice::from_ref(x))?;
        let difference: Basic = crate::polys::rationaltools::together(&difference, false, true)?;
        for c in crate::solvers::domainrule::defined_where(&difference, &real)? {
            if rel_op(&c) != Some(RelOp::Ne) || !c.has(x) || matches!(found.head(), Head::EmptySet) {
                continue;
            }
            let mut removed: Option<Basic> = None;
            if free_of_parameters(&found, x) {
                removed = without_zeros(&found, &c, x, ctx)?;
            }
            found = match removed {
                Some(rest) => rest,
                None => {
                    let Some(defined) = solve_transcendental_inner(&c, x, ctx)? else {
                        return Ok(None);
                    };
                    intersection(&[found, defined])?
                }
            };
        }
    }
    Ok(Some(found))
}

/// Whether the numbers `u` and `v` differ, exactly (`_differ`).
fn differ(u: &Basic, v: &Basic) -> PolyResult<Option<bool>> {
    let d: Basic = cancel(&expand(&sub(u, v)?)?)?;
    if d == Basic::zero() {
        return Ok(Some(false));
    }
    if crate::core::assumptions::is_number(&d) && is(&d, Predicate::zero) == Some(false) {
        return Ok(Some(true));
    }
    Ok(None)
}

/// `found` (finite sets and images `p*k + q` of the integers, without
/// parameters) without the points of `removed`: a point which is the image of
/// `k = m` takes `m` out of the integers. `None` when the difference is not
/// decided so (`_without`).
pub fn without(found: &Basic, removed: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(removed.head(), Head::EmptySet) || matches!(found.head(), Head::EmptySet) {
        return Ok(Some(found.clone()));
    }
    if matches!(found.head(), Head::Union) {
        let mut members: Vec<Basic> = Vec::new();
        for a in found.args() {
            let Some(member) = without(a, removed)? else {
                return Ok(None);
            };
            members.push(member);
        }
        return Ok(Some(union(&members)?));
    }
    if !matches!(removed.head(), Head::FiniteSet) {
        if !matches!(removed.head(), Head::ImageSet | Head::Union) {
            return Ok(None);
        }
        if matches!(found.head(), Head::ImageSet) {
            return family_without(found, removed);
        }
        if matches!(found.head(), Head::FiniteSet) {
            let mut kept: Vec<Basic> = Vec::new();
            for e in found.args() {
                match member_of(e, removed)? {
                    None => return Ok(None),
                    Some(false) => kept.push(e.clone()),
                    Some(true) => {}
                }
            }
            return Ok(Some(finite_set(&kept)));
        }
        return Ok(None);
    }
    if matches!(found.head(), Head::FiniteSet) {
        let mut kept: Vec<Basic> = Vec::new();
        for e in found.args() {
            let mut verdicts: Vec<Option<bool>> = Vec::new();
            for v in removed.args() {
                verdicts.push(differ(e, v)?);
            }
            if verdicts.contains(&None) {
                return Ok(None);
            }
            if verdicts.iter().all(|v| *v == Some(true)) {
                kept.push(e.clone());
            }
        }
        return Ok(Some(finite_set(&kept)));
    }
    let Some((k, expr)) = image_of_integers(found) else {
        return Ok(None);
    };
    let Some((p, q)) = slope_and_offset(&expr, &k)? else {
        return Ok(None);
    };
    let mut indices: Vec<Basic> = Vec::new();
    for v in removed.args() {
        let m: Basic = cancel(&div(&sub(v, &q)?, &p)?)?;
        if m.is_integer_value() {
            indices.push(m);
        } else if !(crate::core::assumptions::is_number(&m) && is(&m, Predicate::integer) == Some(false)) {
            return Ok(None);
        }
    }
    if indices.is_empty() {
        return Ok(Some(found.clone()));
    }
    image_without(&k, &expr, &indices).map(Some)
}

/// The images of the integers `k` but the ones listed.
fn image_without(k: &Basic, expr: &Basic, excluded: &[Basic]) -> R {
    let base: Basic = if excluded.is_empty() {
        integers()
    } else {
        crate::sets::sets::complement(&integers(), &finite_set(excluded))?
    };
    crate::sets::fancysets::image_set(&Basic::new(Head::Tuple, vec![k.clone()]), expr, &[base])
}

/// The largest common period, in steps of a family, of the families
/// [`family_without`] takes out of it (`_MAX_RESIDUES`).
const MAX_RESIDUES: i64 = 360;

/// The image `p*k + q` of the integers without the points of `removed`, a
/// union of points and images `p'*m + q'` of the integers whose ratios `p/p'`
/// and `(q - q')/p'` are rational: the `k` taken out are whole residue
/// classes, and the rest is a union of images of the integers (`2*k*pi`
/// without `pi*m` is empty, `pi*k/2` without `pi*m` is `pi*j + pi/2`); `None`
/// for other sets (`_family_without`).
pub fn family_without(found: &Basic, removed: &Basic) -> PolyResult<Option<Basic>> {
    let Some((k, expr)) = image_of_integers(found) else {
        return Ok(None);
    };
    let Some((p, q)) = slope_and_offset(&expr, &k)? else {
        return Ok(None);
    };
    let mut classes: Vec<(i64, Vec<i64>)> = Vec::new();
    let mut points: Vec<Basic> = Vec::new();
    for part in union_members(removed) {
        if matches!(part.head(), Head::FiniteSet) {
            points.extend(part.args().iter().cloned());
            continue;
        }
        let Some((m, image_)) = image_of_integers(&part) else {
            return Ok(None);
        };
        let Some((slope, offset)) = slope_and_offset(&image_, &m)? else {
            return Ok(None);
        };
        let r: Basic = cancel(&div(&p, &slope)?)?;
        let s: Basic = cancel(&div(&sub(&q, &offset)?, &slope)?)?;
        let Some(ratio_) = r.as_rational().filter(|_| r.is_rational_class()) else {
            return Ok(None);
        };
        let Some(shift) = s.as_rational().filter(|_| s.is_rational_class()) else {
            // r*k + s ranges over s + Z/d (r = c/d in lowest terms), which meets the integers only when d*s is
            // an integer: a number d*s certified away from the integers takes out no k (the family 4*pi*k +
            // 4*atan(w), w a root of a polynomial of degree 16, against the poles 2*pi*m of cot(x/2) was
            // given up, and the equation cos(x/2)*cos(x + pi/4)*cot(x/2) = 2 left unsolved)
            if away_from_the_integers(&mul2(&Basic::integer(denom(ratio_)), &s)?) {
                continue;
            }
            return Ok(None);
        };
        // (a period above the bound is one for the common multiple too)
        let Some(d) = i64::try_from(&denom(ratio_))
            .ok()
            .filter(|d| *d <= MAX_RESIDUES)
        else {
            return Ok(None);
        };
        let residues: Vec<i64> = (0..d)
            .filter(|k0| (ratio_ * Rat::from(*k0) + shift).is_int())
            .collect();
        classes.push((d, residues));
    }
    let period: Int = lcm(&classes.iter().map(|(d, _)| Int::from(*d)).collect::<Vec<Int>>());
    let Some(period) = i64::try_from(&period).ok().filter(|n| *n <= MAX_RESIDUES) else {
        return Ok(None);
    };
    let mut indices: Vec<Int> = Vec::new();
    for v in &points {
        let m: Basic = cancel(&div(&sub(v, &q)?, &p)?)?;
        if let Some(value) = integer_value(&m) {
            indices.push(value);
        } else if !(crate::core::assumptions::is_number(&m)
            && (is(&m, Predicate::integer) == Some(false) || away_from_the_integers(&m)))
        {
            return Ok(None);
        }
    }
    let j: Basic = dummy(&symbol_name(&k), &[]);
    let step: Int = Int::from(period);
    let mut pieces: Vec<Basic> = Vec::new();
    for k0 in 0..period {
        if classes.iter().any(|(d, residues)| residues.contains(&(k0 % d))) {
            continue;
        }
        let excluded: Vec<Basic> = indices
            .iter()
            .map(|m| m - Int::from(k0))
            .filter(|m| mod_floor(m, &step).is_zero())
            .map(|m| Basic::integer(div_floor(&m, &step)))
            .collect();
        let index: Basic = add2(&mul2(&int(period), &j)?, &int(k0))?;
        let image_: Basic = expand(&xreplace(&expr, &rule(&[(k.clone(), index)]))?)?;
        pieces.push(image_without(&j, &image_, &excluded)?);
    }
    Ok(Some(union(&pieces)?))
}

/// Whether the number `e` is certified not to be an integer: its value to 15
/// reliable digits ([`crate::numeric::reliable_complex`]) has an imaginary
/// part, or a real part farther from the nearest integer than its error;
/// `false` when not decided (`_away_from_the_integers`).
fn away_from_the_integers(e: &Basic) -> bool {
    if !crate::core::assumptions::is_number(e) {
        return false;
    }
    let Some((re, im)) = crate::numeric::reliable_complex(e, 15, &[]) else {
        return false;
    };
    let scale: f64 = re.hypot(im).max(1.0);
    im.abs() > 1e-12 * scale || (re - re.round()).abs() > 1e-12 * scale
}

/// Whether the number `e` is a member of a union of finite sets and images
/// `p*k + q` of the integers, exactly (`_member_of`).
fn member_of(e: &Basic, s: &Basic) -> PolyResult<Option<bool>> {
    match s.head() {
        Head::Union => {
            let mut verdicts: Vec<Option<bool>> = Vec::new();
            for a in s.args() {
                verdicts.push(member_of(e, a)?);
            }
            Ok(crate::sets::sets::fuzzy_or(verdicts))
        }
        Head::FiniteSet => {
            let mut verdicts: Vec<Option<bool>> = Vec::new();
            for v in s.args() {
                verdicts.push(differ(e, v)?.map(|different| !different));
            }
            Ok(crate::sets::sets::fuzzy_or(verdicts))
        }
        Head::ImageSet => Ok(membership_condition(e, s)?.and_then(|condition| {
            if is_true(&condition) {
                Some(true)
            } else if is_false(&condition) {
                Some(false)
            } else {
                None
            }
        })),
        _ => Ok(None),
    }
}

fn solve_reduced(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let original: &Basic = formula;
    let mut formula: Basic = without_abs(formula, x)?;
    // the relations evaluated: Eq(exp(x) + 2, 0) is False for a real x
    formula = map_atoms(&formula, &mut |a| {
        let (op, l, r) = rel_parts(a);
        relation(op, &l, &r)
    })?;
    if is_false(&formula) {
        return Ok(Some(empty_set()));
    }
    if is_true(&formula) {
        return where_defined(crate::sets::sets::reals(), original, x, ctx);
    }
    if polynomial(&formula, x)? {
        // (polynomial once expanded: the logarithms of log(2*x) - log(x) - log(2) + x + 1 cancel)
        return where_defined(cad_solution(&formula, x)?, original, x, ctx);
    }
    if let Some(rational) = cleared(&formula, x)? {
        if polynomial(&rational, x)? {
            // a rational formula (after the absolute values): 1/c > 1
            return where_defined(cad_solution(&rational, x)?, original, x, ctx);
        }
    }
    let rewritten: Basic = map_atoms(&formula, &mut |a| {
        let (op, l, r) = rel_parts(a);
        relation(op, &rewrite(&l, x)?, &rewrite(&r, x)?)
    })?;
    if is_false(&rewritten) {
        // (decided once the functions are exponentials: sinh(x) = cosh(x) is -exp(-x) = 0, left unsolved)
        return Ok(Some(empty_set()));
    }
    if is_true(&rewritten) {
        return where_defined(crate::sets::sets::reals(), original, x, ctx);
    }
    if one_trigonometric_kernel(&formula, x)? {
        // (an equation in sin(x) alone with a parameter, sin(x)**2 = a: the kernel tan(x/2) gave a quartic,
        // whose roots in radicals with a parameter lost the solutions pi/2 + pi*k at a = 1)
        if let Some(found) = composed(&formula, x, ctx)? {
            return Ok(Some(found));
        }
    }
    let Some(reduction) = polynomialize(&formula, x)? else {
        if let Some(factored) = by_factors(&formula, x, ctx)? {
            return where_defined(factored, original, x, ctx);
        }
        if let Some(found) = composed(&formula, x, ctx)? {
            return Ok(Some(found));
        }
        if let Some(constant) = constant_function(&formula, x, ctx)? {
            return Ok(Some(constant));
        }
        if let Some(inverse) = inverse_trigonometric(&formula, x, ctx)? {
            return Ok(Some(inverse));
        }
        if let Some(logarithms) = logarithm_of_sides(&formula, x, ctx)? {
            return where_defined(logarithms, original, x, ctx);
        }
        if let Some(roots) = even_power_roots(&formula, x, ctx)? {
            return Ok(Some(roots));
        }
        if let Some(found) = lambert(&formula, x, ctx)? {
            return Ok(Some(found));
        }
        return parametric_lambert(&formula, x, ctx);
    };
    use crate::core::relational as rl;
    let side: Basic = match reduction.family {
        Family::Exp => rl::gt(&reduction.variable, &Basic::zero())?,
        Family::Root => rl::ge(&reduction.variable, &Basic::zero())?,
        _ => true_(),
    };
    let target: Basic = crate::core::logic::and_(&[reduction.formula.clone(), side]);
    let Some(values) = solve_real(&target, &reduction.variable, ctx)? else {
        return Ok(None);
    };
    let Some(conditioned) = kernel_preimage(&reduction, &values, ctx)? else {
        return Ok(None);
    };
    if conditioned.iter().any(|(_, condition)| !is_true(condition))
        && atoms(&reduction.formula).iter().any(|a| rel_op(a) != Some(RelOp::Eq))
    {
        return pulled_back_by_cases(&reduction.argument, x, conditioned, ctx);
    }
    let Some(pulled) = pulled_back(&reduction.argument, x, conditioned, ctx)? else {
        return Ok(None);
    };
    if atoms(original).iter().all(|a| rel_op(a) == Some(RelOp::Eq)) {
        // (the zeros of a denominator which the kernel cancelled: (1 - cos(x)**2)/sin(x) = 0 is 2*w/(1 + w**2) = 0
        // in w = tan(x/2), and its poles 2*pi*k were its solutions, sympy/sympy#32176 SS2)
        return without_poles(pulled, original, x, ctx);
    }
    Ok(Some(pulled))
}

/// [`pulled_back`] for the solutions of an inequality by cases on the
/// parameters: the conditions are written on the parameters (`a <= 0` for
/// `a*exp(-1) <= 0`), the cases with one set are joined, and an end which is
/// a real number under its condition (`log(a)` under `a > 0`) is one while
/// the argument is inverted: `-2*x > log(a)` was left unsolved
/// (`_pulled_back_by_cases`).
fn pulled_back_by_cases(
    u: &Basic,
    x: &Basic,
    conditioned: Vec<Conditioned>,
    ctx: &Context,
) -> PolyResult<Option<Basic>> {
    // the ends and the real numbers which stand for them
    let mut stand_ins: Vec<(Basic, Basic)> = Vec::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    let mut pieces: Vec<Piece> = Vec::new();
    for (members, condition) in conditioned {
        let mut members: Basic = members;
        if matches!(members.head(), Head::Interval | Head::Reals) {
            let (start, end, left_open, right_open) = interval_parts(&members);
            let mut ends: [Basic; 2] = [start, end];
            for end in ends.iter_mut() {
                if yes(end, Predicate::infinite) || yes(end, Predicate::real) || !real_under(end, &condition)? {
                    continue;
                }
                let symbol: Basic = match stand_ins.iter().find(|(e, _)| e == end) {
                    Some((_, symbol)) => symbol.clone(),
                    None => {
                        let symbol: Basic = dummy("end", &[(Predicate::real, true)]);
                        back.insert(symbol.clone(), end.clone());
                        stand_ins.push((end.clone(), symbol.clone()));
                        symbol
                    }
                };
                *end = symbol;
            }
            members = interval(&ends[0], &ends[1], left_open, right_open)?;
        }
        let mut pulled: Option<Basic> = pulled_back(u, x, vec![(members.clone(), true_())], ctx)?;
        if pulled.is_none() && back.is_empty() {
            pulled = pulled_back(u, x, vec![(members, condition.clone())], ctx)?;
        }
        let Some(pulled) = pulled else { return Ok(None) };
        for part in union_members(&pulled) {
            let mut member: Basic = part;
            let mut where_: Basic = condition.clone();
            if is_condition_set(member.head()) && member.args()[0] == *x {
                let on_parameters: Basic = member.args()[1].clone();
                if on_parameters.free_symbols().contains(x) {
                    return Ok(None);
                }
                where_ = crate::core::logic::and_(&[condition.clone(), xreplace(&on_parameters, &back)?]);
                member = member.args()[2].clone();
            }
            member = xreplace(&member, &back)?;
            if matches!(member.head(), Head::Interval) {
                let (start, end, _, _) = interval_parts(&member);
                if yes(&start, Predicate::infinite) && yes(&end, Predicate::infinite) {
                    member = crate::sets::sets::reals();
                }
            }
            let tidied: Basic = match parameter_condition(&where_) {
                Ok(tidied) => tidied,
                Err(PolyError::Type(_)) => where_,
                Err(error) => return Err(error),
            };
            for c in alternatives(&tidied) {
                if !is_false(&c) {
                    pieces.push((c, member.clone()));
                }
            }
        }
    }
    Ok(Some(assembled(merged_pieces(pieces)?, x, ctx)?))
}

/// Whether a node of the given kind occurs in `b` (`b.has(Class)`).
fn has_head(b: &Basic, kind: fn(&Head) -> bool) -> bool {
    b.preorder().iter().any(|n| kind(n.head()))
}

fn is_condition_set(h: &Head) -> bool {
    matches!(h, Head::ConditionSet)
}

fn is_intersection(h: &Head) -> bool {
    matches!(h, Head::Intersection)
}

/// `Re(a)` and `Im(a)`, the nodes.
fn re_node(a: &Basic) -> Basic {
    Basic::new(Head::Function(Function::Re), vec![a.clone()])
}

/// The name of a symbol.
fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

fn is_symbol_like(s: &Basic) -> bool {
    matches!(s.head(), Head::Symbol(_) | Head::Dummy(_, _))
}

/// The symbol `a` of a conjunct `Eq(im(a), 0)`.
fn real_part_symbol(c: &Basic) -> Option<Basic> {
    if matches!(c.head(), Head::Relational(RelOp::Eq))
        && c.args()[1] == Basic::zero()
        && c.args()[0].is_function(Function::Im)
    {
        let symbol: &Basic = &c.args()[0].args()[0];
        if is_symbol_like(symbol) {
            return Some(symbol.clone());
        }
    }
    None
}

fn conjuncts_of(condition: &Basic) -> Vec<Basic> {
    if matches!(condition.head(), Head::And) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    }
}

/// The `x` at which the argument `u` takes the values, each set of values
/// under its condition on the parameters (`_pulled_back`).
fn pulled_back(u: &Basic, x: &Basic, conditioned: Vec<Conditioned>, ctx: &Context) -> PolyResult<Option<Basic>> {
    let mut results: Vec<Basic> = Vec::new();
    for (argument_values, condition) in conditioned {
        let mut result: Option<Basic> = argument_preimage(u, x, &argument_values, ctx)?;
        if let Some(r) = &result {
            if !is_true(&condition) {
                result = Some(without_reals(r, &condition)?);
            }
        }
        if u != x
            && !is_true(&condition)
            && match &result {
                None => true,
                Some(r) => has_head(r, is_condition_set) || has_head(r, is_intersection),
            }
        {
            // the parameters which the condition makes real are real symbols while the argument is
            // inverted: asin(x) = exp(a) under Eq(im(a), 0) asks for exp(a) <= pi/2 only
            if let Some(real) = with_real_parameters(u, x, &argument_values, &condition, ctx)? {
                result = Some(real);
            }
        }
        let Some(result) = result else { return Ok(None) };
        results.push(if is_true(&condition) {
            result
        } else {
            crate::sets::conditionset::condition_set(x, &condition, &result)?
        });
    }
    Ok(Some(if results.is_empty() {
        empty_set()
    } else {
        union(&results)?
    }))
}

/// Replacements of symbols by the expressions they stand for, in the
/// elements of a set and in its conditions (`elements`, `conditions`).
#[derive(Clone, Debug, Default)]
struct Restoration {
    elements: HashMap<Basic, Basic>,
    conditions: HashMap<Basic, Basic>,
}

/// The inverse image of the values under the argument with the symbols `a`
/// of which the condition says `Eq(im(a), 0)` taken for real numbers; they
/// are written `re(a)` in the conditions of the result (an inequality of a
/// number which is not real is an error of the core, and the conditions of
/// a set are evaluated together) and `a` in its elements. `None` when the
/// condition says so of no symbol (`_with_real_parameters`).
fn with_real_parameters(
    u: &Basic,
    x: &Basic,
    values: &Basic,
    condition: &Basic,
    ctx: &Context,
) -> PolyResult<Option<Basic>> {
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut restoration: Restoration = Restoration::default();
    for c in conjuncts_of(condition) {
        let Some(symbol) = real_part_symbol(&c) else { continue };
        if !forward.contains_key(&symbol) && symbol != *x {
            let d: Basic = dummy(&symbol_name(&symbol), &[(Predicate::real, true)]);
            forward.insert(symbol.clone(), d.clone());
            restoration.elements.insert(d.clone(), symbol.clone());
            restoration.conditions.insert(d, re_node(&symbol));
        }
    }
    if forward.is_empty() {
        return Ok(None);
    }
    let found: Option<Basic> = argument_preimage(&xreplace(u, &forward)?, x, &xreplace(values, &forward)?, ctx)?;
    match found {
        None => Ok(None),
        Some(f) => Ok(Some(restored(&f, &restoration)?)),
    }
}

/// The set with the symbols replaced by their elements, and by their
/// values in the conditions (`_restored`).
fn restored(s: &Basic, restoration: &Restoration) -> R {
    if matches!(s.head(), Head::ConditionSet) {
        return crate::sets::conditionset::condition_set(
            &s.args()[0],
            &xreplace(&s.args()[1], &restoration.conditions)?,
            &restored(&s.args()[2], restoration)?,
        );
    }
    if matches!(s.head(), Head::Union | Head::Intersection) {
        let members: Vec<Basic> = s
            .args()
            .iter()
            .map(|a| restored(a, restoration))
            .collect::<PolyResult<_>>()?;
        return if matches!(s.head(), Head::Union) {
            union(&members)
        } else {
            intersection(&members)
        };
    }
    xreplace(s, &restoration.elements)
}

// -- one function of the unknown equal to a value

/// `(g, c)` with `f = 0` equivalent to `g = c`: the terms free of `x` moved
/// to the right, the factors free of `x` which are nonzero numbers divided
/// out (`_peeled`).
fn peeled(f: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let mut lhs: Basic = f.clone();
    let mut c: Basic = Basic::zero();
    for _ in 0..20 {
        if lhs.is_add() {
            let (independent, dependent) = crate::core::expr::as_independent(&lhs, x, true)?;
            if independent == Basic::zero() {
                break;
            }
            c = sub(&c, &independent)?;
            lhs = dependent;
            continue;
        }
        if lhs.is_mul() {
            let (independent, dependent) = crate::core::expr::as_independent(&lhs, x, false)?;
            if independent == Basic::one()
                || !crate::core::assumptions::is_number(&independent)
                || is(&independent, Predicate::zero) != Some(false)
            {
                break;
            }
            c = div(&c, &independent)?;
            lhs = dependent;
            continue;
        }
        break;
    }
    Ok((lhs, c))
}

/// A range of a real number, written on it (`within`).
type Within<'a> = &'a dyn Fn(&Basic) -> R;
/// A function applied to a value (`make`, `inverse`).
type Make<'a> = &'a dyn Fn(&Basic) -> R;

/// The condition under which the value `v` is a real number in a range,
/// `within` writing the range of a real number: with `Eq(im(v), 0)` and the
/// range of `re(v)` for a value which is not known to be real (an
/// inequality of a number which is not real is an error of the core)
/// (`_in_range`).
fn in_range(v: &Basic, ctx: &Context, within: Within) -> R {
    let real: Basic = real_value(v, ctx)?;
    if is_false(&real) {
        return Ok(false_());
    }
    if is_true(&real) {
        return within(v);
    }
    Ok(crate::core::logic::and_(&[
        real,
        within(&super::solvers::part(v, false)?)?,
    ]))
}

/// Real symbols standing for the values `f(c)` of the argument while it is
/// inverted: the values are real under the condition they come with
/// (`asin(c)` for `-1 <= c <= 1`), which the solvers of the inner equation
/// do not know. Afterwards the symbols are replaced by the values in the
/// elements, and by the values at `re(c)` in the conditions for a `c` which
/// is not known to be real (the conditions of a set are evaluated together,
/// and an inequality of a number which is not real is an error of the
/// core) (`_StandIns`).
struct StandIns {
    c: Basic,
    real_c: Basic,
    restoration: Restoration,
}

impl StandIns {
    fn new(c: &Basic, ctx: &Context) -> PolyResult<StandIns> {
        let real_c: Basic = if is_true(&real_value(c, ctx)?) {
            c.clone()
        } else {
            super::solvers::part(c, false)?
        };
        Ok(StandIns {
            c: c.clone(),
            real_c,
            restoration: Restoration::default(),
        })
    }

    fn value(&mut self, make: Make) -> R {
        let e: Basic = make(&self.c)?;
        if yes(&e, Predicate::real) && self.real_c == self.c {
            return Ok(e);
        }
        let symbol: Basic = dummy("v", &[(Predicate::real, true)]);
        self.restoration.elements.insert(symbol.clone(), e);
        self.restoration.conditions.insert(symbol.clone(), make(&self.real_c)?);
        Ok(symbol)
    }

    fn restored(&self, found: &Basic) -> R {
        if self.restoration.elements.is_empty() {
            Ok(found.clone())
        } else {
            restored(found, &self.restoration)
        }
    }
}

/// The argument of a function of the unknown and its values, each set of
/// values under its condition on the parameters.
type ArgumentValues = (Basic, Vec<Conditioned>);

/// For `g = f(u)` with a function `f` written here, the argument `u` and
/// its real values at which `f(u) = c` for a real `u`, with the conditions
/// on `c`: the principal range of an inverse function (`asin(u) = c` at
/// `u = sin(c)` for `-pi/2 <= c <= pi/2` only: `asin(sin(2))` is
/// `pi - 2`), the range of the function (`sin(u) = c` for `-1 <= c <= 1`,
/// `Abs(u) = c` for `c >= 0`), the ranges of the two real branches of
/// Lambert's function (no value for another branch, an integer which is not
/// 0 or -1). The functions are the real ones: a `c` which is not real is no
/// value of them (`_function_values`).
fn function_values(
    g: &Basic,
    c: &Basic,
    x: &Basic,
    ctx: &Context,
    stand: &mut StandIns,
) -> PolyResult<Option<ArgumentValues>> {
    use crate::core::logic::{and_, or_};
    use crate::core::relational::{ge, gt, le, lt, ne};
    use crate::functions::elementary::hyperbolic as h;
    use crate::functions::elementary::inverse as inv;
    use crate::functions::elementary::trigonometric as tr;
    let pi: Basic = Basic::pi();
    let half: Basic = div(&pi, &int(2))?;
    let minus_half: Basic = neg(&half)?;
    let zero: Basic = Basic::zero();
    if g.is_pow() {
        if !g.args()[0].has(x) && g.args()[1].has(x) {
            return exponential_values(&g.args()[0], &g.args()[1], c, ctx);
        }
        return power_values(&g.args()[0], &g.args()[1], c, x, ctx, stand);
    }
    let Head::Function(f) = g.head() else { return Ok(None) };
    let f: Function = *f;
    if !matches!(
        f,
        Function::Asin
            | Function::Acos
            | Function::Atan
            | Function::Acot
            | Function::Asec
            | Function::Acsc
            | Function::Asinh
            | Function::Acosh
            | Function::Atanh
            | Function::Acoth
            | Function::Asech
            | Function::Acsch
            | Function::Abs
            | Function::LambertW
            | Function::Sin
            | Function::Cos
            | Function::Tan
            | Function::Cot
            | Function::Sinh
            | Function::Cosh
            | Function::Tanh
            | Function::Coth
    ) {
        return Ok(None);
    }
    let u: Basic = g.args()[0].clone();
    let k: Basic = integer_dummy("k");
    let always = |_: &Basic| -> R { Ok(true_()) };
    // (Python's -1 <= t with an int on the left is t >= -1)
    let unit = |t: &Basic| -> R { Ok(and_(&[ge(t, &int(-1))?, le(t, &int(1))?])) };
    let nonnegative = |t: &Basic| -> R { ge(t, &Basic::zero()) };
    let nonzero = |t: &Basic| -> R { ne(t, &Basic::zero()) };
    let identity = |t: &Basic| -> R { Ok(t.clone()) };
    let times_exp = |t: &Basic| -> R { mul2(t, &exp(t)?) };
    let asin_range = |t: &Basic| -> R { Ok(and_(&[le(&minus_half, t)?, le(t, &half)?])) };
    let acos_range = |t: &Basic| -> R { Ok(and_(&[ge(t, &zero)?, le(t, &pi)?])) };
    let atan_range = |t: &Basic| -> R { Ok(and_(&[lt(&minus_half, t)?, lt(t, &half)?])) };
    // acot(0) is pi/2, and acot takes the value 0 nowhere
    let acot_range = |t: &Basic| -> R { Ok(and_(&[lt(&minus_half, t)?, le(t, &half)?, ne(t, &zero)?])) };
    let asec_range = |t: &Basic| -> R { Ok(and_(&[ge(t, &zero)?, le(t, &pi)?, ne(t, &half)?])) };
    let acsc_range = |t: &Basic| -> R { Ok(and_(&[le(&minus_half, t)?, le(t, &half)?, ne(t, &zero)?])) };
    let principal = |t: &Basic| -> R { ge(t, &int(-1)) };
    let lower = |t: &Basic| -> R { le(t, &int(-1)) };
    let sin_f = |t: &Basic| -> R { tr::sin(t) };
    let cos_f = |t: &Basic| -> R { tr::cos(t) };
    let tan_f = |t: &Basic| -> R { tr::tan(t) };
    let cot_f = |t: &Basic| -> R { tr::cot(t) };
    let sec_f = |t: &Basic| -> R { tr::sec(t) };
    let csc_f = |t: &Basic| -> R { tr::csc(t) };
    let sinh_f = |t: &Basic| -> R { h::sinh(t) };
    let cosh_f = |t: &Basic| -> R { h::cosh(t) };
    let tanh_f = |t: &Basic| -> R { h::tanh(t) };
    let coth_f = |t: &Basic| -> R { h::coth(t) };
    let sech_f = |t: &Basic| -> R { h::sech(t) };
    let csch_f = |t: &Basic| -> R { h::csch(t) };
    let asin_f = |t: &Basic| -> R { inv::asin(t) };
    let acos_f = |t: &Basic| -> R { inv::acos(t) };
    let atan_f = |t: &Basic| -> R { inv::atan(t) };
    let acot_f = |t: &Basic| -> R { inv::acot(t) };
    let asinh_f = |t: &Basic| -> R { inv::asinh(t) };
    let acosh_f = |t: &Basic| -> R { inv::acosh(t) };
    let atanh_f = |t: &Basic| -> R { inv::atanh(t) };
    let acoth_f = |t: &Basic| -> R { inv::acoth(t) };
    let cosh_range = |t: &Basic| -> R { ge(t, &int(1)) };
    let tanh_range = |t: &Basic| -> R { Ok(and_(&[gt(t, &int(-1))?, lt(t, &int(1))?])) };
    let coth_range = |t: &Basic| -> R { Ok(or_(&[lt(t, &int(-1))?, gt(t, &int(1))?])) };
    let two_pi_k: Basic = mul2(&mul2(&int(2), &pi)?, &k)?;
    let pi_k: Basic = mul2(&pi, &k)?;
    let mut values: Option<Basic> = None;
    let (inverse, within): (Make, Within) = match f {
        Function::Asin => pair(&sin_f, &asin_range),
        Function::Acos => pair(&cos_f, &acos_range),
        Function::Atan => pair(&tan_f, &atan_range),
        Function::Acot => pair(&cot_f, &acot_range),
        Function::Asec => pair(&sec_f, &asec_range),
        Function::Acsc => pair(&csc_f, &acsc_range),
        Function::Asinh => pair(&sinh_f, &always),
        Function::Acosh => pair(&cosh_f, &nonnegative),
        Function::Atanh => pair(&tanh_f, &always),
        Function::Acoth => pair(&coth_f, &nonzero),
        Function::Asech => pair(&sech_f, &nonnegative),
        Function::Acsch => pair(&csch_f, &nonzero),
        Function::Abs => {
            let value: Basic = stand.value(&identity)?;
            values = Some(finite_set(&[value.clone(), neg(&value)?]));
            pair(&identity, &nonnegative)
        }
        Function::LambertW => {
            // the principal branch is real from -1/e on, with the values from -1 on; the branch -1 is real
            // on [-1/e, 0), with the values up to -1; no other branch is real at a real number
            let branch: Basic = if g.args().len() == 2 {
                g.args()[1].clone()
            } else {
                zero.clone()
            };
            if branch == zero {
                (&times_exp, &principal)
            } else if branch == Basic::negative_one() {
                (&times_exp, &lower)
            } else if yes(&branch, Predicate::integer)
                && (yes(&branch, Predicate::positive) || yes(&add2(&branch, &int(1))?, Predicate::negative))
            {
                // the other branches take no real value at a real number (the imaginary part of W_k is
                // between (2*k - 2)*pi and (2*k + 1)*pi for k > 0, and W_(-k) is its conjugate off the
                // negative numbers, where the branch -1 alone is real): the equation was left unsolved
                return Ok(Some((u, vec![])));
            } else {
                return Ok(None);
            }
        }
        Function::Sin => {
            let angle: Basic = stand.value(&asin_f)?;
            values = Some(union(&[
                image(&add2(&angle, &two_pi_k)?, &k)?,
                image(&add2(&sub(&pi, &angle)?, &two_pi_k)?, &k)?,
            ])?);
            pair(&asin_f, &unit)
        }
        Function::Cos => {
            let angle: Basic = stand.value(&acos_f)?;
            values = Some(union(&[
                image(&add2(&angle, &two_pi_k)?, &k)?,
                image(&add2(&neg(&angle)?, &two_pi_k)?, &k)?,
            ])?);
            pair(&acos_f, &unit)
        }
        Function::Tan => {
            values = Some(image(&add2(&stand.value(&atan_f)?, &pi_k)?, &k)?);
            pair(&atan_f, &always)
        }
        Function::Sinh => pair(&asinh_f, &always),
        Function::Cosh => {
            // (the two values +-acosh(c), one at c = 1)
            let value: Basic = stand.value(&acosh_f)?;
            values = Some(finite_set(&[value.clone(), neg(&value)?]));
            pair(&acosh_f, &cosh_range)
        }
        Function::Tanh => pair(&atanh_f, &tanh_range),
        Function::Coth => pair(&acoth_f, &coth_range),
        _ => {
            values = Some(image(&add2(&stand.value(&acot_f)?, &pi_k)?, &k)?);
            pair(&acot_f, &always)
        }
    };
    let values: Basic = match values {
        Some(v) => v,
        None => finite_set(&[stand.value(inverse)?]),
    };
    Ok(Some((u, decided(vec![(values, in_range(c, ctx, within)?)], ctx)?)))
}

/// The inverse function and the range of a function (`inverse, within`).
fn pair<'a>(inverse: Make<'a>, within: Within<'a>) -> (Make<'a>, Within<'a>) {
    (inverse, within)
}

/// The sets of values whose conditions the context does not refute,
/// without the conditions it proves (`_decided`).
fn decided(found: Vec<Conditioned>, ctx: &Context) -> PolyResult<Vec<Conditioned>> {
    let mut result: Vec<Conditioned> = Vec::new();
    for (values, condition) in found {
        let truth: Option<bool> = ctx.truth(&condition)?;
        if truth != Some(false) {
            result.push((values, if truth == Some(true) { true_() } else { condition }));
        }
    }
    Ok(result)
}

/// The sets of values of `found` whose conditions are not `false`, decided.
fn decided_not_false(found: Vec<Conditioned>, ctx: &Context) -> PolyResult<Vec<Conditioned>> {
    decided(
        found
            .into_iter()
            .filter(|(_, condition)| !is_false(condition))
            .collect(),
        ctx,
    )
}

fn integers() -> Basic {
    Basic::atom(Head::Integers)
}

/// `a**u = c` for a real base `a` with parameters (`a**x = b`: left unsolved)
/// and a real `c`: the real `u` by the sign of `a`. For `a > 0`, `a != 1`:
/// `u = log(c)/log(a)` where `c > 0`; for `a = 1` every `u` where `c = 1`. For
/// `a = 0`: `0**u` is `0` for `u > 0`, `1` at `u = 0` and not a number for
/// `u < 0`. For `a < 0` the principal power `|a|**u*exp(I*pi*u)` is real at
/// the integers `u` only, where it is `(-1)**u*|a|**u`: `u =
/// log(|c|)/log(-a)` when it is an integer, even for `c > 0` and odd for `c <
/// 0` (`a != -1`); the even integers for `a = -1`, `c = 1`, the odd ones for
/// `c = -1`. Mathematica's `Reduce` over the reals takes the same real powers
/// (`_exponential_values`).
fn exponential_values(a: &Basic, u: &Basic, c: &Basic, ctx: &Context) -> PolyResult<Option<ArgumentValues>> {
    use crate::core::logic::and_;
    use crate::core::relational::{eq, gt, lt, ne};
    use crate::sets::sets::contains;
    if !yes(a, Predicate::real) || !yes(c, Predicate::real) || yes(a, Predicate::positive) {
        return Ok(None);
    }
    let k: Basic = integer_dummy("k");
    let (zero, one, minus_one): (Basic, Basic, Basic) = (Basic::zero(), Basic::one(), Basic::negative_one());
    // (log(4)/(2*log(2)) is 1 with the logarithms of primes: the condition is decided at numbers)
    let ratio_ = |e: Basic| -> R {
        if crate::core::assumptions::is_number(&e) {
            cancel(&prime_logarithms(&e)?)
        } else {
            Ok(e)
        }
    };
    let (opposite, opposite_value): (Basic, Basic) = (neg(a)?, neg(c)?);
    // a < 0, a != -1
    let negative: Basic = and_(&[lt(a, &zero)?, ne(a, &minus_one)?]);
    let even: Basic = mul2(&int(2), &k)?;
    let mut found: Vec<Conditioned> = Vec::new();
    // (log(0) is zoo, where the condition c > 0 is false)
    let positive: Basic = and_(&[gt(a, &zero)?, ne(a, &one)?, gt(c, &zero)?]);
    found.push((finite_set(&[ratio_(div(&log(c)?, &log(a)?)?)?]), positive));
    found.push((crate::sets::sets::reals(), and_(&[eq(a, &one)?, eq(c, &one)?])));
    found.push((
        interval(&zero, &Basic::oo(), true, true)?,
        and_(&[eq(a, &zero)?, eq(c, &zero)?]),
    ));
    found.push((
        finite_set(std::slice::from_ref(&zero)),
        and_(&[eq(a, &zero)?, eq(c, &one)?]),
    ));
    found.push((
        finite_set(&[ratio_(div(&log(c)?, &log(&opposite)?)?)?]),
        and_(&[
            negative.clone(),
            gt(c, &zero)?,
            contains(
                &integers(),
                &ratio_(div(&log(c)?, &mul2(&int(2), &log(&opposite)?)?)?)?,
            )?,
        ]),
    ));
    let odd: Basic = div(
        &sub(&div(&log(&opposite_value)?, &log(&opposite)?)?, &one)?,
        &int(2),
    )?;
    found.push((
        finite_set(&[ratio_(div(&log(&opposite_value)?, &log(&opposite)?)?)?]),
        and_(&[negative, lt(c, &zero)?, contains(&integers(), &ratio_(odd)?)?]),
    ));
    found.push((image(&even, &k)?, and_(&[eq(a, &minus_one)?, eq(c, &one)?])));
    found.push((
        image(&add2(&even, &one)?, &k)?,
        and_(&[eq(a, &minus_one)?, eq(c, &minus_one)?]),
    ));
    Ok(Some((u.clone(), decided_not_false(found, ctx)?)))
}

/// `u**b = c` for a real exponent `b` free of `x` which is no rational
/// number: the real `u` by its sign. A positive `u` is `c**(1/b)` for
/// `c > 0` and `b != 0`. A negative one, `-t`, has the power
/// `t**b*exp(I*pi*b)`, a real number for an integer `b` only:
/// `u = -c**(1/b)` for an even `b` and `c > 0`, `u = -(-c)**(1/b)` for an
/// odd `b` and `c < 0`. `u = 0` for `c = 0` and `b > 0`, and every `u` for
/// `b = 0` and `c = 1`. As for the other functions, a `c` which is not real
/// is no value of the power (the principal power of a negative `u` with an
/// exponent which is no integer is not a real function). An exponent which
/// is not known to be real: [`complex_power_values`] (`_power_values`).
fn power_values(
    u: &Basic,
    b: &Basic,
    c: &Basic,
    x: &Basic,
    ctx: &Context,
    stand: &mut StandIns,
) -> PolyResult<Option<ArgumentValues>> {
    use crate::core::logic::and_;
    use crate::core::relational::{eq, gt, lt, ne};
    use crate::sets::sets::contains;
    if !u.has(x) || b.has(x) || b.is_rational_class() {
        return Ok(None);
    }
    if !yes(b, Predicate::real) {
        return complex_power_values(u, b, c, x, ctx, stand);
    }
    if is(b, Predicate::zero) != Some(false) && !is_polynomial_in(u, x) {
        // (at b = 0 every x at which u is defined: not written here)
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let nonzero_exponent: Basic = ne(b, &zero)?;
    let reciprocal: Basic = div(&int(1), b)?;
    let root = |t: &Basic| -> R { pow(t, &reciprocal) };
    let root_of_opposite = |t: &Basic| -> R { pow(&neg(t)?, &reciprocal) };
    let positive = |t: &Basic| -> R { gt(t, &Basic::zero()) };
    let negative = |t: &Basic| -> R { lt(t, &Basic::zero()) };
    let mut found: Vec<Conditioned> = vec![(
        finite_set(&[stand.value(&root)?]),
        and_(&[in_range(c, ctx, &positive)?, nonzero_exponent.clone()]),
    )];
    found.push((
        finite_set(&[neg(&stand.value(&root)?)?]),
        and_(&[
            in_range(c, ctx, &positive)?,
            contains(&integers(), &div(b, &int(2))?)?,
            nonzero_exponent,
        ]),
    ));
    found.push((
        finite_set(&[neg(&stand.value(&root_of_opposite)?)?]),
        and_(&[
            in_range(c, ctx, &negative)?,
            contains(&integers(), &div(&sub(b, &int(1))?, &int(2))?)?,
        ]),
    ));
    found.push((
        finite_set(std::slice::from_ref(&zero)),
        and_(&[eq(c, &zero)?, gt(b, &zero)?]),
    ));
    found.push((crate::sets::sets::reals(), and_(&[eq(b, &zero)?, eq(c, &int(1))?])));
    Ok(Some((u.clone(), decided_not_false(found, ctx)?)))
}

/// `u.is_polynomial(x) is True`.
fn is_polynomial_in(u: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        u,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true)
}

/// `u**b = c` for an exponent `b` free of `x` which is not known to be
/// real, `A = re(b)` and `B = im(b)`: the solutions of a real exponent
/// ([`power_values`]) under `B = 0`, and under `B != 0` the real `u` at
/// which the principal power `exp(b*log(u))` is the real number `c`. For
/// `u > 0` and `L = log(u)` the power is `exp(A*L)*exp(I*B*L)`, a real
/// number for `B*L = k*pi` with an integer `k`, and then it is
/// `(-1)**k*exp(A*L)`: `u = |c|**(1/A)` where `k = B*log|c|/(A*pi)` is an
/// integer of the parity of the sign of `c` (`A != 0`), and for `A = 0`
/// every `u = exp(k*pi/B)` with `k` of that parity where `|c| = 1`. For
/// `u = -t < 0` and `L = log(t)` the power is
/// `exp(A*L - B*pi)*exp(I*(B*L + A*pi))`, a real number for
/// `B*L + A*pi = k*pi`, and then it is `(-1)**k*exp(A*L - B*pi)`:
/// `u = -exp((log|c| + B*pi)/A)` where `k = A + B*(log|c| + B*pi)/(A*pi)`
/// is an integer of the parity of the sign of `c`, and for `A = 0` every
/// `u = -exp(k*pi/B)` with `k` of that parity where `|c| = exp(-B*pi)`.
/// `u = 0` for `c = 0` and `A > 0`. Under `B != 0` the power is no real
/// function, and a `c` which is not known to be real is a value of it as
/// well (`x = E` solves `x**I = exp(I)`): the same with its argument `t` in
/// the place of `0` and `pi`, `B*L = t` and `B*L + A*pi = t` up to
/// multiples of `2*pi`. (The equation was left unsolved.)
/// (`_complex_power_values`)
fn complex_power_values(
    u: &Basic,
    b: &Basic,
    c: &Basic,
    x: &Basic,
    ctx: &Context,
    stand: &mut StandIns,
) -> PolyResult<Option<ArgumentValues>> {
    use crate::core::logic::and_;
    use crate::core::relational::{eq, gt, lt, ne};
    use crate::functions::elementary::complexes as cx;
    use crate::sets::sets::contains;
    if !is_polynomial_in(u, x) {
        return Ok(None);
    }
    let mut found: Vec<Conditioned> = Vec::new();
    let a_part: Basic = cx::re(b)?;
    let b_part: Basic = cx::im(b)?;
    let abs_node = |e: &Basic| Basic::new(Head::Function(Function::Abs), vec![e.clone()]);
    let has_abs = |e: &Basic| e.preorder().iter().any(|n| n.is_function(Function::Abs));
    if has_abs(&a_part) || has_abs(&b_part) {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let pi: Basic = Basic::pi();
    if is(b, Predicate::real).is_none() {
        // the real exponent: a real symbol in its place, the exponent in the elements and its real
        // part in the conditions afterwards
        let exponent: Basic = dummy("b", &[(Predicate::real, true)]);
        let Some(real) = power_values(u, &exponent, c, x, ctx, stand)? else {
            return Ok(None);
        };
        let in_elements: HashMap<Basic, Basic> = rule(&[(exponent.clone(), b.clone())]);
        let in_conditions: HashMap<Basic, Basic> = rule(&[(exponent.clone(), a_part.clone())]);
        for value in stand.restoration.elements.values_mut() {
            *value = value.xreplace(&in_elements);
        }
        for value in stand.restoration.conditions.values_mut() {
            *value = value.xreplace(&in_conditions);
        }
        stand.restoration.elements.insert(exponent.clone(), b.clone());
        stand.restoration.conditions.insert(exponent, a_part.clone());
        for (values, condition) in real.1 {
            found.push((values, and_(&[eq(&b_part, &zero)?, condition])));
        }
    }
    let k: Basic = integer_dummy("k");
    let off: Basic = ne(&b_part, &zero)?;
    let two_pi: Basic = mul2(&int(2), &pi)?;
    let b_pi: Basic = mul2(&b_part, &pi)?;
    if !is_true(&real_value(c, ctx)?) {
        // a value which is not known to be real, by its modulus and its argument t: for u > 0 the power
        // is c for A*L = log|c| and B*L = t (mod 2*pi); for u < 0, A*L - B*pi = log|c| and
        // B*L + A*pi = t (mod 2*pi)
        let size_c: Basic = log(&abs_node(c))?;
        let angle: Basic = crate::functions::elementary::argument::arg(c)?;
        if is(&a_part, Predicate::zero) != Some(true) {
            found.push((
                finite_set(&[exp(&div(&size_c, &a_part)?)?]),
                and_(&[
                    off.clone(),
                    ne(&a_part, &zero)?,
                    ne(c, &zero)?,
                    contains(
                        &integers(),
                        &div(&sub(&div(&mul2(&b_part, &size_c)?, &a_part)?, &angle)?, &two_pi)?,
                    )?,
                ]),
            ));
            let shifted: Basic = add2(&size_c, &b_pi)?;
            found.push((
                finite_set(&[neg(&exp(&div(&shifted, &a_part)?)?)?]),
                and_(&[
                    off.clone(),
                    ne(&a_part, &zero)?,
                    ne(c, &zero)?,
                    contains(
                        &integers(),
                        &div(
                            &sub(
                                &add2(&div(&mul2(&b_part, &shifted)?, &a_part)?, &mul2(&a_part, &pi)?)?,
                                &angle,
                            )?,
                            &two_pi,
                        )?,
                    )?,
                ]),
            ));
        }
        if is(&a_part, Predicate::zero) != Some(false) {
            let step: Basic = div(&add2(&angle, &mul2(&mul2(&int(2), &k)?, &pi)?)?, &b_part)?;
            found.push((
                image(&exp(&step)?, &k)?,
                and_(&[off.clone(), eq(&a_part, &zero)?, eq(&abs_node(c), &int(1))?]),
            ));
            found.push((
                image(&neg(&exp(&step)?)?, &k)?,
                and_(&[off.clone(), eq(&a_part, &zero)?, eq(&abs_node(c), &exp(&neg(&b_pi)?)?)?]),
            ));
        }
        found.push((
            finite_set(std::slice::from_ref(&zero)),
            and_(&[off.clone(), eq(c, &zero)?, gt(&a_part, &zero)?]),
        ));
        return Ok(Some((u.clone(), decided_not_false(found, ctx)?)));
    }
    for sign in [1i64, -1] {
        let of_sign: Basic = if sign == 1 { gt(c, &zero)? } else { lt(c, &zero)? };
        if is_false(&of_sign) {
            continue;
        }
        let shift: Basic = if sign == 1 {
            zero.clone()
        } else {
            Basic::rational(Int::ONE, Int::from(2))?
        };
        let size: Basic = if sign == 1 { log(c)? } else { log(&neg(c)?)? };
        if is(&a_part, Predicate::zero) != Some(true) {
            found.push((
                finite_set(&[exp(&div(&size, &a_part)?)?]),
                and_(&[
                    off.clone(),
                    ne(&a_part, &zero)?,
                    of_sign.clone(),
                    contains(
                        &integers(),
                        &sub(
                            &div(&mul2(&b_part, &size)?, &mul2(&mul2(&int(2), &a_part)?, &pi)?)?,
                            &shift,
                        )?,
                    )?,
                ]),
            ));
            let shifted: Basic = add2(&size, &b_pi)?;
            found.push((
                finite_set(&[neg(&exp(&div(&shifted, &a_part)?)?)?]),
                and_(&[
                    off.clone(),
                    ne(&a_part, &zero)?,
                    of_sign.clone(),
                    contains(
                        &integers(),
                        &sub(
                            &div(
                                &add2(&a_part, &div(&mul2(&b_part, &shifted)?, &mul2(&a_part, &pi)?)?)?,
                                &int(2),
                            )?,
                            &shift,
                        )?,
                    )?,
                ]),
            ));
        }
        if is(&a_part, Predicate::zero) != Some(false) {
            let step: Basic = if sign == 1 {
                div(&mul2(&mul2(&int(2), &k)?, &pi)?, &b_part)?
            } else {
                div(&mul2(&add2(&mul2(&int(2), &k)?, &int(1))?, &pi)?, &b_part)?
            };
            found.push((
                image(&exp(&step)?, &k)?,
                and_(&[off.clone(), eq(&a_part, &zero)?, eq(c, &int(sign))?]),
            ));
            found.push((
                image(&neg(&exp(&step)?)?, &k)?,
                and_(&[
                    off.clone(),
                    eq(&a_part, &zero)?,
                    eq(c, &mul2(&int(sign), &exp(&neg(&b_pi)?)?)?)?,
                ]),
            ));
        }
    }
    found.push((
        finite_set(std::slice::from_ref(&zero)),
        and_(&[off, eq(c, &zero)?, gt(&a_part, &zero)?]),
    ));
    Ok(Some((u.clone(), decided_not_false(found, ctx)?)))
}

// -- functions defined by cases

/// The most cases of one formula (`_MAX_CASES`).
const MAX_CASES: usize = 48;

/// A condition on the unknown with the value of a function there.
type Case = (Basic, Basic);

/// Whether `e` is a real number at every real `x`, by the assumptions of
/// its other symbols (`_real_valued`).
fn real_valued(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let real_x: Basic = dummy(&symbol_name(x), &[(Predicate::real, true)]);
    Ok(yes(&xreplace(e, &rule(&[(x.clone(), real_x)]))?, Predicate::real))
}

fn is_case_function(n: &Basic) -> bool {
    matches!(n.head(), Head::Piecewise)
        || matches!(
            n.head(),
            Head::Function(Function::Abs | Function::Sign | Function::Max | Function::Min | Function::Heaviside)
        )
}

/// The cases of a function defined by cases on the sign of real arguments:
/// the conditions on the unknown, which exclude each other, with the
/// values. `None` when an argument is not known to be real at the real `x`
/// (`_cases_of`).
fn cases_of(atom: &Basic, x: &Basic) -> PolyResult<Option<Vec<Case>>> {
    use crate::core::logic::and_;
    use crate::core::relational::{eq, ge, gt, le, lt};
    let zero: Basic = Basic::zero();
    // (the arguments of the functions; the pairs of a Piecewise are no expressions)
    let arguments: Vec<Basic> = if matches!(atom.head(), Head::Piecewise) {
        Vec::new()
    } else {
        atom.args().to_vec()
    };
    let heaviside: bool = atom.is_function(Function::Heaviside) && arguments.len() == 2;
    if atom.is_function(Function::Abs) || atom.is_function(Function::Sign) || heaviside {
        let u: &Basic = &arguments[0];
        if !real_valued(u, x)? {
            return Ok(None);
        }
        if atom.is_function(Function::Abs) {
            return Ok(Some(vec![(ge(u, &zero)?, u.clone()), (lt(u, &zero)?, neg(u)?)]));
        }
        if atom.is_function(Function::Sign) {
            return Ok(Some(vec![
                (gt(u, &zero)?, int(1)),
                (lt(u, &zero)?, int(-1)),
                (eq(u, &zero)?, zero.clone()),
            ]));
        }
        let mut cases: Vec<Case> = vec![(gt(u, &zero)?, int(1)), (lt(u, &zero)?, zero.clone())];
        if yes(&arguments[1], Predicate::finite) || !arguments[1].free_symbols().is_empty() {
            cases.push((eq(u, &zero)?, arguments[1].clone()));
        }
        return Ok(Some(cases));
    }
    if atom.is_function(Function::Max) || atom.is_function(Function::Min) {
        if arguments.len() != atom.args().len() {
            return Ok(None);
        }
        for u in &arguments {
            if !real_valued(u, x)? {
                return Ok(None);
            }
        }
        let largest: bool = atom.is_function(Function::Max);
        let mut cases: Vec<Case> = Vec::new();
        for (i, u) in arguments.iter().enumerate() {
            // the first of the arguments which are the largest (the smallest)
            let mut parts: Vec<Basic> = Vec::new();
            for v in &arguments[..i] {
                parts.push(if largest { gt(u, v)? } else { lt(u, v)? });
            }
            for v in &arguments[i + 1..] {
                parts.push(if largest { ge(u, v)? } else { le(u, v)? });
            }
            cases.push((and_(&parts), u.clone()));
        }
        return Ok(Some(cases));
    }
    if matches!(atom.head(), Head::Piecewise) {
        let mut cases: Vec<Case> = Vec::new();
        let mut earlier: Vec<Basic> = Vec::new();
        for pair in atom.args() {
            if !matches!(pair.head(), Head::ExprCondPair) {
                return Ok(None);
            }
            let condition: &Basic = &pair.args()[1];
            if !relations_only(condition) {
                return Ok(None);
            }
            for relation in atoms(condition) {
                if !(real_valued(&relation.args()[0], x)? && real_valued(&relation.args()[1], x)?) {
                    return Ok(None);
                }
            }
            let mut parts: Vec<Basic> = earlier.clone();
            parts.push(condition.clone());
            cases.push((and_(&parts), pair.args()[0].clone()));
            earlier.push(negated(condition)?);
        }
        return Ok(Some(cases));
    }
    Ok(None)
}

/// Whether a condition is made of relations by `And`, `Or` and `Not` only
/// (`_relations_only`).
fn relations_only(b: &Basic) -> bool {
    match b.head() {
        Head::Relational(_) | Head::BooleanTrue | Head::BooleanFalse => true,
        Head::And | Head::Or | Head::Not => b.args().iter().all(relations_only),
        _ => false,
    }
}

/// The negation of a condition made of relations, with no `Not` in it: the
/// opposite relations (the sides are real numbers) (`_negated`).
fn negated(b: &Basic) -> R {
    use crate::core::logic::{and_, or_};
    match b.head() {
        Head::BooleanTrue => Ok(false_()),
        Head::BooleanFalse => Ok(true_()),
        Head::Relational(op) => {
            let opposite: RelOp = match op {
                RelOp::Lt => RelOp::Ge,
                RelOp::Le => RelOp::Gt,
                RelOp::Gt => RelOp::Le,
                RelOp::Ge => RelOp::Lt,
                RelOp::Eq => RelOp::Ne,
                RelOp::Ne => RelOp::Eq,
            };
            relation(opposite, &b.args()[0], &b.args()[1])
        }
        Head::Not => Ok(b.args()[0].clone()),
        Head::And => Ok(or_(&b
            .args()
            .iter()
            .map(negated)
            .collect::<PolyResult<Vec<Basic>>>()?)),
        Head::Or => Ok(and_(&b.args().iter().map(negated).collect::<PolyResult<Vec<Basic>>>()?)),
        _ => Err(crate::error::PolyError::Type(format!(
            "expected a condition made of relations, got {}",
            b
        ))),
    }
}

/// A function of `x` defined by cases in the formula, none other inside it
/// (`_case_function`).
pub(crate) fn case_function(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut found: Vec<(i64, Basic)> = Vec::new();
    for a in formula.atoms(Some(&is_case_function)) {
        if a.has(x) {
            found.push((operations(&a)?, a));
        }
    }
    found.sort_by_key(|(count, _)| *count);
    for (_, a) in &found {
        if !found.iter().any(|(_, o)| o != a && a.has(o)) {
            return Ok(Some(a.clone()));
        }
    }
    Ok(None)
}

/// Whether a region of the real line given by polynomial relations with
/// rational coefficients is empty (`_empty_region`).
fn empty_region(region: &Basic, x: &Basic) -> PolyResult<bool> {
    if is_false(region) {
        return Ok(true);
    }
    if is_true(region) || !relations_only(region) || region.free_symbols() != std::iter::once(x.clone()).collect() {
        return Ok(false);
    }
    if !polynomial(region, x)? {
        return Ok(false);
    }
    let solved: Basic = cad_set(region, x)?;
    Ok(matches!(solved.head(), Head::EmptySet))
}

/// A region of the real line (a condition on `x`) with a formula there.
type Leaf = (Basic, Basic);

/// The formula on each region of the real line where its functions defined
/// by cases are one expression: the pairs of the region (a condition on
/// `x`) and of the formula without these functions there. `None` without
/// such a function, when one is not written by cases here, or beyond
/// [`MAX_CASES`] cases (`_leaves`).
fn leaves(formula: &Basic, x: &Basic) -> PolyResult<Option<Vec<Leaf>>> {
    if case_function(formula, x)?.is_none() {
        return Ok(None);
    }
    let mut pending: Vec<Leaf> = vec![(true_(), formula.clone())];
    let mut found: Vec<Leaf> = Vec::new();
    while let Some((region, current)) = pending.pop() {
        let Some(atom) = case_function(&current, x)? else {
            found.push((region, current));
            continue;
        };
        let Some(cases) = cases_of(&atom, x)? else {
            return Ok(None);
        };
        for (condition, value) in cases {
            let inside: Basic = crate::core::logic::and_(&[region.clone(), condition]);
            if empty_region(&inside, x)? {
                continue;
            }
            let mut there: Basic = replaced_where_defined(&current, &atom, &value, x)?;
            there = map_atoms(&there, &mut |a| {
                let (op, l, r) = rel_parts(a);
                relation(op, &l, &r)
            })?;
            if is_false(&there) {
                continue;
            }
            pending.push((inside, there));
        }
        if pending.len() + found.len() > MAX_CASES {
            return Ok(None);
        }
    }
    Ok(Some(found))
}

/// A product without its factors which are positive numbers and not
/// rational (`a` for `a*exp(-1)`): it has the same sign
/// (`_without_positive_factors`).
fn without_positive_factors(e: &Basic) -> R {
    if !e.is_mul() {
        return Ok(e.clone());
    }
    let kept: Vec<Basic> = e
        .args()
        .iter()
        .filter(|f| f.is_rational_class() || !(crate::core::assumptions::is_number(f) && yes(f, Predicate::positive)))
        .cloned()
        .collect();
    if kept.len() == e.args().len() {
        return Ok(e.clone());
    }
    crate::core::mul::mul(&kept)
}

/// A formula free of the unknown as a condition on the parameters which no
/// value of them makes an error of the core: the inequalities by
/// [`super::solvers::sign_statement`] (`_parameter_statement`).
pub(crate) fn parameter_statement(formula: &Basic) -> R {
    use super::solvers::{root_equation, sign_statement, SignOp};
    map_atoms(formula, &mut |a| {
        let (op, l, r) = rel_parts(a);
        if let Some(sign_op) = SignOp::of(op) {
            return sign_statement(&without_positive_factors(&sub(&l, &r)?)?, sign_op);
        }
        if op == RelOp::Eq
            && l.is_function(Function::Log)
            && crate::core::assumptions::is_number(&r)
            && yes(&r, Predicate::real)
        {
            // (Eq(a, 1) for Eq(log(a), 0))
            return crate::core::relational::eq(&l.args()[0], &exp(&r)?);
        }
        if matches!(op, RelOp::Eq | RelOp::Ne) {
            // (a principal root equal to a number, as the value of the parameter)
            if let Some(solved) = root_equation(&sub(&l, &r)?)? {
                if op == RelOp::Eq {
                    return Ok(solved);
                }
                if rel_op(&solved).is_some() {
                    return crate::core::relational::ne(&solved.args()[0], &solved.args()[1]);
                }
                return Ok(if is_false(&solved) { true_() } else { false_() });
            }
        }
        Ok(a.clone())
    })
}

/// A condition on the parameters written on the parameters themselves: the
/// inequalities as statements which no value of the parameters makes an
/// error of the core, an equation or an inequation between a principal
/// root and a number as the value of the parameter, the relations on one
/// real parameter as the intervals and points of their solution set
/// (`parameter_condition`): `Ne(a, 10 - 6*sqrt(3))` for `Ne((-a)**(1/3),
/// -1 + sqrt(3))`.
pub fn parameter_condition(condition: &Basic) -> R {
    tidy(&parameter_statement(condition)?)
}

/// The real `x` of a region as sets under conditions on the parameters (a
/// region with a parameter, `x**2 - r >= 0` for `Abs(x**2 - r)`, is the
/// real line for `r <= 0` and two half-lines for `r > 0`); `None` when it
/// is not solved (`_region_cases`).
fn region_cases(region: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Vec<ConditionedSet>>> {
    let Some(found) = solve_real(region, x, ctx)? else {
        return Ok(None);
    };
    let members: Vec<Basic> = if matches!(found.head(), Head::Union) {
        found.args().to_vec()
    } else {
        vec![found]
    };
    let mut cases: Vec<ConditionedSet> = Vec::new();
    for member in members {
        let mut part: Basic = member;
        let mut condition: Basic = true_();
        if matches!(part.head(), Head::ConditionSet)
            && part.args()[0] == *x
            && !part.args()[1].free_symbols().contains(x)
        {
            condition = part.args()[1].clone();
            part = part.args()[2].clone();
        }
        if has_head(&part, is_condition_set) {
            return Ok(None);
        }
        cases.push((condition, part));
    }
    Ok(Some(cases))
}

/// The condition on the parameters under which the value `e` of `x` is in
/// the region (and is a real number, when this is not known)
/// (`_at_element`).
fn at_element(region: &Basic, x: &Basic, e: &Basic, real: bool) -> R {
    use super::solvers::{sign_statement, SignOp};
    let mut statement = |a: &Basic| -> R {
        let (op, l, r) = rel_parts(a);
        if yes(&l, Predicate::infinite) || yes(&r, Predicate::infinite) {
            // x < oo, of the relations of an unbounded interval: a real number is finite
            let less: bool = matches!(op, RelOp::Lt | RelOp::Le);
            let below: &Basic = if less { &l } else { &r };
            let above: &Basic = if less { &r } else { &l };
            let (oo, moo) = (Basic::oo(), Basic::negative_oo());
            if SignOp::of(op).is_some() && (*below == moo || *above == oo) && *below != oo && *above != moo {
                return Ok(true_());
            }
            return Ok(false_());
        }
        let difference: Basic = crate::core::subs::subs(&sub(&l, &r)?, x, e)?;
        match SignOp::of(op) {
            Some(sign_op) => sign_statement(&difference, sign_op),
            None => relation(op, &difference, &Basic::zero()),
        }
    };
    let mut linear = |a: &Basic| -> R {
        // a polynomial relation of a higher degree as the relations of its solution set, which
        // compare the unknown with numbers: x**2 - 1 >= 0 as (x <= -1) | (x >= 1)
        let (_, l, r) = rel_parts(a);
        let cs: Option<Vec<(i64, Basic)>> = coefficients(&sub(&l, &r)?, x)?;
        let single: bool = a.free_symbols() == std::iter::once(x.clone()).collect();
        let Some(cs) = cs else { return Ok(a.clone()) };
        if !single || cs.iter().map(|(d, _)| *d).max().unwrap_or(0) < 2 || !polynomial(a, x)? {
            return Ok(a.clone());
        }
        let solved: Basic = cad_solution(a, x)?;
        if matches!(solved.head(), Head::EmptySet) {
            return Ok(false_());
        }
        if matches!(solved.head(), Head::Reals) {
            return Ok(true_());
        }
        if matches!(solved.head(), Head::Interval | Head::FiniteSet | Head::Union)
            && !has_head(&solved, is_condition_set)
        {
            let written: Basic = crate::sets::sets::as_relational(&solved, x)?;
            if relations_only(&written) {
                return Ok(written);
            }
        }
        Ok(a.clone())
    };
    let inside: Basic = map_atoms(&map_atoms(region, &mut linear)?, &mut statement)?;
    Ok(if real {
        crate::core::logic::and_(&[sign_statement(e, SignOp::Real)?, inside])
    } else {
        inside
    })
}

/// The half-line (or the point) of a relation between the parameter and a
/// real number which is not a rational one, the relation linear in the
/// parameter with a rational coefficient (`r > 3/2 - sqrt(17)/2`, `r -
/// IndexedRoot(r**3 - r - 1, r, 0) >= 0`); `None` for another relation
/// (`_bound_interval`).
fn bound_interval(c: &Basic, parameter: &Basic) -> PolyResult<Option<Basic>> {
    let Some(op) = rel_op(c).filter(|op| is_inequality(*op) || *op == RelOp::Eq) else {
        return Ok(None);
    };
    let (_, l, r) = rel_parts(c);
    let Some(cs) = coefficients(&sub(&l, &r)?, parameter)? else {
        return Ok(None);
    };
    if cs.iter().any(|(d, _)| *d != 0 && *d != 1) || coefficient_at(&cs, 1).is_none() {
        return Ok(None);
    }
    let zero: Basic = Basic::zero();
    let slope: Basic = coefficient_at(&cs, 1).expect("linear").clone();
    let constant: Basic = coefficient_at(&cs, 0).unwrap_or(&zero).clone();
    if slope.as_rational().is_none()
        || !constant.free_symbols().is_empty()
        || !yes(&constant, Predicate::real)
        || yes(&constant, Predicate::rational)
    {
        return Ok(None);
    }
    let bound: Basic = div(&neg(&constant)?, &slope)?;
    if op == RelOp::Eq {
        return Ok(Some(finite_set(std::slice::from_ref(&bound))));
    }
    Ok(Some(half_line(
        if yes(&slope, Predicate::positive) {
            op
        } else {
            flipped(op)
        },
        &bound,
    )?))
}

/// The set of the real values of the parameter at which a condition holds:
/// for polynomial relations with rational coefficients their solution set,
/// for a bound by a real number which is not rational its half-line
/// ([`bound_interval`]: the ends of conditions solved before), for
/// conjunctions and disjunctions of these the intersection and the union.
/// `None` for another condition, or where the ends are not compared
/// (`_condition_set`).
fn condition_set(condition: &Basic, parameter: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(condition) {
        return Ok(Some(crate::sets::sets::reals()));
    }
    if is_false(condition) {
        return Ok(Some(empty_set()));
    }
    if polynomial(condition, parameter)? {
        return Ok(Some(solved_condition(condition, parameter)?));
    }
    let found: Option<Basic> = if matches!(condition.head(), Head::And | Head::Or) {
        let mut members: Vec<Basic> = Vec::new();
        for c in condition.args() {
            let Some(member) = condition_set(c, parameter)? else {
                return Ok(None);
            };
            members.push(member);
        }
        Some(if matches!(condition.head(), Head::And) {
            intersection(&members)?
        } else {
            union(&members)?
        })
    } else {
        match bound_interval(condition, parameter)? {
            Some(found) => Some(found),
            None => solved_relation(condition, parameter)?,
        }
    };
    match found {
        Some(found) if !has_head(&found, is_intersection) && !has_head(&found, is_condition_set) => Ok(Some(found)),
        _ => Ok(None),
    }
}

thread_local! {
    /// The solved relations, kept (the `lru_cache` of `_solved_relation`).
    static SOLVED_RELATIONS: std::cell::RefCell<HashMap<(Basic, Basic), Option<Basic>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// The set of the real values of the parameter at which a relation which
/// is not polynomial in it holds (`1 - exp(r) > 0`, `Abs(r) < 1`, of a
/// statement on the unknown whose bound is a function of the parameter),
/// for a relation between real expressions with no other symbol: by the
/// real solver, where it gives intervals and points with real numbers for
/// ends; `None` otherwise (`_solved_relation`, kept).
fn solved_relation(condition: &Basic, parameter: &Basic) -> PolyResult<Option<Basic>> {
    if rel_op(condition).is_none() {
        return Ok(None);
    }
    let (_, l, r) = rel_parts(condition);
    if condition.free_symbols() != std::iter::once(parameter.clone()).collect()
        || !yes(parameter, Predicate::real)
        || !yes(&sub(&l, &r)?, Predicate::real)
    {
        return Ok(None);
    }
    let key: (Basic, Basic) = (condition.clone(), parameter.clone());
    if let Some(found) = SOLVED_RELATIONS.with(|kept| kept.borrow().get(&key).cloned()) {
        return Ok(found);
    }
    let ctx: Context = Context {
        solver: None,
        decide: None,
        depth: 0,
        lambert: false,
    };
    let timeout: Option<f64> = crate::settings::settings().timeout;
    let solved: Option<Basic> =
        crate::timeout::attempt_within(timeout, || solve_transcendental_inner(condition, parameter, &ctx))?.flatten();
    let found: Option<Basic> = match solved {
        None => None,
        Some(solved) => {
            let members: Vec<Basic> = if matches!(solved.head(), Head::Union) {
                solved.args().to_vec()
            } else {
                vec![solved.clone()]
            };
            let mut written: bool = true;
            for member in &members {
                let ends: Vec<Basic> = match member.head() {
                    Head::EmptySet | Head::Reals => continue,
                    Head::Interval => {
                        let (start, end, _, _) = interval_parts(member);
                        vec![start, end]
                    }
                    Head::FiniteSet => member.args().to_vec(),
                    _ => {
                        written = false;
                        break;
                    }
                };
                // (the ends of the real solver are real numbers: tan(1), which the core does not know to be one)
                if ends
                    .iter()
                    .any(|end| !end.free_symbols().is_empty() || is(end, Predicate::extended_real) == Some(false))
                {
                    written = false;
                    break;
                }
            }
            if written {
                Some(solved)
            } else {
                None
            }
        }
    };
    SOLVED_RELATIONS.with(|kept| {
        let mut kept = kept.borrow_mut();
        if kept.len() >= SOLVED_CONDITIONS_KEPT {
            kept.clear();
        }
        kept.insert(key, found.clone());
    });
    Ok(found)
}

/// A condition tidied ([`tidy`]), and whether it was rewritten (Python's
/// `tidied is not condition`).
pub(crate) struct Tidied {
    pub condition: Basic,
    pub rewritten: bool,
}

/// A condition on one real parameter made of polynomial relations with
/// rational coefficients as the relations of its solution set (`r >= 2`
/// for `(r/2 - 1 >= 0) & (r/2 + 1 >= 0)`); the same on `re(a)` beside
/// `Eq(im(a), 0)`. Another condition as it is (`_tidy`).
pub fn tidy(condition: &Basic) -> R {
    Ok(tidy_rewritten(condition)?.condition)
}

/// [`tidy`], with whether the condition was rewritten.
pub(crate) fn tidy_rewritten(condition: &Basic) -> PolyResult<Tidied> {
    let unchanged = || Tidied {
        condition: condition.clone(),
        rewritten: false,
    };
    let parts: Vec<Basic> = conjuncts_of(condition);
    let mut real: Vec<Basic> = Vec::new();
    let mut of_real: Vec<Basic> = Vec::new();
    for c in &parts {
        if let Some(symbol) = real_part_symbol(c) {
            real.push(c.clone());
            of_real.push(symbol);
        }
    }
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    if of_real.len() == 1 {
        let d: Basic = dummy("t", &[(Predicate::real, true)]);
        forward.insert(re_node(&of_real[0]), d.clone());
        back.insert(d, re_node(&of_real[0]));
    } else if !of_real.is_empty() {
        return Ok(unchanged());
    }
    let mut rest: Basic = crate::core::logic::and_(
        &parts
            .iter()
            .filter(|c| !real.contains(c))
            .cloned()
            .collect::<Vec<Basic>>(),
    );
    if !forward.is_empty() {
        rest = rest.xreplace(&forward);
    }
    let symbols = rest.free_symbols();
    if symbols.len() != 1 || !relations_only(&rest) {
        return Ok(unchanged());
    }
    let parameter: Basic = symbols.into_iter().next().expect("one symbol");
    if !yes(&parameter, Predicate::real) {
        return Ok(unchanged());
    }
    // (with the bounds which are not rational numbers, the ends of conditions tidied before: (r > -3) &
    // (r > 3/2 - sqrt(17)/2) was left so)
    let Some(solved) = condition_set(&rest, &parameter)? else {
        return Ok(unchanged());
    };
    if matches!(solved.head(), Head::EmptySet) {
        return Ok(Tidied {
            condition: false_(),
            rewritten: true,
        });
    }
    // (a union of intervals and points as the disjunction of their relations: Eq(a, 0) | (a >= 1) for
    // (a >= 0) & (-a**2 + a <= 0), which was left as it was)
    let mut members: Vec<Basic> = Vec::new();
    let pieces: Vec<Basic> = if matches!(solved.head(), Head::Union) {
        solved.args().to_vec()
    } else {
        vec![solved]
    };
    let mut index: usize = 0;
    while index < pieces.len() {
        let member: &Basic = &pieces[index];
        index += 1;
        match member.head() {
            Head::Reals => members.push(true_()),
            Head::Interval => {
                // (intervals which meet at an end which neither holds are one interval without the point:
                // Ne(a, 0) for (a < 0) | (a > 0))
                let (start, mut end, left_open, mut right_open) = interval_parts(member);
                let mut holes: Vec<Basic> = Vec::new();
                while index < pieces.len() && right_open {
                    let following: &Basic = &pieces[index];
                    if !matches!(following.head(), Head::Interval) {
                        break;
                    }
                    let (following_start, following_end, following_left_open, following_right_open) =
                        interval_parts(following);
                    if following_start != end || !following_left_open {
                        break;
                    }
                    holes.push(end.clone());
                    end = following_end;
                    right_open = following_right_open;
                    index += 1;
                }
                let whole: Basic = interval(&start, &end, left_open, right_open)?;
                let mut statements: Vec<Basic> = vec![if matches!(whole.head(), Head::Reals) {
                    true_()
                } else {
                    crate::sets::sets::as_relational(&whole, &parameter)?
                }];
                for hole in &holes {
                    statements.push(crate::core::relational::ne(&parameter, hole)?);
                }
                members.push(crate::core::logic::and_(&statements));
            }
            Head::FiniteSet => members.push(crate::sets::sets::as_relational(member, &parameter)?),
            _ => return Ok(unchanged()),
        }
    }
    // the parameter on the left: r >= 2 for 2 <= r
    let tidied: Basic = parameter_on_the_left(&crate::core::logic::or_(&members))?;
    let mut all: Vec<Basic> = real;
    all.push(tidied.xreplace(&back));
    Ok(Tidied {
        condition: crate::core::logic::and_(&all),
        rewritten: true,
    })
}

/// A set under a condition on the parameters.
pub type ConditionedSet = (Basic, Basic);

/// The part of a solution set inside a region of the real line, as sets
/// under conditions on the parameters: the elements of a finite set at
/// which the region holds ([`at_element`]), another set met with the
/// solved region. `None` when this is not written (`_within`).
fn within(solved: &Basic, region: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Vec<ConditionedSet>>> {
    if matches!(solved.head(), Head::EmptySet) {
        return Ok(Some(vec![]));
    }
    if matches!(solved.head(), Head::Union) {
        let mut parts: Vec<ConditionedSet> = Vec::new();
        for member in solved.args() {
            let Some(part) = within(member, region, x, ctx)? else {
                return Ok(None);
            };
            parts.extend(part);
        }
        return Ok(Some(parts));
    }
    if matches!(solved.head(), Head::ConditionSet) {
        if solved.args()[0] != *x || solved.args()[1].free_symbols().contains(x) {
            return Ok(None);
        }
        let Some(inner) = within(&solved.args()[2], region, x, ctx)? else {
            return Ok(None);
        };
        return Ok(Some(
            inner
                .into_iter()
                .map(|(condition, members)| {
                    (
                        crate::core::logic::and_(&[solved.args()[1].clone(), condition]),
                        members,
                    )
                })
                .collect(),
        ));
    }
    let mut solved: Basic = solved.clone();
    let mut real: bool = false;
    let reals: Basic = crate::sets::sets::reals();
    if matches!(solved.head(), Head::Intersection) && solved.args().len() == 2 && solved.args().contains(&reals) {
        let other: Basic = solved
            .args()
            .iter()
            .find(|a| **a != reals)
            .expect("the other set")
            .clone();
        if matches!(other.head(), Head::FiniteSet) {
            solved = other;
            real = true;
        }
    }
    if matches!(solved.head(), Head::FiniteSet) {
        if has_head(&solved, |h| matches!(h, Head::Piecewise)) {
            // (roots which are cases themselves: not written under one condition)
            return Ok(None);
        }
        let mut result: Vec<ConditionedSet> = Vec::new();
        for e in solved.args() {
            result.push((at_element(region, x, e, real)?, finite_set(std::slice::from_ref(e))));
        }
        return Ok(Some(result));
    }
    if has_head(&solved, is_condition_set) {
        return Ok(None);
    }
    if is_true(region) {
        return Ok(Some(vec![(true_(), solved)]));
    }
    let Some(regions) = region_cases(region, x, ctx)? else {
        return Ok(None);
    };
    let mut found: Vec<ConditionedSet> = Vec::new();
    for (where_, inside) in regions {
        for (condition, members) in interval_cases(&intersection(&[solved.clone(), inside])?)? {
            found.push((crate::core::logic::and_(&[where_.clone(), condition]), members));
        }
    }
    Ok(Some(found))
}

/// An end of an interval under a condition on the parameters.
struct EndCase {
    condition: Basic,
    end: Basic,
    open: bool,
}

/// An interval under a condition on the parameters, by its ends.
struct IntervalCase {
    condition: Basic,
    start: Basic,
    left_open: bool,
    end: Basic,
    right_open: bool,
}

/// The lower (upper) end of the intersection of two intervals from their
/// lower (upper) ends: the larger (smaller) one, an open one when they are
/// equal; by cases on the parameters when the order of the ends is not
/// known (`_winning_end`).
fn winning_end(
    first: &Basic,
    first_open: bool,
    second: &Basic,
    second_open: bool,
    lower: bool,
) -> PolyResult<Vec<EndCase>> {
    if first == second {
        return Ok(vec![EndCase {
            condition: true_(),
            end: first.clone(),
            open: first_open || second_open,
        }]);
    }
    // an infinite end beside another one (the ends with parameters are real numbers where their sets are
    // kept: sqrt(r + 1) < oo was asked as the sign of sqrt(r + 1) - oo, and was false)
    let unbounded: Basic = if lower { Basic::negative_oo() } else { Basic::oo() };
    if *second == unbounded {
        return Ok(vec![EndCase {
            condition: true_(),
            end: first.clone(),
            open: first_open,
        }]);
    }
    if *first == unbounded {
        return Ok(vec![EndCase {
            condition: true_(),
            end: second.clone(),
            open: second_open,
        }]);
    }
    let difference: Basic = if lower {
        sub(first, second)?
    } else {
        sub(second, first)?
    };
    if yes(&difference, Predicate::extended_positive) {
        return Ok(vec![EndCase {
            condition: true_(),
            end: first.clone(),
            open: first_open,
        }]);
    }
    if yes(&difference, Predicate::extended_negative) {
        return Ok(vec![EndCase {
            condition: true_(),
            end: second.clone(),
            open: second_open,
        }]);
    }
    // at equal ends the open one is the end
    let at_equality: bool = first_open || !second_open;
    let (wins, loses): (Basic, Basic) = if lower {
        (
            relation(if at_equality { RelOp::Ge } else { RelOp::Gt }, first, second)?,
            relation(if at_equality { RelOp::Lt } else { RelOp::Le }, first, second)?,
        )
    } else {
        (
            relation(if at_equality { RelOp::Le } else { RelOp::Lt }, first, second)?,
            relation(if at_equality { RelOp::Gt } else { RelOp::Ge }, first, second)?,
        )
    };
    Ok(vec![
        EndCase {
            condition: order_statement(&wins)?,
            end: first.clone(),
            open: first_open,
        },
        EndCase {
            condition: order_statement(&loses)?,
            end: second.clone(),
            open: second_open,
        },
    ])
}

/// The order of two ends of intervals as a condition on the parameters
/// ([`parameter_statement`]). The sign of a difference of two roots of real
/// parameters, `(-b)**(1/3) - sqrt(2 - a)`, is written there on its real and
/// imaginary parts, with `atan2(0, -b)`, which is no number at `b = 0`: the
/// end `0` was lost there (`solve(x**3 + b <= 0, x, x**2 < 2 - a,
/// domain=Reals)` was empty at `a = 1`, `b = 0`). The ends are real numbers
/// where their sets are kept: such an order is the relation itself, beside
/// the statements that the two ends are real numbers (`_order_statement`).
fn order_statement(order: &Basic) -> R {
    use super::solvers::{sign_statement, SignOp};
    let written: Basic = parameter_statement(order)?;
    if rel_op(order).is_none() || !on_parts(&written) {
        return Ok(written);
    }
    let real: Basic = crate::core::logic::and_(&[
        sign_statement(&order.args()[0], SignOp::Real)?,
        sign_statement(&order.args()[1], SignOp::Real)?,
    ]);
    Ok(if on_parts(&real) {
        written
    } else {
        crate::core::logic::and_(&[real, order.clone()])
    })
}

/// Whether a condition is written on the real and imaginary parts of an
/// expression (`_on_parts`).
fn on_parts(condition: &Basic) -> bool {
    condition
        .preorder()
        .iter()
        .any(|n| is_function(n, &[Function::Re, Function::Im, Function::Arg, Function::Atan2]))
}

/// A set as sets under conditions on the parameters, with every
/// intersection of intervals with symbolic ends written as one interval by
/// cases on the order of the ends: `Interval.open(a, oo)` under `a >= 0`
/// and `Interval(0, oo)` under `a < 0` for `Intersection(Interval(0, oo),
/// Interval.open(a, oo))` (an interval whose lower end is above its upper
/// end at some values of the parameters is empty there). The members of a
/// union separately; another set as it is, under `true`
/// (`interval_cases`).
pub fn interval_cases(s: &Basic) -> PolyResult<Vec<ConditionedSet>> {
    if matches!(s.head(), Head::Union) {
        let mut parts: Vec<ConditionedSet> = Vec::new();
        for member in s.args() {
            parts.extend(interval_cases(member)?);
        }
        return Ok(parts);
    }
    if !matches!(s.head(), Head::Intersection) || !s.args().iter().all(|m| matches!(m.head(), Head::Interval)) {
        return Ok(vec![(true_(), s.clone())]);
    }
    let intervals: Vec<(Basic, Basic, bool, bool)> = s.args().iter().map(interval_parts).collect();
    let (start, end, left_open, right_open) = intervals[0].clone();
    let mut cases: Vec<IntervalCase> = vec![IntervalCase {
        condition: true_(),
        start,
        left_open,
        end,
        right_open,
    }];
    for (other_start, other_end, other_left_open, other_right_open) in &intervals[1..] {
        let mut met: Vec<IntervalCase> = Vec::new();
        for case in &cases {
            for below in winning_end(&case.start, case.left_open, other_start, *other_left_open, true)? {
                for above in winning_end(&case.end, case.right_open, other_end, *other_right_open, false)? {
                    let both: Basic = crate::core::logic::and_(&[
                        case.condition.clone(),
                        below.condition.clone(),
                        above.condition.clone(),
                    ]);
                    if !is_false(&both) {
                        met.push(IntervalCase {
                            condition: both,
                            start: below.end.clone(),
                            left_open: below.open,
                            end: above.end.clone(),
                            right_open: above.open,
                        });
                    }
                }
            }
        }
        cases = met;
    }
    let mut found: Vec<ConditionedSet> = Vec::new();
    for case in cases {
        let members: Basic = match interval(&case.start, &case.end, case.left_open, case.right_open) {
            Ok(members) => members,
            Err(crate::error::PolyError::Value(_)) => return Ok(vec![(true_(), s.clone())]),
            Err(error) => return Err(error),
        };
        if matches!(members.head(), Head::EmptySet) {
            continue;
        }
        for alternative in alternatives(&tidy(&case.condition)?) {
            if is_false(&alternative) {
                continue;
            }
            for nonempty in alternatives(&where_not_empty(&alternative, &members)?) {
                if !is_false(&nonempty) {
                    found.push((nonempty, members.clone()));
                }
            }
        }
    }
    Ok(found)
}

/// A condition on the parameters joined with the statement that the
/// interval `members` is not empty, where the two together are a plain
/// condition on the parameter (`r > 0` for `[1, sqrt(r + 1))` under `r >=
/// -1`; `false` for an interval which is empty wherever its condition
/// holds, `(1, -a)` under `a > 0`). The condition itself for another set,
/// for an interval with an infinite end or without a condition, and where
/// the two are not written so (`_where_not_empty`).
pub(crate) fn where_not_empty(condition: &Basic, members: &Basic) -> R {
    if !matches!(members.head(), Head::Interval) || is_true(condition) || is_false(condition) {
        return Ok(condition.clone());
    }
    let (start, end, left_open, right_open) = interval_parts(members);
    if yes(&start, Predicate::infinite)
        || yes(&end, Predicate::infinite)
        || (start.free_symbols().is_empty() && end.free_symbols().is_empty())
    {
        return Ok(condition.clone());
    }
    let op: RelOp = if !(left_open || right_open) {
        RelOp::Le
    } else {
        RelOp::Lt
    };
    let ordered: Basic = relation(op, &start, &end)?;
    let conjunction: Basic = crate::core::logic::and_(&[condition.clone(), parameter_statement(&ordered)?]);
    let nonempty: Tidied = tidy_rewritten(&conjunction)?;
    if is_false(&nonempty.condition) {
        return Ok(false_());
    }
    Ok(if nonempty.rewritten {
        nonempty.condition
    } else {
        condition.clone()
    })
}

/// The parameter and its value for a condition `Eq(parameter, value)`
/// (`_parameter_value`).
fn parameter_value(condition: &Basic) -> Option<(Basic, Basic)> {
    if matches!(condition.head(), Head::Relational(RelOp::Eq))
        && is_symbol_like(&condition.args()[0])
        && condition.args()[1].free_symbols().is_empty()
    {
        return Some((condition.args()[0].clone(), condition.args()[1].clone()));
    }
    None
}

/// The real solutions of a formula with functions defined by cases on the
/// sign of real expressions (`Abs`, `sign`, `Max`, `Min`, `Heaviside`,
/// `Piecewise`) and the unknown beside them, as `Abs(x) + x = c`,
/// `Abs(x - 1) + Abs(x + 1) = c`, `x*Abs(x) = c`: the formula is solved on
/// each region of the real line where these functions are one expression
/// ([`leaves`]), and a solution is kept under the condition on the
/// parameters that it is in the region; where the formula is free of the
/// unknown on a region, the region under the formula as a condition.
/// `None` when a case is not solved. (These equations were left unsolved
/// with a parameter.) (`_by_cases`)
fn by_cases(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if ctx.depth > 3 {
        return Ok(None);
    }
    let Some(found_leaves) = leaves(formula, x)? else {
        return Ok(None);
    };
    let mut found: Vec<ConditionedSet> = Vec::new();
    for (region, there) in found_leaves {
        if !there.has(x) {
            let Some(regions) = region_cases(&region, x, ctx)? else {
                return Ok(None);
            };
            let statement: Basic = parameter_statement(&there)?;
            for (where_, members) in regions {
                found.push((crate::core::logic::and_(&[statement.clone(), where_]), members));
            }
            continue;
        }
        let Some(solved) = solve_real(&there, x, &ctx.deeper())? else {
            return Ok(None);
        };
        let Some(inside) = within(&solved, &region, x, ctx)? else {
            return Ok(None);
        };
        found.extend(inside);
    }
    Ok(Some(assembled(found, x, ctx)?))
}

/// The union of sets under conditions on the parameters: the conditions
/// tidied and decided, a set under `Eq(parameter, value)` written at that
/// value, each interval under the condition that it is not empty, the sets
/// of one condition together (`_assembled`).
fn assembled(found: Vec<ConditionedSet>, x: &Basic, ctx: &Context) -> R {
    let mut kept: Vec<ConditionedSet> = Vec::new();
    let keep = |kept: &mut Vec<ConditionedSet>, condition: Basic, members: Basic| -> PolyResult<()> {
        let mut members: Basic = members;
        if let Some((parameter, value)) = parameter_value(&condition) {
            // (TypeError, ValueError: the members as they are)
            match crate::core::subs::subs(&members, &parameter, &value) {
                Ok(substituted) => members = substituted,
                Err(error) if type_or_value_error(&error) => {}
                Err(error) => return Err(error),
            }
        }
        if !matches!(members.head(), Head::EmptySet) {
            kept.push((condition, members));
        }
        Ok(())
    };
    for (whole, members) in found {
        if matches!(members.head(), Head::EmptySet) {
            continue;
        }
        let tidied: Basic = tidy(&whole)?;
        // (the intervals and the points of a condition which is a union of them one by one)
        for alternative in alternatives(&tidied) {
            let mut condition: Basic = alternative;
            let truth: Option<bool> = ctx.truth(&condition)?;
            if truth == Some(false) {
                continue;
            }
            if truth == Some(true) {
                condition = true_();
            }
            // (each interval under the condition that it is not empty, where this is a plain one: [0, 1/2
            // - sqrt(a + 1/4)) under (a > -1/4) & (a < 0), which was left under a > -1/4, empty for a >= 0)
            let parts: Vec<Basic> = if matches!(members.head(), Head::Union) {
                members.args().to_vec()
            } else {
                vec![members.clone()]
            };
            for part in parts {
                let where_: Basic = where_not_empty(&condition, &part)?;
                for nonempty in alternatives(&where_) {
                    if !is_false(&nonempty) {
                        keep(&mut kept, nonempty, part.clone())?;
                    }
                }
            }
        }
    }
    // a solution at one value of a parameter which another one gives there too: -sqrt(r) at r = 0
    // beside sqrt(r) for r >= 0
    let mut results: Vec<ConditionedSet> = Vec::new();
    for (index, (condition, members)) in kept.iter().enumerate() {
        let others: Vec<ConditionedSet> = kept
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != index)
            .map(|(_, p)| p.clone())
            .collect();
        if !repeated(condition, members, &others)? {
            results.push((condition.clone(), members.clone()));
        }
    }
    let mut conditions: Vec<Basic> = Vec::new();
    for (condition, _) in &results {
        if !conditions.contains(condition) {
            conditions.push(condition.clone());
        }
    }
    if conditions.is_empty() {
        return Ok(empty_set());
    }
    let mut sets: Vec<Basic> = Vec::new();
    for condition in &conditions {
        let members: Vec<Basic> = results
            .iter()
            .filter(|(c, _)| c == condition)
            .map(|(_, m)| m.clone())
            .collect();
        sets.push(crate::sets::conditionset::condition_set(
            x,
            condition,
            &union(&members)?,
        )?);
    }
    union(&sets)
}

/// The part of a set of real solutions inside regions of the real line
/// which depend on the parameters (the statements `x > a`, `x <= 2*a` on
/// the unknown beside an inequality), as sets under conditions on the
/// parameters: an element of a finite set under the condition that it is
/// in each region, an interval met with each region by cases on the order
/// of the ends. `None` when a region is not solved or a part is not written
/// so. (An inequality under such a statement was left unsolved:
/// `solve(x**2 < 4, x, x < r, domain=Reals)` was `ConditionSet(x, (r > x)
/// & (x**2 < 4), Reals)`.) (`restricted_to`)
pub fn restricted_to(
    solved: &Basic,
    regions: &[Basic],
    x: &Basic,
    solver: Option<Solver>,
    decide: Option<Decider>,
) -> PolyResult<Option<Basic>> {
    use super::solvers::{sign_statement, SignOp};
    let ctx: Context = Context {
        solver,
        decide,
        depth: 0,
        lambert: true,
    };
    // a bound which is a real number at some values of the parameters only (log(r), sqrt(r)): a real
    // symbol stands for it while the sets are met, and the conditions are written on the parameters
    // afterwards, with the condition that the bound is a real number (solve(x**2 < 4, x, x < log(r),
    // domain=Reals) was ConditionSet(x, x < log(r), Interval.open(-2, 2)))
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    let mut defined: Vec<Basic> = Vec::new();
    let mut standing: Vec<Basic> = Vec::new();
    for region in regions {
        if let Some(bound) = region_bound(region, x) {
            if !yes(&bound, Predicate::real) && !back.iter().any(|(_, b)| *b == bound) {
                let real: Basic = sign_statement(&bound, SignOp::Real)?;
                if !real
                    .preorder()
                    .iter()
                    .any(|n| n.is_function(Function::Re) || n.is_function(Function::Im))
                {
                    let stand_in: Basic = dummy("bound", &[(Predicate::real, true)]);
                    back.push((stand_in, bound));
                    defined.push(real);
                }
            }
        }
        let forward: HashMap<Basic, Basic> = back.iter().map(|(s, b)| (b.clone(), s.clone())).collect();
        standing.push(if forward.is_empty() {
            region.clone()
        } else {
            xreplace(region, &forward)?
        });
    }
    let mut pieces: Vec<ConditionedSet> = vec![(true_(), solved.clone())];
    for region in &standing {
        let mut inside: Vec<ConditionedSet> = Vec::new();
        for (condition, members) in &pieces {
            let Some(found) = within(members, region, x, &ctx)? else {
                return Ok(None);
            };
            for (where_, part) in found {
                inside.push((crate::core::logic::and_(&[condition.clone(), where_]), part));
            }
        }
        pieces = inside;
    }
    let assembled_: Basic = assembled(pieces, x, &ctx)?;
    if back.is_empty() {
        return Ok(Some(assembled_));
    }
    let back: HashMap<Basic, Basic> = back.into_iter().collect();
    let members: Vec<Basic> = if matches!(assembled_.head(), Head::Union) {
        assembled_.args().to_vec()
    } else {
        vec![assembled_]
    };
    let mut written: Vec<ConditionedSet> = Vec::new();
    for member in members {
        let mut part: Basic = member;
        let mut where_: Basic = true_();
        if matches!(part.head(), Head::ConditionSet)
            && part.args()[0] == *x
            && !part.args()[1].free_symbols().contains(x)
        {
            where_ = part.args()[1].clone();
            part = part.args()[2].clone();
        }
        if matches!(part.head(), Head::EmptySet) {
            continue;
        }
        let statement: Basic = match xreplace(&where_, &back).and_then(|w| parameter_statement(&w)) {
            Ok(statement) => statement,
            Err(PolyError::Type(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let mut all: Vec<Basic> = defined.clone();
        all.push(statement);
        written.push((crate::core::logic::and_(&all), part.xreplace(&back)));
    }
    Ok(Some(assembled(written, x, &ctx)?))
}

/// The bound `b` of a region `x op b` or `b op x` (an inequality with the
/// unknown alone on one side and an expression free of it on the other);
/// `None` for another region (`_region_bound`).
fn region_bound(region: &Basic, x: &Basic) -> Option<Basic> {
    let op: RelOp = rel_op(region)?;
    if !is_inequality(op) {
        return None;
    }
    let (_, l, r) = rel_parts(region);
    if l == *x && !r.free_symbols().contains(x) {
        return Some(r);
    }
    if r == *x && !l.free_symbols().contains(x) {
        return Some(l);
    }
    None
}

/// Whether an error is Python's `TypeError` or `ValueError`.
fn type_or_value_error(error: &crate::error::PolyError) -> bool {
    matches!(
        error,
        crate::error::PolyError::Type(_) | crate::error::PolyError::Value(_)
    )
}

/// Whether the finite members under `Eq(parameter, value)` are members of
/// another set of the list at that value, which holds there under a
/// condition which is not such an equation (`_repeated`).
fn repeated(condition: &Basic, members: &Basic, others: &[ConditionedSet]) -> PolyResult<bool> {
    let Some((parameter, value)) = parameter_value(condition) else {
        return Ok(false);
    };
    if !matches!(members.head(), Head::FiniteSet) {
        return Ok(false);
    }
    for (other_condition, other_members) in others {
        if parameter_value(other_condition).is_some() {
            continue;
        }
        let substituted: PolyResult<(Basic, Basic)> = (|| {
            Ok((
                crate::core::subs::subs(other_condition, &parameter, &value)?,
                crate::core::subs::subs(other_members, &parameter, &value)?,
            ))
        })();
        let (holds, there) = match substituted {
            Ok(pair) => pair,
            Err(error) if type_or_value_error(&error) => continue,
            Err(error) => return Err(error),
        };
        if is_true(&holds)
            && matches!(there.head(), Head::FiniteSet)
            && members.args().iter().all(|e| there.args().contains(e))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The real solutions of an equation `f(u(x)) = c` with `c` free of `x` and
/// `f` an inverse trigonometric or hyperbolic function, the absolute value,
/// a real branch of Lambert's function, a sine, a cosine, a tangent or a
/// cotangent, or a power with a real exponent: the values of `u` under the
/// exact conditions on `c` ([`function_values`]), then the `x` at which `u`
/// takes them (`_inverse_function`).
fn inverse_function(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if rel_op(formula) != Some(RelOp::Eq) || ctx.depth > 3 {
        return Ok(None);
    }
    let (_, l, r) = rel_parts(formula);
    let (g, c) = peeled(&sub(&l, &r)?, x)?;
    if c.has(x) || !g.has(x) {
        return Ok(None);
    }
    let mut stand: StandIns = StandIns::new(&c, ctx)?;
    let Some((u, conditioned)) = function_values(&g, &c, x, ctx, &mut stand)? else {
        return Ok(None);
    };
    let solutions: Option<Basic> = pulled_back(&u, x, conditioned, &ctx.deeper())?;
    match solutions {
        None => Ok(None),
        Some(s) => Ok(Some(stand.restored(&s)?)),
    }
}

// ---------------------------------------------------------------------------
// the complex solutions of exponential polynomials in disguise

/// The trigonometric and hyperbolic functions, whose argument
/// [`complex_argument`] looks at (`_PERIODIC_FUNCTIONS`), and which
/// [`solve_complex_exponential`] writes with exponentials
/// (`_EXPONENTIAL_FAMILY`).
const PERIODIC_FUNCTIONS: [Function; 12] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
];

/// `f` with its trigonometric and hyperbolic functions of `x` written with
/// exponentials (the functions alone, not their arguments) (`_in_exponentials`).
fn in_exponentials(f: &Basic, x: &Basic) -> R {
    crate::core::function::replace_where(
        f,
        &|a: &Basic| is_function(a, &PERIODIC_FUNCTIONS) && a.has(x),
        &|a: &Basic| {
            let t: Basic = dummy("t", &[]);
            let alone: Basic = crate::core::rewriting::rewrite(
                &crate::core::function::rebuild_evaluated(a, vec![t.clone()])?,
                &[],
                "exp",
                &crate::core::rewriting::RewriteHints::default(),
            )?;
            xreplace(&alone, &rule(&[(t, argument(a))]))
        },
    )
}

/// `f = c*exp(u) + p` with one exponential `exp(u)`, `c` free of `x` and `p` a
/// polynomial of degree one in `x`, as `c + p*exp(-u)` (the same zeros: an
/// exponential is never zero), Lambert's form `(a*x + b)*exp(c*x + d) + e`
/// (`exp(x) = x + 2`); `None` for another `f` (`_product_form`).
fn product_form(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let exponentials: Vec<Basic> = f.atoms(Some(&|a: &Basic| is_function(a, &[Function::Exp]) && a.has(x)));
    if exponentials.len() != 1 {
        return Ok(None);
    }
    let e: &Basic = &exponentials[0];
    let t: Basic = dummy("T", &[]);
    let g: Basic = xreplace(f, &rule(&[(e.clone(), t.clone())]))?;
    if !g.has(x) {
        return Ok(None);
    }
    let Some((c, p)) = both_coefficients(&g, &t)? else {
        return Ok(None);
    };
    if c.has(x) || is(&c, Predicate::zero) != Some(false) || slope_and_offset(&p, x)?.is_none() {
        return Ok(None);
    }
    add2(&c, &mul2(&p, &exp(&neg(&argument(e))?)?)?).map(Some)
}

/// The complex solutions of `f = 0` for `f` rational in trigonometric and
/// hyperbolic functions and exponentials of arguments linear in `x` (`sin(x) +
/// cos(x) = 1`, `cos(x) = cos(2*x)`, `sin(x)**2 = -1`), or of the form
/// `c*exp(u) + a*x + b` (`exp(x) = x + 2`); `None` for another `f` or when it
/// is not solved.
///
/// The functions are written with exponentials, so that `f` is rational in `t =
/// exp(s*x)` for the common measure `s` of the slopes of the exponents, and
/// the native `solveset` over the complex numbers
/// ([`super::solveset::solveset`]) solves it: every root `r` of the rational
/// equation in `t` gives the images `(log(r) + 2*pi*I*n)/s` of the integers,
/// and the poles of `f` (the zeros of the denominator in `t`) are no
/// solutions. An equation `c*exp(u) = -(a*x + b)` is multiplied by `exp(-u)`,
/// which has no zeros, into Lambert's form `(a*x + b)*exp(-u) + c = 0`, whose
/// solutions are the values of every branch of Lambert's function. `solveset`
/// over the complex numbers does not rewrite the trigonometric functions of a
/// sum (the hook which calls this function is in its complex solver)
/// (`solve_complex_exponential`).
pub fn solve_complex_exponential(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !f.has(x) {
        return Ok(None);
    }
    let periodic: bool = !f
        .atoms(Some(&|a: &Basic| is_function(a, &PERIODIC_FUNCTIONS) && a.has(x)))
        .is_empty();
    let g: Option<Basic> = if periodic {
        let rewritten: Basic = in_exponentials(f, x)?;
        // (exp(x) + sinh(x) = x + 2 is Lambert's form once rewritten)
        Some(product_form(&rewritten, x)?.unwrap_or(rewritten))
    } else {
        product_form(f, x)?
    };
    let Some(candidate) = g else { return Ok(None) };
    let found: Option<Basic> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        super::solveset::solveset(
            &crate::core::relational::eq(&candidate, &Basic::zero())?,
            x,
            &Basic::atom(Head::Complexes),
        )
    })?;
    let Some(found) = found else { return Ok(None) };
    if found
        .preorder()
        .iter()
        .any(|c| is_condition_set(c.head()) && c.args()[1].free_symbols().contains(x))
    {
        return Ok(None);
    }
    merged_deep(&found).map(Some)
}

// ---------------------------------------------------------------------------
// families of solutions joined

/// A family `step*k + offset` of the integers `k`: the symbol, the step and the
/// offset (`_Family`).
struct SolutionFamily {
    symbol: Basic,
    step: Basic,
    offset: Basic,
}

/// `(k, p, q)` for the images `p*k + q` of the integers with real numbers `p !=
/// 0` and `q` (`_family`).
fn family(s: &Basic) -> PolyResult<Option<SolutionFamily>> {
    let Some((k, expr)) = image_of_integers(s) else {
        return Ok(None);
    };
    let Some((p, q)) = slope_and_offset(&expr, &k)? else {
        return Ok(None);
    };
    if !nonzero_real_number(&p) || !crate::core::assumptions::is_number(&q) || !yes(&q, Predicate::real) {
        return Ok(None);
    }
    Ok(Some(SolutionFamily {
        symbol: k,
        step: if yes(&p, Predicate::negative) { neg(&p)? } else { p },
        offset: q,
    }))
}

/// `q` modulo `p > 0`, in `[0, p)` (`_reduced_offset`).
fn reduced_offset(q: &Basic, p: &Basic) -> PolyResult<Option<Basic>> {
    let n: Basic = crate::functions::elementary::integers::floor(&div(q, p)?)?;
    if !n.is_integer_value() {
        return Ok(None);
    }
    expand(&sub(q, &mul2(&n, p)?)?).map(Some)
}

/// The offsets of `left` equal to `q0 + j*sub` modulo `step` for `j = 1, ..., n
/// - 1`, `None` when one is missing.
fn cosets_of(left: &[Basic], q0: &Basic, part: &Basic, step: &Basic, n: usize) -> PolyResult<Option<Vec<Basic>>> {
    let mut cosets: Vec<Basic> = Vec::new();
    for j in 1..n {
        let shifted: Basic = add2(q0, &mul2(&int(j as i64), part)?)?;
        let Some(target) = reduced_offset(&shifted, step)? else {
            return Ok(None);
        };
        let mut matching: Option<Basic> = None;
        for o in left {
            if differ(o, &target)? == Some(false) {
                matching = Some(o.clone());
                break;
            }
        }
        let Some(o) = matching else { return Ok(None) };
        cosets.push(o);
    }
    Ok(Some(cosets))
}

/// The images `p*k + q` of the integers in a union joined into fewer families
/// with a smaller step where their offsets make up the residues of one:
/// `2*pi*k` and `2*pi*k + pi` are `pi*k`, the four families `2*pi*k + pi/4 +
/// j*pi/2` are `pi*k/2 + pi/4` (with a positive step and the offset reduced
/// into `[0, step)`). The points of a finite set without parameters which are
/// in a family are left out of it; the other members are left as they are
/// (`merged_families`).
pub fn merged_families(s: &Basic) -> R {
    if !matches!(s.head(), Head::Union) {
        return Ok(s.clone());
    }
    let mut groups: Vec<(Basic, Basic, Vec<Basic>)> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for member in s.args() {
        let Some(found) = family(member)? else {
            others.push(member.clone());
            continue;
        };
        let Some(reduced) = reduced_offset(&found.offset, &found.step)? else {
            others.push(member.clone());
            continue;
        };
        match groups.iter_mut().find(|(step, _, _)| *step == found.step) {
            Some((_, _, offsets)) => {
                let mut new: bool = true;
                for o in offsets.iter() {
                    if differ(&reduced, o)? != Some(true) {
                        new = false;
                        break;
                    }
                }
                if new {
                    offsets.push(reduced);
                }
            }
            None => groups.push((found.step, found.symbol, vec![reduced])),
        }
    }
    let mut members: Vec<Basic> = Vec::new();
    for (step, k, offsets) in &groups {
        let mut left: Vec<Basic> = offsets.clone();
        let mut families: Vec<(Basic, Basic)> = Vec::new();
        for n in (2..=left.len()).rev() {
            let part: Basic = div(step, &int(n as i64))?;
            let mut i: usize = 0;
            while i < left.len() {
                let q0: Basic = left[i].clone();
                let Some(cosets) = cosets_of(&left, &q0, &part, step, n)? else {
                    i += 1;
                    continue;
                };
                left.retain(|o| *o != q0 && !cosets.contains(o));
                let offset: Basic = reduced_offset(&q0, &part)?.unwrap_or(q0);
                families.push((part.clone(), offset));
            }
        }
        families.extend(left.into_iter().map(|q| (step.clone(), q)));
        for (p, q) in &families {
            members.push(image(&add2(&cancel(&mul2(p, k)?)?, q)?, k)?);
        }
    }
    if !members.is_empty() {
        // (the points of a finite set which a family has: 0 of {0} and pi*k)
        let joined: Basic = union(&members)?;
        for other in others.iter_mut() {
            if matches!(other.head(), Head::FiniteSet) && other.free_symbols().is_empty() {
                if let Some(outside) = without(other, &joined)? {
                    *other = outside;
                }
            }
        }
    }
    members.extend(others);
    union(&members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functions::elementary::inverse::{acot, acoth, acsch, asec, asech};

    #[test]
    fn preimages_on_the_monotone_pieces() {
        // (sympy/sympy#32063 IT3: SymPy gives [1, oo) for acoth(x) > 0)
        let x: Basic = crate::core::symbol::Symbol::new("x", &[(Predicate::real, true)]).0;
        let positive: Basic = interval(&int(0), &Basic::oo(), true, true).unwrap();
        let around: Basic = interval(&neg(&Basic::half()).unwrap(), &int(1), false, false).unwrap();
        let cases: [(Inverse, &str, &str); 5] = [
            (
                acoth,
                "Interval.open(1, oo)",
                "Union(Interval(-oo, -coth(1/2)), Interval(coth(1), oo))",
            ),
            (
                acot,
                "Interval(0, oo)",
                "Union(Interval(-oo, -cot(1/2)), Interval(cot(1), oo))",
            ),
            (
                asec,
                "Union(Interval(-oo, -1), Interval.open(1, oo))",
                "Interval(1, sec(1))",
            ),
            (
                acsch,
                "Interval.open(0, oo)",
                "Union(Interval(-oo, -csch(1/2)), Interval(csch(1), oo))",
            ),
            (asech, "Interval.open(0, 1)", "Interval(sech(1), 1)"),
        ];
        for (f, above, between) in cases {
            let g: Basic = f(&x).unwrap();
            assert_eq!(monotone_preimage(&g, &positive).unwrap().unwrap().to_string(), above);
            assert_eq!(monotone_preimage(&g, &around).unwrap().unwrap().to_string(), between);
        }
    }
}
