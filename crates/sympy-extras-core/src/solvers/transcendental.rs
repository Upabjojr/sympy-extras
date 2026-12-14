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
use crate::error::PolyResult;
use crate::numbers::*;
use crate::sets::sets::{empty_set, finite_elements, finite_set, intersection, interval, interval_parts, union};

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
fn rewrite(e: &Basic, x: &Basic) -> R {
    use crate::core::function::replace_where;
    let hyperbolic =
        |a: &Basic| is_function(a, &[Function::Sinh, Function::Cosh, Function::Tanh, Function::Coth]) && a.has(x);
    let as_exp =
        |a: &Basic| crate::core::rewriting::rewrite(a, &[], "exp", &crate::core::rewriting::RewriteHints::default());
    let mut e: Basic = replace_where(e, &hyperbolic, &as_exp)?;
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
    let special: Basic = xreplace(
        &reduced,
        &rule(&[(c.clone(), Basic::negative_one()), (s.clone(), Basic::zero())]),
    )?;
    if !(is_true(&special) || is_false(&special)) {
        return Ok(None);
    }
    let w2: Basic = pow(&w, &int(2))?;
    let one_plus: Basic = add2(&Basic::one(), &w2)?;
    let cv: Basic = div(&sub(&Basic::one(), &w2)?, &one_plus)?;
    let sv: Basic = div(&mul2(&int(2), &w)?, &one_plus)?;
    reduced = xreplace(&reduced, &rule(&[(c, cv), (s, sv)]))?;
    clear(&reduced, &w, Family::Trig, &u, 1, &special)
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
        if is_true(&reduction.special) {
            let pi: Basic = Basic::pi();
            result.push((image(&add2(&pi, &mul2(&mul2(&int(2), &pi)?, &k)?)?, &k)?, true_()));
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
            return Ok(Some(vec![(interval(&exp(&a)?, &exp(&b)?, lo, ro)?, true_())]));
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
        let (mut start, end, mut left_open, right_open) = interval_parts(values);
        let below: Option<bool> = ctx.truth(&rl::gt(&start, &lower)?)?;
        if below.is_none() && start != lower {
            return Ok(None);
        }
        if below != Some(true) {
            let open_at_bound: bool = start == lower && left_open;
            start = lower.clone();
            left_open = strict || open_at_bound;
        }
        if ctx.truth(&rl::gt(&end, &lower)?)? == Some(false)
            || (strict && ctx.truth(&rl::ge(&end, &lower)?)? == Some(false))
        {
            return Ok(Some(vec![]));
        }
        let oo: Basic = Basic::oo();
        if end != oo && ctx.truth(&rl::gt(&end, &lower)?)?.is_none() {
            return Ok(None);
        }
        if end == lower && (strict || right_open) {
            return Ok(Some(vec![]));
        }
        let image_end: Basic = if end == oo { oo.clone() } else { inverse(&end)? };
        if family == Family::Exp {
            let zero: bool = start == Basic::zero();
            let image_start: Basic = if zero { Basic::negative_oo() } else { inverse(&start)? };
            return Ok(Some(vec![(
                interval(&image_start, &image_end, zero || left_open, right_open)?,
                true_(),
            )]));
        }
        return Ok(Some(vec![(
            interval(&inverse(&start)?, &image_end, left_open, right_open)?,
            true_(),
        )]));
    }
    Ok(None)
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
            let values: Vec<Basic> = found.iter().filter(|(_, c)| *c == condition).map(|(v, _)| v.clone()).collect();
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
    let conjuncts: Vec<Basic> =
        if matches!(condition.head(), Head::And) { condition.args().to_vec() } else { vec![condition.clone()] };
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
    let set: Basic = if sets.len() == 1 { sets.remove(0) } else { intersection(&sets)? };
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
            let Some(mut piece) = solve_real(&rl::eq(u, &v)?, x, ctx)? else {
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

/// A condition on `k` for `e` to be real (`_real_condition`).
fn real_condition(e: &Basic, k: &Basic) -> R {
    let _ = k;
    let (mut base, mut power) = crate::core::expr::as_base_exp(e)?;
    if crate::core::printing::could_extract_minus_sign(e) {
        (base, power) = crate::core::expr::as_base_exp(&neg(e)?)?;
    }
    if power.as_rational().is_some_and(|r| denom(r) == Int::from(2u8)) && !base.has(&Basic::imaginary_unit()) {
        return crate::core::relational::ge(&base, &Basic::zero());
    }
    crate::sets::sets::contains(&crate::sets::sets::reals(), e)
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
                let condition: Basic = real_condition(&e, k)?;
                let integers: Basic = Basic::atom(Head::Integers);
                let base: Basic = if is_true(&condition) {
                    integers
                } else {
                    crate::sets::conditionset::condition_set(k, &condition, &integers)?
                };
                images.push(crate::sets::fancysets::image_set(
                    &Basic::new(Head::Tuple, vec![k.clone()]),
                    &e,
                    &[base],
                )?);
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

fn cad_solution(formula: &Basic, x: &Basic) -> R {
    crate::polys::roots::in_radicals(&crate::polys::cad::qe::solution_set(formula, x, &[], None, true)?)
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
        if let Some(solver) = ctx.solver {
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

/// The Lambert W candidates of an equation with `x` inside and outside an
/// exponential or a logarithm (`_lambert`).
fn lambert(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    if !ctx.lambert || rel_op(formula) != Some(RelOp::Eq) {
        return Ok(None);
    }
    let (_, l, r) = rel_parts(formula);
    let e: Basic = sub(&l, &r)?;
    if e.free_symbols().iter().any(|s| s != x) {
        return Ok(None);
    }
    let has_exp_log = e
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(Function::Exp) | Head::Function(Function::Log)));
    if !has_exp_log {
        return Ok(None);
    }
    let found: Option<Vec<Basic>> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        super::solvers::solve_equation(&e, x)
    })?
    .flatten();
    let Some(found) = found.filter(|f| !f.is_empty()) else {
        return Ok(None);
    };
    let mut candidates: Vec<Basic> = Vec::new();
    for v in found {
        let has_w = v
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::Function(Function::LambertW)));
        if v.has(x) || !has_w {
            continue;
        }
        for candidate in lambert_branches(&v)? {
            if real_root(&e, x, &candidate)? != Some(false) && !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    Ok(Some(finite_set(&candidates)))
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
                xreplace(&formula, &rule(&[(a.clone(), inner.clone())]))?,
            ]),
            and_(&[
                rl::lt(&inner, &Basic::zero())?,
                xreplace(&formula, &rule(&[(a.clone(), neg(&inner)?)]))?,
            ]),
        ]);
    }
}

/// The real solutions of a transcendental formula in `x`, `None` when it
/// is not reducible to a polynomial one (`solve_transcendental`).
pub fn solve_transcendental(
    formula: &Basic,
    x: &Basic,
    solver: Option<Solver>,
    decide: Option<Decider>,
    lambert: bool,
) -> PolyResult<Option<Basic>> {
    solve_transcendental_inner(
        formula,
        x,
        &Context {
            solver,
            decide,
            depth: 0,
            lambert,
        },
    )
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
        let (numerator, denominator) =
            crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(&sub(&l, &r)?, false, true)?)?;
        if !rational(&numerator)? || !rational(&denominator)? {
            return Ok(None);
        }
        let rel: Basic = relation(op, &expand(&mul2(&numerator, &denominator)?)?, &Basic::zero())?;
        let value: Basic = if denominator.has(x) {
            crate::core::logic::and_(&[rel, crate::core::relational::ne(&denominator, &Basic::zero())?])
        } else {
            rel
        };
        rep.insert(atom, value);
    }
    Ok(Some(xreplace(formula, &rep)?))
}

fn solve_transcendental_inner(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let mut found: Option<Basic> = solve_reduced(formula, x, ctx)?;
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

fn solve_reduced(formula: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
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
        return Ok(Some(crate::sets::sets::reals()));
    }
    if polynomial(&formula, x)? {
        return Ok(Some(cad_solution(&formula, x)?));
    }
    if let Some(rational) = cleared(&formula, x)? {
        if polynomial(&rational, x)? {
            return Ok(Some(cad_solution(&rational, x)?));
        }
    }
    let Some(reduction) = polynomialize(&formula, x)? else {
        return lambert(&formula, x, ctx);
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
    pulled_back(&reduction.argument, x, conditioned, ctx)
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
    use crate::core::logic::and_;
    use crate::core::relational::{ge, le, lt, ne};
    use crate::functions::elementary::hyperbolic as h;
    use crate::functions::elementary::inverse as inv;
    use crate::functions::elementary::trigonometric as tr;
    let pi: Basic = Basic::pi();
    let half: Basic = div(&pi, &int(2))?;
    let minus_half: Basic = neg(&half)?;
    let zero: Basic = Basic::zero();
    if g.is_pow() {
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
    let solved: Basic = crate::polys::cad::qe::solution_set(region, x, &[], None, true)?;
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
            let mut there: Basic = xreplace(&current, &rule(&[(atom.clone(), value)]))?;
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

/// A formula free of the unknown as a condition on the parameters which no
/// value of them makes an error of the core: the inequalities by
/// [`super::solvers::sign_statement`] (`_parameter_statement`).
pub(crate) fn parameter_statement(formula: &Basic) -> R {
    use super::solvers::{sign_statement, SignOp};
    map_atoms(formula, &mut |a| {
        let (op, l, r) = rel_parts(a);
        match SignOp::of(op) {
            Some(sign_op) => sign_statement(&sub(&l, &r)?, sign_op),
            None => Ok(a.clone()),
        }
    })
}

/// The real `x` of a region, `None` when it is not solved (`_region_set`).
fn region_set(region: &Basic, x: &Basic, ctx: &Context) -> PolyResult<Option<Basic>> {
    let found: Option<Basic> = solve_real(region, x, ctx)?;
    Ok(found.filter(|f| !has_head(f, is_condition_set)))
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

/// A condition on one real parameter made of polynomial relations with
/// rational coefficients as the relations of its solution set (`r >= 2`
/// for `(r/2 - 1 >= 0) & (r/2 + 1 >= 0)`); the same on `re(a)` beside
/// `Eq(im(a), 0)`. Another condition as it is (`_tidy`).
pub(crate) fn tidy(condition: &Basic) -> R {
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
        return Ok(condition.clone());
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
        return Ok(condition.clone());
    }
    let parameter: Basic = symbols.into_iter().next().expect("one symbol");
    if !yes(&parameter, Predicate::real) || !polynomial(&rest, &parameter)? {
        return Ok(condition.clone());
    }
    let solved: Basic = cad_solution(&rest, &parameter)?;
    let mut tidied: Basic = match solved.head() {
        Head::EmptySet => return Ok(false_()),
        Head::Reals => true_(),
        Head::Interval | Head::FiniteSet => crate::sets::sets::as_relational(&solved, &parameter)?,
        _ => return Ok(condition.clone()),
    };
    // the parameter on the left: r >= 2 for 2 <= r
    tidied = map_atoms(&tidied, &mut |a| {
        let (op, l, r) = rel_parts(a);
        if crate::core::assumptions::is_number(&l) && !crate::core::assumptions::is_number(&r) {
            let turned: RelOp = match op {
                RelOp::Lt => RelOp::Gt,
                RelOp::Le => RelOp::Ge,
                RelOp::Gt => RelOp::Lt,
                RelOp::Ge => RelOp::Le,
                other => other,
            };
            relation(turned, &r, &l)
        } else {
            Ok(a.clone())
        }
    })?;
    let mut all: Vec<Basic> = real;
    all.push(tidied.xreplace(&back));
    Ok(crate::core::logic::and_(&all))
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
    let Some(inside) = region_set(region, x, ctx)? else {
        return Ok(None);
    };
    Ok(Some(interval_cases(&intersection(&[solved, inside])?)?))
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
fn winning_end(first: &Basic, first_open: bool, second: &Basic, second_open: bool, lower: bool) -> PolyResult<Vec<EndCase>> {
    if first == second {
        return Ok(vec![EndCase { condition: true_(), end: first.clone(), open: first_open || second_open }]);
    }
    let difference: Basic = if lower { sub(first, second)? } else { sub(second, first)? };
    if yes(&difference, Predicate::extended_positive) {
        return Ok(vec![EndCase { condition: true_(), end: first.clone(), open: first_open }]);
    }
    if yes(&difference, Predicate::extended_negative) {
        return Ok(vec![EndCase { condition: true_(), end: second.clone(), open: second_open }]);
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
        EndCase { condition: parameter_statement(&wins)?, end: first.clone(), open: first_open },
        EndCase { condition: parameter_statement(&loses)?, end: second.clone(), open: second_open },
    ])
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
    let mut cases: Vec<IntervalCase> = vec![IntervalCase { condition: true_(), start, left_open, end, right_open }];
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
        let condition: Basic = tidy(&case.condition)?;
        if matches!(members.head(), Head::EmptySet) || is_false(&condition) {
            continue;
        }
        if !yes(&case.start, Predicate::infinite) && !yes(&case.end, Predicate::infinite) && !is_true(&condition) {
            // an interval which is empty wherever its condition holds: (1, -a) under a > 0
            let op: RelOp = if !(case.left_open || case.right_open) { RelOp::Le } else { RelOp::Lt };
            let ordered: Basic = relation(op, &case.start, &case.end)?;
            if is_false(&tidy(&crate::core::logic::and_(&[condition.clone(), parameter_statement(&ordered)?]))?) {
                continue;
            }
        }
        found.push((condition, members));
    }
    Ok(found)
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
            let Some(members) = region_set(&region, x, ctx)? else {
                return Ok(None);
            };
            found.push((parameter_statement(&there)?, members));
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
    let mut kept: Vec<ConditionedSet> = Vec::new();
    for (condition, members) in found {
        let mut condition: Basic = tidy(&condition)?;
        let truth: Option<bool> = ctx.truth(&condition)?;
        if truth == Some(false) || matches!(members.head(), Head::EmptySet) {
            continue;
        }
        if truth == Some(true) {
            condition = true_();
        }
        let mut members: Basic = members;
        if let Some((parameter, value)) = parameter_value(&condition) {
            // (TypeError, ValueError: the members as they are)
            match crate::core::subs::subs(&members, &parameter, &value) {
                Ok(substituted) => members = substituted,
                Err(error) if type_or_value_error(&error) => {}
                Err(error) => return Err(error),
            }
        }
        kept.push((condition, members));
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
        return Ok(Some(empty_set()));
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
    Ok(Some(union(&sets)?))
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
