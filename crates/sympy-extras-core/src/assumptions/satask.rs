//! The consistency of predicates with the known facts about them, ported
//! from `sympy_extras.assumptions.satask` (a typed port of SymPy's
//! `satask`, `sathandlers`, `facts` and `ask_generated`): the formula in
//! conjunctive normal form with the composite predicates as disjunctions of
//! primitive ones and the relations as binary predicates, the facts of the
//! classes of the arguments added recursively, and the known number facts
//! for every argument; consistent when the clauses have a model (the DPLL
//! solver of `logic::dpll2`).

use crate::core::ask::q_applied;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::core::kind::{kind_of, Kind};
use crate::core::logic::{and_, equivalent, implies, not_, or_, true_};
use crate::error::PolyResult;
use crate::logic::cnf::{clauses_within, conjunction, to_clauses, Clauses};

/// The composite predicates as disjunctions of primitive ones.
fn composite_parts(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "real" => &["negative", "zero", "positive"],
        "integer" => &["even", "odd"],
        "nonpositive" => &["negative", "zero"],
        "nonzero" => &["negative", "positive"],
        "nonnegative" => &["zero", "positive"],
        "extended_real" => &["negative_infinite", "negative", "zero", "positive", "positive_infinite"],
        "extended_positive" => &["positive", "positive_infinite"],
        "extended_negative" => &["negative", "negative_infinite"],
        "extended_nonzero" => &["negative_infinite", "negative", "positive", "positive_infinite"],
        "extended_nonpositive" => &["negative_infinite", "negative", "zero"],
        "extended_nonnegative" => &["zero", "positive", "positive_infinite"],
        "complex" => &["algebraic", "transcendental"],
        _ => return None,
    })
}

/// The known facts between the unary number predicates in conjunctive
/// normal form: `(predicate, negated)` (`get_all_known_number_facts`).
const NUMBER_FACTS: &[&[(&str, bool)]] = &[
    &[("algebraic", false), ("imaginary", true), ("transcendental", false)],
    &[("algebraic", false), ("negative", true), ("transcendental", false)],
    &[("algebraic", false), ("positive", true), ("transcendental", false)],
    &[("algebraic", false), ("rational", true)],
    &[("algebraic", false), ("transcendental", false), ("zero", true)],
    &[("algebraic", true), ("finite", false)],
    &[("algebraic", true), ("transcendental", true)],
    &[("antihermitian", false), ("hermitian", false), ("zero", true)],
    &[("antihermitian", false), ("imaginary", true)],
    &[("commutative", false), ("finite", true)],
    &[("commutative", false), ("infinite", true)],
    &[
        ("composite", false),
        ("even", true),
        ("positive", true),
        ("prime", false),
    ],
    &[("composite", true), ("even", false), ("odd", false)],
    &[("composite", true), ("positive", false)],
    &[("composite", true), ("prime", true)],
    &[("even", false), ("odd", false), ("prime", true)],
    &[("even", false), ("zero", true)],
    &[("even", true), ("odd", true)],
    &[("even", true), ("rational", false)],
    &[("finite", false), ("transcendental", true)],
    &[("finite", true), ("infinite", true)],
    &[("hermitian", false), ("negative", true)],
    &[("hermitian", false), ("positive", true)],
    &[("hermitian", false), ("zero", true)],
    &[("imaginary", true), ("negative", true)],
    &[("imaginary", true), ("positive", true)],
    &[("imaginary", true), ("zero", true)],
    &[("infinite", false), ("negative_infinite", true)],
    &[("infinite", false), ("positive_infinite", true)],
    &[("irrational", false), ("negative", true), ("rational", false)],
    &[("irrational", false), ("positive", true), ("rational", false)],
    &[("irrational", false), ("rational", false), ("zero", true)],
    &[
        ("irrational", true),
        ("negative", false),
        ("positive", false),
        ("zero", false),
    ],
    &[("irrational", true), ("rational", true)],
    &[
        ("negative", false),
        ("positive", false),
        ("rational", true),
        ("zero", false),
    ],
    &[("negative", true), ("negative_infinite", true)],
    &[("negative", true), ("positive", true)],
    &[("negative", true), ("positive_infinite", true)],
    &[("negative", true), ("zero", true)],
    &[("negative_infinite", true), ("positive", true)],
    &[("negative_infinite", true), ("positive_infinite", true)],
    &[("negative_infinite", true), ("zero", true)],
    &[("odd", true), ("rational", false)],
    &[("positive", false), ("prime", true)],
    &[("positive", true), ("positive_infinite", true)],
    &[("positive", true), ("zero", true)],
    &[("positive_infinite", true), ("zero", true)],
];

/// The predicates of the number facts in the order of first use.
fn number_predicates() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for clause in NUMBER_FACTS {
        for (name, _) in clause.iter() {
            if !out.contains(name) {
                out.push(name);
            }
        }
    }
    out
}

fn q1(name: &str, e: &Basic) -> Basic {
    q_applied(name, std::slice::from_ref(e)).expect("a unary predicate of Q")
}

/// The relations as binary predicates, the composite predicates as
/// disjunctions of primitive ones (`_expand`).
fn expand(atom: &Basic) -> Option<Basic> {
    if let Head::Relational(op) = atom.head() {
        let name: &str = match op {
            RelOp::Eq => "eq",
            RelOp::Ne => "ne",
            RelOp::Gt => "gt",
            RelOp::Lt => "lt",
            RelOp::Ge => "ge",
            RelOp::Le => "le",
        };
        return Some(crate::core::assume::applied(
            &crate::core::ask::q(name).ok()?,
            atom.args(),
        ));
    }
    if matches!(atom.head(), Head::AppliedPredicate) {
        if let Head::Predicate(d) = atom.args()[0].head() {
            if d.defined {
                if let Some(parts) = composite_parts(&d.name) {
                    let arguments: &[Basic] = &atom.args()[1..];
                    let alternatives: Vec<Basic> = parts
                        .iter()
                        .map(|p| crate::core::assume::applied(&crate::core::ask::q(p).expect("a predicate"), arguments))
                        .collect();
                    return Some(or_(&alternatives));
                }
            }
        }
    }
    None
}

/// The clauses a formula may have before it is written with less of them
/// (`MOST_CLAUSES`).
pub const MOST_CLAUSES: usize = 4096;

/// The relations as binary predicates, the composite predicates as they
/// are (`_relation_as_predicate`).
fn relation_as_predicate(atom: &Basic) -> Option<Basic> {
    if matches!(atom.head(), Head::Relational(_)) {
        expand(atom)
    } else {
        None
    }
}

/// The clauses of `atom` and the disjunction of primitive predicates it
/// stands for being equivalent (`_definition`).
fn definition(atom: &Basic) -> Clauses {
    let statement: Basic = match expand(atom) {
        None => true_(),
        Some(expansion) => equivalent(&[atom.clone(), expansion]),
    };
    to_clauses(
        &statement,
        Some(&|other: &Basic| if other == atom { None } else { expand(other) }),
    )
}

/// Clauses which are satisfiable together with others exactly when the
/// formula is, or `None` when they are more than [`MOST_CLAUSES`]. Where
/// the composite predicates written out give too many (the fact that a sum
/// of 14 real terms is real has `3**14` clauses, the terms being negative,
/// zero or positive) they stay atoms, with their definitions as clauses
/// beside (`_few_clauses`).
fn few_clauses(formula: &Basic) -> Option<Clauses> {
    if let Some(written_out) = clauses_within(formula, MOST_CLAUSES, Some(&expand)) {
        return Some(written_out);
    }
    let short: Clauses = clauses_within(formula, MOST_CLAUSES, Some(&relation_as_predicate))?;
    let mut parts: Vec<Clauses> = vec![short.clone()];
    for atom in &short.atoms {
        if matches!(atom.head(), Head::AppliedPredicate) && expand(atom).is_some() {
            parts.push(definition(atom));
        }
    }
    Some(conjunction(&parts))
}

/// The members of a conjunction, the formula itself otherwise
/// (`_conjuncts`).
fn members(p: &Basic) -> Vec<Basic> {
    if matches!(p.head(), Head::And) {
        p.args().to_vec()
    } else {
        vec![p.clone()]
    }
}

/// The predicates `p`, or where they have too many clauses
/// ([`few_clauses`]) a weaker statement: what all the alternatives of the
/// disjunction say. An assumption less leaves a question undecided, and
/// makes no answer wrong. The cases of a parameter are a disjunction of
/// conjunctions, whose clauses are their product: `solve((x - a**2)*(x -
/// 1)*(x - a**2 + 1) > 0, x)` used up the memory of the machine (more than
/// 10 GB in 7 minutes) (`of_bounded_size`).
pub fn of_bounded_size(p: &Basic) -> Basic {
    if !matches!(p.head(), Head::And | Head::Or) || few_clauses(p).is_some() {
        return p.clone();
    }
    if matches!(p.head(), Head::And) {
        return and_(&p.args().iter().map(of_bounded_size).collect::<Vec<Basic>>());
    }
    let alternatives: Vec<Vec<Basic>> = p.args().iter().map(members).collect();
    let common: Vec<Basic> = alternatives[0]
        .iter()
        .filter(|c| alternatives[1..].iter().all(|others| others.contains(c)))
        .cloned()
        .collect();
    and_(&common)
}

fn all_args(fact: &dyn Fn(&Basic) -> Basic, args: &[Basic]) -> Basic {
    and_(&args.iter().map(fact).collect::<Vec<Basic>>())
}

fn any_arg(fact: &dyn Fn(&Basic) -> Basic, args: &[Basic]) -> Basic {
    or_(&args.iter().map(fact).collect::<Vec<Basic>>())
}

fn exactly_one_arg(fact: &dyn Fn(&Basic) -> Basic, args: &[Basic]) -> Basic {
    let facts: Vec<Basic> = args.iter().map(fact).collect();
    let alternatives: Vec<Basic> = (0..facts.len())
        .map(|i| {
            let mut parts: Vec<Basic> = vec![facts[i].clone()];
            for (j, f) in facts.iter().enumerate() {
                if j != i {
                    parts.push(not_(f));
                }
            }
            and_(&parts)
        })
        .collect();
    or_(&alternatives)
}

fn q(name: &'static str) -> impl Fn(&Basic) -> Basic {
    move |e: &Basic| q1(name, e)
}

fn abs_facts(expr: &Basic) -> Vec<Basic> {
    let arg: &Basic = &expr.args()[0];
    vec![
        // SymPy states Q.nonnegative(expr) whatever the argument: Abs(oo)
        // is oo (sympy/sympy#31275, V7)
        q1("extended_nonnegative", expr),
        implies(&q1("complex", arg), &q1("nonnegative", expr)),
        equivalent(&[not_(&q1("zero", arg)), not_(&q1("zero", expr))]),
        implies(&q1("even", arg), &q1("even", expr)),
        implies(&q1("odd", arg), &q1("odd", expr)),
        implies(&q1("integer", arg), &q1("integer", expr)),
    ]
}

fn add_facts(expr: &Basic) -> Vec<Basic> {
    let args: &[Basic] = expr.args();
    let not_integer = |e: &Basic| not_(&q1("integer", e));
    vec![
        implies(&all_args(&q("positive"), args), &q1("positive", expr)),
        implies(&all_args(&q("negative"), args), &q1("negative", expr)),
        implies(&all_args(&q("real"), args), &q1("real", expr)),
        implies(&all_args(&q("rational"), args), &q1("rational", expr)),
        implies(&all_args(&q("integer"), args), &q1("integer", expr)),
        implies(&exactly_one_arg(&not_integer, args), &not_(&q1("integer", expr))),
        implies(
            &all_args(&q("real"), args),
            &implies(&exactly_one_arg(&q("irrational"), args), &q1("irrational", expr)),
        ),
    ]
}

fn mul_facts(expr: &Basic) -> Vec<Basic> {
    let args: &[Basic] = expr.args();
    let not_rational = |e: &Basic| not_(&q1("rational", e));
    let real_or_imaginary = |e: &Basic| or_(&[q1("imaginary", e), q1("real", e)]);
    // sympy-extras#74 (3): SymPy's facts that one irrational, imaginary or
    // non-rational factor makes the product irrational, imaginary or not an
    // integer forget a zero factor (I*0 is 0); here the other factors are
    // nonzero
    let nonzero: Basic = all_args(&|e: &Basic| not_(&q1("zero", e)), args);
    // (nor is 0*oo zero: SymPy's Q.zero(expr) is equivalent to a factor being
    // zero, sympy/sympy#31291, H10)
    let any_zero: Basic = any_arg(&q("zero"), args);
    vec![
        implies(&q1("zero", expr), &any_zero),
        implies(
            &and_(&[any_zero.clone(), all_args(&q("finite"), args)]),
            &q1("zero", expr),
        ),
        implies(
            &any_zero,
            &and_(&[not_(&q1("extended_nonzero", expr)), not_(&q1("imaginary", expr))]),
        ),
        implies(&all_args(&q("positive"), args), &q1("positive", expr)),
        implies(&all_args(&q("real"), args), &q1("real", expr)),
        implies(&all_args(&q("rational"), args), &q1("rational", expr)),
        implies(&all_args(&q("integer"), args), &q1("integer", expr)),
        implies(
            &and_(&[nonzero.clone(), exactly_one_arg(&not_rational, args)]),
            &not_(&q1("integer", expr)),
        ),
        implies(&all_args(&q("commutative"), args), &q1("commutative", expr)),
        implies(&all_args(&q("prime"), args), &not_(&q1("prime", expr))),
        implies(
            &and_(&[nonzero.clone(), all_args(&real_or_imaginary, args)]),
            &implies(&exactly_one_arg(&q("imaginary"), args), &q1("imaginary", expr)),
        ),
        implies(
            &and_(&[nonzero, all_args(&q("real"), args)]),
            &implies(&exactly_one_arg(&q("irrational"), args), &q1("irrational", expr)),
        ),
        implies(
            &all_args(&q("integer"), args),
            &equivalent(&[any_arg(&q("even"), args), q1("even", expr)]),
        ),
    ]
}

fn pow_facts(expr: &Basic) -> Vec<Basic> {
    let (base, exp) = (&expr.args()[0], &expr.args()[1]);
    vec![
        implies(
            &and_(&[q1("real", base), q1("even", exp), q1("nonnegative", exp)]),
            &q1("nonnegative", expr),
        ),
        implies(
            &and_(&[q1("nonnegative", base), q1("odd", exp), q1("nonnegative", exp)]),
            &q1("nonnegative", expr),
        ),
        implies(
            &and_(&[q1("nonpositive", base), q1("odd", exp), q1("nonnegative", exp)]),
            &q1("nonpositive", expr),
        ),
        // SymPy states the equivalence: 2**(-oo), oo**(-1) and 0**(1 + I)
        // are 0 (sympy/sympy#31275, V33)
        implies(&and_(&[q1("zero", base), q1("positive", exp)]), &q1("zero", expr)),
        implies(
            &and_(&[q1("zero", expr), q1("finite", base), q1("finite", exp)]),
            &q1("zero", base),
        ),
    ]
}

fn number_facts(expr: &Basic) -> Vec<Basic> {
    let known: [(&str, Predicate); 10] = [
        ("positive", Predicate::positive),
        ("zero", Predicate::zero),
        ("negative", Predicate::negative),
        ("rational", Predicate::rational),
        ("irrational", Predicate::irrational),
        ("even", Predicate::even),
        ("odd", Predicate::odd),
        ("imaginary", Predicate::imaginary),
        ("prime", Predicate::prime),
        ("composite", Predicate::composite),
    ];
    known
        .iter()
        .filter_map(|(name, p)| is(expr, *p).map(|v| if v { q1(name, expr) } else { not_(&q1(name, expr)) }))
        .collect()
}

fn is_number_symbol(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Pi | Head::Exp1 | Head::EulerGamma | Head::Catalan | Head::GoldenRatio | Head::TribonacciConstant
    )
}

/// The facts of the class of `expr` (`_class_facts`).
fn class_facts(expr: &Basic) -> Vec<Basic> {
    if matches!(expr.head(), Head::Function(Function::Abs)) {
        return abs_facts(expr);
    }
    if expr.is_add() {
        return add_facts(expr);
    }
    if expr.is_mul() {
        return mul_facts(expr);
    }
    if expr.is_pow() {
        return pow_facts(expr);
    }
    if expr.is_number_class() || is_number_symbol(expr) || matches!(expr.head(), Head::ImaginaryUnit) {
        return number_facts(expr);
    }
    Vec::new()
}

fn push_unique(v: &mut Vec<Basic>, e: &Basic) {
    if !v.contains(e) {
        v.push(e.clone());
    }
}

/// The arguments of the predicates among the atoms, and the atoms which
/// are not predicates (`_arguments`).
fn arguments(cnf: &Clauses) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for atom in &cnf.atoms {
        if matches!(atom.head(), Head::AppliedPredicate) {
            for a in &atom.args()[1..] {
                push_unique(&mut found, a);
            }
        } else {
            push_unique(&mut found, atom);
        }
    }
    found
}

thread_local! {
    /// The consistency of the formulas asked, kept (`cacheit` of `_consistent`).
    static CONSISTENT: std::cell::RefCell<std::collections::HashMap<Basic, bool>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
    /// The clauses of the class facts of the expressions, kept (`cacheit` of `_class_fact_clauses`).
    static CLASS_FACT_CLAUSES: std::cell::RefCell<std::collections::HashMap<Basic, Vec<Clauses>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
    /// The number facts of the expressions, kept (`cacheit` of `_number_facts_of`).
    static NUMBER_FACTS_OF: std::cell::RefCell<std::collections::HashMap<Basic, Clauses>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// The most entries each of the caches keeps (emptied when full).
const KEPT: usize = 4096;

/// The value kept for `key` in `cache`, or `compute(key)` kept there.
fn kept<V: Clone>(
    cache: &'static std::thread::LocalKey<std::cell::RefCell<std::collections::HashMap<Basic, V>>>,
    key: &Basic,
    compute: impl FnOnce() -> V,
) -> V {
    if let Some(found) = cache.with(|c| c.borrow().get(key).cloned()) {
        return found;
    }
    let found: V = compute();
    cache.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= KEPT {
            c.clear();
        }
        c.insert(key.clone(), found.clone());
    });
    found
}

/// The facts of the class of `expr` as clauses. They are a function of the
/// expression alone and are kept: a question about a sum of radicals asked
/// them of the same terms some thirty times for each of its hundreds of
/// consistency checks (`_class_fact_clauses`).
fn class_fact_clauses(expr: &Basic) -> Vec<Clauses> {
    kept(&CLASS_FACT_CLAUSES, expr, || {
        class_facts(expr).iter().filter_map(few_clauses).collect()
    })
}

/// The known number facts instantiated on `expr`, kept (`_number_facts_of`).
fn number_facts_of(expr: &Basic) -> Clauses {
    kept(&NUMBER_FACTS_OF, expr, || number_facts_computed(expr))
}

/// The known number facts instantiated on `expr`.
fn number_facts_computed(expr: &Basic) -> Clauses {
    let names: Vec<&'static str> = number_predicates();
    let atoms: Vec<Basic> = names.iter().map(|n| q1(n, expr)).collect();
    let index = |name: &str| -> i64 { names.iter().position(|n| *n == name).expect("a predicate") as i64 + 1 };
    let clauses: Vec<Vec<i64>> = NUMBER_FACTS
        .iter()
        .map(|c| {
            let mut literals: Vec<i64> = c
                .iter()
                .map(|(name, negated)| if *negated { -index(name) } else { index(name) })
                .collect();
            literals.sort_by_key(|l| (l.abs(), *l));
            literals
        })
        .collect();
    Clauses { atoms, clauses }
}

/// Whether a Boolean combination of predicates of `Q` is consistent with
/// the known facts (`predicates_consistent`).
pub fn predicates_consistent(predicates: &Basic) -> PolyResult<bool> {
    Ok(kept(&CONSISTENT, predicates, || consistent(predicates)))
}

/// [`predicates_consistent`], kept for the formula (it is a function of the
/// formula alone): the last step of `ask` asks it of the assumptions with
/// the proposition and with its negation, and the questions of a
/// refinement come back (the bug: `refine` of a value with `(-a)**(1/3)`
/// under `a < 0` asked 302 times, 136 of them different) (`_consistent`).
fn consistent(predicates: &Basic) -> bool {
    // (a formula which is still too large is left out: it is consistent as far as is known)
    let Some(cnf) = few_clauses(&of_bounded_size(predicates)) else {
        return true;
    };
    if cnf.is_false() {
        return false;
    }
    let mut parts: Vec<Clauses> = vec![cnf.clone()];
    let mut seen: Vec<Basic> = Vec::new();
    let mut exprs: Vec<Basic> = arguments(&cnf);
    while !exprs.is_empty() {
        let mut new: Vec<Basic> = Vec::new();
        for e in &exprs {
            push_unique(&mut seen, e);
        }
        for e in &exprs {
            for fact_cnf in class_fact_clauses(e) {
                for atom in &fact_cnf.atoms {
                    if matches!(atom.head(), Head::AppliedPredicate) {
                        for a in &atom.args()[1..] {
                            if !seen.contains(a) {
                                push_unique(&mut new, a);
                            }
                        }
                    }
                }
                parts.push(fact_cnf);
            }
        }
        exprs = new;
    }
    if seen
        .iter()
        .any(|e| matches!(kind_of(e), Kind::Number | Kind::Undefined))
    {
        for e in &seen {
            parts.push(number_facts_of(e));
        }
    }
    crate::logic::dpll2::is_satisfiable(&conjunction(&parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::assume::{applied, q};
    use crate::core::symbol::Symbol;

    fn symbols(name: &str, n: usize) -> Vec<Basic> {
        (0..n).map(|i| Symbol::new(&format!("{name}{i}"), &[]).0).collect()
    }

    fn all(name: &str, terms: &[Basic]) -> Basic {
        and_(
            &terms
                .iter()
                .map(|t| applied(&q(name, 1), std::slice::from_ref(t)))
                .collect::<Vec<Basic>>(),
        )
    }

    #[test]
    fn a_sum_of_many_real_terms() {
        // 3**14 clauses when each term is negative, zero or positive
        let terms: Vec<Basic> = symbols("t", 14);
        let total: Vec<Basic> = vec![crate::core::add::add(&terms).unwrap()];
        let real: Basic = all("real", &terms);
        let not_real: Basic = crate::core::logic::not_(&all("real", &total));
        assert!(!predicates_consistent(&and_(&[real.clone(), not_real])).unwrap());
        assert!(predicates_consistent(&and_(&[real, all("positive", &total)])).unwrap());
        assert!(!predicates_consistent(&and_(&[all("positive", &terms), all("zero", &total)])).unwrap());
    }

    #[test]
    fn a_disjunction_with_too_many_clauses_is_weakened() {
        let x: Vec<Basic> = symbols("x", 1);
        let (a, b) = (symbols("a", 20), symbols("b", 20));
        let cases = |n: usize| {
            or_(&(0..n)
                .map(|i| {
                    and_(&[
                        all("positive", &a[i..=i]),
                        all("negative", &b[i..=i]),
                        all("positive", &x),
                    ])
                })
                .collect::<Vec<Basic>>())
        };
        // what every alternative says stays known
        assert_eq!(of_bounded_size(&cases(20)), all("positive", &x));
        assert_eq!(of_bounded_size(&cases(3)), cases(3));
    }
}
