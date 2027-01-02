//! Port of `sympy_extras/core/function.py`: the evaluated rebuild of a node
//! (`_evaluated`), the expansion and its hints ([`expand_with`]), the
//! derivatives and `Subs`, `doit`, `count_ops`, [`nfloat`]. `Lambda` is in
//! [`super::lambda`].

use crate::error::{PolyError, PolyResult};
use crate::numbers::*;
use crate::simplify::radsimp::fraction;

use super::add::add;
use super::assumptions::Predicate;
use super::basic::{Basic, Function, Head, RelOp};
use super::expr::{as_base_exp, is_false, is_true, terms_of};
use super::mul::mul;
use super::power::pow;

/// The evaluated node with `args` in place of its arguments (`_evaluated`).
pub fn rebuild_evaluated(e: &Basic, args: Vec<Basic>) -> PolyResult<Basic> {
    match e.head() {
        Head::Add => add(&args),
        Head::Mul => mul(&args),
        Head::Pow => pow(&args[0], &args[1]),
        Head::Function(f) => crate::functions::apply_function(*f, &args),
        Head::Derivative => {
            // Derivative._evaluated: diff of the new expression; a symbolic
            // order stays until it is a number
            let rebuilt: Basic = e.rebuild(args.clone());
            if has_symbolic_order(&rebuilt) {
                return derivative_node_orders(&args[0], &derivative_orders(&rebuilt));
            }
            let counts: Vec<(Basic, u64)> = derivative_counts(&rebuilt);
            diff(&args[0], &counts)
        }
        Head::RootSum => crate::polys::rootoftools::evaluated(&args),
        Head::Dict => super::containers::rebuild_dict(&args),
        Head::Lambda => super::lambda::rebuild_lambda(&args),
        // (AlgebraicNumber._evaluated: the value of the number)
        Head::AlgebraicNumber => super::algebraic_number::as_expr(e, None),
        Head::Series(class) => crate::series::nodes::evaluated(*class, &args),
        Head::Order => crate::core::order::evaluated(&args),
        Head::Limit => crate::core::limits::evaluated(&args),
        Head::Sum | Head::Product => crate::concrete::expr_with_limits::evaluated(e.head().clone(), &args),
        Head::Integral => crate::integrals::integral::evaluated(&args),
        Head::NonElementaryIntegral => crate::integrals::integral::non_elementary(&args[0], &args[1]),
        Head::TranscendentalRoot => crate::solvers::isolation::evaluated(&args),
        Head::Subs => {
            // Subs._evaluated: the variables are symbols (_as_symbol)
            if let Some(v) = args[1].args().iter().find(|v| !v.is_symbol()) {
                return Err(crate::error::PolyError::Type(format!(
                    "a symbol is expected, got {}",
                    v
                )));
            }
            substituted(&args[0], args[1].args(), args[2].args())
        }
        Head::And => Ok(super::logic::and_(&args)),
        Head::Or => Ok(super::logic::or_(&args)),
        Head::Not => Ok(super::logic::not_(&args[0])),
        Head::Xor => Ok(super::logic::xor(&args)),
        Head::Implies => Ok(super::logic::implies(&args[0], &args[1])),
        Head::Equivalent => Ok(super::logic::equivalent(&args)),
        Head::Ite => Ok(super::logic::ite(&args[0], &args[1], &args[2])),
        Head::Relational(op) => super::relational::evaluate_relation(*op, &args[0], &args[1]),
        Head::AccumBounds => super::accumbounds::accum_bounds(&args[0], &args[1]),
        Head::Piecewise => crate::functions::elementary::piecewise::piecewise_of_pairs(args),
        Head::ExprCondPair => crate::functions::elementary::piecewise::checked_pair(&args[0], &args[1]),
        Head::FoxH => crate::functions::special::foxh::rebuild_foxh(&args),
        h @ (Head::Hyper | Head::MeijerG) => crate::functions::special::hyper::rebuild_hyper(h, &args),
        h @ (Head::ForAll | Head::Exists) => crate::assumptions::quantifiers::rebuild_quantifier(h, &args),
        Head::AppliedPredicate => super::assume::rebuild_applied(&args),
        Head::ComplexRootOf(_) => crate::polys::complexrootof::rebuild_root(e, &args),
        h @ (Head::EmptySet
        | Head::UniversalSet
        | Head::Reals
        | Head::Interval
        | Head::FiniteSet
        | Head::Union
        | Head::Intersection
        | Head::Complement
        | Head::Contains
        | Head::ProductSet
        | Head::PointSet
        | Head::SetOfSets
        | Head::PowerSet
        | Head::Naturals
        | Head::Naturals0
        | Head::Integers
        | Head::Rationals
        | Head::Complexes
        | Head::ImageSet
        | Head::ConditionSet) => crate::sets::sets::rebuild_set(h, &args),
        Head::IndexedRoot => {
            let k: usize = args[2]
                .as_rational()
                .and_then(|v| usize::try_from(&crate::numbers::numer(v)).ok())
                .unwrap_or(0);
            crate::polys::cad::indexedroot::indexed_root(&args[0], &args[1], k)
        }
        _ => Ok(e.rebuild(args)),
    }
}

/// Whether `fraction` puts (part of) the factor in the denominator.
fn denominator_factor(f: &Basic) -> PolyResult<bool> {
    if let Some(v) = f.as_rational() {
        return Ok(denom(v) != Int::ONE);
    }
    if f.is_pow() || f.is_function(Function::Exp) {
        let exponent: Basic = as_base_exp(f)?.1;
        return Ok(is_true(&exponent, Predicate::negative) || exponent.is_mul());
    }
    Ok(false)
}

thread_local! {
    /// The most terms which one product of two sums may have in this
    /// thread ([`within_expansion_limit`]).
    static EXPANSION_LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// The payload of the unwinding of an expansion over its limit.
struct ExpansionUnwind;

/// The value of `f()`, or `None` when it expands a product of two sums to
/// more than `terms` terms (before like terms are collected). The Python
/// has no such limit: its time limits stop an expansion after a few
/// hundred thousand terms, of which this code makes millions in the same
/// time, and gigabytes of them.
pub(crate) fn within_expansion_limit<T>(terms: usize, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    let outer: usize = EXPANSION_LIMIT.with(|l| l.replace(terms.min(l.get())));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    EXPANSION_LIMIT.with(|l| l.set(outer));
    match result {
        Ok(value) => value.map(Some),
        Err(payload) if payload.is::<ExpansionUnwind>() => Ok(None),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// The terms of the product of the sums (`Mul._expandsums`).
fn expandsums(sums: &[Basic]) -> PolyResult<Vec<Basic>> {
    if sums.len() == 1 {
        return Ok(terms_of(&sums[0]));
    }
    let half: usize = sums.len() / 2;
    let (left, right) = (expandsums(&sums[..half])?, expandsums(&sums[half..])?);
    if left.len().saturating_mul(right.len()) > EXPANSION_LIMIT.with(|l| l.get()) {
        // (an error would be taken by the operations of `EX`, which give the unevaluated node instead)
        std::panic::resume_unwind(Box::new(ExpansionUnwind));
    }
    let mut products: Vec<Basic> = Vec::new();
    for a in &left {
        crate::timeout::check()?;
        for b in &right {
            products.push(mul(&[a.clone(), b.clone()])?);
        }
    }
    Ok(terms_of(&add(&products)?))
}

/// SymPy's distribution of a product (`Mul._eval_expand_mul`).
fn expand_mul_node(e: &Basic, deep: bool) -> PolyResult<Basic> {
    let mut expr: Basic = e.clone();
    let mut count: usize = 0;
    for f in e.args() {
        if denominator_factor(f)? {
            count += 1;
        }
    }
    if count >= 2 {
        let (mut n, mut d) = fraction(e)?;
        if d.is_mul() {
            if n.is_mul() {
                n = expand_mul_node(&n, deep)?;
            }
            d = expand_mul_node(&d, deep)?;
        }
        expr = mul(&[n, pow(&d, &Basic::negative_one())?])?;
    }
    if !expr.is_mul() {
        return Ok(expr);
    }
    let mut plain: Vec<Basic> = Vec::new();
    let mut sums: Vec<Basic> = Vec::new();
    for f in expr.args() {
        if f.is_add() || is_false(f, Predicate::commutative) {
            sums.push(f.clone());
        } else {
            plain.push(f.clone());
        }
    }
    if !sums.iter().any(Basic::is_add) {
        return Ok(expr);
    }
    let plain_product: Basic = mul(&plain)?;
    let mut result: Vec<Basic> = Vec::new();
    for term in expandsums(&sums)? {
        let mut t: Basic = mul(&[plain_product.clone(), term])?;
        if t.is_mul() && t.args().iter().any(Basic::is_add) && deep {
            t = expand_mul_node(&t, deep)?;
        }
        result.push(t);
    }
    add(&result)
}

/// The tuples of `parts` nonnegative integers with the sum `n`, the first
/// part decreasing (`_compositions`).
fn compositions(n: usize, parts: usize) -> Vec<Vec<usize>> {
    if parts == 1 {
        return vec![vec![n]];
    }
    let mut result: Vec<Vec<usize>> = Vec::new();
    for first in (0..=n).rev() {
        for rest in compositions(n - first, parts - 1) {
            let mut c: Vec<usize> = vec![first];
            c.extend(rest);
            result.push(c);
        }
    }
    result
}

fn factorial(n: usize) -> Int {
    (1..=n).fold(Int::ONE, |acc, k| acc * Int::from(k))
}

/// `base**n` by the multinomial theorem (`_expand_power`).
fn expand_power(base: &Basic, n: usize) -> PolyResult<Basic> {
    if is_false(base, Predicate::commutative) {
        // the multinomial theorem needs commuting terms: (A + B)**2 is
        // A**2 + A*B + B*A + B**2 (sympy/sympy#6225)
        let mut product: Basic = base.clone();
        for _ in 1..n {
            crate::timeout::check()?;
            product = expand_product(&product, base)?;
        }
        return Ok(product);
    }
    let terms: Vec<Basic> = terms_of(base);
    let mut expanded: Vec<Basic> = Vec::new();
    for exponents in compositions(n, terms.len()) {
        let mut coefficient: Int = factorial(n);
        for k in &exponents {
            coefficient /= factorial(*k);
        }
        let mut factors: Vec<Basic> = vec![Basic::integer(coefficient)];
        for (t, k) in terms.iter().zip(&exponents) {
            if *k > 0 {
                factors.push(pow(t, &Basic::int(*k as i64))?);
            }
        }
        expanded.push(mul(&factors)?);
    }
    add(&expanded)
}

fn expand_product(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    let mut terms: Vec<Basic> = Vec::new();
    for s in terms_of(a) {
        for t in terms_of(b) {
            terms.push(mul(&[s.clone(), t])?);
        }
    }
    add(&terms)
}

fn small(n: &Int) -> PolyResult<usize> {
    usize::try_from(n).map_err(|_| crate::error::not_ported("the expansion of a huge power"))
}

/// `_xreplace_evaluated`: the keys of `rule` replaced by their values,
/// the rebuilt nodes evaluated (the largest subtrees first); a node none of
/// whose arguments changes is kept as it is (not evaluated). (The nodes here
/// hold their arguments: the Python ones which built them at every call, as
/// `Derivative` and `Subs` did, were evaluated by an empty rule; known bugs,
/// batch 39.)
pub fn xreplace_evaluated(e: &Basic, rule: &std::collections::HashMap<Basic, Basic>) -> PolyResult<Basic> {
    if let Some(v) = rule.get(e) {
        return Ok(v.clone());
    }
    if e.args().is_empty() || matches!(e.head(), Head::ComplexRootOf(_)) {
        return Ok(e.clone());
    }
    if matches!(e.head(), Head::RootSum) {
        return crate::polys::rootoftools::xreplace_evaluated(e, rule);
    }
    if matches!(e.head(), Head::TranscendentalRoot) {
        return crate::solvers::isolation::bound_replaced(e, rule);
    }
    if matches!(e.head(), Head::ConditionSet) {
        // the condition first: false gives the empty set, whatever the
        // base set becomes (ConditionSet._xreplace_evaluated), and so does an
        // inequality between numbers which are not real
        let condition: Basic = match xreplace_evaluated(&e.args()[1], rule) {
            Ok(condition) => condition,
            Err(raised) if crate::error::is_non_real_comparison(&raised) => return Ok(crate::sets::sets::empty_set()),
            Err(raised) => return Err(raised),
        };
        if condition == crate::core::logic::false_() {
            return Ok(crate::sets::sets::empty_set());
        }
        return crate::sets::conditionset::at_values(
            e,
            xreplace_evaluated(&e.args()[0], rule)?,
            condition,
            xreplace_evaluated(&e.args()[2], rule)?,
        );
    }
    if super::operations::is_lattice(e) {
        return super::operations::decided_first(e, &|a: &Basic| xreplace_evaluated(a, rule));
    }
    if matches!(e.head(), Head::Piecewise) && super::parameters::evaluate() {
        // the conditions first (Piecewise._xreplace_evaluated)
        let value: Option<Basic> = crate::functions::elementary::piecewise::reachable(
            e,
            &|part: &Basic| xreplace_evaluated(part, rule),
            true,
        )?;
        if let Some(value) = value {
            return Ok(value);
        }
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in e.args() {
        args.push(xreplace_evaluated(a, rule)?);
    }
    if args.iter().zip(e.args()).all(|(a, b)| a.ptr_eq(b)) {
        return Ok(e.clone());
    }
    rebuild_evaluated(e, args)
}

/// `replace(query, value)` with a predicate on nodes: bottom up, the
/// rebuilt nodes evaluated, a replaced subtree not examined again.
pub fn replace_where(
    e: &Basic,
    query: &dyn Fn(&Basic) -> bool,
    value: &dyn Fn(&Basic) -> PolyResult<Basic>,
) -> PolyResult<Basic> {
    let mut node: Basic = e.clone();
    if !node.args().is_empty() {
        let mut args: Vec<Basic> = Vec::new();
        for a in node.args() {
            args.push(replace_where(a, query, value)?);
        }
        if args.iter().zip(node.args()).any(|(a, b)| !a.ptr_eq(b) && a != b) {
            node = rebuild_evaluated(&node, args)?;
        }
    }
    if query(&node) {
        return value(&node);
    }
    Ok(node)
}

/// The hints of an expansion (`expand`'s keywords).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hints {
    pub mul: bool,
    pub multinomial: bool,
    pub power_base: bool,
    pub power_exp: bool,
    pub log: bool,
    pub force: bool,
    /// Every node as `re + I*im` (SymPy's `complex`), before the others.
    pub complex: bool,
    /// The trigonometric and hyperbolic functions expanded (SymPy's
    /// `trig`).
    pub trig: bool,
    /// The special functions expanded by their rules (SymPy's `func`).
    pub func: bool,
}

impl Hints {
    /// The default hints of `expand()`.
    pub const DEFAULT: Hints = Hints {
        mul: true,
        multinomial: true,
        power_base: true,
        power_exp: true,
        log: true,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    const NONE: Hints = Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
}

/// Whether the terms of a sum are all nonnegative or all nonpositive
/// (`_all_nonneg_or_nonpos`).
fn all_nonneg_or_nonpos(e: &Basic) -> bool {
    use super::assumptions::Predicate;
    use super::expr::is_true;
    let (mut nonnegative, mut nonpositive) = (false, false);
    for a in e.args() {
        if is_true(a, Predicate::nonnegative) {
            if nonpositive {
                return false;
            }
            nonnegative = true;
        } else if is_true(a, Predicate::nonpositive) {
            if nonnegative {
                return false;
            }
            nonpositive = true;
        } else {
            return false;
        }
    }
    true
}

/// `(a*b)**e` split into `a**e*b**e` for the factors which allow it
/// (`_expand_power_base_node`); `None` when the base is not a product.
fn expand_power_base_node(e: &Basic, force: bool) -> PolyResult<Option<Basic>> {
    use super::assumptions::Predicate;
    use super::expr::{is, is_false, is_integer_class, is_rational_value, is_true};
    use super::mul::neg;
    let (b, ex) = (&e.args()[0], &e.args()[1]);
    if !b.is_mul() {
        return Ok(None);
    }
    let cargs: Vec<Basic> = b
        .args()
        .iter()
        .filter(|f| !is_false(f, Predicate::commutative))
        .cloned()
        .collect();
    let mut nc: Vec<Basic> = b
        .args()
        .iter()
        .filter(|f| is_false(f, Predicate::commutative))
        .cloned()
        .collect();
    if !nc.is_empty() {
        let mut expanded: Vec<Basic> = Vec::new();
        for f in &nc {
            expanded.push(if f.is_pow() {
                expand_power_base_node(f, force)?.unwrap_or_else(|| f.clone())
            } else {
                f.clone()
            });
        }
        nc = expanded;
        if is_integer_class(ex) {
            let n: i64 = i64::try_from(ex.as_rational().expect("an integer").numerator())
                .map_err(|_| crate::error::not_ported("a huge power"))?;
            let mut rv: Basic = if n > 0 {
                let repeated: Vec<Basic> = (0..n).flat_map(|_| nc.iter().cloned()).collect();
                Basic::new(Head::Mul, repeated)
            } else {
                let mut inverses: Vec<Basic> = Vec::new();
                for f in nc.iter().rev() {
                    inverses.push(pow(f, &Basic::negative_one())?);
                }
                let repeated: Vec<Basic> = (0..-n).flat_map(|_| inverses.iter().cloned()).collect();
                Basic::new(Head::Mul, repeated)
            };
            if !cargs.is_empty() {
                rv = mul(&[rv, pow(&mul(&cargs)?, ex)?])?;
            }
            return Ok(Some(rv));
        }
        if cargs.is_empty() {
            return Ok(Some(Basic::new(Head::Pow, vec![Basic::new(Head::Mul, nc), ex.clone()])));
        }
        nc = vec![Basic::new(Head::Mul, nc)];
    }
    let mut other: Vec<Basic> = cargs
        .iter()
        .filter(|f| is_false(f, Predicate::extended_real))
        .cloned()
        .collect();
    let maybe_real: Vec<Basic> = cargs
        .iter()
        .filter(|f| !is_false(f, Predicate::extended_real))
        .cloned()
        .collect();
    let mut nonneg: Vec<Basic> = Vec::new();
    let mut negative: Vec<Basic> = Vec::new();
    let mut imag: usize = 0;
    for f in maybe_real {
        if matches!(f.head(), Head::ImaginaryUnit) {
            imag += 1;
            continue;
        }
        match is(&f, Predicate::polar) {
            Some(true) => nonneg.push(f),
            None => match is(&f, Predicate::extended_nonnegative) {
                Some(true) => nonneg.push(f),
                Some(false) => negative.push(f),
                None => other.push(f),
            },
            Some(false) => other.push(f),
        }
    }
    if imag > 0 {
        let i: usize = imag % 4;
        if i == 1 {
            other.push(Basic::imaginary_unit());
        } else if i == 2 || i == 3 {
            if let Some(last) = negative.pop() {
                let nonn: Basic = neg(&last)?;
                if !(is_integer_class(&nonn) && is_rational_value(&nonn, 1)) {
                    nonneg.push(nonn);
                }
            } else {
                negative.push(Basic::negative_one());
            }
            if i == 3 {
                other.push(Basic::imaginary_unit());
            }
        }
    }
    let cargs: Vec<Basic>;
    if force || is_true(ex, Predicate::integer) {
        let mut all: Vec<Basic> = nonneg;
        all.extend(negative);
        all.extend(other);
        cargs = all;
        other = nc;
    } else {
        if negative.len() > 1 {
            let mut o: Basic = Basic::one();
            if other.is_empty() && negative[0].is_number_class() {
                o = mul(&[o, negative.remove(0)])?;
            }
            if negative.len() % 2 == 1 {
                o = neg(&o)?;
            }
            for n in &negative {
                nonneg.push(neg(n)?);
            }
            if !(is_integer_class(&o) && is_rational_value(&o, 1)) {
                other.push(o);
            }
        } else if !negative.is_empty() && !other.is_empty() {
            if negative[0].is_number_class() && !(is_integer_class(&negative[0]) && is_rational_value(&negative[0], -1))
            {
                other.push(Basic::negative_one());
                nonneg.push(neg(&negative[0])?);
            } else {
                other.extend(negative);
            }
        } else {
            other.extend(negative);
        }
        other.extend(nc);
        cargs = nonneg;
    }
    let mut evaluated: Vec<Basic> = Vec::new();
    let mut kept: Vec<Basic> = Vec::new();
    if !cargs.is_empty() {
        let mut rest: Vec<Basic> = Vec::new();
        if ex.as_rational().is_some() {
            for f in cargs {
                if f.is_pow() && f.args()[1].as_rational().is_some() && super::assumptions::is_number(&f.args()[0]) {
                    evaluated.push(pow(&doit(&f)?, ex)?);
                } else {
                    rest.push(f);
                }
            }
        } else {
            rest = cargs;
        }
        kept = rest;
    }
    if !other.is_empty() {
        kept.push(mul(&other)?);
    }
    if evaluated.is_empty() && kept.len() == 1 {
        return Ok(Some(Basic::new(Head::Pow, vec![kept.remove(0), ex.clone()])));
    }
    let mut factors: Vec<Basic> = evaluated;
    for f in &kept {
        factors.push(pow(f, ex)?);
    }
    Ok(Some(mul(&factors)?))
}

/// `unpolarify` (the polar numbers of `functions/elementary/polar.rs`).
pub(crate) fn unpolarify(e: &Basic) -> PolyResult<Basic> {
    crate::functions::elementary::polar::unpolarify(e, false)
}

fn is_log_quotient(x: &Basic) -> bool {
    if !x.is_mul() {
        return false;
    }
    let Ok((n, d)) = super::expr::as_numer_denom(x) else {
        return false;
    };
    [n, d].iter().all(|j| {
        super::expr::factors_of(j)
            .iter()
            .any(|i| i.is_function(super::basic::Function::Log) && i.args()[0].is_rational_class())
    })
}

fn count_logs(e: &Basic) -> usize {
    e.preorder()
        .iter()
        .filter(|n| n.is_function(super::basic::Function::Log))
        .count()
}

// PORTED FROM SYMPY: sympy/core/function.py:expand_log (_handleMul)
fn handle_log_quotient(x: &Basic, deep: bool, force: bool) -> PolyResult<Basic> {
    use crate::functions::elementary::exponential::log;
    let (n, d) = crate::simplify::radsimp::fraction(x)?;
    let integer_logs = |e: &Basic| -> Vec<Basic> {
        let mut found: Vec<Basic> = Vec::new();
        for node in e.preorder() {
            if node.is_function(super::basic::Function::Log)
                && node.args()[0].is_integer_value()
                && !found.contains(&node)
            {
                found.push(node);
            }
        }
        found
    };
    let (ns, ds) = (integer_logs(&n), integer_logs(&d));
    let mut x: Basic = x.clone();
    if ns.len() == 1 && ds.len() == 1 {
        let (nl, dl) = (&ns[0], &ds[0]);
        let (na, da) = (nl.args()[0].as_rational().cloned(), dl.args()[0].as_rational().cloned());
        if let (Some(na), Some(da)) = (na, da) {
            // (not SymPy's, for a base above 1 only: log(-8)/log(-2), unevaluated, was 3)
            let m: i64 = if da > crate::numbers::Rat::ONE {
                crate::simplify::powsimp::multiplicity(&da, &na)?
            } else {
                0
            };
            if m != 0 {
                let (nai, dai) = (crate::numbers::numer(&na), crate::numbers::numer(&da));
                let quotient: crate::numbers::Int = &nai / &dai.pow(m as usize);
                let r: Basic = super::add::add(&[
                    Basic::int(m),
                    super::mul::mul(&[
                        log(&Basic::from_rational(crate::numbers::Rat::from(quotient)))?,
                        super::power::pow(dl, &Basic::int(-1))?,
                    ])?,
                ])?;
                x = super::subs::subs(&x, nl, &super::mul::mul(&[dl.clone(), r])?)?;
            }
        }
    }
    let x1: Basic = expand_mul(&expand_log(&x, deep, force, true)?, true)?;
    Ok(if count_logs(&x1) <= count_logs(&x) { x1 } else { x })
}

fn expand_logs(e: &Basic, deep: bool, force: bool, factor: bool) -> PolyResult<Basic> {
    let mut e: Basic = e.clone();
    if deep && !e.args().is_empty() && !matches!(e.head(), Head::Derivative) {
        let mut args: Vec<Basic> = Vec::new();
        for a in e.args() {
            let is_expr: bool = !(super::logic::is_boolean(a)
                || crate::sets::sets::is_set(a)
                || matches!(a.head(), Head::Tuple | Head::ExprCondPair));
            args.push(if is_expr {
                expand_logs(a, deep, force, factor)?
            } else {
                a.clone()
            });
        }
        if args
            .iter()
            .zip(e.args())
            .any(|(new, old)| !new.ptr_eq(old) && new != old)
        {
            e = rebuild_evaluated(&e, args)?;
        }
    }
    if e.is_function(super::basic::Function::Log) {
        return expand_log_node(&e, force, factor);
    }
    Ok(e)
}

/// SymPy's `expand_log` (`expand_log`): the logarithms of products and
/// powers split where valid, perfect powers taken out of integer
/// arguments with `factor`, a quotient of logarithms of integers
/// simplified first; repeated until nothing changes.
pub fn expand_log(expr: &Basic, deep: bool, force: bool, factor: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let mut e: Basic = expr.clone();
    if !factor {
        e = replace_where(&e, &is_log_quotient, &|x: &Basic| handle_log_quotient(x, deep, force))?;
    }
    loop {
        let was: Basic = e.clone();
        e = expand_logs(&e, deep, force, factor)?;
        if e == was {
            return Ok(e);
        }
    }
}

/// The logarithm split by the hint `log` (`_expand_log_node`; `factor`
/// is that of `expand_log`).
pub fn expand_log_node(node: &Basic, force: bool, factor: bool) -> PolyResult<Basic> {
    use super::assumptions::Predicate;
    use super::expr::{as_base_exp, is_integer_class, is_true};
    use crate::functions::elementary::exponential::log;
    let arg: &Basic = &node.args()[0];
    if is_integer_class(arg) {
        let value: Int = arg.as_rational().expect("an integer").numerator().clone();
        let mut logarg: Option<Basic> = None;
        let mut coeff: Basic = Basic::one();
        let mut base: Int = value.clone();
        if value > Int::ONE {
            if let Some((b, k)) = crate::ntheory::factor_::perfect_power(&value) {
                base = b;
                coeff = Basic::integer(Int::from(k));
                logarg = Some(log(&Basic::integer(base.clone()))?);
            }
        }
        // (a node log(-2) was expanded to an empty sum, 0)
        if factor && base > Int::ZERO {
            let primes = if base > Int::ONE {
                crate::ntheory::factor_::factorint(&base, None)
            } else {
                Default::default()
            };
            if !primes.contains_key(&base) {
                let mut terms: Vec<Basic> = Vec::new();
                for (p, k) in primes {
                    terms.push(mul(&[Basic::integer(Int::from(k)), log(&Basic::integer(p))?])?);
                }
                logarg = Some(add(&terms)?);
            }
        }
        if let Some(l) = logarg {
            return mul(&[coeff, l]);
        }
    } else if let Some(v) = arg.as_rational() {
        return add(&[
            log(&Basic::integer(numer(v)))?,
            mul(&[Basic::negative_one(), log(&Basic::integer(denom(v)))?])?,
        ]);
    } else if arg.is_mul() {
        let mut terms: Vec<Basic> = Vec::new();
        let mut nonpos: Vec<Basic> = Vec::new();
        for x in arg.args() {
            let positive: bool = is_true(x, Predicate::positive) || is_true(x, Predicate::polar);
            let negative: bool = !positive && is_true(x, Predicate::negative);
            if positive || (force && !negative) {
                let a: Basic = log(x)?;
                terms.push(if a.is_function(Function::Log) {
                    expand_log_node(&a, force, factor)?
                } else {
                    a
                });
            } else if negative {
                // also with force: log of a negative factor evaluates to
                // I*pi + log(-x), and expand added I*pi forever to
                // log(-sin(sin(12))) + I*pi
                terms.push(log(&mul(&[Basic::negative_one(), x.clone()])?)?);
                nonpos.push(Basic::negative_one());
            } else {
                nonpos.push(x.clone());
            }
        }
        return add(&[add(&terms)?, log(&mul(&nonpos)?)?]);
    } else if arg.is_pow() || arg.is_function(Function::Exp) {
        let (b, ex) = as_base_exp(arg)?;
        let in_range = || -> PolyResult<bool> {
            Ok(is_true(&add(&[ex.clone(), Basic::one()])?, Predicate::positive)
                && is_true(&add(&[ex.clone(), Basic::negative_one()])?, Predicate::nonpositive))
        };
        if force
            || (is_true(&ex, Predicate::extended_real) && (is_true(&b, Predicate::positive) || in_range()?))
            || is_true(&b, Predicate::polar)
        {
            let a: Basic = log(&b)?;
            if a.is_function(Function::Log) {
                return mul(&[unpolarify(&ex)?, expand_log_node(&a, force, factor)?]);
            }
            return mul(&[unpolarify(&ex)?, a]);
        }
    }
    log(arg)
}

/// The subexpressions already expanded in a pass, `None` without a memo.
type ExpandMemo = Option<std::collections::HashMap<Basic, Basic>>;

/// The subexpressions already expanded by the passes of [`expand_passes`],
/// one table for each set of hints (see [`expand_pass`]), shared by the
/// expansions of [`expand_all`] (`_ExpandMemos`).
#[derive(Default)]
struct ExpandMemos {
    log: ExpandMemo,
    first: ExpandMemo,
    again: ExpandMemo,
}

impl ExpandMemos {
    fn new() -> ExpandMemos {
        ExpandMemos {
            log: Some(Default::default()),
            first: Some(Default::default()),
            again: Some(Default::default()),
        }
    }
}

/// Whether `e` has a float (each different subexpression looked at once)
/// (`_has_float`).
fn has_float(e: &Basic, seen: &mut std::collections::HashSet<Basic>) -> bool {
    if matches!(e.head(), Head::Float { .. }) {
        return true;
    }
    if e.args().is_empty() || !seen.insert(e.clone()) {
        return false;
    }
    e.args().iter().any(|a| has_float(a, seen))
}

/// One pass of the expansion with the hints (`_expand`). `memo` holds the
/// subexpressions already expanded in this pass with the same hints: an
/// expression in radicals is a tree with a few large subexpressions repeated
/// many times (the eigenvalues of a cubic with a parameter in the matrix
/// exponential), each expanded once; without it (an expression with floats,
/// see [`expand_passes`]) every occurrence is expanded.
fn expand_pass(e: &Basic, deep: bool, hints: Hints, memo: &mut ExpandMemo) -> PolyResult<Basic> {
    if !deep || e.args().is_empty() {
        return expand_node(e, deep, hints, memo);
    }
    if let Some(found) = memo.as_ref().and_then(|known| known.get(e)) {
        return Ok(found.clone());
    }
    let found: Basic = expand_node(e, deep, hints, memo)?;
    if let Some(known) = memo.as_mut() {
        known.insert(e.clone(), found.clone());
    }
    Ok(found)
}

/// The rules of one pass on a node, its arguments first when `deep`
/// (`_expand_node`).
fn expand_node(e: &Basic, deep: bool, hints: Hints, memo: &mut ExpandMemo) -> PolyResult<Basic> {
    let mut e: Basic = e.clone();
    if deep && !e.args().is_empty() && !matches!(e.head(), Head::Derivative) {
        let mut args: Vec<Basic> = Vec::new();
        for a in e.args() {
            args.push(expand_pass(a, deep, hints, memo)?);
        }
        if args.iter().zip(e.args()).any(|(new, old)| new != old) {
            e = rebuild_evaluated(&e, args)?;
        }
    }
    if matches!(e.head(), Head::Sum) {
        // PORTED FROM SYMPY: sympy/concrete/expr_with_limits.py:AddWithLimits._eval_expand_basic
        let summand: &Basic = &e.args()[0];
        if summand.is_add()
            && (hints.force
                || (is_true(summand, Predicate::commutative)
                    && crate::concrete::expr_with_limits::has_finite_limits(&e) != Some(false)))
        {
            let terms: Vec<Basic> = summand
                .args()
                .iter()
                .map(|t| crate::concrete::expr_with_limits::sum_(t, &e.args()[1..]))
                .collect::<PolyResult<_>>()?;
            return add(&terms);
        }
        return Ok(e);
    }
    if e.is_mul() && hints.mul {
        return expand_mul_node(&e, deep);
    }
    if e.is_pow() {
        let (b, ex) = (e.args()[0].clone(), e.args()[1].clone());
        if hints.multinomial && b.is_add() {
            if let Some(x) = ex.as_rational() {
                let (p, q) = (numer(x), denom(x));
                if q == Int::ONE && !p.is_zero() {
                    let power: Basic = expand_power(&b, small(&abs(&p))?)?;
                    return if is_negative(&p) {
                        pow(&power, &Basic::negative_one())
                    } else {
                        Ok(power)
                    };
                }
                if q > Int::ONE && p > q {
                    let whole: Int = div_floor(&p, &q);
                    let rest: Basic = Basic::from_rational(rat_from_parts(&p - &whole * &q, q.clone()));
                    return expand_product(&expand_power(&b, small(&whole)?)?, &pow(&b, &rest)?);
                }
                if q > Int::ONE && -&p > q {
                    let whole: Int = div_floor(&-&p, &q);
                    let rest: Basic = Basic::from_rational(rat_from_parts(-&p - &whole * &q, q.clone()));
                    let product: Basic = expand_product(&expand_power(&b, small(&whole)?)?, &pow(&b, &rest)?)?;
                    return pow(&product, &Basic::negative_one());
                }
            }
        }
        if hints.power_base && b.is_mul() {
            if let Some(split) = expand_power_base_node(&e, hints.force)? {
                // the power_exp hint is a later pass of SymPy over the whole
                // tree: the new powers are split too
                if hints.power_exp {
                    let again = Hints {
                        power_exp: true,
                        force: hints.force,
                        ..Hints::NONE
                    };
                    return expand_pass(&split, true, again, &mut None);
                }
                return Ok(split);
            }
        }
        if hints.power_exp
            && ex.is_add()
            // not for an infinite base: zoo**(k - n) is not zoo**k/zoo**n (nan at k = n)
            && (hints.force
                || (super::expr::is_false(&b, super::assumptions::Predicate::zero)
                    && !is_true(&b, super::assumptions::Predicate::infinite))
                || all_nonneg_or_nonpos(&ex))
            && !super::expr::is_false(&ex, super::assumptions::Predicate::commutative)
        {
            let mut factors: Vec<Basic> = Vec::new();
            for t in ex.args() {
                factors.push(pow(&b, t)?);
            }
            return mul(&factors);
        }
    }
    // (exp(a + b) is exp(a)*exp(b) only for terms which commute, as in SymPy: matrices a and b do not)
    if hints.power_exp
        && e.is_function(Function::Exp)
        && e.args()[0].is_add()
        && super::expr::is(&e.args()[0], Predicate::commutative) != Some(false)
    {
        let mut factors: Vec<Basic> = Vec::new();
        for t in e.args()[0].args() {
            factors.push(pow(&Basic::e(), t)?);
        }
        return mul(&factors);
    }
    if hints.power_exp
        && e.is_function(Function::ExpPolar)
        && e.args()[0].is_add()
        && super::expr::is(&e.args()[0], Predicate::commutative) != Some(false)
    {
        // ExpBase._eval_expand_power_exp: exp_polar(a + b) is exp_polar(a)*exp_polar(b)
        let mut factors: Vec<Basic> = Vec::new();
        for t in e.args()[0].args() {
            factors.push(crate::functions::elementary::polar::exp_polar(t)?);
        }
        return mul(&factors);
    }
    if hints.log && e.is_function(Function::Log) {
        return expand_log_node(&e, hints.force, false);
    }
    Ok(e)
}

/// `expand` with the given hints: the log hint first over the whole tree
/// (with `mul` or `multinomial`), then all the hints, then the passes of
/// `mul`, `multinomial` and `log` repeated until nothing changes, as
/// SymPy's `Expr.expand`.
pub fn expand_with(e: &Basic, deep: bool, hints: Hints) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let mut e: Basic = e.clone();
    let mut hints: Hints = hints;
    if hints.complex {
        // SymPy applies its hints in sorted order: complex before log,
        // multinomial, mul and the power hints (ExpandHints carries no force)
        e = expand_complex(
            &e,
            deep,
            &Hints {
                complex: true,
                force: false,
                ..hints
            },
        )?;
        hints.complex = false;
    }
    if hints.func {
        // after complex, before log, multinomial, mul, the power hints, trig
        e = crate::functions::expand_func::expand_func(&e, deep)?;
        hints.func = false;
        if !(hints.mul || hints.multinomial || hints.power_exp || hints.log || hints.trig || hints.complex) {
            return Ok(e);
        }
    }
    if hints.trig {
        // SymPy's sorted hints: trig after log, multinomial, mul and the
        // power hints, then the loop of multinomial, mul and log
        if hints.mul || hints.multinomial || hints.power_exp || hints.log {
            let before = Hints {
                power_base: false,
                force: false,
                complex: false,
                trig: false,
                ..hints
            };
            e = expand_pass(&e, deep, before, &mut None)?;
        }
        let trig_hints = Hints {
            complex: false,
            force: false,
            trig: true,
            ..hints
        };
        e = expand_trig(&e, deep, &trig_hints)?;
        hints.trig = false;
        if !(hints.mul || hints.multinomial || hints.log) {
            return Ok(e);
        }
    }
    expand_passes(&e, deep, hints, &mut ExpandMemos::new())
}

/// The passes of [`expand_with`] after the hints `complex`, `func` and
/// `trig` (`_expand_passes`).
fn expand_passes(e: &Basic, deep: bool, hints: Hints, memos: &mut ExpandMemos) -> PolyResult<Basic> {
    let mut e: Basic = e.clone();
    // (no memo with floats: a float of 15 digits equals the same float of
    // 50, the expansion of one would stand for the other)
    let mut without: ExpandMemos = ExpandMemos::default();
    let memos: &mut ExpandMemos = if has_float(&e, &mut Default::default()) {
        &mut without
    } else {
        memos
    };
    if hints.log && (hints.mul || hints.multinomial) {
        e = expand_pass(
            &e,
            deep,
            Hints {
                log: true,
                force: hints.force,
                ..Hints::NONE
            },
            &mut memos.log,
        )?;
    }
    let mut result: Basic = expand_pass(&e, deep, hints, &mut memos.first)?;
    if hints.mul || hints.multinomial || hints.log {
        let repeated = Hints {
            power_exp: false,
            power_base: false,
            ..hints
        };
        loop {
            let was: Basic = result.clone();
            result = expand_pass(&result, deep, repeated, &mut memos.again)?;
            if result == was {
                break;
            }
        }
    }
    Ok(result)
}

/// `expand` with the hints `mul` and `multinomial` only.
pub fn expand(e: &Basic, deep: bool, mul_hint: bool, multinomial: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    expand_with(
        e,
        deep,
        Hints {
            mul: mul_hint,
            multinomial,
            ..Hints::NONE
        },
    )
}

/// Products distributed over sums only.
pub fn expand_mul(e: &Basic, deep: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    expand(e, deep, true, false)
}

/// Integer powers of sums expanded only.
pub fn expand_multinomial(e: &Basic, deep: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    expand(e, deep, false, true)
}

/// `expand(e)` with the default hints of the function `expand`
/// (logarithms split).
pub fn expand_default(e: &Basic) -> PolyResult<Basic> {
    expand_with(e, true, Hints::DEFAULT)
}

/// `e.expand()`, the method: its defaults leave the logarithms (`log =
/// False`), unlike the function `expand`.
pub fn expand_method(e: &Basic) -> PolyResult<Basic> {
    expand_with(
        e,
        true,
        Hints {
            log: false,
            ..Hints::DEFAULT
        },
    )
}

/// `e.expand()` of each expression ([`expand_method`]), each subexpression
/// which they share expanded once (the entries of a matrix function, with
/// the same eigenvalues in radicals in all of them) (`expand_all`).
pub fn expand_all(exprs: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut memos: ExpandMemos = ExpandMemos::new();
    let hints = Hints {
        log: false,
        ..Hints::DEFAULT
    };
    exprs
        .iter()
        .map(|e| expand_passes(e, true, hints, &mut memos))
        .collect()
}

/// `e.expand(deep, **hints)` inside `as_real_imag` (`expand_with_hints`):
/// the hints of the `expand` call (`complex` replaced when given), the
/// defaults of the method without a call.
pub fn expand_with_hints(e: &Basic, hints: Option<&Hints>, complex: Option<bool>) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    match hints {
        None => expand_method(e),
        Some(h) => {
            let mut h: Hints = *h;
            if let Some(c) = complex {
                h.complex = c;
            }
            h.force = false;
            expand_with(e, true, h)
        }
    }
}

// PORTED FROM SYMPY: sympy/core/expr.py:Expr._expand_hint with the _eval_expand_trig methods (SymPy 1.14)
/// The trigonometric and hyperbolic functions (their arguments first)
/// expanded by their rules (`_expand_trig`).
fn expand_trig(e: &Basic, deep: bool, hints: &Hints) -> PolyResult<Basic> {
    let mut e: Basic = e.clone();
    if deep && !e.args().is_empty() && !e.is_atom() {
        let mut args: Vec<Basic> = Vec::new();
        for a in e.args() {
            args.push(expand_trig(a, deep, hints)?);
        }
        if args.iter().zip(e.args()).any(|(new, old)| new != old) {
            e = rebuild_evaluated(&e, args)?;
        }
    }
    if let Some(new) = crate::functions::elementary::expand_trig::expand_trig_node(&e, hints)? {
        if new != e {
            return Ok(new);
        }
    }
    Ok(e)
}

/// Every node (its arguments first) as `re + I*im` (`_expand_complex`).
fn expand_complex(e: &Basic, deep: bool, hints: &Hints) -> PolyResult<Basic> {
    let mut e: Basic = e.clone();
    if deep && !e.args().is_empty() {
        let mut args: Vec<Basic> = Vec::new();
        for a in e.args() {
            args.push(expand_complex(a, deep, hints)?);
        }
        if args
            .iter()
            .zip(e.args())
            .any(|(new, old)| !new.ptr_eq(old) && new != old)
        {
            e = rebuild_evaluated(&e, args)?;
        }
    }
    if !crate::core::expr::is_expr(&e) || crate::core::logic::is_boolean(&e) {
        // the parameter tuples of a hypergeometric function, the conditions of a Piecewise: their arguments only
        return Ok(e);
    }
    use crate::functions::elementary::complexes::{as_real_imag_with, im, re};
    let (real, imaginary) = match as_real_imag_with(&e, true, None, Some(hints))? {
        Some(parts) => parts,
        None => (re(&e)?, im(&e)?),
    };
    let new: Basic = add(&[real, mul(&[Basic::imaginary_unit(), imaginary])?])?;
    if new != e {
        return Ok(new);
    }
    Ok(e)
}

// ---------------------------------------------------------------------
// derivatives (`Derivative`, `Subs`, `diff`)

/// `Tuple(*items)`.
pub fn tuple(items: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, items)
}

/// The unevaluated `Derivative(expr, (s1, n1), ...)`, consecutive counts
/// of the same variable merged (`_merge_counts`).
pub fn derivative_node(expr: &Basic, counts: &[(Basic, u64)]) -> Basic {
    let mut merged: Vec<(Basic, u64)> = Vec::new();
    for (s, n) in counts {
        match merged.last_mut() {
            Some((last, m)) if last == s => *m += n,
            _ => merged.push((s.clone(), *n)),
        }
    }
    let mut args: Vec<Basic> = vec![expr.clone()];
    for (s, n) in merged {
        args.push(tuple(vec![s, Basic::integer(Int::from(n))]));
    }
    Basic::new(Head::Derivative, args)
}

/// Whether an order of differentiation of a `Derivative` node is not a
/// number (`Derivative(f(x), (x, n))`, `has_symbolic_order`).
pub fn has_symbolic_order(e: &Basic) -> bool {
    e.args()[1..].iter().any(|pair| !pair.args()[1].is_integer_value())
}

/// The variables of a `Derivative` node with their orders as expressions
/// (`variable_orders`).
pub fn derivative_orders(e: &Basic) -> Vec<(Basic, Basic)> {
    e.args()[1..]
        .iter()
        .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
        .collect()
}

/// The node `Derivative(expr, *orders)` with consecutive equal variables
/// merged, their orders added (`_merge_orders`).
pub fn derivative_node_orders(expr: &Basic, orders: &[(Basic, Basic)]) -> PolyResult<Basic> {
    let mut merged: Vec<(Basic, Basic)> = Vec::new();
    for (s, n) in orders {
        if let Some(last) = merged.last_mut() {
            if last.0 == *s {
                last.1 = add(&[last.1.clone(), n.clone()])?;
                continue;
            }
        }
        merged.push((s.clone(), n.clone()));
    }
    let mut args: Vec<Basic> = vec![expr.clone()];
    for (s, n) in merged {
        args.push(tuple(vec![s, n]));
    }
    Ok(Basic::new(Head::Derivative, args))
}

/// The variables and counts of a `Derivative` node (integer orders only;
/// see [`derivative_orders`]).
pub fn derivative_counts(e: &Basic) -> Vec<(Basic, u64)> {
    e.args()[1..]
        .iter()
        .map(|pair| {
            let n: u64 = u64::try_from(pair.args()[1].as_rational().expect("a count").numerator()).expect("a count");
            (pair.args()[0].clone(), n)
        })
        .collect()
}

/// The derivative in the argument number `argindex` (from 1) of a
/// function without its own rule, when that argument is not a symbol
/// found in no other argument: `Subs(Derivative(f(xi), xi), (xi,), (a,))`
/// with a fresh dummy `xi_<argindex>` (`DefinedFunction.fdiff`).
pub fn subs_fdiff(e: &Basic, argindex: usize) -> Basic {
    let index: usize = argindex - 1;
    let xi: Basic = crate::core::symbol::Dummy::new(&format!("xi_{}", argindex), &[]).0;
    let mut args: Vec<Basic> = e.args().to_vec();
    let a: Basic = std::mem::replace(&mut args[index], xi.clone());
    let rebuilt: Basic = Basic::new(e.head().clone(), args);
    subs_node(&derivative_node(&rebuilt, &[(xi.clone(), 1)]), vec![xi], vec![a])
}

/// The unevaluated `Subs(expr, variables, point)`.
pub fn subs_node(expr: &Basic, variables: Vec<Basic>, point: Vec<Basic>) -> Basic {
    Basic::new(Head::Subs, vec![expr.clone(), tuple(variables), tuple(point)])
}

/// `expr` with the variables replaced by the points, a `Subs` kept around
/// the variables of a derivative which are not replaced by symbols
/// (`_substituted`). The values are put in at once, as the equality, the
/// derivative and the free symbols of a `Subs` have them:
/// `Subs(x, (x, y), (y, z))` is `y`, not `z`.
pub fn substituted(expr: &Basic, variables: &[Basic], point: &[Basic]) -> PolyResult<Basic> {
    let mut apart: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for v in variables {
        let mixed: bool = variables
            .iter()
            .zip(point)
            .any(|(w, p)| v != w && p.free_symbols().contains(v));
        if mixed && !apart.contains_key(v) {
            let dummy: Basic = match v.head() {
                Head::Symbol(d) | Head::Dummy(d, _) => crate::core::symbol::Dummy::new(&d.name, &d.given).0,
                _ => crate::core::symbol::Dummy::new(&v.to_string(), &[]).0,
            };
            apart.insert(v.clone(), dummy);
        }
    }
    if !apart.is_empty() {
        let moved: Basic = xreplace_evaluated(expr, &apart)?;
        let renamed: Vec<Basic> = variables.iter().map(|v| apart.get(v).unwrap_or(v).clone()).collect();
        return substituted(&moved, &renamed, point);
    }
    let derivatives: Vec<Basic> = expr
        .preorder()
        .into_iter()
        .filter(|n| matches!(n.head(), Head::Derivative))
        .collect();
    let free_symbols = expr.free_symbols();
    let mut blocked: Vec<(Basic, Basic)> = Vec::new();
    let mut free: Vec<(Basic, Basic)> = Vec::new();
    for (v, p) in variables.iter().zip(point) {
        let differentiated: bool = derivatives
            .iter()
            .any(|d| derivative_orders(d).iter().any(|(s, _)| s == v));
        let capturing: bool = !p.is_symbol() || (free_symbols.contains(p) && p != v);
        if differentiated && capturing {
            blocked.push((v.clone(), p.clone()));
        } else {
            free.push((v.clone(), p.clone()));
        }
    }
    let inner: Basic = if free.is_empty() {
        expr.clone()
    } else {
        super::subs::subs_pairs(expr, &free)?
    };
    if blocked.is_empty() {
        return Ok(inner);
    }
    let (vs, ps): (Vec<Basic>, Vec<Basic>) = blocked.into_iter().unzip();
    Ok(subs_node(&inner, vs, ps))
}

/// The Taylor series of `e` in `x` at 0 to the order `n` from its
/// derivatives, when `e` is built of undefined functions (taken as analytic),
/// their derivatives and substitutions, sums, products and natural powers;
/// `e` itself otherwise. Not SymPy's: the series of `Subs(Derivative(f(x, y,
/// z), x), y, g(x, z))` in `z` was the `Subs` without an order term (SymPy's
/// was wrong, sympy/sympy#21394) (`_taylor_of_undefined`).
pub(crate) fn taylor_of_undefined(e: &Basic, x: &Basic, n: i64) -> PolyResult<Basic> {
    for node in e.preorder() {
        if !super::expr::is_expr(&node)
            || !node.has(x)
            || node.is_symbol()
            || matches!(
                node.head(),
                Head::Undefined(_) | Head::Derivative | Head::Subs | Head::Add | Head::Mul
            )
        {
            continue;
        }
        if node.is_pow()
            && node.args()[1]
                .as_rational()
                .is_some_and(|r| r.is_int() && !rat_is_negative(r))
        {
            continue;
        }
        return Ok(e.clone());
    }
    let mut terms: Vec<Basic> = Vec::new();
    let mut derived: Basic = e.clone();
    let mut factorial_k: Basic = Basic::one();
    for k in 0..n {
        let value: Basic = super::subs::subs(&derived, x, &Basic::zero())?;
        let undefined: bool = value.preorder().iter().any(|v| {
            matches!(
                v.head(),
                Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
            )
        });
        if !super::expr::is_expr(&value) || undefined {
            return Ok(e.clone());
        }
        if k > 0 {
            factorial_k = mul(&[factorial_k, Basic::int(k)])?;
        }
        let term: Basic = mul(&[value, pow(x, &Basic::int(k))?])?;
        terms.push(super::mul::div(&term, &factorial_k)?);
        derived = derivative(&derived, x)?;
    }
    terms.push(super::order::order_at_zero(&pow(x, &Basic::int(n))?, x)?);
    add(&terms)
}

fn is_zero_rational(e: &Basic) -> bool {
    e.as_rational().is_some_and(|v| v.is_zero())
}

/// The point `c` when `cond` is `Eq(s, c)`, an equation linear in `s` with a
/// coefficient free of it (or a conjunction with one): the condition then
/// holds at most at `s = c` (`_point_of`).
fn point_of(cond: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(cond.head(), Head::And) {
        for a in cond.args() {
            if let Some(found) = point_of(a, s)? {
                return Ok(Some(found));
            }
        }
        return Ok(None);
    }
    if !matches!(cond.head(), Head::Relational(RelOp::Eq)) {
        return Ok(None);
    }
    let Some((constant, slope)) = linear_in(&super::add::sub(&cond.args()[0], &cond.args()[1])?, s)? else {
        return Ok(None);
    };
    if !is_false(&slope, Predicate::zero) {
        return Ok(None);
    }
    let minus: Basic = mul(&[Basic::negative_one(), constant])?;
    Ok(Some(mul(&[minus, pow(&slope, &Basic::negative_one())?])?))
}

/// `(value at s = 0, slope)` of a difference linear in `s` with a slope free
/// of it, else `None` (`_linear_in`).
fn linear_in(difference: &Basic, s: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let d: Basic = expand_default(difference)?;
    let slope: Basic = derivative(&d, s)?;
    if slope.free_symbols().contains(s) {
        return Ok(None);
    }
    let constant: Basic = substituted(&d, std::slice::from_ref(s), &[Basic::zero()])?;
    Ok(Some((constant, slope)))
}

/// Whether `cond` holds on the punctured neighbourhood of `s = c` on the
/// right (`side = 1`) or on the left (`-1`), from the signs of the linear
/// differences of its relations; `None` when not found (`_holds_beside`).
fn holds_beside(cond: &Basic, s: &Basic, c: &Basic, side: i32) -> PolyResult<Option<bool>> {
    if let Some(value) = super::logic::truth(cond) {
        return Ok(Some(value));
    }
    let op: RelOp = match cond.head() {
        Head::Not => return Ok(holds_beside(&cond.args()[0], s, c, side)?.map(|v| !v)),
        Head::And | Head::Or => {
            // the value which decides: false of a conjunction, true of a disjunction
            let deciding: bool = matches!(cond.head(), Head::Or);
            let mut open: bool = false;
            for a in cond.args() {
                match holds_beside(a, s, c, side)? {
                    Some(v) if v == deciding => return Ok(Some(deciding)),
                    None => open = true,
                    Some(_) => {}
                }
            }
            return Ok(if open { None } else { Some(!deciding) });
        }
        Head::Relational(op) => *op,
        _ => return Ok(None),
    };
    if !cond.free_symbols().contains(s) {
        return Ok(None);
    }
    let Some((constant, slope)) = linear_in(&super::add::sub(&cond.args()[0], &cond.args()[1])?, s)? else {
        return Ok(None);
    };
    let at_c: Basic = expand_default(&add(&[constant, mul(&[slope.clone(), c.clone()])?])?)?;
    let sign: i32 = if is_zero_rational(&at_c) {
        if is_true(&slope, Predicate::extended_positive) {
            side
        } else if is_true(&slope, Predicate::extended_negative) {
            -side
        } else if is_true(&slope, Predicate::zero) {
            0
        } else {
            return Ok(None);
        }
    } else if is_true(&at_c, Predicate::extended_positive) {
        1
    } else if is_true(&at_c, Predicate::extended_negative) {
        -1
    } else if is_false(&at_c, Predicate::zero) && matches!(op, RelOp::Eq | RelOp::Ne) {
        return Ok(Some(op == RelOp::Ne));
    } else {
        return Ok(None);
    };
    Ok(Some(match op {
        RelOp::Eq => sign == 0,
        RelOp::Ne => sign != 0,
        RelOp::Lt => sign < 0,
        RelOp::Le => sign <= 0,
        RelOp::Gt => sign > 0,
        RelOp::Ge => sign >= 0,
    }))
}

fn has_nan(e: &Basic) -> bool {
    e.preorder().iter().any(|n| matches!(n.head(), Head::NaN))
}

/// Whether two values found by limits are equal (`None`: unknown) (`_same`).
fn same_limit(a: &Basic, b: &Basic) -> PolyResult<Option<bool>> {
    if a == b {
        return Ok(Some(true));
    }
    if has_nan(a) || has_nan(b) {
        return Ok(None);
    }
    let difference: Basic = expand_default(&super::add::sub(a, b)?)?;
    if is_zero_rational(&difference) {
        return Ok(Some(true));
    }
    super::expr::equals_opt(&difference, &Basic::zero())
}

/// The derivative of the piecewise function at `s = c`, where the branch `i`
/// holds alone: from the branches which hold beside the point on each side
/// (`nan` at a jump or a corner); `None` when a branch or a limit is not found
/// (`_point_derivative`).
fn point_derivative(pairs: &[(Basic, Basic)], i: usize, s: &Basic, c: &Basic) -> PolyResult<Option<Basic>> {
    let at_c: Basic = substituted(&pairs[i].0, std::slice::from_ref(s), std::slice::from_ref(c))?;
    if has_nan(&at_c) {
        return Ok(Some(Basic::nan())); // no value of the derivative before: none of this one
    }
    let mut slopes: Vec<Basic> = Vec::new();
    for (side, direction) in [(1, "+"), (-1, "-")] {
        let mut beside: Option<&Basic> = None;
        for (expr_j, cond_j) in pairs {
            match holds_beside(cond_j, s, c, side)? {
                None => return Ok(None),
                Some(true) => {
                    beside = Some(expr_j);
                    break;
                }
                Some(false) => {}
            }
        }
        let Some(beside) = beside else {
            return Ok(None);
        };
        let limits = || -> PolyResult<(Basic, Basic)> {
            let near: Basic = super::limits::limit(beside, s, c, direction)?;
            let slope: Basic = super::limits::limit(&derivative(beside, s)?, s, c, direction)?;
            Ok((near, slope))
        };
        let (near, slope) = match limits() {
            Ok(found) => found,
            Err(PolyError::NotImplemented(_) | PolyError::Pole(_) | PolyError::Value(_)) => return Ok(None),
            Err(raised) => return Err(raised),
        };
        let open = |e: &Basic| e.preorder().iter().any(|n| matches!(n.head(), Head::Limit));
        if open(&near) || open(&slope) {
            return Ok(None);
        }
        match same_limit(&at_c, &near)? {
            None => return Ok(None),
            Some(false) => return Ok(Some(Basic::nan())), // a jump
            Some(true) => slopes.push(slope),
        }
    }
    Ok(same_limit(&slopes[0], &slopes[1])?.map(|equal| if equal { slopes[0].clone() } else { Basic::nan() }))
}

/// The derivative of a `Piecewise`: each expression differentiated, except at
/// a branch which holds at a single point `s = c` (`(1, True)` after
/// `(sin(x)/x, Ne(x, 0))`): its derivative is the derivative of the function
/// at `c`, not of the expression. Where the function is continuous at `c`,
/// that is the common limit of the derivatives of the branches beside the
/// point (by the mean value theorem); at a jump, or where the two limits
/// differ, there is none (`nan`); when a branch or a limit is not found, the
/// value of that branch alone stays unevaluated, `Subs(Derivative(f, s), s,
/// c)`. SymPy differentiates the expression of the point, `0`, and gives `0`
/// for the second derivative of `sinc` at 0, which is `-1/3`
/// (sympy/sympy#11402) (`_piecewise_derivative`).
fn piecewise_derivative(e: &Basic, s: &Basic) -> PolyResult<Basic> {
    use super::logic::{and_, not_};
    let pairs: Vec<(Basic, Basic)> = e
        .args()
        .iter()
        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
        .collect();
    let mut derived: Vec<(Basic, Basic)> = Vec::new();
    for (i, (expr_i, cond_i)) in pairs.iter().enumerate() {
        let mut conjuncts: Vec<Basic> = vec![cond_i.clone()];
        conjuncts.extend(pairs[..i].iter().map(|(_, c)| not_(c)));
        let effective: Basic = and_(&conjuncts);
        let point: Option<Basic> = if effective.free_symbols().contains(s) {
            point_of(&effective, s)?
        } else {
            None
        };
        let value: Basic = match point {
            None => derivative(expr_i, s)?,
            Some(c) => match point_derivative(&pairs, i, s, &c)? {
                Some(value) => value,
                None => subs_node(&derivative_node(e, &[(s.clone(), 1)]), vec![s.clone()], vec![c]),
            },
        };
        derived.push((value, cond_i.clone()));
    }
    crate::functions::elementary::piecewise::piecewise(&derived)
}

/// The largest integer power of a non-commutative base which [`derivative`]
/// differentiates by the product rule (`_NONCOMMUTATIVE_POWER`).
const NONCOMMUTATIVE_POWER: i64 = 64;

/// The derivative of `e` with respect to the symbol `s` (`_derivative`).
pub fn derivative(e: &Basic, s: &Basic) -> PolyResult<Basic> {
    if e == s {
        return Ok(Basic::one());
    }
    if !e.free_symbols().contains(s) {
        return Ok(Basic::zero());
    }
    match e.head() {
        Head::Add => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in e.args() {
                terms.push(derivative(t, s)?);
            }
            add(&terms)
        }
        Head::Mul => {
            let mut terms: Vec<Basic> = Vec::new();
            for (i, f) in e.args().iter().enumerate() {
                let d: Basic = derivative(f, s)?;
                if is_zero_rational(&d) {
                    continue;
                }
                let mut factors: Vec<Basic> = e.args()[..i].to_vec();
                factors.push(d);
                factors.extend(e.args()[i + 1..].iter().cloned());
                terms.push(mul(&factors)?);
            }
            add(&terms)
        }
        Head::Pow => {
            let (b, ex) = (&e.args()[0], &e.args()[1]);
            if !is_true(b, Predicate::commutative) && b.free_symbols().contains(s) {
                // a base which does not commute with its derivative: the product
                // rule on the factors of the power, the derivative of each in its
                // place; n*b**(n - 1)*db put it last, the derivative of (A +
                // x*B)**2 was 2*(x*B + A)*B instead of A*B + B*A + 2*x*B**2
                // (sympy/sympy#32058 SP5)
                let power: Option<i64> = ex
                    .as_rational()
                    .filter(|r| r.is_int())
                    .and_then(|r| i64::try_from(&numer(r)).ok())
                    .filter(|n| 0 < *n && *n <= NONCOMMUTATIVE_POWER);
                let Some(n) = power else {
                    return Ok(derivative_node(e, &[(s.clone(), 1)]));
                };
                let db: Basic = derivative(b, s)?;
                let mut terms: Vec<Basic> = Vec::new();
                for j in 0..n {
                    terms.push(mul(&[
                        pow(b, &Basic::int(j))?,
                        db.clone(),
                        pow(b, &Basic::int(n - 1 - j))?,
                    ])?);
                }
                return add(&terms);
            }
            if !ex.free_symbols().contains(s) {
                let inner: Basic = mul(&[ex.clone(), derivative(b, s)?])?;
                return mul(&[inner, e.clone(), pow(b, &Basic::negative_one())?]);
            }
            let log_b: Basic = crate::functions::elementary::exponential::log(b)?;
            let first: Basic = mul(&[derivative(ex, s)?, log_b])?;
            let second: Basic = mul(&[ex.clone(), derivative(b, s)?, pow(b, &Basic::negative_one())?])?;
            mul(&[e.clone(), add(&[first, second])?])
        }
        // (an Application of the core without a rule: Mod is no DefinedFunction)
        Head::Function(super::basic::Function::Mod) => Ok(derivative_node(e, &[(s.clone(), 1)])),
        Head::Function(f) => {
            if let Some(own) = crate::functions::eval_derivative(*f, e, s)? {
                return Ok(own);
            }
            let mut chain: Vec<Basic> = Vec::new();
            for (i, a) in e.args().iter().enumerate() {
                let da: Basic = derivative(a, s)?;
                if !is_zero_rational(&da) {
                    chain.push(mul(&[crate::functions::fdiff(*f, e, i + 1)?, da])?);
                }
            }
            add(&chain)
        }
        Head::Undefined(u) => {
            let depending: usize = e.args().iter().filter(|a| a.free_symbols().contains(s)).count();
            let mut terms: Vec<Basic> = Vec::new();
            for (i, a) in e.args().iter().enumerate() {
                if !a.free_symbols().contains(s) {
                    continue;
                }
                if a.is_symbol() && depending <= 1 {
                    terms.push(derivative_node(e, &[(a.clone(), 1)]));
                    continue;
                }
                let xi: Basic = super::Dummy::new(&format!("xi_{}", i + 1), &[]).0;
                let mut args: Vec<Basic> = e.args().to_vec();
                args[i] = xi.clone();
                let inner: Basic = u.apply(args)?;
                let at: Basic = substituted(
                    &derivative_node(&inner, &[(xi.clone(), 1)]),
                    &[xi],
                    std::slice::from_ref(a),
                )?;
                terms.push(mul(&[at, derivative(a, s)?])?);
            }
            add(&terms)
        }
        Head::Piecewise => piecewise_derivative(e, s),
        Head::Hyper | Head::MeijerG => crate::functions::special::hyper::hyper_derivative(e, s),
        Head::FoxH => crate::functions::special::foxh::foxh_derivative(e, s),
        Head::RootSum => crate::polys::rootoftools::derivative(e, s),
        Head::Integral => crate::integrals::integral::derivative(e, s),
        Head::NonElementaryIntegral => {
            if *s == e.args()[1] {
                return Ok(e.args()[0].clone());
            }
            if !e.args()[0].free_symbols().contains(s) {
                return Ok(Basic::zero());
            }
            Ok(derivative_node(e, &[(s.clone(), 1)]))
        }
        Head::Derivative => {
            let mut orders: Vec<(Basic, Basic)> = derivative_orders(e);
            orders.push((s.clone(), Basic::one()));
            canonical_derivative(&e.args()[0], orders)
        }
        Head::Subs => {
            let (expr, variables, point) = (&e.args()[0], e.args()[1].args(), e.args()[2].args());
            let mut terms: Vec<Basic> = Vec::new();
            if expr.free_symbols().contains(s) && !variables.contains(s) {
                terms.push(substituted(&derivative(expr, s)?, variables, point)?);
            }
            for (v, p) in variables.iter().zip(point) {
                let dp: Basic = derivative(p, s)?;
                if is_zero_rational(&dp) {
                    continue;
                }
                terms.push(mul(&[substituted(&derivative(expr, v)?, variables, point)?, dp])?);
            }
            add(&terms)
        }
        Head::Series(_) => match crate::series::nodes::derivative(e, s)? {
            Some(d) => Ok(d),
            None => Ok(derivative_node(e, &[(s.clone(), 1)])),
        },
        _ => Ok(derivative_node(e, &[(s.clone(), 1)])),
    }
}

/// The derivative with its variables in the canonical order, as SymPy's
/// `diff` gives it (the node keeps the order given): the mixed derivatives of
/// a smooth function are equal (`f(x, y).diff(x, y) - f(x, y).diff(y, x)` did
/// not cancel: sympy/sympy#31275, V61) (`_canonical_derivative`).
fn canonical_derivative(e: &Basic, mut orders: Vec<(Basic, Basic)>) -> PolyResult<Basic> {
    orders.sort_by_cached_key(|(s, _)| super::sorting::sort_key(s));
    derivative_node_orders(e, &orders)
}

/// The derivative of `e` with respect to the symbols with their counts
/// (`diff(e, (x, 2), y)`). The variable may be an undefined function of
/// symbols, `f(x)`, which is then an independent variable, as in the calculus
/// of variations: its own derivatives do not depend on it.
///
/// A derivative of order 3 or more of `exp(P)`, `P` a polynomial of degree 2
/// at least in the variable, is `Q*exp(P)` with `Q` expanded, from a
/// recurrence on polynomials (fast at high orders); the orders 1 and 2 keep
/// the shape of the chain rule.
pub fn diff(e: &Basic, counts: &[(Basic, u64)]) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let mut result: Basic = e.clone();
    for (s, n) in counts {
        if !matches!(s.head(), Head::Undefined(_)) {
            if let Some(fast) = exp_polynomial_derivative(&result, s, *n)? {
                result = fast;
                continue;
            }
        }
        for _ in 0..*n {
            result = if matches!(s.head(), Head::Undefined(_)) {
                derivative_in_function(&result, s)?
            } else {
                derivative(&result, s)?
            };
        }
    }
    Ok(result)
}

/// The `n`-th derivative of `exp(P)`, `P` a polynomial in `s` of degree 2 at
/// least, as `Q_n*exp(P)` with the expanded polynomial `Q_n` of the
/// recurrence `Q_0 = 1`, `Q_(k+1) = Q_k' + Q_k P'`, on polynomials rather
/// than expressions (sympy/sympy#31330: the 60th derivative of `exp(x**3 -
/// 2*x)` took 4 s by differentiating the expression 60 times); `None` for any
/// other expression, a derivative of order 1 or 2 (which keep the shape of
/// the chain rule, see docs/conventions.md), or a `P` with coefficients
/// outside the polynomial domains (`_exp_polynomial_derivative`).
fn exp_polynomial_derivative(e: &Basic, s: &Basic, n: u64) -> PolyResult<Option<Basic>> {
    use crate::polys::polytools::Poly;
    if n < 3 || !e.is_function(Function::Exp) {
        return Ok(None);
    }
    let p: Poly = match Poly::new(&e.args()[0], std::slice::from_ref(s)) {
        Ok(p) => p,
        Err(PolyError::Polys(..)) => return Ok(None),
        Err(err) => return Err(err),
    };
    if p.degree(0)? < 2 {
        return Ok(None);
    }
    let dp: Poly = p.diff(0);
    let mut q: Poly = dp.clone();
    for _ in 0..n - 1 {
        crate::timeout::check()?;
        q = q.diff(0).add(&q.mul(&dp)?)?;
    }
    Ok(Some(mul(&[q.as_expr()?, e.clone()])?))
}

/// [`diff`] with orders which may be symbolic: the derivative of such an order
/// is not evaluated (the derivative of order 0 is the expression itself, so
/// that not even an expression free of the variable has the derivative 0).
pub fn diff_orders(e: &Basic, orders: &[(Basic, Basic)]) -> PolyResult<Basic> {
    // (every order is checked before the first derivative)
    for (_, n) in orders {
        if super::assumptions::is_number(n) && n.args().is_empty() {
            if !n.is_integer_value() {
                return Err(PolyError::Type(format!(
                    "the order of differentiation {} is not an integer",
                    n
                )));
            }
            if n.as_rational().is_some_and(|r| *r < crate::numbers::Rat::ZERO) {
                return Err(crate::error::value_error(
                    "order of differentiation must be nonnegative".to_string(),
                ));
            }
        } else if super::expr::is(n, Predicate::integer) == Some(false)
            || super::expr::is(n, Predicate::negative) == Some(true)
            || n.free_symbols().is_empty()
        {
            return Err(crate::error::value_error(format!(
                "order of differentiation must be a nonnegative integer, got {}",
                n
            )));
        }
    }
    let mut result: Basic = e.clone();
    for (s, n) in orders {
        if n.is_integer_value() {
            let count: u64 = u64::try_from(n.as_rational().expect("an integer").numerator())
                .map_err(|_| crate::error::not_ported("a derivative of an order beyond a machine word"))?;
            result = diff(&result, &[(s.clone(), count)])?;
        } else if matches!(s.head(), Head::Undefined(_)) {
            return Err(PolyError::Type(format!(
                "the derivative of symbolic order with respect to {} is not supported",
                s
            )));
        } else if matches!(result.head(), Head::Derivative) {
            let mut all: Vec<(Basic, Basic)> = derivative_orders(&result);
            all.push((s.clone(), n.clone()));
            result = canonical_derivative(&result.args()[0], all)?;
        } else {
            result = derivative_node_orders(&result, &[(s.clone(), n.clone())])?;
        }
    }
    Ok(result)
}

/// The derivative of `e` with respect to `f(x)` as an independent variable:
/// the derivatives of `f(x)` are constants. A node which binds a variable of
/// `f(x)` around it (an integral over `x`) is refused: its derivative is a
/// functional one.
///
/// A sum, a product or a substitution which applies the function of `f(x)` to
/// its bound variable (`Sum(f(k), (k, 1, 3))` for `f(2)`) has `f(2)` among its
/// terms although it does not contain it: a sum or a product over a range of
/// integers is written term by term and a substitution done, the others are
/// refused (the derivative was 0, sympy/sympy#32058 SC8)
/// (`_derivative_in_function`).
fn derivative_in_function(e: &Basic, f: &Basic) -> PolyResult<Basic> {
    use std::collections::HashMap;
    let e: &Basic = &replace_where(e, &|node| binds_application(node, f), &|node| {
        Ok(unbound(node)?.unwrap_or_else(|| node.clone()))
    })?;
    let mut hidden: Vec<(Basic, Basic)> = Vec::new();
    let of_f = f.free_symbols();
    for node in e.preorder() {
        let binds: bool = binds_application(&node, f);
        if !node.has(f) && !binds {
            continue;
        }
        if matches!(node.head(), Head::Derivative) {
            if hidden.iter().all(|(k, _)| *k != node) {
                hidden.push((node, super::symbol::Dummy::new("d", &[]).0));
            }
        } else if (matches!(node.head(), Head::Integral)
            || super::traversal::bound_symbols(&node).iter().any(|s| of_f.contains(s))
            || binds)
            && !hidden.iter().any(|(outer, _)| outer.has(&node))
        {
            return Err(PolyError::NotImplemented(format!(
                "the derivative of {} with respect to {}",
                node, f
            )));
        }
    }
    let d: Basic = super::symbol::Dummy::new("f", &[]).0;
    let mut rule: HashMap<Basic, Basic> = hidden.iter().cloned().collect();
    rule.insert(f.clone(), d.clone());
    let inner: Basic = xreplace_evaluated(e, &rule)?;
    let shown: HashMap<Basic, Basic> = hidden.into_iter().map(|(k, v)| (v, k)).collect();
    xreplace_evaluated(&super::subs::subs(&derivative(&inner, &d)?, &d, f)?, &shown)
}

/// The most terms of a sum or a product which [`unbound`] writes out
/// (`_UNBOUND_TERMS`).
const UNBOUND_TERMS: i64 = 1000;

/// Whether `node`, a sum, a product, an integral or a substitution, applies
/// the function of `f` to arguments with a variable which it binds
/// (`_binds_application`).
fn binds_application(node: &Basic, f: &Basic) -> bool {
    if !matches!(node.head(), Head::Sum | Head::Product | Head::Integral | Head::Subs) {
        return false;
    }
    let Head::Undefined(function) = f.head() else {
        return false;
    };
    let bound: Vec<Basic> = super::traversal::bound_symbols(node);
    node.preorder().iter().any(|a| {
        matches!(a.head(), Head::Undefined(g) if g == function) && {
            let free = a.free_symbols();
            bound.iter().any(|s| free.contains(s))
        }
    })
}

/// A sum or a product over one range of at most [`UNBOUND_TERMS`] integers
/// term by term, a substitution done; `None` otherwise (`_unbound`).
fn unbound(node: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(node.head(), Head::Subs) {
        return Ok(Some(substituted(
            &node.args()[0],
            node.args()[1].args(),
            node.args()[2].args(),
        )?));
    }
    if !matches!(node.head(), Head::Sum | Head::Product) {
        return Ok(None);
    }
    let limits = crate::concrete::expr_with_limits::limits(node);
    let [(i, a, b)] = limits.as_slice() else {
        return Ok(None);
    };
    let (Some(low), Some(high)) = (
        a.as_rational().filter(|r| r.is_int()).map(numer),
        b.as_rational().filter(|r| r.is_int()).map(numer),
    ) else {
        return Ok(None);
    };
    let Some(count) = i64::try_from(&(&high - &low))
        .ok()
        .filter(|n| (-1..UNBOUND_TERMS).contains(n))
    else {
        return Ok(None);
    };
    let mut terms: Vec<Basic> = Vec::new();
    for v in 0..=count {
        let at: Basic = Basic::integer(&low + Int::from(v));
        terms.push(super::subs::subs(&node.args()[0], i, &at)?);
    }
    Ok(Some(if matches!(node.head(), Head::Sum) {
        add(&terms)?
    } else {
        mul(&terms)?
    }))
}

/// The tree evaluated bottom up with the evaluating functions (`doit`).
pub fn doit(e: &Basic) -> PolyResult<Basic> {
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    if matches!(e.head(), Head::RootSum) {
        // RootSum.doit: with the roots, its arguments left alone
        return crate::polys::rootoftools::doit(e);
    }
    if matches!(e.head(), Head::AlgebraicNumber) {
        return super::algebraic_number::as_expr(e, None);
    }
    if matches!(e.head(), Head::Limit) {
        return crate::core::limits::doit(e, true);
    }
    if matches!(e.head(), Head::Sum) {
        return crate::concrete::summations::sum_doit(e, true);
    }
    if matches!(e.head(), Head::Product) {
        return crate::concrete::products::product_doit(e, true);
    }
    if matches!(e.head(), Head::Integral) {
        return crate::integrals::integral::doit(e);
    }
    if matches!(e.head(), Head::Piecewise) && super::parameters::evaluate() {
        // the pairs evaluated, the conditions first: the expressions of
        // the pairs which cannot apply are not evaluated (Piecewise.doit)
        let value: Option<Basic> = crate::functions::elementary::piecewise::reachable(e, &doit, false)?;
        return Ok(value.expect("reachable without shortcut has a value"));
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in e.args() {
        args.push(doit(a)?);
    }
    rebuild_evaluated(e, args)
}

// ---------------------------------------------------------------------
// count_ops

// PORTED FROM SYMPY: sympy/core/function.py:_coeff_isneg (SymPy 1.14)
/// Whether the leading numerical coefficient of `a` is negative.
fn coeff_isneg(a: &Basic) -> bool {
    use super::assumptions::Predicate;
    let first: &Basic = if a.is_mul() && !a.args().is_empty() {
        &a.args()[0]
    } else {
        a
    };
    first.is_number_class() && super::expr::is(first, Predicate::extended_negative) == Some(true)
}

fn tally(counts: &mut std::collections::BTreeMap<String, i64>, name: &str, n: i64) {
    if n != 0 {
        *counts.entry(name.to_string()).or_insert(0) += n;
    }
}

// PORTED FROM SYMPY: sympy/core/function.py:count_ops (SymPy 1.14)
fn count_into(e: &Basic, counts: &mut std::collections::BTreeMap<String, i64>) -> PolyResult<()> {
    use super::logic::is_boolean;
    match e.head() {
        Head::Rational { value, .. } => {
            tally(counts, "DIV", i64::from(!value.is_int()));
            tally(counts, "NEG", i64::from(*value < crate::numbers::Rat::ZERO));
            return Ok(());
        }
        Head::Add => {
            // every term negative: NEG and (n - 1) SUB; otherwise a SUB per
            // negative term and an ADD per positive term but one
            let terms: &[Basic] = e.args();
            let negatives: Vec<bool> = terms.iter().map(coeff_isneg).collect();
            if negatives.iter().all(|n| *n) {
                tally(counts, "NEG", 1);
                tally(counts, "SUB", terms.len() as i64 - 1);
            } else {
                tally(counts, "SUB", negatives.iter().filter(|n| **n).count() as i64);
                tally(counts, "ADD", negatives.iter().filter(|n| !**n).count() as i64 - 1);
            }
            for (t, negative) in terms.iter().zip(&negatives) {
                if *negative {
                    count_into(&mul(&[Basic::negative_one(), t.clone()])?, counts)?;
                } else {
                    count_into(t, counts)?;
                }
            }
            return Ok(());
        }
        Head::Exp1 => {
            tally(counts, "EXP", 1); // SymPy: E is exp(1)
            return Ok(());
        }
        Head::Mul => {
            let mut a: Basic = e.clone();
            if coeff_isneg(e) {
                tally(counts, "NEG", 1);
                let first: &Basic = &a.args()[0];
                if *first == Basic::negative_one()
                    && matches!(
                        first.head(),
                        Head::Rational {
                            integer_class: true,
                            ..
                        }
                    )
                {
                    let rest: Vec<Basic> = a.args()[1..].to_vec();
                    a = if rest.len() == 1 {
                        rest[0].clone()
                    } else {
                        super::mul::raw_mul(rest)
                    };
                } else {
                    a = mul(&[Basic::negative_one(), a.clone()])?;
                }
            }
            let (n, d) = crate::simplify::radsimp::fraction(&a)?;
            let is_integer = |b: &Basic| {
                matches!(
                    b.head(),
                    Head::Rational {
                        integer_class: true,
                        ..
                    }
                )
            };
            if is_integer(&n) {
                tally(counts, "DIV", 1);
                let negative: bool = n.as_rational().is_some_and(|v| *v < crate::numbers::Rat::ZERO);
                tally(counts, "NEG", i64::from(negative));
                count_into(&d, counts)?;
                return Ok(());
            }
            if !(is_integer(&d) && d == Basic::one()) {
                if !is_integer(&d) {
                    count_into(&d, counts)?;
                }
                tally(counts, "DIV", 1);
                count_into(&n, counts)?;
                return Ok(());
            }
            if a.is_mul() {
                tally(counts, "MUL", a.args().len() as i64 - 1);
                for f in a.args() {
                    count_into(f, counts)?;
                }
                return Ok(());
            }
            return count_into(&a, counts);
        }
        Head::Pow => {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            if matches!(exponent.head(), Head::Rational { .. }) && *exponent == Basic::negative_one() {
                tally(counts, "DIV", 1);
            } else {
                tally(counts, "POW", 1);
                count_into(exponent, counts)?;
            }
            return count_into(base, counts);
        }
        Head::Undefined(u) => {
            tally(counts, &format!("FUNC_{}", u.name.to_uppercase()), 1);
            for a in e.args() {
                count_into(a, counts)?;
            }
            return Ok(());
        }
        Head::Derivative => {
            tally(counts, "DERIVATIVE", 1);
            return count_into(&e.args()[0], counts);
        }
        Head::Subs => return count_into(&e.args()[0], counts),
        Head::Lambda => return count_into(super::lambda::body(e), counts),
        // (the arguments without a name of the node)
        Head::Tuple | Head::Dict | Head::Order => {
            for a in e.args() {
                count_into(a, counts)?;
            }
            return Ok(());
        }
        _ => {}
    }
    if matches!(e.head(), Head::Relational(_)) || (is_boolean(e) && !e.args().is_empty()) {
        tally(counts, &e.class_name().to_uppercase(), 1);
        for a in e.args() {
            count_into(a, counts)?;
        }
        return Ok(());
    }
    if !e.args().is_empty() {
        tally(counts, &e.class_name().to_uppercase(), 1);
        for a in e.args() {
            count_into(a, counts)?;
        }
    }
    Ok(())
}

/// The number of operations of an expression, as SymPy counts them
/// (`count_ops`).
pub fn count_ops(e: &Basic) -> PolyResult<i64> {
    let mut counts: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
    count_into(e, &mut counts)?;
    Ok(counts.values().sum())
}

/// The kinds of the operations as a sum of symbols (`count_ops(e,
/// visual=True)`: `2*ADD + MUL + POW`).
pub fn count_ops_visual(e: &Basic) -> PolyResult<Basic> {
    let mut counts: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
    count_into(e, &mut counts)?;
    let mut terms: Vec<Basic> = Vec::new();
    for (name, n) in counts {
        terms.push(mul(&[Basic::integer(n.into()), super::Symbol::new(&name, &[]).0])?);
    }
    add(&terms)
}

/// The numbers of the expression turned into floats of `n` digits, the
/// exponents of the powers too when `exponent` is set (`nfloat`).
pub fn nfloat(e: &Basic, n: usize, exponent: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    if e.is_number_class() {
        return Ok(match e.as_rational() {
            Some(value) => Basic::float(value, super::float::dps_to_prec(n as i64)),
            None => e.clone(),
        });
    }
    if super::printing::is_number_symbol(e) {
        return super::evalf::evalf(e, n, &[]);
    }
    if e.is_pow() && !exponent {
        return super::power::pow(&nfloat(&e.args()[0], n, exponent)?, &e.args()[1]);
    }
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    let mut args: Vec<Basic> = Vec::with_capacity(e.args().len());
    for a in e.args() {
        args.push(nfloat(a, n, exponent)?);
    }
    rebuild_evaluated(e, args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::basic::UndefinedFunction;
    use crate::core::printing::sstr;
    use crate::core::Symbol;
    use std::sync::Arc;

    /// The product rule in the order of the factors (sympy/sympy#32058 SP5).
    #[test]
    fn the_derivative_of_a_power_which_does_not_commute() {
        use crate::core::assumptions::Predicate;
        let x: Basic = Symbol::new("x", &[]).0;
        let letter = |name: &str| Symbol::new(name, &[(Predicate::commutative, false)]).0;
        let (a, b) = (letter("A"), letter("B"));
        let u: Basic = add(&[a, mul(&[x.clone(), b.clone()]).unwrap()]).unwrap();
        let square: Basic = pow(&u, &Basic::int(2)).unwrap();
        let expected: Basic = add(&[mul(&[b.clone(), u.clone()]).unwrap(), mul(&[u.clone(), b]).unwrap()]).unwrap();
        assert_eq!(diff(&square, &[(x.clone(), 1)]).unwrap(), expected);
        let inverse: Basic = pow(&u, &Basic::int(-1)).unwrap();
        assert!(matches!(diff(&inverse, &[(x, 1)]).unwrap().head(), Head::Derivative));
    }

    /// The sum of a sum is split, unless a bound is infinite: `simplify` left
    /// `x*Sum(k**2 + k, (k, 1, m))` for `x*Sum(k*(k + 1), (k, 1, m))`.
    #[test]
    fn a_sum_is_split_by_the_expansion() {
        let (k, m) = (Symbol::new("k", &[]).0, Symbol::new("m", &[]).0);
        let summand: Basic = add(&[pow(&k, &Basic::int(2)).unwrap(), k.clone()]).unwrap();
        let sum_to = |f: &Basic, end: Basic| -> Basic {
            let limits: Basic = Basic::new(Head::Tuple, vec![k.clone(), Basic::one(), end]);
            crate::concrete::expr_with_limits::sum_(f, &[limits]).unwrap()
        };
        let found: Basic = expand_default(&sum_to(&summand, m)).unwrap();
        assert_eq!(sstr(&found), "Sum(k, (k, 1, m)) + Sum(k**2, (k, 1, m))");
        let infinite: Basic = sum_to(&summand, Basic::oo());
        assert_eq!(expand_default(&infinite).unwrap(), infinite);
    }

    #[test]
    fn an_expansion_over_the_limit_gives_none() {
        let sum = |name: &str| -> Basic {
            let terms: Vec<Basic> = (0..10).map(|i| Symbol::new(&format!("{name}{i}"), &[]).0).collect();
            add(&terms).unwrap()
        };
        let product: Basic = mul(&[sum("a"), sum("b")]).unwrap();
        let terms = |limit: usize| {
            within_expansion_limit(limit, || expand_method(&product))
                .unwrap()
                .map(|e| e.args().len())
        };
        assert_eq!(terms(100), Some(100));
        assert_eq!(terms(99), None);
        // (the limit ends with the call)
        assert_eq!(expand_method(&product).unwrap().args().len(), 100);
    }

    #[test]
    fn high_derivatives_of_the_exponential_of_a_polynomial() {
        use crate::core::parsing::parse;
        let x = parse("x", true).expect("a symbol");
        let of = |text: &str, n: u64| -> String {
            diff(&parse(text, true).expect("an expression"), &[(x.clone(), n)])
                .expect("a derivative")
                .to_string()
        };
        assert_eq!(of("exp(x**3)", 2), "9*x**4*exp(x**3) + 6*x*exp(x**3)");
        assert_eq!(of("exp(x**3)", 3), "(27*x**6 + 54*x**3 + 6)*exp(x**3)");
        assert_eq!(of("exp(2*x)", 5), "32*exp(2*x)");
        assert!(of("exp(x**3 - 2*x)", 60).contains(&format!("{}*x**120", Int::from(3).pow(60))));
    }

    #[test]
    fn docstring_examples() {
        let x: Basic = Symbol::new("x", &[]).0;
        let show = |e: PolyResult<Basic>| sstr(&e.unwrap());
        let cube: Basic = pow(&x, &Basic::int(3)).unwrap();
        assert_eq!(show(diff(&cube, &[(x.clone(), 1)])), "3*x**2");
        assert_eq!(
            show(diff(&pow(&x, &Basic::half()).unwrap(), &[(x.clone(), 1)])),
            "1/(2*sqrt(x))"
        );
        let f = Arc::new(UndefinedFunction::new("f", None, &[]));
        let fx: Basic = f.apply(vec![x.clone()]).unwrap();
        assert_eq!(
            show(diff(&mul(&[x.clone(), fx]).unwrap(), &[(x.clone(), 1)])),
            "x*Derivative(f(x), x) + f(x)"
        );
        let fx2: Basic = f.apply(vec![pow(&x, &Basic::int(2)).unwrap()]).unwrap();
        assert_eq!(
            show(diff(&fx2, &[(x.clone(), 1)])),
            "2*x*Subs(Derivative(f(_xi_1), _xi_1), _xi_1, x**2)"
        );
        let two_x: Basic = pow(&Basic::int(2), &x).unwrap();
        assert_eq!(show(diff(&two_x, &[(x.clone(), 1)])), "2**x*log(2)");
    }
}
