//! The other `rewrite` rules of the combinatorial functions and numbers,
//! ported from `sympy_extras.functions.combinatorial._rewrites` (those into
//! `gamma`, the factorials and `binomial` are in `core/rewriting.rs`, those
//! into `sqrt` in `functions/elementary/pow_rewrites.rs`): `factorial` and
//! `catalan` as products, `subfactorial` as `uppergamma`, `bell`, `euler`
//! and `harmonic` as sums, `harmonic` as `polygamma` and `zeta`,
//! `bernoulli`, `euler`, `genocchi` and `andre` between themselves and in
//! zeta functions, `fibonacci` in the golden ratio, `tribonacci` in the
//! tribonacci constant. Python's operators are kept as binary operations.

// PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py, sympy/functions/combinatorial/numbers.py
// (the _eval_rewrite_as_<name> methods) (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::is;
use crate::core::logic::true_;
use crate::core::relational::eq;
use crate::core::rewriting::{rewrite, RewriteHints, Rule};
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::elementary::inverse_rewrites::{call, i, n, pi, sqrt, X};
use crate::functions::elementary::piecewise::piecewise;
use Function as F;

type Out = PolyResult<Option<Basic>>;

fn q(p: i64, d: i64) -> X {
    X(Ok(Basic::from_rational(crate::numbers::rat(p, d))))
}

/// `f(a, b)`, evaluated.
fn call2(f: Function, a: X, b: X) -> X {
    a.binary(b, |u, v| crate::functions::apply_function(f, &[u.clone(), v.clone()]))
}

/// `base**e`.
fn pwx(base: X, e: X) -> X {
    base.binary(e, crate::core::power::pow)
}

fn dummy(name: &str, facts: &[(Predicate, bool)]) -> Basic {
    Dummy::new(name, facts).0
}

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

/// The limit `(v, low, high)`.
fn limit(v: &Basic, low: X, high: X) -> PolyResult<Basic> {
    Ok(crate::core::function::tuple(vec![v.clone(), low.0?, high.0?]))
}

fn sum(f: X, v: &Basic, low: X, high: X) -> X {
    X(f.0.and_then(|f| crate::concrete::expr_with_limits::sum_(&f, &[limit(v, low, high)?])))
}

fn product(f: X, v: &Basic, low: X, high: X) -> X {
    X(f.0.and_then(|f| crate::concrete::expr_with_limits::product_(&f, &[limit(v, low, high)?])))
}

/// The second argument, 1 without one.
fn second_or_one(args: &[Basic]) -> X {
    args.get(1).map(X::of).unwrap_or_else(|| n(1))
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:factorial._eval_rewrite_as_Product
fn factorial_as_product(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let k: &Basic = &args[0];
    if yes(k, Predicate::nonnegative) && yes(k, Predicate::integer) {
        let v: Basic = dummy("i", &[(Predicate::integer, true)]);
        return product(X::of(&v), &v, n(1), X::of(k)).done();
    }
    Ok(None)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:subfactorial._eval_rewrite_as_uppergamma
fn subfactorial_as_uppergamma(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    (call2(F::UpperGamma, X::of(&args[0]) + 1, n(-1)) * X::of(&Basic::e()).pw(-1)).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:fibonacci._eval_rewrite_as_GoldenRatio
fn fibonacci_as_golden_ratio(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    if args.len() != 1 {
        return Ok(None);
    }
    crate::functions::elementary::pow_rewrites::fibonacci_golden_ratio(&args[0]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:tribonacci._eval_rewrite_as_TribonacciConstant
fn tribonacci_as_constant(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    if args.len() != 1 {
        return Ok(None);
    }
    let b: X = pwx(n(586) + n(102) * sqrt(n(33)), q(1, 3));
    let tn: X = n(3) * b.clone() * pwx(X::of(&Basic::tribonacci_constant()), X::of(&args[0]))
        / (b.clone().pw(2) - n(2) * b + 4);
    call(F::Floor, tn + q(1, 2)).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:bernoulli._eval_rewrite_as_zeta
fn bernoulli_as_zeta(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let k: X = X::of(&args[0]);
    let value: Basic = (-k.clone() * call2(F::Zeta, n(1) - k, second_or_one(args))).0?;
    piecewise(&[(Basic::one(), eq(&args[0], &Basic::zero())?), (value, true_())]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:bell._eval_rewrite_as_Sum
fn bell_as_sum(node: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let m: &Basic = &args[0];
    if args.len() > 1 || !yes(m, Predicate::nonnegative) {
        return Ok(Some(node.clone())); // SymPy returns the node itself
    }
    let k: Basic = dummy("k", &[(Predicate::integer, true), (Predicate::nonnegative, true)]);
    let term: X = pwx(X::of(&k), X::of(m)) / call(F::Factorial, X::of(&k));
    (n(1) / X::of(&Basic::e()) * sum(term, &k, n(0), X::of(&Basic::oo()))).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:harmonic._eval_rewrite_as_polygamma
fn harmonic_as_polygamma(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let k: X = X::of(&args[0]);
    let m: Basic = second_or_one(args).0?;
    if !(yes(&m, Predicate::integer) && yes(&m, Predicate::positive)) {
        return Ok(None);
    }
    let order: X = X::of(&m) - 1;
    let first: Basic = (call2(F::PolyGamma, n(0), k.clone() + 1) + X::of(&Basic::euler_gamma())).0?;
    let other: Basic = (pwx(n(-1), X::of(&m))
        * (call2(F::PolyGamma, order.clone(), n(1)) - call2(F::PolyGamma, order, k + 1))
        / call(F::Gamma, X::of(&m)))
    .0?;
    piecewise(&[(first, eq(&m, &Basic::one())?), (other, true_())]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:harmonic._eval_rewrite_as_digamma,
// harmonic._eval_rewrite_as_trigamma (self.rewrite(polygamma))
fn harmonic_via_polygamma(node: &Basic, _: &[Basic], hints: &RewriteHints) -> Out {
    rewrite(node, &[], "polygamma", hints).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:harmonic._eval_rewrite_as_Sum
fn harmonic_as_sum(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let k: Basic = dummy("k", &[(Predicate::integer, true)]);
    sum(pwx(X::of(&k), -second_or_one(args)), &k, n(1), X::of(&args[0])).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:harmonic._eval_rewrite_as_zeta
fn harmonic_as_zeta(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let k: X = X::of(&args[0]);
    let m: Basic = second_or_one(args).0?;
    let first: Basic = (call(F::DiGamma, k.clone() + 1) + X::of(&Basic::euler_gamma())).0?;
    let other: Basic = (call(F::Zeta, X::of(&m)) - call2(F::Zeta, X::of(&m), k + 1)).0?;
    piecewise(&[(first, eq(&m, &Basic::one())?), (other, true_())]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:euler._eval_rewrite_as_Sum
fn euler_as_sum(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let m: X = X::of(&args[0]);
    match args.get(1) {
        None if yes(&args[0], Predicate::even) => {
            let kd: Basic = dummy("k", &[(Predicate::integer, true)]);
            let jd: Basic = dummy("j", &[(Predicate::integer, true)]);
            let (k, j) = (X::of(&kd), X::of(&jd));
            let h: X = m / 2;
            let top: X = n(2) * h + 1;
            let term: X = call2(F::Binomial, k.clone(), j.clone())
                * (pwx(n(-1), j.clone()) * pwx(k.clone() - n(2) * j, top.clone()))
                / (pwx(n(2), k.clone()) * pwx(i(), k.clone()) * k.clone());
            let inner: X = sum(term, &jd, n(0), k);
            (i() * sum(inner, &kd, n(1), top)).done()
        }
        Some(x) if *x != Basic::zero() => {
            let kd: Basic = dummy("k", &[(Predicate::integer, true)]);
            let k: X = X::of(&kd);
            let term: X = call2(F::Binomial, m.clone(), k.clone()) * call(F::Euler, k.clone()) / pwx(n(2), k.clone())
                * pwx(X::of(x) - q(1, 2), m.clone() - k);
            sum(term, &kd, n(0), m).done()
        }
        _ => Ok(None),
    }
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:euler._eval_rewrite_as_genocchi
fn euler_as_genocchi(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let m: X = X::of(&args[0]);
    let at_minus_one: Basic = eq(&args[0], &Basic::negative_one())?;
    let (first, other): (X, X) = match args.get(1).map(X::of) {
        None => (
            pi() / 2,
            -pwx(n(2), m.clone()) * call2(F::Genocchi, m.clone() + 1, q(1, 2)) / (m + 1),
        ),
        Some(x) => (
            call(F::DiGamma, (x.clone() + 1) / 2) - call(F::DiGamma, x.clone() / 2),
            -call2(F::Genocchi, m.clone() + 1, x) / (m + 1),
        ),
    };
    piecewise(&[(first.0?, at_minus_one), (other.0?, true_())]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:catalan._eval_rewrite_as_hyper
fn catalan_as_hyper(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let m: X = X::of(&args[0]);
    let ap: [Basic; 2] = [(n(1) - m.clone()).0?, (-m).0?];
    crate::functions::special::hyper::hyper(&ap, &[Basic::int(2)], &Basic::one()).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:catalan._eval_rewrite_as_Product
fn catalan_as_product(node: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let m: &Basic = &args[0];
    if !(yes(m, Predicate::integer) && yes(m, Predicate::nonnegative)) {
        return Ok(Some(node.clone())); // SymPy returns the node itself
    }
    let k: Basic = dummy("k", &[(Predicate::integer, true), (Predicate::positive, true)]);
    product((X::of(m) + X::of(&k)) / X::of(&k), &k, n(2), X::of(m)).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:genocchi._eval_rewrite_as_bernoulli
fn genocchi_as_bernoulli(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let m: X = X::of(&args[0]);
    let x: X = second_or_one(args);
    let at_one: bool = args.get(1).map_or(true, |x| *x == Basic::one());
    if at_one && yes(&args[0], Predicate::integer) && yes(&args[0], Predicate::nonnegative) {
        return (n(2) * (n(1) - pwx(n(2), m.clone())) * call(F::Bernoulli, m)).done();
    }
    let halved: X = call2(F::Bernoulli, m.clone(), (x.clone() + 1) / 2);
    (n(2) * (call2(F::Bernoulli, m.clone(), x) - pwx(n(2), m) * halved)).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:genocchi._eval_rewrite_as_dirichlet_eta
fn genocchi_as_eta(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let m: X = X::of(&args[0]);
    (n(-2) * m.clone() * call2(F::DirichletEta, n(1) - m, second_or_one(args))).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:andre._eval_rewrite_as_zeta
fn andre_as_zeta(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    if yes(&args[0], Predicate::integer) && yes(&args[0], Predicate::negative) {
        return Ok(None); // (a pole of gamma(s + 1) times a zero; nan in SymPy)
    }
    let s: X = X::of(&args[0]);
    let s1: X = s.clone() + 1;
    let zetas: X = call2(F::Zeta, s1.clone(), q(1, 4)) - call(F::Cos, pi() * s) * call2(F::Zeta, s1.clone(), q(3, 4));
    (n(2) * call(F::Gamma, s1.clone()) / pwx(n(2) * pi(), s1) * zetas).done()
}

// PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:andre._eval_rewrite_as_polylog
fn andre_as_polylog(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let s: X = X::of(&args[0]);
    let s1: X = s.clone() + 1;
    (pwx(-i(), s1.clone()) * call2(F::PolyLog, -s.clone(), i()) + pwx(i(), s1) * call2(F::PolyLog, -s, -i())).done()
}

/// The rule of the head `f` for `target` (`_number_rules`).
pub fn rule_for(f: Function, target: &str) -> Option<Rule> {
    let rule: Rule = match (f, target) {
        (F::Factorial, "Product") => factorial_as_product,
        (F::Subfactorial, "uppergamma") => subfactorial_as_uppergamma,
        (F::Fibonacci, "GoldenRatio") => fibonacci_as_golden_ratio,
        (F::Tribonacci, "TribonacciConstant") => tribonacci_as_constant,
        (F::Bernoulli, "zeta") => bernoulli_as_zeta,
        (F::Bell, "Sum") => bell_as_sum,
        (F::Harmonic, "polygamma") => harmonic_as_polygamma,
        (F::Harmonic, "digamma" | "trigamma") => harmonic_via_polygamma,
        (F::Harmonic, "Sum") => harmonic_as_sum,
        (F::Harmonic, "zeta") => harmonic_as_zeta,
        (F::Euler, "Sum") => euler_as_sum,
        (F::Euler, "genocchi") => euler_as_genocchi,
        (F::Catalan, "hyper") => catalan_as_hyper,
        (F::Catalan, "Product") => catalan_as_product,
        (F::Genocchi, "bernoulli") => genocchi_as_bernoulli,
        (F::Genocchi, "dirichlet_eta") => genocchi_as_eta,
        (F::Andre, "zeta") => andre_as_zeta,
        (F::Andre, "polylog") => andre_as_polylog,
        _ => return None,
    };
    Some(rule)
}
