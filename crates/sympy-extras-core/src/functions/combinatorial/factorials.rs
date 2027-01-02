//! Port of `sympy_extras/functions/combinatorial/factorials.py`: the
//! factorial, the binomial coefficient, the rising and falling factorials,
//! the subfactorial and the double factorial as function heads, with their
//! evaluation, facts and values (by the gamma function of
//! [`crate::functions::special::gamma_numeric`]).

use crate::core::add::{add, sub};
use crate::core::assumptions::{facts_of, FactList, Facts, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::Complex;
use crate::core::expr::{is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::function::expand;
use crate::core::mul::mul;
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::error::{not_ported, value_error, PolyResult};
use crate::functions::special::gamma_numeric::gamma;
use crate::numbers::{denom, numer, Int};

/// The largest integer whose factorial is computed exactly when the
/// function is built: beyond it `factorial(n)` stays, with its numerical
/// value (`binomial(10**20 + 1/2, 7/2)` raised OverflowError through
/// `gamma(10**20 - 2)`, sympy/sympy#32168 EC23).
pub const EXACT_FACTORIAL_LIMIT: i64 = 100_000;

/// The largest number of factors of `rf(x, k)`, `ff(x, k)` and of the
/// numerator of `binomial(n, k)` multiplied out when the function is built:
/// beyond it the function stays (`expand_func(gamma(10**20 + 1/2))`, which is
/// `gamma(1/2)*rf(1/2, 10**20)`, multiplied `10**20` factors,
/// sympy/sympy#32168 EC23).
pub const EXACT_PRODUCT_LIMIT: i64 = 10_000;

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn int(n: i64) -> Basic {
    Basic::integer(Int::from(n))
}

/// `e` as an integer when it is an `Integer` (`_int`).
fn as_int(e: &Basic) -> Option<Int> {
    let v = e.as_rational()?;
    if denom(v) == Int::ONE {
        Some(numer(v))
    } else {
        None
    }
}

fn small(n: &Int) -> Option<i64> {
    i64::try_from(n).ok()
}

fn huge() -> crate::error::PolyError {
    not_ported("a factorial of a huge integer")
}

/// `Factorial.eval`: an integer up to [`EXACT_FACTORIAL_LIMIT`] is evaluated
/// exactly, a larger one stays (sympy/sympy#32168 EC23;
/// docs/conventions.md).
fn factorial_eval(n: &Basic) -> PolyResult<Basic> {
    if is_true(n, Predicate::zero) {
        return Ok(Basic::one());
    }
    if matches!(n.head(), Head::Infinity) {
        return Ok(Basic::oo());
    }
    if let Some(v) = as_int(n) {
        if v < Int::ZERO {
            return Ok(Basic::zoo());
        }
        if let Some(v) = small(&v).filter(|v| *v <= EXACT_FACTORIAL_LIMIT) {
            return Ok(Basic::integer(super::exact::factorial(v.unsigned_abs())?));
        }
    }
    Ok(node(Function::Factorial, vec![n.clone()]))
}

/// `binomial._eval` for a number `n` and an integer `k` (`_numerical`):
/// exact up to [`EXACT_PRODUCT_LIMIT`] factors, `None` beyond
/// (sympy/sympy#32168 EC23; docs/conventions.md).
fn binomial_numerical(n: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
    let Some(kk) = as_int(k) else { return Ok(None) };
    let within = |v: &Int| -> Option<i64> { small(v).filter(|v| *v <= EXACT_PRODUCT_LIMIT) };
    if let Some(nn) = as_int(n) {
        if nn >= Int::ZERO {
            if kk > nn {
                return Ok(Some(Basic::zero()));
            }
            // (the shorter one of the two products)
            let Some(shorter) = within(&kk.clone().min(&nn - &kk)) else {
                return Ok(None);
            };
            return Ok(Some(Basic::integer(super::exact::comb(&nn, shorter.unsigned_abs())?)));
        }
    }
    let Some(kk) = within(&kk) else { return Ok(None) };
    let result: Basic = product(&sub(n, k)?, 1..kk + 1, 1)?;
    Ok(Some(mul(&[
        result,
        pow(
            &Basic::integer(super::exact::factorial(kk.unsigned_abs())?),
            &Basic::negative_one(),
        )?,
    ])?))
}

/// `Binomial.eval`.
fn binomial_eval(n: &Basic, k: &Basic) -> PolyResult<Basic> {
    let d: Basic = sub(n, k)?;
    let n_nonnegative: Option<bool> = is(n, Predicate::nonnegative);
    let n_integer: Option<bool> = is(n, Predicate::integer);
    let side: bool = n_nonnegative == Some(true) || n_integer == Some(false);
    if is_true(k, Predicate::zero) || (side && is_true(&d, Predicate::zero)) {
        return Ok(Basic::one());
    }
    if is_true(&sub(k, &Basic::one())?, Predicate::zero) || (side && is_true(&sub(&d, &Basic::one())?, Predicate::zero))
    {
        return Ok(n.clone());
    }
    if is_true(k, Predicate::integer) {
        if is_true(k, Predicate::negative)
            || (n_nonnegative == Some(true) && n_integer == Some(true) && is_true(&d, Predicate::negative))
        {
            return Ok(Basic::zero());
        }
        if crate::core::assumptions::is_number(n) {
            return Ok(match binomial_numerical(n, k)? {
                None => node(Function::Binomial, vec![n.clone(), k.clone()]),
                Some(r) if r == Basic::zero() => r,
                Some(r) => expand(&r, true, true, true)?,
            });
        }
        return Ok(node(Function::Binomial, vec![n.clone(), k.clone()]));
    }
    if n_nonnegative == Some(false) && n_integer == Some(true) && is(k, Predicate::integer) == Some(false) {
        // (only for a k which is no integer: binomial(-4, k) is (-1)**k*binomial(k + 3, 3), finite, at every
        // integer k >= 0; SymPy 1.14 gives zoo for a symbol k)
        return Ok(Basic::zoo());
    }
    if crate::core::assumptions::is_number(k) {
        use crate::functions::special::gamma_functions::gamma;
        let denominator: Basic = mul(&[
            gamma(&add(&[k.clone(), Basic::one()])?)?,
            gamma(&add(&[d.clone(), Basic::one()])?)?,
        ])?;
        return mul(&[
            gamma(&add(&[n.clone(), Basic::one()])?)?,
            pow(&denominator, &Basic::negative_one())?,
        ]);
    }
    Ok(node(Function::Binomial, vec![n.clone(), k.clone()]))
}

/// `first*(first + step)*...*(first + (count - 1)*step)` by binary splitting
/// (`_integer_product`).
fn integer_product(first: &Int, step: &Int, count: i64) -> Int {
    if count <= 8 {
        return (0..count).fold(Int::ONE, |p, i| p * (first + Int::from(i) * step));
    }
    crate::timeout::check_infallible();
    let half: i64 = count / 2;
    let middle: Int = first + Int::from(half) * step;
    integer_product(first, step, half) * integer_product(&middle, step, count - half)
}

/// `(x + sign*i)` multiplied over the offsets (`_product`; a rational `x` by
/// binary splitting).
fn product(x: &Basic, offsets: std::ops::Range<i64>, sign: i64) -> PolyResult<Basic> {
    let count: i64 = offsets.end - offsets.start;
    if let Some(v) = x.as_rational().filter(|_| count > 8) {
        let (p, q) = (numer(v), denom(v));
        let top: Int = integer_product(
            &(p + Int::from(sign * offsets.start) * &q),
            &(Int::from(sign) * &q),
            count,
        );
        return Ok(crate::functions::asymptotic_rules::number(
            &crate::numbers::rat_from_parts(top, q.pow(count as usize)),
        ));
    }
    let mut result: Basic = Basic::one();
    for i in offsets {
        result = mul(&[result, add(&[x.clone(), int(sign * i)])?])?;
    }
    Ok(result)
}

/// `RisingFactorial.eval` and `FallingFactorial.eval` for an integer `k`
/// (`_factorial_power`).
fn factorial_power(x: &Basic, k: &Basic, rising: bool) -> PolyResult<Option<Basic>> {
    let Some(kk) = as_int(k) else { return Ok(None) };
    if kk == Int::ZERO {
        return Ok(Some(Basic::one()));
    }
    let odd: bool = &kk % Int::from(2) != Int::ZERO;
    let positive: bool = kk > Int::ZERO;
    let infinite: bool = matches!(x.head(), Head::Infinity | Head::NegativeInfinity);
    let bounded: Option<i64> = small(&kk).filter(|v| (-EXACT_PRODUCT_LIMIT..=EXACT_PRODUCT_LIMIT).contains(v));
    if bounded.is_none() && !infinite {
        return Ok(None);
    }
    if positive {
        if matches!(x.head(), Head::Infinity) {
            return Ok(Some(Basic::oo()));
        }
        if matches!(x.head(), Head::NegativeInfinity) {
            return Ok(Some(if odd { Basic::negative_oo() } else { Basic::oo() }));
        }
        let Some(kk) = bounded else { return Ok(None) };
        return Ok(Some(product(x, 0..kk, if rising { 1 } else { -1 })?));
    }
    if infinite {
        // the reciprocal of a polynomial of degree -k (SymPy returns oo)
        return Ok(Some(Basic::zero()));
    }
    let Some(kk) = bounded else { return Ok(None) };
    Ok(Some(pow(
        &product(x, 1..(-kk + 1), if rising { -1 } else { 1 })?,
        &Basic::negative_one(),
    )?))
}

/// `RisingFactorial.eval`: of an integer `k` the product up to
/// [`EXACT_PRODUCT_LIMIT`] factors (EC23); of a `k` which is no integer
/// `gamma(x + k)/gamma(x)`, 0 at an integer `x <= 0` and `zoo` where only `x +
/// k` is an integer `<= 0` (sympy/sympy#32168 EC16; SymPy keeps the node;
/// docs/conventions.md).
fn rising_eval(x: &Basic, k: &Basic) -> PolyResult<Basic> {
    if matches!(x.head(), Head::NaN) || matches!(k.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if *x == Basic::one() {
        return factorial(k);
    }
    if let Some(v) = factorial_power(x, k, true)? {
        return Ok(v);
    }
    if crate::core::expr::is_false(k, Predicate::integer) {
        // gamma(x + k)/gamma(x) for a k which is no integer: zero at a pole of gamma(x) (x + k is then no integer),
        // zoo at a pole of gamma(x + k) (not SymPy's, which leaves rf(1/3, -7/3) and returns the rounding noise of
        // mpmath around the pole, sympy/sympy#32168 EC16)
        let finite: bool = is_true(k, Predicate::finite);
        if is_true(x, Predicate::integer)
            && (is_true(x, Predicate::negative) || (is_true(x, Predicate::zero) && finite))
        {
            return Ok(Basic::zero());
        }
        if finite && crate::core::expr::is_false(x, Predicate::integer) {
            let shifted: Basic = add(&[x.clone(), k.clone()])?;
            if is_true(&shifted, Predicate::integer) && is_true(&shifted, Predicate::nonpositive) {
                return Ok(Basic::zoo());
            }
        }
    }
    Ok(node(Function::RisingFactorial, vec![x.clone(), k.clone()]))
}

/// `FallingFactorial.eval`: of an integer `k` the product up to
/// [`EXACT_PRODUCT_LIMIT`] factors (EC23); of a finite `k` which is no integer
/// `gamma(x + 1)/gamma(x - k + 1)`, `zoo` at an integer `x <= -1` and 0 where
/// only `x - k + 1` is an integer `<= 0` (sympy/sympy#32168 EC16; SymPy keeps
/// the node; docs/conventions.md).
fn falling_eval(x: &Basic, k: &Basic) -> PolyResult<Basic> {
    if matches!(x.head(), Head::NaN) || matches!(k.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if is_true(k, Predicate::integer) && x == k {
        return factorial(x);
    }
    if let Some(v) = factorial_power(x, k, false)? {
        return Ok(v);
    }
    // gamma(x + 1)/gamma(x - k + 1) for a k which is no integer: zoo at a pole of gamma(x + 1), zero at a pole of
    // gamma(x - k + 1) (ff(1/3, 7/3) was 1.4e-22, sympy/sympy#32168 EC16)
    if crate::core::expr::is_false(k, Predicate::integer) && is_true(k, Predicate::finite) {
        let one: Basic = Basic::one();
        if is_true(x, Predicate::integer) && is_true(&add(&[x.clone(), one.clone()])?, Predicate::nonpositive) {
            return Ok(Basic::zoo());
        }
        if crate::core::expr::is_false(x, Predicate::integer) {
            let shifted: Basic = add(&[sub(x, k)?, one])?;
            if is_true(&shifted, Predicate::integer) && is_true(&shifted, Predicate::nonpositive) {
                return Ok(Basic::zero());
            }
        }
    }
    Ok(node(Function::FallingFactorial, vec![x.clone(), k.clone()]))
}

fn subfactorial_eval(n: &Basic) -> PolyResult<Basic> {
    if let Some(v) = as_int(n) {
        if v >= Int::ZERO {
            let v: u64 = u64::try_from(&v).map_err(|_| huge())?;
            super::exact::check_result(
                super::exact::log2_factorial(v as f64),
                "a subfactorial of a huge integer",
            )?;
            if v == 0 {
                return Ok(Basic::one());
            }
            let (mut previous, mut current) = (Int::ONE, Int::ZERO);
            for i in 2..=v {
                if i % 1024 == 0 {
                    crate::timeout::check()?;
                }
                let next: Int = Int::from(i - 1) * (&current + &previous);
                previous = current;
                current = next;
            }
            return Ok(Basic::integer(current));
        }
    }
    if matches!(n.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if matches!(n.head(), Head::Infinity) {
        return Ok(Basic::oo());
    }
    Ok(node(Function::Subfactorial, vec![n.clone()]))
}

fn div(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    mul(&[a.clone(), pow(b, &Basic::negative_one())?])
}

fn factorial2_eval(n: &Basic) -> PolyResult<Basic> {
    if !n.is_number_node() {
        return Ok(node(Function::Factorial2, vec![n.clone()]));
    }
    let message = || value_error("argument must be nonnegative integer or negative odd integer".to_string());
    let Some(v) = as_int(n) else { return Err(message()) };
    let odd: bool = &v % Int::from(2) != Int::ZERO;
    if v >= Int::ZERO {
        if !odd {
            let k: Basic = Basic::integer(&v / Int::from(2));
            return mul(&[pow(&int(2), &k)?, factorial(&k)?]);
        }
        return div(&factorial(n)?, &factorial2(&sub(n, &Basic::one())?)?);
    }
    if odd {
        let sign: Basic = pow(&Basic::negative_one(), &div(&sub(&Basic::one(), n)?, &int(2))?)?;
        return div(
            &mul(&[n.clone(), sign])?,
            &factorial2(&mul(&[Basic::negative_one(), n.clone()])?)?,
        );
    }
    Err(message())
}

/// The evaluating function of the heads of the module.
pub fn combinatorial(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(combinatorial_rules(f, args)?)
}

/// The rules of [`combinatorial`] (`eval`).
fn combinatorial_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    match f {
        Function::Factorial => factorial_eval(&args[0]),
        Function::Binomial => binomial_eval(&args[0], &args[1]),
        Function::RisingFactorial => rising_eval(&args[0], &args[1]),
        Function::FallingFactorial => falling_eval(&args[0], &args[1]),
        Function::Subfactorial => subfactorial_eval(&args[0]),
        _ => factorial2_eval(&args[0]),
    }
}

/// Whether `f` is a head of the module.
pub fn is_combinatorial(f: Function) -> bool {
    matches!(
        f,
        Function::Factorial
            | Function::Binomial
            | Function::RisingFactorial
            | Function::FallingFactorial
            | Function::Subfactorial
            | Function::Factorial2
    )
}

pub fn factorial(n: &Basic) -> PolyResult<Basic> {
    combinatorial(Function::Factorial, std::slice::from_ref(n))
}

pub fn binomial(n: &Basic, k: &Basic) -> PolyResult<Basic> {
    combinatorial(Function::Binomial, &[n.clone(), k.clone()])
}

pub fn rf(x: &Basic, k: &Basic) -> PolyResult<Basic> {
    combinatorial(Function::RisingFactorial, &[x.clone(), k.clone()])
}

pub fn ff(x: &Basic, k: &Basic) -> PolyResult<Basic> {
    combinatorial(Function::FallingFactorial, &[x.clone(), k.clone()])
}

pub fn subfactorial(n: &Basic) -> PolyResult<Basic> {
    combinatorial(Function::Subfactorial, std::slice::from_ref(n))
}

pub fn factorial2(n: &Basic) -> PolyResult<Basic> {
    combinatorial(Function::Factorial2, std::slice::from_ref(n))
}

/// The derivative in the argument `argindex` (from 1, `fdiff`): by
/// `polygamma` for the factorial and the binomial, the generic
/// `Derivative(f(x), x)` of `DefinedFunction.fdiff` for the others.
pub fn combinatorial_derivative(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::{gamma, polygamma};
    let args: &[Basic] = e.args();
    let one: Basic = Basic::one();
    match f {
        Function::Factorial => {
            let n: Basic = add(&[args[0].clone(), one])?;
            mul(&[gamma(&n)?, polygamma(&Basic::zero(), &n)?])
        }
        Function::Binomial => {
            let (n, k) = (&args[0], &args[1]);
            let psi = |x: Basic| polygamma(&Basic::zero(), &x);
            let n_k1: Basic = add(&[sub(n, k)?, one.clone()])?;
            let difference: Basic = if argindex == 1 {
                sub(&psi(add(&[n.clone(), one.clone()])?)?, &psi(n_k1)?)?
            } else {
                sub(&psi(n_k1)?, &psi(add(&[k.clone(), one.clone()])?)?)?
            };
            mul(&[binomial(n, k)?, difference])
        }
        _ => {
            let a: &Basic = &args[argindex - 1];
            let elsewhere: bool = args
                .iter()
                .enumerate()
                .any(|(i, v)| i != argindex - 1 && v.free_symbols().contains(a));
            if a.is_symbol() && !elsewhere {
                return Ok(crate::core::function::derivative_node(e, &[(a.clone(), 1)]));
            }
            Ok(crate::core::function::subs_fdiff(e, argindex))
        }
    }
}

fn known(a: &Facts, p: Predicate) -> Option<bool> {
    a.get(&p).copied()
}

/// The facts (`_eval_facts`).
pub fn combinatorial_facts(f: Function, args: &[Basic]) -> FactList {
    use Predicate as P;
    let mut facts: FactList = FactList::new();
    facts.set(P::commutative, true);
    let a: &Facts = facts_of(&args[0]);
    let yes = |p: P| known(a, p) == Some(true);
    match f {
        Function::Factorial => {
            if yes(P::integer) && yes(P::nonnegative) {
                facts.set(P::integer, true);
                facts.set(P::positive, true);
                if let Some(v) = sub(&args[0], &int(2)).ok().and_then(|d| is(&d, P::nonnegative)) {
                    facts.set(P::even, v);
                }
                if let Some(v) = sub(&args[0], &int(3)).ok().and_then(|d| is(&d, P::nonnegative)) {
                    facts.set(P::composite, v);
                }
            }
            if yes(P::nonnegative) || yes(P::noninteger) {
                facts.set(P::real, true);
            }
        }
        Function::Binomial => {
            let k: &Facts = facts_of(&args[1]);
            if yes(P::integer) && known(k, P::integer) == Some(true) {
                facts.set(P::integer, true);
                if yes(P::nonnegative) || known(k, P::negative) == Some(true) || known(k, P::even) == Some(true) {
                    facts.set(P::nonnegative, true);
                } else if known(k, P::even) == Some(false) && known(k, P::nonnegative) == Some(true) && yes(P::negative)
                {
                    // not SymPy's rule (an odd k, whatever n): binomial(1, 3) = 0 and binomial(n, -1) = 0;
                    // a negative n and an odd positive k give (-1)**k*binomial(k - n - 1, k) < 0
                    facts.set(P::nonnegative, false);
                }
            }
            // (not SymPy's integer False for a noninteger k: binomial(k, k) is 1, binomial(-49/2, 59/2) is 0, which
            // is_zero False denied)
        }
        Function::RisingFactorial | Function::FallingFactorial => {
            let k: &Facts = facts_of(&args[1]);
            let values: [Option<bool>; 3] = [known(a, P::integer), known(k, P::integer), known(k, P::nonnegative)];
            if values.iter().all(|v| *v == Some(true)) {
                facts.set(P::integer, true);
            }
            // (not SymPy's False when one of them fails: rf(x, 0) is 1 for any x, rf(-26, -19/3) is 0, x*(x + 1) is 1
            // at the noninteger (sqrt(5) - 1)/2; integer False made is_zero False too)
        }
        Function::Subfactorial => {
            if yes(P::odd) && yes(P::nonnegative) {
                facts.set(P::even, true);
            }
            if yes(P::integer) && yes(P::nonnegative) {
                facts.set(P::integer, true);
                facts.set(P::nonnegative, true);
            }
            if yes(P::even) && yes(P::nonnegative) {
                facts.set(P::odd, true);
            }
        }
        _ => factorial2_facts(&args[0], &mut facts),
    }
    facts
}

fn factorial2_facts(n: &Basic, facts: &mut FactList) {
    use Predicate as P;
    let t = |e: &Basic, p: P| is_true(e, p);
    if t(n, P::integer) {
        if t(n, P::odd) {
            facts.set(P::even, false);
        } else if t(n, P::even) {
            if t(n, P::positive) {
                facts.set(P::even, true);
            } else if t(n, P::zero) {
                facts.set(P::even, false);
            }
        }
        if add(&[n.clone(), Basic::one()]).is_ok_and(|e| t(&e, P::nonnegative)) {
            facts.set(P::integer, true);
            facts.set(P::positive, true);
        } else if t(n, P::odd) {
            if let Some(v) = add(&[n.clone(), int(3)]).ok().and_then(|e| is(&e, P::nonnegative)) {
                facts.set(P::integer, v);
            }
            if let Some(v) = add(&[n.clone(), Basic::one()])
                .and_then(|e| div(&e, &int(2)))
                .ok()
                .and_then(|e| is(&e, P::even))
            {
                facts.set(P::positive, v);
            }
        }
    }
    if t(n, P::odd) {
        if let Some(v) = add(&[n.clone(), int(3)]).ok().and_then(|e| is(&e, P::nonnegative)) {
            facts.set(P::odd, v);
        }
    } else if t(n, P::even) {
        if t(n, P::positive) {
            facts.set(P::odd, false);
        } else if t(n, P::zero) {
            facts.set(P::odd, true);
        }
    }
}

fn c_add(a: &Complex, n: i64, prec: usize) -> Complex {
    a + &crate::core::evalf::complex_real(crate::core::evalf::real_int(&Int::from(n), prec + 40), prec + 40)
}

/// The value (`numeric`), by the gamma function; `None` at its poles and
/// for the subfactorial (`gammainc`).
pub fn combinatorial_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    match f {
        Function::Factorial => gamma(&c_add(&values[0], 1, prec), prec),
        Function::Binomial => {
            let (n, k) = (&values[0], &values[1]);
            let (kr, ki) = crate::core::evalf::parts(k);
            let zero: crate::core::evalf::Real = crate::core::evalf::Real::ZERO;
            if ki == zero && kr < zero && kr.clone() == kr.floor() {
                // the convention of the evaluation (binomial(-1, -1) is 0)
                return Some(crate::core::evalf::complex_real(
                    crate::core::evalf::real_int(&Int::ZERO, prec),
                    prec,
                ));
            }
            gamma_product(
                &[c_add(n, 1, prec)],
                &[c_add(k, 1, prec), c_add(&(n - k), 1, prec)],
                prec,
            )
        }
        Function::RisingFactorial => {
            let (x, k) = (&values[0], &values[1]);
            gamma_product(&[x + k], std::slice::from_ref(x), prec)
        }
        Function::FallingFactorial => {
            let (x, k) = (&values[0], &values[1]);
            gamma_product(&[c_add(x, 1, prec)], &[c_add(&(x - k), 1, prec)], prec)
        }
        Function::Subfactorial => {
            // mpmath's gammainc(n + 1, -1)/e: gamma(a)/e - (-1)**a*sum_k (-1)**k/(a)_(k+1)
            use crate::core::evalf::{complex, complex_real, real_int};
            let wp: usize = prec + 40;
            let one: Complex = complex_real(real_int(&Int::ONE, wp), wp);
            let a: Complex = &values[0] + &one;
            let (ar, ai) = crate::core::evalf::parts(&a);
            if ai == crate::core::evalf::Real::ZERO && ar <= crate::core::evalf::Real::ZERO && ar.clone() == ar.floor()
            {
                return Some(subfactorial_at_pole(&ar, prec));
            }
            let g: Complex = gamma(&a, wp)?;
            let e: Complex = one.exp();
            let mut term: Complex = &one / &a;
            let mut total: Complex = term.clone();
            let mut k: i64 = 1;
            loop {
                let ak: Complex = &a + &complex_real(real_int(&Int::from(k), wp), wp);
                term = &(-&term) / &ak;
                total = &total + &term;
                let (tr, ti) = crate::core::evalf::parts(&term);
                let size: f64 = tr.to_f64().value().abs().max(ti.to_f64().value().abs());
                if size == 0.0 || size.log2() < -((wp + 10) as f64) || k > 100_000 {
                    break;
                }
                k += 1;
            }
            let pi: crate::core::evalf::Real = crate::core::evalf::Real::pi(wp);
            let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
            let sign: Complex = (&(&i * &complex_real(pi, wp)) * &a).exp();
            let value: Complex = &(&g / &e) - &(&sign * &total);
            let (re, im) = crate::core::evalf::parts(&value);
            Some(complex(
                re.with_precision(prec).value(),
                im.with_precision(prec).value(),
            ))
        }
        Function::Factorial2 => {
            // mpmath's fac2: 2**(x/2)*(pi/2)**((cos(pi*x) - 1)/4)*gamma(x/2 + 1)
            use crate::core::evalf::{complex, complex_real, real_int, real_rat};
            let wp: usize = prec + 40;
            let x: &Complex = &values[0];
            let half: Complex = complex_real(real_rat(&crate::numbers::rat(1, 2), wp), wp);
            let quarter: Complex = complex_real(real_rat(&crate::numbers::rat(1, 4), wp), wp);
            let one: Complex = complex_real(real_int(&Int::ONE, wp), wp);
            let two: Complex = complex_real(real_int(&Int::from(2u8), wp), wp);
            let pi: Complex = complex_real(crate::core::evalf::Real::pi(wp), wp);
            let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
            let pix: Complex = &pi * x;
            let cos: Complex = &(&(&i * &pix).exp() + &(-(&i * &pix)).exp()) * &half;
            let exponent: Complex = &(&cos - &one) * &quarter;
            let g: Complex = gamma(&(&(x * &half) + &one), wp)?;
            let a: Complex = (&(x * &half) * &two.ln()).exp();
            let b: Complex = (&exponent * &(&pi * &half).ln()).exp();
            let value: Complex = &(&a * &b) * &g;
            let (re, im) = crate::core::evalf::parts(&value);
            let (_, xi) = crate::core::evalf::parts(x);
            let im = if xi == crate::core::evalf::Real::ZERO {
                real_int(&Int::ZERO, prec)
            } else {
                im
            };
            Some(complex(
                re.with_precision(prec).value(),
                im.with_precision(prec).value(),
            ))
        }
        _ => None,
    }
}

/// `gammainc(-N, -1)/e` for an integer `N >= 0` (a pole of `gamma`):
/// `(-1)**N/N! * (E1(-1) - e*sum_{k < N} (-1)**k*k!/(-1)**(k + 1))/e`,
/// with `E1(-1) = -Ei(1) - I*pi` and `Ei(1) = EulerGamma + sum 1/(k*k!)`.
fn subfactorial_at_pole(a: &crate::core::evalf::Real, prec: usize) -> Complex {
    use crate::core::evalf::{complex, complex_real, euler_gamma, real_int, Real};
    let wp: usize = prec + 40;
    let n: u64 = (-a.clone()).to_int().value().try_into().unwrap_or(0);
    // Ei(1)
    let mut ei: Real = euler_gamma(wp);
    let mut factorial: Real = real_int(&Int::ONE, wp);
    let mut k: u64 = 1;
    loop {
        factorial *= real_int(&Int::from(k), wp);
        let term: Real = real_int(&Int::ONE, wp) / (real_int(&Int::from(k), wp) * factorial.clone());
        ei += term.clone();
        if term.to_f64().value().log2() < -((wp + 10) as f64) {
            break;
        }
        k += 1;
    }
    let e1: Complex = complex(-ei, -Real::pi(wp));
    // e*sum_{k < N} (-1)**k*k!/(-1)**(k + 1) = -e*sum k!
    let mut total: Real = real_int(&Int::ZERO, wp);
    let mut kf: Real = real_int(&Int::ONE, wp);
    for k in 0..n {
        if k > 0 {
            kf *= real_int(&Int::from(k), wp);
        }
        total += kf.clone();
    }
    let e: Real = real_int(&Int::ONE, wp).exp();
    let inner: Complex = &e1 + &complex_real(e.clone() * total, wp);
    let mut nf: Real = real_int(&Int::ONE, wp);
    for k in 2..=n {
        nf *= real_int(&Int::from(k), wp);
    }
    let sign: Real = if n % 2 == 1 {
        -real_int(&Int::ONE, wp)
    } else {
        real_int(&Int::ONE, wp)
    };
    let value: Complex = &inner * &complex_real(sign / (nf * e), wp);
    let (re, im) = crate::core::evalf::parts(&value);
    complex(re.with_precision(prec).value(), im.with_precision(prec).value())
}

fn is_gamma_pole(z: &Complex) -> bool {
    let (re, im) = crate::core::evalf::parts(z);
    im == crate::core::evalf::Real::ZERO && re <= crate::core::evalf::Real::ZERO && re.clone() == re.floor()
}

/// `prod gamma(a) / prod gamma(b)` of arguments with up to `bits` bits before
/// the point, none of them a pole, by the logarithms: the gamma functions
/// alone are beyond the exponents of dashu's floats (`binomial(1/2, 10**20)`
/// had no value).
fn gamma_product_by_logarithms(a: &[Complex], b: &[Complex], bits: f64, prec: usize) -> Option<Complex> {
    use crate::core::evalf::{complex, complex_real, parts, real_int, real_rat, Real};
    use crate::functions::special::gamma_numeric::{loggamma, LARGEST_EXPONENT};
    if bits > 4096.0 {
        return None;
    }
    // (the logarithms have about `bits + log2(bits)` bits before the point, which may cancel)
    let wp: usize = prec + 60 + 2 * bits as usize;
    let one: Complex = complex_real(real_int(&Int::ONE, wp), wp);
    let half: Real = real_rat(&crate::numbers::rat(1, 2), wp);
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let pi: Complex = complex_real(Real::pi(wp), wp);
    let real: bool = a.iter().chain(b).all(|z| parts(z).1 == Real::ZERO);
    let mut exponent: Complex = complex_real(real_int(&Int::ZERO, wp), wp);
    let mut factor: Complex = one.clone();
    for (z, above) in a.iter().map(|z| (z, true)).chain(b.iter().map(|z| (z, false))) {
        let (re, im) = parts(z);
        let z: Complex = complex(
            re.clone().with_precision(wp).value(),
            im.clone().with_precision(wp).value(),
        );
        if re >= half {
            let value: Complex = loggamma(&z, wp)?;
            exponent = if above { &exponent + &value } else { &exponent - &value };
            continue;
        }
        // gamma(z) = pi/(sin(pi*z)*gamma(1 - z)), the sine of z without its integer part
        if im.to_f64().value().abs() > LARGEST_EXPONENT {
            return None;
        }
        let whole: Real = re.floor();
        let odd: bool = &whole.to_int().value() % Int::from(2u8) != Int::ZERO;
        let rest: Complex = &(&z - &complex_real(whole.with_precision(wp).value(), wp)) * &pi;
        let turned: Complex = &i * &rest;
        let sine: Complex = &(&turned.exp() - &(-&turned).exp()) / &(&i + &i);
        let sine: Complex = if odd { -sine } else { sine };
        let (x, y) = parts(&sine);
        if x == Real::ZERO && y == Real::ZERO {
            return None;
        }
        let value: Complex = loggamma(&(&one - &z), wp)?;
        if above {
            exponent = &exponent - &value;
            factor = &(&factor * &pi) / &sine;
        } else {
            exponent = &exponent + &value;
            factor = &(&factor * &sine) / &pi;
        }
    }
    if parts(&exponent).0.to_f64().value().abs() > LARGEST_EXPONENT {
        return None;
    }
    let (x, y) = parts(&(&exponent.exp() * &factor));
    let y: Real = if real { real_int(&Int::ZERO, prec) } else { y };
    Some(complex(
        x.with_precision(prec + 20).value(),
        y.with_precision(prec + 20).value(),
    ))
}

/// `prod gamma(a) / prod gamma(b)` as mpmath's `gammaprod`: zero when the
/// denominator has more poles, infinite (`None`) when the numerator has.
pub(crate) fn gamma_product(a: &[Complex], b: &[Complex], prec: usize) -> Option<Complex> {
    let pa: usize = a.iter().filter(|z| is_gamma_pole(z)).count();
    let pb: usize = b.iter().filter(|z| is_gamma_pole(z)).count();
    if pb > pa {
        use crate::core::evalf::{complex, real_int};
        return Some(complex(real_int(&Int::ZERO, prec), real_int(&Int::ZERO, prec)));
    }
    if pa > pb {
        return None;
    }
    // as many poles above as below: mpmath's limit with one epsilon,
    // gamma(-m + eps) ~ (-1)**m/(m!*eps)
    let mut pole_ratio: crate::numbers::Rat = crate::numbers::Rat::ONE;
    let residue = |z: &Complex| -> crate::numbers::Rat {
        let m: u64 = (-crate::core::evalf::parts(z).0)
            .to_int()
            .value()
            .try_into()
            .unwrap_or(0);
        let mut f: Int = Int::ONE;
        for i in 2..=m {
            f *= Int::from(i);
        }
        let sign: crate::numbers::Rat = if m % 2 == 1 {
            -crate::numbers::Rat::ONE
        } else {
            crate::numbers::Rat::ONE
        };
        sign / crate::numbers::Rat::from(f)
    };
    for z in a.iter().filter(|z| is_gamma_pole(z)) {
        pole_ratio *= residue(z);
    }
    for z in b.iter().filter(|z| is_gamma_pole(z)) {
        pole_ratio /= residue(z);
    }
    let a: Vec<Complex> = a.iter().filter(|z| !is_gamma_pole(z)).cloned().collect();
    let b: Vec<Complex> = b.iter().filter(|z| !is_gamma_pole(z)).cloned().collect();
    let (a, b) = (&a[..], &b[..]);
    let bits: f64 = a
        .iter()
        .chain(b)
        .map(crate::functions::special::hyper::log2_size)
        .fold(0.0, f64::max);
    if bits > 16.0 {
        let ratio: Complex =
            crate::core::evalf::complex_real(crate::core::evalf::real_rat(&pole_ratio, prec + 40), prec + 40);
        return Some(&gamma_product_by_logarithms(a, b, bits, prec)? * &ratio);
    }
    let mut top: Complex =
        crate::core::evalf::complex_real(crate::core::evalf::real_int(&Int::ONE, prec + 40), prec + 40);
    for z in a {
        top = &top * &gamma(z, prec + 20)?;
    }
    let mut bottom: Complex =
        crate::core::evalf::complex_real(crate::core::evalf::real_int(&Int::ONE, prec + 40), prec + 40);
    for z in b {
        bottom = &bottom * &gamma(z, prec + 20)?;
    }
    let ratio: Complex =
        crate::core::evalf::complex_real(crate::core::evalf::real_rat(&pole_ratio, prec + 40), prec + 40);
    Some(&(&top / &bottom) * &ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::evalf::{numeric_value, parts};
    use crate::numbers::rat;

    /// Coefficients with huge arguments, whose gamma functions are beyond the
    /// exponents of the floats (sympy/sympy#32168 EC23).
    #[test]
    fn binomials_of_huge_arguments() {
        let huge: Basic = Basic::integer(Int::from(100_000_000_000_000_000_000u128));
        let half: Basic = Basic::from_rational(rat(1, 2));
        let node: Basic = Basic::new(Head::Function(Function::Binomial), vec![half, huge]);
        let found: f64 = parts(&numeric_value(&node, 80).unwrap()).0.to_f64().value();
        assert!((found / -2.820_947_917_738_781_4e-31 - 1.0).abs() < 1e-14, "{found}");
    }
}
