//! Port of the combinatorial numbers of
//! `sympy_extras/functions/combinatorial/numbers.py`: `catalan`,
//! `fibonacci` (and the Fibonacci polynomials), `lucas`, `harmonic`,
//! `bernoulli`, `euler`, `bell`, `genocchi` (numbers and polynomials) and
//! `partition`: evaluation, derivatives, facts and values (`catalan` by the
//! gamma function, `fibonacci` and `lucas` by Binet's formula, `harmonic`
//! by digamma and zeta; Touchard's polynomials of any order). The
//! number-theoretic functions are in [`super::numbertheory`].

use crate::core::add::{add, sub};
use crate::core::assumptions::{facts_of, FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, parts, real_int, Complex, Real};
use crate::core::expr::{is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::error::{not_ported, value_error, PolyError, PolyResult};
use crate::functions::special::zeta_functions::{EXACT_BERNOULLI_LIMIT, EXACT_TERMS_LIMIT};
use crate::numbers::{denom, numer, Int, Rat};

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn int(n: i64) -> Basic {
    Basic::integer(Int::from(n))
}

fn big(n: Int) -> Basic {
    Basic::integer(n)
}

fn number(r: &Rat) -> PolyResult<Basic> {
    if denom(r) == Int::ONE {
        return Ok(Basic::integer(numer(r)));
    }
    Basic::rational(numer(r), denom(r))
}

fn as_int(e: &Basic) -> Option<i64> {
    let v = e.as_rational()?;
    if denom(v) == Int::ONE {
        i64::try_from(&numer(v)).ok()
    } else {
        None
    }
}

fn huge() -> PolyError {
    not_ported("a combinatorial number of a huge index")
}

/// The index of a polynomial or of a table of numbers, refused when its
/// coefficients would exhaust the memory.
fn checked(k: i64) -> PolyResult<i64> {
    if k.abs() > 20_000 {
        return Err(huge());
    }
    Ok(k)
}

fn index(k: i64) -> PolyResult<u64> {
    u64::try_from(k).map_err(|_| huge())
}

/// The Stirling numbers of the second kind `S(n, 0), ..., S(n, n)`, by
/// `S(n, k) = k*S(n - 1, k) + S(n - 1, k - 1)` (`_stirling2` for every `k`).
fn stirling_row(n: i64) -> Vec<Int> {
    let size: usize = n as usize;
    let mut row: Vec<Int> = vec![Int::ZERO; size + 1];
    row[0] = Int::ONE;
    for m in 1..=size {
        crate::timeout::check_infallible();
        for k in (1..=m).rev() {
            row[k] = Int::from(k) * &row[k] + &row[k - 1];
        }
        row[0] = Int::ZERO;
    }
    row
}

/// `B_n` with `B_1 = 1/2` (`bernoulli_number`).
fn bernoulli_number(n: i64) -> PolyResult<Rat> {
    crate::functions::special::zeta_functions::bernoulli_number(index(n)?)
}

/// The coefficients of the Bernoulli polynomial, from the constant term
/// (`_bernoulli_coefficients`, `b_1 = -1/2`).
fn bernoulli_coefficients(n: i64) -> Vec<Rat> {
    let mut coefficients: Vec<Rat> = vec![Rat::ZERO; n as usize + 1];
    // (binomial(n, k) from the one before)
    let mut c: Int = Int::ONE;
    // the largest number first: the table is computed once
    crate::functions::special::gamma_numeric::bernoulli((n - n % 2) as usize);
    for k in 0..=n {
        let b: Rat = crate::functions::special::gamma_numeric::bernoulli(k as usize);
        coefficients[(n - k) as usize] = Rat::from(c.clone()) * b;
        c = c * Int::from(n - k) / Int::from(k + 1);
    }
    coefficients
}

fn polynomial(coefficients: &[Rat], x: &Basic) -> PolyResult<Basic> {
    let mut terms: Vec<Basic> = Vec::new();
    for (j, c) in coefficients.iter().enumerate() {
        if *c != Rat::ZERO {
            terms.push(mul(&[number(c)?, pow(x, &int(j as i64))?])?);
        }
    }
    add(&terms)
}

fn two_power(j: i64) -> Rat {
    Rat::from(Int::ONE << j as usize)
}

fn euler_coefficients(n: i64) -> Vec<Rat> {
    let b: Vec<Rat> = bernoulli_coefficients(n + 1);
    let scale: Rat = Rat::from(Int::from(2)) / Rat::from(Int::from(n + 1));
    let top: Rat = two_power(n + 1);
    b.iter()
        .enumerate()
        .map(|(j, c)| &scale * c * (Rat::ONE - &top / two_power(j as i64)))
        .take(n as usize + 1)
        .collect()
}

fn genocchi_coefficients(n: i64) -> Vec<Rat> {
    let b: Vec<Rat> = bernoulli_coefficients(n);
    let top: Rat = two_power(n);
    b.iter()
        .enumerate()
        .map(|(j, c)| Rat::from(Int::from(2)) * c * (&top / two_power(j as i64) - Rat::ONE))
        .collect()
}

fn catalan_eval(n: &Basic) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::gamma;
    let integral_nonnegative: bool = as_int(n).is_some_and(|k| k >= 0);
    if integral_nonnegative || (is_true(n, Predicate::noninteger) && is_true(n, Predicate::negative)) {
        let half: Basic = Basic::half();
        let top: Basic = mul(&[pow(&int(4), n)?, gamma(&add(&[n.clone(), half.clone()])?)?])?;
        let bottom: Basic = mul(&[gamma(&half)?, gamma(&add(&[n.clone(), int(2)])?)?])?;
        return div(&top, &bottom);
    }
    if is_true(n, Predicate::integer) && is_true(n, Predicate::negative) {
        let next: Basic = add(&[n.clone(), Basic::one()])?;
        if is_true(&next, Predicate::negative) {
            return Ok(Basic::zero());
        }
        if is_true(&next, Predicate::zero) {
            return Basic::rational(Int::from(-1), Int::from(2));
        }
    }
    Ok(node(Function::Catalan, vec![n.clone()]))
}

fn fibonacci_eval(args: &[Basic]) -> PolyResult<Basic> {
    let n: &Basic = &args[0];
    if matches!(n.head(), Head::Infinity) {
        return Ok(Basic::oo());
    }
    let Some(k) = as_int(n) else {
        return Ok(node(Function::Fibonacci, args.to_vec()));
    };
    if args.len() == 1 {
        if k < 0 {
            return mul(&[pow(&Basic::negative_one(), &int(k + 1))?, fibonacci(&int(-k), None)?]);
        }
        return Ok(big(super::exact::fibonacci(index(k)?)?));
    }
    if k < 1 {
        return Err(value_error(
            "Fibonacci polynomials are defined only for positive integer indices.".to_string(),
        ));
    }
    let k: i64 = checked(k)?;
    let x: &Basic = &args[1];
    let mut previous: Vec<Int> = vec![Int::ONE];
    let mut current: Vec<Int> = vec![Int::ZERO, Int::ONE];
    if k == 1 {
        current = previous.clone();
    }
    for _ in 0..(k - 2).max(0) {
        let mut shifted: Vec<Int> = vec![Int::ZERO];
        shifted.extend(current.iter().cloned());
        let following: Vec<Int> = (0..shifted.len())
            .map(|i| &shifted[i] + previous.get(i).cloned().unwrap_or(Int::ZERO))
            .collect();
        previous = current;
        current = following;
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in current.iter().enumerate() {
        if *c != Int::ZERO {
            terms.push(mul(&[big(c.clone()), pow(x, &int(i as i64))?])?);
        }
    }
    add(&terms)
}

fn lucas_eval(n: &Basic) -> PolyResult<Basic> {
    if matches!(n.head(), Head::Infinity) {
        return Ok(Basic::oo());
    }
    if as_int(n).is_some() {
        let one: Basic = Basic::one();
        return add(&[
            fibonacci(&add(&[n.clone(), one.clone()])?, None)?,
            fibonacci(&sub(n, &one)?, None)?,
        ]);
    }
    Ok(node(Function::Lucas, vec![n.clone()]))
}

fn bernoulli_eval(args: &[Basic]) -> PolyResult<Basic> {
    let n: &Basic = &args[0];
    let x: Option<&Basic> = args.get(1);
    if x == Some(&Basic::one()) {
        return bernoulli(n, None);
    }
    if is_true(n, Predicate::zero) {
        return Ok(Basic::one());
    }
    if crate::core::expr::is_false(n, Predicate::integer) || crate::core::expr::is_false(n, Predicate::nonnegative) {
        if x.is_some_and(|x| as_int(x).is_some_and(|v| v <= 0)) {
            return Ok(Basic::nan());
        }
        return Ok(node(Function::Bernoulli, args.to_vec()));
    }
    let k: Option<i64> = as_int(n);
    match x {
        None => {
            if *n == Basic::one() {
                return Ok(Basic::half());
            }
            if is_true(n, Predicate::odd) && is_true(&sub(n, &Basic::one())?, Predicate::positive) {
                return Ok(Basic::zero());
            }
            if let Some(k) = k.filter(|k| *k <= EXACT_BERNOULLI_LIMIT) {
                // (no exact value of a size beyond the limit: bernoulli(10**20) never returned,
                // sympy/sympy#32168 EC23; docs/conventions.md)
                return number(&bernoulli_number(k)?);
            }
            Ok(node(Function::Bernoulli, args.to_vec()))
        }
        Some(x) => {
            if let Some(k) = k.filter(|k| *k <= EXACT_BERNOULLI_LIMIT) {
                return crate::functions::special::zeta_functions::bernoulli_polynomial(checked(k)?, x);
            }
            Ok(node(Function::Bernoulli, args.to_vec()))
        }
    }
}

fn harmonic_eval(args: &[Basic]) -> PolyResult<Basic> {
    use crate::core::logic::truth;
    use crate::core::relational::{gt, le};
    use crate::functions::special::zeta_functions::zeta;
    let n: &Basic = &args[0];
    let given: Option<&Basic> = args.get(1);
    if given == Some(&Basic::one()) {
        return harmonic(n, None);
    }
    let m: Basic = given.cloned().unwrap_or_else(Basic::one);
    if is_true(n, Predicate::zero) {
        return Ok(Basic::zero());
    }
    if is_true(&m, Predicate::zero) {
        return Ok(n.clone());
    }
    if matches!(n.head(), Head::Infinity) {
        // (SymPy: nan for a negative order; the sum of k**(-m) to infinity
        // is oo for every real m <= 1, negative or not)
        if truth(&le(&m, &Basic::one())?) == Some(true) {
            return Ok(Basic::oo());
        }
        if truth(&gt(&m, &Basic::one())?) == Some(true) {
            return zeta(&m, None);
        }
        return Ok(node(Function::Harmonic, args.to_vec()));
    }
    let order: Option<i64> = as_int(&m);
    if m.as_rational().is_some() && is_true(&m, Predicate::integer) && is_true(&m, Predicate::nonpositive) {
        // (exact up to EXACT_BERNOULLI_LIMIT, sympy/sympy#32168 EC23; docs/conventions.md)
        let Some(order) = order.filter(|o| *o > -EXACT_BERNOULLI_LIMIT) else {
            return Ok(node(Function::Harmonic, args.to_vec()));
        };
        let degree: Basic = int(1 - order);
        let top: Basic = sub(
            &bernoulli(&degree, Some(&add(&[n.clone(), Basic::one()])?))?,
            &bernoulli(&degree, None)?,
        )?;
        return div(&top, &degree);
    }
    let Some(k) = as_int(n) else {
        return Ok(node(Function::Harmonic, args.to_vec()));
    };
    if k < 0
        && (crate::core::expr::is_false(&m, Predicate::integer)
            || crate::core::expr::is_false(&m, Predicate::nonpositive))
    {
        return Ok(if m == Basic::one() { Basic::zoo() } else { Basic::nan() });
    }
    if k > EXACT_TERMS_LIMIT {
        // (no exact value of a size beyond the limit: harmonic(10**6) took minutes)
        return Ok(node(Function::Harmonic, args.to_vec()));
    }
    if k >= 0 {
        if let Some(order) = order {
            return number(&super::exact::harmonic(index(k)?, index(order)?)?);
        }
        let mut terms: Vec<Basic> = Vec::new();
        for j in 1..=k {
            terms.push(pow(&int(j), &mul(&[Basic::negative_one(), m.clone()])?)?);
        }
        return add(&terms);
    }
    Ok(node(Function::Harmonic, args.to_vec()))
}

fn euler_eval(args: &[Basic]) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::digamma;
    let n: &Basic = &args[0];
    let x: Option<&Basic> = args.get(1);
    if is_true(n, Predicate::zero) {
        return Ok(Basic::one());
    }
    if *n == Basic::negative_one() {
        return match x {
            None => div(&Basic::pi(), &int(2)),
            Some(x) => sub(
                &digamma(&div(&add(&[x.clone(), Basic::one()])?, &int(2))?)?,
                &digamma(&div(x, &int(2))?)?,
            ),
        };
    }
    if crate::core::expr::is_false(n, Predicate::integer) || crate::core::expr::is_false(n, Predicate::nonnegative) {
        return Ok(node(Function::Euler, args.to_vec()));
    }
    let k: Option<i64> = as_int(n);
    match x {
        None => {
            if is_true(n, Predicate::odd) && is_true(n, Predicate::positive) {
                return Ok(Basic::zero());
            }
            if let Some(k) = k {
                return Ok(big(super::exact::euler(index(k)?)?));
            }
            Ok(node(Function::Euler, args.to_vec()))
        }
        Some(x) => {
            if let Some(k) = k.filter(|k| *k < EXACT_BERNOULLI_LIMIT) {
                return polynomial(&euler_coefficients(checked(k)?), x);
            }
            Ok(node(Function::Euler, args.to_vec()))
        }
    }
}

fn bell_eval(args: &[Basic]) -> PolyResult<Basic> {
    let n: &Basic = &args[0];
    let x: Option<&Basic> = args.get(1);
    if matches!(n.head(), Head::Infinity) {
        if x.is_none() {
            return Ok(Basic::oo());
        }
        return Err(value_error("Bell polynomial is not defined".to_string()));
    }
    if is_true(n, Predicate::negative) || crate::core::expr::is_false(n, Predicate::integer) {
        return Err(value_error("a non-negative integer expected".to_string()));
    }
    let Some(k) = as_int(n) else {
        return Ok(node(Function::Bell, args.to_vec()));
    };
    let k: i64 = checked(k)?;
    match x {
        None => {
            let row: Vec<Int> = stirling_row(k);
            Ok(big(row.iter().fold(Int::ZERO, |total, s| total + s)))
        }
        Some(x) => {
            let mut terms: Vec<Basic> = Vec::new();
            for (j, s) in stirling_row(k).into_iter().enumerate() {
                if s != Int::ZERO {
                    terms.push(mul(&[big(s), pow(x, &int(j as i64))?])?);
                }
            }
            add(&terms)
        }
    }
}

fn genocchi_eval(args: &[Basic]) -> PolyResult<Basic> {
    let n: &Basic = &args[0];
    let x: Option<&Basic> = args.get(1);
    if x == Some(&Basic::one()) {
        return genocchi(n, None);
    }
    if crate::core::expr::is_false(n, Predicate::integer) || crate::core::expr::is_false(n, Predicate::nonnegative) {
        return Ok(node(Function::Genocchi, args.to_vec()));
    }
    let k: Option<i64> = as_int(n);
    match x {
        None => {
            if is_true(n, Predicate::odd) && is_true(&sub(n, &Basic::one())?, Predicate::positive) {
                return Ok(Basic::zero());
            }
            if n.as_rational().is_some() {
                return mul(&[int(2), sub(&Basic::one(), &pow(&int(2), n)?)?, bernoulli(n, None)?]);
            }
            Ok(node(Function::Genocchi, args.to_vec()))
        }
        Some(x) => {
            if let Some(k) = k.filter(|k| *k <= EXACT_BERNOULLI_LIMIT) {
                return polynomial(&genocchi_coefficients(checked(k)?), x);
            }
            Ok(node(Function::Genocchi, args.to_vec()))
        }
    }
}

fn partition_eval(n: &Basic) -> PolyResult<Basic> {
    if crate::core::expr::is_false(n, Predicate::integer) {
        return Err(PolyError::Type("n should be an integer".to_string()));
    }
    if is_true(n, Predicate::negative) {
        return Ok(Basic::zero());
    }
    if is_true(n, Predicate::zero) || *n == Basic::one() {
        return Ok(Basic::one());
    }
    if let Some(k) = as_int(n)
        .map(index)
        .transpose()?
        .filter(|k| super::exact::partitions_fit(*k))
    {
        return Ok(big(super::exact::partitions(k)?));
    }
    Ok(node(Function::Partition, vec![n.clone()]))
}

/// The heads of the module.
pub fn is_combinatorial_number(f: Function) -> bool {
    matches!(
        f,
        Function::Catalan
            | Function::Fibonacci
            | Function::Lucas
            | Function::Harmonic
            | Function::Bernoulli
            | Function::Euler
            | Function::Bell
            | Function::Genocchi
            | Function::Partition
    )
}

/// The evaluating function of the heads of the module.
pub fn combinatorial_number(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(combinatorial_number_rules(f, args)?)
}

/// The rules of [`combinatorial_number`] (`eval`).
fn combinatorial_number_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    match f {
        Function::Catalan => catalan_eval(&args[0]),
        Function::Fibonacci => fibonacci_eval(args),
        Function::Lucas => lucas_eval(&args[0]),
        Function::Harmonic => harmonic_eval(args),
        Function::Bernoulli => bernoulli_eval(args),
        Function::Euler => euler_eval(args),
        Function::Bell => bell_eval(args),
        Function::Genocchi => genocchi_eval(args),
        _ => partition_eval(&args[0]),
    }
}

fn with_optional(f: Function, n: &Basic, x: Option<&Basic>) -> PolyResult<Basic> {
    match x {
        None => combinatorial_number(f, std::slice::from_ref(n)),
        Some(x) => combinatorial_number(f, &[n.clone(), x.clone()]),
    }
}

pub fn catalan(n: &Basic) -> PolyResult<Basic> {
    combinatorial_number(Function::Catalan, std::slice::from_ref(n))
}
pub fn fibonacci(n: &Basic, x: Option<&Basic>) -> PolyResult<Basic> {
    with_optional(Function::Fibonacci, n, x)
}
pub fn lucas(n: &Basic) -> PolyResult<Basic> {
    combinatorial_number(Function::Lucas, std::slice::from_ref(n))
}
pub fn harmonic(n: &Basic, m: Option<&Basic>) -> PolyResult<Basic> {
    with_optional(Function::Harmonic, n, m)
}
pub fn bernoulli(n: &Basic, x: Option<&Basic>) -> PolyResult<Basic> {
    with_optional(Function::Bernoulli, n, x)
}
pub fn euler(n: &Basic, x: Option<&Basic>) -> PolyResult<Basic> {
    with_optional(Function::Euler, n, x)
}
pub fn bell(n: &Basic, x: Option<&Basic>) -> PolyResult<Basic> {
    with_optional(Function::Bell, n, x)
}
pub fn genocchi(n: &Basic, x: Option<&Basic>) -> PolyResult<Basic> {
    with_optional(Function::Genocchi, n, x)
}
pub fn partition(n: &Basic) -> PolyResult<Basic> {
    combinatorial_number(Function::Partition, std::slice::from_ref(n))
}

fn generic_fdiff(e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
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

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn number_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::polygamma;
    let args: &[Basic] = e.args();
    match (f, argindex) {
        (Function::Catalan, _) => {
            let n: &Basic = &args[0];
            let psi = |x: Basic| polygamma(&Basic::zero(), &x);
            let difference: Basic = sub(
                &psi(add(&[n.clone(), Basic::half()])?)?,
                &psi(add(&[n.clone(), int(2)])?)?,
            )?;
            mul(&[
                catalan(n)?,
                add(&[difference, crate::functions::elementary::exponential::log(&int(4))?])?,
            ])
        }
        (Function::Harmonic, 1) => {
            let n: &Basic = &args[0];
            let m: Basic = args.get(1).cloned().unwrap_or_else(Basic::one);
            let z: Basic = crate::functions::special::zeta_functions::zeta(
                &add(&[m.clone(), Basic::one()])?,
                Some(&add(&[n.clone(), Basic::one()])?),
            )?;
            mul(&[m, z])
        }
        _ => generic_fdiff(e, argindex),
    }
}

/// The facts (`_eval_facts`).
pub fn number_facts(f: Function, args: &[Basic]) -> FactList {
    use Predicate as P;
    let mut facts: FactList = FactList::new();
    facts.set(P::commutative, true);
    let n: &Basic = &args[0];
    let a = facts_of(n);
    let yes = |p: P| a.get(&p) == Some(&true);
    match f {
        Function::Catalan => {
            if yes(P::integer) && yes(P::nonnegative) {
                facts.set(P::integer, true);
            }
            if yes(P::nonnegative) {
                facts.set(P::positive, true);
            }
            if yes(P::integer) && sub(n, &int(3)).is_ok_and(|d| is_true(&d, P::positive)) {
                facts.set(P::composite, true);
            }
        }
        Function::Genocchi => {
            if args.len() > 1 && args[1] != Basic::one() {
                return facts;
            }
            if is_true(n, P::integer) && is_true(n, P::nonnegative) {
                facts.set(P::integer, true);
                let half: Option<Basic> = div(n, &int(2)).ok();
                if is_true(n, P::odd) {
                    if let Some(v) = sub(n, &Basic::one()).ok().and_then(|d| is(&d, P::positive)) {
                        facts.set(P::negative, !v);
                        facts.set(P::odd, !v);
                        facts.set(P::even, v);
                    }
                    facts.set(P::positive, false);
                } else {
                    let half_is_even: Option<bool> = half.as_ref().and_then(|h| is(h, P::even));
                    if is_true(n, P::zero) || is_true(n, P::odd) || half_is_even == Some(false) {
                        facts.set(P::positive, false);
                    } else if half_is_even == Some(true) && is(n, P::zero) == Some(false) {
                        // (not SymPy's positive for n = 4*k, which may be 0: genocchi(0) = 0; noon round, task AX1)
                        facts.set(P::positive, true);
                    }
                    if let Some(v) = half.as_ref().and_then(|h| is(h, P::odd)) {
                        facts.set(P::negative, v);
                    }
                    if is_true(n, P::even) {
                        if let Some(z) = is(n, P::zero) {
                            facts.set(P::even, z);
                            facts.set(P::odd, !z);
                        }
                    }
                }
            }
            if let Some(v) = sub(n, &int(8)).ok().and_then(|d| is(&d, P::zero)) {
                facts.set(P::prime, v);
            }
        }
        Function::Partition if is_true(n, P::nonnegative) => {
            facts.set(P::positive, true);
        }
        _ => {}
    }
    facts
}

fn c_int(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

fn finish(value: &Complex, prec: usize) -> Complex {
    let (re, im) = parts(value);
    complex(re.with_precision(prec).value(), im.with_precision(prec).value())
}

/// mpmath's `fibonacci(z) = (phi**z - cos(pi*z)*phi**(-z))/sqrt(5)`.
fn fibonacci_value(z: &Complex, wp: usize) -> Complex {
    let five: Complex = c_int(5, wp);
    let root5: Complex = crate::core::evalf::complex_sqrt(&five, wp);
    let phi: Complex = &(&c_int(1, wp) + &root5) / &c_int(2, wp);
    let log_phi: Complex = phi.ln();
    let a: Complex = (z * &log_phi).exp();
    let b: Complex = (-(z * &log_phi)).exp();
    let pi: Complex = complex_real(Real::pi(wp), wp);
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let pz: Complex = &(&i * &pi) * z;
    let cos: Complex = &(&pz.exp() + &(-&pz).exp()) / &c_int(2, wp);
    &(&a - &(&cos * &b)) / &root5
}

fn is_integral(z: &Complex) -> Option<i64> {
    let (re, im) = parts(z);
    if im != Real::ZERO || re.clone() != re.floor() {
        return None;
    }
    re.to_int().value().try_into().ok()
}

/// The float of `B_k` (with `B_1 = 1/2`), `E_k` or `G_k`.
fn number_at_index(f: Function, k: i64, wp: usize) -> Option<Real> {
    let real = |r: &Rat| crate::core::evalf::real_rat(r, wp);
    Some(match f {
        Function::Euler => {
            if k % 2 == 1 {
                return Some(real_int(&Int::ZERO, wp));
            }
            real_int(&super::exact::euler(index(k).ok()?).ok()?, wp)
        }
        Function::Bernoulli => real(&bernoulli_number(k).ok()?),
        _ => {
            let two: Int = Int::from(2);
            real_int(&(&two * (Int::ONE - (Int::ONE << k as usize))), wp) * real(&bernoulli_number(k).ok()?)
        }
    })
}

/// The value of the Bernoulli or of the Euler polynomial of degree `k`
/// (mpmath's `bernpoly` and `eulerpoly`), by its coefficients; the working
/// precision is raised by the bits which the terms lose.
fn polynomial_value(f: Function, k: i64, x: &Complex, prec: usize) -> Option<Complex> {
    let k: i64 = checked(k).ok()?;
    let coefficients: Vec<Rat> = if f == Function::Bernoulli {
        bernoulli_coefficients(k)
    } else {
        euler_coefficients(k)
    };
    let mut wp: usize = prec + 40;
    for _ in 0..4 {
        let x: Complex = finish(x, wp);
        let mut total: Complex = c_int(0, wp);
        let mut power: Complex = c_int(1, wp);
        let mut largest: f64 = f64::NEG_INFINITY;
        for c in &coefficients {
            if *c != Rat::ZERO {
                let term: Complex = &power * &complex_real(crate::core::evalf::real_rat(c, wp), wp);
                largest = largest.max(crate::functions::special::hyper::log2_size(&term));
                total = &total + &term;
            }
            power = &power * &x;
        }
        let lost: f64 = largest - crate::functions::special::hyper::log2_size(&total);
        if !lost.is_finite() || lost + (prec + 20) as f64 <= wp as f64 {
            return Some(total);
        }
        wp = prec + 50 + lost as usize;
    }
    None
}

/// `sin(pi*n)/(pi*n)`.
fn sinc_pi(n: &Complex, wp: usize) -> Complex {
    if n.is_zero() {
        return c_int(1, wp);
    }
    if is_integral(n).is_some() {
        return c_int(0, wp);
    }
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let angle: Complex = &complex_real(Real::pi(wp), wp) * n;
    let wave: Complex = (&i * &angle).exp();
    let sine: Complex = &(&wave - &(&c_int(1, wp) / &wave)) / &(&i * &c_int(2, wp));
    &sine / &angle
}

/// The Touchard polynomial of any order, `exp(-x)*(sinc(pi*n) + sum(k**n*
/// x**k/k!, k >= 1))` (`x = 1` for the Bell numbers).
// PORTED FROM MPMATH: mpmath/functions/functions.py:bell, _polyexp
fn bell_value(n: &Complex, x: Option<&Complex>, prec: usize) -> Option<Complex> {
    use crate::functions::special::hyper::{log2_size, modulus};
    let one: Complex = c_int(1, prec + 40);
    let x: &Complex = x.unwrap_or(&one);
    match is_integral(n) {
        Some(0) => return Some(c_int(1, prec)),
        Some(1) => return Some(x.clone()),
        Some(2) => return Some(x * &(x + &one)),
        _ => {}
    }
    if x.is_zero() {
        return Some(sinc_pi(n, prec + 40));
    }
    // (the terms decrease from about here)
    let turning: f64 = 2.0 * modulus(x) + 2.0 * modulus(n) + 10.0;
    if turning > 1.0e7 {
        return None;
    }
    let mut wp: usize = prec + 40;
    for _ in 0..6 {
        let (n, x) = (finish(n, wp), finish(x, wp));
        let mut total: Complex = sinc_pi(&n, wp);
        let mut largest: f64 = log2_size(&total);
        let mut term: Complex = x.clone();
        let mut k: i64 = 1;
        loop {
            let value: Complex = &term * &(&n * &c_int(k, wp).ln()).exp();
            let size: f64 = log2_size(&value);
            largest = largest.max(size);
            total = &total + &value;
            if k as f64 > turning && size < largest.max(log2_size(&total)) - wp as f64 - 4.0 {
                break;
            }
            if k % 256 == 0 {
                crate::timeout::check_infallible();
            }
            k += 1;
            term = &(&term * &x) / &c_int(k, wp);
        }
        let lost: f64 = largest - log2_size(&total);
        if !lost.is_finite() {
            wp *= 2;
            continue;
        }
        if lost + (prec + 20) as f64 <= wp as f64 {
            return Some(&total / &x.exp());
        }
        wp = prec + 50 + lost as usize;
    }
    None
}

/// The value (`numeric`).
pub fn number_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    use crate::functions::special::gamma_numeric::{gamma, hurwitz_zeta, polygamma};
    let wp: usize = prec + 40;
    let z: &Complex = &values[0];
    let real: bool = parts(z).1 == Real::ZERO && values.iter().all(|v| parts(v).1 == Real::ZERO);
    let value: Complex = match f {
        Function::Catalan => {
            let half: Complex = &c_int(1, wp) / &c_int(2, wp);
            let four_n: Complex = (z * &c_int(4, wp).ln()).exp();
            let top: Complex = &four_n * &gamma(&(z + &half), wp)?;
            let bottom: Complex = &gamma(&half, wp)? * &gamma(&(z + &c_int(2, wp)), wp)?;
            &top / &bottom
        }
        Function::Fibonacci => {
            if values.len() != 1 {
                return None;
            }
            fibonacci_value(z, wp)
        }
        Function::Lucas => {
            let one: Complex = c_int(1, wp);
            &fibonacci_value(&(z + &one), wp) + &fibonacci_value(&(z - &one), wp)
        }
        Function::Harmonic => {
            let one: Complex = c_int(1, wp);
            let m: Complex = values.get(1).cloned().unwrap_or_else(|| one.clone());
            // digamma(n + 1) + EulerGamma and zeta(m) - zeta(m, n + 1) cancel for a small n (harmonic(1e-20) had the
            // wrong sign, sympy/sympy#32168 EC11): the bits lost are recorded, for evalf to raise the working
            // precision
            let pair: [Complex; 2] = if is_integral(&m) == Some(1) {
                // mpmath's harmonic(n) = digamma(n + 1) + EulerGamma
                let g: Complex = complex_real(crate::core::evalf::euler_gamma(wp), wp);
                [polygamma(0, &(z + &one), wp)?, g]
            } else {
                [hurwitz_zeta(&m, &one, wp)?, -hurwitz_zeta(&m, &(z + &one), wp)?]
            };
            let total: Complex = &pair[0] + &pair[1];
            crate::core::evalf::record_cancellation(&pair, &total, prec);
            total
        }
        Function::Bernoulli | Function::Euler | Function::Genocchi => {
            let k: i64 = is_integral(z).filter(|k| *k >= 0)?;
            match values.get(1) {
                None => complex_real(number_at_index(f, k, wp)?, wp),
                Some(_) if f == Function::Genocchi => return None,
                Some(x) => polynomial_value(f, k, x, prec)?,
            }
        }
        Function::Bell => bell_value(z, values.get(1), prec)?,
        Function::Partition => {
            let k: i64 = is_integral(z)?;
            if k < 0 {
                return Some(c_int(0, prec));
            }
            let v: Int = super::exact::partitions(index(k).ok()?).ok()?;
            complex_real(real_int(&v, wp), wp)
        }
        _ => return None,
    };
    let mut result: Complex = finish(&value, prec);
    if real && matches!(f, Function::Fibonacci | Function::Lucas | Function::Partition) {
        let (re, _) = parts(&result);
        result = complex(re, real_int(&Int::ZERO, prec));
    }
    Some(result)
}
