//! Port of the gamma functions of
//! `sympy_extras/functions/special/gamma_functions.py`: [`Function::Gamma`],
//! [`Function::LogGamma`], [`Function::PolyGamma`], [`Function::DiGamma`],
//! [`Function::TriGamma`]: the evaluation (gamma at the integers and the
//! half-integers, loggamma at the integers and the positive half-integers,
//! polygamma(0, z) at the integers by the harmonic numbers and at the
//! rationals of denominator up to 6 by Gauss' digamma theorem, the poles,
//! the infinities, polygamma(-1, z)), the derivatives, the conjugates, the
//! facts and the values (by [`super::gamma_numeric`]). `polygamma(n, z)`
//! at the integers and at 1/2 for `n >= 1` by `zeta`; `lowergamma`,
//! `uppergamma` and `multigamma`.

use crate::core::add::{add, sub};
use crate::core::assumptions::{facts_of, is_number, FactList, Facts, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{parts, Complex, Real};
use crate::core::expr::{as_numer_denom, extract_multiplicatively, is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::mul::mul;
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::error::{not_ported, PolyResult};
use crate::functions::combinatorial::factorials::factorial;
use crate::functions::elementary::exponential::log;
use crate::numbers::{denom, numer, Int, Rat};

use super::gamma_numeric;
use super::zeta_functions::EXACT_TERMS_LIMIT;

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn int(n: i64) -> Basic {
    Basic::integer(Int::from(n))
}

/// A rational number as SymPy's `number_from_fraction` makes it (an
/// `Integer` for an integral value).
fn number(p: Int, q: Int) -> PolyResult<Basic> {
    let r: Rat = Rat::from(p) / Rat::from(q);
    if denom(&r) == Int::ONE {
        return Ok(Basic::integer(numer(&r)));
    }
    Basic::rational(numer(&r), denom(&r))
}

fn sqrt_pi() -> PolyResult<Basic> {
    pow(&Basic::pi(), &Basic::half())
}

fn integer_value(e: &Basic) -> Option<Int> {
    let v = e.as_rational()?;
    if denom(v) == Int::ONE {
        Some(numer(v))
    } else {
        None
    }
}

/// SymPy's `intlike`: an `Integer` or a `Float` with an integer value, as an
/// integer (`_integer_valued`).
fn integer_valued(e: &Basic) -> Option<Int> {
    let v: &Rat = e.exact_value()?;
    (denom(v) == Int::ONE).then(|| numer(v))
}

/// `Gamma.eval`.
///
/// `gamma` of a float which is an integer is `factorial(x - 1)` only where
/// `x - 1` is exact (`gamma(1.0e16)` stays: `1.0e16 - 1` rounds to `1.0e16`), and
/// `gamma` at a half-integer is exact up to `EXACT_TERMS_LIMIT` from 0,
/// unevaluated beyond (sympy/sympy#32168 EC7, EC23; docs/conventions.md).
fn gamma_eval(z: &Basic) -> PolyResult<Basic> {
    match z.head() {
        Head::NaN => return Ok(Basic::nan()),
        Head::Infinity => return Ok(Basic::oo()),
        _ => {}
    }
    if let Some(v) = integer_valued(z) {
        if v <= Int::ZERO {
            return Ok(Basic::zoo());
        }
        let shifted: Basic = sub(z, &Basic::one())?;
        // (a float z - 1 which rounds back to z, at 2**53 and beyond: gamma(1e16) was factorial(1e16), 1e16 times too
        // large, sympy/sympy#32168 EC7; the float is evaluated numerically instead)
        if integer_valued(&shifted) == Some(v - Int::ONE) {
            return factorial(&shifted);
        }
        return Ok(node(Function::Gamma, vec![z.clone()]));
    }
    if let Some(r) = z.as_rational() {
        if denom(r) == Int::from(2) {
            let p: Int = numer(r);
            let positive: bool = p > Int::ZERO;
            let mut n: Int = if positive { p.clone() } else { -p.clone() };
            n = &n / Int::from(2);
            let (k, mut coefficient): (Int, Int) = if positive {
                (n.clone(), Int::ONE)
            } else {
                n += Int::ONE;
                let even: bool = &n % Int::from(2) == Int::ZERO;
                (n.clone(), if even { Int::ONE } else { -Int::ONE })
            };
            let Some(kk) = u64::try_from(&k).ok().filter(|k| *k <= EXACT_TERMS_LIMIT as u64) else {
                // (no exact value of a size beyond the limit: gamma(10**20 + 1/2) never returned, sympy/sympy#32168
                // EC23)
                return Ok(node(Function::Gamma, vec![z.clone()]));
            };
            coefficient *= crate::functions::combinatorial::exact::odd_product(kk)?;
            let two_n: Int = Int::ONE << usize::try_from(&n).map_err(|_| not_ported("a huge power"))?;
            let c: Basic = if positive {
                number(coefficient, two_n)?
            } else {
                number(two_n, coefficient)?
            };
            return mul(&[c, sqrt_pi()?]);
        }
    }
    Ok(node(Function::Gamma, vec![z.clone()]))
}

/// `LogGamma.eval`.
fn loggamma_eval(z: &Basic) -> PolyResult<Basic> {
    if is_true(z, Predicate::integer) {
        if is_true(z, Predicate::nonpositive) {
            return Ok(Basic::oo());
        }
        if is_true(z, Predicate::positive) {
            return log(&gamma(z)?);
        }
    } else if is_true(z, Predicate::rational) {
        let (p, q) = as_numer_denom(z)?;
        if is_true(&p, Predicate::positive) && q == int(2) {
            let inner: Basic = mul(&[
                sqrt_pi()?,
                pow(&int(2), &sub(&Basic::one(), &p)?)?,
                gamma(&p)?,
                pow(
                    &gamma(&mul(&[add(&[p.clone(), Basic::one()])?, Basic::half()])?)?,
                    &Basic::negative_one(),
                )?,
            ])?;
            return log(&inner);
        }
    }
    match z.head() {
        Head::Infinity => return Ok(Basic::oo()),
        Head::NegativeInfinity | Head::ComplexInfinity => return Ok(Basic::zoo()),
        _ => {}
    }
    if is_number(z) && is_true(z, Predicate::infinite) {
        return Ok(Basic::zoo());
    }
    if matches!(z.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    Ok(node(Function::LogGamma, vec![z.clone()]))
}

/// The harmonic number `H_n`.
fn rat_basic(p: i64, q: i64) -> PolyResult<Basic> {
    number(Int::from(p), Int::from(q))
}

/// `polygamma(0, p/q)` by Gauss' digamma theorem (`_digamma_rational`).
fn digamma_rational(z: &Basic, p: i64, q: i64) -> PolyResult<Basic> {
    use crate::functions::elementary::integers::floor;
    use crate::functions::elementary::trigonometric::{cos, cot, sin};
    let pi: Basic = Basic::pi();
    let mut sum_terms: Vec<Basic> = Vec::new();
    for k in 1..q {
        let c: Basic = cos(&mul(&[rat_basic(2 * k * p, q)?, pi.clone()])?)?;
        let l: Basic = log(&mul(&[int(2), sin(&mul(&[rat_basic(k, q)?, pi.clone()])?)?])?)?;
        sum_terms.push(mul(&[c, l])?);
    }
    let part: Basic = add(&[
        mul(&[Basic::negative_one(), Basic::euler_gamma()])?,
        mul(&[
            Basic::negative_one(),
            pi.clone(),
            cot(&mul(&[rat_basic(p, q)?, pi.clone()])?)?,
            Basic::half(),
        ])?,
        mul(&[Basic::negative_one(), log(&int(q))?])?,
        add(&sum_terms)?,
    ])?;
    if p > 0 {
        let count: Basic = floor(z)?;
        let z0: Basic = sub(z, &count)?;
        // sum(1/(z0 + k), k = 0..count - 1) = q*sum(1/(p0 + q*k))
        return add(&[part, scaled_reciprocal_sum(&numerator_of(&z0), q, &count)?]);
    }
    let count: Basic = floor(&sub(&Basic::one(), z)?)?;
    let z0: Basic = add(&[z.clone(), count.clone()])?;
    // sum(1/(z0 - 1 - k), k = 0..count - 1) = -q*sum(1/(q - p0 + q*k))
    add(&[
        part,
        scaled_reciprocal_sum(&(Int::from(q) - numerator_of(&z0)), q, &count)?,
    ])
}

fn numerator_of(e: &Basic) -> Int {
    e.as_rational().map_or(Int::ZERO, numer)
}

/// `q*sum(1/(a + q*k), k = 0..count - 1)` as a number.
fn scaled_reciprocal_sum(a: &Int, q: i64, count: &Basic) -> PolyResult<Basic> {
    let count: i64 = integer_value(count).and_then(|v| i64::try_from(&v).ok()).unwrap_or(0);
    let total: Rat = Rat::from(Int::from(q)) * reciprocal_sum(a, &Int::from(q), count);
    number(numer(&total), denom(&total))
}

/// `sum(1/(a + d*k), k = 0..count - 1)` by binary splitting (the terms added
/// one by one as expressions took minutes for `count = 10**4`)
/// (`_reciprocal_sum`).
fn reciprocal_sum(a: &Int, d: &Int, count: i64) -> Rat {
    fn split(a: &Int, d: &Int, first: i64, last: i64) -> (Int, Int) {
        if last - first == 1 {
            return (Int::ONE, a + d * Int::from(first));
        }
        let middle: i64 = (first + last) / 2;
        let (p1, q1) = split(a, d, first, middle);
        let (p2, q2) = split(a, d, middle, last);
        (p1 * &q2 + p2 * &q1, q1 * q2)
    }
    if count <= 0 {
        return Rat::ZERO;
    }
    let (p, q) = split(a, d, 0, count);
    crate::numbers::rat_from_parts(p, q)
}

/// The coefficients (by power) of the polynomial `P_n` with `d**n/dz**n
/// cot(pi*z) = pi**n*P_n(cot(pi*z))`: `P_0 = x`, `P_(m + 1) = -(1 +
/// x**2)*P_m'` (`_cot_derivative`).
fn cot_derivative(n: u64) -> Vec<Int> {
    let mut coefficients: Vec<Int> = vec![Int::ZERO, Int::ONE];
    for _ in 0..n {
        crate::timeout::check_infallible();
        let mut following: Vec<Int> = vec![Int::ZERO; coefficients.len() + 1];
        for (k, c) in coefficients.iter().enumerate().skip(1) {
            let derivative: Int = Int::from(k) * c;
            following[k - 1] -= &derivative;
            following[k + 1] -= derivative;
        }
        coefficients = following;
    }
    coefficients
}

/// `polygamma(n, z)` at a number `z` with `re(z) < 1/2`, `None` for another
/// argument and at the poles.
///
/// By the reflection formula `polygamma(n, z) = (-1)**n*polygamma(n, 1 - z) -
/// pi*d**n/dz**n cot(pi*z)` (DLMF 5.15.6), with the distance `d = z - k` to
/// the nearest integer `k` evaluated from the expression `z - k` (`cot(pi*z) =
/// cot(pi*d)`): the argument rounded to the working precision fell on the pole
/// next to it, or missed it by a rounding error (`polygamma(1, -1 + 10**-20)`
/// was 1.0095e+40 for 1.0e+40), and the recurrence for a large negative
/// argument takes a time linear in it (`polygamma(1, 1/2 - 10**10)` never
/// returned): sympy/sympy#32168 EC9. The bits which the difference of the two
/// terms loses are recorded for the evaluation (the zeros of `digamma` on the
/// negative axis) (`polygamma_on_the_left`).
pub fn polygamma_on_the_left(n: u64, z: &Basic, prec: usize) -> Option<Complex> {
    use crate::core::evalf::{complex, complex_real, numeric_value, real_int, record_cancellation};
    use crate::functions::special::hyper::log2_size;
    let finite = |v: &Complex| -> bool {
        let (a, b) = parts(v);
        a.repr().is_finite() && b.repr().is_finite()
    };
    let rough: Complex = numeric_value(z, prec)?;
    let half: Real = crate::core::evalf::real_rat(&crate::numbers::rat(1, 2), prec);
    if !finite(&rough) || parts(&rough).0 >= half {
        return None;
    }
    let k: Int = parts(&rough).0.round().to_int().value();
    let d: Complex = numeric_value(&add(&[z.clone(), Basic::integer(-k.clone())]).ok()?, prec)?;
    if d.is_zero() || !finite(&d) {
        return None;
    }
    let size: f64 = log2_size(&d);
    let work: usize = prec + (crate::numbers::bits(&k) as usize).max(size.max(0.0) as usize + 1) + 16;
    // (the sine of a small angle loses its leading bits as a difference of exponentials)
    let wide: usize = work + (-size).max(0.0) as usize + 8;
    let real: bool = parts(&d).1 == Real::ZERO;
    let on_the_axis = |v: Complex| -> Complex {
        if real {
            complex_real(parts(&v).0, work)
        } else {
            v
        }
    };
    let raised = |v: &Complex, wp: usize| -> Complex {
        let (a, b) = parts(v);
        complex(a.with_precision(wp).value(), b.with_precision(wp).value())
    };
    let whole = |v: &Int| -> Complex { complex_real(real_int(v, work), work) };
    let regular: Complex = gamma_numeric::polygamma(n, &(&whole(&(Int::ONE - &k)) - &raised(&d, work)), work)?;
    let (sine, cosine) = super::bessel::sin_cos_pi(&raised(&d, wide), wide)?;
    let c: Complex = raised(&(&cosine / &sine), work);
    let mut poly: Complex = whole(&Int::ZERO);
    for coefficient in cot_derivative(n).iter().rev() {
        poly = &(&poly * &c) + &whole(coefficient);
    }
    let scale: Complex = complex_real(Real::pi(work).powi(Int::from(n + 1)), work);
    let pair: [Complex; 2] = [
        on_the_axis(if n % 2 == 0 { regular } else { -regular }),
        on_the_axis(-(&scale * &poly)),
    ];
    let total: Complex = &pair[0] + &pair[1];
    record_cancellation(&pair, &total, prec);
    Some(total)
}

/// The rule of `polygamma`, `digamma` and `trigamma` on the node itself
/// (`_numeric_node`): on the left half-plane by [`polygamma_on_the_left`].
pub fn numeric_node(f: Function, e: &Basic, prec: usize) -> Option<Complex> {
    let args: &[Basic] = e.args();
    match f {
        Function::DiGamma => polygamma_on_the_left(0, &args[0], prec),
        Function::TriGamma => polygamma_on_the_left(1, &args[0], prec),
        Function::PolyGamma => {
            let (re, im) = parts(&crate::core::evalf::numeric_value(&args[0], prec)?);
            if im != Real::ZERO || re.clone() != re.floor() || re < Real::ZERO {
                return None;
            }
            polygamma_on_the_left(u64::try_from(&re.to_int().value()).ok()?, &args[1], prec)
        }
        _ => None,
    }
}

/// `PolyGamma.eval`.
fn polygamma_eval(n: &Basic, z: &Basic) -> PolyResult<Basic> {
    if matches!(n.head(), Head::NaN) || matches!(z.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if matches!(z.head(), Head::Infinity) {
        // the derivatives of digamma go to 0, digamma and its integrals to oo (SymPy: 0 for every n but 0;
        // polygamma(-1, z) is loggamma(z) - log(2*pi)/2)
        if is_true(n, Predicate::zero) || (is_true(n, Predicate::integer) && is_true(n, Predicate::nonpositive)) {
            return Ok(z.clone());
        }
        if is_true(n, Predicate::positive) {
            return Ok(Basic::zero());
        }
        return Ok(node(Function::PolyGamma, vec![n.clone(), z.clone()]));
    }
    if integer_value(z).is_some_and(|v| v <= Int::ZERO) {
        return Ok(Basic::zoo());
    }
    if *n == Basic::negative_one() {
        let half_log: Basic = mul(&[log(&mul(&[int(2), Basic::pi()])?)?, Basic::half()])?;
        return sub(&loggamma(z)?, &half_log);
    }
    if is_true(n, Predicate::zero) {
        // no value at -oo: digamma has a pole at every nonpositive integer
        // and a zero between any two of them (SymPy returns oo)
        if let Some(imaginary) = extract_multiplicatively(z, &Basic::imaginary_unit())? {
            if matches!(imaginary.head(), Head::Infinity | Head::NegativeInfinity) {
                return Ok(Basic::oo());
            }
        }
        if let Some(r) = z.as_rational() {
            let (p, q) = (numer(r), denom(r));
            let size: Int = if p < Int::ZERO { -p.clone() } else { p.clone() };
            if size / &q > Int::from(EXACT_TERMS_LIMIT) {
                // (no exact value of a size beyond the limit: digamma(1/2 - 10**30) never returned,
                // sympy/sympy#32168 EC23)
                return Ok(node(Function::PolyGamma, vec![n.clone(), z.clone()]));
            }
            if q == Int::ONE {
                let p: u64 = u64::try_from(&p).map_err(|_| not_ported("a huge harmonic number"))?;
                let h: Rat = crate::functions::combinatorial::exact::harmonic(p - 1, 1)?;
                return sub(&number(numer(&h), denom(&h))?, &Basic::euler_gamma());
            }
            if q <= Int::from(6) {
                let (p, q) = (
                    i64::try_from(&p).map_err(|_| not_ported("a huge rational"))?,
                    i64::try_from(&q).unwrap_or(6),
                );
                return digamma_rational(z, p, q);
            }
        }
        return Ok(node(Function::PolyGamma, vec![n.clone(), z.clone()]));
    }
    if is_true(n, Predicate::integer) && is_true(n, Predicate::nonnegative) {
        let integral: bool = integer_value(z).is_some();
        if integral || *z == Basic::half() {
            use super::zeta_functions::zeta;
            let n1: Basic = add(&[n.clone(), Basic::one()])?;
            let sign: Basic = pow(&Basic::negative_one(), &n1)?;
            if integral {
                return mul(&[sign, factorial(n)?, zeta(&n1, Some(z))?]);
            }
            let factor: Basic = sub(&pow(&int(2), &n1)?, &Basic::one())?;
            return mul(&[sign, factorial(n)?, factor, zeta(&n1, None)?]);
        }
    }
    Ok(node(Function::PolyGamma, vec![n.clone(), z.clone()]))
}

/// The evaluating function of the heads of the module.
pub fn gamma_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(gamma_function_rules(f, args)?)
}

/// The rules of [`gamma_function`] (`eval`).
fn gamma_function_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    match f {
        Function::Gamma => gamma_eval(&args[0]),
        Function::LogGamma => loggamma_eval(&args[0]),
        Function::PolyGamma => polygamma_eval(&args[0], &args[1]),
        Function::DiGamma => polygamma(&Basic::zero(), &args[0]),
        _ => polygamma(&Basic::one(), &args[0]),
    }
}

/// Whether `f` is a head of the module.
pub fn is_gamma_function(f: Function) -> bool {
    matches!(
        f,
        Function::Gamma | Function::LogGamma | Function::PolyGamma | Function::DiGamma | Function::TriGamma
    )
}

pub fn gamma(z: &Basic) -> PolyResult<Basic> {
    gamma_function(Function::Gamma, std::slice::from_ref(z))
}

pub fn loggamma(z: &Basic) -> PolyResult<Basic> {
    gamma_function(Function::LogGamma, std::slice::from_ref(z))
}

pub fn polygamma(n: &Basic, z: &Basic) -> PolyResult<Basic> {
    gamma_function(Function::PolyGamma, &[n.clone(), z.clone()])
}

pub fn digamma(z: &Basic) -> PolyResult<Basic> {
    gamma_function(Function::DiGamma, std::slice::from_ref(z))
}

pub fn trigamma(z: &Basic) -> PolyResult<Basic> {
    gamma_function(Function::TriGamma, std::slice::from_ref(z))
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn gamma_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
    match f {
        Function::Gamma => mul(&[gamma(&args[0])?, polygamma(&Basic::zero(), &args[0])?]),
        Function::LogGamma => polygamma(&Basic::zero(), &args[0]),
        Function::PolyGamma => {
            if argindex == 2 {
                return polygamma(&add(&[args[0].clone(), Basic::one()])?, &args[1]);
            }
            // DefinedFunction.fdiff: a Derivative, or a Subs of one
            crate::functions::special::hyper::default_fdiff(e, argindex)
        }
        Function::DiGamma => polygamma(&Basic::one(), &args[0]),
        _ => polygamma(&int(2), &args[0]),
    }
}

/// Whether `z` is known to be off the cut of `loggamma`, `lowergamma` and
/// `uppergamma` and no branch point (`_off_negative_axis`).
fn off_negative_axis(z: &Basic) -> bool {
    is(z, Predicate::extended_nonpositive) == Some(false)
        || (is(z, Predicate::extended_real) == Some(false) && is(z, Predicate::infinite) != Some(true))
}

/// The conjugate (`_eval_conjugate`); `None` for the default rule.
pub fn gamma_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    let z: &Basic = &e.args()[0];
    match f {
        Function::Gamma => Ok(Some(gamma(&conjugate(z)?)?)),
        Function::LogGamma => {
            // (not SymPy's loggamma(conjugate(z)) for every z but 0 and -oo: on the cut, the negative axis,
            // conjugate(loggamma(-1/2)) was loggamma(-1/2) = 1.27 - 3.14*I)
            if !off_negative_axis(z) {
                return Ok(None);
            }
            Ok(Some(loggamma(&conjugate(z)?)?))
        }
        _ => Ok(None),
    }
}

fn known(a: &Facts, p: Predicate) -> Option<bool> {
    a.get(&p).copied()
}

fn fuzzy_and(values: &[Option<bool>]) -> Option<bool> {
    if values.contains(&Some(false)) {
        return Some(false);
    }
    if values.iter().all(|v| *v == Some(true)) {
        return Some(true);
    }
    None
}

fn polygamma_facts(n: &Basic, z: &Basic) -> FactList {
    use Predicate as P;
    let (a, b) = (facts_of(n), facts_of(z));
    let mut facts: FactList = FactList::new();
    facts.set(P::commutative, true);
    if known(a, P::positive) == Some(true) && known(b, P::positive) == Some(true) {
        facts.set(P::real, true);
    }
    // (nonpositive: 0 is a pole as well)
    let pole: Option<bool> = fuzzy_and(&[known(b, P::nonpositive), known(b, P::integer)]);
    let complex: Option<bool> = fuzzy_and(&[known(b, P::complex), pole.map(|v| !v)]);
    if let Some(v) = complex {
        facts.set(P::complex, v);
    }
    if known(a, P::positive) == Some(true) {
        if known(a, P::odd) == Some(true) && known(b, P::real) == Some(true) && pole == Some(false) {
            // (SymPy: at the poles too)
            facts.set(P::positive, true);
            facts.set(P::negative, false);
        } else if known(a, P::even) == Some(true) && known(b, P::positive) == Some(true) {
            facts.set(P::positive, false);
            facts.set(P::negative, true);
        }
    }
    facts
}

/// The facts (`_eval_facts`).
pub fn gamma_facts(f: Function, args: &[Basic]) -> FactList {
    use Predicate as P;
    match f {
        Function::Gamma => {
            let x: &Basic = &args[0];
            let a: &Facts = facts_of(x);
            let mut facts: FactList = FactList::new();
            facts.set(P::commutative, true);
            // gamma has no zero (1/gamma is entire), and at its poles it is zoo
            facts.set(P::zero, false);
            let nonpositive_integer: bool =
                known(a, P::nonpositive) == Some(true) && known(a, P::integer) == Some(true);
            if nonpositive_integer || integer_valued(x).is_some_and(|v| v <= Int::ZERO) {
                facts.set(P::real, false);
            } else if known(a, P::positive) == Some(true) || known(a, P::noninteger) == Some(true) {
                facts.set(P::real, true);
            }
            if known(a, P::positive) == Some(true) {
                facts.set(P::positive, true);
            } else if known(a, P::noninteger) == Some(true) {
                let even: Option<bool> = crate::functions::elementary::integers::floor(x)
                    .ok()
                    .and_then(|fl| is(&fl, P::even));
                // an even floor gives a positive value on both sides of 0, an odd one a negative value on the
                // negative axis only (SymPy takes the parity for the sign: gamma(y + 1/2) of an odd y was not
                // positive, gamma(3/2) is; noon round, task AX1)
                if even == Some(true) {
                    facts.set(P::positive, true);
                    if known(a, P::finite) == Some(true) {
                        facts.set(P::negative, false);
                    }
                } else if even == Some(false) && known(a, P::negative) == Some(true) {
                    facts.set(P::positive, false);
                    if known(a, P::finite) == Some(true) {
                        // (not SymPy's, which leaves is_negative open: gamma has no real zero)
                        facts.set(P::negative, true);
                    }
                }
            }
            if !facts.contains(P::positive) {
                // not SymPy's: an argument known to lie between two consecutive integers which are not positive
                // (1 - d for a BoundedDummy d of (1, 2)): the sign of gamma there is the parity of the lower one
                if let Some((low, high)) = crate::core::assumptions::open_interval(x) {
                    let below: Int = crate::numbers::rat_ceil(&high) - Int::ONE;
                    if high <= Rat::ZERO && low >= crate::numbers::rat_from_int(&below) {
                        facts.set(P::real, true);
                        let even: bool = crate::numbers::mod_floor(&below, &Int::from(2)) == Int::ZERO;
                        facts.set(P::positive, even);
                        facts.set(P::negative, !even);
                    }
                }
            }
            facts
        }
        Function::LogGamma => {
            let a: &Facts = facts_of(&args[0]);
            let mut facts: FactList = FactList::new();
            facts.set(P::commutative, true);
            if known(a, P::positive) == Some(true) {
                facts.set(P::real, true);
            } else if known(a, P::nonpositive) == Some(true) {
                facts.set(P::real, false);
            }
            facts
        }
        Function::PolyGamma => polygamma_facts(&args[0], &args[1]),
        Function::DiGamma => polygamma_facts(&Basic::zero(), &args[0]),
        _ => polygamma_facts(&Basic::one(), &args[0]),
    }
}

/// The value (`numeric`).
pub fn gamma_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    match f {
        Function::Gamma => gamma_numeric::gamma(&values[0], prec),
        Function::LogGamma => gamma_numeric::loggamma(&values[0], prec),
        Function::PolyGamma => {
            let (nr, ni) = parts(&values[0]);
            if ni != Real::ZERO || nr.clone() != nr.floor() || nr < Real::ZERO {
                return None;
            }
            let m: u64 = nr.to_int().value().try_into().ok()?;
            gamma_numeric::polygamma(m, &values[1], prec)
        }
        Function::DiGamma => gamma_numeric::polygamma(0, &values[0], prec),
        _ => gamma_numeric::polygamma(1, &values[0], prec),
    }
}

// ---------------------------------------------------------------------
// the incomplete gammas and multigamma (the branch factors of polar
// arguments as Python takes them out)

fn range_to(e: &Basic) -> PolyResult<i64> {
    integer_value(e)
        .and_then(|v| i64::try_from(&v).ok())
        .filter(|v| v.abs() <= 10_000)
        .ok_or_else(|| crate::error::value_error(format!("an integer is expected, not {}", e)))
}

fn neg(e: &Basic) -> PolyResult<Basic> {
    mul(&[Basic::negative_one(), e.clone()])
}

fn div2(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    mul(&[a.clone(), pow(b, &Basic::negative_one())?])
}

/// `1` or `-1` for a positive or negative real part of `a`, `0` for none,
/// `None` when it is not known (`_real_part_sign`).
fn real_part_sign(a: &Basic) -> PolyResult<Option<i8>> {
    let part: Basic = crate::functions::elementary::complexes::re(a)?;
    Ok(if is_true(&part, Predicate::positive) {
        Some(1)
    } else if is_true(&part, Predicate::negative) {
        Some(-1)
    } else if is_true(&part, Predicate::zero) {
        Some(0)
    } else {
        None
    })
}

/// `lowergamma(a, 0)`: `z**a/a + ...` at `z = 0` is 0 for `re(a) > 0` and
/// infinite for `re(a) < 0` and at `a = 0` (SymPy has 0 for every `a`:
/// `lowergamma(-1/2, 0)`) (`_lower_at_zero`).
fn lower_at_zero(a: &Basic) -> PolyResult<Option<Basic>> {
    let side: Option<i8> = real_part_sign(a)?;
    if side == Some(1) {
        return Ok(Some(Basic::zero()));
    }
    Ok(if side == Some(-1) || is_true(a, Predicate::zero) {
        Some(Basic::zoo())
    } else {
        None
    })
}

fn lowergamma_eval(a: &Basic, x: &Basic) -> PolyResult<Basic> {
    use crate::functions::elementary::exponential::exp;
    use crate::functions::special::error_functions::erf;
    let one: Basic = Basic::one();
    let half: Basic = Basic::half();
    if is_true(x, Predicate::zero) {
        return Ok(lower_at_zero(a)?.unwrap_or_else(|| node(Function::LowerGamma, vec![a.clone(), x.clone()])));
    }
    let (bx, n) = crate::functions::elementary::polar::extract_branch_factor(x, false)?;
    if is_true(a, Predicate::integer) && is_true(a, Predicate::positive) {
        let nx: Basic = crate::core::function::unpolarify(x)?;
        if nx != *x {
            return lowergamma(a, &nx);
        }
    } else if is_true(a, Predicate::integer) && is_true(a, Predicate::nonpositive) {
        if n != Basic::zero() {
            let minus_a: Basic = mul(&[Basic::negative_one(), a.clone()])?;
            let top: Basic = mul(&[
                int(2),
                Basic::pi(),
                Basic::imaginary_unit(),
                n,
                pow(&Basic::negative_one(), &minus_a)?,
            ])?;
            return add(&[
                crate::core::mul::div(&top, &crate::functions::combinatorial::factorials::factorial(&minus_a)?)?,
                lowergamma(a, &bx)?,
            ]);
        }
        if crate::core::assumptions::is_number(x) && crate::core::expr::is(x, Predicate::zero) == Some(false) {
            // not SymPy's: a pole, the term x**0/0 of the series (0*lowergamma(0, 1) was 0, the value of E*(a -
            // 1)*lowergamma(a - 1, 1) in the sum of 1/RisingFactorial(a, k) from 0 to n at a = 1; SymPy leaves
            // lowergamma(0, 1) and evaluates it to +inf numerically)
            return Ok(Basic::zoo());
        }
    } else if n != Basic::zero() {
        let phase: Basic = exp(&mul(&[int(2), Basic::pi(), Basic::imaginary_unit(), n, a.clone()])?)?;
        return mul(&[phase, lowergamma(a, &bx)?]);
    }
    if let Some(r) = a.as_rational() {
        let (p, q) = (numer(r), denom(r));
        if *a == one {
            return sub(&one, &exp(&neg(x)?)?);
        }
        if *a == half {
            return mul(&[sqrt_pi()?, erf(&pow(x, &half)?)?]);
        }
        if q == Int::ONE || q == Int::from(2) {
            let b: Basic = sub(a, &one)?;
            if is_true(&b, Predicate::positive) {
                if q == Int::ONE {
                    let mut terms: Vec<Basic> = Vec::new();
                    for k in 0..range_to(&Basic::integer(p.clone()))? {
                        terms.push(div2(&pow(x, &int(k))?, &factorial(&int(k))?)?);
                    }
                    let fb: Basic = factorial(&b)?;
                    return sub(&fb, &mul(&[exp(&neg(x)?)?, fb.clone(), add(&terms)?])?);
                }
                let mut terms: Vec<Basic> = Vec::new();
                for k in 1..range_to(&add(&[a.clone(), half.clone()])?)? {
                    terms.push(div2(
                        &pow(x, &sub(&int(k), &half)?)?,
                        &gamma(&add(&[half.clone(), int(k)])?)?,
                    )?);
                }
                let inner: Basic = sub(
                    &div2(&lowergamma(&half, x)?, &sqrt_pi()?)?,
                    &mul(&[exp(&neg(x)?)?, add(&terms)?])?,
                )?;
                return mul(&[gamma(a)?, inner]);
            }
            if q != Int::ONE {
                let mut terms: Vec<Basic> = Vec::new();
                let upper: i64 = range_to(&sub(&Basic::rational(Int::from(3), Int::from(2))?, a)?)?;
                for k in 1..upper {
                    let top: Basic = mul(&[pow(x, &add(&[int(k), sub(a, &one)?])?)?, gamma(a)?])?;
                    terms.push(div2(&top, &gamma(&add(&[a.clone(), int(k)])?)?)?);
                }
                let first: Basic = div2(
                    &mul(&[
                        pow(&Basic::negative_one(), &sub(&half, a)?)?,
                        Basic::pi(),
                        erf(&pow(x, &half)?)?,
                    ])?,
                    &gamma(&sub(&one, a)?)?,
                )?;
                return add(&[first, mul(&[exp(&neg(x)?)?, add(&terms)?])?]);
            }
        }
    }
    Ok(node(Function::LowerGamma, vec![a.clone(), x.clone()]))
}

fn uppergamma_eval(a: &Basic, z: &Basic) -> PolyResult<Basic> {
    use crate::functions::elementary::complexes::re;
    use crate::functions::elementary::exponential::exp;
    use crate::functions::special::error_functions::{erfc, integral_function};
    let one: Basic = Basic::one();
    let half: Basic = Basic::half();
    let minus_z: Basic = neg(z)?;
    let ei = |w: &Basic| integral_function(Function::Ei, std::slice::from_ref(w));
    let polar: bool = z
        .preorder()
        .iter()
        .any(|n| n.is_function(Function::ExpPolar) || n.is_function(Function::PolarLift));
    match z.head() {
        Head::NaN => return Ok(Basic::nan()),
        Head::Infinity => return Ok(Basic::zero()),
        _ => {}
    }
    if z.as_rational().is_some_and(|v| v.is_zero()) && is_true(&re(a)?, Predicate::positive) {
        return gamma(a);
    }
    let (bz, n) = crate::functions::elementary::polar::extract_branch_factor(z, false)?;
    if is_true(a, Predicate::integer) && is_true(a, Predicate::positive) {
        let nx: Basic = crate::core::function::unpolarify(z)?;
        if nx != *z {
            return uppergamma(a, &nx);
        }
    } else if is_true(a, Predicate::integer) && is_true(a, Predicate::nonpositive) {
        if n != Basic::zero() {
            let minus_a: Basic = mul(&[Basic::negative_one(), a.clone()])?;
            let top: Basic = mul(&[
                int(-2),
                Basic::pi(),
                Basic::imaginary_unit(),
                n,
                pow(&Basic::negative_one(), &minus_a)?,
            ])?;
            return add(&[
                crate::core::mul::div(&top, &crate::functions::combinatorial::factorials::factorial(&minus_a)?)?,
                uppergamma(a, &bz)?,
            ]);
        }
    } else if n != Basic::zero() {
        let branch: Basic = crate::functions::elementary::exponential::exp(&mul(&[
            int(2),
            Basic::pi(),
            Basic::imaginary_unit(),
            n,
            a.clone(),
        ])?)?;
        return add(&[
            mul(&[gamma(a)?, sub(&Basic::one(), &branch)?])?,
            mul(&[branch, uppergamma(a, &bz)?])?,
        ]);
    }
    if let Some(r) = a.as_rational() {
        let (p, q) = (numer(r), denom(r));
        if p == Int::ZERO && is_true(z, Predicate::positive) && !polar {
            return neg(&ei(&minus_z)?);
        }
        if *a == one {
            return exp(&minus_z);
        }
        if *a == half {
            return mul(&[sqrt_pi()?, erfc(&pow(z, &half)?)?]);
        }
        if q == Int::ONE || q == Int::from(2) {
            let b: Basic = sub(a, &one)?;
            if is_true(&b, Predicate::positive) {
                if q == Int::ONE {
                    let mut terms: Vec<Basic> = Vec::new();
                    for k in 0..range_to(&Basic::integer(p.clone()))? {
                        terms.push(div2(&pow(z, &int(k))?, &factorial(&int(k))?)?);
                    }
                    return mul(&[exp(&minus_z)?, factorial(&b)?, add(&terms)?]);
                }
                let mut terms: Vec<Basic> = Vec::new();
                for k in 0..range_to(&sub(a, &half)?)? {
                    let top: Basic = mul(&[
                        gamma(&sub(&Basic::rational(Int::from(-1), Int::from(2))?, &int(k))?)?,
                        pow(&minus_z, &int(k))?,
                    ])?;
                    terms.push(div2(&top, &gamma(&sub(&one, a)?)?)?);
                }
                let sign: Basic = pow(
                    &Basic::negative_one(),
                    &sub(a, &Basic::rational(Int::from(3), Int::from(2))?)?,
                )?;
                return add(&[
                    mul(&[gamma(a)?, erfc(&pow(z, &half)?)?])?,
                    mul(&[sign, exp(&minus_z)?, pow(z, &half)?, add(&terms)?])?,
                ]);
            }
            if integer_value(&b).is_some() {
                let order: Basic = neg(&b)?;
                let e: Basic = integral_function(Function::Expint, &[order, z.clone()])?;
                return mul(&[
                    e,
                    pow(&crate::core::function::unpolarify(z)?, &add(&[b.clone(), one.clone()])?)?,
                ]);
            }
            if q != Int::ONE {
                let mut terms: Vec<Basic> = Vec::new();
                for k in 0..range_to(&sub(&half, a)?)? {
                    let top: Basic = mul(&[pow(z, &int(k))?, gamma(a)?])?;
                    terms.push(div2(&top, &gamma(&add(&[a.clone(), int(k + 1)])?)?)?);
                }
                let first: Basic = div2(
                    &mul(&[
                        pow(&Basic::negative_one(), &sub(&half, a)?)?,
                        Basic::pi(),
                        erfc(&pow(z, &half)?)?,
                    ])?,
                    &gamma(&sub(&one, a)?)?,
                )?;
                return sub(&first, &mul(&[pow(z, a)?, exp(&minus_z)?, add(&terms)?])?);
            }
        }
    }
    if is_true(a, Predicate::zero) && is_true(z, Predicate::positive) && !polar {
        return neg(&ei(&minus_z)?);
    }
    if is_true(z, Predicate::zero) && is_true(&re(a)?, Predicate::positive) {
        return gamma(a);
    }
    Ok(node(Function::UpperGamma, vec![a.clone(), z.clone()]))
}

fn multigamma_eval(x: &Basic, p: &Basic) -> PolyResult<Basic> {
    if crate::core::expr::is_false(p, Predicate::positive) || crate::core::expr::is_false(p, Predicate::integer) {
        return Err(crate::error::value_error(
            "Order parameter p must be positive integer.".to_string(),
        ));
    }
    let Some(order) = integer_value(p).filter(|_| p.as_rational().is_some()) else {
        return Ok(node(Function::MultiGamma, vec![x.clone(), p.clone()]));
    };
    let order: i64 = i64::try_from(&order).map_err(|_| not_ported("a huge multigamma order"))?;
    if order > 10_000 {
        return Err(not_ported("a huge multigamma order"));
    }
    let mut factors: Vec<Basic> = vec![pow(
        &Basic::pi(),
        &div2(&mul(&[p.clone(), sub(p, &Basic::one())?])?, &int(4))?,
    )?];
    for k in 1..=order {
        factors.push(gamma(&add(&[
            x.clone(),
            div2(&sub(&Basic::one(), &int(k))?, &int(2))?,
        ])?)?);
    }
    mul(&factors)
}

/// The incomplete gammas and multigamma.
pub fn is_incomplete_gamma(f: Function) -> bool {
    matches!(f, Function::LowerGamma | Function::UpperGamma | Function::MultiGamma)
}

/// The evaluating function of the incomplete gammas and multigamma.
pub fn incomplete_gamma(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(incomplete_gamma_rules(f, args)?)
}

/// The rules of [`incomplete_gamma`] (`eval`).
fn incomplete_gamma_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    match f {
        Function::LowerGamma => lowergamma_eval(&args[0], &args[1]),
        Function::UpperGamma => uppergamma_eval(&args[0], &args[1]),
        _ => multigamma_eval(&args[0], &args[1]),
    }
}

pub fn lowergamma(a: &Basic, x: &Basic) -> PolyResult<Basic> {
    incomplete_gamma(Function::LowerGamma, &[a.clone(), x.clone()])
}

pub fn uppergamma(a: &Basic, z: &Basic) -> PolyResult<Basic> {
    incomplete_gamma(Function::UpperGamma, &[a.clone(), z.clone()])
}

pub fn multigamma(x: &Basic, p: &Basic) -> PolyResult<Basic> {
    incomplete_gamma(Function::MultiGamma, &[x.clone(), p.clone()])
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn incomplete_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::functions::elementary::exponential::exp;
    let args: &[Basic] = e.args();
    match (f, argindex) {
        (Function::LowerGamma, 2) | (Function::UpperGamma, 2) => {
            let (a, z) = (&args[0], &args[1]);
            let value: Basic = mul(&[exp(&neg(z)?)?, pow(z, &sub(a, &Basic::one())?)?])?;
            if f == Function::UpperGamma {
                neg(&value)
            } else {
                Ok(value)
            }
        }
        (Function::LowerGamma, 1) | (Function::UpperGamma, 1) => {
            // gamma(a)*digamma(a) - log(z)*uppergamma(a, z) - G, and
            // uppergamma(a, z)*log(z) + G, G = meijerg([], [1, 1], [0, 0, a], [], z)
            let (a, z) = (&args[0], &args[1]);
            let (one, zero) = (Basic::one(), Basic::zero());
            let g: Basic = crate::functions::special::hyper::meijerg(
                &[],
                &[one.clone(), one],
                &[zero.clone(), zero, a.clone()],
                &[],
                z,
            )?;
            let log_z: Basic = crate::functions::apply_function(Function::Log, std::slice::from_ref(z))?;
            if f == Function::UpperGamma {
                return crate::core::add::add(&[mul(&[uppergamma(a, z)?, log_z])?, g]);
            }
            let digamma: Basic = crate::functions::apply_function(Function::DiGamma, std::slice::from_ref(a))?;
            let first: Basic = sub(&mul(&[gamma(a)?, digamma])?, &mul(&[log_z, uppergamma(a, z)?])?)?;
            sub(&first, &g)
        }
        // DefinedFunction.fdiff: a Derivative, or a Subs of one
        _ => crate::functions::special::hyper::default_fdiff(e, argindex),
    }
}

/// The conjugate (`_eval_conjugate`); `None` for no rule.
pub fn incomplete_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    let (a, x) = (&e.args()[0], &e.args()[1]);
    match f {
        Function::MultiGamma => Ok(Some(multigamma(&conjugate(a)?, x)?)),
        _ => {
            if !off_negative_axis(x) {
                return Ok(None);
            }
            Ok(Some(incomplete_gamma(f, &[conjugate(a)?, conjugate(x)?])?))
        }
    }
}

/// The facts (`_eval_facts`).
pub fn incomplete_facts(f: Function, args: &[Basic]) -> FactList {
    use crate::core::logic::truth;
    use crate::core::relational::{ge, gt, le};
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    match f {
        Function::LowerGamma => {
            if facts_of(&args[1]).get(&Predicate::zero) == Some(&true)
                && real_part_sign(&args[0]).is_ok_and(|side| side == Some(1))
            {
                facts.set(Predicate::zero, true);
            }
        }
        Function::MultiGamma => {
            let (x, p) = (&args[0], &args[1]);
            let Ok(y) = mul(&[int(2), x.clone()]) else { return facts };
            let Ok(p1) = sub(p, &Basic::one()) else { return facts };
            if crate::core::expr::is_false(&y, Predicate::extended_real)
                || crate::core::expr::is_false(&p1, Predicate::extended_real)
            {
                // no comparison with zoo or a non-real order (issue #78: the
                // limits of multigamma(1/X, a) at X = 0)
                return facts;
            }
            let integral: bool = is_true(&y, Predicate::integer) || integer_value(&y).is_some();
            let below: bool = le(&y, &p1).ok().and_then(|r| truth(&r)) == Some(true);
            let pole_of_gamma: bool = is_true(x, Predicate::integer) && is_true(x, Predicate::nonpositive);
            if pole_of_gamma
                || (integral && below && ge(p, &int(2)).ok().and_then(|r| truth(&r)) == Some(true))
            {
                // a pole: of the factor gamma(x), or for p >= 2 where the p consecutive integers 2*x + 1 - j,
                // j = 1, ..., p, reach down to 2*x + 1 - p <= 0 and so take an even value <= 0 (not SymPy's
                // False for p = 1 too: multigamma(-1/2, 1) is gamma(-1/2) = -2*sqrt(pi); noon round, task AX1)
                facts.set(Predicate::real, false);
            } else if gt(&y, &p1).ok().and_then(|r| truth(&r)) == Some(true) || is_true(&y, Predicate::noninteger) {
                facts.set(Predicate::real, true);
            }
        }
        _ => {}
    }
    facts
}

/// The value (`numeric`).
pub fn incomplete_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    match f {
        Function::LowerGamma => gamma_numeric::lower_gamma(&values[0], &values[1], prec),
        Function::UpperGamma => gamma_numeric::upper_gamma(&values[0], &values[1], prec),
        _ => None,
    }
}

/// The number `c` of a point `c*oo` (`1` for `oo`, `-1` for `-oo`); `None`
/// for another point (`infinite_direction`).
pub fn infinite_direction(point: &Basic) -> PolyResult<Option<Basic>> {
    match point.head() {
        Head::Infinity => return Ok(Some(Basic::one())),
        Head::NegativeInfinity => return Ok(Some(int(-1))),
        Head::Mul => {}
        _ => return Ok(None),
    }
    let is_infinite = |f: &Basic| matches!(f.head(), Head::Infinity | Head::NegativeInfinity);
    let infinite: Vec<&Basic> = point.args().iter().filter(|f| is_infinite(f)).collect();
    let [the_infinite] = infinite.as_slice() else {
        return Ok(None);
    };
    let mut c: Basic = Basic::one();
    for f in point.args() {
        if f.is_function(Function::Sign) && is(&f.args()[0], Predicate::zero) == Some(false) {
            // (sign(u) is u divided by its modulus: the direction of oo*sign(1 + I) is 1 + I)
            c = mul(&[c, f.args()[0].clone()])?;
        } else if !is_infinite(f) {
            c = mul(&[c, f.clone()])?;
        }
    }
    if matches!(the_infinite.head(), Head::NegativeInfinity) {
        c = mul(&[int(-1), c])?;
    }
    if !is_number(&c) || is(&c, Predicate::zero) != Some(false) || is(&c, Predicate::finite) != Some(true) {
        return Ok(None);
    }
    Ok(Some(c))
}

/// Whether `point` is `c*oo` with `|arg(c)| < angle*pi`, `angle` the
/// rational number `(p, q)` (`<=` with `closed`: an exact boundary, `arg(c) =
/// angle*pi` proved, is inside then, a numerical one outside)
/// (`within_sector`).
pub fn within_sector(point: &Basic, angle: (i64, i64), closed: bool) -> PolyResult<bool> {
    const PREC: usize = 60;
    let Some(c) = infinite_direction(point)? else {
        return Ok(false);
    };
    if is_true(&c, Predicate::positive) {
        return Ok(true);
    }
    let Some(value) = crate::core::evalf::numeric_value(&c, PREC) else {
        return Ok(false);
    };
    // (no argument at zero)
    let Some(found) =
        crate::functions::elementary::argument::argument_value(Function::Arg, std::slice::from_ref(&value), PREC)
    else {
        return Ok(false);
    };
    if closed {
        let size: Basic =
            crate::functions::elementary::complexes::abs_(&crate::functions::elementary::argument::arg(&c)?)?;
        let bound: Basic = mul(&[number(Int::from(angle.0), Int::from(angle.1))?, Basic::pi()])?;
        let edge: Basic = crate::core::function::expand_method(&sub(&size, &bound)?)?;
        if is_true(&edge, Predicate::zero) {
            return Ok(true);
        }
    }
    let (size, _) = parts(&found);
    let size: f64 = size.to_f64().value().abs();
    Ok(size < angle.0 as f64 / angle.1 as f64 * std::f64::consts::PI - 1e-12)
}

/// Whether `point` is `oo` or `c*oo` with a number `c` off the negative real
/// axis (the directions of Stirling's series) (`_stirling_ray`).
pub fn stirling_ray(point: &Basic) -> PolyResult<bool> {
    within_sector(point, (1, 1), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sector_of_a_direction() {
        let c: Basic = add(&[Basic::one(), Basic::imaginary_unit()]).expect("1 + I");
        let sign: Basic = node(Function::Sign, vec![c.clone()]);
        let point: Basic = Basic::new(Head::Mul, vec![Basic::atom(Head::Infinity), sign]);
        assert_eq!(infinite_direction(&point), Ok(Some(c)));
        assert_eq!(within_sector(&point, (3, 4), false), Ok(true));
        assert_eq!(within_sector(&point, (1, 4), false), Ok(false));
        assert_eq!(within_sector(&point, (1, 4), true), Ok(true));
        assert_eq!(stirling_ray(&Basic::negative_oo()), Ok(false));
        assert_eq!(stirling_ray(&Basic::one()), Ok(false));
    }
}
