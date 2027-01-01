//! Port of `sympy_extras/integrals/_evalf.py` (SymPy's `evalf_integral`):
//! the value of a definite integral by tanh-sinh quadrature
//! ([`crate::integrals::quadrature`]) on a subdivision of the range with
//! the kinks of the integrand, the working precision raised until the
//! accuracy is reached and two values agree. Unlike SymPy, the accuracy is
//! relative to each part of the value (SymPy takes mpmath's absolute error
//! for a relative accuracy, sympy/sympy#32168 EB1), each part integrated on
//! its own with the integrand scaled to a value of about 1. The integrand is evaluated
//! by `numeric_value` with its variable bound to the node
//! ([`bound_value`]), which also gives the branches of a `Piecewise` and
//! the inner integrals (the role of `_numeric_function`).

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::HashMap;

use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::evalf::{complex, numeric_value, parts, real_int, Complex, Real};
use crate::integrals::quadrature::{modulus, quad, quad_to_degree, Point, Rule, Value};
use crate::numbers::{Int, Rat};

thread_local! {
    static BINDINGS: RefCell<Vec<(Basic, Complex)>> = const { RefCell::new(Vec::new()) };
}

/// The value bound to a symbol by an enclosing quadrature.
pub fn bound_value(s: &Basic) -> Option<Complex> {
    BINDINGS.with(|b| b.borrow().iter().rev().find(|(k, _)| k == s).map(|(_, v)| v.clone()))
}

/// Whether `e` depends on a variable bound by a quadrature (a `Piecewise`
/// of the integrand gets its numerical rule).
pub fn binding_active(e: &Basic) -> bool {
    BINDINGS.with(|b| {
        let bound = b.borrow();
        !bound.is_empty() && e.free_symbols().iter().any(|s| bound.iter().any(|(k, _)| k == s))
    })
}

/// `e` at `x = z` (`_numeric_function(e, x)(z)`). At a real node where an
/// exponential would leave the exponents of dashu's floats (its infinity
/// panics in the next operation) the value is found through logarithms.
pub fn value_at(e: &Basic, x: &Basic, z: Complex, prec: usize) -> Option<Complex> {
    let (t, im) = parts(&z);
    // (below 8 only an exponential of an exponential or of a high power is too large)
    if !is_zero(&im) || fastlog(&t) <= 3 || exponentials_fit(e, x, &t) {
        return plain_value_at(e, x, z, prec);
    }
    match far_value(e, x, &t, prec) {
        Some(Far::Plain(v)) => Some(complex(v, Real::ZERO)),
        _ => None,
    }
}

fn plain_value_at(e: &Basic, x: &Basic, z: Complex, prec: usize) -> Option<Complex> {
    BINDINGS.with(|b| b.borrow_mut().push((x.clone(), z)));
    let found: Option<Complex> = numeric_value(e, prec);
    BINDINGS.with(|b| b.borrow_mut().pop());
    found
}

/// The bits of an argument whose exponential dashu can hold (its
/// exponents have 63 bits).
const EXPONENT_BITS: i64 = 55;

/// Whether the exponential, hyperbolic and trigonometric functions of `e`
/// have arguments at `x = t` whose exponentials are floats.
fn exponentials_fit(e: &Basic, x: &Basic, t: &Real) -> bool {
    if e.args().is_empty() {
        return true;
    }
    // the inner ones first: an argument is evaluated when its own exponentials fit
    e.args().iter().all(|a| !a.has(x) || exponentials_fit(a, x, t)) && {
        let Some((argument, real_part)) = exponent_of(e) else {
            return true;
        };
        if !argument.has(x) {
            return true;
        }
        match plain_value_at(argument, x, complex(t.clone(), Real::ZERO), 64) {
            None => true,
            Some(v) => {
                let (re, im) = parts(&v);
                let size: &Real = if real_part { &re } else { &im };
                size.repr().is_finite() && fastlog(size) < EXPONENT_BITS
            }
        }
    }
}

/// The argument whose real part (`true`) or imaginary part is an exponent
/// of the value of the node `e`.
fn exponent_of(e: &Basic) -> Option<(&Basic, bool)> {
    match e.head() {
        Head::Pow if matches!(e.args()[0].head(), Head::Exp1) => Some((&e.args()[1], true)),
        Head::Function(
            Function::Exp
            | Function::Sinh
            | Function::Cosh
            | Function::Tanh
            | Function::Coth
            | Function::Sech
            | Function::Csch,
        ) => Some((&e.args()[0], true)),
        Head::Function(
            Function::Sin | Function::Cos | Function::Tan | Function::Cot | Function::Sec | Function::Csc,
        ) => Some((&e.args()[0], false)),
        _ => None,
    }
}

/// A value, the exponent of its float possibly beyond a machine word
/// (mpmath's are unbounded): `exp(2**70)` is kept by its logarithm.
enum Far {
    Plain(Real),
    /// A value of modulus `exp(log)`: positive, negative or (`None`) not
    /// real, its argument not kept.
    Scaled {
        negative: Option<bool>,
        log: Real,
    },
}

/// Whether the value of `e` at `x = t` is known to be beyond every float:
/// the integrand does not decrease, and no quadrature is trusted (the
/// Python has huge values there which do not agree).
pub fn diverges_at(e: &Basic, x: &Basic, t: &Real, prec: usize) -> bool {
    matches!(far_value(e, x, t, prec), Some(Far::Scaled { log, .. }) if log > real(1 << 20, prec))
}

/// `e` at `x = t`: a value below `exp(-2**20)/t**4` is 0 next to every
/// weight of the rules.
fn far_value(e: &Basic, x: &Basic, t: &Real, prec: usize) -> Option<Far> {
    let found: Far = far(e, x, t, prec)?;
    if let Far::Scaled { log, .. } = &found {
        let size: Real = abs(t) + real(1, prec);
        if *log < -(real(1 << 20, prec) + real(4, prec) * size.ln()) {
            return Some(Far::Plain(Real::ZERO));
        }
    }
    Some(found)
}

fn abs(r: &Real) -> Real {
    if *r < Real::ZERO {
        -r.clone()
    } else {
        r.clone()
    }
}

/// The sign and the logarithm of the absolute value, `None` for 0.
fn sign_and_log(v: &Far, prec: usize) -> Option<(Option<bool>, Real)> {
    match v {
        Far::Plain(r) if is_zero(r) => None,
        Far::Plain(r) => Some((Some(*r < Real::ZERO), abs(r).with_precision(prec).value().ln())),
        Far::Scaled { negative, log } => Some((*negative, log.clone())),
    }
}

fn plain_far(e: &Basic, x: &Basic, t: &Real, prec: usize) -> Option<Far> {
    let (re, im) = parts(&plain_value_at(e, x, complex(t.clone(), Real::ZERO), prec)?);
    if !re.repr().is_finite() || !im.repr().is_finite() {
        return None;
    }
    if is_zero(&im) {
        return Some(Far::Plain(re));
    }
    let square: Real = (&re * &re + &im * &im).with_precision(prec).value();
    Some(Far::Scaled {
        negative: None,
        log: square.ln() / real(2, prec),
    })
}

fn far(e: &Basic, x: &Basic, t: &Real, prec: usize) -> Option<Far> {
    if exponentials_fit(e, x, t) {
        return plain_far(e, x, t, prec);
    }
    let args: &[Basic] = e.args();
    match e.head() {
        Head::Mul => {
            let mut sign: Option<bool> = Some(false);
            let mut log: Real = real(0, prec);
            let mut vanishes: bool = false;
            for a in args {
                match sign_and_log(&far(a, x, t, prec)?, prec) {
                    None => vanishes = true,
                    Some((s, l)) => {
                        sign = sign.zip(s).map(|(a, b)| a ^ b);
                        log += l;
                    }
                }
            }
            Some(if vanishes {
                Far::Plain(Real::ZERO)
            } else {
                Far::Scaled { negative: sign, log }
            })
        }
        Head::Add => {
            // the largest term, the others below its last bit
            let mut terms: Vec<(Option<bool>, Real)> = Vec::new();
            for a in args {
                terms.extend(sign_and_log(&far(a, x, t, prec)?, prec));
            }
            let mut at: usize = 0;
            for (i, (_, l)) in terms.iter().enumerate() {
                if *l > terms[at].1 {
                    at = i;
                }
            }
            let (negative, log) = terms.get(at)?.clone();
            let below: Real = &log - real(prec as i64 + 64, prec);
            if terms.iter().enumerate().any(|(i, (_, l))| i != at && *l > below) {
                return None;
            }
            Some(Far::Scaled { negative, log })
        }
        Head::Pow if matches!(args[0].head(), Head::Exp1) => far_exp(&args[1], x, t, prec),
        Head::Function(Function::Exp) => far_exp(&args[0], x, t, prec),
        Head::Pow => {
            let n: &Rat = args[1].as_rational()?;
            let Some((negative, log)) = sign_and_log(&far(&args[0], x, t, prec)?, prec) else {
                // a base which vanishes: 0**n, infinite for a negative n
                return (*n > Rat::ZERO).then_some(Far::Plain(Real::ZERO));
            };
            let whole: bool = n.is_int();
            let odd: bool = whole && (n.numerator() % Int::from(2)) != Int::ZERO;
            Some(Far::Scaled {
                negative: negative.and_then(|below| match below {
                    true if !whole => None,
                    below => Some(below && odd),
                }),
                log: log * crate::core::evalf::real_rat(n, prec),
            })
        }
        Head::Function(Function::Log) if args.len() == 1 => match far(&args[0], x, t, prec)? {
            Far::Scaled {
                negative: Some(false),
                log,
            } => Some(Far::Plain(log)),
            Far::Plain(v) => far_function(e, &v, prec),
            Far::Scaled { .. } => None,
        },
        Head::Function(f) if args.len() == 1 => {
            let v: Real = match far(&args[0], x, t, prec)? {
                Far::Plain(v) => v,
                Far::Scaled { .. } => return None,
            };
            let hyperbolic: bool = matches!(
                f,
                Function::Sinh | Function::Cosh | Function::Tanh | Function::Coth | Function::Sech | Function::Csch
            );
            if !hyperbolic || fastlog(&v) < EXPONENT_BITS {
                return far_function(e, &v, prec);
            }
            // the exponential of the absolute value alone
            let below: bool = v < Real::ZERO;
            let log: Real = abs(&v) - real(2, prec).ln();
            Some(match f {
                Function::Cosh => Far::Scaled {
                    negative: Some(false),
                    log,
                },
                Function::Sinh => Far::Scaled {
                    negative: Some(below),
                    log,
                },
                Function::Sech => Far::Scaled {
                    negative: Some(false),
                    log: -log,
                },
                Function::Csch => Far::Scaled {
                    negative: Some(below),
                    log: -log,
                },
                _ => Far::Plain(real(if below { -1 } else { 1 }, prec)),
            })
        }
        _ => None,
    }
}

/// The function of one argument `e` at the value `v` of its argument.
fn far_function(e: &Basic, v: &Real, prec: usize) -> Option<Far> {
    let u: Basic = crate::core::symbol::Dummy::new("u", &[]).0;
    plain_far(&Basic::new(e.head().clone(), vec![u.clone()]), &u, v, prec)
}

/// `exp(argument)` at `x = t`.
fn far_exp(argument: &Basic, x: &Basic, t: &Real, prec: usize) -> Option<Far> {
    if exponentials_fit(argument, x, t) {
        let (re, im) = parts(&plain_value_at(argument, x, complex(t.clone(), Real::ZERO), prec)?);
        return (re.repr().is_finite() && im.repr().is_finite()).then(|| Far::Scaled {
            negative: is_zero(&im).then_some(false),
            log: re,
        });
    }
    match far(argument, x, t, prec)? {
        Far::Plain(log) => Some(Far::Scaled {
            negative: Some(false),
            log,
        }),
        // exp(-exp(L)) for a large L
        Far::Scaled {
            negative: Some(true),
            log,
        } if log > real(40, prec) => Some(Far::Plain(Real::ZERO)),
        // exp(+-exp(-L)): 1 to the last bit
        Far::Scaled { log, .. } if log < real(-(prec as i64) - 64, prec) => Some(Far::Plain(real(1, prec))),
        Far::Scaled { .. } => None,
    }
}

const MINUS_INF: i64 = -1_000_000_000;

/// SymPy's `fastlog`: the exponent plus the bit count.
fn fastlog(x: &Real) -> i64 {
    use dashu_base::{BitTest, UnsignedAbs};
    let r = x.repr();
    if r.significand().is_zero() {
        return MINUS_INF;
    }
    r.exponent() as i64 + r.significand().unsigned_abs().bit_len() as i64
}

fn real(n: i64, p: usize) -> Real {
    real_int(&Int::from(n), p)
}

fn is_zero(r: &Real) -> bool {
    r.repr().significand().is_zero()
}

/// The exact rational of a binary float.
pub fn exact(r: &Real) -> Rat {
    let rep = r.repr();
    let sig: Int = rep.significand().clone();
    let e: isize = rep.exponent();
    if e >= 0 {
        Rat::from(sig << (e as usize))
    } else {
        Rat::from_parts(sig, dashu_int::UBig::ONE << ((-e) as usize))
    }
}

fn bound(e: &Basic, prec: usize) -> Option<Point> {
    match e.head() {
        Head::Infinity => return Some(Point::PosInf),
        Head::NegativeInfinity => return Some(Point::NegInf),
        _ => {}
    }
    let (re, im) = parts(&numeric_value(e, prec)?);
    if !is_zero(&im) {
        return None;
    }
    Some(Point::Finite(re))
}

fn finite(p: &Point) -> &Real {
    match p {
        Point::Finite(r) => r,
        _ => panic!("a finite point"),
    }
}

fn subdivision(lo: &Point, hi: &Point, p: usize) -> Vec<Point> {
    let f = |n: i64| Point::Finite(real(n, p));
    match (lo, hi) {
        (Point::NegInf, Point::PosInf) => {
            let mut out: Vec<Point> = vec![Point::NegInf];
            out.extend([-100, -10, -1, 0, 1, 10, 100].into_iter().map(f));
            out.push(Point::PosInf);
            out
        }
        (Point::Finite(a), Point::PosInf | Point::NegInf) => {
            let sign: i64 = if matches!(hi, Point::PosInf) { 1 } else { -1 };
            let mut out: Vec<Point> = vec![lo.clone()];
            out.extend(
                [1, 10, 100, 1000]
                    .into_iter()
                    .map(|d| Point::Finite(a + real(sign * d, p))),
            );
            out.push(hi.clone());
            out
        }
        (Point::PosInf | Point::NegInf, _) => {
            let mut out: Vec<Point> = subdivision(hi, lo, p);
            out.reverse();
            out
        }
        (Point::Finite(a), Point::Finite(b)) => {
            let span: Real = if b > a { b - a } else { a - b };
            let ceil: i64 = span.ceil().to_int().value().try_into().unwrap_or(i64::MAX);
            let pieces: i64 = ceil.min(100);
            if pieces <= 2 {
                return vec![lo.clone(), hi.clone()];
            }
            let mut out: Vec<Point> = (0..pieces)
                .map(|k| Point::Finite(a + (b - a) * real(k, p) / real(pieces, p)))
                .collect();
            out.push(hi.clone());
            out
        }
    }
}

fn kinks(f: &Basic, x: &Basic, prec: usize, lo: &Point, hi: &Point) -> Vec<Real> {
    let mut arguments: Vec<Basic> = Vec::new();
    let mut steps: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        match node.head() {
            Head::Function(Function::Floor | Function::Ceiling) => steps.push(node.args()[0].clone()),
            Head::Function(Function::Abs | Function::Sign | Function::Heaviside) => {
                arguments.push(node.args()[0].clone())
            }
            Head::Function(Function::Max | Function::Min) => {
                let items: &[Basic] = node.args();
                for w in items.windows(2) {
                    if let Ok(d) = crate::core::add::sub(&w[0], &w[1]) {
                        arguments.push(d);
                    }
                }
            }
            Head::Piecewise => {
                for c in node.preorder() {
                    if matches!(c.head(), Head::Relational(_)) {
                        if let Ok(d) = crate::core::add::sub(&c.args()[0], &c.args()[1]) {
                            arguments.push(d);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut points: Vec<Real> = Vec::new();
    let tagged = arguments
        .into_iter()
        .map(|u| (u, false))
        .chain(steps.into_iter().map(|u| (u, true)));
    for (u, step) in tagged {
        if !u.has(x) {
            continue;
        }
        let Ok(slope) = crate::core::function::derivative(&u, x) else {
            continue;
        };
        if slope.has(x) || !crate::core::assumptions::is_number(&slope) {
            continue;
        }
        let Ok(rest) = crate::core::subs::subs(&u, x, &Basic::zero()) else {
            continue;
        };
        let (Some(a), Some(b)) = (numeric_value(&slope, prec), numeric_value(&rest, prec)) else {
            continue;
        };
        let ((ar, ai), (br, bi)) = (parts(&a), parts(&b));
        if is_zero(&ar) && is_zero(&ai) || !is_zero(&ai) || !is_zero(&bi) {
            continue;
        }
        if !step {
            points.push(-(&br / &ar));
            continue;
        }
        if !(lo.is_finite() && hi.is_finite()) {
            continue;
        }
        let (e0, e1) = (&ar * finite(lo) + &br, &ar * finite(hi) + &br);
        let (e0, e1) = if e1 < e0 { (e1, e0) } else { (e0, e1) };
        if &e1 - &e0 > real(400, prec) {
            continue;
        }
        let first: i64 = e0.ceil().to_int().value().try_into().unwrap_or(0);
        let last: i64 = e1.floor().to_int().value().try_into().unwrap_or(-1);
        for n in first..=last {
            points.push((real(n, prec) - &br) / &ar);
        }
    }
    points
}

/// Whether `f` has a delta function of `x` (`DiracDelta`,
/// `SingularityFunction` of a negative order): a distribution, zero at every
/// point of the quadrature but one, whose integral the quadrature cannot see
/// (`x**3*DiracDelta(x - 2)` over `(0, 3)` was `0.0` for `8`,
/// sympy/sympy#17546) (`_integrand`).
fn has_delta(f: &Basic, x: &Basic) -> bool {
    use crate::core::assumptions::Predicate;
    f.preorder().iter().any(|node| match node.head() {
        Head::Function(Function::DiracDelta) => node.has(x),
        Head::Function(Function::SingularityFunction) => {
            node.has(x) && crate::core::expr::is(&node.args()[2], Predicate::nonnegative) != Some(true)
        }
        _ => false,
    })
}

/// The quadrature over the pieces between the `nodes` with its error
/// estimate (of degree at most `max_degree`, mpmath's own limit when
/// `None`); `None` when the integrand fails at a point or the value is not
/// finite (`_quadrature`).
fn quadrature(
    h: &mut dyn FnMut(&Real) -> Option<Value>,
    nodes: &[Point],
    prec: usize,
    max_degree: Option<usize>,
) -> Option<(Value, Real)> {
    let (value, error) = quad_to_degree(h, nodes, prec, Rule::TanhSinh, max_degree)?;
    (value.0.repr().is_finite() && value.1.repr().is_finite()).then(|| (value, abs(&error)))
}

/// The degree of the first, coarse quadrature, which estimates the size of
/// the value (its nodes are among those of the full quadrature).
const COARSE_DEGREE: usize = 3;

/// The bits by which the size of a part of the value may differ from 1
/// before its quadrature is done on the integrand scaled to about 1.
const SCALE_BITS: i64 = 4;

/// The exponent `m` by which a part of the value is scaled, `2**-m` times
/// the part being of about 1 (0 for a part near 1 or zero) (`_scale`).
fn scale(part: &Real) -> i64 {
    let m: i64 = fastlog(part);
    if m == MINUS_INF || m.abs() <= SCALE_BITS {
        0
    } else {
        m
    }
}

/// `x*2**k` (mpmath's `ldexp`).
fn ldexp(x: &Real, k: i64) -> Real {
    if k == 0 || is_zero(x) || !x.repr().is_finite() {
        return x.clone();
    }
    x.clone() << (k as isize)
}

/// The quadrature of the real (imaginary) part of `h` with its absolute
/// error estimate, the integrand scaled by a power of two to a value of
/// about 1, `guess` the size expected (mpmath stops at an absolute error
/// `2**-prec` and caps its estimate at 1: a value of `10**-30` was right to
/// five digits, one of `10**64` estimated its error to 1 whatever it was,
/// sympy/sympy#32168 EB1). The scale is corrected, at most twice, when the
/// value is not of the size guessed (`_part_quadrature`).
fn part_quadrature(
    h: &mut dyn FnMut(&Real) -> Option<Value>,
    nodes: &[Point],
    imaginary: bool,
    guess: &Real,
    prec: usize,
) -> Option<(Real, Real)> {
    let mut m: i64 = scale(guess);
    let mut found: Option<(Real, Real)> = None;
    for _ in 0..3 {
        let k: i64 = m;
        let mut scaled = |t: &Real| -> Option<Value> {
            let value: Value = h(t)?;
            let part: &Real = if imaginary { &value.1 } else { &value.0 };
            Some((ldexp(part, -k), real(0, prec + 20)))
        };
        let (value, error) = quadrature(&mut scaled, nodes, prec, None)?;
        let part: Real = ldexp(&value.0, k);
        m = scale(&part);
        found = Some((part, ldexp(&error, k)));
        if m == k {
            break;
        }
    }
    found
}

/// `do_integral`: the value at `prec` bits and its accuracy in bits (`-1`
/// for a part found zero), `None` when the quadrature fails.
///
/// The accuracy of a part is relative to the part (its bits right), as in
/// SymPy's `evalf`; that of a part below `2**-prec` times the modulus of the
/// value relative to `2**-prec` times the modulus (the rounding error of a
/// part which is exactly zero). SymPy subtracts the absolute error of mpmath
/// without the size of the value: a value of `10**-30` claimed all of its
/// bits with five right, a value of `50!` none (sympy/sympy#32168 EB1). Each
/// part is integrated on its own, scaled to a size of about 1
/// ([`part_quadrature`]), its size estimated by a first quadrature of low
/// degree; the values of the integrand are computed once.
pub fn do_integral(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic, prec: usize) -> Option<(Value, i64)> {
    if lower == upper {
        return Some(((real(0, prec), real(0, prec)), prec as i64));
    }
    let wp: usize = prec + 5;
    let lo: Point = bound(lower, prec + 15)?;
    let hi: Point = bound(upper, prec + 15)?;
    if has_delta(f, x) {
        return None;
    }
    let largest: RefCell<[i64; 2]> = RefCell::new([MINUS_INF, MINUS_INF]);
    // the values at the points, by the significand and the exponent of the point
    let known: RefCell<HashMap<(Int, isize), Value>> = RefCell::new(HashMap::new());
    let mut h = |t: &Real| -> Option<Value> {
        let key: (Int, isize) = (t.repr().significand().clone(), t.repr().exponent());
        if let Some(cached) = known.borrow().get(&key) {
            return Some(cached.clone());
        }
        let z: Complex = complex(t.clone(), real(0, wp + 20));
        let (re, im) = parts(&value_at(f, x, z, wp + 20)?);
        let mut l = largest.borrow_mut();
        l[0] = l[0].max(fastlog(&re));
        l[1] = l[1].max(fastlog(&im));
        known.borrow_mut().insert(key, (re.clone(), im.clone()));
        Some((re, im))
    };
    let mut nodes: Vec<Point> = subdivision(&lo, &hi, wp);
    let (small, big) = if hi.less(&lo) { (&hi, &lo) } else { (&lo, &hi) };
    let extra: Vec<Real> = kinks(f, x, prec + 15, &lo, &hi)
        .into_iter()
        .filter(|k| small.less(&Point::Finite(k.clone())) && Point::Finite(k.clone()).less(big))
        .filter(|k| !nodes.contains(&Point::Finite(k.clone())))
        .collect();
    if !extra.is_empty() {
        nodes.extend(extra.into_iter().map(Point::Finite));
        nodes.sort_by(|a, b| {
            if a.less(b) {
                std::cmp::Ordering::Less
            } else if b.less(a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        if hi.less(&lo) {
            nodes.reverse();
        }
    }
    let mut coarse: Option<(Value, Real)> = quadrature(&mut h, &nodes, wp, Some(COARSE_DEGREE));
    if coarse.is_none() && nodes.len() <= 64 {
        // a removable singularity at the centre of a piece, where the
        // tanh-sinh rule evaluates the integrand (sin(x)/x at 0 over (-1, 1),
        // sympy/sympy#4706): the pieces halved, the point an end of two, where
        // the rule does not evaluate
        let mut halved: Vec<Point> = vec![nodes[0].clone()];
        for pair in nodes.windows(2) {
            if let (Point::Finite(left), Point::Finite(right)) = (&pair[0], &pair[1]) {
                halved.push(Point::Finite((left + right) / real(2, wp)));
            }
            halved.push(pair[1].clone());
        }
        if halved.len() > nodes.len() {
            *largest.borrow_mut() = [MINUS_INF, MINUS_INF];
            known.borrow_mut().clear();
            nodes = halved;
            coarse = quadrature(&mut h, &nodes, wp, Some(COARSE_DEGREE));
        }
    }
    let (size_guess, _) = coarse?;
    // the real part (zero at every point when its largest value is still
    // -oo: exact), then the imaginary part, present if a point of either
    // quadrature has one
    let re_part: (Real, Real) = part_quadrature(&mut h, &nodes, false, &size_guess.0, wp)?;
    let im_part: Option<(Real, Real)> = if largest.borrow()[1] == MINUS_INF {
        None
    } else {
        Some(part_quadrature(&mut h, &nodes, true, &size_guess.1, wp)?)
    };
    let value: Value = (
        re_part.0.clone(),
        im_part.as_ref().map_or_else(|| real(0, wp), |(part, _)| part.clone()),
    );
    let size: i64 = fastlog(&modulus(&value));
    let l: [i64; 2] = *largest.borrow();
    let mut accuracies: Vec<i64> = Vec::new();
    for (found, big) in [(Some(&re_part), l[0]), (im_part.as_ref(), l[1])] {
        let Some((part, error)) = found.filter(|_| big != MINUS_INF) else {
            continue; // the part is zero all along: exact
        };
        if is_zero(part) {
            accuracies.push(-1);
            continue;
        }
        // (the rounding error of the values of the integrand, of their
        // largest size, and the error of the quadrature, both absolute,
        // against the size of the part, or 2**-prec times the modulus)
        let reference: i64 = fastlog(part).max(size - prec as i64);
        accuracies.push(reference - (big - prec as i64).max(fastlog(error)));
    }
    let accuracy: i64 = accuracies.into_iter().min().unwrap_or(prec as i64);
    Some((value, accuracy))
}

/// Whether the real parts and the imaginary parts of `a` and `b` agree to
/// `prec` bits relative to the part of `b`, a part below `2**-prec` times the
/// modulus of `b` to `2**(-2*prec)` times the modulus (the convention of the
/// core's `evalf`; an absolute floor `2**-prec` let two values of `10**-60`
/// agree on no digit, sympy/sympy#32168 EB1) (`_agree`).
fn agree(a: &Value, b: &Value, prec: usize) -> bool {
    let bits: i64 = prec as i64;
    let wide = |r: &Real| -> Real { r.clone().with_precision(prec + 20).value() };
    let size: Real = ldexp(&wide(&modulus(b)), -bits);
    for (u, v) in [(&a.0, &b.0), (&a.1, &b.1)] {
        if u == v {
            continue;
        }
        let scale: Real = abs(v);
        let largest: Real = if scale > size { scale } else { size.clone() };
        if abs(&(wide(u) - wide(v))) > ldexp(&largest, -bits) {
            return false;
        }
    }
    true
}

/// `evalf_integral`: the value of `Integral(f, (x, lower, upper))` at
/// `prec` bits, the working precision raised up to `max(2 prec + 40,
/// 333)` until the accuracy is reached and the value is confirmed at a
/// higher precision (unless `confirm` is false: an integral inside the
/// integrand of another, confirmed with the outer one, whose confirmation
/// computes it again at the higher precision); `None` when it is not reached.
pub fn evalf_integral(
    f: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    prec: usize,
    confirm: bool,
) -> Option<Complex> {
    let mut workprec: usize = prec;
    let maxprec: usize = (2 * prec + 40).max(333);
    let mut i: u32 = 0;
    let mut previous: Option<Value> = None;
    loop {
        crate::timeout::check().ok()?;
        let (result, accuracy) = do_integral(f, x, lower, upper, workprec)?;
        if accuracy >= prec as i64 {
            if !confirm || previous.as_ref().is_some_and(|p| agree(p, &result, prec)) {
                return Some(complex(result.0, result.1));
            }
            previous = Some(result);
            if workprec >= maxprec {
                return None;
            }
            workprec = (workprec + (prec / 2).max(20)).min(maxprec);
            continue;
        }
        previous = None;
        if workprec >= maxprec {
            return None;
        }
        if accuracy == -1 {
            workprec *= 2;
        } else {
            workprec += prec.max(1usize << i.min(40));
        }
        workprec = workprec.min(maxprec);
        i += 1;
    }
}

/// The value of an `Integral` node in `numeric_value`: the quadrature of a
/// closed definite integral; an inner integral of an integrand at the
/// bound value of the outer variable (`_numeric_integral`), by the same
/// quadrature (its kinks and jumps as nodes, its accuracy estimated; its
/// confirmation at a higher precision is that of the outer quadrature).
/// lambdify's plain `mpmath.quad` of the inner integral, with no check, made
/// `Integral(Integral(sqrt(Abs(y - x)), (y, 0, 1)), (x, 0, 1)).evalf()`
/// `0.533288722365201` for `8/15` (sympy/sympy#32168 EB12).
pub fn integral_value(e: &Basic, prec: usize) -> Option<Complex> {
    let (f, u, bounds) = crate::integrals::integral::parts(e);
    let (a, b) = bounds?;
    let free = crate::integrals::integral::free_symbols(e);
    if free.is_empty() {
        return evalf_integral(f, u, a, b, prec, true);
    }
    // the free symbols bound by enclosing quadratures: their exact values
    let (mut g, mut lower, mut upper): (Basic, Basic, Basic) = (f.clone(), a.clone(), b.clone());
    for s in &free {
        let z: Complex = bound_value(s)?;
        let (re, im) = parts(&z);
        let mut v: Basic = Basic::from_rational(exact(&re));
        if !is_zero(&im) {
            let imag: Basic =
                crate::core::mul::mul(&[Basic::imaginary_unit(), Basic::from_rational(exact(&im))]).ok()?;
            v = crate::core::add::add(&[v, imag]).ok()?;
        }
        for part in [&mut g, &mut lower, &mut upper] {
            if part.has(s) {
                *part = crate::core::subs::subs(part, s, &v).ok()?;
            }
        }
    }
    evalf_integral(&g, u, &lower, &upper, prec, false)
}

/// The value of a `Piecewise` at the bound variable (`_numeric_piecewise`):
/// the first branch whose condition holds.
pub fn piecewise_value(e: &Basic, prec: usize) -> Option<Complex> {
    for pair in e.args() {
        if condition(&pair.args()[1], prec)? {
            return numeric_value(&pair.args()[0], prec);
        }
    }
    None
}

fn condition(c: &Basic, prec: usize) -> Option<bool> {
    match c.head() {
        Head::BooleanTrue => Some(true),
        Head::BooleanFalse => Some(false),
        Head::Relational(op) => {
            let (u, v) = (numeric_value(&c.args()[0], prec)?, numeric_value(&c.args()[1], prec)?);
            match op {
                RelOp::Eq => Some(u == v),
                RelOp::Ne => Some(u != v),
                _ => {
                    let ((p, pi), (q, qi)) = (parts(&u), parts(&v));
                    if !is_zero(&pi) || !is_zero(&qi) {
                        return None;
                    }
                    Some(match op {
                        RelOp::Lt => p < q,
                        RelOp::Le => p <= q,
                        RelOp::Gt => p > q,
                        _ => p >= q,
                    })
                }
            }
        }
        Head::And => {
            for a in c.args() {
                if !condition(a, prec)? {
                    return Some(false);
                }
            }
            Some(true)
        }
        Head::Or => {
            for a in c.args() {
                if condition(a, prec)? {
                    return Some(true);
                }
            }
            Some(false)
        }
        Head::Not => Some(!condition(&c.args()[0], prec)?),
        _ => None,
    }
}
