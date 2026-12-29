//! The asymptotic series of the special functions at an argument going to
//! an infinity (`_eval_aseries`), ported from `sympy_extras.functions`:
//! Stirling's series of `loggamma`, the series of `polygamma` (`digamma`,
//! `trigamma`), of `lowergamma` in its order, of `besseli`, `besselk` and
//! their helpers `_besseli`, `_besselk`. `None` for a class without a rule
//! of its own; SymPy's `PoleError` where the rule falls back to
//! `Function._eval_aseries`.

use crate::core::basic::{Basic, Function, Head};
use crate::error::{pole_error, PolyError, PolyResult};
use crate::functions::special::gamma_functions::{stirling_ray, within_sector};

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn rational(p: i64, q: i64) -> R {
    d2(&int(p), &int(q))
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn bernoulli(k: i64) -> R {
    crate::functions::combinatorial::numbers::bernoulli(&int(k), None)
}
fn order_in(e: &Basic, x: &Basic) -> R {
    crate::core::order::order(e, &[(x.clone(), Basic::zero())])
}
fn nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    crate::core::series::eval_nseries(e, x, n, logx, &Basic::zero())
}
fn default(f: &Basic, args0: &[Basic]) -> PolyError {
    let listed: Vec<String> = args0.iter().map(|a| a.to_string()).collect();
    pole_error(&format!(
        "Asymptotic expansion of {} around [{}] is not implemented.",
        f.class_name(),
        listed.join(", ")
    ))
}
fn is_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}

/// The asymptotic series of `f` (`_eval_aseries`), `None` when its class
/// has no rule of its own.
pub fn aseries_rule(f: &Basic, n: i64, args0: &[Basic], x: &Basic, logx: Option<&Basic>) -> PolyResult<Option<Basic>> {
    let Head::Function(g) = f.head() else { return Ok(None) };
    Ok(Some(match g {
        Function::LogGamma => loggamma_aseries(f, n, args0, x, logx)?,
        Function::PolyGamma => polygamma_aseries(f, &f.args()[0], &f.args()[1], n, args0, x, logx)?,
        Function::DiGamma => {
            let args: Vec<Basic> = std::iter::once(Basic::zero()).chain(args0.iter().cloned()).collect();
            polygamma_aseries(f, &Basic::zero(), &f.args()[0], n, &args, x, logx)?
        }
        Function::TriGamma => {
            let args: Vec<Basic> = std::iter::once(Basic::one()).chain(args0.iter().cloned()).collect();
            polygamma_aseries(f, &Basic::one(), &f.args()[0], n, &args, x, logx)?
        }
        Function::LowerGamma => lowergamma_aseries(f, n, args0, x)?,
        Function::Erfs => erfs_aseries(f, n, args0, x, logx)?,
        Function::Erf => erf_aseries(f, n, args0, x)?,
        Function::Erfc => {
            let node: Basic = Basic::new(Head::Function(Function::Erf), vec![f.args()[0].clone()]);
            crate::core::add::sub(&Basic::one(), &erf_aseries(&node, n, args0, x)?)?
        }
        Function::Erfi => erfi_aseries(f, n, args0, x)?,
        Function::Eis => eis_aseries(f, n, args0, x, logx)?,
        Function::Atan | Function::Acot => atan_acot_aseries(f, *g == Function::Acot, n, args0, x, logx)?,
        Function::Si | Function::Ci => trigonometric_integral_aseries(f, *g == Function::Si, n, args0, x)?,
        Function::Expint => expint_aseries(f, n, args0, x)?,
        Function::Ei => ei_aseries(f, n, args0, x)?,
        Function::FresnelS | Function::FresnelC => fresnel_aseries(f, *g == Function::FresnelS, n, args0, x)?,
        Function::BesselI | Function::BesselK | Function::BesselIs | Function::BesselKs => {
            bessel_aseries(f, *g, n, args0, x)?
        }
        Function::AiryAi | Function::AiryBi => airy_aseries(f, *g == Function::AiryAi, false, n, args0, x)?,
        Function::AiryAis | Function::AiryBis => airy_aseries(f, *g == Function::AiryAis, true, n, args0, x)?,
        f_ if crate::functions::special::tractable::is_tractable_helper(*f_) => {
            return match crate::functions::special::tractable::helper_aseries(f, n, args0, x, logx)? {
                Some(found) => Ok(Some(found)),
                None => Err(default(f, args0)),
            };
        }
        _ => return Ok(None),
    }))
}

/// The asymptotic series of `airyai` (`ai`) or `airybi` at an argument `z`
/// going to `oo` or `-oo` (DLMF 9.7.5, 9.7.7, 9.7.9, 9.7.11; SymPy has
/// none): with `zeta = 2/3*w**(3/2)`, `w = |z|` and `u_k = gamma(3k +
/// 1/2)/(54**k k! gamma(k + 1/2))`, `airyai(z) ~ exp(-zeta)/(2 sqrt(pi)
/// z**(1/4)) sum (-1)**k u_k/zeta**k` and `airybi(z) ~ exp(zeta)/(sqrt(pi)
/// z**(1/4)) sum u_k/zeta**k` at `oo`; at `-oo` the oscillating forms of the
/// even and odd terms (`_airy_asymptotic`, `AiryAi._eval_aseries`,
/// `AiryBi._eval_aseries`). With `scaled` the series of `airyai(z)*exp(zeta)`
/// or `airybi(z)*exp(-zeta)` at `oo` (the helpers `_airyais`, `_airybis`).
fn airy_aseries(f: &Basic, ai: bool, scaled: bool, n: i64, args0: &[Basic], x: &Basic) -> R {
    use crate::functions::elementary::trigonometric::{cos, sin};
    use crate::functions::special::gamma_functions::gamma;
    let z: &Basic = &f.args()[0];
    let at_oo: bool = is_oo(&args0[0]);
    let w: Basic = if at_oo {
        z.clone()
    } else if !scaled && matches!(args0[0].head(), Head::NegativeInfinity) {
        m2(&int(-1), z)?
    } else {
        return Err(default(f, args0));
    };
    let zeta: Basic = m2(&rational(2, 3)?, &pw(&w, &rational(3, 2)?)?)?;
    let count: i64 = n.max(1);
    // the terms sign_k*u_k/zeta**k for the k from first by step
    let terms = |first: usize, step: usize, sign: &dyn Fn(i64) -> i64| -> R {
        let mut found: Vec<Basic> = Vec::new();
        for k in (first as i64..count).step_by(step) {
            let divisor: Basic = crate::core::mul::mul(&[
                pw(&int(54), &int(k))?,
                factorial_of(k)?,
                gamma(&rational(2 * k + 1, 2)?)?,
            ])?;
            let u: Basic = d2(&gamma(&rational(6 * k + 1, 2)?)?, &divisor)?;
            found.push(crate::core::mul::mul(&[int(sign(k)), u, pw(&zeta, &int(-k))?])?);
        }
        crate::core::add::add(&found)
    };
    let alternating = |k: i64| if k % 2 == 0 { 1 } else { -1 };
    let halves = |k: i64| if (k / 2) % 2 == 0 { 1 } else { -1 };
    let o: Basic = order_in(&pw(&zeta, &int(-count))?, x)?;
    let root: Basic = m2(&pw(&Basic::pi(), &Basic::half())?, &pw(&w, &rational(1, 4)?)?)?;
    if at_oo {
        let growth: Basic = match (scaled, ai) {
            (true, _) => int(1),
            (false, true) => exp(&m2(&int(-1), &zeta)?)?,
            (false, false) => exp(&zeta)?,
        };
        return if ai {
            let front: Basic = d2(&growth, &m2(&int(2), &root)?)?;
            m2(&front, &a2(&terms(0, 1, &alternating)?, &o)?)
        } else {
            m2(&d2(&growth, &root)?, &a2(&terms(0, 1, &|_| 1)?, &o)?)
        };
    }
    let even: Basic = terms(0, 2, &halves)?;
    let odd: Basic = terms(1, 2, &halves)?;
    let phase: Basic = s2(&zeta, &d2(&Basic::pi(), &int(4))?)?;
    let body: Basic = if ai {
        a2(&m2(&cos(&phase)?, &even)?, &m2(&sin(&phase)?, &odd)?)?
    } else {
        let first: Basic = crate::core::mul::mul(&[int(-1), sin(&phase)?, even])?;
        a2(&first, &m2(&cos(&phase)?, &odd)?)?
    };
    m2(&d2(&int(1), &root)?, &a2(&body, &o)?)
}

/// The asymptotic series of `Si(z)` at `+oo` and of `Ci(z)` at `+oo` and
/// `-oo`: `pi/2 - cos(z)*P - sin(z)*Q` and `sin(z)*P - cos(z)*Q` (`+ I*pi`
/// at `-oo`) with `P = sum((-1)**k*(2k)!/z**(2k + 1))`, `Q =
/// sum((-1)**k*(2k + 1)!/z**(2k + 2))` (`Si._eval_aseries`,
/// `Ci._eval_aseries`).
fn trigonometric_integral_aseries(f: &Basic, is_si: bool, n: i64, args0: &[Basic], x: &Basic) -> R {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let point: &Basic = &args0[0];
    let applies: bool = if is_si {
        is_oo(point)
    } else {
        matches!(point.head(), Head::Infinity | Head::NegativeInfinity)
    };
    if !applies {
        return Err(default(f, args0));
    }
    let z: &Basic = &f.args()[0];
    let o: Basic = order_in(&pw(&pw(z, &int(n))?, &int(-1))?, x)?;
    let mut p: Vec<Basic> = Vec::new();
    for k in 0..(n / 2 + 1) {
        p.push(d2(
            &m2(&pw(&int(-1), &int(k))?, &factorial_of(2 * k)?)?,
            &pw(z, &int(2 * k + 1))?,
        )?);
    }
    let mut q: Vec<Basic> = Vec::new();
    for k in 0..(n / 2) {
        q.push(d2(
            &m2(&pw(&int(-1), &int(k))?, &factorial_of(2 * k + 1)?)?,
            &pw(z, &int(2 * (k + 1)))?,
        )?);
    }
    p.push(o.clone());
    q.push(o);
    let (pp, qq) = (crate::core::add::add(&p)?, crate::core::add::add(&q)?);
    if is_si {
        let half_pi: Basic = d2(&Basic::pi(), &int(2))?;
        return s2(&s2(&half_pi, &m2(&cos(z)?, &pp)?)?, &m2(&sin(z)?, &qq)?);
    }
    let mut result: Basic = s2(&m2(&sin(z)?, &pp)?, &m2(&cos(z)?, &qq)?)?;
    if matches!(point.head(), Head::NegativeInfinity) {
        result = a2(&result, &m2(&Basic::imaginary_unit(), &Basic::pi())?)?;
    }
    Ok(result)
}

/// The asymptotic series of `fresnels(z)` and `fresnelc(z)` at `oo` and
/// `-oo`: `+-1/2` plus odd powers of the argument times `sin` and `cos` of
/// its square, SymPy's expansion of `S1(z) = S(z*sqrt(2/pi))` rescaled
/// (`fresnels._eval_aseries`, `fresnelc._eval_aseries`).
fn fresnel_aseries(f: &Basic, is_s: bool, n: i64, args0: &[Basic], x: &Basic) -> R {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let point: &Basic = &args0[0];
    if !matches!(point.head(), Head::Infinity | Head::NegativeInfinity) {
        return Err(default(f, args0));
    }
    let two: Basic = int(2);
    let scale: Basic = pw(&d2(&two, &Basic::pi())?, &Basic::half())?;
    // (S1 at z/scale: SymPy puts scale*x for x in the series instead, right for a multiple of 1/x only, and
    // fresnels(x + 1) had another phase)
    let z: &Basic = &d2(&f.args()[0], &scale)?;
    let mut p: Vec<Basic> = Vec::new();
    for k in 0..n {
        if 4 * k + 3 >= n {
            continue;
        }
        let top: Basic = m2(&pw(&int(-1), &int(k))?, &factorial_of(4 * k + 1)?)?;
        let bottom: Basic = crate::core::mul::mul(&[
            pw(&two, &int(2 * k + 2))?,
            pw(z, &int(4 * k + 3))?,
            pw(&two, &int(2 * k))?,
            factorial_of(2 * k)?,
        ])?;
        p.push(d2(&top, &bottom)?);
    }
    let mut q: Vec<Basic> = vec![d2(&int(1), &m2(&two, z)?)?];
    for k in 1..n {
        if 4 * k + 1 >= n {
            continue;
        }
        let top: Basic = m2(&pw(&int(-1), &int(k))?, &factorial_of(4 * k - 1)?)?;
        let bottom: Basic = crate::core::mul::mul(&[
            pw(&two, &int(2 * k + 1))?,
            pw(z, &int(4 * k + 1))?,
            pw(&two, &int(2 * k - 1))?,
            factorial_of(2 * k - 1)?,
        ])?;
        q.push(d2(&top, &bottom)?);
    }
    let sign: i64 = if is_s { -1 } else { 1 };
    let p: Vec<Basic> = p
        .iter()
        .map(|t| m2(&m2(&int(-1), &scale)?, t))
        .collect::<PolyResult<_>>()?;
    let q: Vec<Basic> = q
        .iter()
        .map(|t| m2(&m2(&int(sign), &scale)?, t))
        .collect::<PolyResult<_>>()?;
    let square: Basic = pw(z, &two)?;
    let (integrand, cointegrand): (Basic, Basic) = if is_s {
        (sin(&square)?, cos(&square)?)
    } else {
        (cos(&square)?, sin(&square)?)
    };
    let series: Basic = a2(
        &m2(&integrand, &crate::core::add::add(&p)?)?,
        &m2(&cointegrand, &crate::core::add::add(&q)?)?,
    )?;
    let s_value: Basic = if is_oo(point) { int(1) } else { int(-1) };
    crate::core::add::add(&[
        m2(&s_value, &Basic::half())?,
        series,
        order_in(&pw(&pw(z, &int(n))?, &int(-1))?, x)?,
    ])
}

/// `exp(z)/z*(sum(k!/z**k) + O(z**(-n)))`.
fn ei_terms(z: &Basic, n: i64, x: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..n {
        terms.push(d2(&factorial_of(k)?, &pw(z, &int(k))?)?);
    }
    terms.push(order_in(&pw(&pw(z, &int(n))?, &int(-1))?, x)?);
    m2(&d2(&exp(z)?, z)?, &crate::core::add::add(&terms)?)
}

/// The asymptotic series of `Ei(z)` at an infinity (`Ei._eval_aseries`).
/// SymPy's series forgets the branch of a polar argument: `Ei(q*exp_polar(+-I*pi))`
/// with `q -> +oo` is `Ei(-q) +- I*pi`, the principal value just above
/// (below) the cut.
fn ei_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic) -> R {
    use crate::functions::elementary::polar::{exp_polar, polar_lift, unpolarify};
    if !matches!(args0[0].head(), Head::Infinity | Head::NegativeInfinity) {
        return Err(default(f, args0));
    }
    let z: &Basic = &f.args()[0];
    let polar = |e: &Basic| {
        e.preorder()
            .iter()
            .any(|n| n.is_function(Function::ExpPolar) || n.is_function(Function::PolarLift))
    };
    if polar(z) {
        if matches!(args0[0].head(), Head::NegativeInfinity) {
            let minus_i_pi: Basic = crate::core::mul::mul(&[int(-1), Basic::imaginary_unit(), Basic::pi()])?;
            for (side, branch) in [(int(1), polar_lift(&int(-1))?), (int(-1), exp_polar(&minus_i_pi)?)] {
                let q: Basic = d2(z, &branch)?;
                if !polar(&q) {
                    let zp: Basic = unpolarify(z, false)?;
                    let jump: Basic = crate::core::mul::mul(&[side, Basic::imaginary_unit(), Basic::pi()])?;
                    return a2(&jump, &ei_terms(&zp, n, x)?);
                }
            }
        }
        return Err(pole_error(&format!(
            "Asymptotic expansion of Ei of the polar number {} is not implemented.",
            z
        )));
    }
    ei_terms(z, n, x)
}

/// The asymptotic series of `expint(nu, z)` at `+oo` for an order free of
/// `x`: `exp(-z)/z*(sum((-1)**k*rf(nu, k)/z**k) + O(z**(-n)))`
/// (`expint._eval_aseries`; not SymPy's: an order which depends on x, whose
/// terms do not decrease).
fn expint_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic) -> R {
    let (nu, z) = (&f.args()[0], &f.args()[1]);
    if !is_oo(&args0[1]) || nu.has(x) {
        return Err(default(f, args0));
    }
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..n {
        let rising: Basic = crate::functions::combinatorial::factorials::rf(nu, &int(k))?;
        terms.push(d2(&m2(&pw(&int(-1), &int(k))?, &rising)?, &pw(z, &int(k))?)?);
    }
    terms.push(order_in(&pw(&pw(z, &int(n))?, &int(-1))?, x)?);
    m2(&d2(&exp(&m2(&int(-1), z)?)?, z)?, &crate::core::add::add(&terms)?)
}

fn factorial2_of(k: i64) -> R {
    crate::functions::apply_function(Function::Factorial2, &[int(k)])
}

/// The asymptotic series of `erf(z)` at an argument going to an infinity
/// faster than logarithmically, the node itself when the leading term of
/// the argument is not found (`_erf_aseries`).
fn erf_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic) -> R {
    if matches!(args0[0].head(), Head::Infinity | Head::NegativeInfinity) {
        let z: &Basic = &f.args()[0];
        let ex: Basic = match crate::core::series::leadterm(z, x, None, &Basic::zero()) {
            Ok((_, ex)) => ex,
            Err(PolyError::Value(_)) => return Ok(f.clone()),
            Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
                return Ok(f.clone())
            }
            Err(e) => return Err(e),
        };
        // as x -> 1/x for the aseries
        let ex: Basic = m2(&int(-1), &ex)?;
        if crate::core::expr::is(&ex, crate::core::assumptions::Predicate::positive) == Some(true) {
            let count: Basic = crate::functions::apply_function(Function::Ceiling, &[d2(&int(n), &ex)?])?;
            let Some(newn) = count
                .as_rational()
                .filter(|q| q.is_int())
                .and_then(|q| i64::try_from(crate::numbers::numer(q)).ok())
            else {
                return Err(PolyError::Type(format!(
                    "the number of terms is not an integer: {}",
                    count
                )));
            };
            let mut terms: Vec<Basic> = Vec::new();
            for k in 0..newn {
                let top: Basic = m2(&pw(&int(-1), &int(k))?, &factorial2_of(2 * k - 1)?)?;
                terms.push(d2(&top, &m2(&pw(z, &int(2 * k + 1))?, &pw(&int(2), &int(k))?)?)?);
            }
            terms.push(order_in(&d2(&Basic::one(), &pw(z, &int(newn))?)?, x)?);
            let gauss: Basic = d2(
                &crate::functions::elementary::exponential::exp(&m2(&int(-1), &pw(z, &int(2))?)?)?,
                &pw(&Basic::pi(), &Basic::half())?,
            )?;
            // (not SymPy's, which has 1 at -oo too: (erf(1/x) + 1)/x had the limit -oo at 0 from the left)
            let end: Basic = int(if is_oo(&args0[0]) { 1 } else { -1 });
            return crate::core::add::sub(&end, &m2(&gauss, &crate::core::add::add(&terms)?)?);
        }
    }
    Err(default(f, args0))
}

// PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erfi._eval_aseries
fn erfi_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic) -> R {
    if !matches!(args0[0].head(), Head::Infinity | Head::NegativeInfinity) {
        return Err(default(f, args0));
    }
    // (the function is odd; SymPy has the expansion at oo only)
    let sign: i64 = if is_oo(&args0[0]) { -1 } else { 1 };
    let z: &Basic = &f.args()[0];
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..n {
        terms.push(d2(
            &factorial2_of(2 * k - 1)?,
            &m2(&pw(&int(2), &int(k))?, &pw(z, &int(2 * k + 1))?)?,
        )?);
    }
    terms.push(order_in(&d2(&Basic::one(), &pw(z, &int(n))?)?, x)?);
    let gauss: Basic = d2(
        &crate::functions::elementary::exponential::exp(&pw(z, &int(2))?)?,
        &pw(&Basic::pi(), &Basic::half())?,
    )?;
    a2(
        &m2(&int(sign), &Basic::atom(Head::ImaginaryUnit))?,
        &m2(&gauss, &crate::core::add::add(&terms)?)?,
    )
}

/// The terms expanded and the order added (`_helper_aseries`).
fn helper_aseries(terms: &[Basic], o: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    a2(&nseries(&crate::core::add::add(terms)?, x, n, logx)?, o)
}

fn factorial_of(k: i64) -> R {
    crate::functions::combinatorial::factorials::factorial(&int(k))
}

// PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_erfs._eval_aseries
fn erfs_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic, logx: Option<&Basic>) -> R {
    let point: &Basic = &args0[0];
    let along_i: bool = crate::core::expr::extract_multiplicatively(point, &Basic::atom(Head::ImaginaryUnit))?
        .is_some_and(|v| is_oo(&v));
    // (the expansion at oo, and at I*oo, SymPy: "is the series really correct?"; not SymPy's: along every ray of
    // |arg(z)| < 3*pi/4, where it holds (DLMF 7.12.1; erf((1 + I)*x) had no limit))
    if !(is_oo(point) || along_i || within_sector(point, (3, 4), false)?) {
        return Err(default(f, args0));
    }
    let z: &Basic = &f.args()[0];
    let inverse: Basic = d2(&Basic::one(), z)?;
    let sqrt_pi: Basic = pw(&Basic::pi(), &Basic::half())?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..n {
        let top: Basic = m2(&factorial_of(2 * k)?, &pw(&int(-4), &int(-k))?)?;
        let coefficient: Basic = d2(&top, &m2(&sqrt_pi, &factorial_of(k)?)?)?;
        terms.push(m2(&coefficient, &pw(&inverse, &int(2 * k + 1))?)?);
    }
    let o: Basic = order_in(&d2(&Basic::one(), &pw(z, &int(2 * n + 1))?)?, x)?;
    helper_aseries(&terms, &o, x, n, logx)
}

// PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_eis._eval_aseries
fn eis_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic, logx: Option<&Basic>) -> R {
    if !matches!(args0[0].head(), Head::Infinity | Head::NegativeInfinity) {
        return Err(default(f, args0));
    }
    let z: &Basic = &f.args()[0];
    let inverse: Basic = d2(&Basic::one(), z)?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..n {
        terms.push(m2(&factorial_of(k)?, &pw(&inverse, &int(k + 1))?)?);
    }
    let o: Basic = order_in(&d2(&Basic::one(), &pw(z, &int(n + 1))?)?, x)?;
    helper_aseries(&terms, &o, x, n, logx)
}

// PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan._eval_aseries, acot._eval_aseries
fn atan_acot_aseries(f: &Basic, is_acot: bool, n: i64, args0: &[Basic], x: &Basic, logx: Option<&Basic>) -> R {
    if !matches!(args0[0].head(), Head::Infinity | Head::NegativeInfinity) {
        return Err(default(f, args0));
    }
    let inverse: Basic = crate::functions::apply_function(Function::Atan, &[pw(&f.args()[0], &int(-1))?])?;
    let e: Basic = if is_acot {
        inverse
    } else {
        crate::core::add::add(&[d2(&Basic::pi(), &int(2))?, m2(&int(-1), &inverse)?])?
    };
    nseries(&e, x, n, logx)
}

// PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:loggamma._eval_aseries
/// (Not SymPy's along another ray off the negative axis too, `z` going to
/// `c*oo`, `c` not a negative number: the series holds for `|arg(z)| < pi`,
/// DLMF 5.11.1; `loggamma(I*x)` had none.)
fn loggamma_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic, logx: Option<&Basic>) -> R {
    if !stirling_ray(&args0[0])? {
        return Err(default(f, args0));
    }
    let z: &Basic = &f.args()[0];
    let half: Basic = rational(1, 2)?;
    let two_pi: Basic = m2(&int(2), &Basic::pi())?;
    let r: Basic = a2(&s2(&m2(&log(z)?, &s2(z, &half)?)?, z)?, &d2(&log(&two_pi)?, &int(2))?)?;
    let mut parts: Vec<Basic> = vec![r];
    for k in 1..n {
        let denominator: Basic = m2(&int(2 * k * (2 * k - 1)), &pw(z, &int(2 * k - 1))?)?;
        parts.push(d2(&bernoulli(2 * k)?, &denominator)?);
    }
    let o: Basic = if n == 0 {
        order_in(&Basic::one(), x)?
    } else {
        order_in(&d2(&Basic::one(), &pw(z, &int(n))?)?, x)?
    };
    a2(&nseries(&crate::core::add::add(&parts)?, x, n, logx)?, &o)
}

// PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:polygamma._eval_aseries
/// (Not SymPy's along the other rays off the negative axis too, where it
/// holds, DLMF 5.11.2, 5.15.8; `digamma(I*x) - log(x)` had no limit.)
fn polygamma_aseries(
    f: &Basic,
    order_: &Basic,
    z: &Basic,
    n: i64,
    args0: &[Basic],
    x: &Basic,
    logx: Option<&Basic>,
) -> R {
    let big_n: Option<i64> = match order_.head() {
        Head::Rational {
            integer_class: true, ..
        } => i64::try_from(&crate::numbers::numer(order_.as_rational().expect("an integer")))
            .ok()
            .filter(|v| *v >= 0),
        _ => None,
    };
    let (Some(big_n), true) = (big_n, stirling_ray(&args0[1])?) else {
        return Err(default(f, args0));
    };
    if big_n == 0 {
        let mut r: Basic = s2(&log(z)?, &d2(&Basic::one(), &m2(&int(2), z)?)?)?;
        let o: Basic = if n < 2 {
            order_in(&d2(&Basic::one(), z)?, x)?
        } else {
            let m: i64 = (n + 1) / 2;
            let mut terms: Vec<Basic> = Vec::new();
            for k in 1..m {
                terms.push(d2(&bernoulli(2 * k)?, &m2(&int(2 * k), &pw(z, &int(2 * k))?)?)?);
            }
            r = s2(&r, &crate::core::add::add(&terms)?)?;
            order_in(&d2(&Basic::one(), &pw(z, &int(n))?)?, x)?
        };
        return a2(&nseries(&r, x, n, logx)?, &o);
    }
    let nb: Basic = int(big_n);
    let mut fac: Basic = crate::functions::special::gamma_functions::gamma(&nb)?;
    let mut e0: Basic = a2(&fac, &d2(&m2(&nb, &fac)?, &m2(&int(2), z)?)?)?;
    let m: i64 = (n + 1) / 2;
    for k in 1..m {
        let up: Basic = m2(&m2(&fac, &int(2 * k + big_n - 1))?, &int(2 * k + big_n - 2))?;
        fac = d2(&up, &int((2 * k) * (2 * k - 1)))?;
        e0 = a2(&e0, &d2(&m2(&bernoulli(2 * k)?, &fac)?, &pw(z, &int(2 * k))?)?)?;
    }
    let mut o: Basic = order_in(&d2(&Basic::one(), &pw(z, &int(2 * m))?)?, x)?;
    if n == 0 {
        o = order_in(&d2(&Basic::one(), z)?, x)?;
    } else if n == 1 {
        o = order_in(&d2(&Basic::one(), &pw(z, &int(2))?)?, x)?;
    }
    let r: Basic = a2(&e0, &o)?;
    let sign: Basic = m2(&int(-1), &pw(&d2(&int(-1), z)?, &nb)?)?;
    nseries(&m2(&sign, &r)?, x, n, logx)
}

// PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:lowergamma._eval_aseries
fn lowergamma_aseries(f: &Basic, n: i64, args0: &[Basic], x: &Basic) -> R {
    let (s, z) = (&f.args()[0], &f.args()[1]);
    if !(is_oo(&args0[0]) && !z.has(x)) {
        return Err(default(f, args0));
    }
    let coeff: Basic = m2(&pw(z, s)?, &exp(&crate::core::mul::neg(z)?)?)?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..(n - 1).max(0) {
        terms.push(d2(
            &pw(z, &int(k))?,
            &crate::functions::combinatorial::factorials::rf(s, &int(k + 1))?,
        )?);
    }
    let sum_expr: Basic = crate::core::add::add(&terms)?;
    let o: Basic = crate::core::order::order(&m2(&pw(z, s)?, &pw(s, &int(-n))?)?, &[])?;
    a2(&m2(&coeff, &sum_expr)?, &o)
}

// PORTED FROM SYMPY: sympy/functions/special/bessel.py:besseli._eval_aseries (the sum)
fn bessel_terms(nu: &Basic, z: &Basic, n: i64, x: &Basic, base: i64) -> PolyResult<(Vec<Basic>, Basic)> {
    use crate::functions::combinatorial::factorials::{factorial, rf};
    // (1/2 - nu)_k (DLMF 10.40.1-2; SymPy has (nu - 1/2)_k, and Rational(2*nu - 1, 2), a TypeError for a symbolic
    // order)
    let lower: Basic = s2(&Basic::half(), nu)?;
    let upper: Basic = a2(&Basic::half(), nu)?;
    let mut s: Vec<Basic> = Vec::new();
    for k in 0..n {
        let top: Basic = m2(&rf(&lower, &int(k))?, &rf(&upper, &int(k))?)?;
        let bottom: Basic = m2(
            &m2(&pw(&int(base), &int(k))?, &pw(z, &rational(2 * k + 1, 2)?)?)?,
            &factorial(&int(k))?,
        )?;
        s.push(d2(&top, &bottom)?);
    }
    let o: Basic = order_in(&d2(&Basic::one(), &pw(z, &rational(2 * n + 1, 2)?)?)?, x)?;
    Ok((s, o))
}

// PORTED FROM SYMPY: sympy/functions/special/bessel.py:besseli._eval_aseries, besselk._eval_aseries,
// _besseli._eval_aseries, _besselk._eval_aseries
fn bessel_aseries(f: &Basic, g: Function, n: i64, args0: &[Basic], x: &Basic) -> R {
    if !matches!(args0[1].head(), Head::Infinity | Head::NegativeInfinity) {
        return Err(default(f, args0));
    }
    let (nu, z) = (&f.args()[0], &f.args()[1]);
    let base: i64 = if matches!(g, Function::BesselI | Function::BesselIs) {
        2
    } else {
        -2
    };
    let (terms, o) = bessel_terms(nu, z, n, x, base)?;
    let half_pi: Basic = pw(&d2(&Basic::pi(), &int(2))?, &rational(1, 2)?)?;
    match g {
        Function::BesselI => {
            let factor: Basic = d2(&exp(z)?, &pw(&m2(&int(2), &Basic::pi())?, &rational(1, 2)?)?)?;
            let mut all: Vec<Basic> = terms;
            all.push(o);
            m2(&factor, &crate::core::add::add(&all)?)
        }
        Function::BesselK => {
            let mut all: Vec<Basic> = terms;
            all.push(o);
            crate::core::mul::mul(&[exp(&crate::core::mul::neg(z)?)?, half_pi, crate::core::add::add(&all)?])
        }
        // exp(-z)*besseli(nu, z) = (1 + ...)/sqrt(2*pi*z) (DLMF 10.40.1). SymPy 1.14 has the factor
        // sqrt(pi/2) of besselk here: its limit of sqrt(x)*exp(-x)*besseli(1, x) at oo is sqrt(pi/2)
        Function::BesselIs => {
            let factor: Basic = d2(&Basic::one(), &pw(&m2(&int(2), &Basic::pi())?, &rational(1, 2)?)?)?;
            a2(&m2(&factor, &crate::core::add::add(&terms)?)?, &o)
        }
        _ => a2(&m2(&half_pi, &crate::core::add::add(&terms)?)?, &o),
    }
}
