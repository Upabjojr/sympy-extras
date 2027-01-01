//! Port of `sympy_extras/functions/_leading_terms.py`: the leading terms of
//! the special functions with an `_eval_as_leading_term` of their own in
//! SymPy (LambertW, factorial, binomial, gamma, polygamma, digamma,
//! trigamma, zeta, erf, erfc, erfi, Ei, Si, Ci, Shi, Chi, fresnels,
//! fresnelc, arg, floor, ceiling, frac, besselj, bessely, besseli, besselk
//! and SingularityFunction), by class name.

// PORTED FROM SYMPY: the _eval_as_leading_term methods of
// sympy/functions/special/error_functions.py, gamma_functions.py,
// zeta_functions.py, bessel.py, singularity_functions.py,
// sympy/functions/combinatorial/factorials.py and
// sympy/functions/elementary/exponential.py (LambertW), complexes.py (arg),
// integers.py (floor, ceiling, frac) (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{rat, Rat};

use std::collections::{BTreeSet, HashMap};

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
fn sqrt(a: &Basic) -> R {
    pw(a, &Basic::half())
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn pi() -> Basic {
    Basic::pi()
}
fn imaginary() -> Basic {
    Basic::imaginary_unit()
}
fn euler_gamma() -> Basic {
    Basic::atom(Head::EulerGamma)
}
fn subs0(e: &Basic, x: &Basic) -> R {
    crate::core::subs::subs(e, x, &int(0))
}
fn same(f: &Basic, args: Vec<Basic>) -> R {
    crate::core::function::rebuild_evaluated(f, args)
}
fn lead(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    crate::core::series::as_leading_term(e, std::slice::from_ref(x), logx, cdir)
}
fn lead0(e: &Basic, x: &Basic) -> R {
    lead(e, x, None, &int(0))
}
fn limit_dir(arg: &Basic, x: &Basic, negative: bool) -> R {
    crate::core::limits::limit(arg, x, &int(0), if negative { "-" } else { "+" })
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn log_term(arg: &Basic, x: &Basic, logx: Option<&Basic>) -> R {
    let (c, ex) = crate::solvers::solvers::as_coeff_exponent(arg, x)?;
    let lx: Basic = match logx {
        Some(l) => l.clone(),
        None => log(x)?,
    };
    a2(&a2(&log(&c)?, &m2(&ex, &lx)?)?, &euler_gamma())
}
fn re_negative(cdir: &Basic) -> PolyResult<bool> {
    Ok(yes(
        &crate::functions::elementary::complexes::re(cdir)?,
        Predicate::negative,
    ))
}
fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}
fn is_not_ported(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(crate::error::NOT_PORTED_PREFIX))
}
fn generic(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    crate::core::series::generic_leading_term_pub(f, x, logx, cdir)
}
/// The value of `arg` at `x = 0`, from the side `cdir` where `arg` may jump
/// there (`acot(x)`, `floor(x)`: the substitution gave the value at the
/// point, `gamma(acot(x))` at 0 from the left was `gamma(pi/2)`, in SymPy
/// too) (`_at_zero`).
fn at_zero(arg: &Basic, x: &Basic, cdir: &Basic) -> R {
    crate::core::series::one_sided_value(arg, x, &subs0(arg, x)?, cdir)
}
fn arg_of(f: &Basic, i: usize) -> Basic {
    f.args()[i].clone()
}

/// The branch whose value at `arg0` is the limit of `LambertW(arg, k)` at
/// `x = 0` from the side `cdir`: `k`, or for an `arg0` on the cut (`(-oo,
/// -1/E)` for `k = 0`, `(-oo, 0)` for the others) with `arg` below it the
/// next one, `k - 1` (`-1` for `k = 1` on `(-1/E, 0)`; Corless et al., On the
/// Lambert W function, 1996, section 4) (`lambertw_branch`).
pub(crate) fn lambertw_branch(arg: &Basic, k: &Basic, arg0: &Basic, x: &Basic, cdir: &Basic) -> R {
    let shifted: Basic = a2(arg0, &d2(&int(1), &Basic::e())?)?;
    let beyond: bool = yes(&shifted, Predicate::negative);
    if yes(k, Predicate::zero) {
        if !beyond {
            return Ok(k.clone());
        }
    } else if !yes(arg0, Predicate::negative) {
        return Ok(k.clone());
    }
    let Some(side) =
        crate::core::series_inverse::approach_side(arg, x, cdir, crate::functions::elementary::complexes::im)?
    else {
        return Err(not_implemented(format!(
            "the side of the branch cut of LambertW({}, {}) is not known",
            arg, k
        )));
    };
    if side >= 0 {
        return Ok(k.clone());
    }
    if *k == int(1) && !beyond {
        return Ok(int(-1));
    }
    s2(k, &int(1))
}

fn lambertw(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let undefined = |e: &Basic| {
        e.preorder()
            .iter()
            .any(|t| matches!(t.head(), Head::NaN | Head::ComplexInfinity))
    };
    if f.args().len() == 1 {
        let arg: Basic = arg_of(f, 0);
        let mut arg0: Basic = crate::polys::polytools::cancel(&at_zero(&arg, x, cdir)?, &[])?;
        if !yes(&arg0, Predicate::finite) || undefined(&arg0) {
            // not SymPy's, which gave LambertW(zoo) for LambertW(1/x) and LambertW(nan) for LambertW(exp(1/x)):
            // at an infinite argument LambertW(z) = log(z) - log(log(z)) + o(1), whose leading term is that of
            // log(z) when it is a power of x. When it is a logarithm (LambertW(1/x)), log(log(z)) is no smaller
            // for the leading terms, which cannot tell them apart: -log(x) - (-log(x)) + log(-log(x)) made the
            // limit of LambertW(x) - log(x) + log(log(x)) at oo oo, for 0
            let negative: bool = yes(&crate::functions::elementary::complexes::re(cdir)?, Predicate::negative);
            let lim: Basic = crate::core::limits::limit(&arg, x, &int(0), if negative { "-" } else { "+" })?;
            if yes(&lim, Predicate::infinite) {
                let first: Basic = lead(&crate::functions::elementary::exponential::log(&arg)?, x, logx, cdir)?;
                let (coeff, exponent) = crate::solvers::solvers::as_coeff_exponent(&first, x)?;
                if is(&exponent, Predicate::zero) == Some(false) && !coeff.has(x) {
                    return Ok(first);
                }
                return Err(crate::error::pole_error(&format!("Cannot expand {} around 0", f)));
            }
            if yes(&lim, Predicate::finite) && !undefined(&lim) {
                arg0 = lim;
            }
        }
        if is(&arg0, Predicate::zero) != Some(true) {
            // (SymPy has the value from above on the cut for both sides)
            let k: Basic = lambertw_branch(&arg, &int(0), &arg0, x, cdir)?;
            return if yes(&k, Predicate::zero) {
                same(f, vec![arg0])
            } else {
                same(f, vec![arg0, k])
            };
        }
        return lead0(&arg, x);
    }
    // (SymPy's method returns None for two arguments: Expr.as_leading_term raises)
    let (arg, k) = (arg_of(f, 0), arg_of(f, 1));
    if !k.has(x) {
        let arg0: Basic = crate::polys::polytools::cancel(&at_zero(&arg, x, cdir)?, &[])?;
        if is(&arg0, Predicate::finite) != Some(false) && !yes(&arg0, Predicate::zero) && !undefined(&arg0) {
            let branch: Basic = lambertw_branch(&arg, &k, &arg0, x, cdir)?;
            return same(f, vec![arg0, branch]);
        }
    }
    Err(not_implemented(format!("as_leading_term({}, {})", f, x)))
}

fn factorial(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg: Basic = lead(&arg_of(f, 0), x, None, cdir)?;
    let arg0: Basic = subs0(&arg, x)?;
    if yes(&arg0, Predicate::zero) {
        return Ok(int(1));
    }
    if yes(&arg0, Predicate::integer) && yes(&arg0, Predicate::negative) {
        // a pole, where SymPy has the node at the pole, zoo: factorial(x - 2) + 1/x had the limit oo at 0
        let shifted: Basic = a2(&arg_of(f, 0), &int(1))?;
        return lead(
            &crate::functions::special::gamma_functions::gamma(&shifted)?,
            x,
            logx,
            cdir,
        );
    }
    if is(&arg0, Predicate::infinite) != Some(true) {
        return same(f, vec![arg]);
    }
    Err(crate::error::pole_error(&format!("Cannot expand {} around 0", f)))
}

fn gamma(f: &Basic, x: &Basic, cdir: &Basic) -> R {
    let arg: Basic = arg_of(f, 0);
    let x0: Basic = at_zero(&arg, x, cdir)?;
    if yes(&x0, Predicate::integer) && yes(&x0, Predicate::nonpositive) {
        let n: Basic = neg(&x0)?;
        let res: Basic = d2(&pw(&int(-1), &n)?, &same(f, vec![a2(&n, &int(1))?])?)?;
        return d2(&res, &lead0(&a2(&arg, &n)?, x)?);
    }
    if is(&x0, Predicate::infinite) != Some(true) {
        return same(f, vec![x0]);
    }
    Err(crate::error::pole_error(""))
}

fn polygamma(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    if let Some(l) = logx {
        if let Some(slow) = crate::core::series::on_the_log_scale(f, x, l, cdir)? {
            return Ok(slow);
        }
    }
    let (n, z) = (lead(&arg_of(f, 0), x, None, cdir)?, lead(&arg_of(f, 1), x, None, cdir)?);
    let o: Basic = crate::core::order::order_at_zero(&z, x)?;
    if n == int(0)
        && crate::core::order::is_order_at_zero(&o)
        && crate::core::order::contains(&o, &d2(&int(1), x)?)? == Some(true)
    {
        let lx: Basic = match logx {
            Some(l) => l.clone(),
            None => log(x)?,
        };
        let n_o: Basic =
            crate::core::order::getn(&o)?.ok_or_else(|| PolyError::Type("an order without n".to_string()))?;
        // not SymPy's: with the logarithm of the coefficient, which is of the same order as the other
        // terms of a sum once log(x) is a symbol of its own (digamma(3/x) is log(3) - log(x) + o(1)): the
        // limit of 1 - digamma(3*x) + digamma(x) at oo was 1 (SymPy 1.14 too), it is 1 - log(3)
        let (mut c, mut ex) = crate::solvers::solvers::as_coeff_exponent(&z, x)?;
        if c.has(x) {
            (c, ex) = power_apart(&z, x)?;
        }
        let shares_the_log: bool = logx.is_some_and(|l| {
            #[allow(clippy::mutable_key_type)]
            let of_log: BTreeSet<Basic> = l.free_symbols();
            c.free_symbols().iter().any(|s| of_log.contains(s))
        });
        if ex == n_o && (c.has(x) || shares_the_log) {
            // not SymPy's: a coefficient in log(x) (loggamma(1/x) has the leading term (-log(x) - 1)/x), whose
            // logarithm was dropped though it is of the order of the other terms once log(x) is a symbol of its
            // own: digamma(loggamma(1/x)) had the leading term -logx, exp(digamma(loggamma(1/x))) that of 1/x,
            // which is (-log(x) - 1)/x, and the limit of 2 - exp(exp(digamma(loggamma(x)))/x)/x at oo was 2, it
            // is 2 - exp(-1)
            return a2(&log_of_coefficient(&c, x, logx, cdir)?, &m2(&n_o, &lx)?);
        }
        // (and of a coefficient off the real axis, where Stirling's series holds: the limit of
        // x*(digamma(I*x) - log(x) - I*pi/2) at oo was -oo*I, it is I/2)
        let off_axis: bool = crate::core::assumptions::is_number(&c) && is(&c, Predicate::extended_real) == Some(false);
        if (yes(&c, Predicate::positive) || off_axis) && ex == n_o {
            return a2(&log(&c)?, &m2(&n_o, &lx)?);
        }
        if yes(&c, Predicate::extended_negative) {
            // not SymPy's: on the negative axis digamma(z) = digamma(1 - z) - pi*cot(pi*z) has the poles of the
            // cotangent, and no leading term (digamma(-1/x) had -log(x))
            return Err(crate::error::pole_error(&format!(
                "{} has no leading term on the negative axis",
                f
            )));
        }
        return m2(&n_o, &lx);
    }
    let at: Basic = at_zero(&arg_of(f, 1), x, cdir)?;
    let small = |e: &Basic, sign: i64| -> bool {
        e.as_rational()
            .is_some_and(|r| r.is_int() && crate::numbers::rat(sign, 1) * r >= crate::numbers::Rat::ZERO)
    };
    if small(&n, 1) && small(&at, -1) {
        // not SymPy's, which has the value zoo at the poles -1, -2, ... (the limit of gamma(2*x - 1)/digamma(x
        // - 2) at 0 was 0, it is -1/2; digamma(x) had none): the leading term of the pole
        let order: Basic = a2(&n, &int(1))?;
        let distance: Basic = lead0(&s2(&arg_of(f, 1), &at)?, x)?;
        return crate::core::mul::mul(&[
            pw(&int(-1), &order)?,
            crate::functions::combinatorial::factorials::factorial(&n)?,
            pw(&distance, &neg(&order)?)?,
        ]);
    }
    same(f, vec![n, z])
}

/// `(c, e)` with `z = c*x**e`, the powers of `x` with exponents free of `x`
/// among the factors of `z` in `x**e` (`-log(x)/x` is `(-log(x), -1)`, which
/// `as_coeff_exponent` gives as `(-log(x)/x, 0)`) (`_power_apart`).
fn power_apart(z: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let mut rest: Vec<Basic> = Vec::new();
    let mut e: Basic = int(0);
    for factor in crate::core::expr::factors_of(z) {
        if factor == *x {
            e = a2(&e, &int(1))?;
        } else if matches!(factor.head(), Head::Pow) && factor.args()[0] == *x && !factor.args()[1].has(x) {
            e = a2(&e, &factor.args()[1])?;
        } else {
            rest.push(factor);
        }
    }
    Ok((crate::core::mul::mul(&rest)?, e))
}

/// `log(c)` for a coefficient `c` which is a function of `log(x)` (written
/// `logx` when given: a symbol, or a nonzero number times a symbol, `-X` in
/// Gruntz's algorithm) positive near `x = 0` from the right; `PoleError` when
/// `c` has `x` otherwise, is not known to be positive near 0, or `x` goes to
/// 0 from another direction (the logarithm of the argument is then not that
/// of `c` plus a multiple of `log(x)`) (`_log_of_coefficient`).
#[allow(clippy::mutable_key_type)]
fn log_of_coefficient(c: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let pole = |message: String| Err(crate::error::pole_error(&message));
    if !(yes(cdir, Predicate::zero) || yes(cdir, Predicate::positive)) {
        return pole(format!("the logarithm of {} from the direction {}", c, cdir));
    }
    let (lx, s, toward): (Basic, Basic, Basic) = match logx {
        None => {
            let s: Basic = crate::core::symbol::Dummy::new("logx", &[]).0;
            (s.clone(), s, Basic::atom(Head::NegativeInfinity))
        }
        Some(l) => {
            let (k, s) = crate::core::expr::as_coeff_mul(l);
            if !s.is_symbol()
                || !crate::core::assumptions::is_number(&k)
                || !yes(&k, Predicate::extended_real)
                || is(&k, Predicate::zero) != Some(false)
            {
                return pole(format!("the logarithm of {} with log({}) = {}", c, x, l));
            }
            // (logx goes to -oo)
            let toward: Basic = Basic::atom(if yes(&k, Predicate::positive) {
                Head::NegativeInfinity
            } else {
                Head::Infinity
            });
            (l.clone(), s, toward)
        }
    };
    let rule: HashMap<Basic, Basic> = HashMap::from([(log(x)?, lx.clone())]);
    let mut on_scale: Basic = c.xreplace(&rule);
    if on_scale.has(x) {
        on_scale = crate::core::function::expand_log(c, true, true, false)?.xreplace(&rule);
    }
    if on_scale.has(x) {
        return pole(format!("{} is no function of log({})", c, x));
    }
    let found: Basic = match crate::core::limits::limit(&on_scale, &s, &toward, "+") {
        Ok(found) => found,
        Err(err) if crate::core::series::caught(&err, true, true, false, true) => {
            return pole(format!("the sign of {} near 0 is not known", c));
        }
        Err(err) => return Err(err),
    };
    if matches!(found.head(), Head::Limit) || !yes(&found, Predicate::extended_positive) {
        return pole(format!("{} is not known to be positive near 0", c));
    }
    let logarithm: Basic = log(&on_scale)?;
    if logx.is_some() {
        return Ok(logarithm);
    }
    Ok(logarithm.xreplace(&HashMap::from([(lx, log(x)?)])))
}

fn digamma(f: &Basic, x: &Basic, k: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    lead(
        &crate::functions::special::gamma_functions::polygamma(&int(k), &arg_of(f, 0))?,
        x,
        logx,
        cdir,
    )
}

fn zeta(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let s: Basic = arg_of(f, 0);
    let a: Basic = if f.args().len() == 2 { arg_of(f, 1) } else { int(1) };
    let ex: Basic = match crate::core::series::leadterm(&a, x, None, &int(0)) {
        Ok((_, ex)) => ex,
        Err(e) if matches!(e, PolyError::NotImplemented(_)) && !is_not_ported(&e) => return Ok(f.clone()),
        Err(e) => return Err(e),
    };
    if yes(&ex, Predicate::negative) && is(&s, Predicate::positive) != Some(true) {
        return Err(not_implemented(String::new()));
    }
    generic(f, x, logx, cdir)
}

fn erf_like(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic, kind: Function) -> R {
    let arg: Basic = lead(&arg_of(f, 0), x, logx, cdir)?;
    let mut arg0: Basic = subs0(&arg, x)?;
    if kind != Function::Erfi && matches!(arg0.head(), Head::ComplexInfinity) {
        arg0 = limit_dir(&arg, x, *cdir == int(-1))?;
    }
    match kind {
        Function::Erf => {
            if arg.free_symbols().contains(x) && yes(&arg0, Predicate::zero) {
                return d2(&m2(&int(2), &arg)?, &sqrt(&pi())?);
            }
            // not SymPy's (erf((1 + I)*oo) unevaluated): along a ray of |arg(z)| <= pi/4, erf(z) = 1 - erfc(z) tends
            // to 1, erfc(z) ~ exp(-z**2)/(sqrt(pi)*z) tending to 0 (DLMF 7.12.1), and to -1 along the opposite rays
            if crate::functions::special::gamma_functions::infinite_direction(&arg0)?.is_some() {
                if crate::functions::special::gamma_functions::within_sector(&arg0, (1, 4), true)? {
                    return Ok(int(1));
                }
                if crate::functions::special::gamma_functions::within_sector(&neg(&arg0)?, (1, 4), true)? {
                    return Ok(int(-1));
                }
                // not SymPy's (erf(oo*I), the value oo*I): between those sectors exp(-z**2) grows,
                // -exp(-z**2)/(sqrt(pi)*z) leads (DLMF 7.12.1)
                if let Some(r) = ray(&arg0)? {
                    if r.compare(&rat(1, 4)) == Some(1) && r.compare(&rat(3, 4)) == Some(-1) {
                        let growing: Basic =
                            crate::functions::elementary::exponential::exp(&neg(&pw(&arg_of(f, 0), &int(2))?)?)?;
                        return d2(&neg(&growing)?, &m2(&sqrt(&pi())?, &arg)?);
                    }
                }
            }
            same(f, vec![arg0])
        }
        Function::Erfc => {
            if yes(&arg0, Predicate::zero) {
                return Ok(int(1));
            }
            // (DLMF 7.12.1; SymPy has 0, the value at oo); not SymPy's either (erfc((1 + I)*oo) unevaluated): the
            // first term of the asymptotic series along the rays of |arg(z)| < 3*pi/4, and 2 along the rays
            // opposite to those where erf tends to 1
            let ray: bool = crate::functions::special::gamma_functions::infinite_direction(&arg0)?.is_some()
                && arg.free_symbols().contains(x);
            if matches!(arg0.head(), Head::Infinity)
                || (ray && crate::functions::special::gamma_functions::within_sector(&arg0, (3, 4), false)?)
            {
                return d2(
                    &crate::functions::elementary::exponential::exp(&neg(&pw(&arg_of(f, 0), &int(2))?)?)?,
                    &m2(&sqrt(&pi())?, &arg)?,
                );
            }
            if ray && crate::functions::special::gamma_functions::within_sector(&neg(&arg0)?, (1, 4), true)? {
                return Ok(int(2));
            }
            same(f, vec![arg0])
        }
        _ => {
            if arg.free_symbols().contains(x) && yes(&arg0, Predicate::zero) {
                return d2(&m2(&int(2), &arg)?, &sqrt(&pi())?);
            }
            if yes(&arg0, Predicate::finite) {
                return same(f, vec![arg0]);
            }
            same(f, vec![arg])
        }
    }
}

/// The leading term of `li(arg)` for an argument `c*x**k + ...` with `c > 0`
/// and `k` other than 0: that of `Ei(log(arg))` ([`ei_on_the_log_scale`]);
/// `None` otherwise (`li_on_the_log_scale`).
pub(crate) fn li_on_the_log_scale(arg: &Basic, x: &Basic, logx: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let (c, k) = match crate::core::series::leadterm(arg, x, Some(logx), cdir) {
        Ok(found) => found,
        Err(err) if crate::core::series::caught(&err, true, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if c.has(x) || !yes(&c, Predicate::positive) || !k.as_rational().is_some_and(|v| !v.is_zero()) {
        return Ok(None);
    }
    ei_on_the_log_scale(&log(arg)?, x, logx, cdir)
}

/// The leading term of `Ei(arg)` for an argument whose leading term is `k*logx
/// + r`, free of `x` with a rational `k` other than 0 (`Ei(log(1/x))`, which is
/// `li(1/x)`): `x**k` times the coefficient `exp(-k*logx)*Ei(k*logx + r)`, of
/// the order of `1/logx` (not SymPy's, which had `Ei(-logx)` itself, a
/// coefficient of `x**0` growing like `1/x`: the limit of `li(x)*log(x)/x - 1`
/// at `oo` was -1, it is 0; sympy/sympy#32055 LG1) (`_ei_on_the_log_scale`).
#[allow(clippy::mutable_key_type)]
fn ei_on_the_log_scale(arg: &Basic, x: &Basic, logx: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let expand = crate::core::function::expand_method;
    // (a symbol of its own for logx, which Gruntz's algorithm gives as -X)
    let lx: Basic = crate::core::symbol::Dummy::new("logx", &[]).0;
    let leading: Basic = match lead(arg, x, Some(&lx), cdir) {
        Ok(found) => found,
        Err(err) if crate::core::series::caught(&err, true, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if leading.has(x) || !leading.has(&lx) {
        return Ok(None);
    }
    let k: Basic = crate::core::expr::coeff(&expand(&leading)?, &lx)?;
    if !k.as_rational().is_some_and(|v| !v.is_zero()) || expand(&s2(&leading, &m2(&k, &lx)?)?)?.has(&lx) {
        return Ok(None);
    }
    let back: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::from([(lx, logx.clone())]);
    Ok(Some(crate::core::mul::mul(&[
        pw(x, &k)?,
        crate::functions::elementary::exponential::exp(&m2(&neg(&k)?, logx)?)?,
        crate::functions::special::error_functions::integral_function(Function::Ei, &[leading.xreplace(&back)])?,
    ])?))
}

fn ei(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    if let Some(l) = logx {
        if let Some(on_scale) = ei_on_the_log_scale(&arg_of(f, 0), x, l, cdir)? {
            return Ok(on_scale);
        }
    }
    let x0: Basic = crate::core::limits::limit(&arg_of(f, 0), x, &int(0), "+")?;
    // (no direction is the positive one: the limit of log(x) + expint(1, x) at 0, by Ei(-w) and Gruntz's
    // algorithm, was -EulerGamma - I*pi)
    let positive: Basic = int(1);
    let cdir: &Basic = if *cdir == int(0) { &positive } else { cdir };
    let arg: Basic = lead(&arg_of(f, 0), x, None, cdir)?;
    let direction: Basic = crate::core::series::dir(&arg, x, cdir)?;
    if yes(&x0, Predicate::zero) {
        let (c, ex) = crate::solvers::solvers::as_coeff_exponent(&arg, x)?;
        let polar: bool = c
            .preorder()
            .iter()
            .any(|m| matches!(m.head(), Head::Function(Function::ExpPolar | Function::PolarLift)));
        if yes(&c, Predicate::extended_real)
            && is(&c, Predicate::nonnegative) != Some(true)
            && is(&c, Predicate::negative) != Some(true)
            && !polar
            && yes(&ex, Predicate::integer)
        {
            // not SymPy's: a real coefficient whose sign is not known
            // (Ei(a*x) with a real a). Ei is real on both half-lines,
            // EulerGamma + log(Abs(z)) + ..., where log(c) has the I*pi of
            // a negative c which nothing takes out (the bug: the limit of
            // Ei(a*x) - log(x) at 0 was EulerGamma + log(a) for every real
            // a, and Integral((exp(a*x) - 1)/x, (x, 0, 1)) came out as
            // Ei(a) - log(a) - EulerGamma, off by I*pi for a < 0; SymPy
            // 1.14 has the same). The I*pi of log(x) on the negative side
            // of x is taken out as for a known sign.
            let lx: Basic = match logx {
                Some(l) => l.clone(),
                None => log(x)?,
            };
            let shift: Basic = if re_negative(cdir)? {
                crate::core::mul::mul(&[ex.clone(), imaginary(), pi()])?
            } else {
                int(0)
            };
            let first: Basic = crate::core::add::add(&[
                log(&crate::functions::elementary::complexes::abs_(&c)?)?,
                m2(&ex, &lx)?,
                euler_gamma(),
            ])?;
            return s2(&first, &shift);
        }
        let term: Basic = log_term(&arg, x, logx)?;
        if yes(&c, Predicate::negative) && yes(&ex, Predicate::integer) && yes(cdir, Predicate::negative) {
            // not SymPy's: a negative coefficient on the negative side of
            // x, where log(c) and each log(x) have their I*pi (SymPy takes
            // none out: limit(Ei(-x) - log(-x), x, 0, '-') is EulerGamma +
            // 2*I*pi there, and EulerGamma)
            return s2(&term, &crate::core::mul::mul(&[a2(&ex, &int(1))?, imaginary(), pi()])?);
        }
        if yes(&c, Predicate::positive) && yes(&ex, Predicate::integer) && yes(cdir, Predicate::negative) {
            return s2(&term, &crate::core::mul::mul(&[ex.clone(), imaginary(), pi()])?);
        }
        let shift: Basic = if re_negative(&direction)? {
            m2(&imaginary(), &pi())?
        } else {
            int(0)
        };
        return s2(&term, &shift);
    }
    if let Some(r) = ray(&x0)? {
        // not SymPy's (the function itself): off the real axis Ei(z) = I*pi*sign(im(z)) - E1(-z), whose constant
        // leads in the left half-plane and on the imaginary axis (Ei(I/x) tends to I*pi), exp(z)/z in the right
        // one (DLMF 6.12.2)
        if let Some(side @ (1 | -1)) = r.upper() {
            if let Some(position) = r.compare(&rat(1, 2)) {
                if position >= 0 {
                    return crate::core::mul::mul(&[int(i64::from(side)), imaginary(), pi()]);
                }
                return d2(&crate::functions::elementary::exponential::exp(&arg_of(f, 0))?, &arg);
            }
        }
    }
    generic(f, x, logx, cdir)
}

fn odd_integral(f: &Basic, x: &Basic, cdir: &Basic, own_arg: Basic) -> R {
    let arg: Basic = own_arg;
    let mut arg0: Basic = subs0(&arg, x)?;
    if matches!(arg0.head(), Head::NaN) {
        arg0 = limit_dir(&arg, x, re_negative(cdir)?)?;
    }
    if yes(&arg0, Predicate::zero) {
        return Ok(arg);
    }
    if is(&arg0, Predicate::infinite) != Some(true) {
        return same(f, vec![arg0]);
    }
    Ok(f.clone())
}

fn even_integral(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg: Basic = lead(&arg_of(f, 0), x, logx, cdir)?;
    let mut arg0: Basic = subs0(&arg, x)?;
    if matches!(arg0.head(), Head::NaN) {
        arg0 = limit_dir(&arg, x, re_negative(cdir)?)?;
    }
    if yes(&arg0, Predicate::zero) {
        return log_term(&arg, x, logx);
    }
    if yes(&arg0, Predicate::finite) {
        // not SymPy's: on the cut (-oo, 0) from below the value is the conjugate of the one taken there (Ci(-1 -
        // I*x) had Ci(-1), Ci(-1) - 2*I*pi is the limit; task AS1)
        if let Some(other_side) = beside_cut(f, x, 1, logx, cdir)? {
            let body: Basic = crate::core::order::remove_o(&other_side)?;
            if !yes(&body, Predicate::zero) {
                return Ok(body);
            }
        }
        return same(f, vec![arg0]);
    }
    Ok(f.clone())
}

fn fresnel(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic, sine: bool) -> R {
    let arg: Basic = lead(&arg_of(f, 0), x, logx, cdir)?;
    let mut arg0: Basic = subs0(&arg, x)?;
    if matches!(arg0.head(), Head::ComplexInfinity) {
        arg0 = limit_dir(&arg, x, re_negative(cdir)?)?;
    }
    if yes(&arg0, Predicate::zero) {
        return if sine {
            d2(&m2(&pi(), &pw(&arg, &int(3))?)?, &int(6))
        } else {
            Ok(arg)
        };
    }
    if matches!(arg0.head(), Head::Infinity | Head::NegativeInfinity) {
        let s: i64 = if matches!(arg0.head(), Head::Infinity) { 1 } else { -1 };
        return a2(&m2(&int(s), &Basic::half())?, &crate::core::order::order_at_zero(x, x)?);
    }
    same(f, vec![arg0])
}

fn arg_rule(f: &Basic, x: &Basic, cdir: &Basic) -> R {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
    let d: Basic = if *cdir == int(0) { int(1) } else { cdir.clone() };
    let z: Basic = crate::core::subs::subs(&arg_of(f, 0), x, &m2(&d, &t)?)?;
    if yes(&z, Predicate::positive) {
        return Ok(int(0));
    }
    if yes(&z, Predicate::negative) {
        return Ok(pi());
    }
    Err(crate::error::pole_error(&format!("Cannot expand {} around 0", f)))
}

/// The absolute value of the leading term of the argument, on the ray of
/// the direction (`x = cdir*t`, `t > 0`): `Abs(x**6 - x**5)` is `x**5` from
/// the right (`_abs`, not SymPy's: its `Abs` has no rule). No power of `x`
/// (a logarithm) or no leading term at all (an oscillating argument,
/// bounds) take SymPy's rule of functions.
fn abs_rule(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
    let d: Basic = if *cdir == int(0) { int(1) } else { cdir.clone() };
    let leading: Basic = lead(&arg_of(f, 0), x, logx, cdir)?;
    let (coefficient, _) = crate::solvers::solvers::as_coeff_exponent(&leading, x)?;
    let unbounded: bool = leading.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::AccumBounds | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity | Head::NaN
        )
    });
    if coefficient.free_symbols().contains(x) || unbounded {
        return generic(f, x, logx, cdir);
    }
    let on_ray: Basic = crate::core::subs::subs(&leading, x, &m2(&d, &t)?)?;
    let size: Basic = crate::functions::elementary::complexes::abs_(&on_ray)?;
    crate::core::subs::subs(&size, &t, &crate::core::mul::div(x, &d)?)
}

fn rounding(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic, up: bool) -> R {
    let arg: Basic = arg_of(f, 0);
    let mut arg0: Basic = subs0(&arg, x)?;
    let mut r: Basic = subs0(f, x)?;
    let one_sided: Basic = at_zero(&arg, x, cdir)?;
    if one_sided != arg0 && !matches!(arg0.head(), Head::NaN | Head::AccumBounds) {
        // (floor(acot(x)) at 0 from the left was floor(pi/2) = 1)
        r = same(f, vec![one_sided.clone()])?;
        arg0 = one_sided;
    }
    if matches!(arg0.head(), Head::NaN | Head::AccumBounds) {
        arg0 = limit_dir(&arg, x, re_negative(cdir)?)?;
        r = same(f, vec![arg0.clone()])?;
    }
    let finite: bool = yes(&arg0, Predicate::finite);
    if arg0.preorder().iter().any(crate::core::accumbounds::is_bounds) {
        return if finite { Ok(r) } else { lead(&arg, x, logx, cdir) };
    }
    if yes(&arg0, Predicate::infinite) || (!finite && arg0.free_symbols().is_empty()) {
        return lead(&arg, x, logx, cdir);
    }
    if !yes(cdir, Predicate::extended_real) {
        // (SymPy's rule along a direction off the real axis)
        if !finite {
            return lead(&arg, x, logx, cdir);
        }
        if arg0 == r {
            let ndir: Basic = crate::core::series::dir(&arg, x, cdir)?;
            if yes(&ndir, Predicate::negative) {
                return if up { Ok(r) } else { s2(&r, &int(1)) };
            }
            if yes(&ndir, Predicate::positive) {
                return if up { a2(&r, &int(1)) } else { Ok(r) };
            }
            return Err(not_implemented(format!("Not sure of sign of {}", ndir)));
        }
        return Ok(r);
    }
    // a finite point, or one with parameters (not SymPy's, which took the argument itself for a point whose
    // finiteness is not known: the limit of floor(x) at a was a; sympy/sympy#32055 LF7)
    crate::core::series_inverse::rounded_one_sided(&r, &arg, &arg0, x, cdir, up)?
        .ok_or_else(|| side_not_known(&arg, &arg0))
}

fn side_not_known(arg: &Basic, arg0: &Basic) -> PolyError {
    not_implemented(format!("Not sure of the side from which {} tends to {}", arg, arg0))
}

fn frac(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg: Basic = arg_of(f, 0);
    let mut arg0: Basic = subs0(&arg, x)?;
    let mut r: Basic = subs0(f, x)?;
    let one_sided: Basic = at_zero(&arg, x, cdir)?;
    if one_sided != arg0 && !matches!(arg0.head(), Head::NaN | Head::AccumBounds) {
        // (frac(acot(x)) at 0 from the left was frac(pi/2))
        r = crate::functions::elementary::integers::frac(&one_sided)?;
        arg0 = one_sided;
    }
    let real_direction: bool = yes(cdir, Predicate::extended_real);
    if yes(&arg0, Predicate::finite) && yes(&r, Predicate::zero) {
        // (frac(2 - x) + exp(-1/x) had the limit 0 at 0: no direction is the positive one)
        let distance: Basic = s2(&arg, &arg0)?;
        if real_direction {
            match crate::core::series_inverse::side_along(&distance, x, cdir)? {
                Some(-1) => return Ok(int(1)),
                Some(_) => return lead(&distance, x, logx, cdir),
                None => {}
            }
        }
        let ndir: Basic = crate::core::series::dir(&arg, x, &if *cdir != int(0) { cdir.clone() } else { int(1) })?;
        if yes(&ndir, Predicate::negative) {
            return Ok(int(1));
        }
        return lead(&distance, x, logx, cdir);
    }
    let bounded: bool = arg0.preorder().iter().any(crate::core::accumbounds::is_bounds);
    if !arg0.free_symbols().is_empty() && !bounded && !yes(&arg0, Predicate::infinite) && real_direction {
        // a point with parameters: frac(a) = a - floor(a) by the value of floor from the side (not SymPy's, which
        // took the argument when the point is not known finite: the limit of frac(x) at a was a, and that at a real
        // r from the left frac(r), which is 0 for an integer r; sympy/sympy#32055 LF7)
        let at: Basic = crate::functions::elementary::integers::floor(&arg0)?;
        let below: Basic = crate::core::series_inverse::rounded_one_sided(&at, &arg, &arg0, x, cdir, false)?
            .ok_or_else(|| side_not_known(&arg, &arg0))?;
        return s2(&arg0, &below);
    }
    if yes(&arg0, Predicate::finite) {
        return Ok(r);
    }
    if matches!(
        arg0.head(),
        Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
    ) {
        return crate::core::accumbounds::accum_bounds(&int(0), &int(1));
    }
    if bounded {
        // (not SymPy's, which takes the argument: the limit of frac(sin(x)) at oo was AccumBounds(-1, 1))
        return crate::functions::elementary::integers::frac(&arg0);
    }
    lead(&arg, x, logx, cdir)
}

fn bessel_parts(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Basic, Basic, Basic)>> {
    let (nu, z) = (arg_of(f, 0), arg_of(f, 1));
    let lead_: Basic = match lead0(&z, x) {
        Ok(l) => l,
        Err(e) if matches!(e, PolyError::NotImplemented(_)) && !is_not_ported(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let (c, ex) = crate::solvers::solvers::as_coeff_exponent(&lead_, x)?;
    Ok(Some((nu, z, lead_, c, ex)))
}

fn large_positive(c: &Basic, ex: &Basic, cdir: &Basic) -> PolyResult<bool> {
    let d: Basic = if *cdir == int(0) { int(1) } else { cdir.clone() };
    Ok(is(&m2(c, &pw(&d, ex)?)?, Predicate::negative) != Some(true))
}

fn bessel_ji(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic, modified: bool) -> R {
    let Some((nu, z, lead_, c, ex)) = bessel_parts(f, x)? else {
        return Ok(f.clone());
    };
    if yes(&ex, Predicate::positive) {
        if yes(&nu, Predicate::integer) && is(&nu, Predicate::negative) != Some(false) {
            // not SymPy's, which has the pole of gamma(nu + 1) there: 0 for nu = -2
            if !yes(&nu, Predicate::negative) {
                return Err(not_implemented(format!(
                    "Cannot proceed without knowing the sign of {}.",
                    nu
                )));
            }
            let sign: Basic = if modified { int(1) } else { pw(&int(-1), &nu)? };
            let opposite: Basic = neg(&nu)?;
            let denominator: Basic = m2(
                &pw(&int(2), &opposite)?,
                &crate::functions::special::gamma_functions::gamma(&s2(&int(1), &nu)?)?,
            )?;
            return d2(&m2(&sign, &pw(&lead_, &opposite)?)?, &denominator);
        }
        let denominator: Basic = m2(
            &pw(&int(2), &nu)?,
            &crate::functions::special::gamma_functions::gamma(&a2(&nu, &int(1))?)?,
        )?;
        return d2(&pw(&lead_, &nu)?, &denominator);
    }
    if yes(&ex, Predicate::negative) {
        if large_positive(&c, &ex, cdir)? {
            if modified {
                return d2(
                    &crate::functions::elementary::exponential::exp(&z)?,
                    &sqrt(&m2(&m2(&int(2), &pi())?, &z)?)?,
                );
            }
            let phase: Basic = s2(&z, &d2(&m2(&pi(), &a2(&m2(&int(2), &nu)?, &int(1))?)?, &int(4))?)?;
            let top: Basic = m2(
                &sqrt(&int(2))?,
                &crate::functions::elementary::trigonometric::cos(&phase)?,
            )?;
            return d2(&top, &sqrt(&m2(&pi(), &z)?)?);
        }
        return Ok(f.clone());
    }
    generic(f, x, logx, cdir)
}

fn bessel_y(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let Some((nu, z, _lead, c, ex)) = bessel_parts(f, x)? else {
        return Ok(f.clone());
    };
    if yes(&ex, Predicate::positive) {
        let half_z: Basic = d2(&z, &int(2))?;
        if yes(&nu, Predicate::negative) && is(&nu, Predicate::integer) == Some(false) {
            // (not SymPy's, whose leading term is that of log(z/2)*besselj(nu, z): DLMF 10.2.3)
            let angle: Basic = m2(&pi(), &nu)?;
            let wave: Basic = cos(&angle)?;
            let order: Basic = if yes(&wave, Predicate::zero) {
                neg(&nu)?
            } else {
                nu.clone()
            };
            let factor: Basic = if order == nu { wave } else { int(-1) };
            let bottom: Basic = m2(
                &sin(&angle)?,
                &crate::functions::special::gamma_functions::gamma(&a2(&order, &int(1))?)?,
            )?;
            return lead(&d2(&m2(&factor, &pw(&half_z, &order)?)?, &bottom)?, x, logx, &int(0));
        }
        if !yes(&nu, Predicate::nonnegative) {
            return Err(not_implemented(format!(
                "Cannot proceed without knowing the sign of {}.",
                nu
            )));
        }
        let term_one: Basic = m2(
            &m2(&d2(&int(2), &pi())?, &log(&half_z)?)?,
            &crate::functions::special::bessel::besselj(&nu, &z)?,
        )?;
        let term_two: Basic = if yes(&nu, Predicate::positive) {
            d2(
                &m2(
                    &neg(&pw(&half_z, &neg(&nu)?)?)?,
                    &crate::functions::combinatorial::factorials::factorial(&s2(&nu, &int(1))?)?,
                )?,
                &pi(),
            )?
        } else {
            int(0)
        };
        let digamma_part: Basic = s2(
            &crate::functions::special::gamma_functions::digamma(&a2(&nu, &int(1))?)?,
            &euler_gamma(),
        )?;
        let term_three: Basic = m2(
            &d2(
                &neg(&pw(&half_z, &nu)?)?,
                &m2(&pi(), &crate::functions::combinatorial::factorials::factorial(&nu)?)?,
            )?,
            &digamma_part,
        )?;
        let total: Basic = crate::core::add::add(&[term_one, term_two, term_three])?;
        return lead(&total, x, logx, &int(0));
    }
    if yes(&ex, Predicate::negative) {
        if large_positive(&c, &ex, cdir)? {
            let angle: Basic = a2(&s2(&d2(&m2(&pi(), &nu)?, &int(2))?, &z)?, &d2(&pi(), &int(4))?)?;
            let inner: Basic = a2(
                &neg(&sin(&angle)?)?,
                &d2(&m2(&int(3), &cos(&angle)?)?, &m2(&int(8), &z)?)?,
            )?;
            let value: Basic = m2(&m2(&sqrt(&int(2))?, &inner)?, &sqrt(&d2(&int(1), &z)?)?)?;
            return d2(&value, &sqrt(&pi())?);
        }
        return Ok(f.clone());
    }
    generic(f, x, logx, cdir)
}

fn bessel_k(f: &Basic, x: &Basic, logx: Option<&Basic>) -> R {
    let Some((nu, z, lead_, _c, ex)) = bessel_parts(f, x)? else {
        return Ok(f.clone());
    };
    if yes(&ex, Predicate::positive) {
        let term: Basic = if yes(&nu, Predicate::zero) {
            a2(&s2(&neg(&log(&z)?)?, &euler_gamma())?, &log(&int(2))?)?
        } else if yes(&nu, Predicate::nonzero) {
            let a: Basic = crate::functions::elementary::complexes::abs_(&nu)?;
            d2(
                &m2(
                    &crate::functions::special::gamma_functions::gamma(&a)?,
                    &pw(&d2(&z, &int(2))?, &neg(&a)?)?,
                )?,
                &int(2),
            )?
        } else {
            return Err(not_implemented(format!(
                "Cannot proceed without knowing if {} is zero or not.",
                nu
            )));
        };
        return lead(&term, x, logx, &int(0));
    }
    if yes(&ex, Predicate::negative) {
        let value: Basic = m2(
            &sqrt(&pi())?,
            &crate::functions::elementary::exponential::exp(&neg(&lead_)?)?,
        )?;
        return d2(&value, &sqrt(&m2(&int(2), &lead_)?)?);
    }
    same(f, vec![nu, lead_])
}

fn singularity(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let (z, a, n) = (arg_of(f, 0), arg_of(f, 1), arg_of(f, 2));
    if yes(&n, Predicate::negative) && yes(&n, Predicate::integer) {
        return Ok(int(0));
    }
    if !singularity_positive(f, x, cdir)? {
        return Ok(int(0));
    }
    lead(&pw(&s2(&z, &a)?, &n)?, x, logx, cdir)
}

/// Whether the singularity function `<z - a>**n` is the power near `x = 0`,
/// and not 0. SymPy looks at the side for `n = 0` only, and there at `cdir`
/// without the sign of `z - a` (the leading term of `<x + l - l>**1` is 0 for
/// it), and takes 0 for a shift of unknown sign (`singularity_positive`).
pub(crate) fn singularity_positive(f: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    let d: Basic = s2(&arg_of(f, 0), &arg_of(f, 1))?;
    let shift: Basic = subs0(&d, x)?;
    if yes(&shift, Predicate::zero) {
        return singularity_side_positive(&d, x, cdir);
    }
    if yes(&shift, Predicate::positive) {
        return Ok(true);
    }
    if yes(&shift, Predicate::negative) {
        return Ok(false);
    }
    Err(not_implemented(format!("the sign of {} is not known", shift)))
}

/// The leading term of `Heaviside` (own code: SymPy has none,
/// `NotImplementedError`) (`_heaviside`).
fn heaviside(f: &Basic, x: &Basic, cdir: &Basic) -> R {
    let arg: Basic = arg_of(f, 0);
    let shift: Basic = at_zero(&arg, x, cdir)?;
    let unknown = || not_implemented(format!("as_leading_term({}, {})", f, x));
    if yes(&shift, Predicate::zero) {
        let side: Option<i64> =
            crate::core::series_inverse::approach_side(&arg, x, cdir, crate::functions::elementary::complexes::re)?;
        return match side {
            None => Err(unknown()),
            Some(0) => Ok(arg_of(f, 1)),
            Some(1) => Ok(int(1)),
            Some(_) => Ok(int(0)),
        };
    }
    if yes(&shift, Predicate::positive) {
        return Ok(int(1));
    }
    if yes(&shift, Predicate::negative) {
        return Ok(int(0));
    }
    Err(unknown())
}

/// Whether `d`, which vanishes at `x = 0`, is positive on the side of
/// `cdir` (`singularity_side_positive`).
pub(crate) fn singularity_side_positive(d: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    let (mut coefficient, exponent) = match crate::core::series::leadterm(d, x, None, &Basic::zero()) {
        Ok(found) => found,
        Err(crate::error::PolyError::Value(_) | crate::error::PolyError::NotImplemented(_)) => {
            return Ok(*cdir != int(-1));
        }
        Err(e) => return Err(e),
    };
    if *cdir == int(-1) {
        coefficient = crate::core::mul::mul(&[coefficient, pw(&int(-1), &exponent)?])?;
    }
    Ok(!yes(&coefficient, Predicate::negative))
}

/// Whether `e` tends to `0, -1, -2, ...` at `x = 0`, a pole of `gamma`
/// (`_at_a_pole`).
fn at_a_pole(e: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    if !e.has(x) {
        return Ok(false);
    }
    let at: Basic = match limit_dir(e, x, re_negative(cdir)?) {
        Ok(found) => found,
        Err(err) if crate::core::series::caught(&err, true, true, false, true) => return Ok(false),
        Err(err) => return Err(err),
    };
    Ok(crate::core::expr::is_integer_class(&at) && at.as_rational().is_some_and(|v| *v <= crate::numbers::Rat::ZERO))
}

/// The leading term of `beta(a, b)`: that of `gamma(a)*gamma(b)/gamma(a + b)`
/// where an argument or their sum tends to a pole of `gamma`, `gamma(b)*a**(-b)`
/// where `a` goes to an infinity off the negative axis with `b` fixed; `None`
/// otherwise (own code: the beta function at a pole and at infinity, DLMF
/// 5.12.1, 5.11.12) (`beta_leading_term`).
// WAVE29: called by the beta functions of `special` (`Beta._eval_as_leading_term`)
#[allow(dead_code)]
pub(crate) fn beta_leading_term(
    a: &Basic,
    b: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::gamma as gamma_of;
    let total: Basic = a2(a, b)?;
    if at_a_pole(a, x, cdir)? || at_a_pole(b, x, cdir)? || at_a_pole(&total, x, cdir)? {
        let product: Basic = d2(&m2(&gamma_of(a)?, &gamma_of(b)?)?, &gamma_of(&total)?)?;
        return Ok(Some(lead(&product, x, logx, cdir)?));
    }
    let moves = |e: &Basic| e.free_symbols().contains(x);
    let (a, b): (&Basic, &Basic) = if moves(b) && !moves(a) { (b, a) } else { (a, b) };
    if moves(b) || !moves(a) {
        return Ok(None);
    }
    let point: Basic = match limit_dir(a, x, re_negative(cdir)?) {
        Ok(found) => found,
        Err(err) if crate::core::series::caught(&err, true, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if !ray(&point)?.is_some_and(|r| r.compare(&rat(1, 1)) == Some(-1)) {
        return Ok(None);
    }
    Ok(Some(m2(&gamma_of(b)?, &lead(&pw(a, &neg(b)?)?, x, logx, cdir)?)?))
}

/// The direction of a point `c*oo` and its angle `arg(c)/pi` in `(-1, 1]`:
/// exact (`turn`) when it is a rational number, else numerical only (`value`)
/// (`Ray`).
// WAVE29: owned by special (functions/asymptotic_rules.rs: pub struct Ray with compare(&Rat) -> Option<i32>, upper() -> Option<i32>)
struct Ray {
    turn: Option<Rat>,
    value: f64,
}

impl Ray {
    /// The sign of `|arg(c)|/pi - bound`; `None` when a numerical angle is
    /// too close to the bound to decide.
    fn compare(&self, bound: &Rat) -> Option<i32> {
        if let Some(turn) = &self.turn {
            let size: Rat = if *turn < Rat::ZERO { -turn.clone() } else { turn.clone() };
            return Some(match size.cmp(bound) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            });
        }
        let numeric: f64 = self.value.abs() - bound.to_f64().value();
        if numeric.abs() < 1e-12 {
            return None;
        }
        Some(if numeric > 0.0 { 1 } else { -1 })
    }

    /// The sign of `arg(c)`: 1 above the real axis, -1 below, 0 on it.
    fn upper(&self) -> Option<i32> {
        if let Some(turn) = &self.turn {
            return Some(if turn.is_zero() || *turn == rat(1, 1) {
                0
            } else if *turn > Rat::ZERO {
                1
            } else {
                -1
            });
        }
        if self.value.abs() < 1e-12 || (self.value.abs() - 1.0).abs() < 1e-12 {
            return None;
        }
        Some(if self.value > 0.0 { 1 } else { -1 })
    }
}

/// The [`Ray`] of a point `c*oo`; `None` for another point or a direction
/// whose angle is not found (`ray`).
// WAVE29: owned by special (functions/asymptotic_rules.rs: pub fn ray(point: &Basic) -> PolyResult<Option<Ray>>)
fn ray(point: &Basic) -> PolyResult<Option<Ray>> {
    const PREC: usize = 80;
    match point.head() {
        Head::Infinity => {
            return Ok(Some(Ray {
                turn: Some(Rat::ZERO),
                value: 0.0,
            }));
        }
        Head::NegativeInfinity => {
            return Ok(Some(Ray {
                turn: Some(rat(1, 1)),
                value: 1.0,
            }));
        }
        _ => {}
    }
    let Some(c) = crate::functions::special::gamma_functions::infinite_direction(point)? else {
        return Ok(None);
    };
    let turn: Basic = d2(&crate::functions::elementary::argument::arg(&c)?, &pi())?;
    let Some(value) = crate::core::evalf::numeric_value(&c, PREC) else {
        return Ok(None);
    };
    // (no argument at zero)
    let Some(angle) =
        crate::functions::elementary::argument::argument_value(Function::Arg, std::slice::from_ref(&value), PREC)
    else {
        return Ok(None);
    };
    let (angle, _) = crate::core::evalf::parts(&angle);
    Ok(Some(Ray {
        turn: turn.as_rational().cloned(),
        value: angle.to_f64().value() / std::f64::consts::PI,
    }))
}

/// The series of `f` where its argument tends to an inner point of its cut
/// from the side whose value `f` does not take there; `None` elsewhere.
// WAVE29: owned by special (functions/series_rules.rs: pub(crate) fn beside_cut(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>>);
// `None` until then: Ci(-1 - I*x) keeps the value Ci(-1)
#[allow(clippy::unnecessary_wraps)]
fn beside_cut(_f: &Basic, _x: &Basic, _n: i64, _logx: Option<&Basic>, _cdir: &Basic) -> PolyResult<Option<Basic>> {
    Ok(None)
}

/// The ported rule of the class of `f`, `None` when it has none
/// (`rules()[type(f).__name__]`).
pub fn leading_term_rule(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let name: &str = f.class_name();
    let found: Basic = match name {
        "LambertW" => lambertw(f, x, logx, cdir)?,
        "Factorial" => factorial(f, x, logx, cdir)?,
        "Binomial" => {
            let rewritten: Basic =
                crate::core::rewriting::rewrite(f, &[], "gamma", &crate::core::rewriting::RewriteHints::default())?;
            crate::core::series::eval_as_leading_term(&rewritten, x, logx, cdir)?
        }
        "Gamma" => gamma(f, x, cdir)?,
        "PolyGamma" => polygamma(f, x, logx, cdir)?,
        "DiGamma" => digamma(f, x, 0, logx, cdir)?,
        "TriGamma" => digamma(f, x, 1, logx, cdir)?,
        "Zeta" => {
            // Zeta._eval_as_leading_term: at the pole s = 1 the leading term of 1/(s - 1), else SymPy's rule
            match crate::functions::special::zeta_functions::zeta_leading_term_at_pole(f, x, logx, cdir)? {
                Some(found) => found,
                None => zeta(f, x, logx, cdir)?,
            }
        }
        "Erf" => erf_like(f, x, logx, cdir, Function::Erf)?,
        "Erfc" => erf_like(f, x, logx, cdir, Function::Erfc)?,
        "Erfi" => erf_like(f, x, logx, cdir, Function::Erfi)?,
        "EiNode" => ei(f, x, logx, cdir)?,
        "SiNode" => odd_integral(f, x, cdir, lead(&arg_of(f, 0), x, logx, cdir)?)?,
        "ShiNode" => odd_integral(f, x, cdir, lead(&arg_of(f, 0), x, logx, cdir)?)?,
        "CiNode" | "ChiNode" => even_integral(f, x, logx, cdir)?,
        "FresnelS" => fresnel(f, x, logx, cdir, true)?,
        "FresnelC" => fresnel(f, x, logx, cdir, false)?,
        "Arg" => arg_rule(f, x, cdir)?,
        "Abs" => abs_rule(f, x, logx, cdir)?,
        "Frac" => frac(f, x, logx, cdir)?,
        "Floor" => rounding(f, x, logx, cdir, false)?,
        "Ceiling" => rounding(f, x, logx, cdir, true)?,
        "BesselJ" => bessel_ji(f, x, logx, cdir, false)?,
        "BesselI" => bessel_ji(f, x, logx, cdir, true)?,
        "BesselY" => bessel_y(f, x, logx, cdir)?,
        "BesselK" => bessel_k(f, x, logx)?,
        "SingularityFunctionNode" => singularity(f, x, logx, cdir)?,
        // (in the table of the Python as well, whose _SYMPY_OWN_LEADING_TERM has no Heaviside: the generic
        // rule answers there and here)
        "Heaviside" => heaviside(f, x, cdir)?,
        "PolyLog" => {
            // SymPy's rule of functions, but where the argument is infinite: the function is not bounded
            // there (polylog(s, -t) grows like -log(t)**s/gamma(s + 1)) and was its own leading term; the
            // limit of polylog(2, -x)/log(x)**2 at infinity was 0 (SymPy 1.14 answers the same) and is -1/2
            let z: &Basic = &f.args()[1];
            if z.free_symbols().contains(x) {
                let d: &str =
                    if crate::core::expr::is(cdir, crate::core::assumptions::Predicate::negative) == Some(true) {
                        "-"
                    } else {
                        "+"
                    };
                let at: Basic = crate::core::limits::limit(z, x, &Basic::zero(), d)?;
                if crate::core::expr::is(&at, crate::core::assumptions::Predicate::finite) != Some(true) {
                    // (for a positive integer order, the polynomial in log(-z) of the inversion formula; task AS1)
                    let s0: &Basic = &f.args()[0];
                    let expansion: Option<Basic> = if s0.has(x) {
                        None
                    } else {
                        crate::functions::asymptotic_rules::polylog_at_infinity(s0, z, &at, 1, x)?
                    };
                    if let Some(expansion) = expansion {
                        return crate::core::series::as_leading_term(
                            &crate::core::order::remove_o(&expansion)?,
                            std::slice::from_ref(x),
                            logx,
                            cdir,
                        )
                        .map(Some);
                    }
                    return Err(crate::error::PolyError::NotImplemented(
                        "polylog has no leading term where its argument is infinite".to_string(),
                    ));
                }
            }
            // not SymPy's: at the argument 1 the function is zeta(s) for re(s) > 1 only (polylog(1/2, x) had
            // the limit zeta(1/2) = -1.46 at 1 from below, where it grows like sqrt(pi)/sqrt(1 - x))
            return crate::functions::special::zeta_functions::leading_term_at_the_argument_one(f, x, logx, cdir);
        }
        "Eis" => {
            // PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_eis._eval_as_leading_term
            if let Some(l) = logx {
                // (_eis(log(1/x)) is _eis(-logx), of the order of 1/logx: the limit of li(x)*log(x)/x - 1 at oo,
                // whose tractable form is log(x)*_eis(log(x)) - 1, was -1; sympy/sympy#32055 LG1)
                if let Some(slow) = crate::core::series::on_the_log_scale(f, x, l, cdir)? {
                    return Ok(Some(slow));
                }
            }
            let z: &Basic = &f.args()[0];
            let x0: Basic = crate::core::limits::limit(z, x, &Basic::zero(), "+")?;
            if crate::core::expr::is(&x0, crate::core::assumptions::Predicate::zero) != Some(true) {
                return Ok(None);
            }
            let rewritten: Basic = crate::functions::special::error_functions::helper_intractable(Function::Eis, z)?;
            crate::core::series::eval_as_leading_term(&rewritten, x, logx, cdir)?
        }
        _ => return Ok(None),
    };
    Ok(Some(found))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn the_powers_of_the_variable_are_taken_out_of_a_product() {
        let x: Basic = Symbol::new("x", &[]).0;
        let z: Basic = d2(&neg(&log(&x).expect("log(x)")).expect("-log(x)"), &x).expect("-log(x)/x");
        let (c, e) = power_apart(&z, &x).expect("the parts");
        assert_eq!(c, neg(&log(&x).expect("log(x)")).expect("-log(x)"));
        assert_eq!(e, int(-1));
    }

    #[test]
    fn rays_and_their_sides() {
        let up: Ray = ray(&m2(&imaginary(), &Basic::oo()).expect("oo*I"))
            .expect("no error")
            .expect("a ray");
        assert_eq!(up.upper(), Some(1));
        assert_eq!(up.compare(&rat(1, 2)), Some(0));
        assert_eq!(up.compare(&rat(1, 4)), Some(1));
        assert!(ray(&int(3)).expect("no error").is_none());
    }
}
