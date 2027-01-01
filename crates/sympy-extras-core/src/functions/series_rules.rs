//! Port of `sympy_extras/functions/_series_rules.py`: the series expansions
//! of the special functions with an `_eval_nseries` of their own in SymPy,
//! by class name. A rule gives `None` where SymPy calls the generic
//! expansion of functions and that one is not available here; the caller
//! then falls back. (`sinc` has no head in the Rust core.)

// PORTED FROM SYMPY: the _eval_nseries methods of LambertW (exponential.py),
// Abs, sign, arg (complexes.py), gamma, loggamma (gamma_functions.py),
// expint, Ei, TrigonometricIntegral, li, Li (error_functions.py),
// SingularityFunction (singularity_functions.py), elliptic_k, elliptic_e
// (elliptic_integrals.py), floor, ceiling, frac (integers.py), polylog
// (zeta_functions.py), besselj, bessely, besseli, besselk (bessel.py) of
// sympy/functions (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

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
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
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
fn arg(f: &Basic, i: usize) -> Basic {
    f.args()[i].clone()
}
fn apply(f: Function, args: &[Basic]) -> R {
    crate::core::function::rebuild_evaluated(&Basic::new(Head::Function(f), args.to_vec()), args.to_vec())
}
fn ns(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    crate::core::series::eval_nseries(e, x, n, logx, cdir)
}
fn ns0(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    ns(e, x, n, logx, &int(0))
}
fn generic(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    crate::core::series::generic_function_nseries_pub(f, x, n, logx, cdir)
}
fn limit0(e: &Basic, x: &Basic) -> R {
    crate::core::limits::limit(e, x, &int(0), "+")
}
fn subs0(e: &Basic, x: &Basic) -> R {
    crate::core::subs::subs(e, x, &int(0))
}
fn order_xn(x: &Basic, n: i64) -> R {
    crate::core::order::order_at_zero(&pw(x, &int(n))?, x)
}
fn remove_o(e: &Basic) -> R {
    crate::core::order::remove_o(e)
}
fn mexpand(e: &Basic) -> R {
    crate::core::function::expand_mul(&crate::core::function::expand_multinomial(e, true)?, true)
}
fn truncate(e: &Basic, o: &Basic) -> R {
    remove_o(&a2(&mexpand(e)?, o)?)
}
fn is_zero_number(e: &Basic) -> bool {
    e.is_number_node() && *e == int(0)
}
fn re_negative(cdir: &Basic) -> PolyResult<bool> {
    Ok(yes(
        &crate::functions::elementary::complexes::re(cdir)?,
        Predicate::negative,
    ))
}
fn limit_dir(e: &Basic, x: &Basic, cdir: &Basic) -> R {
    crate::core::limits::limit(e, x, &int(0), if re_negative(cdir)? { "-" } else { "+" })
}
fn is_integer_node(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Rational {
            integer_class: true,
            ..
        }
    )
}
fn int_of(e: &Basic) -> PolyResult<i64> {
    if !is_integer_node(e) {
        return Err(PolyError::Type(format!(
            "cannot determine truth value of Relational {} > 0",
            e
        )));
    }
    Ok(i64::try_from(&crate::numbers::numer(e.as_rational().expect("an integer"))).unwrap_or(0))
}
fn ceiling(e: &Basic) -> R {
    crate::functions::elementary::integers::rounding(Function::Ceiling, e)
}
fn factorial(e: &Basic) -> R {
    crate::functions::combinatorial::factorials::factorial(e)
}
fn gamma(e: &Basic) -> R {
    crate::functions::special::gamma_functions::gamma(e)
}
fn digamma(e: &Basic) -> R {
    crate::functions::special::gamma_functions::digamma(e)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn accum(lo: i64, hi: i64) -> R {
    crate::core::accumbounds::accum_bounds(&int(lo), &int(hi))
}
fn positive_rational(e: &Basic) -> Option<crate::numbers::Rat> {
    if !matches!(e.head(), Head::Rational { .. }) {
        return None;
    }
    e.as_rational().filter(|r| **r > crate::numbers::Rat::ZERO).cloned()
}
fn is_not_ported(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(crate::error::NOT_PORTED_PREFIX))
}
/// `z.leadterm(x)` with `ValueError` and `NotImplementedError` as `None`.
fn leadterm_or_none(z: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    match crate::core::series::leadterm(z, x, None, &int(0)) {
        Ok(found) => Ok(Some(found)),
        Err(e)
            if matches!(e, PolyError::Value(_))
                || (matches!(e, PolyError::NotImplemented(_)) && !is_not_ported(&e)) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

fn lambertw(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    if f.args().len() != 1 {
        return lambertw_on_cut(f, &arg(f, 1), x, n, logx, cdir);
    }
    let at: Basic = limit0(&arg(f, 0), x)?;
    if !yes(&at, Predicate::zero) {
        // not SymPy's, which takes the series in powers of the argument here too: LambertW(x + 1) had the
        // constant term 97/24, and LambertW(x - exp(-1)) + 1 the limit 1 at 0
        let branch_point: Basic = a2(&at, &crate::functions::elementary::exponential::exp(&int(-1))?)?;
        if yes(&branch_point, Predicate::zero) {
            return lambertw_at_branch_point(&arg(f, 0), x, n, logx, cdir);
        }
        return lambertw_on_cut(f, &int(0), x, n, logx, cdir);
    }
    let a: Basic = crate::core::series::nseries(&arg(f, 0), x, n, logx, &int(0))?;
    let lt: Basic = crate::core::series::as_leading_term(&a, std::slice::from_ref(x), logx, &int(0))?;
    // not SymPy's, which takes the exponent of a power only: the leading term I*sqrt(x) (a product) counted as
    // of order 1, and LambertW(I*sqrt(x)) was I*sqrt(x) + x + O(x**3) without the terms of x**(3/2), x**2 and
    // x**(5/2)
    let mut lte: Basic = crate::solvers::solvers::as_coeff_exponent(&lt, x)?.1;
    if positive_rational(&lte).is_none() {
        lte = if lt.is_pow() { lt.args()[1].clone() } else { int(1) };
    }
    let top: Basic = ceiling(&d2(&int(n), &lte)?)?;
    let top: i64 = int_of(&top)?;
    let mut s: Basic = int(0);
    if top >= 1 {
        let mut terms: Vec<Basic> = Vec::new();
        for k in 1..top {
            let c: Basic = d2(
                &m2(&pw(&int(-1), &int(k - 1))?, &pw(&int(k), &int(k - 2))?)?,
                &factorial(&int(k - 1))?,
            )?;
            terms.push(m2(&c, &pw(&a, &int(k))?)?);
        }
        s = crate::core::function::expand_multinomial(&add_all(&terms)?, true)?;
    }
    Ok(Some(a2(&s, &order_xn(x, n)?)?))
}

/// `gamma(a + 1)` at a pole (SymPy raises a `PoleError`) (`_factorial`).
fn factorial_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let at: Basic = limit0(&arg(f, 0), x)?;
    if yes(&at, Predicate::integer) && yes(&at, Predicate::negative) {
        return Ok(Some(ns(&gamma(&a2(&arg(f, 0), &int(1))?)?, x, n, logx, cdir)?));
    }
    generic(f, x, n, logx, cdir)
}

/// The Taylor series at a regular point, of the branch which continues
/// `LambertW(a, k)` from the side `cdir` when `a` starts on the cut (SymPy: of
/// the branch `k` from both sides) (`_lambertw_on_cut`).
fn lambertw_on_cut(f: &Basic, k: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let expanded: Basic = crate::core::function::expand_method(f)?;
    if expanded != *f {
        return Ok(Some(ns(&expanded, x, n, logx, cdir)?));
    }
    let a: Basic = arg(f, 0);
    let arg0: Basic = subs0(&a, x)?;
    if k.has(x) || is(&arg0, Predicate::finite) == Some(false) {
        return generic(f, x, n, logx, cdir);
    }
    let branch: Basic = crate::functions::leading_terms::lambertw_branch(&a, k, &arg0, x, cdir)?;
    if branch == *k {
        return generic(f, x, n, logx, cdir);
    }
    let args: Vec<Basic> = if yes(&branch, Predicate::zero) {
        vec![a]
    } else {
        vec![a, branch]
    };
    generic(
        &crate::functions::elementary::exponential::lambertw_node(args),
        x,
        n,
        logx,
        cdir,
    )
}

/// The series of `LambertW(a)` where `a` tends to `-exp(-1)`:
/// `Sum(mu_k*p**k)`, `p = sqrt(2*(E*a + 1))` (Corless, Gonnet, Hare,
/// Jeffrey and Knuth, On the Lambert W function, 1996, eq. 4.22-4.24)
/// (`_lambertw_at_branch_point`).
fn lambertw_at_branch_point(a: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    use crate::numbers::{rat, Rat};
    let inside: Basic = m2(&int(2), &a2(&m2(&Basic::atom(Head::Exp1), a)?, &int(1))?)?;
    let inner: Basic = crate::core::function::expand_method(&inside)?;
    let (_, order_of) = crate::core::series::leadterm(&inner, x, logx, &int(0))?;
    let Some(order_of) = order_of.as_rational().filter(|r| **r > Rat::ZERO).cloned() else {
        return Ok(None);
    };
    let mut top: usize = 1;
    while rat(top as i64, 2) * &order_of < rat(n, 1) {
        top += 1;
    }
    let p: Basic = remove_o(&ns(&pw(&inner, &Basic::half())?, x, n + 1, logx, cdir)?)?;
    let mut mu: Vec<Rat> = vec![rat(-1, 1), rat(1, 1)];
    let mut alpha: Vec<Rat> = vec![rat(2, 1), rat(-1, 1)];
    for k in 2..=top {
        let mut sum: Rat = Rat::ZERO;
        for j in 2..k {
            sum += &mu[j] * &mu[k + 1 - j];
        }
        let kk: i64 = k as i64;
        let first: Rat = rat(kk - 1, kk + 1) * (&mu[k - 2] * rat(1, 2) + &alpha[k - 2] * rat(1, 4));
        let next: Rat = first - &sum * rat(1, 2) - &mu[k - 1] * rat(1, kk + 1);
        alpha.push(sum);
        mu.push(next);
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in mu.iter().enumerate().take(top + 1) {
        terms.push(m2(&Basic::from_rational(c.clone()), &pw(&p, &int(k as i64))?)?);
    }
    let whole: Basic = crate::core::function::expand_multinomial(&add_all(&terms)?, true)?;
    Ok(Some(a2(&whole, &order_xn(x, n)?)?))
}

fn abs_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> OptR {
    // sign(direction)*series is the absolute value of a real argument
    // only; of a complex one it is sqrt(re**2 + im**2) on a real x
    // (sympy/sympy#31275, V211, V215)
    let real_x: Basic = crate::core::symbol::Dummy::new("x", &[(Predicate::real, true)]).0;
    let on_real: Basic = crate::core::subs::subs(&arg(f, 0), x, &real_x)?;
    if crate::core::expr::is(&on_real, Predicate::extended_real) != Some(true) {
        use crate::functions::elementary::complexes::{im, re};
        let imaginary: Basic = im(&on_real)?;
        // an imaginary part 0 (sin(1 + 1/x), real where it is defined) is
        // the real case below: its modulus sqrt(re**2) gives Abs(re) back
        // on a new real x, without end
        let modulus: Basic = pw(
            &a2(&pw(&re(&on_real)?, &int(2))?, &pw(&imaginary, &int(2))?)?,
            &Basic::half(),
        )?;
        let parts_known: bool = imaginary != int(0)
            && !modulus
                .preorder()
                .iter()
                .any(|node| matches!(node.head(), Head::Function(Function::Re | Function::Im)) && node.has(&real_x));
        let has_abs: bool = modulus
            .preorder()
            .iter()
            .any(|node| matches!(node.head(), Head::Function(Function::Abs)));
        if parts_known && !has_abs {
            return Ok(Some(crate::core::subs::subs(
                &ns0(&modulus, &real_x, n, logx)?,
                &real_x,
                x,
            )?));
        }
    }
    let mut direction: Basic = crate::core::series::leadterm(&arg(f, 0), x, None, &int(0))?.0;
    if let Some(l) = logx {
        let lx: Basic = log(x)?;
        if direction.has(&lx) {
            direction = crate::core::subs::subs(&direction, &lx, l)?;
        }
    }
    let s: Basic = ns0(&arg(f, 0), x, n, logx)?;
    Ok(Some(crate::core::function::expand_default(&m2(
        &crate::functions::elementary::complexes::sign(&direction)?,
        &s,
    )?)?))
}

/// The series of `sign(a) = a/|a|` for an argument `a` which is not real for
/// real `x` and has the finite value `a0 != 0` at 0, with `|a| = sqrt(re(a)**2 +
/// im(a)**2)`; `None` for a real argument (whose sign is constant near the
/// point) or parts not known. SymPy's `sign(a0)`, a constant without an order
/// term, claimed that `sign(1 + I*x)` is 1 (sympy/sympy#32055 LS14;
/// docs/conventions.md, "Branches, signs and symbolic exponents in series")
/// (`_complex_sign`).
fn complex_sign(a: &Basic, a0: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> OptR {
    use crate::functions::elementary::complexes::{im, re};
    if !yes(a0, Predicate::finite) {
        return Ok(None);
    }
    let real_x: Basic = crate::core::symbol::Dummy::new("x", &[(Predicate::real, true)]).0;
    let on_real: Basic = crate::core::subs::subs(a, x, &real_x)?;
    if yes(&on_real, Predicate::extended_real) {
        return Ok(None);
    }
    let imaginary_part: Basic = im(&on_real)?;
    if yes(&imaginary_part, Predicate::zero) {
        return Ok(None);
    }
    let square: Basic = a2(&pw(&re(&on_real)?, &int(2))?, &pw(&imaginary_part, &int(2))?)?;
    let modulus: Basic = pw(&square, &Basic::half())?;
    let unknown: bool = modulus
        .preorder()
        .iter()
        .any(|node| matches!(node.head(), Head::Function(Function::Re | Function::Im)) && node.has(&real_x));
    if unknown {
        return Ok(None);
    }
    let found: Basic = ns0(&d2(&on_real, &modulus)?, &real_x, n, logx)?;
    Ok(Some(crate::core::subs::subs(&found, &real_x, x)?))
}

fn sign_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let arg0: Basic = arg(f, 0);
    let x0: Basic = subs0(&arg0, x)?;
    if x0 != int(0) {
        if let Some(found) = complex_sign(&arg0, &x0, x, n, logx)? {
            return Ok(Some(found));
        }
        return Ok(Some(crate::core::function::rebuild_evaluated(f, vec![x0])?));
    }
    if yes(cdir, Predicate::extended_real) {
        // the side of a real argument, 0 where it is 0 near the point (not SymPy's, which takes the sign of
        // arg.dir: sign(floor(x)) at 0 from the right was 1, where floor(x) is 0; sympy/sympy#32055 LF10)
        if let Some(side) = crate::core::series_inverse::side_along(&arg0, x, cdir)? {
            return Ok(Some(int(side)));
        }
    }
    if yes(x, Predicate::positive) || *cdir == int(1) {
        // a complex argument vanishing at 0: sign(c*x**k)*sign(a/(c*x**k)), the second factor going to 1
        // (sign(x + I*x**2) was 1, sympy/sympy#32055 LS14)
        let (c, k) = match crate::core::series::leadterm(&arg0, x, logx, &int(0)) {
            Ok(found) => found,
            Err(err) if crate::core::series::caught(&err, true, true, false, true) => (int(0), int(0)),
            Err(err) => return Err(err),
        };
        if !c.has(x) && is(&c, Predicate::zero) == Some(false) && yes(&k, Predicate::extended_real) {
            let quotient: Basic = d2(&arg0, &m2(&c, &pw(x, &k)?)?)?;
            let unit: Basic = crate::polys::polytools::cancel(&crate::core::function::expand_method(&quotient)?, &[])?;
            if let Some(found) = complex_sign(&unit, &int(1), x, n, logx)? {
                let product: Basic = m2(&crate::functions::elementary::complexes::sign(&c)?, &found)?;
                return Ok(Some(crate::core::function::expand_method(&product)?));
            }
        }
    }
    // (SymPy's sign is 1 without a direction, for sign(-x) too)
    let d: Basic = crate::core::series::dir(&arg0, x, &if *cdir != int(0) { cdir.clone() } else { int(1) })?;
    Ok(Some(int(if re_negative(&d)? { -1 } else { 1 })))
}

fn arg_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    if n <= 0 {
        return Ok(Some(crate::core::order::order(&int(1), &[])?));
    }
    Ok(Some(crate::core::series::eval_as_leading_term(f, x, logx, cdir)?))
}

fn gamma_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let a: Basic = arg(f, 0);
    let x0: Basic = limit0(&a, x)?;
    if !(is_integer_node(&x0) && int_of(&x0)? <= 0) {
        return generic(f, x, n, logx, cdir);
    }
    let t: Basic = s2(&a, &x0)?;
    let rf: Basic = crate::functions::combinatorial::factorials::rf(&a, &a2(&neg(&x0)?, &int(1))?)?;
    Ok(Some(ns0(&d2(&gamma(&a2(&t, &int(1))?)?, &rf)?, x, n, logx)?))
}

/// The number of the pole `x0` of the gamma function, `0, 1, ...` for `0,
/// -1, ...`, `None` for another point.
fn pole_index(x0: &Basic) -> PolyResult<Option<i64>> {
    Ok(if is_integer_node(x0) && int_of(x0)? <= 0 {
        Some(-int_of(x0)?)
    } else {
        None
    })
}

fn loggamma_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let z: Basic = arg(f, 0);
    if let Some(m) = pole_index(&limit0(&z, x)?)? {
        // not SymPy's, which takes log(gamma(z)) at 0 and nothing at the other poles: loggamma(z) is
        // loggamma(z + m + 1) - log(z) - ... - log(z + m) with the principal logarithms, and log(gamma(z)) is
        // another branch for a negative z (the limit of loggamma(-x) - loggamma(x) at 0 was I*pi, it is -I*pi)
        let mut logarithms: Vec<Basic> = Vec::new();
        for j in 0..=m {
            logarithms.push(log(&a2(&z, &int(j))?)?);
        }
        let regular: Basic = crate::functions::special::gamma_functions::loggamma(&a2(&z, &int(m + 1))?)?;
        return Ok(Some(ns(&s2(&regular, &add_all(&logarithms)?)?, x, n, logx, cdir)?));
    }
    generic(f, x, n, logx, cdir)
}

/// `polygamma(k, z)` at a pole `-m` as `polygamma(k, z + m + 1) -
/// (-1)**k*k!*sum(1/(z + j)**(k + 1), (j, 0, m))` (the recurrence of the
/// polygamma functions, DLMF 5.5.2 and its derivatives, 5.15.5)
/// (`_polygamma`).
fn polygamma_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let (k, z) = (arg(f, 0), arg(f, 1));
    let x0: Basic = limit0(&z, x)?;
    if !(is_integer_node(&k) && int_of(&k)? >= 0) {
        return Ok(None);
    }
    let Some(m) = pole_index(&x0)? else {
        return Ok(None);
    };
    let exponent: Basic = s2(&neg(&k)?, &int(1))?;
    let mut poles: Vec<Basic> = Vec::new();
    for j in 0..=m {
        poles.push(pw(&a2(&z, &int(j))?, &exponent)?);
    }
    let regular: Basic = crate::functions::special::gamma_functions::polygamma(&k, &a2(&z, &int(m + 1))?)?;
    let singular: Basic = crate::core::mul::mul(&[pw(&int(-1), &k)?, factorial(&k)?, add_all(&poles)?])?;
    Ok(Some(ns(&s2(&regular, &singular)?, x, n, logx, cdir)?))
}

fn integral(f: Function, z: &Basic) -> R {
    apply(f, std::slice::from_ref(z))
}

fn expint_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let (nu, z) = (arg(f, 0), arg(f, 1));
    if is(&limit0(&z, x)?, Predicate::infinite) == Some(true) {
        // not SymPy's: at an argument going to an infinity the expansion
        // of the class; the rewriting below ends in Chi, which has none
        return generic(f, x, n, logx, cdir);
    }
    if !nu.has(x) && yes(&limit0(&z, x)?, Predicate::zero) {
        // (at the branch point only, not SymPy's: next to the cut the rewriting is another branch, the limit of
        // expint(2, -2 + I*x) at 0 was -2.52 + 6.28*I, the function tends to -2.52 - 6.28*I)
        if nu == int(1) {
            return Ok(Some(ns(
                &s2(&integral(Function::Shi, &z)?, &integral(Function::Chi, &z)?)?,
                x,
                n,
                logx,
                cdir,
            )?));
        }
        if is_integer_node(&nu) && int_of(&nu)? > 1 {
            let k_nu: i64 = int_of(&nu)?;
            let w: Basic = neg(&crate::functions::elementary::polar::unpolarify(&z, false)?)?;
            let polar: Basic = crate::functions::elementary::polar::exp_polar(&m2(&neg(&imaginary())?, &pi())?)?;
            let e1: Basic = s2(
                &neg(&integral(Function::Ei, &m2(&z, &polar)?)?)?,
                &m2(&imaginary(), &pi())?,
            )?;
            let nu1: Basic = s2(&nu, &int(1))?;
            let mut sum: Vec<Basic> = Vec::new();
            for k in 0..k_nu - 1 {
                sum.push(m2(&factorial(&int(k_nu - k - 2))?, &pw(&w, &int(k))?)?);
            }
            let first: Basic = m2(&d2(&pw(&w, &nu1)?, &factorial(&nu1)?)?, &e1)?;
            let second: Basic = m2(
                &d2(&crate::functions::elementary::exponential::exp(&w)?, &factorial(&nu1)?)?,
                &add_all(&sum)?,
            )?;
            return Ok(Some(ns(&a2(&first, &second)?, x, n, logx, cdir)?));
        }
        if !is_integer_node(&nu) {
            return expint_symbolic_order(&nu, &z, x, n, logx, cdir).map(Some);
        }
    }
    generic(f, x, n, logx, cdir)
}

/// `expint(nu, z)` at `z` tending to 0 for an order which is not an integer
/// (DLMF 8.19.10, `expint(nu, z) = gamma(1 - nu)*z**(nu - 1) -
/// sum((-z)**k/(k!*(1 - nu + k)))`). SymPy's generic expansion gave
/// `expint(nu, 0) - z*expint(nu - 1, 0) + ...` (for `nu = 1/3` too), which
/// lacks the term `gamma(1 - nu)*z**(nu - 1)` and is infinite for `re(nu) <
/// 1`. At an integer order the expansion has a logarithm at the power `nu -
/// 1`: an order not known to be no integer raises PoleError
/// (`_expint_symbolic_order`).
fn expint_symbolic_order(nu: &Basic, z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    use crate::error::pole_error;
    if is(nu, Predicate::integer) != Some(false) {
        return Err(pole_error(&format!(
            "Cannot expand expint({}, {}) around 0: an integer order has a logarithmic term",
            nu, z
        )));
    }
    let exponent: Option<crate::numbers::Rat> = leadterm_or_none(z, x)?.and_then(|(_, ex)| positive_rational(&ex));
    let Some(ex) = exponent else {
        return Err(pole_error(&format!("Cannot expand expint({}, {}) around 0", nu, z)));
    };
    let lead: Basic = crate::core::series::as_leading_term(z, std::slice::from_ref(x), logx, cdir)?;
    let count: i64 = int_of(&ceiling(&d2(&int(n), &Basic::from_rational(ex))?)?)? + 1;
    let one_minus_nu: Basic = s2(&int(1), nu)?;
    let mut regular: Vec<Basic> = Vec::new();
    for k in 0..count {
        let divisor: Basic = m2(&factorial(&int(k))?, &a2(&one_minus_nu, &int(k))?)?;
        regular.push(d2(&neg(&pw(&neg(z)?, &int(k))?)?, &divisor)?);
    }
    let nu1: Basic = s2(nu, &int(1))?;
    let singular: Basic = crate::core::mul::mul(&[
        gamma(&one_minus_nu)?,
        pw(&lead, &nu1)?,
        ns(&pw(&d2(z, &lead)?, &nu1)?, x, n, logx, cdir)?,
    ])?;
    a2(&singular, &ns(&add_all(&regular)?, x, n, logx, cdir)?)
}

/// Whether `z`, which tends to 0 with `x`, is known to be negative for `x`
/// near 0 on the side `cdir`: `-x` from the right, with an `x` without
/// assumptions (the limit of `log(x) - Ei(-x) + (1 - exp(-x))/x` at 0 had
/// `-I*pi`) (`_negative_on_the_side`).
fn negative_on_the_side(z: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    if !yes(cdir, Predicate::extended_real) || is(cdir, Predicate::zero) != Some(false) {
        return Ok(false);
    }
    let near: Basic = crate::core::symbol::Dummy::new("h", &[(Predicate::positive, true)]).0;
    let moved: Basic = crate::core::subs::subs(z, x, &m2(cdir, &near)?)?;
    if !yes(&moved, Predicate::extended_real) {
        return Ok(false);
    }
    let leading: Basic = crate::core::series::as_leading_term(&moved, std::slice::from_ref(&near), None, &int(0))?;
    let c: Basic = crate::solvers::solvers::as_coeff_exponent(&leading, &near)?.0;
    Ok(yes(&c, Predicate::negative))
}

fn ei_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let z: Basic = arg(f, 0);
    if yes(&limit0(&z, x)?, Predicate::zero) {
        let polar: bool = z
            .preorder()
            .iter()
            .any(|m| matches!(m.head(), Head::Function(Function::ExpPolar | Function::PolarLift)));
        let leading: Basic = crate::core::series::as_leading_term(&z, std::slice::from_ref(x), None, cdir)?;
        let c: Basic = crate::solvers::solvers::as_coeff_exponent(&leading, x)?.0;
        // (not SymPy's: a real argument with a negative leading coefficient is negative near 0 too, where Ei is
        // real; Ei(sin(x)) from the left, -sin(x) on the positive dummy, had I*pi + EulerGamma + log(-x) + ...)
        let negative: bool = !polar
            && (yes(&z, Predicate::negative)
                || (yes(&z, Predicate::extended_real) && yes(&c, Predicate::negative))
                || negative_on_the_side(&z, x, cdir)?);
        if !negative
            && !polar
            && yes(&c, Predicate::extended_real)
            && is(&c, Predicate::nonnegative) != Some(true)
            && is(&c, Predicate::negative) != Some(true)
        {
            // not SymPy's: a real coefficient whose sign is not known (a*x
            // with a real a). Ei is real on both half-lines, where Shi(z)
            // + Chi(z) has the I*pi of log(c) for a negative c: the
            // expansion is the one of a positive coefficient with Abs(c)
            // under the logarithm (the bug: the limit of Ei(a*x) - log(x)
            // at 0 was EulerGamma + log(a) for every real a, and
            // Integral((exp(a*x) - 1)/x, (x, 0, 1)) came out as Ei(a) -
            // log(a) - EulerGamma, off by I*pi for a < 0; SymPy 1.14 has
            // the same)
            use crate::functions::elementary::exponential::log;
            let g: Basic = add_all(&[
                integral(Function::Shi, &z)?,
                integral(Function::Chi, &z)?,
                neg(&log(&c)?)?,
                log(&crate::functions::elementary::complexes::abs_(&c)?)?,
            ])?;
            return Ok(Some(ns(&g, x, n, logx, cdir)?));
        }
        let base: Basic = a2(&integral(Function::Shi, &z)?, &integral(Function::Chi, &z)?)?;
        let g: Basic = if negative {
            s2(&base, &m2(&imaginary(), &pi())?)?
        } else {
            base
        };
        return Ok(Some(ns(&g, x, n, logx, cdir)?));
    }
    generic(f, x, n, logx, cdir)
}

fn trig_integral(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic, trig: Function) -> OptR {
    if subs0(&arg(f, 0), x)? != int(0) {
        return generic(f, x, n, logx, cdir);
    }
    let mut baseseries: Basic = ns0(&apply(trig, std::slice::from_ref(x))?, x, n, logx)?;
    let at_zero: bool = apply(trig, &[int(0)])? != int(0);
    if at_zero {
        baseseries = s2(&baseseries, &int(1))?;
    }
    baseseries = crate::core::function::replace_where(&baseseries, &|e| e.is_pow(), &|e| d2(e, &e.args()[1]))?;
    if at_zero {
        baseseries = a2(&a2(&baseseries, &euler_gamma())?, &log(x)?)?;
    }
    Ok(Some(ns(
        &crate::core::subs::subs(&baseseries, x, &arg(f, 0))?,
        x,
        n,
        logx,
        cdir,
    )?))
}

fn li_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    // a series in log(z): an expansion only where log(z) tends to 0; at
    // z = 0, where li has no expansion in powers of z and log(z), the
    // function is kept
    let z: Basic = arg(f, 0);
    let z0: Basic = crate::core::limits::limit(&z, x, &int(0), "+")?;
    if z0 == int(1) {
        // not SymPy's: as many terms as log(z) ~ x**m needs to reach x**n, and the order term of the first one
        // left out (SymPy takes n terms whatever m is: li(1 + x**(2/3)) had the term -x**2/24 of log(z)**2 and
        // lacked x**2/18 of log(z)**3, with O(x**3))
        let log_z: Basic = log(&z)?;
        let Some(m) = leadterm_or_none(&log_z, x)?.and_then(|(_, m)| positive_rational(&m)) else {
            return Ok(Some(f.clone()));
        };
        let needed: Basic = d2(&int(n), &Basic::from_rational(m))?;
        let terms: i64 = n.max(crate::core::series::ceiling_int(&needed)?);
        let mut s: Vec<Basic> = Vec::new();
        for k in 1..terms {
            s.push(d2(&pw(&log_z, &int(k))?, &m2(&factorial(&int(k))?, &int(k))?)?);
        }
        // li(z) = Ei(log(z)) is real on (0, 1), where log(z) < 0: log(-log(z)) there (not SymPy's, which had
        // li(1 - x) = I*pi + EulerGamma + log(x) + ...); log(x) < 0 near 0 in the coefficient (li(1 +
        // x*log(x)))
        let mut loglog: Basic = log(&log_z)?;
        let minus_log: Basic = crate::core::symbol::Dummy::new("L", &[(Predicate::positive, true)]).0;
        let leading: Basic = crate::core::series::as_leading_term(&log_z, std::slice::from_ref(x), None, cdir)?;
        let marked: Basic = crate::core::subs::subs(&leading, &log(x)?, &neg(&minus_log)?)?;
        let c: Basic = crate::solvers::solvers::as_coeff_exponent(&marked, x)?.0;
        if (yes(&z, Predicate::extended_real) && yes(&c, Predicate::negative))
            || negative_on_the_side(&s2(&z, &int(1))?, x, cdir)?
        {
            loglog = log(&neg(&log_z)?)?;
        }
        let whole: Basic = a2(&a2(&euler_gamma(), &loglog)?, &add_all(&s)?)?;
        let remainder: Basic = crate::core::order::order_at_zero(&pw(&log_z, &int(terms))?, x)?;
        return Ok(Some(a2(&ns(&whole, x, n, logx, cdir)?, &remainder)?));
    }
    if is(&z0, Predicate::finite) == Some(false) && !matches!(z0.head(), Head::ComplexInfinity) {
        // not SymPy's (the function itself): li(z) = Ei(log(z)) at an infinite argument, on the scale of log(z)
        if let Some(found) = crate::functions::asymptotic_rules::li_at_infinity(&z, &z0, n, x)? {
            return Ok(Some(found));
        }
    }
    if yes(&z0, Predicate::zero) || crate::core::expr::is(&z0, Predicate::finite) != Some(true) {
        return Ok(Some(f.clone()));
    }
    generic(f, x, n, logx, cdir)
}

fn offset_li_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> OptR {
    let li = |z: &Basic| integral(Function::LogIntegral, z);
    Ok(Some(ns0(&s2(&li(&arg(f, 0))?, &li(&int(2))?)?, x, n, logx)?))
}

fn singularity_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let (z, a, p) = (arg(f, 0), arg(f, 1), arg(f, 2));
    if yes(&p, Predicate::negative) && yes(&p, Predicate::integer) {
        return Ok(Some(int(0)));
    }
    if !crate::functions::leading_terms::singularity_positive(f, x, cdir)? {
        return Ok(Some(int(0)));
    }
    // (SymPy passes the exponent as the order, its n is rebound)
    if yes(&p, Predicate::zero) {
        return Ok(Some(int(1)));
    }
    Ok(Some(ns(&pw(&s2(&z, &a)?, &p)?, x, n, logx, cdir)?))
}

fn elliptic_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic, first: Basic) -> OptR {
    if f.args().len() != 1 {
        return generic(f, x, n, logx, cdir);
    }
    let m: Basic = arg(f, 0);
    let hyp: Basic = crate::functions::special::hyper::hyper(&[first, Basic::half()], &[int(1)], &m)?;
    let g: Basic = m2(&d2(&pi(), &int(2))?, &hyp)?;
    use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
    Ok(Some(hyperexpand(&ns0(&g, x, n, logx)?, false, Rewrite::Default, None)?))
}

fn round_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic, up: bool) -> OptR {
    let a: Basic = arg(f, 0);
    let mut arg0: Basic = subs0(&a, x)?;
    let mut r: Basic = subs0(f, x)?;
    if matches!(arg0.head(), Head::NaN) {
        arg0 = limit_dir(&a, x, cdir)?;
        r = crate::core::function::rebuild_evaluated(f, vec![arg0.clone()])?;
    }
    if yes(&arg0, Predicate::infinite) {
        let s: Basic = ns(&a, x, n, logx, cdir)?;
        if n <= 0 {
            return Ok(Some(a2(
                &s,
                &crate::core::order::order(&int(1), &[(x.clone(), int(0))])?,
            )?));
        }
        let bounds: Basic = if up { accum(0, 1)? } else { accum(-1, 0)? };
        return Ok(Some(crate::core::accumbounds::ab_add(&bounds, &s)?));
    }
    if yes(cdir, Predicate::extended_real) && (arg0 == r || !arg0.free_symbols().is_empty()) {
        // the side of each part of the argument (not SymPy's arg.dir, which never ends for exp(-1/x) and takes a
        // complex direction for a real sign; sympy/sympy#32055 LG21, LF15)
        return match crate::core::series_inverse::rounded_one_sided(&r, &a, &arg0, x, cdir, up)? {
            Some(found) => Ok(Some(found)),
            None => Err(PolyError::NotImplemented(format!(
                "Not sure of the side from which {} tends to {}",
                a, arg0
            ))),
        };
    }
    if arg0 == r {
        let ndir: Basic = crate::core::series::dir(&a, x, &if *cdir != int(0) { cdir.clone() } else { int(1) })?;
        if yes(&ndir, Predicate::negative) {
            return Ok(Some(if up { r } else { s2(&r, &int(1))? }));
        }
        if yes(&ndir, Predicate::positive) {
            return Ok(Some(if up { a2(&r, &int(1))? } else { r }));
        }
        return Err(PolyError::NotImplemented(format!("Not sure of sign of {}", ndir)));
    }
    Ok(Some(r))
}

fn frac_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let a: Basic = arg(f, 0);
    let arg0: Basic = subs0(&a, x)?;
    let r: Basic = subs0(f, x)?;
    if yes(&arg0, Predicate::infinite) {
        if n <= 0 {
            return Ok(Some(crate::core::order::order(&int(1), &[(x.clone(), int(0))])?));
        }
        let o: Basic = crate::core::order::order(&pw(x, &int(n))?, &[(x.clone(), int(0))])?;
        return Ok(Some(crate::core::accumbounds::ab_add(&accum(0, 1)?, &o)?));
    }
    let distance: Basic = s2(&a, &arg0)?;
    let res: Basic = ns(&distance, x, n, logx, cdir)?;
    if yes(&r, Predicate::zero) {
        if yes(cdir, Predicate::extended_real) {
            if let Some(side) = crate::core::series_inverse::side_along(&distance, x, cdir)? {
                return Ok(Some(a2(&res, &int(if side == -1 { 1 } else { 0 }))?));
            }
        }
        let ndir: Basic = crate::core::series::dir(&a, x, &if *cdir != int(0) { cdir.clone() } else { int(1) })?;
        return Ok(Some(a2(
            &res,
            &int(if yes(&ndir, Predicate::negative) { 1 } else { 0 }),
        )?));
    }
    Ok(Some(a2(&res, &r)?))
}

fn polylog_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let (nu, z) = (arg(f, 0), arg(f, 1));
    let mut z0: Basic = subs0(&z, x)?;
    if matches!(z0.head(), Head::NaN) {
        z0 = limit_dir(&z, x, cdir)?;
    }
    if yes(&z0, Predicate::zero) {
        let Some((_, ex)) = leadterm_or_none(&z, x)? else {
            return Ok(Some(f.clone()));
        };
        if yes(&ex, Predicate::positive) {
            let newn: i64 = int_of(&ceiling(&d2(&int(n), &ex)?)?)?;
            let o: Basic = order_xn(x, n)?;
            let r: Basic = remove_o(&ns(&z, x, n, logx, cdir)?)?;
            if is_zero_number(&r) {
                return Ok(Some(o));
            }
            let mut term: Basic = r.clone();
            let mut terms: Vec<Basic> = vec![term.clone()];
            for k in 2..newn {
                term = m2(&term, &r)?;
                terms.push(d2(&term, &pw(&int(k), &nu)?)?);
            }
            return Ok(Some(a2(&add_all(&terms)?, &o)?));
        }
    }
    generic(f, x, n, logx, cdir)
}

fn bessel_head(f: &Basic, x: &Basic, n: i64) -> PolyResult<Option<(Basic, Basic, Basic, i64)>> {
    let (nu, z) = (arg(f, 0), arg(f, 1));
    let Some((_, ex)) = leadterm_or_none(&z, x)? else {
        return Ok(None);
    };
    let newn: i64 = if yes(&ex, Predicate::positive) {
        int_of(&ceiling(&d2(&int(n), &ex)?)?)?
    } else {
        0
    };
    Ok(Some((nu, z, ex, newn)))
}

/// Whether `z` is its own leading term in `x` (`_is_monomial`).
fn is_monomial(z: &Basic, x: &Basic) -> PolyResult<bool> {
    let lead: Basic = match crate::core::series::as_leading_term(z, std::slice::from_ref(x), None, &int(0)) {
        Ok(l) => l,
        Err(PolyError::Value(_) | PolyError::NotImplemented(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    Ok(yes(
        &crate::core::function::expand_mul(&s2(z, &lead)?, true)?,
        Predicate::zero,
    ))
}

/// The series of a Bessel function of an argument which is not a
/// monomial in `x`: the series in the argument itself, in which `z` is
/// put and expanded (`_bessel_composed`).
#[allow(clippy::too_many_arguments)]
fn bessel_composed(
    f: &Basic,
    nu: &Basic,
    z: &Basic,
    newn: i64,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
    with_log: bool,
) -> R {
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let rebuilt: Basic = crate::core::function::rebuild_evaluated(f, vec![nu.clone(), t.clone()])?;
    let inner: Basic = remove_o(&ns(&rebuilt, &t, newn, None, &int(1))?)?;
    let body: Basic = remove_o(&ns(&crate::core::subs::subs(&inner, &t, z)?, x, n, logx, cdir)?)?;
    let bound: Basic = if with_log && logx.is_none() {
        m2(&pw(x, &int(n))?, &log(x)?)?
    } else {
        pw(x, &int(n))?
    };
    a2(&body, &crate::core::order::order_at_zero(&bound, x)?)
}

fn bessel_ji(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic, modified: bool) -> OptR {
    let Some((nu, z, ex, newn)) = bessel_head(f, x, n)? else {
        return Ok(Some(f.clone()));
    };
    if !yes(&ex, Predicate::positive) {
        return generic(f, x, n, logx, cdir);
    }
    if !is_monomial(&z, x)? {
        return Ok(Some(bessel_composed(f, &nu, &z, newn, x, n, logx, cdir, false)?));
    }
    let o: Basic = order_xn(x, n)?;
    // the monomial and its square are not truncated at O(x**n) as in SymPy
    let r: Basic = d2(&z, &int(2))?;
    let t: Basic = mexpand(&pw(&r, &int(2))?)?;
    let mut term: Basic = d2(&pw(&r, &nu)?, &gamma(&a2(&nu, &int(1))?)?)?;
    let mut s: Vec<Basic> = vec![term.clone()];
    let mut count: i64 = (newn + 1) / 2;
    if yes(&nu, Predicate::negative) {
        // the terms are r**(nu + 2*k): more of them lie below x**n
        count = count.max((int_of(&ceiling(&s2(&d2(&int(n), &ex)?, &nu)?)?)? + 1) / 2);
    }
    for k in 1..count {
        let signed: Basic = if modified { t.clone() } else { neg(&t)? };
        term = m2(&term, &d2(&signed, &m2(&int(k), &a2(&nu, &int(k))?)?)?)?;
        term = truncate(&term, &o)?;
        s.push(term.clone());
    }
    Ok(Some(a2(&add_all(&s)?, &o)?))
}

fn bessel_y(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let Some((nu, z, ex, newn)) = bessel_head(f, x, n)? else {
        return Ok(Some(f.clone()));
    };
    if yes(&ex, Predicate::positive) {
        let whole: Option<bool> = is(&nu, Predicate::integer);
        if whole == Some(false) {
            // (not SymPy's, which has no expansion: DLMF 10.2.3)
            use crate::functions::elementary::trigonometric::{cos, sin};
            use crate::functions::special::bessel::besselj;
            let angle: Basic = m2(&pi(), &nu)?;
            let both: Basic = s2(&m2(&cos(&angle)?, &besselj(&nu, &z)?)?, &besselj(&neg(&nu)?, &z)?)?;
            return Ok(Some(ns(&d2(&both, &sin(&angle)?)?, x, n, logx, cdir)?));
        }
        if whole.is_none() {
            // the node bessely(nu, 0) counted as finite: x*bessely(nu, x) tended to 0 for every nu
            return Err(PolyError::NotImplemented(
                "bessely expansion is only implemented for a known kind of order".to_string(),
            ));
        }
    }
    if !(yes(&ex, Predicate::positive) && yes(&nu, Predicate::integer)) {
        return generic(f, x, n, logx, cdir);
    }
    if !is_monomial(&z, x)? {
        return Ok(Some(bessel_composed(f, &nu, &z, newn, x, n, logx, cdir, true)?));
    }
    let bn: Basic = crate::functions::special::bessel::besselj(&nu, &z)?;
    let a: Basic = ns(
        &m2(&m2(&d2(&int(2), &pi())?, &log(&d2(&z, &int(2))?)?)?, &bn)?,
        x,
        n,
        logx,
        cdir,
    )?;
    let (mut b, mut c): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
    let o: Basic = order_xn(x, n)?;
    // neither the monomial nor its square truncated at O(x**n)
    let r: Basic = d2(&z, &int(2))?;
    let t: Basic = mexpand(&pw(&r, &int(2))?)?;
    let k_nu: i64 = int_of(&nu)?;
    if k_nu > 0 {
        let mut term: Basic = d2(&m2(&pw(&r, &neg(&nu)?)?, &factorial(&s2(&nu, &int(1))?)?)?, &pi())?;
        b.push(term.clone());
        for k in 1..k_nu {
            let denom: i64 = (k_nu - k) * k;
            term = m2(
                &term,
                &if denom == 0 {
                    d2(&t, &int(k))?
                } else {
                    d2(&t, &int(denom))?
                },
            )?;
            term = truncate(&term, &o)?;
            b.push(term.clone());
        }
    }
    let mut p: Basic = d2(&pw(&r, &nu)?, &m2(&pi(), &factorial(&nu)?)?)?;
    c.push(m2(&p, &s2(&digamma(&a2(&nu, &int(1))?)?, &euler_gamma())?)?);
    for k in 1..(newn + 1) / 2 {
        p = m2(&p, &d2(&neg(&t)?, &m2(&int(k), &a2(&int(k), &nu)?)?)?)?;
        p = truncate(&p, &o)?;
        let digammas: Basic = a2(&digamma(&a2(&a2(&int(k), &nu)?, &int(1))?)?, &digamma(&int(k + 1))?)?;
        c.push(m2(&p, &digammas)?);
    }
    Ok(Some(s2(&s2(&a, &add_all(&b)?)?, &add_all(&c)?)?))
}

fn bessel_k(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let Some((nu, z, ex, newn)) = bessel_head(f, x, n)? else {
        return Ok(Some(f.clone()));
    };
    if !yes(&ex, Predicate::positive) {
        return generic(f, x, n, logx, cdir);
    }
    if !is_monomial(&z, x)? {
        if yes(&nu, Predicate::integer) || yes(&nu, Predicate::noninteger) {
            let with_log: bool = yes(&nu, Predicate::integer);
            return Ok(Some(bessel_composed(f, &nu, &z, newn, x, n, logx, cdir, with_log)?));
        }
        return Err(PolyError::NotImplemented(
            "besselk expansion is only implemented for real order".to_string(),
        ));
    }
    let r: Basic = d2(&z, &int(2))?;
    let o: Basic = order_xn(x, n)?;
    if yes(&nu, Predicate::integer) {
        let bn: Basic = crate::functions::special::bessel::bessel(Function::BesselI, &[nu.clone(), z.clone()])?;
        let a: Basic = ns(
            &m2(&m2(&pw(&int(-1), &s2(&nu, &int(1))?)?, &log(&d2(&z, &int(2))?)?)?, &bn)?,
            x,
            n,
            logx,
            cdir,
        )?;
        let (mut b, mut c): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
        let t: Basic = mexpand(&pw(&r, &int(2))?)?;
        let k_nu: i64 = int_of(&nu)?;
        if k_nu > 0 {
            let mut term: Basic = d2(&m2(&pw(&r, &neg(&nu)?)?, &factorial(&s2(&nu, &int(1))?)?)?, &int(2))?;
            b.push(term.clone());
            for k in 1..k_nu {
                term = m2(&term, &d2(&t, &int((k - k_nu) * k))?)?;
                term = truncate(&term, &o)?;
                b.push(term.clone());
            }
        }
        let mut p: Basic = d2(
            &m2(&pw(&r, &nu)?, &pw(&int(-1), &nu)?)?,
            &m2(&int(2), &factorial(&nu)?)?,
        )?;
        c.push(m2(&p, &s2(&digamma(&a2(&nu, &int(1))?)?, &euler_gamma())?)?);
        for k in 1..(newn + 1) / 2 {
            p = m2(&p, &d2(&t, &m2(&int(k), &a2(&int(k), &nu)?)?)?)?;
            p = truncate(&p, &o)?;
            let digammas: Basic = a2(&digamma(&a2(&a2(&int(k), &nu)?, &int(1))?)?, &digamma(&int(k + 1))?)?;
            c.push(m2(&p, &digammas)?);
        }
        return Ok(Some(add_all(&[a, add_all(&b)?, add_all(&c)?, o])?));
    }
    if yes(&nu, Predicate::noninteger) {
        // the terms are r**(2*k -+ nu), of the orders (2*k -+ nu)*ex in x
        let newn_a: i64 = int_of(&ceiling(&a2(&d2(&int(n), &ex)?, &nu)?)?)?;
        let newn_b: i64 = int_of(&ceiling(&s2(&d2(&int(n), &ex)?, &nu)?)?)?;
        let rf = crate::functions::combinatorial::factorials::rf;
        let mut terms: Vec<Basic> = Vec::new();
        for k in 0..(newn_a + 1) / 2 {
            let kk: Basic = int(k);
            let den: Basic = m2(&m2(&int(2), &rf(&s2(&int(1), &nu)?, &kk)?)?, &factorial(&kk)?)?;
            terms.push(mexpand(&d2(
                &m2(&gamma(&nu)?, &pw(&r, &s2(&int(2 * k), &nu)?)?)?,
                &den,
            )?)?);
        }
        let a_part: Basic = add_all(&terms)?;
        let mut terms: Vec<Basic> = Vec::new();
        for k in 0..(newn_b + 1) / 2 {
            let kk: Basic = int(k);
            let den: Basic = m2(&m2(&int(2), &rf(&a2(&nu, &int(1))?, &kk)?)?, &factorial(&kk)?)?;
            terms.push(mexpand(&d2(
                &m2(&gamma(&neg(&nu)?)?, &pw(&r, &a2(&int(2 * k), &nu)?)?)?,
                &den,
            )?)?);
        }
        return Ok(Some(add_all(&[a_part, add_all(&terms)?, o])?));
    }
    Err(PolyError::NotImplemented(
        "besselk expansion is only implemented for real order".to_string(),
    ))
}

/// The ported rule of the class of `f` (`rules()[type(f).__name__]`):
/// `None` when it has none or it falls back.
/// Whether the second argument `z` of `f(a, z)` tends to 0, `a` free of `x`.
fn vanishing_argument(a: &Basic, z: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    if a.has(x) {
        return Ok(false);
    }
    let mut z0: Basic = subs0(z, x)?;
    if matches!(z0.head(), Head::NaN) {
        z0 = limit_dir(z, x, cdir)?;
    }
    Ok(yes(&z0, Predicate::zero))
}

/// `lowergamma(a, z)` at an argument `z` tending to 0, `a` free of `x` and
/// not a pole (DLMF 8.7.1, `z**a*sum((-z)**k/(k!*(a + k)))`; SymPy's generic
/// expansion by derivatives gave `0**(a - 1)*x`, and PoleError for a number
/// `a`) (`_lowergamma`).
fn lowergamma_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let (a, z) = (arg(f, 0), arg(f, 1));
    if !vanishing_argument(&a, &z, x, cdir)? {
        return Ok(None);
    }
    if yes(&a, Predicate::integer) && yes(&a, Predicate::nonpositive) {
        return Ok(None);
    }
    let Some(ex) = leadterm_or_none(&z, x)?.and_then(|(_, ex)| positive_rational(&ex)) else {
        return Ok(None);
    };
    let ex: Basic = Basic::from_rational(ex);
    // z**a = lead**a*(z/lead)**a, the second factor a power series; the series of the rest to the order of the
    // whole (for a rational a)
    let lead: Basic = crate::core::series::as_leading_term(&z, std::slice::from_ref(x), logx, cdir)?;
    let rational: bool = matches!(a.head(), Head::Rational { .. });
    let mut shifted: i64 = n;
    if rational {
        shifted = int_of(&ceiling(&s2(&int(n), &m2(&ex, &a)?)?)?)?.max(1);
    }
    let count: i64 = int_of(&ceiling(&d2(&int(shifted), &ex)?)?)? + 1;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..count {
        let divisor: Basic = m2(&factorial(&int(k))?, &a2(&a, &int(k))?)?;
        terms.push(d2(&pw(&neg(&z)?, &int(k))?, &divisor)?);
    }
    let rest: Basic = m2(&pw(&d2(&z, &lead)?, &a)?, &add_all(&terms)?)?;
    let series: Basic = m2(&pw(&lead, &a)?, &ns(&rest, x, shifted, logx, cdir)?)?;
    if rational {
        // (the order distributed and cut at x**n: the series of gamma(a) - lowergamma(a, x) lost its terms after
        // the first with the order inside the product)
        return Ok(Some(a2(
            &crate::core::function::expand_mul(&series, true)?,
            &order_xn(x, n)?,
        )?));
    }
    Ok(Some(series))
}

/// `uppergamma(a, z)` at an argument `z` tending to 0, `a` free of `x`
/// (PoleError before), by DLMF 8.2.3 and 8.4.13, `uppergamma(a, z) =
/// gamma(a) - lowergamma(a, z)`, `uppergamma(-m, z) = z**(-m)*expint(m + 1,
/// z)`; `None` for an `a` which may be a pole of `gamma` without being known
/// to be one (`_uppergamma`).
fn uppergamma_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let (a, z) = (arg(f, 0), arg(f, 1));
    if !vanishing_argument(&a, &z, x, cdir)? {
        return Ok(None);
    }
    if is_integer_node(&a) && !yes(&a, Predicate::positive) {
        let integral: Basic = apply(Function::Expint, &[s2(&int(1), &a)?, z.clone()])?;
        return Ok(Some(ns(&m2(&pw(&z, &a)?, &integral)?, x, n, logx, cdir)?));
    }
    if !(is(&a, Predicate::integer) == Some(false) || yes(&a, Predicate::positive)) {
        return Ok(None);
    }
    let lower: Basic = apply(Function::LowerGamma, &[a.clone(), z])?;
    Ok(Some(ns(&s2(&gamma(&a)?, &lower)?, x, n, logx, cdir)?))
}

// WAVE29: owned by limits (`_at_a_pole` of `_leading_terms.py`, to be taken from `leading_terms.rs`)
/// Whether `e` tends to `0, -1, -2, ...` at `x = 0`, a pole of `gamma`
/// (`_at_a_pole`).
fn at_a_pole(e: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    if !e.has(x) {
        return Ok(false);
    }
    match limit_dir(e, x, cdir) {
        Ok(at) => Ok(is_integer_node(&at) && !yes(&at, Predicate::positive)),
        Err(error) if crate::core::series::caught(&error, true, true, false, true) => Ok(false),
        Err(error) => Err(error),
    }
}

// own code: the beta function at a pole of gamma (DLMF 5.12.1)
/// `beta(a, b) = gamma(a)*gamma(b)/gamma(a + b)` where `a`, `b` or `a + b`
/// tends to `0, -1, ...` (SymPy: PoleError, as for `beta(x, 2)` at 0, which is
/// `1/x - 1 + ...`); `None` elsewhere (`_beta`).
fn beta_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    use crate::core::function::expand_default;
    let (a, b) = (arg(f, 0), arg(f, f.args().len() - 1));
    let sum: Basic = a2(&a, &b)?;
    let mut pole: bool = false;
    for e in [&a, &b, &sum] {
        if at_a_pole(e, x, cdir)? {
            pole = true;
            break;
        }
    }
    if !pole {
        return Ok(None);
    }
    let found: Basic = ns(&d2(&m2(&gamma(&a)?, &gamma(&b)?)?, &gamma(&sum)?)?, x, n, logx, cdir)?;
    let o: Option<Basic> = crate::core::order::get_o(&found)?;
    // (the coefficients of the product of three series, expanded: x*((1 - EulerGamma)**2 - EulerGamma*(-1 +
    // EulerGamma) + EulerGamma) is x)
    let body: Basic = expand_default(&remove_o(&found)?)?;
    a2(&body, &o.unwrap_or_else(|| int(0))).map(Some)
}

// own code: the Taylor series next to a branch cut, from the side whose value the function does not take on it

/// A branch cut of a function on the real axis of its argument `index`: the
/// ends of the cut (`None` for an infinite end) and the side whose value the
/// function takes on it (1 from above, -1 from below, 0 the mean of both,
/// which is real).
struct Cut {
    index: usize,
    low: Option<i64>,
    high: Option<i64>,
    convention: i64,
}

const fn cut(index: usize, low: Option<i64>, high: Option<i64>, convention: i64) -> Cut {
    Cut {
        index,
        low,
        high,
        convention,
    }
}

/// The cuts of a function (`_CUTS`).
fn cuts(name: &str) -> &'static [Cut] {
    const NEGATIVE: &[Cut] = &[cut(0, None, Some(0), 1)];
    const SECOND_NEGATIVE: &[Cut] = &[cut(1, None, Some(0), 1)];
    const MEAN: &[Cut] = &[cut(0, None, Some(0), 0)];
    const LI: &[Cut] = &[cut(0, None, Some(0), 1), cut(0, Some(0), Some(1), 0)];
    const POLYLOG: &[Cut] = &[cut(1, Some(1), None, -1)];
    const LERCH: &[Cut] = &[cut(0, Some(1), None, -1)];
    match name {
        "EiNode" => MEAN,
        "LiNode" => LI,
        "LogGamma" | "CiNode" | "ChiNode" => NEGATIVE,
        "Expint" | "LowerGamma" | "UpperGamma" | "Zeta" => SECOND_NEGATIVE,
        "PolyLog" => POLYLOG,
        "LerchPhi" => LERCH,
        _ => &[],
    }
}

/// The series of `f` where its argument tends to an inner point of its cut
/// from the side whose value `f` does not take there (`None` elsewhere): the
/// generic expansion is the one of the side taken, through the value at the
/// point (`Ei(-1 + I*x)` had the constant `Ei(-1)`, which is real, for `Ei(-1) +
/// I*pi`, `polylog(2, 2 + I*x)` that of `polylog(2, 2 - I*x)`). By Schwarz'
/// reflection `f(conjugate(z)) = conjugate(f(z))`, the other parameters real,
/// from the series of the other side; for a function which takes the mean of
/// both sides (`Ei`, `li` on `(0, 1)`) the jump `I*pi` is added (DLMF 6.2.6,
/// 6.2.8).
pub fn beside_cut(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    use crate::core::subs::{subs, subs_mapping};
    use crate::functions::elementary::complexes::{conjugate, im};
    let args: &[Basic] = f.args();
    for cut in cuts(f.class_name()) {
        let Some(z) = args.get(cut.index) else { continue };
        let others_real = || {
            args.iter()
                .enumerate()
                .all(|(j, a)| j == cut.index || (!a.has(x) && yes(a, Predicate::extended_real)))
        };
        if !z.has(x) || !others_real() {
            continue;
        }
        // (the value at 0 first, the limit only where it is undefined: this runs at every expansion of the
        // functions)
        let mut z0: Basic = subs0(z, x)?;
        if matches!(z0.head(), Head::NaN) {
            z0 = limit_dir(z, x, cdir)?;
        }
        let inner: bool = crate::core::assumptions::is_number(&z0)
            && yes(&z0, Predicate::extended_real)
            && yes(&z0, Predicate::finite)
            && match cut.low {
                Some(low) => yes(&s2(&z0, &int(low))?, Predicate::positive),
                None => true,
            }
            && match cut.high {
                Some(high) => yes(&s2(&int(high), &z0)?, Predicate::positive),
                None => true,
            };
        if !inner {
            continue;
        }
        let side: i64 = match crate::core::series_inverse::approach_side(z, x, cdir, im)? {
            Some(side) if side != 0 && side != cut.convention => side,
            _ => return Ok(None),
        };
        if cut.convention == 0 {
            return match generic(f, x, n, logx, cdir)? {
                Some(mean) => a2(&mean, &m2(&m2(&int(side), &imaginary())?, &pi())?).map(Some),
                None => Ok(None),
            };
        }
        let t: Basic = crate::core::symbol::Dummy::new("t", &[(Predicate::positive, true)]).0;
        let mut reflected: Vec<Basic> = args.to_vec();
        reflected[cut.index] = subs(&conjugate(&subs(z, x, &t)?)?, &t, x)?;
        let other: Basic = crate::core::function::rebuild_evaluated(f, reflected)?;
        let series: Basic = ns(&other, x, n, logx, cdir)?;
        let o: Option<Basic> = crate::core::order::get_o(&series)?;
        let body: Basic = remove_o(&series)?;
        let mut moved: Vec<(Basic, Basic)> = vec![(x.clone(), t.clone())];
        let mut back: Vec<(Basic, Basic)> = vec![(t, x.clone())];
        if let Some(logx) = logx {
            // (logx stands for log(x), real)
            let real_log: Basic = crate::core::symbol::Dummy::new("L", &[(Predicate::real, true)]).0;
            moved.push((logx.clone(), real_log.clone()));
            back.push((real_log, logx.clone()));
        }
        let conjugated: Basic = subs_mapping(&conjugate(&subs_mapping(&body, &moved)?)?, &back)?;
        return match o {
            Some(o) => a2(&conjugated, &o).map(Some),
            None => Ok(Some(conjugated)),
        };
    }
    Ok(None)
}

/// The expansion of `f` by the rule of its class, next to a cut of the
/// function by [`beside_cut`] first (`rules`, `_with_cuts`).
pub fn series_rule(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    if let Some(found) = beside_cut(f, x, n, logx, cdir)? {
        return Ok(Some(found));
    }
    match f.class_name() {
        "Beta" => beta_rule(f, x, n, logx, cdir),
        "LambertW" => lambertw(f, x, n, logx, cdir),
        "Sinc" => {
            // PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:sinc._eval_nseries
            // (SymPy rebinds x to the argument and expands in it: fixed, in x)
            let a: Basic = arg(f, 0);
            let quotient: Basic = d2(&crate::functions::elementary::trigonometric::sin(&a)?, &a)?;
            Ok(Some(ns0(&quotient, x, n, logx)?))
        }
        "Abs" => abs_rule(f, x, n, logx),
        "Sign" => sign_rule(f, x, n, logx, cdir),
        "Arg" => arg_rule(f, x, n, logx, cdir),
        "Factorial" => factorial_rule(f, x, n, logx, cdir),
        "PolyGamma" => polygamma_rule(f, x, n, logx, cdir),
        "Gamma" => gamma_rule(f, x, n, logx, cdir),
        "LogGamma" => loggamma_rule(f, x, n, logx, cdir),
        "Expint" => expint_rule(f, x, n, logx, cdir),
        "LowerGamma" => lowergamma_rule(f, x, n, logx, cdir),
        "UpperGamma" => uppergamma_rule(f, x, n, logx, cdir),
        "EiNode" => ei_rule(f, x, n, logx, cdir),
        "Eis" => {
            // PORTED FROM SYMPY: sympy/functions/special/error_functions.py:_eis._eval_nseries
            let z: Basic = arg(f, 0);
            if !yes(&limit0(&z, x)?, Predicate::zero) {
                return Ok(None);
            }
            let rewritten: Basic = crate::functions::special::error_functions::helper_intractable(Function::Eis, &z)?;
            Ok(Some(crate::core::series::eval_nseries(
                &rewritten,
                x,
                n,
                logx,
                &Basic::zero(),
            )?))
        }
        "BesselIs" | "BesselKs" => {
            // PORTED FROM SYMPY: sympy/functions/special/bessel.py:_besseli._eval_nseries
            // (and _besselk's): with an argument which tends to 0 the series of
            // exp(-z)*besseli(nu, z) (exp(z)*besselk(nu, z)), otherwise the
            // generic one of an application
            // (unless the argument is infinite, where the helper has its expansion; SymPy 1.14 asks whether
            // the order, its first argument, tends to 0: the function of order 0 was then written
            // exp(-z)*besseli(0, z) at an infinite z; an order which tends to 0 at a finite argument is
            // still written so, the series in the order being that of besseli)
            let nu: Basic = arg(f, 0);
            if yes(&limit0(&arg(f, 1), x)?, Predicate::infinite) {
                return Ok(None);
            }
            let (z, besself, sign) = if f.class_name() == "BesselIs" {
                (arg(f, 1), Function::BesselI, -1)
            } else {
                (arg(f, 1), Function::BesselK, 1)
            };
            let value: Basic = crate::functions::apply_function(besself, &[nu, z.clone()])?;
            let weight: Basic = crate::functions::elementary::exponential::exp(&m2(&int(sign), &z)?)?;
            let rewritten: Basic = m2(&weight, &value)?;
            Ok(Some(crate::core::series::eval_nseries(
                &rewritten,
                x,
                n,
                logx,
                &Basic::zero(),
            )?))
        }
        "LiNode" => li_rule(f, x, n, logx, cdir),
        "OffsetLiNode" => offset_li_rule(f, x, n, logx),
        "SingularityFunctionNode" => singularity_rule(f, x, n, logx, cdir),
        "EllipticK" => elliptic_rule(f, x, n, logx, cdir, Basic::half()),
        "EllipticE" => elliptic_rule(f, x, n, logx, cdir, Basic::from_rational(crate::numbers::rat(-1, 2))),
        "Floor" => round_rule(f, x, n, logx, cdir, false),
        "Ceiling" => round_rule(f, x, n, logx, cdir, true),
        "Frac" => frac_rule(f, x, n, logx, cdir),
        "PolyLog" => polylog_rule(f, x, n, logx, cdir),
        "BesselJ" => bessel_ji(f, x, n, logx, cdir, false),
        "BesselI" => bessel_ji(f, x, n, logx, cdir, true),
        "BesselY" => bessel_y(f, x, n, logx, cdir),
        "BesselK" => bessel_k(f, x, n, logx, cdir),
        "SiNode" => trig_integral(f, x, n, logx, cdir, Function::Sin),
        "CiNode" => trig_integral(f, x, n, logx, cdir, Function::Cos),
        "ShiNode" => trig_integral(f, x, n, logx, cdir, Function::Sinh),
        "ChiNode" => trig_integral(f, x, n, logx, cdir, Function::Cosh),
        _ => Ok(None),
    }
}
