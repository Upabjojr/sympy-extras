//! Tractable forms of special functions for Gruntz's algorithm, port of
//! `sympy_extras/functions/special/_tractable.py`.
//!
//! Gruntz's algorithm (`crate::core::limits`) puts a function which has no
//! tractable form (a form in exponentials, logarithms and functions varying
//! as powers) in the comparability class of its argument: it must vary at
//! most as a power of its argument where the argument goes. The functions
//! here grow or decay exponentially in an argument going to infinity, and
//! are written there as an exponential times a helper function tending to a
//! constant (as SymPy writes `erf(z) = 1 - _erfs(z)*exp(-z**2)`):
//!
//! * the Lerch transcendent and the functions it contains, as the order `s`
//!   goes to `+oo` with `z` and `a > 0` fixed: `lerchphi(z, s, a) =
//!   a**(-s) + z*(a + 1)**(-s) + z**2*(a + 2)**(-s)*_lerchs(z, s, a + 2)`,
//!   `_lerchs(z, s, b) = b**s*lerchphi(z, s, b)` tending to 1 (the series
//!   `sum(z**k*(1 + k/b)**(-s))`, DLMF 25.14.1, its terms `k >= 1` going
//!   to 0 faster than any power of `1/s`); `zeta(s, a) = lerchphi(1, s,
//!   a)` (DLMF 25.11.1), `dirichlet_eta(s, a) = lerchphi(-1, s, a)`,
//!   `polylog(s, z) = z*lerchphi(z, s, 1)` (DLMF 25.14.3). For a fixed
//!   `z` off `(1, oo)`: the integral `lerchphi(z, s, a) = 1/gamma(s)*
//!   int_0^oo t**(s - 1)*exp(-a*t)/(1 - z*exp(-t)) dt` (DLMF 25.14.5) has
//!   the same expansion as `s` goes to `oo`, the weight concentrating at
//!   `t = s/a`.
//!
//! A helper whose argument goes to infinity in a sum of the same class as
//! the variable of the expansion (`_lerchs(log(x), ...)`, whose terms `(1 +
//! k/b)**(-log(x))` are powers of `x`) is still a constant to the leading
//! term: its expansion `1 + O(w**n)` makes a difference with 1 vanish to
//! every order, and the limit stays unevaluated, never wrong.
//!
//! The helpers are the heads [`Function::LerchTail`],
//! [`Function::UpperGammaTail`], [`Function::IncompleteGammaShifted`],
//! [`Function::IncompleteGammaTail`], [`Function::StruveTail`] and
//! [`Function::ConfluentTail`] (`TractableHelper`): they vary as a power of their arguments where they
//! go, and are written back by [`rewrite_intractable`] once the limit is
//! found.
//!
//! References
//! ==========
//!
//! 1. F. W. J. Olver et al. (eds.), *NIST Digital Library of Mathematical
//!    Functions*, <https://dlmf.nist.gov>, chapter 25.
//! 2. D. Gruntz, *On Computing Limits in a Symbolic Manipulation System*,
//!    PhD thesis, ETH Zurich, 1996, chapter 5 (the tractable forms of the
//!    special functions).

use std::collections::HashMap;

use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::Complex;
use crate::core::expr::{factors_of, is, is_expr, is_integer_class, is_true};
use crate::core::float::evaluated_floats;
use crate::core::limits::{limit, rewrite_tractable_at};
use crate::core::mul::mul;
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::core::series::caught;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::complexes::{abs_, conjugate};
use crate::functions::elementary::exponential::{exp, log};
use crate::functions::special::bessel::{besseli, bessely};
use crate::functions::special::bessel_asymptotics::hankel_coefficient;
use crate::functions::special::error_functions::eis;
use crate::functions::special::gamma_functions::{gamma, lowergamma, uppergamma};
use crate::functions::special::incomplete_gamma_uniform::{tail_polynomials, transition_body};
use crate::functions::special::struve::{struveh, struvel};
use crate::functions::special::zeta_functions::{bernoulli_polynomial, lerchphi, polylog, zeta_value};
use crate::numbers::numer;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn neg(e: &Basic) -> R {
    mul(&[Basic::negative_one(), e.clone()])
}

fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}

fn function(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    }
}

/// `e.limit(x, 0)`, from the right.
fn limit_at_zero(e: &Basic, x: &Basic) -> R {
    limit(e, x, &Basic::zero(), "+")
}

fn as_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    crate::core::series::as_leading_term(e, std::slice::from_ref(x), logx, cdir)
}

fn order(e: &Basic, x: &Basic) -> R {
    crate::core::order::order(e, &[(x.clone(), Basic::zero())])
}

/// Whether the head is one of the helpers of this module
/// (`TractableHelper`).
pub fn is_tractable_helper(f: Function) -> bool {
    matches!(
        f,
        Function::LerchTail
            | Function::UpperGammaTail
            | Function::IncompleteGammaShifted
            | Function::IncompleteGammaTail
            | Function::StruveTail
            | Function::ConfluentTail
    )
}

/// A helper of the arguments `args`, evaluated (`apply`): the node, except
/// over accumulation bounds and for floats.
pub fn helper(f: Function, args: &[Basic]) -> R {
    if evaluate() {
        if let Some(over) = crate::functions::elementary::bounds::over_bounds(f, args)? {
            return Ok(over);
        }
    }
    evaluated_floats(Basic::new(Head::Function(f), args.to_vec()))
}

/// `_lerchs(z, s, b) = b**s*lerchphi(z, s, b)`, the tail of the Lerch series
/// as the order `s` goes to `+oo` (it tends to 1 there), evaluated
/// (`lerchs`).
pub fn lerchs(z: &Basic, s: &Basic, b: &Basic) -> R {
    helper(Function::LerchTail, &[z.clone(), s.clone(), b.clone()])
}

/// `_uppergammas(a, z) = z**(1 - a)*exp(z)*uppergamma(a, z)`, which tends to
/// 1 as `z` goes to `oo` (DLMF 8.11.2: the series of `(a - 1)*(a - 2)*...*(a
/// - k)/z**k`), evaluated (`uppergammas`).
pub fn uppergammas(a: &Basic, z: &Basic) -> R {
    helper(Function::UpperGammaTail, &[a.clone(), z.clone()])
}

/// `_gammashift(kind, d, z) = z**(1/2 - a)*exp(z)*uppergamma(a, z)` with `a = z
/// - d` (`kind = 0`), or the same with `lowergamma` (`kind = 1`), for a fixed
/// `d`: it tends to `sqrt(pi/2)` as `z` goes to `oo`, with the expansion in
/// powers of `1/sqrt(z)` of Temme's transition region
/// ([`transition_body`]; DLMF 8.11.12 at `d = 0`), evaluated (`gammashift`;
/// gaps round, task LS). The power of the argument, not of the order, is taken
/// out: two functions of one argument have one exponential and power in front.
pub fn gammashift(kind: i64, d: &Basic, z: &Basic) -> R {
    helper(Function::IncompleteGammaShifted, &[int(kind), d.clone(), z.clone()])
}

/// `_gammatail(lam, a) = (lam - 1)*a*(lam*a)**(-a)*exp(lam*a)*uppergamma(a,
/// lam*a)` for a fixed `lam > 1`, and `-(lam -
/// 1)*a*(lam*a)**(-a)*exp(lam*a)*lowergamma(a, lam*a)` for a fixed `0 < lam <
/// 1`: it tends to 1 as `a` goes to `oo`, with the series of
/// `(-1)**k*b_k(lam)/((lam - 1)**(2*k)*a**k)` (DLMF 8.11.6, 8.11.7), evaluated
/// (`gammatail`; gaps round, task LS).
pub fn gammatail(lam: &Basic, a: &Basic) -> R {
    helper(Function::IncompleteGammaTail, &[lam.clone(), a.clone()])
}

/// `_struvek(nu, z) = struveh(nu, z) - bessely(nu, z)` (`modified = 0`) and
/// `_struvem(nu, z) = struvel(nu, z) - besseli(nu, z)` (`modified = 1`),
/// which vary as powers of `z` as `z` goes to `oo`: the series of `(+-1)**(k
/// + 1)*gamma(k + 1/2)*(z/2)**(nu - 2*k - 1)/(pi*gamma(nu + 1/2 - k))` (DLMF
/// 11.6.1, 11.6.2, 11.2.5, 11.2.6). The order is a rational number.
/// `_struvetail(modified, nu, z)`, evaluated (`struve_tail`).
pub fn struve_tail(modified: i64, nu: &Basic, z: &Basic) -> R {
    helper(Function::StruveTail, &[int(modified), nu.clone(), z.clone()])
}

/// `_confluenttail(kind, a, b, z)`, evaluated (`confluent_tail`): the
/// power-like factors of functions which are an exponential times a power
/// series in `1/z` as a real `z` goes to `oo` (`ConfluentTail`):
///
/// * `kind = 0`: `exp(z/2)*whitw(a, b, z) ~
///   z**a*sum((1/2 + b - a)_j*(1/2 - b - a)_j*(-z)**(-j)/j!)` (DLMF 13.19.3);
/// * `kind = 1`: `exp(z**2/4)*pcfd(a, z) ~
///   z**a*sum((-1)**j*(-a)_(2j)/(j!*(2*z**2)**j))` (DLMF 12.9.1), `b = 0`;
/// * `kind = 2`, `3`: `exp(-+I*z)*hankel1(a, z)`, `exp(+-I*z)*hankel2(a, z) ~
///   sqrt(2/(pi*z))*exp(-+I*(a*pi/2 + pi/4))*sum((+-I)**j*a_j(a)*z**(-j))`
///   (DLMF 10.17.5, 10.17.6), `b = 0`.
pub fn confluent_tail(kind: i64, a: &Basic, b: &Basic, z: &Basic) -> R {
    helper(Function::ConfluentTail, &[int(kind), a.clone(), b.clone(), z.clone()])
}

/// The first argument of `_confluenttail`, -1 when it is no integer.
fn confluent_kind(kind: &Basic) -> i64 {
    if !is_integer_class(kind) {
        return -1;
    }
    kind.as_rational()
        .and_then(|q| i64::try_from(&numer(q)).ok())
        .unwrap_or(-1)
}

/// `sympy_extras.functions.hankel1` or `hankel2` of `(nu, z)`, evaluated.
fn hankel(f: Function, nu: &Basic, z: &Basic) -> R {
    crate::functions::special::bessel::bessel(f, &[nu.clone(), z.clone()])
}

/// The helper `f` of the arguments `args` in the functions it stands for
/// (`rewrite_intractable`): `b**s*lerchphi(z, s, b)`, `z**(1 -
/// a)*exp(z)*uppergamma(a, z)`, `z**(1/2 - a)*exp(z)*uppergamma(a, z)` (or
/// `lowergamma`) with `a = z - d`, `(lam - 1)*a*(lam*a)**(-a)*exp(lam*a)` times
/// `uppergamma(a, lam*a)` or `-lowergamma(a, lam*a)`, `struveh(nu, z) - bessely(nu, z)` or
/// `struvel(nu, z) - besseli(nu, z)`, the function times its exponential
/// ([`confluent_tail`]); `None` for another head.
pub fn rewrite_intractable(f: Function, args: &[Basic]) -> OptR {
    Ok(Some(match (f, args) {
        (Function::LerchTail, [z, s, b]) => mul(&[pow(b, s)?, lerchphi(z, s, b)?])?,
        (Function::UpperGammaTail, [a, z]) => {
            mul(&[pow(z, &add(&[Basic::one(), neg(a)?])?)?, exp(z)?, uppergamma(a, z)?])?
        }
        (Function::IncompleteGammaShifted, [kind, d, z]) => {
            let a: Basic = add(&[z.clone(), neg(d)?])?;
            let value: Basic = if *kind == Basic::one() {
                lowergamma(&a, z)?
            } else {
                uppergamma(&a, z)?
            };
            mul(&[pow(z, &add(&[Basic::half(), neg(&a)?])?)?, exp(z)?, value])?
        }
        (Function::IncompleteGammaTail, [lam, a]) => {
            let z: Basic = mul(&[lam.clone(), a.clone()])?;
            let above: Basic = add(&[lam.clone(), Basic::negative_one()])?;
            let below: bool = is_true(&above, Predicate::negative);
            let factor: Basic = mul(&[above, a.clone(), pow(&z, &neg(a)?)?, exp(&z)?])?;
            if below {
                mul(&[Basic::negative_one(), factor, lowergamma(a, &z)?])?
            } else {
                mul(&[factor, uppergamma(a, &z)?])?
            }
        }
        (Function::StruveTail, [modified, nu, z]) => {
            if *modified == Basic::one() {
                add(&[struvel(nu, z)?, neg(&besseli(nu, z)?)?])?
            } else {
                add(&[struveh(nu, z)?, neg(&bessely(nu, z)?)?])?
            }
        }
        (Function::ConfluentTail, [kind, a, b, z]) => match confluent_kind(kind) {
            0 => mul(&[
                exp(&crate::core::mul::div(z, &int(2))?)?,
                crate::functions::special::whittaker::whitw(a, b, z)?,
            ])?,
            1 => mul(&[
                exp(&crate::core::mul::div(&pow(z, &int(2))?, &int(4))?)?,
                crate::functions::special::parabolic_cylinder::pcfd(a, z)?,
            ])?,
            2 => mul(&[
                exp(&mul(&[Basic::negative_one(), Basic::imaginary_unit(), z.clone()])?)?,
                hankel(Function::Hankel1, a, z)?,
            ])?,
            _ => mul(&[
                exp(&mul(&[Basic::imaginary_unit(), z.clone()])?)?,
                hankel(Function::Hankel2, a, z)?,
            ])?,
        },
        _ => return Ok(None),
    }))
}

fn intractable_node(e: &Basic) -> R {
    function(e)
        .map(|f| rewrite_intractable(f, e.args()))
        .transpose()?
        .flatten()
        .ok_or_else(|| PolyError::NotImplemented(String::new()))
}

/// Whether the argument of the expansion of the helper goes to `+oo` as `x`
/// goes to 0, and the others are free of `x` (`_to_infinity`): the order of
/// `_lerchs`, the last argument of the others.
fn to_infinity(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let args: &[Basic] = e.args();
    let place: usize = if e.is_function(Function::LerchTail) {
        1
    } else {
        args.len() - 1
    };
    if !args[place].has(x) || args.iter().enumerate().any(|(i, a)| i != place && a.has(x)) {
        return Ok(false);
    }
    Ok(is_infinity(&limit_at_zero(&args[place], x)?))
}

/// The first `n` terms of the series of `_confluenttail`
/// (`ConfluentTail.asymptotic_terms`).
fn confluent_terms(kind: i64, a: &Basic, b: &Basic, z: &Basic, n: i64) -> PolyResult<Vec<Basic>> {
    use crate::functions::combinatorial::factorials::{factorial, rf};
    let half: Basic = Basic::half();
    let minus: Basic = Basic::negative_one();
    let mut terms: Vec<Basic> = Vec::new();
    for j in 0..n {
        let sign: Basic = int(if j % 2 == 0 { 1 } else { -1 });
        if kind == 0 {
            let c: Basic = mul(&[
                rf(&add(&[half.clone(), b.clone(), neg(a)?])?, &int(j))?,
                rf(&add(&[half.clone(), neg(b)?, neg(a)?])?, &int(j))?,
            ])?;
            terms.push(mul(&[
                c,
                crate::core::mul::div(&sign, &factorial(&int(j))?)?,
                pow(z, &add(&[a.clone(), int(-j)])?)?,
            ])?);
        } else if kind == 1 {
            let c: Basic = rf(&neg(a)?, &int(2 * j))?;
            let denominator: Basic = mul(&[factorial(&int(j))?, pow(&int(2), &int(j))?])?;
            terms.push(mul(&[
                c,
                crate::core::mul::div(&sign, &denominator)?,
                pow(z, &add(&[a.clone(), int(-2 * j)])?)?,
            ])?);
        } else {
            let side: i64 = if kind == 2 { 1 } else { -1 };
            let quarter: Basic = Basic::rational(crate::numbers::Int::from(1), crate::numbers::Int::from(4))?;
            let phase: Basic = exp(&mul(&[
                int(-side),
                Basic::imaginary_unit(),
                add(&[
                    mul(&[a.clone(), Basic::pi(), half.clone()])?,
                    mul(&[Basic::pi(), quarter])?,
                ])?,
            ])?)?;
            terms.push(mul(&[
                pow(&crate::core::mul::div(&int(2), &Basic::pi())?, &half)?,
                phase,
                pow(&mul(&[int(side), Basic::imaginary_unit()])?, &int(j))?,
                hankel_coefficient(a, j)?,
                pow(z, &add(&[mul(&[minus.clone(), half.clone()])?, int(-j)])?)?,
            ])?);
        }
    }
    Ok(terms)
}

/// The first `n` terms of the asymptotic series of `_uppergammas`,
/// `_gammatail`, `_struvetail` and `_confluenttail` in `1/z` (`asymptotic_terms`).
fn asymptotic_terms(e: &Basic, z: &Basic, n: i64) -> PolyResult<Vec<Basic>> {
    if e.is_function(Function::ConfluentTail) {
        return confluent_terms(confluent_kind(&e.args()[0]), &e.args()[1], &e.args()[2], z, n);
    }
    let mut terms: Vec<Basic> = Vec::new();
    if e.is_function(Function::IncompleteGammaShifted) {
        // (its series has a route of its own: [`series_at_infinity`])
        return Err(PolyError::NotImplemented(String::new()));
    }
    if e.is_function(Function::IncompleteGammaTail) {
        let lam: &Basic = &e.args()[0];
        let square: Basic = pow(&add(&[lam.clone(), Basic::negative_one()])?, &int(2))?;
        for (k, b) in tail_polynomials(n.max(0) as usize).iter().enumerate() {
            let k: i64 = k as i64;
            let mut value: Vec<Basic> = Vec::new();
            for (i, c) in b.iter().enumerate() {
                value.push(mul(&[Basic::from_rational(c.clone()), pow(lam, &int(i as i64))?])?);
            }
            terms.push(mul(&[
                pow(&Basic::negative_one(), &int(k))?,
                add(&value)?,
                pow(&mul(&[square.clone(), z.clone()])?, &int(-k))?,
            ])?);
        }
        return Ok(terms);
    }
    if e.is_function(Function::UpperGammaTail) {
        let a: &Basic = &e.args()[0];
        let mut u: Basic = Basic::one();
        for k in 0..n {
            terms.push(mul(&[u.clone(), pow(z, &int(-k))?])?);
            u = mul(&[u, add(&[a.clone(), int(-k - 1)])?])?;
        }
        return Ok(terms);
    }
    let (modified, nu) = (&e.args()[0], &e.args()[1]);
    let half: Basic = Basic::half();
    for k in 0..n {
        let denominator: Basic = add(&[nu.clone(), half.clone(), int(-k)])?;
        if is_true(&denominator, Predicate::integer) && is_true(&denominator, Predicate::nonpositive) {
            // 1/gamma at a pole
            terms.push(Basic::zero());
            continue;
        }
        let sign: Basic = if *modified == Basic::one() {
            pow(&Basic::negative_one(), &int(k + 1))?
        } else {
            Basic::one()
        };
        terms.push(mul(&[
            sign,
            gamma(&add(&[int(k), half.clone()])?)?,
            pow(&mul(&[z.clone(), half.clone()])?, &add(&[nu.clone(), int(-2 * k - 1)])?)?,
            pow(&mul(&[Basic::pi(), gamma(&denominator)?])?, &Basic::negative_one())?,
        ])?);
    }
    Ok(terms)
}

/// The order of the remainder after `n` terms, a power of `z` (`remainder`).
fn remainder(e: &Basic, z: &Basic, n: i64) -> R {
    if e.is_function(Function::UpperGammaTail) || e.is_function(Function::IncompleteGammaTail) {
        return pow(z, &int(-n));
    }
    if e.is_function(Function::ConfluentTail) {
        let a: &Basic = &e.args()[1];
        return match confluent_kind(&e.args()[0]) {
            0 => pow(z, &add(&[a.clone(), int(-n)])?),
            1 => pow(z, &add(&[a.clone(), int(-2 * n)])?),
            _ => pow(z, &add(&[neg(&Basic::half())?, int(-n)])?),
        };
    }
    pow(z, &add(&[e.args()[1].clone(), int(-2 * n - 1)])?)
}

/// The expansion of `_gammashift` from that of the transition region, `a**(a -
/// 1/2)*exp(-a)` written `z**(a - 1/2)*exp(-z)*scale`
/// (`IncompleteGammaShifted._series_at_infinity`).
fn shifted_series(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    let (kind, d, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    let a: Basic = add(&[z.clone(), neg(d)?])?;
    let power: Basic = add(&[a.clone(), neg(&Basic::half())?])?;
    let scale: Basic = exp(&add(&[
        mul(&[power, log(&crate::core::mul::div(&a, z)?)?])?,
        d.clone(),
    ])?)?;
    transition_body(*kind == Basic::one(), &a, z, x, n, logx, &scale)?
        .ok_or_else(|| PolyError::Pole(format!("no expansion of {}", e)))
}

/// `_AtInfinity._series_at_infinity`.
fn series_at_infinity(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    if e.is_function(Function::IncompleteGammaShifted) {
        return shifted_series(e, x, n, logx);
    }
    let z: &Basic = &e.args()[e.args().len() - 1];
    let terms: Basic = add(&asymptotic_terms(e, z, n)?)?;
    add(&[
        crate::core::series::eval_nseries(&terms, x, n, logx, &Basic::zero())?,
        order(&remainder(e, z, n)?, x)?,
    ])
}

/// The value at `x = 0` of the argument of `_struvetail` when it has the
/// symbol of `logx` in it (Gruntz's `X`, which stands for `-log(w)`: `X - w`),
/// `None` otherwise (`StruveTail._at_gruntz_variable`).
fn at_gruntz_variable(e: &Basic, x: &Basic, logx: Option<&Basic>) -> OptR {
    let Some(logx) = logx else { return Ok(None) };
    if !e.is_function(Function::StruveTail) {
        return Ok(None);
    }
    let (nu, z) = (&e.args()[1], &e.args()[2]);
    if !z.has(x) || nu.has(x) {
        return Ok(None);
    }
    let at: Basic = limit_at_zero(z, x)?;
    let moving: bool = {
        let symbols = logx.free_symbols();
        at.free_symbols().iter().any(|s| symbols.contains(s))
    };
    Ok((moving && is(&at, Predicate::finite) != Some(false)).then_some(at))
}

/// The leading term of a helper (the methods `_eval_as_leading_term`).
pub fn helper_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    // an argument X - w in Gruntz's algorithm: the helper at X, which varies as a power of X; written out, the
    // functions it stands for (struvel(0, X) - besseli(0, X) and their derivatives), which vary as exp(X), were
    // coefficients of the series in w, and the limit of x**2*exp(x)*(f(x - exp(-x)) - f(x)) for f = struvel(0, x) -
    // besseli(0, x), -2/pi, was left unevaluated (known bugs, batch 39)
    if let Some(at) = at_gruntz_variable(e, x, logx)? {
        return Ok(Basic::new(
            Head::Function(Function::StruveTail),
            vec![e.args()[0].clone(), e.args()[1].clone(), at],
        ));
    }
    if to_infinity(e, x)? {
        if e.is_function(Function::LerchTail) {
            return Ok(Basic::one());
        }
        if e.is_function(Function::IncompleteGammaShifted) {
            return pow(&crate::core::mul::div(&Basic::pi(), &int(2))?, &Basic::half());
        }
        // (the first term which is not zero: those of the Struve functions of a half-integer order vanish)
        for term in asymptotic_terms(e, &e.args()[e.args().len() - 1], 8)? {
            if !is_true(&term, Predicate::zero) {
                return as_leading_term(&term, x, logx, cdir);
            }
        }
        return Err(PolyError::NotImplemented(format!("no leading term of {}", e)));
    }
    as_leading_term(&intractable_node(e)?, x, logx, cdir)
}

/// The series of a helper (the methods `_eval_nseries`).
pub fn helper_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    // (at an argument X - w the Taylor series in w, whose coefficients, the derivatives of the helper at X, are
    // helpers again: see helper_fdiff)
    if at_gruntz_variable(e, x, logx)?.is_some() {
        return crate::core::series::defined_function_nseries(e, x, n, logx, cdir);
    }
    if to_infinity(e, x)? {
        if e.is_function(Function::LerchTail) {
            // the terms k >= 1, (1 + k/b)**(-s), vanish faster than any power of 1/s
            return add(&[Basic::one(), order(&pow(x, &int(n))?, x)?]);
        }
        return series_at_infinity(e, x, n, logx);
    }
    crate::core::series::eval_nseries(&intractable_node(e)?, x, n, logx, cdir)
}

/// The asymptotic series of a helper (the methods `_eval_aseries`); `None`
/// where the rule falls back to `DefinedFunction._eval_aseries`.
pub fn helper_aseries(e: &Basic, n: i64, args0: &[Basic], x: &Basic, logx: Option<&Basic>) -> OptR {
    if e.is_function(Function::LerchTail) {
        if is_infinity(&args0[1]) {
            return Ok(Some(add(&[Basic::one(), order(&pow(x, &int(n))?, x)?])?));
        }
        return Ok(None);
    }
    let last: usize = e.args().len() - 1;
    if is_infinity(&args0[last]) && !e.args()[..last].iter().any(|a| a.has(x)) {
        return Ok(Some(series_at_infinity(e, x, n, logx)?));
    }
    Ok(None)
}

/// The derivative with respect to an argument: that of the functions which
/// the helper stands for (`fdiff`). That of `_struvetail` in its argument is a
/// helper again: `f'(nu, z) = f(nu - 1, z) - nu/z*f(nu, z)`, as the Struve
/// functions (DLMF 11.4.23, 11.4.24) and the Bessel functions `Y` and `I`
/// (DLMF 10.6.2, 10.29.2) have it.
pub fn helper_fdiff(e: &Basic, argindex: usize) -> R {
    let f: Function = function(e).ok_or_else(|| PolyError::Type(format!("{} is not a function", e)))?;
    if let (Function::StruveTail, 3, [modified, nu, z]) = (f, argindex, e.args()) {
        let before: Basic = add(&[nu.clone(), Basic::negative_one()])?;
        return add(&[
            helper(Function::StruveTail, &[modified.clone(), before, z.clone()])?,
            mul(&[neg(nu)?, pow(z, &Basic::negative_one())?, e.clone()])?,
        ]);
    }
    let mut args: Vec<Basic> = e.args().to_vec();
    let place: usize = if argindex == 0 { args.len() - 1 } else { argindex - 1 };
    if place >= args.len() {
        return Err(PolyError::Index("list assignment index out of range".to_string()));
    }
    let t: Basic = Dummy::new("t", &[]).0;
    let value: Basic = std::mem::replace(&mut args[place], t.clone());
    let rewritten: Basic =
        rewrite_intractable(f, &args)?.ok_or_else(|| PolyError::Type(format!("{} is not a helper", e)))?;
    let slope: Basic = crate::core::function::diff(&rewritten, &[(t.clone(), 1)])?;
    Ok(slope.xreplace(&HashMap::from([(t, value)])))
}

/// The value of a helper at the values of its arguments (`numeric`).
///
/// The helpers in `1/z` have a value for real arguments only, that of the
/// functions which they stand for, the arguments taken as floats (`Float` of
/// an mpf raised `TypeError`: the exact binary value instead, which `Float`
/// rounds to 53 bits; series round, task GR).
pub fn helper_value(e: &Basic, values: &[Complex], prec: usize) -> Option<Complex> {
    if !e.is_function(Function::LerchTail) {
        let f: Function = function(e)?;
        let mut args: Vec<Basic> = Vec::new();
        for v in values {
            let (re, im) = crate::core::evalf::parts(v);
            if !crate::core::evalf::real_to_fraction(&im).ok()?.is_zero() {
                return None;
            }
            args.push(Basic::float(&crate::core::evalf::real_to_fraction(&re).ok()?, 53));
        }
        let rewritten: Basic = rewrite_intractable(f, &args).ok()??;
        return crate::core::evalf::numeric_value(&rewritten, prec);
    }
    let (z, s, b) = (&values[0], &values[1], &values[2]);
    let tail: Complex = zeta_value(Function::LerchPhi, &[z.clone(), s.clone(), b.clone()], prec)?;
    if crate::functions::special::hyper::is_zero_value(b) {
        // 0**s: the Lerch function has a value at b = 0 for re(s) < 0 only, where the power is infinite
        return None;
    }
    let power: Complex = crate::core::evalf::power(b, &e.args()[1], s, prec)?;
    Some(&power * &tail)
}

/// `a**(-s) + z*(a + 1)**(-s) + z**2*(a + 2)**(-s)*_lerchs(z, s, a + 2)`
/// (`_lerch_terms`).
fn lerch_terms(z: &Basic, s: &Basic, a: &Basic) -> R {
    let minus_s: Basic = neg(s)?;
    let next: Basic = add(&[a.clone(), Basic::one()])?;
    let head: Basic = add(&[pow(a, &minus_s)?, mul(&[z.clone(), pow(&next, &minus_s)?])?])?;
    let b: Basic = add(&[a.clone(), int(2)])?;
    add(&[head, mul(&[pow(z, &int(2))?, pow(&b, &minus_s)?, lerchs(z, s, &b)?])?])
}

/// Whether `z` is free of the variable and off the cut `(1, oo)`: real and
/// at most 1, or of modulus at most 1 (`_fixed_argument`).
fn fixed_argument(z: &Basic, limitvar: &Basic) -> PolyResult<bool> {
    if z.has(limitvar) {
        return Ok(false);
    }
    let one: Basic = Basic::one();
    if is_true(z, Predicate::extended_real) && is_true(&sub(z, &one)?, Predicate::nonpositive) {
        return Ok(true);
    }
    Ok(is_number(z) && is_true(&sub(&abs_(z)?, &one)?, Predicate::nonpositive))
}

/// The limit of `e` at `limitvar = oo`, `None` for an error which Python's
/// `except (NotImplementedError, PoleError, ValueError)` catches.
fn soft_limit(e: &Basic, limitvar: &Basic) -> OptR {
    match limit(e, limitvar, &Basic::oo(), "+") {
        Ok(found) => Ok(Some(found)),
        Err(err) if caught(&err, true, true, false, true) => Ok(None),
        Err(err) => Err(err),
    }
}

/// Whether the order `s` goes to `+oo` (its real part does: the limit is
/// `oo`) (`_order_to_infinity`).
fn order_to_infinity(s: &Basic, limitvar: &Basic) -> PolyResult<bool> {
    if !s.has(limitvar) {
        return Ok(false);
    }
    Ok(soft_limit(s, limitvar)?.is_some_and(|found| is_infinity(&found)))
}

/// The limit of `z` at `limitvar = oo` when it is `oo` or `-oo`; `None`
/// otherwise (`_argument_to_infinity`).
fn argument_to_infinity(z: &Basic, limitvar: &Basic) -> OptR {
    if !z.has(limitvar) {
        return Ok(None);
    }
    Ok(soft_limit(z, limitvar)?.filter(|found| matches!(found.head(), Head::Infinity | Head::NegativeInfinity)))
}

fn argument_to_plus_infinity(z: &Basic, limitvar: &Basic) -> PolyResult<bool> {
    Ok(argument_to_infinity(z, limitvar)?.is_some_and(|found| is_infinity(&found)))
}

/// `struveh(nu, z) = bessely(nu, z) + _struvek(nu, z)` and `struvel(nu, z) =
/// besseli(nu, z) + _struvem(nu, z)` (the modified Bessel function in its
/// tractable form) at a real argument going to `oo`, for a rational order;
/// `None` elsewhere (`_struve_form`).
fn struve_form(f: Function, args: &[Basic], limitvar: &Basic) -> OptR {
    if !matches!(f, Function::StruveH | Function::StruveL) {
        return Ok(None);
    }
    let (nu, z) = (&args[0], &args[1]);
    if !nu.is_rational_class() || !is_true(z, Predicate::extended_real) || !argument_to_plus_infinity(z, limitvar)? {
        return Ok(None);
    }
    if f == Function::StruveH {
        return Ok(Some(add(&[bessely(nu, z)?, struve_tail(0, nu, z)?])?));
    }
    let modified: Basic = rewrite_tractable_at(&besseli(nu, z)?, Some(limitvar), false)?;
    if !is_expr(&modified) {
        return Ok(None);
    }
    Ok(Some(add(&[modified, struve_tail(1, nu, z)?])?))
}

/// The tractable form of `uppergamma(a, z)` (`lowergamma` with `lower`) where
/// `a` and `z` go to `+oo` together: `z**(a - 1/2)*exp(-z)*_gammashift(kind, d,
/// z)` for `z = a + d` with a fixed `d`; `z**a*exp(-z)/(z - a)*_gammatail(lam,
/// a)` (and `gamma(a)` minus or plus it, DLMF 8.2.3) for `z = lam*a` with a
/// fixed `lam > 0` other than 1; `None` otherwise (the helper of a function of
/// two moving arguments has no place in Gruntz's comparability classes)
/// (`_both_arguments_form`).
fn both_arguments_form(lower: bool, a: &Basic, z: &Basic, limitvar: &Basic) -> OptR {
    if !is_true(a, Predicate::extended_real)
        || !is_true(z, Predicate::extended_real)
        || !argument_to_plus_infinity(a, limitvar)?
        || !argument_to_plus_infinity(z, limitvar)?
    {
        return Ok(None);
    }
    let d: Basic = add(&[z.clone(), neg(a)?])?;
    if !d.has(limitvar) {
        return mul(&[
            pow(z, &add(&[a.clone(), neg(&Basic::half())?])?)?,
            exp(&neg(z)?)?,
            gammashift(i64::from(lower), &d, z)?,
        ])
        .map(Some);
    }
    let lam: Basic = crate::core::mul::div(z, a)?;
    if lam.has(limitvar) || !is_true(&lam, Predicate::positive) {
        return Ok(None);
    }
    let above: Basic = add(&[lam.clone(), Basic::negative_one()])?;
    let Some(below) = is(&above, Predicate::negative) else {
        return Ok(None);
    };
    if is(&above, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let tail: Basic = crate::core::mul::div(&mul(&[pow(z, a)?, exp(&neg(z)?)?, gammatail(&lam, a)?])?, &d)?;
    if lower == below {
        // uppergamma above a, lowergamma below: the tail itself (with its sign, DLMF 8.11.6)
        return Ok(Some(if lower { neg(&tail)? } else { tail }));
    }
    let complete: Basic = rewrite_tractable_at(&gamma(a)?, Some(limitvar), false)?;
    if !is_expr(&complete) {
        return Ok(None);
    }
    add(&[complete, if lower { neg(&tail)? } else { tail }]).map(Some)
}

/// `uppergamma(a, z) = exp(-z)*z**(a - 1)*_uppergammas(a, z)`,
/// `lowergamma(a, z) = gamma(a) - uppergamma(a, z)` and `expint(nu, z) =
/// z**(nu - 1)*uppergamma(1 - nu, z)` (DLMF 8.19.1) at an argument `z` going
/// to `oo`, the parameter fixed (both moving: [`both_arguments_form`]); `None`
/// elsewhere (`_incomplete_gamma_form`).
fn incomplete_gamma_form(f: Function, args: &[Basic], limitvar: &Basic) -> OptR {
    if !matches!(f, Function::LowerGamma | Function::UpperGamma | Function::Expint) {
        return Ok(None);
    }
    let (a, z) = (&args[0], &args[1]);
    if a.has(limitvar) && z.has(limitvar) && f != Function::Expint {
        return both_arguments_form(f == Function::LowerGamma, a, z, limitvar);
    }
    if a.has(limitvar) || !argument_to_plus_infinity(z, limitvar)? {
        return Ok(None);
    }
    let decay: Basic = exp(&neg(z)?)?;
    if f == Function::Expint {
        let parameter: Basic = add(&[Basic::one(), neg(a)?])?;
        return Ok(Some(mul(&[
            decay,
            pow(z, &Basic::negative_one())?,
            uppergammas(&parameter, z)?,
        ])?));
    }
    let upper: Basic = mul(&[
        decay,
        pow(z, &add(&[a.clone(), Basic::negative_one()])?)?,
        uppergammas(a, z)?,
    ])?;
    if f == Function::UpperGamma {
        return Ok(Some(upper));
    }
    if is_true(a, Predicate::integer) && is_true(a, Predicate::nonpositive)
        || is(a, Predicate::integer) != Some(false) && !is_true(a, Predicate::positive)
    {
        // (gamma(a) infinite, or perhaps so: no form)
        return Ok(None);
    }
    let complete: Basic = rewrite_tractable_at(&gamma(a)?, Some(limitvar), false)?;
    if !is_expr(&complete) {
        return Ok(None);
    }
    Ok(Some(add(&[complete, neg(&upper)?])?))
}

/// `Shi(z) = (Ei(z) - Ei(-z))/2` and `Chi(z) = (Ei(z) + Ei(-z))/2` (`+ I*pi`
/// for `z < 0`) for a real `z` going to `oo` or `-oo` (DLMF 6.2.15, 6.2.16
/// and 6.2.5 with the real `Ei`), in the tractable form `Ei(z) =
/// exp(z)*_eis(z)`; `None` elsewhere (`_hyperbolic_integral_form`).
fn hyperbolic_integral_form(f: Function, args: &[Basic], limitvar: &Basic) -> OptR {
    if !matches!(f, Function::Shi | Function::Chi) {
        return Ok(None);
    }
    let z: &Basic = &args[0];
    if !is_true(z, Predicate::extended_real) {
        return Ok(None);
    }
    let Some(side) = argument_to_infinity(z, limitvar)? else {
        return Ok(None);
    };
    let minus_z: Basic = neg(z)?;
    let up: Basic = mul(&[exp(z)?, eis(z)?])?;
    let down: Basic = mul(&[exp(&minus_z)?, eis(&minus_z)?])?;
    let half: Basic = Basic::half();
    if f == Function::Shi {
        return Ok(Some(mul(&[half, add(&[up, neg(&down)?])?])?));
    }
    let both: Basic = mul(&[half, add(&[up, down])?])?;
    if is_infinity(&side) {
        return Ok(Some(both));
    }
    Ok(Some(add(&[both, mul(&[Basic::imaginary_unit(), Basic::pi()])?])?))
}

fn has_conjugate(e: &Basic) -> bool {
    e.preorder().iter().any(|n| n.is_function(Function::Conjugate))
}

/// `re(f) = (f + conjugate(f))/2`, `im(f) = (f - conjugate(f))/(2*I)` and
/// `Abs(f) = exp(re(A))*...` for a product `f` of exponentials `exp(A)` and
/// factors of known modulus, where the conjugates evaluate (`f` already in
/// its tractable form): the real and imaginary parts of functions of a
/// complex argument along a ray (`Abs(gamma(I*x))` is `exp((loggamma(I*x) +
/// loggamma(-I*x))/2)`, of the class of `exp(pi*x/2)`, which Stirling's
/// series expands). `None` elsewhere, and for a real `f`
/// (`_real_part_form`).
fn real_part_form(e: Function, args: &[Basic], limitvar: &Basic) -> OptR {
    if !matches!(e, Function::Abs | Function::Re | Function::Im) || args.len() != 1 {
        return Ok(None);
    }
    let f: &Basic = &args[0];
    if !f.has(limitvar) || is_true(f, Predicate::extended_real) {
        return Ok(None);
    }
    let half: Basic = Basic::half();
    if e != Function::Abs {
        let c: Basic = conjugate(f)?;
        if has_conjugate(&c) {
            return Ok(None);
        }
        if e == Function::Re {
            return Ok(Some(mul(&[half, add(&[f.clone(), c])?])?));
        }
        return Ok(Some(mul(&[
            half,
            pow(&Basic::imaginary_unit(), &Basic::negative_one())?,
            add(&[f.clone(), neg(&c)?])?,
        ])?));
    }
    let mut factors: Vec<Basic> = Vec::new();
    let mut found: bool = false;
    for factor in factors_of(f) {
        if factor.is_function(Function::Exp) && factor.has(limitvar) {
            let exponent: &Basic = &factor.args()[0];
            if !is_expr(exponent) {
                return Ok(None);
            }
            let c: Basic = conjugate(exponent)?;
            if has_conjugate(&c) {
                return Ok(None);
            }
            let real: Basic = mul(&[half.clone(), add(&[exponent.clone(), c])?])?;
            factors.push(exp(&crate::core::function::expand_method(&real)?)?);
            found = true;
        } else if factor.has(limitvar)
            && !is_true(&factor, Predicate::extended_real)
            && !has_conjugate(&conjugate(&factor)?)
        {
            // (the modulus of a function of a complex argument whose conjugate is known: _erfs((1 + I)*x))
            factors.push(pow(&mul(&[factor.clone(), conjugate(&factor)?])?, &half)?);
        } else {
            factors.push(abs_(&factor)?);
        }
    }
    Ok(if found { Some(mul(&factors)?) } else { None })
}

/// `polylog(n, z) = -(2*pi*I)**n/n!*B_n(1/2 + log(-z)/(2*pi*I)) -
/// (-1)**n*polylog(n, 1/z)` (the inversion formula, `B_n` the Bernoulli
/// polynomial; DLMF 25.12.4 for `n = 2`; D. C. Wood, *The Computation of
/// Polylogarithms*, 1992) for a positive integer `n` and a real argument
/// going to `-oo`: a polynomial in `log(-z)` and a function of an argument
/// going to 0 (`polylog(2, -x) + log(x)**2/2` had no limit, it is
/// `-pi**2/6`); `None` elsewhere (`_polylog_inversion_form`).
fn polylog_inversion_form(f: Function, args: &[Basic], limitvar: &Basic) -> OptR {
    if f != Function::PolyLog {
        return Ok(None);
    }
    let (s, z) = (&args[0], &args[1]);
    let order: Option<i64> = s
        .as_rational()
        .filter(|_| is_integer_class(s))
        .and_then(|q| i64::try_from(&numer(q)).ok())
        .filter(|n| *n >= 1);
    let Some(n) = order else { return Ok(None) };
    if !is_true(z, Predicate::extended_real)
        || !argument_to_infinity(z, limitvar)?.is_some_and(|side| matches!(side.head(), Head::NegativeInfinity))
    {
        return Ok(None);
    }
    let minus: Basic = Basic::negative_one();
    let turn: Basic = mul(&[int(2), Basic::pi(), Basic::imaginary_unit()])?;
    let t: Basic = add(&[Basic::half(), mul(&[log(&neg(z)?)?, pow(&turn, &minus)?])?])?;
    let factorial: Basic = crate::functions::combinatorial::factorials::factorial(s)?;
    let product: Basic = mul(&[
        minus.clone(),
        pow(&turn, s)?,
        bernoulli_polynomial(n, &t)?,
        pow(&factorial, &minus)?,
    ])?;
    let head: Basic = crate::core::function::expand_method(&product)?;
    let sign: i64 = if n % 2 == 0 { -1 } else { 1 };
    Ok(Some(add(&[head, mul(&[int(sign), polylog(s, &pow(z, &minus)?)?])?])?))
}

/// `whitw(k, m, z) = exp(-z/2)*_confluenttail(0, k, m, z)`, `pcfd(nu, z) =
/// exp(-z**2/4)*_confluenttail(1, nu, 0, z)`, `hankel1(nu, z) =
/// exp(I*z)*_confluenttail(2, nu, 0, z)`, `hankel2(nu, z) =
/// exp(-I*z)*_confluenttail(3, nu, 0, z)` at a real argument going to `oo`,
/// the parameters fixed; `None` elsewhere (`_confluent_form`).
fn confluent_form(f: Function, args: &[Basic], limitvar: &Basic) -> OptR {
    if !matches!(
        f,
        Function::WhittakerW | Function::ParabolicCylinderD | Function::Hankel1 | Function::Hankel2
    ) {
        return Ok(None);
    }
    let Some((z, parameters)) = args.split_last() else {
        return Ok(None);
    };
    if parameters.iter().any(|a| a.has(limitvar))
        || !is_true(z, Predicate::extended_real)
        || !argument_to_plus_infinity(z, limitvar)?
    {
        return Ok(None);
    }
    let minus: Basic = Basic::negative_one();
    let zero: Basic = Basic::zero();
    let imaginary: Basic = Basic::imaginary_unit();
    let (exponent, tail): (Basic, Basic) = match f {
        Function::WhittakerW => (
            mul(&[neg(&Basic::half())?, z.clone()])?,
            confluent_tail(0, &args[0], &args[1], z)?,
        ),
        Function::ParabolicCylinderD => (
            mul(&[crate::core::mul::div(&minus, &int(4))?, pow(z, &int(2))?])?,
            confluent_tail(1, &args[0], &zero, z)?,
        ),
        Function::Hankel1 => (mul(&[imaginary, z.clone()])?, confluent_tail(2, &args[0], &zero, z)?),
        _ => (
            mul(&[minus, imaginary, z.clone()])?,
            confluent_tail(3, &args[0], &zero, z)?,
        ),
    };
    Ok(Some(mul(&[exp(&exponent)?, tail])?))
}

/// The rules at an argument going to an infinity, in the order they are
/// tried.
const RULES: [fn(Function, &[Basic], &Basic) -> OptR; 6] = [
    incomplete_gamma_form,
    hyperbolic_integral_form,
    struve_form,
    real_part_form,
    polylog_inversion_form,
    confluent_form,
];

/// The tractable form of `e` (its arguments `args` already rewritten) as the
/// variable `limitvar` goes to `+oo`, where a rule of this module applies;
/// `None` elsewhere (`tractable_at_infinity`).
pub fn tractable_at_infinity(e: &Basic, args: &[Basic], limitvar: Option<&Basic>) -> OptR {
    let Some(limitvar) = limitvar else { return Ok(None) };
    if !args.iter().all(is_expr) {
        return Ok(None);
    }
    let Some(f) = function(e) else { return Ok(None) };
    for rule in RULES {
        if let Some(found) = rule(f, args, limitvar)? {
            return Ok(Some(found));
        }
    }
    let one: Basic = Basic::one();
    let (z, s, a): (Basic, Basic, Basic) = match (f, args) {
        (Function::Zeta | Function::DirichletEta, [s, rest @ ..]) => {
            let z: Basic = if f == Function::Zeta {
                one.clone()
            } else {
                Basic::negative_one()
            };
            (z, s.clone(), rest.first().cloned().unwrap_or(one))
        }
        (Function::LerchPhi, [z, s, a]) => (z.clone(), s.clone(), a.clone()),
        (Function::PolyLog, [s, z]) => (z.clone(), s.clone(), one),
        _ => return Ok(None),
    };
    if a.has(limitvar)
        || !is_true(&a, Predicate::positive)
        || !fixed_argument(&z, limitvar)?
        || !order_to_infinity(&s, limitvar)?
    {
        return Ok(None);
    }
    let terms: Basic = lerch_terms(&z, &s, &a)?;
    Ok(Some(if f == Function::PolyLog {
        mul(&[z, terms])?
    } else {
        terms
    }))
}

/// Whether `e` is a function of the zeta family (`zeta`, `dirichlet_eta`,
/// `lerchphi`, `polylog`) whose order goes to an infinity as `x` goes to
/// `oo`: left by [`tractable_at_infinity`], it grows or decays faster than
/// any power of its order (`zeta(-x)` grows as `gamma(x)`, `zeta(x, a)` with
/// an `a` of unknown sign varies as `a**(-x)`), and is not of the
/// comparability class of its order (`unbounded_order`).
pub fn unbounded_order(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let s: &Basic = match function(e) {
        Some(Function::Zeta | Function::DirichletEta | Function::PolyLog) => &e.args()[0],
        Some(Function::LerchPhi) => &e.args()[1],
        _ => return Ok(false),
    };
    if !is_expr(s) || !s.has(x) {
        return Ok(false);
    }
    Ok(is_true(&crate::core::limits::limitinf(s, x)?, Predicate::infinite))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn terms_of_the_struve_tails_vanish_at_the_poles_of_gamma() {
        let x: Basic = Symbol::new("x", &[]).0;
        // nu = 1/2: gamma(nu + 1/2 - k) has a pole for every k >= 1
        let tail: Basic = struve_tail(0, &Basic::half(), &x).expect("the node");
        let terms: Vec<Basic> = asymptotic_terms(&tail, &x, 3).expect("the terms");
        assert!(!is_true(&terms[0], Predicate::zero));
        assert_eq!(terms[1], Basic::zero());
        assert_eq!(terms[2], Basic::zero());
    }

    #[test]
    fn hankel_coefficients_of_half_integers_end() {
        // a_1(nu) = (4*nu**2 - 1)/8, which vanishes at nu = 1/2
        assert_eq!(hankel_coefficient(&Basic::zero(), 0).expect("a number"), Basic::one());
        assert_eq!(hankel_coefficient(&Basic::half(), 1).expect("a number"), Basic::zero());
    }

    #[test]
    fn lerch_terms_of_zeta() {
        let x: Basic = Symbol::new("x", &[(Predicate::positive, true)]).0;
        let e: Basic = crate::functions::special::zeta_functions::zeta(&x, None).expect("zeta(x)");
        let form: Basic = tractable_at_infinity(&e, e.args(), Some(&x))
            .expect("the form")
            .expect("a rule applies");
        // 1 + 2**(-x) + 3**(-x)*_lerchs(1, x, 3)
        assert_eq!(form.args().len(), 3);
        assert!(form.preorder().iter().any(|n| n.is_function(Function::LerchTail)));
        assert!(tractable_at_infinity(&e, e.args(), None).expect("no error").is_none());
    }
}
