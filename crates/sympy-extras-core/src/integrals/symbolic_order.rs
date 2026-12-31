//! Port of `sympy_extras/integrals/symbolic_order.py`: Laplace transforms of
//! families of symbolic order: integrals over `(0, oo)` of
//! `C*x**beta*exp(-p*x)*f(x)` where `f` is an orthogonal polynomial of
//! symbolic degree, a Bessel function or a product of two of them, `Y` and `K`
//! of half-odd-integer order `+-(n + 1/2)`, or a power of symbolic exponent of
//! a sine, a cosine or a hyperbolic function.
//!
//! **Termwise integration of a hypergeometric series.** Each family is a
//! hypergeometric series in a power of `x`, `f(x) = l*x**lambda*sum_j
//! (a_1)_j...(a_A)_j/((b_1)_j...(b_B)_j*j!)*(z*x**r)**j` with `r` 1 or 2, and
//! the moments of the kernel are `Integral(x**(mu - 1 + r*j)*exp(-p*x), (x, 0,
//! oo)) = gamma(mu + r*j)/p**(mu + r*j)` (`re(mu) > 0`, `re(p) > 0`), with `mu =
//! beta + lambda + 1` and Gauss's multiplication formula `gamma(mu + r*j) =
//! gamma(mu)*r**(r*j)*prod_{i < r} ((mu + i)/r)_j`, so that the integral is
//! `l*gamma(mu)/p**mu` times the hypergeometric function with the upper
//! parameters `a_1, ..., a_A, mu/r, ..., (mu + r - 1)/r`, the lower ones `b_1,
//! ..., b_B` and the argument `r**r*z/p**r`, closed by
//! [`crate::simplify::hyperexpand::hyperexpand`] where it can be (a
//! terminating series with a symbolic number of terms is left as it is
//! otherwise: it is the exact value). The series of the families:
//!
//! - Hermite of even and odd degree (\[AS\] 22.5.56, 22.5.57): `H_{2n}(u) =
//!   (-1)**n*(2n)!/n!*1F1(-n; 1/2; u**2)`, `H_{2n+1}(u) = (-1)**n*(2n +
//!   1)!/n!*2*u*1F1(-n; 3/2; u**2)`, for `u = c*x**(1/2)` or `u = c*x`;
//! - Laguerre (DLMF 18.5.12): `L_m^{(alpha)}(u) = (alpha + 1)_m/m!*1F1(-m;
//!   alpha + 1; u)`, `u = c*x`;
//! - Bessel (DLMF 10.2.2, 10.25.2): `J_nu(u) = (u/2)**nu/gamma(nu + 1)*0F1(;
//!   nu + 1; -u**2/4)`, and `I_nu` with `+u**2/4`, for `u = c*x` or `u =
//!   c*x**(1/2)` (the principal branch: `(c*x/2)**nu = (c/2)**nu*x**nu` for `x >
//!   0`);
//! - products of two Bessel functions of one argument (DLMF 10.8.3):
//!   `J_mu(u)*J_nu(u) = (u/2)**(mu + nu)/(gamma(mu + 1)*gamma(nu +
//!   1))*2F3((mu + nu + 1)/2, (mu + nu + 2)/2; mu + 1, nu + 1, mu + nu + 1;
//!   -u**2)`, and `I_mu*I_nu` with `+u**2` (the series of the product of the two
//!   series, whose inner sums are the same);
//! - `Y_{+-(n + 1/2)}` for an integer `n >= 0`, symbolic: `Y_{n + 1/2} =
//!   (-1)**(n + 1)*J_{-n - 1/2}` and `Y_{-n - 1/2} = (-1)**n*J_{n + 1/2}` (DLMF
//!   10.2.3, the cosine of the order being zero);
//! - `K_{+-(n + 1/2)}(c*x)`, `re(c) > 0`, a terminating series in `1/x` (DLMF
//!   10.49.12 with the coefficients 10.49.1): `K_{n + 1/2}(z) =
//!   sqrt(pi/(2*z))*exp(-z)*sum_{j=0}^n (-n)_j*(n + 1)_j/j!*(-1/(2*z))**j`, whose
//!   moments `gamma(mu - j)/(p + c)**(mu - j) = gamma(mu)*(-1)**j*(p + c)**(j -
//!   mu)/(1 - mu)_j` give `gamma(mu)*(p + c)**(-mu)*2F1(-n, n + 1; 1 - mu; -(p +
//!   c)/(2*c))`, `mu = beta + 1/2`, for `re(mu - n) > 0` (the finite sum itself
//!   for a numeric `n`, also when `1 - mu` is a nonpositive integer; a symbolic
//!   `n` with such a `mu` is refused).
//!
//! A terminating series (the Hermite and Laguerre polynomials, `a_1 = -n` with
//! `n` a nonnegative integer, proved from the assumptions) is a finite sum: the
//! termwise integration is exact. An infinite one (Bessel) is integrated
//! termwise where the double series converges absolutely (`|c| < re(p)` for
//! `J_nu(c*x)`, `I_nu(c*x)`: Fubini), and the identity extends to the whole half
//! plane of convergence `re(p) > |re(c)|` (`|im(c)|` for `J`; `2*|...|` for a
//! product) by analytic continuation in `p` and `c`: both sides are analytic
//! there, the half plane is convex, and the argument `c**2/p**2` of the
//! hypergeometric function never meets its cut `[1, oo)` in it (`c =
//! +-lambda*p` with a real `lambda >= 1` gives `|re(c)| >= re(p)`), so that the
//! principal branch is the continuation.
//!
//! **Binomial sums of exponentials.** For an integer `m >= 0` (symbolic, proved
//! from the assumptions), `sin(c*x)**m = (2*I)**(-m)*exp(I*m*c*x)*(1 -
//! exp(-2*I*c*x))**m`, `sinh(c*x)**m = 2**(-m)*exp(m*c*x)*(1 - exp(-2*c*x))**m`
//! (and `cos`, `cosh` with `1 +`): with `exp(alpha*x)*(1 + zeta*exp(gamma*x))**m
//! = sum_k binomial(m, k)*zeta**k*exp((alpha + gamma*k)*x)`, the transform is
//! `sum_{k=0}^m binomial(m, k)*zeta**k/(p - alpha - gamma*k) = 2F1(-m, w; w + 1;
//! -zeta)/(p - alpha)`, `w = -(p - alpha)/gamma`, which for `zeta = -1` is
//! `m!/((p - alpha)*(w + 1)_m)` by the Chu-Vandermonde identity (DLMF 15.4.24).
//! For `m = 2*n` and `m = 2*n + 1` the factors pair up into real products, `y =
//! p/(2*c)`:
//!
//! - `L[sin(c*x)**(2n)] = (2n)!/(4**n*p*(1 + I*y)_n*(1 - I*y)_n)`,
//! - `L[sin(c*x)**(2n+1)] = (2n+1)!/(4**(n+1)*c*(1/2 + I*y)_{n+1}*(1/2 -
//!   I*y)_{n+1})`,
//! - `L[sinh(c*x)**(2n)] = (2n)!/(4**n*p*(1 + y)_n*(y - n)_n)`,
//! - `L[sinh(c*x)**(2n+1)] = (2n+1)!/(4**(n+1)*c*(y + 1/2)_{n+1}*(y - n -
//!   1/2)_{n+1})`
//!
//! (`(2n)!*c**(2n)/(p*prod_{k=1}^n (p**2 + 4*k**2*c**2))` for the first, the
//! closed form of \[AS\] 29.3 and of Maxima's `specint`). The integrand is a sum
//! of exponentials with distinct exponents and nonzero coefficients, so the
//! condition `re(p - alpha) > 0`, `re(p - alpha - gamma*m) > 0` is exactly where
//! it converges.
//!
//! **Conditions.** The value holds where `re(mu) > 0` (the end `0`, the first
//! term of the series being nonzero) and `re(p - rho) > 0` for the exponential
//! rates `rho` of the family (`0` for a polynomial or a function of `x**(1/2)`,
//! `+-c` for `I_nu(c*x)`, `+-I*c` for `J_nu(c*x)` and `Y_nu(c*x)`, `-c` for
//! `K_nu(c*x)`, twice these for a product; `re(mu - n) > 0` for `K_{n + 1/2}`);
//! the boundary of that half plane, where some of these integrals converge
//! conditionally, is left out (the integral stays unevaluated there). A sum of
//! such terms is integrated term by term, under the conjunction of their
//! conditions.
//!
//! **Half-integer orders.** [`elementary_bessel`] writes the Bessel functions of
//! half-odd-integer order as elementary functions (DLMF 10.16.1, 10.39.1, 10.49:
//! `J_{1/2}(z) = sqrt(2/pi)*sin(z)/sqrt(z)`, `J_{-1/2}(z) =
//! sqrt(2/pi)*cos(z)/sqrt(z)`, `I_{+-1/2}` with `sinh`, `cosh`, `Y_{1/2} =
//! -J_{-1/2}`, `Y_{-1/2} = J_{1/2}`, `K_{+-1/2}(z) =
//! sqrt(pi/2)*exp(-z)/sqrt(z)`, the other orders by the recurrences), with the
//! principal branches (`sqrt(2/pi)*sin(z)/sqrt(z)`, not `sqrt(2/(pi*z))*sin(z)`,
//! which has the other sign on the negative axis);
//! [`half_integer_bessel_integral`] integrates the rewritten integrand with
//! [`crate::integrals::definite::conditional_integral`], the hyperbolic functions
//! written as exponentials.
//!
//! References
//! ==========
//!
//! - \[AS\] M. Abramowitz, I. A. Stegun, *Handbook of Mathematical Functions*,
//!   Dover, 1965, sections 22.5 and 29.3.
//! - \[DLMF\] *NIST Digital Library of Mathematical Functions*, sections 10.2,
//!   10.8, 10.16, 10.25, 10.39, 10.47, 10.49, 15.4, 18.5.

#![allow(clippy::mutable_key_type)]

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, is, terms_of};
use crate::error::PolyResult;
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::mellin::monomial;
use crate::numbers::{denom, numer, Int};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;
type OptSeries = PolyResult<Option<Series>>;
type OptCV = PolyResult<Option<ConditionalValue>>;

/// The orthogonal polynomials and the Bessel functions of the families.
const FAMILIES: [Function; 7] = [
    Function::Hermite,
    Function::Laguerre,
    Function::AssocLaguerre,
    Function::BesselJ,
    Function::BesselI,
    Function::BesselK,
    Function::BesselY,
];

const BESSEL: [Function; 4] = [
    Function::BesselJ,
    Function::BesselY,
    Function::BesselI,
    Function::BesselK,
];

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    Basic::zero()
}
fn one() -> Basic {
    Basic::one()
}
fn half() -> Basic {
    Basic::half()
}
fn pi() -> Basic {
    Basic::pi()
}
fn imaginary_unit() -> Basic {
    Basic::imaginary_unit()
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(factors: &[Basic]) -> R {
    crate::core::mul::mul(factors)
}
fn m2(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn p2(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn ng(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn sqrt(a: &Basic) -> R {
    p2(a, &half())
}
fn inverse(a: &Basic) -> R {
    p2(a, &int(-1))
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn apply(f: Function, argument: &Basic) -> R {
    crate::functions::apply_function(f, std::slice::from_ref(argument))
}
fn factorial(n: &Basic) -> R {
    crate::functions::combinatorial::factorials::factorial(n)
}
fn rf(a: &Basic, n: &Basic) -> R {
    crate::functions::combinatorial::factorials::rf(a, n)
}
fn gamma(z: &Basic) -> R {
    crate::functions::special::gamma_functions::gamma(z)
}
fn hyper(upper: &[Basic], lower: &[Basic], z: &Basic) -> R {
    crate::functions::special::hyper::hyper(upper, lower, z)
}
fn re(z: &Basic) -> R {
    crate::functions::elementary::complexes::re(z)
}
fn gt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::gt(a, b)
}
fn and_(conditions: &[Basic]) -> Basic {
    crate::core::logic::and_(conditions)
}
fn element_of_integers(e: &Basic) -> R {
    crate::assumptions::facts::element(e, &Basic::atom(Head::Integers))
}
fn ask(statement: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    crate::assumptions::ask::ask(statement, assumptions, None)
}
fn function_of(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    }
}
fn is_fn(e: &Basic, fs: &[Function]) -> bool {
    function_of(e).is_some_and(|f| fs.contains(&f))
}
fn has_fn(e: &Basic, fs: &[Function]) -> bool {
    e.preorder().iter().any(|n| is_fn(n, fs))
}

/// A product `constant*x**power*exp(-rate*x)*prod(factors)`: the kernel of the
/// Laplace transform and the factors of the family (`_Kernel`).
struct Kernel {
    constant: Basic,
    power: Basic,
    rate: Basic,
    factors: Vec<Basic>,
}

/// `lead*x**power*exp(-shift*x)*sum_j
/// prod((upper)_j)/(prod((lower)_j)*j!)*(argument*x**step)**j`, with the
/// exponential rates of the function at infinity: it is `O(exp(max
/// re(rate)*x))` there, and no smaller bound holds. A negative `step` (`-1`, a
/// series in `1/x`) comes with the index `last` of its last term (a
/// terminating series) (`_Series`).
struct Series {
    lead: Basic,
    power: Basic,
    upper: Vec<Basic>,
    lower: Vec<Basic>,
    argument: Basic,
    step: i64,
    rates: Vec<Basic>,
    shift: Basic,
    last: Option<Basic>,
}

/// `(c0, c1)` with `e == c0 + c1*x`, `None` when `e` is not linear in `x`
/// (`_linear`).
fn linear(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let slope: Basic = crate::core::function::diff(e, &[(x.clone(), 1)])?;
    if slope.has(x) {
        return Ok(None);
    }
    let constant: Basic = crate::core::function::expand_mul(&s2(e, &m2(&slope, x)?)?, true)?;
    if constant.has(x) {
        return Ok(None);
    }
    Ok(Some((constant, slope)))
}

/// The kernel of `term`: its factors free of `x`, the powers of monomials in `x`
/// (`(c*x**r)**e` is `c**e*x**(r*e)` for `x > 0` and a rational `r`, `x**r` being
/// positive) and the exponentials of linear functions of `x`; the other factors
/// are those of the family (`_kernel`).
fn kernel_of(term: &Basic, x: &Basic) -> PolyResult<Option<Kernel>> {
    let mut kernel = Kernel {
        constant: one(),
        power: zero(),
        rate: zero(),
        factors: Vec::new(),
    };
    for factor in factors_of(term) {
        if !factor.has(x) {
            kernel.constant = m2(&kernel.constant, &factor)?;
            continue;
        }
        if factor == *x {
            kernel.power = a2(&kernel.power, &one())?;
            continue;
        }
        if factor.is_function(Function::Exp) {
            let Some((constant, slope)) = linear(&factor.args()[0], x)? else {
                return Ok(None);
            };
            kernel.constant = m2(&kernel.constant, &apply(Function::Exp, &constant)?)?;
            kernel.rate = s2(&kernel.rate, &slope)?;
            continue;
        }
        if factor.is_pow() && !factor.args()[1].has(x) {
            let (base, exponent) = (&factor.args()[0], &factor.args()[1]);
            if base == x {
                kernel.power = a2(&kernel.power, exponent)?;
                continue;
            }
            if let Some((c, r)) = monomial(base, x)? {
                kernel.constant = m2(&kernel.constant, &p2(&c, exponent)?)?;
                kernel.power = a2(&kernel.power, &m2(&r, exponent)?)?;
                continue;
            }
        }
        kernel.factors.push(factor);
    }
    Ok(Some(kernel))
}

/// Whether the statement is proved (`_true`).
fn proved(statement: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(ask(statement, assumptions)? == Some(true))
}

/// Whether `m` is proved a nonnegative integer (`_nonnegative_integer`).
fn nonnegative_integer(m: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if m.is_integer_value() {
        return Ok(yes(m, Predicate::nonnegative));
    }
    Ok(proved(&element_of_integers(m)?, assumptions)?
        && proved(&crate::core::relational::ge(m, &zero())?, assumptions)?)
}

/// Whether `b` is proved not to be a nonpositive integer (a lower parameter of
/// a hypergeometric series, or the argument of a gamma function in a
/// denominator) (`_not_a_pole`).
fn not_a_pole(b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if crate::core::assumptions::is_number(b) {
        return Ok(!(yes(b, Predicate::integer) && yes(b, Predicate::nonpositive)) && yes(b, Predicate::finite));
    }
    Ok(positive_or_right(b, assumptions)? || ask(&element_of_integers(b)?, assumptions)? == Some(false))
}

/// Whether `b > 0` or `re(b) > 0` is proved.
fn positive_or_right(b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(proved(&gt(b, &zero())?, assumptions)? || proved(&gt(&re(b)?, &zero())?, assumptions)?)
}

/// `n` with `m = 2*n` (parity 0) or `m = 2*n + 1` (parity 1), proved a
/// nonnegative integer, with the parity.
fn halved(m: &Basic, assumptions: &[Basic]) -> PolyResult<Option<(i64, Basic)>> {
    for parity in [0, 1] {
        let n: Basic = d2(&s2(m, &int(parity))?, &int(2))?;
        if nonnegative_integer(&n, assumptions)? {
            return Ok(Some((parity, n)));
        }
    }
    Ok(None)
}

/// `hermite(m, c*x**r)` for an integer `m >= 0` of known parity and `2*r` a
/// positive integer (\[AS\] 22.5.56, 22.5.57) (`_hermite`).
fn hermite(m: &Basic, u: &Basic, x: &Basic, assumptions: &[Basic]) -> OptSeries {
    let Some((c, r)) = monomial(u, x)? else {
        return Ok(None);
    };
    if !nonnegative_integer(m, assumptions)? {
        return Ok(None);
    }
    let twice: Basic = m2(&int(2), &r)?;
    let step: i64 = if twice == int(1) {
        1
    } else if twice == int(2) {
        2
    } else {
        return Ok(None);
    };
    let Some((parity, n)) = halved(m, assumptions)? else {
        return Ok(None);
    };
    let lead: Basic = mul(&[p2(&int(-1), &n)?, factorial(m)?, inverse(&factorial(&n)?)?])?;
    let even: bool = parity == 0;
    Ok(Some(Series {
        lead: if even { lead } else { mul(&[lead, int(2), c.clone()])? },
        power: if even { zero() } else { r },
        upper: vec![ng(&n)?],
        lower: vec![if even { half() } else { d2(&int(3), &int(2))? }],
        argument: p2(&c, &int(2))?,
        step,
        rates: vec![zero()],
        shift: zero(),
        last: None,
    }))
}

/// `assoc_laguerre(m, alpha, c*x)` for an integer `m >= 0` (DLMF 18.5.12)
/// (`_laguerre`).
fn laguerre(m: &Basic, alpha: &Basic, u: &Basic, x: &Basic, assumptions: &[Basic]) -> OptSeries {
    let Some((c, r)) = monomial(u, x)? else {
        return Ok(None);
    };
    if r != one() || !nonnegative_integer(m, assumptions)? {
        return Ok(None);
    }
    let lower: Basic = a2(alpha, &one())?;
    if !not_a_pole(&lower, assumptions)? {
        return Ok(None);
    }
    Ok(Some(Series {
        lead: d2(&rf(&lower, m)?, &factorial(m)?)?,
        power: zero(),
        upper: vec![ng(m)?],
        lower: vec![lower],
        argument: c,
        step: 1,
        rates: vec![zero()],
        shift: zero(),
        last: None,
    }))
}

/// `(c, r, 2*r)` for `u = c*x**r` with `r` 1/2 or 1 (`_bessel_argument`).
fn bessel_argument(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, i64)>> {
    let Some((c, r)) = monomial(u, x)? else {
        return Ok(None);
    };
    let step: i64 = if r == one() {
        2
    } else if r == half() {
        1
    } else {
        return Ok(None);
    };
    Ok(Some((c, r, step)))
}

/// The rates `+-rate` of a function of `x`, `0` for one of `x**(1/2)`.
fn both_rates(step: i64, rate: Basic) -> PolyResult<Vec<Basic>> {
    if step != 2 {
        return Ok(vec![zero()]);
    }
    let opposite: Basic = ng(&rate)?;
    Ok(vec![rate, opposite])
}

/// `besselj(nu, c*x**r)` or `besseli` (DLMF 10.2.2, 10.25.2) (`_bessel`).
fn bessel(kind: Function, nu: &Basic, u: &Basic, x: &Basic, assumptions: &[Basic]) -> OptSeries {
    let Some((c, r, step)) = bessel_argument(u, x)? else {
        return Ok(None);
    };
    let lower: Basic = a2(nu, &one())?;
    if !not_a_pole(&lower, assumptions)? {
        return Ok(None);
    }
    let j: bool = kind == Function::BesselJ;
    let rate: Basic = if j { m2(&imaginary_unit(), &c)? } else { c.clone() };
    Ok(Some(Series {
        lead: d2(&p2(&d2(&c, &int(2))?, nu)?, &gamma(&lower)?)?,
        power: m2(&r, nu)?,
        upper: Vec::new(),
        lower: vec![lower],
        argument: mul(&[int(if j { -1 } else { 1 }), p2(&c, &int(2))?, d2(&one(), &int(4))?])?,
        step,
        rates: both_rates(step, rate)?,
        shift: zero(),
        last: None,
    }))
}

/// `n >= 0` with `nu = n + 1/2` or `nu = -n - 1/2`, proved (`_half_odd_order`).
fn half_odd_order(nu: &Basic, assumptions: &[Basic]) -> OptR {
    for order in [nu.clone(), ng(nu)?] {
        let n: Basic = s2(&order, &half())?;
        if nonnegative_integer(&n, assumptions)? {
            return Ok(Some(n));
        }
    }
    Ok(None)
}

/// `besselk(n + 1/2, c*x)` for an integer `n >= 0` (`K` is even in the order) and
/// `re(c) > 0`: `sqrt(pi/(2*z))*exp(-z)*2F0(-n, n + 1;; -1/(2*z))`, a
/// terminating series in `1/x` (DLMF 10.49.12, 10.47.9, the coefficients
/// 10.49.1) (`_bessel_k`).
fn bessel_k(nu: &Basic, u: &Basic, x: &Basic, assumptions: &[Basic]) -> OptSeries {
    let found: Option<(Basic, Basic)> = monomial(u, x)?;
    let order: Option<Basic> = half_odd_order(nu, assumptions)?;
    let (Some((c, r)), Some(n)) = (found, order) else {
        return Ok(None);
    };
    if r != one() || !positive_or_right(&c, assumptions)? {
        return Ok(None);
    }
    let twice: Basic = m2(&int(2), &c)?;
    Ok(Some(Series {
        lead: sqrt(&d2(&pi(), &twice)?)?,
        power: ng(&half())?,
        upper: vec![ng(&n)?, a2(&n, &one())?],
        lower: Vec::new(),
        argument: ng(&d2(&one(), &twice)?)?,
        step: -1,
        rates: vec![ng(&c)?],
        shift: c,
        last: Some(n),
    }))
}

/// `bessely(n + 1/2, z) = (-1)**(n + 1)*besselj(-n - 1/2, z)` and `bessely(-n -
/// 1/2, z) = (-1)**n*besselj(n + 1/2, z)` (DLMF 10.2.3, the cosine of the order
/// zero) for an integer `n >= 0` (`_bessel_y`).
fn bessel_y(nu: &Basic, u: &Basic, x: &Basic, assumptions: &[Basic]) -> OptSeries {
    for (order, sign) in [(nu.clone(), -1), (ng(nu)?, 1)] {
        let n: Basic = s2(&order, &half())?;
        if nonnegative_integer(&n, assumptions)? {
            let Some(series) = bessel(Function::BesselJ, &ng(nu)?, u, x, assumptions)? else {
                return Ok(None);
            };
            let factor: Basic = m2(&p2(&int(-1), &n)?, &int(sign))?;
            return Ok(Some(Series {
                lead: m2(&factor, &series.lead)?,
                ..series
            }));
        }
    }
    Ok(None)
}

/// `besselj(mu, u)*besselj(nu, u)` or the same with `besseli` for `u = c*x**r`
/// (DLMF 10.8.3) (`_bessel_product`).
fn bessel_product(kind: Function, mu: &Basic, nu: &Basic, u: &Basic, x: &Basic, assumptions: &[Basic]) -> OptSeries {
    let Some((c, r, step)) = bessel_argument(u, x)? else {
        return Ok(None);
    };
    let total: Basic = a2(mu, nu)?;
    let lower: Vec<Basic> = vec![a2(mu, &one())?, a2(nu, &one())?, a2(&total, &one())?];
    for b in &lower {
        if !not_a_pole(b, assumptions)? {
            return Ok(None);
        }
    }
    let j: bool = kind == Function::BesselJ;
    let rate: Basic = if j {
        mul(&[int(2), imaginary_unit(), c.clone()])?
    } else {
        m2(&int(2), &c)?
    };
    Ok(Some(Series {
        lead: d2(
            &p2(&d2(&c, &int(2))?, &total)?,
            &m2(&gamma(&lower[0])?, &gamma(&lower[1])?)?,
        )?,
        power: m2(&r, &total)?,
        upper: vec![d2(&a2(&total, &one())?, &int(2))?, d2(&a2(&total, &int(2))?, &int(2))?],
        lower,
        argument: m2(&int(if j { -1 } else { 1 }), &p2(&c, &int(2))?)?,
        step,
        rates: both_rates(step, rate)?,
        shift: zero(),
        last: None,
    }))
}

/// The arguments of a factor of the family other than the last (its variable):
/// the orders, degrees and parameters, and the exponent of a power
/// (`_parameters`).
fn parameters(f: &Basic) -> Vec<Basic> {
    if f.is_pow() {
        let mut found: Vec<Basic> = vec![f.args()[1].clone()];
        found.extend(parameters(&f.args()[0]));
        return found;
    }
    match f.args().split_last() {
        Some((_, others)) => others.to_vec(),
        None => Vec::new(),
    }
}

/// The hypergeometric series of the product of the factors of the family,
/// `None` when they are not one of the families (or an order, a degree or a
/// parameter depends on `x`) (`_series`).
fn series_of(factors: &[Basic], x: &Basic, assumptions: &[Basic]) -> OptSeries {
    use Function as F;
    if factors.iter().any(|f| parameters(f).iter().any(|a| a.has(x))) {
        return Ok(None);
    }
    match factors {
        // a term without a factor of the family: the kernel alone
        [] => Ok(Some(Series {
            lead: one(),
            power: zero(),
            upper: Vec::new(),
            lower: Vec::new(),
            argument: zero(),
            step: 1,
            rates: vec![zero()],
            shift: zero(),
            last: None,
        })),
        [f] => {
            let a: &[Basic] = f.args();
            match function_of(f) {
                Some(F::Hermite) => hermite(&a[0], &a[1], x, assumptions),
                Some(F::Laguerre) => laguerre(&a[0], &zero(), &a[1], x, assumptions),
                Some(F::AssocLaguerre) => laguerre(&a[0], &a[1], &a[2], x, assumptions),
                Some(kind @ (F::BesselJ | F::BesselI)) => bessel(kind, &a[0], &a[1], x, assumptions),
                Some(F::BesselK) => bessel_k(&a[0], &a[1], x, assumptions),
                Some(F::BesselY) => bessel_y(&a[0], &a[1], x, assumptions),
                None if f.is_pow() && a[1] == int(2) => match function_of(&a[0]) {
                    Some(kind @ (F::BesselJ | F::BesselI)) => {
                        let b: &[Basic] = a[0].args();
                        bessel_product(kind, &b[0], &b[0], &b[1], x, assumptions)
                    }
                    _ => Ok(None),
                },
                _ => Ok(None),
            }
        }
        [first, second] => match (function_of(first), function_of(second)) {
            (Some(kind @ (F::BesselJ | F::BesselI)), Some(other))
                if kind == other && first.args()[1] == second.args()[1] =>
            {
                bessel_product(
                    kind,
                    &first.args()[0],
                    &second.args()[0],
                    &first.args()[1],
                    x,
                    assumptions,
                )
            }
            _ => Ok(None),
        },
        _ => Ok(None),
    }
}

/// `hyperexpand(e)` within a part of the time limit, `e` when it takes longer
/// (`_closed`).
fn closed(e: &Basic) -> R {
    use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 8.0);
    let expanded: Option<Basic> =
        crate::timeout::attempt_within(budget, || hyperexpand(e, false, Rewrite::Default, None))?;
    let Some(expanded) = expanded else {
        return Ok(e.clone());
    };
    // the elliptic integrals of 2F1(1/2, 1/2; 1; -c**2) come with the parameter
    // made polar, which needs no branch there; another polar number (a function
    // it cannot close comes back with its argument made polar,
    // exp_polar(I*pi)*c**2 for -c**2): the function as it was given
    let expanded: Basic = crate::integrals::marichev::polar_elliptic(&expanded)?;
    Ok(if has_fn(&expanded, &[Function::ExpPolar]) {
        e.clone()
    } else {
        expanded
    })
}

/// `re(e) > 0`, the real part simplified under the assumptions (`re(s - I*(2*n +
/// 1)*a)` is `s` for real `s`, `a` and `n`) (`_right_half_plane`).
fn right_half_plane(e: &Basic, assumptions: &[Basic]) -> R {
    gt(
        &crate::assumptions::refine::refine(&re(e)?, assumptions, None)?,
        &zero(),
    )
}

/// The coefficient of `x**(power + step*j)` in the series (`_coefficient`).
fn coefficient(series: &Series, j: i64) -> R {
    let j: Basic = int(j);
    let mut factors: Vec<Basic> = Vec::new();
    for a in &series.upper {
        factors.push(rf(a, &j)?);
    }
    for b in &series.lower {
        factors.push(inverse(&rf(b, &j)?)?);
    }
    factors.push(inverse(&factorial(&j)?)?);
    factors.push(p2(&series.argument, &j)?);
    mul(&factors)
}

/// The termwise Laplace transform of the series times the kernel: the moments
/// `gamma(mu + r*j)/P**(mu + r*j)` of `x**(mu - 1 + r*j)*exp(-P*x)`, `P = p +
/// shift`; for `r = -1`, `gamma(mu - j) = gamma(mu)*(-1)**j/(1 - mu)_j`, the term
/// `j` integrable at 0 when `re(mu - j) > 0` (`_transform`).
fn transform(series: &Series, kernel: &Kernel, assumptions: &[Basic]) -> OptCV {
    let p: Basic = a2(&kernel.rate, &series.shift)?;
    let mu: Basic = crate::core::add::add(&[kernel.power.clone(), series.power.clone(), one()])?;
    let r: i64 = series.step;
    let condition = |lowest: &Basic| -> R {
        let mut parts: Vec<Basic> = vec![right_half_plane(lowest, assumptions)?];
        for rate in &series.rates {
            parts.push(right_half_plane(&s2(&kernel.rate, rate)?, assumptions)?);
        }
        Ok(and_(&parts))
    };
    let mut lowest: Basic = mu.clone();
    let mut upper: Vec<Basic> = series.upper.clone();
    let mut lower: Vec<Basic> = series.lower.clone();
    let z: Basic = match &series.last {
        _ if r > 0 => {
            for i in 0..r {
                upper.push(d2(&a2(&mu, &int(i))?, &int(r))?);
            }
            // (r is 1 or 2: r**r is 1 or 4)
            mul(&[
                series.argument.clone(),
                int(if r == 1 { 1 } else { 4 }),
                p2(&p, &int(-r))?,
            ])?
        }
        Some(last) if r == -1 => {
            lowest = s2(&mu, last)?;
            if let Some(n) = last.as_rational().filter(|n| n.is_int()) {
                // a finite sum, also when 1 - mu is a pole of the series
                let n: i64 = i64::try_from(numer(n))
                    .map_err(|_| crate::error::overflow(format!("a series of {} terms", last)))?;
                let mut terms: Vec<Basic> = Vec::new();
                for j in 0..=n {
                    crate::timeout::check()?;
                    terms.push(mul(&[
                        coefficient(series, j)?,
                        gamma(&s2(&mu, &int(j))?)?,
                        p2(&p, &s2(&int(j), &mu)?)?,
                    ])?);
                }
                let total: Basic = crate::core::add::add(&terms)?;
                return Ok(Some(ConditionalValue::new(
                    mul(&[kernel.constant.clone(), series.lead.clone(), total])?,
                    condition(&lowest)?,
                )));
            }
            let shifted: Basic = s2(&one(), &mu)?;
            if !not_a_pole(&shifted, assumptions)? {
                return Ok(None);
            }
            lower.push(shifted);
            ng(&m2(&series.argument, &p)?)?
        }
        _ => return Ok(None),
    };
    let value: Basic = mul(&[
        kernel.constant.clone(),
        series.lead.clone(),
        gamma(&mu)?,
        p2(&p, &ng(&mu)?)?,
        closed(&hyper(&upper, &lower, &z)?)?,
    ])?;
    Ok(Some(ConditionalValue::new(value, condition(&lowest)?)))
}

/// `(lead, trigonometric, zeta)` of `F(c*x)**m = lead**m*exp(alpha*x)*(1 +
/// zeta*exp(gamma*x))**m`, `alpha = I*m*c` and `gamma = -2*I*c` for the
/// trigonometric functions, `m*c` and `-2*c` for the hyperbolic ones
/// (`_BINOMIALS`).
fn binomial(kind: Function) -> PolyResult<Option<(Basic, bool, i64)>> {
    Ok(Some(match kind {
        Function::Sin => (d2(&one(), &m2(&int(2), &imaginary_unit())?)?, true, -1),
        Function::Cos => (half(), true, 1),
        Function::Sinh => (half(), false, -1),
        Function::Cosh => (half(), false, 1),
        _ => return Ok(None),
    }))
}

/// Whether `e` is a power, not of a numerical exponent, of one of the functions
/// of [`binomial`].
fn is_symbolic_power(e: &Basic) -> bool {
    e.is_pow()
        && is_fn(
            &e.args()[0],
            &[Function::Sin, Function::Cos, Function::Sinh, Function::Cosh],
        )
        && !crate::core::assumptions::is_number(&e.args()[1])
}

/// The Laplace transform of `sin(c*x)**m` or `sinh(c*x)**m` as real products of
/// rising factorials, for `m = 2*n` or `2*n + 1` with a nonnegative integer `n`
/// (the factors of `(w + 1)_m` paired) (`_paired`).
fn paired(kind: Function, m: &Basic, c: &Basic, p: &Basic, assumptions: &[Basic]) -> OptR {
    let y: Basic = d2(p, &m2(&int(2), c)?)?;
    let Some((parity, n)) = halved(m, assumptions)? else {
        return Ok(None);
    };
    let sine: bool = kind == Function::Sin;
    let turned: Basic = m2(&imaginary_unit(), &y)?;
    if parity == 0 {
        let pair: Basic = if sine {
            m2(&rf(&a2(&one(), &turned)?, &n)?, &rf(&s2(&one(), &turned)?, &n)?)?
        } else {
            m2(&rf(&a2(&one(), &y)?, &n)?, &rf(&s2(&y, &n)?, &n)?)?
        };
        let below: Basic = mul(&[p2(&int(4), &n)?, p.clone(), pair])?;
        return d2(&factorial(m)?, &below).map(Some);
    }
    let above: Basic = a2(&n, &one())?;
    let pair: Basic = if sine {
        m2(
            &rf(&a2(&half(), &turned)?, &above)?,
            &rf(&s2(&half(), &turned)?, &above)?,
        )?
    } else {
        m2(
            &rf(&a2(&y, &half())?, &above)?,
            &rf(&s2(&y, &a2(&n, &half())?)?, &above)?,
        )?
    };
    let below: Basic = mul(&[p2(&int(4), &above)?, c.clone(), pair])?;
    d2(&factorial(m)?, &below).map(Some)
}

/// `sin(c*x)**m`, `cos`, `sinh`, `cosh` with an integer `m >= 0` which is not a
/// number, times `exp(-p*x)`: the binomial sum of exponentials, summed by the
/// Chu-Vandermonde identity (`_binomial_exponentials`).
fn binomial_exponentials(kernel: &Kernel, x: &Basic, assumptions: &[Basic]) -> OptCV {
    let [f] = kernel.factors.as_slice() else {
        return Ok(None);
    };
    if kernel.power != zero() || !is_symbolic_power(f) {
        return Ok(None);
    }
    let (base, m) = (&f.args()[0], &f.args()[1]);
    if m.has(x) {
        return Ok(None);
    }
    let Some((c, r)) = monomial(&base.args()[0], x)? else {
        return Ok(None);
    };
    if r != one() || !nonnegative_integer(m, assumptions)? {
        return Ok(None);
    }
    let Some(kind) = function_of(base) else {
        return Ok(None);
    };
    let Some((lead, trigonometric, zeta)) = binomial(kind)? else {
        return Ok(None);
    };
    let p: &Basic = &kernel.rate;
    // the exponents alpha + gamma*k, k = 0, ..., m, run from alpha to -alpha;
    // w = -(p - alpha)/gamma
    let alpha: Basic = if trigonometric {
        mul(&[imaginary_unit(), m.clone(), c.clone()])?
    } else {
        m2(m, &c)?
    };
    let shifted: Basic = s2(p, &alpha)?;
    let half_m: Basic = d2(m, &int(2))?;
    let twice: Basic = m2(&int(2), &c)?;
    let w: Basic = if trigonometric {
        s2(&ng(&d2(&m2(&imaginary_unit(), p)?, &twice)?)?, &half_m)?
    } else {
        s2(&d2(p, &twice)?, &half_m)?
    };
    let above: Basic = a2(&w, &one())?;
    let value: Basic = if zeta == -1 {
        match paired(kind, m, &c, p, assumptions)? {
            Some(value) => value,
            None => mul(&[p2(&lead, m)?, factorial(m)?, inverse(&m2(&shifted, &rf(&above, m)?)?)?])?,
        }
    } else {
        let series: Basic = closed(&hyper(&[ng(m)?, w], &[above], &int(-zeta))?)?;
        m2(&p2(&lead, m)?, &d2(&series, &shifted)?)?
    };
    let condition: Basic = and_(&[
        crate::core::relational::ne(&c, &zero())?,
        right_half_plane(&shifted, assumptions)?,
        right_half_plane(&a2(p, &alpha)?, assumptions)?,
    ]);
    Ok(Some(ConditionalValue::new(m2(&kernel.constant, &value)?, condition)))
}

/// Whether `f` has a factor of one of the families (`_families`).
fn has_a_family(f: &Basic, x: &Basic) -> bool {
    f.preorder()
        .iter()
        .any(|node| (is_fn(node, &FAMILIES) || is_symbolic_power(node)) && node.has(x))
}

fn term_integral(term: &Basic, x: &Basic, assumptions: &[Basic]) -> OptCV {
    let Some(kernel) = kernel_of(term, x)?.filter(|k| k.rate != zero()) else {
        return Ok(None);
    };
    if let Some(found) = binomial_exponentials(&kernel, x, assumptions)? {
        return Ok(Some(found));
    }
    match series_of(&kernel.factors, x, assumptions)? {
        Some(series) => transform(&series, &kernel, assumptions),
        None => Ok(None),
    }
}

/// `Integral(f, (x, 0, oo))` for `f` a sum of terms `C*x**beta*exp(-p*x)*F(x)`
/// with `F` one of the families of the module (the Hermite and Laguerre
/// polynomials of a symbolic degree, the Bessel functions `J` and `I` and the
/// products of two of one argument, the powers of symbolic integer exponent of
/// `sin`, `cos`, `sinh`, `cosh`), with the condition under which the value holds
/// (where the integral converges, the boundary of the half plane of convergence
/// in `p` left out); `None` for another integrand or range.
///
/// The degree `m` of a polynomial and the exponent of a power must be proved
/// nonnegative integers from the assumptions (`n` an integer with `n >= 0`, `m =
/// 2*n` or `2*n + 1`; the parity of the degree of a Hermite polynomial must be
/// known): `None` otherwise. The Bessel functions take any order at which the
/// series is defined (the order is not proved a negative integer)
/// (`symbolic_order_integral`).
pub fn symbolic_order_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if *a != zero() || *b != Basic::atom(Head::Infinity) || !has_a_family(f, x) {
        return Ok(None);
    }
    let mut total: Option<ConditionalValue> = None;
    for term in terms_of(&crate::core::function::expand_mul(f, false)?) {
        let Some(found) = term_integral(&term, x, assumptions)? else {
            return Ok(None);
        };
        total = Some(match total {
            None => found,
            Some(sum) => sum.add(&found)?,
        });
    }
    Ok(total)
}

/// `2*nu` when it is an odd integer, else `None` (`_half_odd`).
fn half_odd(nu: &Basic) -> Option<Int> {
    nu.as_rational().filter(|r| denom(r) == Int::from(2)).map(numer)
}

/// Whether the node is a Bessel function of half-odd-integer order.
fn is_half_odd(node: &Basic) -> bool {
    is_fn(node, &BESSEL) && half_odd(&node.args()[0]).is_some()
}

/// The Bessel function of order `+-1/2` (`positive`: `1/2`) as an elementary
/// function, principal branches (`_elementary_half`).
fn elementary_half(kind: Function, positive: bool, z: &Basic) -> R {
    use Function as F;
    let root: Basic = sqrt(z)?;
    if kind == F::BesselK {
        return m2(&sqrt(&d2(&pi(), &int(2))?)?, &d2(&apply(F::Exp, &ng(z)?)?, &root)?);
    }
    let numerator: Basic = match (kind, positive) {
        (F::BesselI, true) => apply(F::Sinh, z)?,
        (F::BesselI, false) => apply(F::Cosh, z)?,
        // Y(1/2) = -J(-1/2), Y(-1/2) = J(1/2)
        (F::BesselY, true) => ng(&apply(F::Cos, z)?)?,
        (F::BesselJ, false) => apply(F::Cos, z)?,
        _ => apply(F::Sin, z)?,
    };
    m2(&sqrt(&d2(&int(2), &pi())?)?, &d2(&numerator, &root)?)
}

/// `f` with every Bessel function `J`, `Y`, `I`, `K` of a half-odd-integer order
/// written as an elementary function (DLMF 10.16.1, 10.39.1 and the recurrences
/// 10.6.1, 10.29.1), on the principal branches (`elementary_bessel`).
pub fn elementary_bessel(f: &Basic) -> R {
    use crate::core::function::replace_where;
    if !f.preorder().iter().any(is_half_odd) {
        return Ok(f.clone());
    }
    // the recurrences first: every order is then 1/2 or -1/2
    let lowered: Basic = replace_where(f, &is_half_odd, &|node| {
        crate::functions::expand_func::expand_func(node, true)
    })?;
    let twice = |node: &Basic| -> Option<(Function, bool)> {
        let kind: Function = function_of(node).filter(|f| BESSEL.contains(f))?;
        let order: Int = half_odd(&node.args()[0])?;
        (order == Int::ONE || order == -Int::ONE).then_some((kind, order == Int::ONE))
    };
    replace_where(&lowered, &|node| twice(node).is_some(), &|node| match twice(node) {
        Some((kind, positive)) => elementary_half(kind, positive, &node.args()[1]),
        None => Ok(node.clone()),
    })
}

/// `Integral(f, (x, a, b))` with its Bessel functions of half-odd-integer order
/// written as elementary functions ([`elementary_bessel`]), and the hyperbolic
/// functions of the result as exponentials, by
/// [`crate::integrals::definite::conditional_integral`]; `None` when `f` has no
/// such function or the integral is not found (`half_integer_bessel_integral`).
pub fn half_integer_bessel_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    use crate::core::function::{expand_with, Hints};
    use crate::core::rewriting::{rewrite, RewriteHints};
    let mut g: Basic = elementary_bessel(f)?;
    if g == *f {
        return Ok(None);
    }
    let hyperbolic: [Function; 3] = [Function::Sinh, Function::Cosh, Function::Tanh];
    if has_fn(&g, &hyperbolic) {
        let hints = Hints {
            power_base: false,
            log: false,
            ..Hints::DEFAULT
        };
        g = expand_with(&rewrite(&g, &hyperbolic, "exp", &RewriteHints::default())?, true, hints)?;
    }
    crate::integrals::definite::conditional_integral(&g, x, a, b, assumptions, false, false, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    fn s(name: &str) -> Basic {
        Symbol::new(name, &[]).0
    }

    #[test]
    fn linear_functions() {
        let (x, a) = (s("x"), s("a"));
        let e: Basic = a2(&m2(&a, &x).unwrap(), &int(3)).unwrap();
        assert_eq!(linear(&e, &x).unwrap(), Some((int(3), a)));
        assert_eq!(linear(&p2(&x, &int(2)).unwrap(), &x).unwrap(), None);
    }

    #[test]
    fn half_odd_orders() {
        assert_eq!(half_odd(&d2(&int(-3), &int(2)).unwrap()), Some(Int::from(-3)));
        assert_eq!(half_odd(&int(2)), None);
        let k: Basic = Basic::new(Head::Function(Function::BesselI), vec![half(), s("z")]);
        let shown: String = elementary_bessel(&p2(&k, &int(2)).unwrap()).unwrap().to_string();
        assert_eq!(shown, "2*sinh(z)**2/(pi*z)");
    }
}
