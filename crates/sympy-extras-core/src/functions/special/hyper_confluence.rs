//! The limits and the expansions of `hyper` at `x = 0` when parameters tend
//! to `+oo` (the confluence of hypergeometric functions), ported from
//! `sympy_extras.functions.special.hyper` (`Hyper._confluence`,
//! `_confluent_value`, `_confluent_nseries`, `_confluent_expansion`).

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::{is, terms_of};
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::core::series::{caught, eval_nseries};
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::special::hyper::{hyper, hyper_ap, hyper_bq, hyper_node};
use crate::numbers::{denom, numer, Int, Rat};

fn int(n: i64) -> Basic {
    Basic::integer(n.into())
}

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

fn hyperexpand(e: &Basic) -> PolyResult<Basic> {
    use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
    hyperexpand(e, false, Rewrite::Default, None)
}

/// `1/e`.
fn inverse(e: &Basic) -> PolyResult<Basic> {
    div(&Basic::one(), e)
}

/// The side of a limit at 0 in the direction `cdir`.
pub(crate) fn direction(cdir: &Basic) -> PolyResult<&'static str> {
    let negative: bool = yes(&crate::functions::elementary::complexes::re(cdir)?, Predicate::negative);
    Ok(if negative { "-" } else { "+" })
}

/// The limit of `e` at `x = 0` from the side `dir`, `None` when it is not
/// found.
pub(crate) fn limit_at_zero(e: &Basic, x: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let found: Basic = match crate::core::limits::limit(e, x, &Basic::zero(), dir) {
        Ok(found) => found,
        Err(err) if caught(&err, true, true, false, false) => return Ok(None),
        Err(err) => return Err(err),
    };
    let unevaluated: bool = found.preorder().iter().any(|n| matches!(n.head(), Head::Limit));
    Ok((!found.free_symbols().contains(x) && !unevaluated).then_some(found))
}

/// The limit of a hypergeometric function with parameters tending to `+oo`
/// ([`confluence`]): the limits of the other upper and lower parameters,
/// `growth = z*prod(A)/prod(B)` and its limit `w` (`_Confluence`).
struct Confluence {
    upper: Vec<Basic>,
    lower: Vec<Basic>,
    growth: Basic,
    w: Basic,
    /// The parameters `A` and `B` as given.
    infinite_upper: Vec<Basic>,
    infinite_lower: Vec<Basic>,
}

/// The data of the limit at `x = 0` when parameters tend to `+oo` (the
/// confluence of hypergeometric functions): with the upper parameters `A`
/// and the lower ones `B` which do, the term `k` of the series tends to
/// that of the function of the other parameters at `w = lim
/// z*prod(A)/prod(B)`, as `(A)_k/A**k` and `(B)_k/B**k` tend to 1. The terms
/// are dominated (`(A)_k <= A**k*k!` for `A >= 1`, `(B)_k >= B**k`) by those
/// of a series with one more upper parameter for every `A`, which converges
/// when it has no more upper than lower parameters, or one more and `|w| <
/// 1`: `hyper((x,), (1,), 1/x)` tends to `hyper((), (1,), 1) = besseli(0,
/// 2)` at infinity, `hyper((1,), (x,), 1)` to 1. An `A` with a `B` of its
/// own for which `B - A` tends to a real number `-d` or to `+oo` is
/// dominated with it, `(A)_k/(B)_k = prod(1 + (A - B)/(B + i)) <=
/// (e*k)**max(d, 0)` for `B >= 1` (a power of `k`, which keeps a series of
/// these kinds convergent), and counts for no upper parameter: `hyper((x,),
/// (x + 1,), 1)` and `hyper((x,), (x - 1,), 1)` tend to `hyper((), (), 1) =
/// E`. So does a finite upper parameter `a` with a `B` which is left,
/// `|(a)_k|/(B)_k <= 1` from `B >= |a|` on: `hyper((1, 1), (x,), 1/2)` tends
/// to 1. The function must be its series near the limit (`p <= q`, or `p =
/// q + 1` with `|lim z| < 1`, or `z = 1` and no `A`). `None` when the rule
/// does not apply.
fn confluence(e: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<Confluence>> {
    use crate::functions::elementary::complexes::abs_;
    let dir: &str = direction(cdir)?;
    let at_zero = |v: &Basic| limit_at_zero(v, x, dir);
    let inside = |v: &Basic| -> PolyResult<bool> { Ok(yes(&sub(&Basic::one(), &abs_(v)?)?, Predicate::positive)) };
    let (ap, bq, argument) = (hyper_ap(e), hyper_bq(e), &e.args()[2]);
    let mut upper: Vec<Basic> = Vec::new();
    let mut lower: Vec<Basic> = Vec::new();
    let mut infinite_upper: Vec<Basic> = Vec::new();
    let mut infinite_lower: Vec<Basic> = Vec::new();
    for given in ap {
        let Some(value) = at_zero(given)? else {
            return Ok(None);
        };
        if matches!(value.head(), Head::Infinity) {
            infinite_upper.push(given.clone());
        } else if yes(&value, Predicate::finite) {
            upper.push(value);
        } else {
            return Ok(None);
        }
    }
    for given in bq {
        let Some(value) = at_zero(given)? else {
            return Ok(None);
        };
        if matches!(value.head(), Head::Infinity) {
            infinite_lower.push(given.clone());
        } else if yes(&value, Predicate::finite)
            && (is(&value, Predicate::integer) == Some(false) || yes(&value, Predicate::positive))
        {
            lower.push(value);
        } else {
            return Ok(None);
        }
    }
    if infinite_upper.is_empty() && infinite_lower.is_empty() {
        return Ok(None);
    }
    let (p, q) = (ap.len(), bq.len());
    if p > q + 1 {
        return Ok(None);
    }
    if p == q + 1 {
        let z0: Basic = match at_zero(argument)? {
            Some(z0) if yes(&z0, Predicate::finite) => z0,
            _ => return Ok(None),
        };
        if !inside(&z0)? && !(*argument == Basic::one() && infinite_upper.is_empty()) {
            return Ok(None);
        }
    }
    let mut factors: Vec<Basic> = vec![argument.clone()];
    factors.extend(infinite_upper.iter().cloned());
    for b in &infinite_lower {
        factors.push(inverse(b)?);
    }
    let growth: Basic = mul(&factors)?;
    let w: Basic = match at_zero(&growth)? {
        Some(w) if yes(&w, Predicate::finite) => w,
        _ => return Ok(None),
    };
    let count = |v: &[Basic]| -> i64 { i64::try_from(v.len()).unwrap_or(i64::MAX) };
    let excess: i64 = count(&upper) + count(&infinite_upper) - count(&lower);
    if excess > 1 || (excess == 1 && !inside(&w)?) {
        // the upper parameters with a lower one of their own
        let mut free: Vec<Basic> = infinite_lower.clone();
        let mut unpaired: i64 = 0;
        for a in &infinite_upper {
            let mut partner: Option<usize> = None;
            for (k, b) in free.iter().enumerate() {
                let paired: bool = at_zero(&sub(b, a)?)?.is_some_and(|gap| {
                    matches!(gap.head(), Head::Infinity) || (yes(&gap, Predicate::finite) && yes(&gap, Predicate::real))
                });
                if paired {
                    partner = Some(k);
                    break;
                }
            }
            match partner {
                Some(k) => {
                    free.remove(k);
                }
                None => unpaired += 1,
            }
        }
        // and the finite ones with those which are left
        let spared: usize = free.len().min(upper.len());
        free.drain(..spared);
        let excess: i64 = count(&upper[spared..]) + unpaired - count(&lower);
        if unpaired > 0 || excess > 1 {
            return Ok(None);
        }
        let mut factors: Vec<Basic> = vec![argument.clone()];
        for b in &free {
            factors.push(inverse(b)?);
        }
        let bound: Basic = match at_zero(&mul(&factors)?)? {
            Some(bound) if yes(&bound, Predicate::finite) => bound,
            _ => return Ok(None),
        };
        if excess == 1 && !inside(&bound)? {
            return Ok(None);
        }
    }
    Ok(Some(Confluence {
        upper,
        lower,
        growth,
        w,
        infinite_upper,
        infinite_lower,
    }))
}

/// The limit at `x = 0` when parameters tend to `+oo` ([`confluence`]);
/// `None` when the rule does not apply, or for the value zero
/// (`_confluent_value`).
pub(crate) fn confluent_value(e: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let Some(data) = confluence(e, x, cdir)? else {
        return Ok(None);
    };
    if yes(&data.w, Predicate::zero) || data.upper.iter().any(|a| yes(a, Predicate::zero)) {
        return Ok(Some(Basic::one()));
    }
    let value: Basic = hyperexpand(&hyper(&data.upper, &data.lower, &data.w)?)?;
    Ok((!yes(&value, Predicate::zero)).then_some(value))
}

/// `ceiling(n/rho)` for a positive rational `rho`, `None` when it is more
/// than `most` or `rho` is not one.
fn count_of_terms(n: i64, rho: &Basic, most: i64) -> Option<i64> {
    let r: &Rat = rho.as_rational()?;
    let (p, q) = (numer(r), denom(r));
    if p <= Int::ZERO {
        return None;
    }
    let product: Int = Int::from(n) * q;
    if product <= Int::ZERO {
        return Some(0); // (no term: Python's range of a negative count)
    }
    let count: Int = (product + &p - Int::ONE) / p;
    i64::try_from(&count).ok().filter(|c| *c <= most)
}

/// The expansion at `x = 0` when parameters tend to `+oo` and
/// `z*prod(A)/prod(B)` of [`confluence`] tends to 0 as `x**rho`: the term
/// `k` of the series is `O(x**(k*rho))`, and the rest from the term `K` on
/// is that term times a series of the same kind, which is bounded: the sum
/// of the expansions of the terms below `K = ceiling(n/rho)`. `hyper((1,),
/// (x,), 1)` is `1 + 1/x + 1/(x*(x + 1)) + ...` at infinity. `None` when
/// this does not apply (`_confluent_nseries`).
pub(crate) fn confluent_nseries(
    e: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::core::subs::subs;
    if !yes(x, Predicate::positive) && *cdir == Basic::one() {
        // from the right the variable is positive: sqrt(1/x), the parameter of hyper((1,), (sqrt(x),), 1) at
        // infinity, has no leading term for a variable which is not known to be
        let name: String = match x.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
            _ => x.to_string(),
        };
        let positive: Basic = Dummy::new(&name, &[(Predicate::positive, true)]).0;
        let moved = |v: &[Basic]| -> PolyResult<Vec<Basic>> { v.iter().map(|a| subs(a, x, &positive)).collect() };
        let node: Basic = hyper_node(
            moved(hyper_ap(e))?,
            moved(hyper_bq(e))?,
            subs(&e.args()[2], x, &positive)?,
        );
        return match confluent_nseries(&node, &positive, n, logx, cdir)? {
            Some(found) => subs(&found, &positive, x).map(Some),
            None => Ok(None),
        };
    }
    let Some(data) = confluence(e, x, cdir)? else {
        return Ok(None);
    };
    if !yes(&data.w, Predicate::zero) {
        return confluent_expansion(e, &data, x, n, logx, cdir);
    }
    let rho: Basic = match crate::core::series::leadterm(&data.growth, x, None, cdir) {
        Ok((_, rho)) => rho,
        Err(err) if caught(&err, true, true, false, false) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(count) = count_of_terms(n, &rho, 64) else {
        return Ok(None);
    };
    let argument: &Basic = &e.args()[2];
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..count {
        let rising = |parameters: &[Basic]| -> PolyResult<Basic> {
            let mut factors: Vec<Basic> = Vec::new();
            for a in parameters {
                for i in 0..k {
                    factors.push(add(&[a.clone(), int(i)])?);
                }
            }
            mul(&factors)
        };
        let factorial: Basic = crate::functions::combinatorial::factorials::factorial(&int(k))?;
        let term: Basic = div(
            &mul(&[rising(hyper_ap(e))?, pow(argument, &int(k))?])?,
            &mul(&[rising(hyper_bq(e))?, factorial])?,
        )?;
        terms.push(if term.free_symbols().contains(x) {
            eval_nseries(&term, x, n, logx, cdir)?
        } else {
            term
        });
    }
    terms.push(crate::core::order::order_at_zero(&pow(x, &int(n))?, x)?);
    add(&terms).map(Some)
}

/// The expansion at `x = 0` when parameters tend to `+oo` and
/// `z*prod(A)/prod(B)` of [`confluence`] tends to a number `w` which is not
/// 0, the other parameters being constants. The term `k` of the series is
/// the term `T_k` of `F(w) = hyper(upper, lower, w)` times
///
/// `G_k = (z*prod(A)/(prod(B)*w))**k * prod((A)_k/A**k) / prod((B)_k/B**k)`
///
/// which tends to 1, and `log((P)_k/P**k) = sum(log(1 + i/P), i < k) =
/// sum((-1)**(m+1)/(m*P**m)*S_m(k), m >= 1)` with the sums of powers `S_m(k)
/// = sum(i**m, i < k)`, polynomials in `k` (Faulhaber). So `G_k` has an
/// expansion in powers of `x` whose coefficients are polynomials in `k`, and
/// `sum(k**j*T_k) = (w*d/dw)**j F(w)`: the function is
/// `sum(c_j(x)*(w*d/dw)**j F(w))` up to `O(x**n)`. (The expansion of `G_k`
/// holds uniformly for `k**2*x**rho <= 1` with a remainder
/// `O(k**(2*n)*x**n)`, and the terms beyond are smaller than every power of
/// `x`: the series of [`confluence`] are dominated by `sum(k**d*r**k)` or by
/// `sum(k**d/k!)`.) `hyper((x,), (x + 1,), 1)` is `E*(1 - 1/x + 2/x**2 -
/// ...)` at infinity (the Bell numbers). `None` when this does not apply
/// (`_confluent_expansion`).
fn confluent_expansion(
    e: &Basic,
    data: &Confluence,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::exponential::{exp, log};
    use crate::functions::special::zeta_functions::bernoulli_polynomial;
    let moving = |given: &Basic| data.infinite_upper.contains(given) || data.infinite_lower.contains(given);
    if hyper_ap(e)
        .iter()
        .chain(hyper_bq(e))
        .any(|given| !moving(given) && given.free_symbols().contains(x))
    {
        return Ok(None);
    }
    if !yes(&data.w, Predicate::finite)
        || is(&data.w, Predicate::zero) != Some(false)
        || data.w.free_symbols().contains(x)
    {
        return Ok(None);
    }
    let k: Basic = Dummy::new("k", &[(Predicate::positive, true)]).0;
    let mut exponent: Basic = mul(&[k.clone(), log(&div(&data.growth, &data.w)?)?])?;
    for (sign, parameters) in [(1, &data.infinite_upper), (-1, &data.infinite_lower)] {
        for parameter in parameters {
            let rho: Basic = match crate::core::series::leadterm(&inverse(parameter)?, x, None, cdir) {
                Ok((_, rho)) => rho,
                Err(err) if caught(&err, true, true, false, false) => return Ok(None),
                Err(err) => return Err(err),
            };
            let Some(count) = count_of_terms(n, &rho, 16) else {
                return Ok(None);
            };
            for m in 1..=count {
                let powers: Basic = div(
                    &sub(
                        &bernoulli_polynomial(m + 1, &k)?,
                        &bernoulli_polynomial(m + 1, &Basic::zero())?,
                    )?,
                    &int(m + 1),
                )?;
                let alternating: i64 = if m % 2 == 1 { sign } else { -sign };
                let below: Basic = mul(&[int(m), pow(parameter, &int(m))?])?;
                exponent = add(&[exponent, div(&mul(&[int(alternating), powers])?, &below)?])?;
            }
        }
    }
    let series: Basic = match eval_nseries(&exp(&exponent)?, x, n, logx, cdir) {
        Ok(series) => series,
        Err(err) if caught(&err, true, true, false, false) => return Ok(None),
        Err(err) => return Err(err),
    };
    let v: Basic = Dummy::new("v", &[]).0;
    let limiting: Basic = hyperexpand(&hyper(&data.upper, &data.lower, &v)?)?;
    let mut derivatives: Vec<Basic> = vec![limiting];
    let mut total: Vec<Basic> = Vec::new();
    let known: Basic = crate::core::function::expand_method(&crate::core::order::remove_o(&series)?)?;
    for term in terms_of(&known) {
        crate::timeout::check()?;
        let (coefficient, power) = crate::core::expr::as_independent(&term, &k, false)?;
        let (base, exponent) = crate::core::expr::as_base_exp(&power)?;
        let degree: usize = if power == Basic::one() {
            0
        } else {
            let found: Option<usize> = exponent
                .as_rational()
                .filter(|r| r.is_int())
                .and_then(|r| usize::try_from(&numer(r)).ok());
            match found {
                Some(degree) if base == k => degree,
                _ => return Ok(None),
            }
        };
        while derivatives.len() <= degree {
            let last: &Basic = &derivatives[derivatives.len() - 1];
            let next: Basic = mul(&[v.clone(), crate::core::function::diff(last, &[(v.clone(), 1)])?])?;
            derivatives.push(next);
        }
        let value: Basic = crate::core::subs::subs(&derivatives[degree], &v, &data.w)?;
        let undefined: bool = value.preorder().iter().any(|t| {
            matches!(
                t.head(),
                Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
            )
        });
        if undefined || is(&value, Predicate::finite) == Some(false) {
            return Ok(None);
        }
        total.push(mul(&[coefficient, value])?);
    }
    total.push(crate::core::order::order_at_zero(&pow(x, &int(n))?, x)?);
    add(&total).map(Some)
}
