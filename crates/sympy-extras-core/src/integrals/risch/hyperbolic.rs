//! Port of `sympy_extras/integrals/risch/hyperbolic.py`: the hyperbolic
//! functions in the transcendental Risch algorithm, their exponential forms,
//! which the tower is built from, and the rewriting of an antiderivative back
//! through them.
//!
//! A hyperbolic function of `u` is a rational function of `exp(u)`, an
//! identity between meromorphic functions of `u`, true at every complex
//! point: the integrand is rewritten through them before the tower is built
//! ([`hyperbolic_exp_form`]), without the imaginary unit the trigonometric
//! functions need. The answer, a function of `exp(u)`, is rewritten back by
//! [`exp_to_hyperbolic`]: with `theta = exp(g)` (`g` the argument of the user's
//! functions, divided by the least common denominator of the multiples of it
//! in the exponentials), a rational function `A(theta)/B(theta)` is multiplied
//! above and below by the power of `theta` which centres the exponents of `B`,
//! and the terms `c_k theta**k + c_-k theta**-k` are paired into `(c_k + c_-k)
//! cosh(k g) + (c_k - c_-k) sinh(k g)`; a quotient by a single hyperbolic term
//! is distributed, and `sinh/cosh` becomes `tanh`. Each step is an identity, so
//! the rewritten antiderivative is one too. In an antiderivative, a logarithm
//! `c*log(P(theta))` with `c` constant is moreover written `c*m*g +
//! c*log(theta**-m*P(theta))` (`m` the centre of the exponents of `P`), with the
//! constant factors of the argument dropped: the two differ by a locally
//! constant function (multiples of `2*pi*I`), which an antiderivative may. Each
//! form is kept only if it has fewer operations than the exponential one (ties
//! go to the hyperbolic form).
//!
//! Bronstein, *Symbolic Integration I: Transcendental Functions*, 2nd edition,
//! Springer, 2005 (Section 5.1).

#![allow(clippy::type_complexity)]

use super::risch::{
    add, atoms, exp, int, integer_lcm, is_fn, is_rational_function, log, mul, pw, ratio, sincos_unsupported,
    small_rational, xrep,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::{Basic, Function};
use crate::core::expr::{as_independent, as_numer_denom, factors_of, terms_of};
use crate::core::function::count_ops;
use crate::core::printing::could_extract_minus_sign;
use crate::core::sorting::sort_key;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, Int, Rat};

type R = PolyResult<Basic>;

/// The coefficients of a Laurent polynomial by doubled exponent.
type Laurent = Vec<(i64, RationalFunction)>;

/// The hyperbolic functions which the tower is built through exponentials
/// from (`HYPERBOLIC`).
pub(crate) const HYPERBOLIC: [Function; 6] = [
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
];

fn function(f: Function, u: &Basic) -> R {
    crate::functions::apply_function(f, std::slice::from_ref(u))
}

/// The free and the dependent factors of `e` for several symbols
/// (`as_independent(*symbols, as_Add=False)`).
pub(crate) fn independent_factors(e: &Basic, symbols: &[Basic]) -> PolyResult<(Basic, Basic)> {
    let depends = |a: &Basic| symbols.iter().any(|s| a.has(s));
    if *e == Basic::zero() {
        return Ok((e.clone(), e.clone()));
    }
    if !e.is_mul() {
        return Ok(if depends(e) {
            (Basic::one(), e.clone())
        } else {
            (e.clone(), Basic::one())
        });
    }
    let (dependent, free): (Vec<Basic>, Vec<Basic>) = e.args().iter().cloned().partition(|a| depends(a));
    Ok((mul(&free)?, mul(&dependent)?))
}

/// The hyperbolic function `e` of `u` as a rational function of `exp(u)` and
/// `exp(-u)`, an identity at every complex point (`hyperbolic_exp_form`).
pub fn hyperbolic_exp_form(e: &Basic) -> R {
    if !is_fn(e, &HYPERBOLIC) {
        return Err(PolyError::Type(format!("a hyperbolic function is expected, got {}", e)));
    }
    let u: &Basic = &e.args()[0];
    let p: Basic = exp(u)?;
    let m: Basic = exp(&mul(&[int(-1), u.clone()])?)?;
    let plus: Basic = add(&[p.clone(), m.clone()])?;
    let minus: Basic = add(&[p, mul(&[int(-1), m])?])?;
    if is_fn(e, &[Function::Sinh]) {
        mul(&[small_rational(1, 2), minus])
    } else if is_fn(e, &[Function::Cosh]) {
        mul(&[small_rational(1, 2), plus])
    } else if is_fn(e, &[Function::Tanh]) {
        mul(&[minus, pw(&plus, &int(-1))?])
    } else if is_fn(e, &[Function::Coth]) {
        mul(&[plus, pw(&minus, &int(-1))?])
    } else if is_fn(e, &[Function::Sech]) {
        mul(&[int(2), pw(&plus, &int(-1))?])
    } else {
        mul(&[int(2), pw(&minus, &int(-1))?])
    }
}

/// The arguments `u` of the user's hyperbolic functions, one for each class of
/// arguments whose parts in `x` are rational multiples of one another (the one
/// with the fewest operations) (`_directions`).
fn directions(args: &[Basic], x: &Basic) -> PolyResult<Vec<Basic>> {
    let mut keyed: Vec<(i64, Basic)> = Vec::new();
    for u in args {
        keyed.push((count_ops(u)?, u.clone()));
    }
    keyed.sort_by_cached_key(|(n, u)| (*n, sort_key(u)));
    let mut reps: Vec<Basic> = Vec::new();
    'outer: for (_, u) in keyed {
        let v: Basic = as_independent(&u, x, true)?.1;
        for r in &reps {
            if ratio(&v, &as_independent(r, x, true)?.1)?.is_some() {
                continue 'outer;
            }
        }
        reps.push(u);
    }
    Ok(reps)
}

fn small(e: &Basic) -> Option<i64> {
    super::logderivative::integer_of(e).and_then(|n| i64::try_from(&n).ok())
}

/// The powers `sinh(a)**p*cosh(a)**q` with `p*q < 0` of a product as powers of
/// `tanh(a)` or `coth(a)`: `tanh == sinh/cosh` identically (`_tanh_pairs`).
fn tanh_pairs(e: &Basic) -> R {
    let mut powers: Vec<(Basic, i64, i64)> = Vec::new();
    let mut out: Vec<Basic> = Vec::new();
    for f in factors_of(e) {
        let (mut base, mut k): (Basic, i64) = (f.clone(), 1);
        if f.is_pow() {
            if let Some(n) = small(&f.args()[1]) {
                base = f.args()[0].clone();
                k = n;
            }
        }
        if !is_fn(&base, &[Function::Sinh, Function::Cosh]) {
            out.push(f);
            continue;
        }
        let a: &Basic = &base.args()[0];
        let at: usize = match powers.iter().position(|(b, _, _)| b == a) {
            Some(at) => at,
            None => {
                powers.push((a.clone(), 0, 0));
                powers.len() - 1
            }
        };
        if is_fn(&base, &[Function::Sinh]) {
            powers[at].1 += k;
        } else {
            powers[at].2 += k;
        }
    }
    if !powers.iter().any(|(_, p, q)| p.signum() * q.signum() < 0) {
        return Ok(e.clone());
    }
    for (a, p, q) in powers {
        let (mut p, mut q) = (p, q);
        if p > 0 && 0 > q {
            let k: i64 = p.min(-q);
            out.push(pw(&function(Function::Tanh, &a)?, &int(k))?);
            p -= k;
            q += k;
        } else if q > 0 && 0 > p {
            let k: i64 = q.min(-p);
            out.push(pw(&function(Function::Coth, &a)?, &int(k))?);
            p += k;
            q -= k;
        }
        out.push(pw(&function(Function::Sinh, &a)?, &int(p))?);
        out.push(pw(&function(Function::Cosh, &a)?, &int(q))?);
    }
    mul(&out)
}

/// The rewriting of the rational functions of `theta == exp(u/n)` (`u` the
/// argument of the user's functions) through `cosh` and `sinh` of the multiples
/// of `u/(2*n)` (`_Direction`).
struct Direction<'a> {
    theta: Basic,
    u: &'a Basic,
    n: Int,
    x: &'a Basic,
    back: Vec<(Basic, Basic)>,
}

impl<'a> Direction<'a> {
    fn new(theta: Basic, u: &'a Basic, n: Int, x: &'a Basic) -> PolyResult<Direction<'a>> {
        let step: Basic = Basic::from_rational(Rat::ONE / Rat::from(n.clone()));
        let back: Vec<(Basic, Basic)> = vec![(theta.clone(), exp(&mul(&[step, u.clone()])?)?)];
        Ok(Direction { theta, u, n, x, back })
    }

    fn is_rational(&self, e: &Basic) -> bool {
        is_rational_function(e, std::slice::from_ref(&self.theta))
    }

    fn exp_form(&self, e: &Basic) -> R {
        xrep(e, &self.back)
    }

    /// The argument of the hyperbolic functions of the doubled exponent `k`:
    /// `theta**(k/2) == exp(angle(k))` (`angle`).
    fn angle(&self, k: i64) -> R {
        let c: Rat = Rat::from(Int::from(k)) / Rat::from(Int::from(2) * &self.n);
        mul(&[Basic::from_rational(c), self.u.clone()])
    }

    /// The terms of the Laurent polynomial `Sum(c_k*theta**(k/2))` (doubled
    /// exponents `k`) paired through `cosh` and `sinh`: `c_k*theta**(k/2) +
    /// c_-k*theta**(-k/2)` is `(c_k + c_-k)*cosh(angle(k)) + (c_k -
    /// c_-k)*sinh(angle(k))` (or, if `shortest`, the exponential form when it is
    /// shorter) (`pairs`).
    fn pairs(&self, coefficients: &Laurent, shortest: bool) -> PolyResult<Vec<Basic>> {
        let get = |k: i64| -> RationalFunction {
            coefficients
                .iter()
                .find(|(j, _)| *j == k)
                .map_or_else(RationalFunction::zero, |(_, c)| c.clone())
        };
        let mut sizes: Vec<i64> = coefficients.iter().map(|(k, _)| k.abs()).collect();
        sizes.sort_unstable();
        sizes.dedup();
        let mut terms: Vec<Basic> = Vec::new();
        for a in sizes {
            if a == 0 {
                terms.push(get(0).as_expr()?);
                continue;
            }
            let (cp, cm) = (get(a), get(-a));
            let angle: Basic = self.angle(a)?;
            let mut form: Basic = add(&[
                mul(&[cp.add(&cm)?.as_expr()?, function(Function::Cosh, &angle)?])?,
                mul(&[cp.sub(&cm)?.as_expr()?, function(Function::Sinh, &angle)?])?,
            ])?;
            if shortest {
                let plain: Basic = add(&[
                    mul(&[cp.as_expr()?, exp(&angle)?])?,
                    mul(&[cm.as_expr()?, exp(&self.angle(-a)?)?])?,
                ])?;
                if count_ops(&plain)? < count_ops(&form)? {
                    form = plain;
                }
            }
            terms.push(form);
        }
        Ok(terms)
    }

    /// The Laurent polynomial `Sum(c_k*theta**(k/2))` (doubled exponents `k`)
    /// through `cosh` and `sinh` (`balanced`).
    fn balanced(&self, coefficients: &Laurent) -> R {
        add(&self.pairs(coefficients, false)?)
    }

    fn poly(&self, e: &RationalFunction) -> PolyResult<TowerPoly> {
        TowerPoly::from_expr(&e.as_expr()?, &self.theta)
    }

    /// The terms of `q` with their exponents doubled and shifted by the sum of
    /// the extreme ones, and that sum.
    fn centred(q: &TowerPoly) -> (Laurent, i64) {
        let terms = q.terms();
        let centre: i64 = match (terms.first(), terms.last()) {
            (Some(a), Some(b)) => a.0 as i64 + b.0 as i64,
            _ => 0,
        };
        (
            terms.into_iter().map(|(k, c)| (2 * k as i64 - centre, c)).collect(),
            centre,
        )
    }

    /// The rational function `e` of theta as a quotient of two hyperbolic
    /// forms: each square-free factor of the denominator is centred, its
    /// constant factor moved to the numerator, and the numerator is shifted by
    /// the sum of the centres (`fraction`).
    fn fraction(&self, e: &Basic) -> PolyResult<(Basic, Basic)> {
        let fe: RationalFunction = RationalFunction::from_expr(e)?;
        let num: TowerPoly = self.poly(&fe.numerator()?)?;
        let den: TowerPoly = self.poly(&fe.denominator()?)?;
        let mut centre: i64 = 0;
        let mut factors: Vec<Basic> = Vec::new();
        let mut content: Basic = Basic::one();
        for (q, m) in den.sqf_list_include() {
            let m: i64 = m as i64;
            let (terms, c) = Direction::centred(&q);
            centre += m * c;
            let (k, h) = crate::core::expr::primitive(&self.balanced(&terms)?)?;
            content = mul(&[content, pw(&k, &int(m))?])?;
            factors.push(pw(&h, &int(m))?);
        }
        let nc: Laurent = num
            .terms()
            .into_iter()
            .map(|(k, c)| (2 * k as i64 - centre, c))
            .collect();
        Ok((mul(&[self.balanced(&nc)?, pw(&content, &int(-1))?])?, mul(&factors)?))
    }

    /// The coefficients of `e` by doubled exponent if it is a Laurent polynomial
    /// in theta, else `None` (`laurent`).
    fn laurent(&self, e: &Basic) -> PolyResult<Option<Laurent>> {
        let fe: RationalFunction = RationalFunction::from_expr(e)?;
        let den: TowerPoly = self.poly(&fe.denominator()?)?;
        if !den.is_monomial() {
            return Ok(None);
        }
        let Some((l, c)) = den.terms().into_iter().next() else {
            return Ok(None);
        };
        let num: TowerPoly = self.poly(&fe.numerator()?)?;
        let mut out: Laurent = Vec::new();
        for (k, a) in num.terms() {
            out.push((2 * (k as i64 - l as i64), a.div(&c)?));
        }
        Ok(Some(out))
    }

    /// `rational` before the fallback on the exponential form.
    fn hyperbolic_form(&self, e: &Basic) -> R {
        if let Some(laurent) = self.laurent(e)? {
            // a Laurent polynomial: the shorter form of each pair
            return add(&self.pairs(&laurent, true)?);
        }
        let (num, den) = self.fraction(e)?;
        let inv: Basic = pw(&den, &int(-1))?;
        if factors_of(&den).iter().any(|f| f.is_add()) {
            return tanh_pairs(&mul(&[num, inv])?);
        }
        let mut terms: Vec<Basic> = Vec::new();
        for t in terms_of(&crate::core::function::expand_default(&num)?) {
            terms.push(tanh_pairs(&mul(&[t, inv.clone()])?)?);
        }
        add(&terms)
    }

    /// The shorter of the exponential and the hyperbolic forms of the rational
    /// function `e` of theta (constant terms dropped if `top`, `e` then being a
    /// part of an antiderivative) (`rational`).
    fn rational(&self, e: &Basic, top: bool) -> R {
        let mut original: Basic = self.exp_form(e)?;
        let mut form: Basic = match self.hyperbolic_form(e) {
            Ok(form) => form,
            Err(error) if sincos_unsupported(&error) => return Ok(original),
            Err(error) => return Err(error),
        };
        if top {
            form = self.dropconst(&form)?;
            original = self.dropconst(&original)?;
        }
        Ok(if count_ops(&form)? <= count_ops(&original)? {
            form
        } else {
            original
        })
    }

    fn dropconst(&self, e: &Basic) -> R {
        add(&terms_of(e).into_iter().filter(|i| i.has(self.x)).collect::<Vec<_>>())
    }

    /// `e` with its maximal rational subexpressions in theta rewritten (an
    /// identity) (`rw`, and `rw_arg` on the arguments which are not
    /// expressions).
    fn rw(&self, e: &Basic) -> R {
        let th: &Basic = &self.theta;
        if !e.has(th) {
            return Ok(e.clone());
        }
        if self.is_rational(e) {
            return self.rational(e, false);
        }
        if e.is_add() || e.is_mul() {
            let mut rat: Vec<Basic> = Vec::new();
            let mut rest: Vec<Basic> = Vec::new();
            for i in e.args() {
                if i.has(th) && self.is_rational(i) {
                    rat.push(i.clone());
                } else {
                    rest.push(self.rw(i)?);
                }
            }
            if !rat.is_empty() {
                rest.push(self.rational(&if e.is_add() { add(&rat)? } else { mul(&rat)? }, false)?);
            }
            return if e.is_add() { add(&rest) } else { mul(&rest) };
        }
        let args: Vec<Basic> = e.args().iter().map(|i| self.rw(i)).collect::<PolyResult<_>>()?;
        crate::core::function::rebuild_evaluated(e, args)
    }

    /// `log(p)` for `p` rational in theta as `(c, h)` with `log(p) == c + log(h)`
    /// up to a locally constant function: `c` a multiple of `u` and `h` a
    /// hyperbolic form free of constant factors (`log_forms`).
    fn log_forms(&self, p: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
        let polys = || -> PolyResult<(TowerPoly, TowerPoly)> {
            let fp: RationalFunction = RationalFunction::from_expr(p)?;
            Ok((self.poly(&fp.numerator()?)?, self.poly(&fp.denominator()?)?))
        };
        let (num, den) = match polys() {
            Ok(found) => found,
            Err(e) if sincos_unsupported(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut shift: Basic = Basic::zero();
        let mut parts: Vec<Basic> = Vec::new();
        for (q, sign) in [(num, 1), (den, -1)] {
            let (terms, centre) = Direction::centred(&q);
            shift = add(&[shift, mul(&[int(sign), self.angle(centre)?])?])?;
            let h: Basic = self.balanced(&terms)?;
            parts.push(pw(&stripped(&h, self.x)?, &int(sign))?);
        }
        Ok(Some((shift, tanh_pairs(&mul(&parts)?)?)))
    }

    /// The terms `c*log(p)` centred ([`Direction::log_forms`]), one by one or
    /// (`combine`) the logarithms with commensurable coefficients as one; `None`
    /// if a form fails (`converted_logs`).
    fn converted_logs(&self, logs: &[(Basic, Basic)], combine: bool) -> PolyResult<Option<Vec<Basic>>> {
        let mut groups: Vec<(Basic, Vec<(Rat, Basic)>)> = Vec::new();
        'logs: for (c, p) in logs {
            if combine {
                for group in groups.iter_mut() {
                    if let Some(q) = ratio(c, &group.0)? {
                        group.1.push((q, p.clone()));
                        continue 'logs;
                    }
                }
            }
            groups.push(if could_extract_minus_sign(c) {
                (mul(&[int(-1), c.clone()])?, vec![(-Rat::ONE, p.clone())])
            } else {
                (c.clone(), vec![(Rat::ONE, p.clone())])
            });
        }
        let mut out: Vec<Basic> = Vec::new();
        for (r, items) in groups {
            let mut l: Int = Int::ONE;
            for (q, _) in &items {
                l = integer_lcm(&l, &denom(q));
            }
            let mut powers: Vec<Basic> = Vec::new();
            for (q, p) in &items {
                powers.push(pw(p, &Basic::integer(numer(&(q * Rat::from(l.clone())))))?);
            }
            let Some((shift, h)) = self.log_forms(&mul(&powers)?)? else {
                return Ok(None);
            };
            let (n, d) = as_numer_denom(&h)?;
            let lg: Basic = if n == Basic::one() {
                mul(&[int(-1), log(&d)?])?
            } else {
                log(&h)?
            };
            let k: Basic = mul(&[r, Basic::from_rational(Rat::ONE / Rat::from(l))])?;
            out.push(add(&[
                crate::core::function::expand_mul(&mul(&[k.clone(), shift])?, true)?,
                mul(&[k, lg])?,
            ])?);
        }
        Ok(Some(out))
    }

    /// `e`, an antiderivative, rewritten: the rational part, then the logarithms
    /// with constant coefficients (one by one, or combined) if that shortens the
    /// whole (`top_level`).
    fn top_level(&self, e: &Basic) -> R {
        let th: &Basic = &self.theta;
        let mut rat: Vec<Basic> = Vec::new();
        let mut logs: Vec<(Basic, Basic)> = Vec::new();
        let mut rest: Vec<Basic> = Vec::new();
        // (a constant times a sum with logarithms distributed, so that
        // (log(...) - x)/2 shows its logarithm)
        let mut terms: Vec<Basic> = Vec::new();
        for i in terms_of(e) {
            let (coeff, other) = independent_factors(&i, &[self.x.clone(), th.clone()])?;
            let has_log: bool = other.preorder().iter().any(|n| is_fn(n, &[Function::Log]));
            if other.is_add() && has_log && coeff != Basic::one() {
                for t in terms_of(&other) {
                    terms.push(mul(&[coeff.clone(), t])?);
                }
            } else {
                terms.push(i);
            }
        }
        for i in terms {
            let (coeff, lg) = as_independent(&i, th, false)?;
            if !i.has(th) {
                rest.push(i);
            } else if self.is_rational(&i) {
                rat.push(i);
            } else if is_fn(&lg, &[Function::Log]) && !coeff.has(self.x) && self.is_rational(&lg.args()[0]) {
                logs.push((coeff, lg.args()[0].clone()));
            } else {
                rest.push(self.rw(&i)?);
            }
        }
        if !rat.is_empty() {
            rest.push(self.rational(&add(&rat)?, true)?);
        }
        let mut all: Vec<Basic> = rest.clone();
        for (c, p) in &logs {
            all.push(mul(&[c.clone(), log(&self.exp_form(p)?)?])?);
        }
        let mut best: Basic = self.dropconst(&add(&all)?)?;
        if logs.is_empty() {
            return Ok(best);
        }
        for combine in [false, true] {
            let Some(converted) = self.converted_logs(&logs, combine)? else {
                continue;
            };
            let mut all: Vec<Basic> = rest.clone();
            all.extend(converted);
            let candidate: Basic = self.dropconst(&add(&all)?)?;
            if count_ops(&candidate)? <= count_ops(&best)? {
                best = candidate;
            }
        }
        Ok(best)
    }
}

/// `e` without its factors free of `x` (`factor_terms(e).as_independent(x,
/// as_Add=False)[1]`).
pub(crate) fn dependent_factor(e: &Basic, x: &Basic) -> R {
    let e: Basic = crate::core::exprtools::factor_terms(e, false, false, false, true)?;
    Ok(as_independent(&e, x, false)?.1)
}

/// `h` without its constant factors (and sign) (`_stripped`).
fn stripped(h: &Basic, x: &Basic) -> R {
    let (n, d) = as_numer_denom(h)?;
    let mut n: Basic = dependent_factor(&n, x)?;
    let d: Basic = dependent_factor(&d, x)?;
    if could_extract_minus_sign(&n) {
        n = mul(&[int(-1), n])?;
    }
    mul(&[n, pw(&d, &int(-1))?])
}

/// `_restore_direction`.
fn restore_direction(expr: &Basic, u: &Basic, x: &Basic, antiderivative: bool) -> R {
    let (c0, v0) = as_independent(u, x, true)?;
    let mut matches: Vec<(Basic, Rat, Basic)> = Vec::new();
    for a in atoms(expr, &|n| is_fn(n, &[Function::Exp])) {
        if !a.has(x) {
            continue;
        }
        let (c, v) = as_independent(&a.args()[0], x, true)?;
        let Some(q) = ratio(&v, &v0)? else { continue };
        if q.is_zero() {
            continue;
        }
        let rest: Basic = add(&[c, mul(&[Basic::from_rational(-q.clone()), c0.clone()])?])?;
        matches.push((a, q, rest));
    }
    if matches.is_empty() {
        return Ok(expr.clone());
    }
    let mut n: Int = Int::ONE;
    for (_, q, _) in &matches {
        n = integer_lcm(&n, &denom(q));
    }
    let theta: Basic = crate::core::symbol::Dummy::new("theta", &[]).0;
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (a, q, c) in matches {
        let power: Basic = Basic::integer(numer(&(q * Rat::from(n.clone()))));
        rule.push((a, mul(&[exp(&c)?, pw(&theta, &power)?])?));
    }
    let e: Basic = xrep(expr, &rule)?;
    let d: Direction = Direction::new(theta.clone(), u, n, x)?;
    let found: Basic = if antiderivative { d.top_level(&e)? } else { d.rw(&e)? };
    if found.has(&theta) {
        // a node the rewriting does not enter
        return Ok(expr.clone());
    }
    Ok(found)
}

/// `expr` with its exponentials of the multiples of the arguments `args` of the
/// user's hyperbolic functions written through `cosh`, `sinh` and `tanh`
/// wherever that is shorter (`exp_to_hyperbolic`).
///
/// If `antiderivative` is true, `expr` is an antiderivative with respect to
/// `x`, which may change by a locally constant function: its additive constants
/// are dropped, and its logarithms with constant coefficients of rational
/// functions of the exponential are centred (`log(exp(2*x) + 1) - x` is
/// `log(cosh(x))`). Otherwise the rewriting is an identity.
pub fn exp_to_hyperbolic(expr: &Basic, args: &[Basic], x: &Basic, antiderivative: bool) -> R {
    let mut expr: Basic = expr.clone();
    for u in directions(args, x)? {
        expr = restore_direction(&expr, &u, x, antiderivative)?;
    }
    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x() -> Basic {
        crate::core::symbol::Symbol::new("x", &[]).0
    }

    #[test]
    fn exponential_forms() {
        let form: Basic = hyperbolic_exp_form(&function(Function::Tanh, &x()).unwrap()).unwrap();
        assert_eq!(form.to_string(), "(exp(x) - exp(-x))/(exp(x) + exp(-x))");
    }

    #[test]
    fn back_through_the_hyperbolic_functions() {
        let e2: Basic = exp(&mul(&[int(2), x()]).unwrap()).unwrap();
        let lg: Basic = log(&add(&[e2.clone(), int(1)]).unwrap()).unwrap();
        let e: Basic = add(&[lg, mul(&[int(-1), x()]).unwrap()]).unwrap();
        assert_eq!(
            exp_to_hyperbolic(&e, &[x()], &x(), true).unwrap().to_string(),
            "log(cosh(x))"
        );
        let e: Basic = add(&[
            mul(&[small_rational(1, 2), x()]).unwrap(),
            mul(&[small_rational(1, 4), e2]).unwrap(),
        ])
        .unwrap();
        assert_eq!(exp_to_hyperbolic(&e, &[x()], &x(), true).unwrap(), e);
    }
}
