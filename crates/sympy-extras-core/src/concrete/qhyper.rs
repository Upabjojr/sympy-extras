//! q-hypergeometric summation, ported from `sympy_extras.concrete.qhyper`:
//! the q-Pochhammer symbol `(a; q)_k = prod_{i=0}^{k-1} (1 - a q**i)` (the
//! node `Function::QPochhammer`, evaluated by [`qpochhammer`]), the
//! q-binomial coefficients, and the q-analogues of Gosper's and
//! Zeilberger's algorithms.

#![allow(clippy::mutable_key_type)]

use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex_real, numeric_value, parts, real_int, Complex, Real};
use crate::error::PolyResult;
use crate::numbers::Int;

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}

/// `isinstance(k, Integer)`: its value.
pub(crate) fn integer_class(k: &Basic) -> Option<i64> {
    if !matches!(
        k.head(),
        Head::Rational {
            integer_class: true,
            ..
        }
    ) {
        return None;
    }
    k.to_string().parse::<i64>().ok()
}

/// The node `QPochhammer(a, q, k)`, unevaluated.
pub fn qpochhammer_node(a: &Basic, q: &Basic, k: &Basic) -> Basic {
    Basic::new(
        Head::Function(Function::QPochhammer),
        vec![a.clone(), q.clone(), k.clone()],
    )
}

/// `QPochhammer.eval`: the product for an integer `k` (its reciprocal
/// form for a negative one), `1` for `a = 0`, the node otherwise.
pub fn qpochhammer_eval(a: &Basic, q: &Basic, k: &Basic) -> R {
    let factor = |i: i64| -> R { sub(&Basic::one(), &mul(&[a.clone(), pow(q, &int(i))?])?) };
    if let Some(m) = integer_class(k) {
        if m >= 0 {
            return mul(&(0..m).map(factor).collect::<PolyResult<Vec<Basic>>>()?);
        }
    }
    if *a == Basic::zero() {
        return Ok(Basic::one());
    }
    if let Some(m) = integer_class(k) {
        // (a; q)_{-m} = 1/prod_{i=1}^{m} (1 - a q**(-i))
        let product: Basic = mul(&(1..=-m).map(|i| factor(-i)).collect::<PolyResult<Vec<Basic>>>()?)?;
        return div(&Basic::one(), &product);
    }
    Ok(qpochhammer_node(a, q, k))
}

/// `(a; q)_k`, evaluated (`qpochhammer`).
pub fn qpochhammer(a: &Basic, q: &Basic, k: &Basic) -> R {
    qpochhammer_eval(a, q, k)
}

/// `|z|` of a complex float.
pub(crate) fn modulus(z: &Complex) -> Real {
    let (re, im) = parts(z);
    if im.repr().significand().is_zero() {
        return if re < Real::ZERO { -re } else { re };
    }
    (&re * &re + &im * &im).sqrt()
}

/// The infinite product `(a; q)_oo` for `|q| < 1` at `wp` bits, `None`
/// beyond mpmath's `50*prec` factors (its `NoConvergence`; `mpmath.qp`).
fn infinite_product(a: &Complex, q: &Complex, wp: usize) -> Option<Complex> {
    let one: Complex = complex_real(real_int(&Int::ONE, wp), wp);
    // the factors 1 - a q**i are 1 to the working precision below this
    let negligible: Real = real_int(&Int::ONE, wp) / real_int(&(Int::ONE << (wp + 5)), wp);
    let mut result: Complex = one.clone();
    let mut term: Complex = a.clone();
    for _ in 0..50 * wp {
        if modulus(&term) < negligible {
            return Some(result);
        }
        result = &result * &(&one - &term);
        term = &term * q;
    }
    None
}

/// The value of the symbol `(a; q)_k` at `prec` bits: the product for an
/// integer `k`, `(a; q)_oo` for `k = oo` and `(a; q)_oo/(a q**k; q)_oo` for
/// another `k` when `|q| < 1`; `None` for `|q| >= 1` and at a pole
/// (`QPochhammer._numeric_node`).
pub(crate) fn numeric_node(e: &Basic, prec: usize) -> Option<Complex> {
    let wp: usize = prec + 20;
    let (a_, q_, k_) = arguments(e);
    let (a, q) = (numeric_value(&a_, wp)?, numeric_value(&q_, wp)?);
    let one: Complex = complex_real(real_int(&Int::ONE, wp), wp);
    let inside: bool = modulus(&q) < real_int(&Int::ONE, wp);
    if matches!(k_.head(), Head::Infinity) {
        return if inside { infinite_product(&a, &q, wp) } else { None };
    }
    let k: Complex = numeric_value(&k_, wp)?;
    let (re, im) = parts(&k);
    let bound: Real = real_int(&Int::from(10_000), wp);
    if im.repr().significand().is_zero() && re.floor() == re && modulus(&k) < bound {
        let m: i64 = i64::try_from(re.to_int().value()).ok()?;
        let mut product: Complex = one.clone();
        if m >= 0 {
            let mut term: Complex = a;
            for _ in 0..m {
                product = &product * &(&one - &term);
                term = &term * &q;
            }
            return Some(product);
        }
        if q.is_zero() {
            return None;
        }
        let mut term: Complex = a;
        for _ in 0..-m {
            term = &term / &q;
            product = &product * &(&one - &term);
        }
        return if product.is_zero() { None } else { Some(&one / &product) };
    }
    if !inside {
        return None;
    }
    let shifted: Complex = if q.is_zero() {
        // 0**k
        if re <= Real::ZERO {
            return None;
        }
        q.clone()
    } else {
        &a * &crate::core::evalf::power(&q, &k_, &k, wp)?
    };
    let denominator: Complex = infinite_product(&shifted, &q, wp)?;
    if denominator.is_zero() {
        return None;
    }
    Some(&infinite_product(&a, &q, wp)? / &denominator)
}

/// The q-binomial coefficient `(q; q)_n / ((q; q)_k (q; q)_{n-k})`,
/// cancelled (`qbinomial`).
pub fn qbinomial(n: &Basic, k: &Basic, q: &Basic) -> R {
    let numerator: Basic = qpochhammer(q, q, n)?;
    let denominator: Basic = mul(&[qpochhammer(q, q, k)?, qpochhammer(q, q, &sub(n, k)?)?])?;
    crate::polys::polytools::cancel(&div(&numerator, &denominator)?, &[])
}

// -- the q-Gosper and q-Zeilberger algorithms

use std::cell::RefCell;
use std::collections::HashMap;

use crate::concrete::gosper::{irreducible_factors, UPoly};
use crate::concrete::karr::SumPoint;
use crate::core::symbol::Dummy;
use crate::error::PolyError;
use crate::polys::polytools::Poly;
use crate::simplify::powsimp::{count_ops, powsimp, powsimp_default, Combine};

fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
pub(crate) fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn factor(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
pub(crate) fn dummy(name: &str) -> Basic {
    Dummy::new(name, &[]).0
}
pub(crate) fn is_qpochhammer(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(Function::QPochhammer))
}
pub(crate) fn has_nan_or_zoo(e: &Basic) -> bool {
    e.has(&Basic::nan()) || e.has(&Basic::zoo())
}

/// `e` with the keys of `rule` replaced, the rebuilt nodes evaluated
/// (`_evaluated`).
pub(crate) fn evaluated(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

/// The q-Pochhammer symbols of `e`, by their sort key (`_symbols`).
pub(crate) fn symbols(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = e.atoms(Some(&is_qpochhammer));
    found.sort_by_key(crate::core::sorting::sort_key);
    found.dedup();
    found
}

/// `(a; q)_{m+c}` through `(a; q)_m` (`_step`).
fn step(symbol: &Basic, a: &Basic, q: &Basic, m: &Basic, c: i64) -> R {
    let factor = |e: &Basic| -> R { sub(&Basic::one(), &mul(&[a.clone(), pow(q, e)?])?) };
    if c >= 0 {
        let mut factors: Vec<Basic> = vec![symbol.clone()];
        for i in 0..c {
            factors.push(factor(&add(&[m.clone(), int(i)])?)?);
        }
        return mul(&factors);
    }
    let mut factors: Vec<Basic> = Vec::new();
    for i in 1..=-c {
        factors.push(factor(&sub(m, &int(i))?)?);
    }
    div(symbol, &mul(&factors)?)
}

pub(crate) fn arguments(symbol: &Basic) -> (Basic, Basic, Basic) {
    let a: &[Basic] = symbol.args();
    (a[0].clone(), a[1].clone(), a[2].clone())
}

/// `j` with `e == q**j`, `j` a nonnegative integer, or `None`
/// (`_monomial_exponent`).
fn monomial_exponent(e: &Basic, q: &Basic) -> Option<i64> {
    if *e == Basic::one() {
        return Some(0);
    }
    if e == q {
        return Some(1);
    }
    if e.is_pow() && e.args()[0] == *q {
        return integer_class(&e.args()[1]).filter(|n| *n > 0);
    }
    None
}

/// `j` with `e == q**j` for an integer `j`, the powers of `q` combined
/// first (`q**(-n - 1)/q**(-n)` is `q**(-1)`), or `None`. `q` is a symbol or
/// an integer power of one (`_q_exponent`).
pub(crate) fn q_exponent(e: &Basic, q: &Basic) -> PolyResult<Option<i64>> {
    let (mut base, mut scale): (Basic, i64) = (q.clone(), 1);
    if q.is_pow() && q.args()[0].is_symbol() {
        if let Some(p) = integer_class(&q.args()[1]) {
            (base, scale) = (q.args()[0].clone(), p);
        }
    }
    if !base.is_symbol() {
        return Ok(None);
    }
    let combined: Basic = cancel(&powsimp_default(e)?)?;
    if combined == Basic::one() {
        return Ok(Some(0));
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&combined)?;
    let (Some(power), Some(lower)) = (
        monomial_exponent(&numerator, &base),
        monomial_exponent(&denominator, &base),
    ) else {
        return Ok(None);
    };
    if (power - lower) % scale != 0 {
        return Ok(None);
    }
    Ok(Some((power - lower) / scale))
}

/// `(a q**j; q)_{m + s}` through the symbol `base = (a; q)_m`:
/// `(a q**j; q)_{m+s} = (a; q)_{m+s+j}/(a; q)_j` (`_shifted_symbol`).
pub(crate) fn shifted_symbol(base: &Basic, j: i64, s: i64) -> R {
    let (a, q, m) = arguments(base);
    div(&step(base, &a, &q, &m, s + j)?, &qpochhammer(&a, &q, &int(j))?)
}

/// `e` with `k` replaced by `k + 1`, the q-Pochhammer symbols with
/// arguments linear in `k` rewritten through `(a; q)_{m+1} = (a; q)_m (1 -
/// a q**m)` (with `m` at the original `k`), and those whose first argument
/// is multiplied by an integer power `q**j` through `(a q**j; q)_m = (a;
/// q)_{m+j}/(a; q)_j`; `None` for an argument which is neither (Python's
/// `ValueError`, `_shift_qpochhammer`).
fn shift_qpochhammer(e: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
    let k1: Basic = add(&[k.clone(), Basic::one()])?;
    let mut opaque: Vec<(Basic, Basic)> = Vec::new();
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    for symbol in symbols(e) {
        let (a, q, m) = arguments(&symbol);
        let Some(c) = integer_class(&sub(&subs(&m, k, &k1)?, &m)?) else {
            return Ok(None);
        };
        let mut j: i64 = 0;
        if a.has(k) {
            match q_exponent(&div(&subs(&a, k, &k1)?, &a)?, &q)? {
                Some(found) => j = found,
                None => return Ok(None),
            }
        }
        let d: Basic = dummy("P");
        opaque.push((symbol.clone(), d.clone()));
        back.push((d, shifted_symbol(&symbol, j, c)?));
    }
    let shifted: Basic = subs(&evaluated(e, &opaque)?, k, &k1)?;
    Ok(Some(evaluated(&shifted, &back)?))
}

/// The symbols of the powers met by [`Powers`], in the order met.
#[derive(Debug, Default)]
struct PowerSymbols {
    /// `(s, V)`: `V` for `q**s`.
    own: Vec<(Basic, Basic)>,
    /// `((B, s), V)`: `V` for `B**s`, another base `B`.
    others: Vec<((Basic, Basic), Basic)>,
    /// `((B, s), T)`: `T` for `B**(s*(s - 1)/2)`.
    triangular: Vec<((Basic, Basic), Basic)>,
}

/// The powers `q**(c_1 v_1 + ... + c_r v_r + d)` of `q` (integer `c_i`, a
/// number `d`) written `V_1**c_1 ... V_r**c_r q**d`, with a symbol `V_i`
/// for `q**v_i`: the given ones for the variables (`Q` for `q**k`, `N` for
/// `q**n`), new ones for the other symbols met (the parameters), so that the
/// powers of `q` become polynomial generators which cancel (`q**(-n -
/// 1)/q**(-n)` was not cancelled, and `q**n*q**(n - 1)` was not `q**(2*n -
/// 1)`: the q-Zeilberger algorithm found no recurrence for the sum of
/// `qbinomial(n, k, q)**2*q**(k**2)`).
///
/// With `normal` (for a normal form, not for the ratios, where a symbol for
/// `q**(k*(k - 1)/2)` or `x**k` would hide the index) the powers of every
/// base are written so, and a square `s**2` in an exponent with a symbol
/// `T` for `B**(s*(s - 1)/2)`: `q**(n*(n + 1)/2)` is `T*V`, `x**(n + 1)` is
/// `x*V` (the core keeps `x*x**n` as `x**(n + 1)`) (`_Powers`).
#[derive(Debug)]
pub(crate) struct Powers {
    pub(crate) q: Basic,
    /// The variables (integers: the index of the sum, the variable of the
    /// recurrence).
    pub(crate) variables: Vec<Basic>,
    normal: bool,
    symbols: RefCell<PowerSymbols>,
}

impl Powers {
    pub(crate) fn new(q: &Basic, variables: &[(Basic, Basic)], normal: bool) -> Powers {
        Powers {
            q: q.clone(),
            variables: variables.iter().map(|(v, _)| v.clone()).collect(),
            normal,
            symbols: RefCell::new(PowerSymbols {
                own: variables.to_vec(),
                ..PowerSymbols::default()
            }),
        }
    }

    /// The pairs `(s, V)`, `V` the symbol of `q**s` (`symbols`).
    pub(crate) fn own_symbols(&self) -> Vec<(Basic, Basic)> {
        self.symbols.borrow().own.clone()
    }

    /// `e` with the powers of the same base combined and the powers of `q`
    /// written with the symbols (`rational`).
    pub(crate) fn rational(&self, e: &Basic) -> R {
        let is_power = |p: &Basic| -> bool {
            if !p.is_pow() {
                return false;
            }
            let free = p.args()[1].free_symbols();
            if free.is_empty() {
                return false;
            }
            p.args()[0] == self.q || (self.normal && p.args()[0].free_symbols().is_disjoint(&free))
        };
        // the powers with their whole exponents (q**(n*(n + 1)/2) split into
        // q**(n**2/2)*q**(n/2) has no integer exponents); no product
        // multiplied out (which made the cancellation slow); the bases not
        // joined (c**n/b**n as (c/b)**n would be a third power)
        let combined: Basic = powsimp(e, false, Combine::Exp, false, &count_ops)?;
        crate::core::function::replace_where(&combined, &is_power, &|p: &Basic| self.split(p))
    }

    /// The symbol of `base**s`, or of `base**(s*(s - 1)/2)` (`_symbol`).
    fn symbol(&self, base: &Basic, s: &Basic, triangular: bool) -> Basic {
        let name: String = crate::core::symbol::Symbol(s.clone()).name().to_string();
        let mut tables = self.symbols.borrow_mut();
        if *base == self.q && !triangular {
            if let Some((_, v)) = tables.own.iter().find(|(t, _)| t == s) {
                return v.clone();
            }
            let v: Basic = dummy(&format!("q_{}", name));
            tables.own.push((s.clone(), v.clone()));
            return v;
        }
        let prefix: &str = if triangular { "T_" } else { "V_" };
        let table: &mut Vec<((Basic, Basic), Basic)> = if triangular {
            &mut tables.triangular
        } else {
            &mut tables.others
        };
        if let Some((_, v)) = table.iter().find(|((b, t), _)| b == base && t == s) {
            return v.clone();
        }
        let v: Basic = dummy(&format!("{}{}", prefix, name));
        table.push(((base.clone(), s.clone()), v.clone()));
        v
    }

    /// The power `e` written with the symbols, `e` itself for an exponent of
    /// another form (`_split`).
    fn split(&self, e: &Basic) -> R {
        if !e.is_pow() {
            return Ok(e.clone());
        }
        let base: &Basic = &e.args()[0];
        let exponent: Basic = expand(&e.args()[1])?;
        let mut symbols: Vec<Basic> = exponent.free_symbols().into_iter().collect();
        symbols.sort_by_key(crate::core::sorting::sort_key);
        if !symbols.iter().all(Basic::is_symbol) {
            return Ok(e.clone());
        }
        let poly: Poly = match Poly::new(&exponent, &symbols) {
            Ok(poly) => poly,
            Err(error) if is_polynomial_error(&error) => return Ok(e.clone()),
            Err(error) => return Err(error),
        };
        let mut linear: Vec<Basic> = vec![Basic::zero(); symbols.len()];
        let mut quadratic: Vec<Basic> = vec![Basic::zero(); symbols.len()];
        let mut constant: Basic = Basic::zero();
        for (monomial, coefficient) in poly.terms()? {
            let powers: Vec<(usize, u32)> = monomial.iter().copied().enumerate().filter(|(_, d)| *d > 0).collect();
            match powers.as_slice() {
                [] => constant = coefficient,
                [(i, 1)] => linear[*i] = coefficient,
                [(i, 2)] if self.normal => quadratic[*i] = coefficient,
                _ => return Ok(e.clone()),
            }
        }
        let mut factors: Vec<Basic> = Vec::new();
        for (i, s) in symbols.iter().enumerate() {
            // c2 s**2 + c1 s = 2 c2 s(s - 1)/2 + (c1 + c2) s
            let square: Option<i64> = integer_class(&mul(&[int(2), quadratic[i].clone()])?);
            let line: Option<i64> = integer_class(&add(&[linear[i].clone(), quadratic[i].clone()])?);
            let (Some(square), Some(line)) = (square, line) else {
                return Ok(e.clone());
            };
            if square != 0 {
                factors.push(pow(&self.symbol(base, s, true), &int(square))?);
            }
            if line != 0 {
                factors.push(pow(&self.symbol(base, s, false), &int(line))?);
            }
        }
        factors.push(pow(base, &constant)?);
        mul(&factors)
    }

    /// `e` with the symbols but `keep` written as the powers of `q` again
    /// (`back`).
    pub(crate) fn back(&self, e: &Basic, keep: &[Basic]) -> R {
        let mut rule: Vec<(Basic, Basic)> = Vec::new();
        {
            let tables = self.symbols.borrow();
            for (s, v) in &tables.own {
                if !keep.contains(v) {
                    rule.push((v.clone(), pow(&self.q, s)?));
                }
            }
            for ((base, s), v) in &tables.others {
                rule.push((v.clone(), pow(base, s)?));
            }
            for ((base, s), t) in &tables.triangular {
                let triangle: Basic = div(&mul(&[s.clone(), sub(s, &Basic::one())?])?, &int(2))?;
                rule.push((t.clone(), pow(base, &triangle)?));
            }
        }
        evaluated(e, &rule)
    }
}

/// Whether the error is one of `polys.polyerrors` (`BasePolynomialError`).
pub(crate) fn is_polynomial_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_))
}

/// Whether `e` is an integer at the integer values of the `variables`: a
/// polynomial in them with integer coefficients, or an integer by its
/// assumptions (`_integer_valued`).
fn integer_valued(e: &Basic, variables: &[Basic]) -> PolyResult<bool> {
    if crate::core::expr::is_true(e, crate::core::assumptions::Predicate::integer) {
        return Ok(true);
    }
    match Poly::new(e, variables) {
        Ok(poly) => Ok(poly.coeffs()?.iter().all(crate::core::expr::is_integer_class)),
        Err(error) if is_polynomial_error(&error) => Ok(false),
        Err(error) => Err(error),
    }
}

/// `e` with each power `B**E` whose exponent depends on the `variables` and
/// is an integer at their integer values written as the product of the
/// powers of the factors of `B`, a power `c**d` among them as `c**(d*E)`
/// (both hold for an integer `E`): `(c*q**n/b)**k` as
/// `c**k*q**(n*k)*b**(-k)`, whose quotients by the same power at `k + 1`
/// combine (the sum of `(c*q**n/b)**k` times q-Pochhammer symbols was not
/// q-hypergeometric, `(c*q**n/b)**(k + 1)` and `(b/(c*q**n))**k` having
/// different bases) (`_expanded_powers`).
pub(crate) fn expanded_powers(e: &Basic, variables: &[Basic]) -> R {
    let is_power = |p: &Basic| -> bool {
        p.is_pow() && (p.args()[0].is_mul() || p.args()[0].is_pow()) && variables.iter().any(|v| p.args()[1].has(v))
    };
    let split = |p: &Basic| -> R {
        let (base, exponent) = (&p.args()[0], &p.args()[1]);
        if !integer_valued(exponent, variables)? {
            return Ok(p.clone());
        }
        let mut factors: Vec<Basic> = Vec::new();
        for f in crate::core::expr::factors_of(base) {
            if f.is_pow() {
                factors.push(pow(&f.args()[0], &mul(&[f.args()[1].clone(), exponent.clone()])?)?);
            } else {
                factors.push(pow(&f, exponent)?);
            }
        }
        mul(&factors)
    };
    crate::core::function::replace_where(e, &is_power, &split)
}

pub(crate) fn rational_in(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(e, std::slice::from_ref(x), crate::core::expr::PolynomialKind::Rational)
        == Some(true)
}

/// `t(k+1)/t(k)` as a rational function of the symbol of `q**k` in `powers`,
/// or `None` (`_k_ratio`).
pub(crate) fn k_ratio(t: &Basic, k: &Basic, powers: &Powers) -> PolyResult<Option<Basic>> {
    let t: Basic = expanded_powers(t, &powers.variables)?;
    let Some(shifted) = shift_qpochhammer(&t, k)? else {
        return Ok(None);
    };
    let opaque: Vec<(Basic, Basic)> = symbols(&t).into_iter().map(|s| (s, dummy("P"))).collect();
    let quotient: Basic = evaluated(&div(&shifted, &t)?, &opaque)?;
    rational_ratio(&quotient, k, powers, &opaque)
}

/// `e` as a rational function of the symbol `Q` of `q**k`, or `None` when it
/// is not one (`k` or the symbols `opaque` stands for left)
/// (`_rational_in`).
fn rational_ratio(e: &Basic, k: &Basic, powers: &Powers, opaque: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let big_q: Basic = powers
        .own_symbols()
        .into_iter()
        .find(|(s, _)| s == k)
        .map(|(_, v)| v)
        .expect("the index is a variable of the powers");
    let rational: Basic = cancel(&powers.rational(e)?)?;
    if opaque.iter().any(|(_, d)| rational.has(d)) {
        return Ok(None);
    }
    if rational.has(k) || !rational_in(&rational, &big_q) {
        return Ok(None);
    }
    Ok(Some(rational))
}

/// `t(k+1)/t(k)` as a rational function of `Q = q**k` with the symbol `Q`,
/// `None` when the term is not q-hypergeometric (`q_ratio`).
pub fn q_ratio(term: &Basic, k: &Basic, q: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let big_q: Basic = dummy("Q");
    let powers = Powers::new(q, &[(k.clone(), big_q.clone())], false);
    let Some(rational) = k_ratio(term, k, &powers)? else {
        return Ok(None);
    };
    Ok(Some((powers.back(&rational, std::slice::from_ref(&big_q))?, big_q)))
}

/// `e` as a factored rational function of `q**k` (the powers `q**(c k + d)`
/// combined and split into `(q**k)**c q**d` first) (`normal_in`).
pub fn normal_in(e: &Basic, k: &Basic, q: &Basic) -> R {
    let powers = Powers::new(q, &[(k.clone(), dummy("Q"))], false);
    let rational: Basic = cancel(&powers.rational(e)?)?;
    powers.back(&factor(&rational)?, &[])
}

/// `n` with `e == q**n` for an integer `n` in `[-bound, bound]`, or `None`
/// (`_q_power`).
fn q_power(e: &Basic, q: &Basic, bound: i64) -> PolyResult<Option<i64>> {
    Ok(q_exponent(e, q)?.filter(|n| n.abs() <= bound))
}

/// `p(s Q)` (`_scaled`).
fn scaled(p: &UPoly, s: &Basic) -> PolyResult<UPoly> {
    let coeffs: Vec<Basic> =
        p.c.iter()
            .enumerate()
            .map(|(i, c)| mul(&[c.clone(), pow(s, &int(i as i64))?]))
            .collect::<PolyResult<_>>()?;
    UPoly::new(&coeffs)
}

/// The monic gcd of two polynomials in `Q` over the rational functions of
/// the parameters: the gcd of their numerators as polynomials in all the
/// symbols, Euclid's algorithm where that fails (`_gcd`).
fn upoly_gcd(f: &UPoly, g: &UPoly, big_q: &Basic) -> PolyResult<UPoly> {
    let attempt = || -> PolyResult<UPoly> {
        let numerator = |p: &UPoly| -> R { Ok(crate::core::expr::as_numer_denom(&cancel(&p.as_expr(big_q)?)?)?.0) };
        let common: Basic = crate::polys::polytools::gcd_expr(&numerator(f)?, &numerator(g)?, &[])?;
        UPoly::of(&common, big_q)?.monic()
    };
    match attempt() {
        Ok(p) => Ok(p),
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::NotImplemented(_)) => f.gcd(g),
        // BasePolynomialError
        Err(PolyError::Polys(..)) => f.gcd(g),
        Err(e) => Err(e),
    }
}

/// The `j` in `[0, bound]` at which `a(Q)` and `b(q**j Q)` have a common
/// factor: those at which `r(q**j Q)` is a multiple of `p(Q)` for irreducible
/// factors `p` of `a` and `r` of `b` of one degree `d` (`q**((d - i)*j)` from
/// the coefficients of `Q**i` and `Q**d`); `None` when they cannot be
/// factored. The gcds of `a` and `b(q**j Q)` for every `j` took half the time
/// of the q-Pfaff-Saalschütz sum (known bugs, batch 30) (`_q_shifts`).
pub fn q_shifts(a: &UPoly, b: &UPoly, q: &Basic, big_q: &Basic, bound: i64) -> PolyResult<Option<Vec<i64>>> {
    let factors = || -> PolyResult<(Vec<UPoly>, Vec<UPoly>)> {
        Ok((irreducible_factors(a, big_q)?, irreducible_factors(b, big_q)?))
    };
    let (of_a, of_b) = match factors() {
        Ok(found) => found,
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            return Err(PolyError::NotImplemented(m))
        }
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::NotImplemented(_) | PolyError::ZeroDivision(_)) => {
            return Ok(None)
        }
        Err(e) if is_polynomial_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut found: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
    for p in &of_a {
        let d: i64 = p.degree();
        for r in &of_b {
            if r.degree() != d || d < 1 {
                continue;
            }
            let Some(i) = (0..d).find(|t| p.nth(*t) != Basic::zero()) else {
                // (p is Q**d: so is r, at every j; the first j takes it out)
                if (0..d).all(|t| r.nth(t) == Basic::zero()) {
                    found.insert(0);
                }
                continue;
            };
            let quotient: Basic = cancel(&div(&mul(&[r.nth(i), p.nth(d)])?, &mul(&[r.nth(d), p.nth(i)])?)?)?;
            let Some(power) = q_exponent(&quotient, q)?.filter(|power| power % (d - i) == 0) else {
                continue;
            };
            let j: i64 = power / (d - i);
            if !(0..=bound).contains(&j) {
                continue;
            }
            let mut multiple: bool = true;
            for t in 0..=d {
                let shifted: Basic = mul(&[p.nth(t), r.nth(d), pow(q, &int((d - t) * j))?])?;
                if cancel(&sub(&mul(&[r.nth(t), p.nth(d)])?, &shifted)?)? != Basic::zero() {
                    multiple = false;
                    break;
                }
            }
            if multiple {
                found.insert(j);
            }
        }
    }
    Ok(Some(found.into_iter().collect()))
}

/// `a, b, c` with `num/den == (a/b) c(qQ)/c(Q)` and `gcd(a(Q), b(q**j Q))
/// = 1` for `0 <= j <= bound`: the gcds are taken at the `j` of [`q_shifts`]
/// (every `j` when the polynomials cannot be factored) (`_normal_form`).
fn normal_form(num: &UPoly, den: &UPoly, q: &Basic, big_q: &Basic, bound: i64) -> PolyResult<(UPoly, UPoly, UPoly)> {
    let (mut a, mut b, mut c) = (num.clone(), den.clone(), UPoly::new(&[Basic::one()])?);
    let shifts: Vec<i64> = match q_shifts(&a, &b, q, big_q, bound)? {
        Some(found) => found,
        None => (0..=bound).collect(),
    };
    for j in shifts {
        loop {
            crate::timeout::check()?;
            let g: UPoly = upoly_gcd(&a, &scaled(&b, &pow(q, &int(j))?)?, big_q)?;
            if g.degree() == 0 {
                break;
            }
            a = a.quo(&g)?;
            b = b.quo(&scaled(&g, &pow(q, &int(-j))?)?)?;
            for i in 1..=j {
                c = c.times(&scaled(&g, &pow(q, &int(-i))?)?)?;
            }
        }
    }
    Ok((a, b, c))
}

fn valuation(p: &UPoly) -> i64 {
    p.c.iter()
        .position(|c| *c != Basic::zero())
        .expect("a nonzero polynomial") as i64
}

fn trailing(p: &UPoly) -> Basic {
    p.c[valuation(p) as usize].clone()
}

/// The lowest and highest powers of `Q` in a Laurent polynomial solution
/// `f` of `a(Q) f(qQ) - b(Q/q) f(Q) = c(Q)` (`_degree_bounds`).
fn degree_bounds(
    a: &UPoly,
    b_shift: &UPoly,
    degree_c: i64,
    valuation_c: i64,
    q: &Basic,
) -> PolyResult<Option<(i64, i64)>> {
    let (da, db) = (a.degree(), b_shift.degree());
    let mut highs: Vec<i64> = vec![degree_c - da.max(db)];
    if da == db {
        if let Some(power) = q_power(&div(&b_shift.lc(), &a.lc())?, q, 30)? {
            highs.push(power);
        }
    }
    let (va, vb) = (valuation(a), valuation(b_shift));
    let mut lows: Vec<i64> = vec![valuation_c - va.min(vb)];
    if va == vb {
        if let Some(power) = q_power(&div(&trailing(b_shift), &trailing(a))?, q, 30)? {
            lows.push(power);
        }
    }
    let (high, low) = (*highs.iter().max().expect("one"), *lows.iter().min().expect("one"));
    if high < low {
        return Ok(None);
    }
    Ok(Some((low, high)))
}

/// The output of the q-Zeilberger algorithm: the coefficients `a_j(q**n)`
/// of the recurrence and the certificate `R` with `sum_j a_j t(n+j, k) =
/// G(k+1) - G(k)`, `G = R t(n, k)` (`QTelescoper`).
#[derive(Clone, Debug)]
pub struct QTelescoper {
    pub term: Basic,
    pub n: Basic,
    pub k: Basic,
    pub q: Basic,
    pub coefficients: Vec<Basic>,
    pub certificate: Basic,
}

impl QTelescoper {
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// The recurrence `sum_j a_j S(n + j)` in the function `name`.
    pub fn recurrence(&self, name: &str) -> R {
        let f = std::sync::Arc::new(crate::core::basic::UndefinedFunction::new(name, None, &[]));
        let mut terms: Vec<Basic> = Vec::new();
        for (j, a) in self.coefficients.iter().enumerate() {
            let at: Basic = f.apply(vec![add(&[self.n.clone(), int(j as i64)])?])?;
            terms.push(mul(&[a.clone(), at])?);
        }
        add(&terms)
    }
}

/// Solve the parametrised q-Gosper equation for the term whose ratio is
/// `ratio * P(qQ)/P(Q)`: the rational certificate `b(Q/q) f(Q)/(c(Q)
/// P(Q))` and the values of the unknowns (`_solve_qgosper`).
fn solve_qgosper(
    ratio: &Basic,
    big_q: &Basic,
    q: &Basic,
    p: &Basic,
    unknowns: &[Basic],
) -> PolyResult<Option<(Basic, Vec<(Basic, Basic)>)>> {
    let (num, den) = crate::core::expr::as_numer_denom(&cancel(ratio)?)?;
    let polys = || -> PolyResult<(UPoly, UPoly, UPoly)> {
        Ok((UPoly::of(&num, big_q)?, UPoly::of(&den, big_q)?, UPoly::of(p, big_q)?))
    };
    let (num_poly, den_poly, p_poly) = match polys() {
        Ok(v) => v,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let (a, b, c) = normal_form(&num_poly, &den_poly, q, big_q, 20)?;
    let b_shift: UPoly = scaled(&b, &div(&Basic::one(), q)?)?;
    let big_c: UPoly = c.times(&p_poly)?;
    let Some((low, high)) = degree_bounds(&a, &b_shift, big_c.degree(), valuation(&big_c), q)? else {
        return Ok(None);
    };
    let f_coefficients: Vec<Basic> = (low..=high).map(|i| dummy(&format!("f{}", i))).collect();
    let f: Basic = add(&(low..=high)
        .zip(&f_coefficients)
        .map(|(i, u)| mul(&[u.clone(), pow(big_q, &int(i))?]))
        .collect::<PolyResult<Vec<Basic>>>()?)?;
    let q_big_q: Basic = mul(&[q.clone(), big_q.clone()])?;
    let equation: Basic = expand(&sub(
        &sub(
            &mul(&[a.as_expr(big_q)?, subs(&f, big_q, &q_big_q)?])?,
            &mul(&[b_shift.as_expr(big_q)?, f.clone()])?,
        )?,
        &big_c.as_expr(big_q)?,
    )?)?;
    // clear the negative powers
    let equation: Basic = expand(&mul(&[equation, pow(big_q, &int(0i64.max(-low)))?])?)?;
    let rows: Vec<Basic> = match UPoly::of(&equation, big_q) {
        Ok(p) => p.c,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if !unknowns.is_empty() {
        let mut variables: Vec<Basic> = f_coefficients.clone();
        variables.extend(unknowns.iter().cloned());
        let matrix: Vec<Vec<Basic>> = rows
            .iter()
            .map(|row| {
                variables
                    .iter()
                    .map(|u| cancel(&crate::core::function::derivative(row, u)?))
                    .collect::<PolyResult<Vec<Basic>>>()
            })
            .collect::<PolyResult<_>>()?;
        for vector in crate::concrete::zeilberger::nullspace(&matrix, variables.len())? {
            let values: Vec<Basic> = vector.iter().map(cancel).collect::<PolyResult<_>>()?;
            let nf: usize = f_coefficients.len();
            if values[nf..].iter().all(|v| *v == Basic::zero()) {
                continue;
            }
            let f_rule: Vec<(Basic, Basic)> = f_coefficients
                .iter()
                .cloned()
                .zip(values[..nf].iter().cloned())
                .collect();
            let f_value: Basic = evaluated(&f, &f_rule)?;
            let assignment: Vec<(Basic, Basic)> = unknowns.iter().cloned().zip(values[nf..].iter().cloned()).collect();
            let p_value: Basic = evaluated(p, &assignment)?;
            let certificate: Basic = cancel(&div(
                &mul(&[b_shift.as_expr(big_q)?, f_value])?,
                &mul(&[c.as_expr(big_q)?, p_value])?,
            )?)?;
            return Ok(Some((certificate, assignment)));
        }
        return Ok(None);
    }
    // the inhomogeneous system for the coefficients of f alone
    let equations: Vec<Basic> = rows.into_iter().filter(|r| *r != Basic::zero()).collect();
    if equations.is_empty() {
        return Ok(None);
    }
    let Some(solution) = crate::concrete::gosper::solve_linear(&equations, &f_coefficients)? else {
        return Ok(None);
    };
    // the free coefficients (a solution of the homogeneous equation) are 0,
    // in the values of the others too
    let free: Vec<(Basic, Basic)> = f_coefficients
        .iter()
        .filter(|u| !solution.iter().any(|(s, _)| s == *u))
        .map(|u| (u.clone(), Basic::zero()))
        .collect();
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for u in &f_coefficients {
        let v: Basic = solution
            .iter()
            .find(|(s, _)| s == u)
            .map_or_else(Basic::zero, |(_, v)| v.clone());
        values.push((u.clone(), evaluated(&v, &free)?));
    }
    let f_value: Basic = evaluated(&f, &values)?;
    let certificate: Basic = cancel(&div(
        &mul(&[b_shift.as_expr(big_q)?, f_value])?,
        &mul(&[c.as_expr(big_q)?, p.clone()])?,
    )?)?;
    Ok(Some((certificate, Vec::new())))
}

fn not_q_hypergeometric(t: &Basic, k: &Basic) -> PolyError {
    PolyError::Value(format!("{} is not q-hypergeometric in {}", t, k))
}

fn in_point(point: &SumPoint, q: &Basic) -> bool {
    point.iter().any(|(s, _)| s == q)
}

/// `z(k)` with `z(k+1) - z(k) = term`, a q-hypergeometric term, or `None`
/// when there is none; with `special_values` the isolated values of the
/// parameters where `z` is undefined get cases of their own
/// (`qgosper_term`).
pub fn qgosper_term(term: &Basic, k: &Basic, q: &Basic, special_values: bool) -> PolyResult<Option<Basic>> {
    let big_q: Basic = dummy("Q");
    let powers = Powers::new(q, &[(k.clone(), big_q.clone())], false);
    let Some(ratio) = k_ratio(term, k, &powers)? else {
        return Err(not_q_hypergeometric(term, k));
    };
    let Some((certificate, _)) = solve_qgosper(&ratio, &big_q, q, &Basic::one(), &[])? else {
        return Ok(None);
    };
    let mut z: Basic = mul(&[powers.back(&certificate, &[])?, term.clone()])?;
    if !matches!(z.head(), Head::NaN | Head::ComplexInfinity) {
        z = factor(&z)?;
    }
    if !special_values {
        return Ok(Some(z));
    }
    let at_point = |point: &SumPoint| -> PolyResult<Option<Basic>> {
        let at_term: Basic = evaluated(term, point)?;
        if in_point(point, q) {
            return crate::concrete::karr::karr_term(&at_term, k, &[], true, true);
        }
        qgosper_term(&at_term, k, q, true)
    };
    Ok(Some(crate::concrete::karr::with_special_values_sum(
        &z,
        term,
        std::slice::from_ref(k),
        &[],
        &at_point,
        false,
        None,
    )?))
}

/// `sum_{k=lo}^{hi} term` in closed form by the q-Gosper algorithm, or
/// `None` (`qgosper_sum`).
pub fn qgosper_sum(
    term: &Basic,
    limits: (&Basic, &Basic, &Basic),
    q: &Basic,
    special_values: bool,
) -> PolyResult<Option<Basic>> {
    let (k, lo, hi) = limits;
    let Some(z) = qgosper_term(term, k, q, false)? else {
        return Ok(None);
    };
    let value: Basic = sub(&subs(&z, k, &add(&[hi.clone(), Basic::one()])?)?, &subs(&z, k, lo)?)?;
    if has_nan_or_zoo(&value) {
        // an antidifference undefined at a limit
        return Ok(None);
    }
    if !special_values {
        return Ok(Some(value));
    }
    let at_point = |point: &SumPoint| -> PolyResult<Option<Basic>> {
        let at_term: Basic = evaluated(term, point)?;
        if in_point(point, q) {
            let limit = (k.clone(), lo.clone(), hi.clone());
            return Ok(Some(crate::concrete::karr::summation(
                &at_term,
                &[limit],
                &[],
                true,
                true,
            )?));
        }
        qgosper_sum(&at_term, (k, lo, hi), q, true)
    };
    Ok(Some(crate::concrete::karr::with_special_values_sum(
        &value,
        term,
        std::slice::from_ref(k),
        &[lo.clone(), hi.clone()],
        &at_point,
        false,
        None,
    )?))
}

/// The q-Zeilberger algorithm: a q-recurrence in `n` for `sum_k term` with
/// its certificate, of order at most `max_order` (`qzeilberger`).
pub fn qzeilberger(term: &Basic, n: &Basic, k: &Basic, q: &Basic, max_order: usize) -> PolyResult<Option<QTelescoper>> {
    let (big_q, big_n) = (dummy("Q"), dummy("N"));
    let powers = Powers::new(q, &[(k.clone(), big_q.clone()), (n.clone(), big_n)], false);
    let Some(ratio) = k_ratio(term, k, &powers)? else {
        return Err(not_q_hypergeometric(term, k));
    };
    let mut ratios: Vec<Basic> = Vec::new();
    for j in 0..=max_order {
        let shifted: Basic = subs(term, n, &add(&[n.clone(), int(j as i64)])?)?;
        let Some(pair) = ratio_in_q(&shifted, term, k, &powers)? else {
            return Err(not_q_hypergeometric(term, n));
        };
        ratios.push(pair);
    }
    for order in 1..=max_order {
        let unknowns: Vec<Basic> = (0..=order).map(|j| dummy(&format!("a{}", j))).collect();
        let denominators: Vec<Basic> = ratios[..=order]
            .iter()
            .map(|r| Ok(crate::core::expr::as_numer_denom(r)?.1))
            .collect::<PolyResult<_>>()?;
        let d: Basic = crate::polys::polytools::lcm_list(&denominators, &[])?;
        let mut parts: Vec<Basic> = Vec::new();
        for (u, r) in unknowns.iter().zip(&ratios[..=order]) {
            parts.push(mul(&[u.clone(), cancel(&mul(&[r.clone(), d.clone()])?)?])?);
        }
        let p: Basic = expand(&add(&parts)?)?;
        let shifted_d: Basic = subs(&d, &big_q, &mul(&[q.clone(), big_q.clone()])?)?;
        let reduced: Basic = cancel(&div(&mul(&[ratio.clone(), d.clone()])?, &shifted_d)?)?;
        let Some((certificate, assignment)) = solve_qgosper(&reduced, &big_q, q, &p, &unknowns)? else {
            continue;
        };
        let value_of = |u: &Basic| -> Basic {
            assignment
                .iter()
                .find(|(s, _)| s == u)
                .map_or_else(Basic::zero, |(_, v)| v.clone())
        };
        let coefficients: Vec<Basic> = unknowns
            .iter()
            .map(|u| normal_in(&powers.back(&value_of(u), &[])?, n, q))
            .collect::<PolyResult<_>>()?;
        // G = certificate * T = certificate * P/D * t
        let r: Basic = cancel(&div(&mul(&[certificate, evaluated(&p, &assignment)?])?, &d)?)?;
        return Ok(Some(QTelescoper {
            term: term.clone(),
            n: n.clone(),
            k: k.clone(),
            q: q.clone(),
            coefficients,
            certificate: powers.back(&r, &[])?,
        }));
    }
    Ok(None)
}

/// `f/g` as a rational function of `Q = q**k`, the q-Pochhammer symbols
/// cancelled through their shift rules: `(a q**j; q)_{m + s}` through `(a;
/// q)_m` (`_ratio_in_Q`).
pub(crate) fn ratio_in_q(f: &Basic, g: &Basic, k: &Basic, powers: &Powers) -> PolyResult<Option<Basic>> {
    let f: Basic = expanded_powers(f, &powers.variables)?;
    let g: Basic = expanded_powers(g, &powers.variables)?;
    let bases: Vec<Basic> = symbols(&g);
    let opaque: Vec<(Basic, Basic)> = bases.iter().map(|s| (s.clone(), dummy("P"))).collect();
    let mut replacements: Vec<(Basic, Basic)> = Vec::new();
    for symbol in symbols(&f) {
        if bases.contains(&symbol) {
            continue;
        }
        if let Some((_, rewritten)) = through_a_base(&symbol, &bases)? {
            replacements.push((symbol, rewritten));
        }
    }
    let f_: Basic = evaluated(&f, &replacements)?;
    rational_ratio(&evaluated(&div(&f_, &g)?, &opaque)?, k, powers, &opaque)
}

/// The symbol `(a q**j; q)_{m + s}` through the first `(a; q)_m` of `bases`
/// which it is a shift of (integers `j` and `s`), with that base (the loop
/// which `_ratio_in_Q` and `q_normal` of the q-sums share).
pub(crate) fn through_a_base(symbol: &Basic, bases: &[Basic]) -> PolyResult<Option<(Basic, Basic)>> {
    let (a, qq, m) = arguments(symbol);
    for base in bases {
        let (a2, qq2, m2) = arguments(base);
        let step: Basic = expand(&sub(&m, &m2)?)?;
        if qq2 != qq {
            continue;
        }
        let Some(s) = integer_class(&step) else { continue };
        let j: Option<i64> = if a == a2 {
            Some(0)
        } else {
            q_exponent(&div(&a, &a2)?, &qq)?
        };
        if let Some(j) = j {
            return Ok(Some((base.clone(), shifted_symbol(base, j, s)?)));
        }
    }
    Ok(None)
}
