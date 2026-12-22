//! Port of `sympy_extras/functions/special/_hyper_at_one.py`: the
//! expansion of `hyper(ap, bq, 1 - w)` at its regular singular point
//! `w = 0` for `p = q + 1 > 2` and rational parameters, from the
//! differential equation (Frobenius's method) and the connection constants
//! which have a proof.
//!
//! With `theta = z*d/dz = (w - 1)*d/dw` the function `F` satisfies
//!
//! `theta*prod(theta + b - 1)*F = (1 - w)*prod(theta + a)*F`,
//!
//! whose exponents at `w = 0` are `0, 1, ..., p - 2` and the excess `s =
//! sum(bq) - sum(ap)`, and whose monodromy there is a pseudo-reflection
//! ([BeukersHeckman], 2.8-2.9: there are `p - 1` independent analytic
//! solutions), so that
//!
//! - `F = R(w) + w**s*S(w)` when `s` is no integer,
//! - `F = R(w) + log(w)*T(w)` when it is one, `T` of the order `max(s, 0)`
//!   and `R` with a pole of the order `-s` for a negative `s`,
//!
//! `R`, `S` and `T` being power series. What the equation does not give is
//! known when the excess is large:
//!
//! - for `k < s` the coefficient of `w**k` of `R` is that of Taylor,
//!   `(-1)**k*F^(k)(1)/k!`, the series of the derivative converging at 1
//!   (Abel's theorem);
//! - `S(0) = C*gamma(-s)` and the coefficient of `w**s` of `T` is
//!   `(-1)**(s + 1)*C/s!`, `C = prod(gamma(b))/prod(gamma(a))` ([Norlund],
//!   [Buehring]: the coefficients of the series at 0 behave as
//!   `C*k**(-s - 1)`); for an integer `s >= p - 1` this is also what the
//!   equation asks of the coefficients before it;
//! - for an integer `s >= p - 1` one constant is left, the coefficient
//!   `kappa` of `w**s` of `R`.
//!
//! So the expansion is first written for the function `G` with a lower
//! parameter `b` raised by an integer `N` such that its excess `s + N` is
//! above `p - 2` (at least `p - 1` for an integer one), where the
//! recurrences of the equation give every coefficient from these, and `F`
//! is `prod((theta + b + i)/(b + i), i = 0..N-1)` of it (the contiguous
//! relation `(theta + b)*hyper(ap, (..., b + 1), z) = b*hyper(ap, (..., b),
//! z)`), term by term. For an integer excess `kappa` follows from the
//! constant of the function `B` of the excess 0 in the same family (an
//! upper parameter raised for a positive `s`, by `(theta + a)*hyper((a,
//! ...), bq, z) = a*hyper((a + 1, ...), bq, z)`): for `p = 3` Bühring's
//! ([Buehring], (4.6)), for `p > 3` the series below. (Should that constant
//! fail, the terms which do not depend on `kappa` are given: those of the
//! exponents below `max(s, 0)`, with every logarithmic one.)
//!
//! Bühring's method does not give the constant for `p > 3` as a value of a
//! hypergeometric function at 1: it writes the function as a series of
//! Gauss functions (Gauss's sum turns `gamma(a + n)/(gamma(b + n)*gamma(c +
//! n))` into `sum((b - a)_k*(c - a)_k/(k!*gamma(b + c - a + n + k)))`, once
//! for each upper parameter beyond the second), and the constant of the
//! function of the excess 0 is
//!
//! `2*psi(1) - psi(a1) - psi(a2) + sum(A(k)*(k - 1)!/((a1)_k*(a2)_k), (k, 1, oo))`
//!
//! with `A(k) = (b1 - a3)_k*(b2 - a3)_k/k!` for `p = 3`, which makes the
//! series a 4F3 at 1 (the formula above), but for `p = 4`
//!
//! `A(k) = sum((b3 - a4)_j*(b2 - a4)_j*(b2 + b3 - a4 - a3 + j)_(k - j)*(b1 - a3)_(k - j)/(j!*(k - j)!), (j, 0, k))`,
//!
//! a sum of `k + 1` terms (`p - 3` nested sums in general): a double
//! hypergeometric series at `(1, 1)`, whose terms decrease like `k**(-1 -
//! a)` only.
//!
//! The constant for every `p` is a single series: with `t(n)` the
//! coefficients of the series at 0 of a function of the excess 0, `t(n) -
//! C/n` is of the order `n**(-2)` and, by Abel's theorem,
//!
//! `hyper(ap, bq, 1 - w) + C*log(w) -> 1 + sum(t(n) - C/n, (n, 1, oo))`,
//!
//! written `1 + C*Sum(g(n) - 1/n, (n, 1, oo))` with the gamma quotients
//! `g(n) = prod(gamma(n + a))/(prod(gamma(n + b))*gamma(n + 1))`
//! ([`excess_zero_value`]). Its numerical value is not that of
//! `mpmath.nsum` (0.9380057 at 40 digits for `hyper((1/2, 1/3, 3/4, 5/4),
//! (7/6, 1, 2/3), 1 - w)`, whose constant is 0.938004308181564178...: the
//! function is 0.93800430818 at `w = 1e-12`) but that of
//! [`crate::concrete::evalf::gamma_quotient_sum`], which the value of a
//! `Sum` calls: the first terms and the expansion of `g` in powers of `1/n`
//! (Stirling's series) summed with Hurwitz zeta functions.
//!
//! References: F. Beukers, G. Heckman, Monodromy for the hypergeometric
//! function nFn-1, Invent. Math. 95 (1989); N. E. Nørlund, Hypergeometric
//! functions, Acta Math. 94 (1955); W. Bühring, Generalized hypergeometric
//! functions at unit argument, Proc. Amer. Math. Soc. 114 (1992).

use std::collections::BTreeMap;

use crate::core::add::add;
use crate::core::basic::{Basic, Head};
use crate::core::mul::{div, mul};
use crate::error::PolyResult;
use crate::numbers::{denom, div_floor, numer, rat, Int, Rat};

/// The family of a monomial: `w**k` (`Power`), `w**k*log(w)` or
/// `w**(k + s)` (`Singular`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Family {
    Power,
    Singular,
}

/// `(k, family)`: the monomial `w**k` (family 0), `w**k*log(w)` or
/// `w**(k + s)` (family 1) (`_Key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Key {
    k: i64,
    family: Family,
}

fn key(k: i64, family: Family) -> Key {
    Key { k, family }
}

/// A combination of monomials (`_Row`).
type Row = BTreeMap<Key, Rat>;
/// A combination of the connection constants, by their indices (`_Form`).
type Form = BTreeMap<usize, Rat>;
/// A combination of monomials with such coefficients (`_Series`).
type Series = BTreeMap<Key, Form>;

/// The expansions are not computed beyond this many terms of a family.
const MAX_TERMS: i64 = 48;

/// The terms of an expansion at the singular point 1 below an order
/// `w**n`; `logarithmic` when the rest is of the order `w**n*log(w)` and
/// not known to be of the order `w**n` (`Expansion`).
#[derive(Clone, Debug)]
pub struct Expansion {
    pub terms: Basic,
    pub logarithmic: bool,
}

fn fraction(r: &Basic) -> Rat {
    r.as_rational().cloned().expect("a rational parameter")
}

fn rational(f: &Rat) -> Basic {
    Basic::from_rational(f.clone())
}

fn whole(k: i64) -> Rat {
    rat(k, 1)
}

fn int(n: i64) -> Basic {
    Basic::int(n)
}

/// `math.factorial(k)`.
fn factorial(k: i64) -> Int {
    let mut out: Int = Int::ONE;
    for i in 2..=k {
        out *= Int::from(i);
    }
    out
}

/// The integer of a fraction which is one (`int(s)`).
fn integer(f: &Rat) -> i64 {
    i64::try_from(numer(f)).expect("a small integer")
}

/// `floor(f)`.
fn floor(f: &Rat) -> i64 {
    i64::try_from(div_floor(&numer(f), &denom(f))).expect("a small integer")
}

/// `theta = (w - 1)*d/dw` of a monomial (`_theta`).
fn theta(k: Key, shift: Option<&Rat>) -> Row {
    let mut out: Row = Row::new();
    let at = |out: &mut Row, key: Key, value: Rat| {
        out.insert(key, value);
    };
    if k.family == Family::Power {
        at(&mut out, key(k.k, Family::Power), whole(k.k));
        at(&mut out, key(k.k - 1, Family::Power), whole(-k.k));
        return out;
    }
    match shift {
        None => {
            at(&mut out, key(k.k, Family::Singular), whole(k.k));
            at(&mut out, key(k.k - 1, Family::Singular), whole(-k.k));
            at(&mut out, key(k.k, Family::Power), whole(1));
            at(&mut out, key(k.k - 1, Family::Power), whole(-1));
        }
        Some(shift) => {
            let e: Rat = whole(k.k) + shift;
            at(&mut out, key(k.k, Family::Singular), e.clone());
            at(&mut out, key(k.k - 1, Family::Singular), -e);
        }
    }
    out
}

fn bump(out: &mut Row, key: Key, value: Rat) {
    let updated: Rat = out.get(&key).cloned().unwrap_or(Rat::ZERO) + value;
    out.insert(key, updated);
}

/// `(theta + c)` of a combination of monomials (`_theta_plus`).
fn theta_plus(row: &Row, c: &Rat, shift: Option<&Rat>) -> Row {
    let mut out: Row = Row::new();
    for (k, value) in row {
        bump(&mut out, *k, c * value);
        for (image, r) in theta(*k, shift) {
            bump(&mut out, image, r * value);
        }
    }
    out.retain(|_, v| *v != Rat::ZERO);
    out
}

/// The hypergeometric operator `theta*prod(theta + b - 1) - (1 -
/// w)*prod(theta + a)` on the monomials (`_Equation`).
struct Equation {
    ap: Vec<Rat>,
    bq: Vec<Rat>,
    shift: Option<Rat>,
    images: BTreeMap<Key, Row>,
}

impl Equation {
    fn new(ap: &[Rat], bq: &[Rat], shift: Option<Rat>) -> Equation {
        Equation {
            ap: ap.to_vec(),
            bq: bq.to_vec(),
            shift,
            images: BTreeMap::new(),
        }
    }

    fn image(&mut self, k: Key) -> Row {
        if let Some(known) = self.images.get(&k) {
            return known.clone();
        }
        let shift: Option<&Rat> = self.shift.as_ref();
        let mut single: Row = Row::new();
        single.insert(k, whole(1));
        let mut first: Row = theta_plus(&single, &Rat::ZERO, shift);
        for b in &self.bq {
            first = theta_plus(&first, &(b - whole(1)), shift);
        }
        let mut second: Row = single;
        for a in &self.ap {
            second = theta_plus(&second, a, shift);
        }
        let mut out: Row = first;
        for (m, value) in &second {
            bump(&mut out, *m, -value.clone());
            bump(&mut out, key(m.k + 1, m.family), value.clone());
        }
        out.retain(|_, v| *v != Rat::ZERO);
        self.images.insert(k, out.clone());
        out
    }
}

fn accumulate(total: &mut Form, form: &Form, factor: &Rat) {
    for (index, value) in form {
        let updated: Rat = total.get(index).cloned().unwrap_or(Rat::ZERO) + factor * value;
        if updated == Rat::ZERO {
            total.remove(index);
        } else {
            total.insert(*index, updated);
        }
    }
}

/// The coefficient of the monomial `target` in the operator applied to
/// `series` (`_residual`).
fn residual(equation: &mut Equation, series: &Series, target: Key, width: i64) -> Form {
    let mut total: Form = Form::new();
    for k in (target.k - 1)..(target.k + width) {
        for family in [Family::Power, Family::Singular] {
            let Some(form) = series.get(&key(k, family)) else {
                continue;
            };
            if let Some(factor) = equation.image(key(k, family)).get(&target) {
                accumulate(&mut total, form, factor);
            }
        }
    }
    total
}

/// Sets the coefficient of the monomial `key` from the equation of the
/// lowest monomial it reaches; `false` at a root of the indicial
/// polynomial (`_solve_for`).
fn solve_for(equation: &mut Equation, series: &mut Series, k: Key, p: i64) -> bool {
    let target: Key = key(k.k - (p - 1), k.family);
    let Some(indicial) = equation.image(k).get(&target).cloned() else {
        return false;
    };
    series.remove(&k);
    let rest: Form = residual(equation, series, target, p);
    let mut form: Form = Form::new();
    accumulate(&mut form, &rest, &(-(whole(1) / indicial)));
    series.insert(k, form);
    true
}

fn exponent(k: Key, shift: Option<&Rat>) -> Rat {
    match (k.family, shift) {
        (Family::Singular, Some(shift)) => whole(k.k) + shift,
        _ => whole(k.k),
    }
}

/// `(theta + c)/c` of a series known below the exponent `bound + 1`: its
/// terms below `bound` (`_contiguous`).
fn contiguous(series: &Series, c: &Rat, shift: Option<&Rat>, bound: &Rat) -> Series {
    let mut out: Series = Series::new();
    for (k, form) in series {
        let mut single: Row = Row::new();
        single.insert(*k, whole(1));
        for (image, r) in theta_plus(&single, c, shift) {
            if exponent(image, shift) < *bound {
                accumulate(out.entry(image).or_default(), form, &(r / c));
            }
        }
    }
    out.retain(|_, form| !form.is_empty());
    out
}

/// The first of the largest elements (`max(items, key=...)`).
fn first_largest(items: &[Rat]) -> usize {
    let mut best: usize = 0;
    for (j, item) in items.iter().enumerate() {
        if *item > items[best] {
            best = j;
        }
    }
    best
}

/// The constant `c` of `hyper(ap, bq, 1 - w) = -C*log(w) + C*c + o(1)` for
/// a function of the excess 0 (`_excess_zero_constant`).
///
/// For a 3F2 ([Buehring], (4.6)), with `a3` the largest upper parameter,
/// which must be positive for the series to converge:
///
/// `c = 2*psi(1) - psi(a1) - psi(a2) + sum((b1 - a3)_k*(b2 - a3)_k/(k*(a1)_k*(a2)_k), (k, 1, oo))`.
///
/// For `p > 3` (and a 3F2 without a positive upper parameter) the series of
/// the module docstring: with `g(n) = prod(gamma(n + a))/(prod(gamma(n +
/// b))*gamma(n + 1))`, the coefficients of the function over `C`,
///
/// `c = 1/C + sum(g(n) - 1/n, (n, 1, oo))`,
///
/// a `Sum` whose numerical value is that of
/// [`crate::concrete::evalf::gamma_quotient_sum`] (the expansion of `g` in
/// powers of `1/n`; for `p = 2` it is `2*psi(1) - psi(a) - psi(b)`, and it
/// agrees with Bühring's constant for `p = 3` to 40 digits).
pub fn excess_zero_constant(ap: &[Basic], bq: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::gamma;
    if ap.len() == 3 && bq.len() == 2 {
        let fractions: Vec<Rat> = ap.iter().map(fraction).collect();
        let last: Basic = ap[first_largest(&fractions)].clone();
        if fraction(&last) > Rat::ZERO {
            return Ok(Some(buehring_constant(ap, bq, &last)?));
        }
    }
    if ap.len() < 3 || bq.len() != ap.len() - 1 {
        return Ok(None);
    }
    use crate::core::assumptions::Predicate;
    let one: Basic = int(1);
    let index: Basic =
        crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
    let inverted = |b: &Basic| -> PolyResult<Basic> { div(&int(1), &gamma(b)?) };
    let mut factors: Vec<Basic> = Vec::new();
    let mut constants: Vec<Basic> = Vec::new();
    for a in ap {
        factors.push(gamma(&add(&[index.clone(), a.clone()])?)?);
        constants.push(gamma(a)?);
    }
    for b in bq {
        factors.push(inverted(&add(&[index.clone(), b.clone()])?)?);
        constants.push(inverted(b)?);
    }
    factors.push(inverted(&add(&[index.clone(), one.clone()])?)?);
    let quotient: Basic = mul(&factors)?;
    let inverse: Basic = mul(&constants)?;
    let harmonic: Basic = crate::core::mul::neg(&div(&one, &index)?)?;
    let series: Basic =
        crate::concrete::expr_with_limits::node(Head::Sum, &add(&[quotient, harmonic])?, &[(index, one, Basic::oo())])?;
    Ok(Some(add(&[inverse, series])?))
}

/// `C*c` with the constant `c` of [`excess_zero_constant`] and `C =
/// quotient`, the limit of `hyper(ap, bq, 1 - w) + C*log(w)` at `w = 0`;
/// with the series of the gamma quotients it is written `1 + C*Sum(...)`
/// (`_excess_zero_value`).
fn excess_zero_value(ap: &[Basic], bq: &[Basic], quotient: &Basic) -> PolyResult<Option<Basic>> {
    let Some(constant) = excess_zero_constant(ap, bq)? else {
        return Ok(None);
    };
    let sums: Vec<&Basic> = constant
        .args()
        .iter()
        .filter(|term| matches!(term.head(), Head::Sum))
        .collect();
    if sums.len() == 1 && constant.args().len() == 2 {
        return Ok(Some(add(&[int(1), mul(&[quotient.clone(), sums[0].clone()])?])?));
    }
    Ok(Some(mul(&[quotient.clone(), constant])?))
}

/// Bühring's constant of a 3F2 of the excess 0 whose largest upper parameter
/// `last` is positive (the first formula of [`excess_zero_constant`]).
fn buehring_constant(ap: &[Basic], bq: &[Basic], last: &Basic) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::digamma;
    use crate::functions::special::hyper::unit_value;
    let mut others: Vec<Basic> = ap.to_vec();
    let position: usize = others.iter().position(|a| a == last).expect("an element");
    others.remove(position);
    let one: Basic = int(1);
    let u: Basic = crate::core::add::sub(&bq[0], last)?;
    let v: Basic = crate::core::add::sub(&bq[1], last)?;
    let mut series: Basic = int(0);
    if u != int(0) && v != int(0) {
        let value: Basic = unit_value(
            &[
                add(&[u.clone(), one.clone()])?,
                add(&[v.clone(), one.clone()])?,
                one.clone(),
                one.clone(),
            ],
            &[
                add(&[others[0].clone(), one.clone()])?,
                add(&[others[1].clone(), one.clone()])?,
                int(2),
            ],
        )?;
        series = mul(&[u, v, value, div(&one, &mul(&[others[0].clone(), others[1].clone()])?)?])?;
    }
    add(&[
        mul(&[int(2), digamma(&one)?])?,
        crate::core::mul::neg(&digamma(&others[0])?)?,
        crate::core::mul::neg(&digamma(&others[1])?)?,
        series,
    ])
}

/// The coefficient of `w**k` of `hyper(ap, bq, 1 - w)` for `k` below the
/// excess (`_taylor`).
fn taylor_coefficient(ap: &[Basic], bq: &[Basic], k: i64) -> PolyResult<Basic> {
    use crate::functions::combinatorial::factorials::rf;
    use crate::functions::special::hyper::unit_value;
    let index: Basic = int(k);
    let upper: Vec<Basic> = ap
        .iter()
        .map(|a| add(&[a.clone(), index.clone()]))
        .collect::<PolyResult<_>>()?;
    let lower: Vec<Basic> = bq
        .iter()
        .map(|b| add(&[b.clone(), index.clone()]))
        .collect::<PolyResult<_>>()?;
    let value: Basic = unit_value(&upper, &lower)?;
    let mut factors: Vec<Basic> = vec![value, int(if k % 2 == 0 { 1 } else { -1 })];
    for a in ap {
        factors.push(rf(a, &index)?);
    }
    let mut bottom: Vec<Basic> = vec![Basic::integer(factorial(k))];
    for b in bq {
        bottom.push(rf(b, &index)?);
    }
    factors.push(div(&int(1), &mul(&bottom)?)?);
    mul(&factors)
}

/// The terms of the exponents below `n` of `hyper(ap, bq, 1 - w)` at `w =
/// 0` for `p = q + 1 > 2` and rational parameters, none of them a
/// nonpositive integer; `None` when they are not all known (too many
/// terms). For an integer excess the constant which the equation leaves is
/// that of the function of the excess 0 ([`excess_zero_value`])
/// (`frobenius_at_one`).
pub fn frobenius_at_one(ap: &[Basic], bq: &[Basic], w: &Basic, n: &Rat) -> PolyResult<Option<Expansion>> {
    use crate::functions::elementary::exponential::log;
    use crate::functions::special::gamma_functions::gamma;
    use crate::functions::special::hyper::unit_value;
    let p: i64 = ap.len() as i64;
    if p < 3 || bq.len() as i64 != p - 1 {
        return Ok(None);
    }
    let upper: Vec<Rat> = ap.iter().map(fraction).collect();
    let lower: Vec<Rat> = bq.iter().map(fraction).collect();
    if upper.iter().chain(&lower).any(|c| c.is_int() && *c <= Rat::ZERO) {
        return Ok(None);
    }
    let s: Rat = lower.iter().fold(Rat::ZERO, |t, c| t + c) - upper.iter().fold(Rat::ZERO, |t, c| t + c);
    let is_integer: bool = s.is_int();
    let mut bound: Rat = n.clone();
    let raised: usize = first_largest(&lower);
    let b: Rat = lower[raised].clone();
    let steps: i64;
    let excess: i64;
    let mut known: Rat;
    if is_integer {
        steps = 0.max(p - 1 - integer(&s));
        excess = integer(&s) + steps;
        // (one more term: the logarithmic one at the exponent where the terms end for p > 3)
        let first: Rat = bound.clone() + whole(steps + 1);
        let second: Rat = whole(excess + 1);
        known = if first >= second { first } else { second };
    } else {
        steps = 0.max(floor(&(whole(p - 2) - &s)) + 1);
        excess = 0;
        known = bound.clone() + whole(steps);
    }
    let least: Rat = if s < Rat::ZERO { s.clone() } else { Rat::ZERO };
    if known.clone() - least > whole(MAX_TERMS) {
        return Ok(None);
    }
    let mut high: Vec<Rat> = lower.clone();
    high[raised] = b.clone() + whole(steps);
    let shift: Option<Rat> = if is_integer { None } else { Some(s.clone()) };
    let mut equation: Equation = Equation::new(&upper, &high, shift.clone());
    let shift: Option<&Rat> = shift.as_ref();
    let top: Vec<Basic> = bq.iter().map(gamma).collect::<PolyResult<_>>()?;
    let bottom: Vec<Basic> = ap.iter().map(gamma).collect::<PolyResult<_>>()?;
    let quotient: Basic = div(&mul(&top)?, &mul(&bottom)?)?;
    let mut high_quotient: Basic = quotient.clone();
    for i in 0..steps {
        high_quotient = mul(&[rational(&(b.clone() + whole(i))), high_quotient])?;
    }
    // the connection constants of G (hyper(ap, high, .)) and its series
    let mut values: Vec<Basic> = Vec::new();
    let mut series: Series = Series::new();
    let taylor: usize = if is_integer { excess as usize } else { (p - 1) as usize };
    for k in 0..taylor as i64 {
        let index: Basic = int(k);
        let shifted_upper: Vec<Basic> = ap
            .iter()
            .map(|a| add(&[a.clone(), index.clone()]))
            .collect::<PolyResult<_>>()?;
        let shifted_lower: Vec<Basic> = high
            .iter()
            .map(|c| add(&[rational(c), index.clone()]))
            .collect::<PolyResult<_>>()?;
        let value: Basic = unit_value(&shifted_upper, &shifted_lower)?;
        let mut factor: Rat = Rat::from_parts_signed(Int::from(if k % 2 == 0 { 1 } else { -1 }), factorial(k));
        for a in &upper {
            for i in 0..k {
                factor *= a + whole(i);
            }
        }
        for c in &high {
            for i in 0..k {
                factor /= c + whole(i);
            }
        }
        values.push(value);
        if whole(k) < known {
            let mut form: Form = Form::new();
            form.insert(k as usize, factor);
            series.insert(key(k, Family::Power), form);
        }
    }
    let mut kappa: usize = usize::MAX;
    if is_integer {
        values.push(high_quotient.clone());
        let mut form: Form = Form::new();
        form.insert(
            taylor,
            Rat::from_parts_signed(Int::from(if (excess + 1) % 2 == 0 { 1 } else { -1 }), factorial(excess)),
        );
        series.insert(key(excess, Family::Singular), form);
        kappa = taylor + 1;
        values.push(int(0));
        let mut form: Form = Form::new();
        form.insert(kappa, whole(1));
        series.insert(key(excess, Family::Power), form);
        let mut k: i64 = excess + 1;
        while whole(k) < known {
            if !solve_for(&mut equation, &mut series, key(k, Family::Singular), p)
                || !solve_for(&mut equation, &mut series, key(k, Family::Power), p)
            {
                return Ok(None);
            }
            k += 1;
        }
    } else {
        values.push(mul(&[
            high_quotient.clone(),
            gamma(&rational(&(-(s.clone() + whole(steps)))))?,
        ])?);
        let mut form: Form = Form::new();
        form.insert(taylor, whole(1));
        series.insert(key(steps, Family::Singular), form);
        let mut k: i64 = taylor as i64;
        while whole(k) < known {
            if !solve_for(&mut equation, &mut series, key(k, Family::Power), p) {
                return Ok(None);
            }
            k += 1;
        }
        let mut k: i64 = steps + 1;
        while whole(k) + &s < known {
            if !solve_for(&mut equation, &mut series, key(k, Family::Singular), p) {
                return Ok(None);
            }
            k += 1;
        }
    }
    // down to F, keeping the function of the excess 0 on the way
    let mut zero_excess: Option<Series> = None;
    let mut zero_upper: Vec<Basic> = ap.to_vec();
    let mut zero_lower: Vec<Basic> = bq.to_vec();
    let mut zero_quotient: Basic = quotient.clone();
    for i in (0..steps).rev() {
        if is_integer && integer(&s) + i + 1 == 0 {
            zero_excess = Some(series.clone());
            zero_lower[raised] = rational(&(b.clone() + whole(i + 1)));
            for j in 0..=i {
                zero_quotient = mul(&[rational(&(b.clone() + whole(j))), zero_quotient])?;
            }
        }
        known -= whole(1);
        series = contiguous(&series, &(b.clone() + whole(i)), shift, &known);
    }
    let mut logarithmic: bool = is_integer;
    let mut resolved: bool = false;
    if is_integer {
        if integer(&s) == 0 {
            zero_excess = Some(series.clone());
        } else if integer(&s) > 0 {
            let lifted: usize = first_largest(&upper);
            let a: Rat = upper[lifted].clone();
            let mut lifted_series: Series = series.clone();
            let mut reach: Rat = known.clone();
            for i in 0..integer(&s) {
                reach -= whole(1);
                lifted_series = contiguous(&lifted_series, &(a.clone() + whole(i)), shift, &reach);
                zero_quotient = div(&zero_quotient, &rational(&(a.clone() + whole(i))))?;
            }
            zero_excess = Some(lifted_series);
            zero_upper[lifted] = rational(&(a + whole(integer(&s))));
        }
        let constant: Option<Basic> = if zero_excess.is_some() {
            excess_zero_value(&zero_upper, &zero_lower, &zero_quotient)?
        } else {
            None
        };
        let at_zero: Form = zero_excess
            .and_then(|zero_excess| zero_excess.get(&key(0, Family::Power)).cloned())
            .unwrap_or_default();
        let weight: Rat = at_zero.get(&kappa).cloned().unwrap_or(Rat::ZERO);
        match constant {
            Some(constant) if weight != Rat::ZERO => {
                // kappa from the constant of the function of the excess 0
                let mut solved: Form = Form::new();
                solved.insert(values.len(), whole(1) / &weight);
                for (position, share_at_zero) in &at_zero {
                    if *position != kappa {
                        solved.insert(*position, -(share_at_zero / &weight));
                    }
                }
                values.push(constant);
                for form in series.values_mut() {
                    if let Some(share) = form.remove(&kappa) {
                        accumulate(form, &solved, &share);
                    }
                }
                resolved = true;
            }
            _ if p == 3 => return Ok(None),
            _ => {}
        }
    }
    if is_integer && !resolved {
        let dependent: Vec<i64> = series
            .iter()
            .filter(|(k, form)| k.family == Family::Power && form.contains_key(&kappa))
            .map(|(k, _)| k.k)
            .collect();
        if let Some(first) = dependent.iter().min().copied() {
            if bound > whole(first) {
                return Ok(None);
            }
            if bound == whole(first) {
                // the logarithmic term of the exponent of the first coefficient which is not known
                let top: Option<Form> = series.get(&key(first, Family::Singular)).cloned();
                series.retain(|k, _| k.k < first);
                if let Some(top) = top {
                    series.insert(key(first, Family::Singular), top);
                }
                logarithmic = false;
                bound = whole(first + 1);
            }
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (k, form) in &series {
        if form.is_empty() || exponent(*k, shift) >= bound {
            continue;
        }
        let mut coefficient: Basic = add(&form
            .iter()
            .map(|(index, value)| mul(&[rational(value), values[*index].clone()]))
            .collect::<PolyResult<Vec<Basic>>>()?)?;
        if k.family == Family::Power && 0 <= k.k && whole(k.k) < s {
            // Taylor's coefficient, with the value of the derivative of the function itself at 1 (the
            // constant is then the value at 1 as Hyper.value_at_one writes it, which it cancels)
            coefficient = taylor_coefficient(ap, bq, k.k)?;
        }
        let monomial: Basic = match (k.family, shift) {
            (Family::Power, _) => crate::core::power::pow(w, &int(k.k))?,
            (Family::Singular, None) => mul(&[crate::core::power::pow(w, &int(k.k))?, log(w)?])?,
            (Family::Singular, Some(shift)) => crate::core::power::pow(w, &rational(&(whole(k.k) + shift)))?,
        };
        terms.push(mul(&[coefficient, monomial])?);
    }
    Ok(Some(Expansion {
        terms: add(&terms)?,
        logarithmic,
    }))
}
