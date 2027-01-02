//! Port of `sympy_extras/assumptions/intervals.py`: rigorous interval
//! arithmetic on the expressions of the core ([`super::ivarith`], mpmath's
//! `iv` at 53 bits), the enclosure of an expression on a box
//! ([`evaluate`]) and the sign of an enclosure.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use super::ivarith::{Iv, E, PREC};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::*;

/// A box: for every variable its closed range (`-oo`, `oo` allowed).
pub type Box = Vec<(Basic, (Basic, Basic))>;

fn endpoint(value: &Basic, p: usize) -> Option<Iv> {
    match value.head() {
        Head::Infinity => Some(Iv::point(E::PInf)),
        Head::NegativeInfinity => Some(Iv::point(E::NInf)),
        _ => evaluate_at(value, &[], p),
    }
}

fn hull(lo: &Basic, hi: &Basic, p: usize) -> Option<Iv> {
    let (a, b) = (endpoint(lo, p)?, endpoint(hi, p)?);
    Some(Iv::new(a.a, b.b))
}

thread_local! {
    /// The working precision of the interval arithmetic (mpmath's global
    /// `iv.prec`, raised temporarily by the root isolation).
    static IV_PREC: std::cell::Cell<usize> = const { std::cell::Cell::new(PREC) };
}

/// The working precision of the interval arithmetic.
pub fn iv_prec() -> usize {
    IV_PREC.with(|p| p.get())
}

/// The precision raised to at least `bits` while the guard lives
/// (`_precision` of the root isolation).
pub struct PrecisionGuard {
    previous: usize,
}

impl PrecisionGuard {
    /// The precision set to exactly `bits` while the guard lives (mpmath's
    /// `iv.dps = ...` restored in a `finally`).
    pub fn set(bits: usize) -> PrecisionGuard {
        let previous: usize = iv_prec();
        IV_PREC.with(|p| p.set(bits));
        PrecisionGuard { previous }
    }
    pub fn raise_to(bits: usize) -> PrecisionGuard {
        let previous: usize = iv_prec();
        IV_PREC.with(|p| p.set(bits.max(previous)));
        PrecisionGuard { previous }
    }
}

impl Drop for PrecisionGuard {
    fn drop(&mut self) {
        IV_PREC.with(|p| p.set(self.previous));
    }
}

/// An enclosure of the values of `expr` on the box, or `None`
/// (`evaluate`), at the working precision.
pub fn evaluate(expr: &Basic, b: &[(Basic, (Basic, Basic))]) -> Option<Iv> {
    evaluate_at(expr, b, iv_prec())
}

/// [`evaluate`] at `p` bits (mpmath's `iv.prec`).
pub fn evaluate_at(expr: &Basic, b: &[(Basic, (Basic, Basic))], p: usize) -> Option<Iv> {
    match expr.head() {
        Head::Symbol(_) | Head::Dummy(..) => {
            let (_, (lo, hi)) = b.iter().find(|(s, _)| s == expr)?;
            hull(lo, hi, p)
        }
        Head::Pi => Some(Iv::pi(p)),
        Head::Exp1 => Some(Iv::e(p)),
        Head::Add => {
            let mut total: Iv = Iv::point(E::zero());
            for a in expr.args() {
                total = total.add(&evaluate_at(a, b, p)?, p);
            }
            Some(total)
        }
        Head::Mul => {
            let mut product: Iv = Iv::point(E::one());
            for a in expr.args() {
                product = product.mul(&evaluate_at(a, b, p)?, p);
            }
            Some(product)
        }
        Head::Pow => power(&expr.args()[0], &expr.args()[1], b, p),
        Head::Function(f) => {
            let f: Function = *f;
            if !matches!(
                f,
                Function::Exp
                    | Function::Log
                    | Function::Sin
                    | Function::Cos
                    | Function::Tan
                    | Function::Cot
                    | Function::Asin
                    | Function::Acos
                    | Function::Atan
                    | Function::Acot
                    | Function::Sinh
                    | Function::Cosh
                    | Function::Tanh
                    | Function::Coth
                    | Function::Asinh
                    | Function::Acosh
                    | Function::Atanh
                    | Function::Abs
            ) {
                return None;
            }
            let v: Iv = evaluate_at(&expr.args()[0], b, p)?;
            function(f, &v, p)
        }
        _ => {
            // a float as an enclosure of the rational number it stores, rounded outwards to the working precision.
            // (The bug: the value was rounded to the nearest number of the working precision, a point which need
            // not contain it, and x - 1 had the sign 0 on the box x = 1 + 10**-25 written as a float of 40
            // digits.) (`_float_interval`)
            let r: &Rat = expr.exact_value()?;
            if expr.is_integer_value() {
                return Some(Iv::from_int(&numer(r), p));
            }
            Some(Iv::from_int(&numer(r), p).div(&Iv::from_int(&Int::from(denom(r)), p), p))
        }
    }
}

fn power(base: &Basic, exponent: &Basic, b: &[(Basic, (Basic, Basic))], p: usize) -> Option<Iv> {
    let bv: Iv = evaluate_at(base, b, p)?;
    let zero: E = E::zero();
    if let Some(r) = exponent.as_rational() {
        if exponent.is_integer_value() {
            let n: i64 = i64::try_from(&numer(r)).ok()?;
            if n >= 0 {
                return Some(bv.pow_int(n, p));
            }
            if bv.a > zero || bv.b < zero {
                return Some(Iv::point(E::one()).div(&bv.pow_int(-n, p), p));
            }
            return None;
        }
        let ratio: Iv = Iv::from_int(&numer(r), p).div(&Iv::from_int(&Int::from(denom(r)), p), p);
        if bv.a > zero {
            return Some(ratio.mul(&bv.log(p)?, p).exp(p));
        }
        let positive: bool = !rat_is_negative(r);
        if bv.a == zero && positive && bv.b > zero {
            let upper: Iv = ratio.mul(&Iv::point(bv.b.clone()).log(p)?, p).exp(p);
            return Some(Iv::new(E::zero(), upper.b));
        }
        if bv.a == zero && bv.b == zero && positive {
            return Some(Iv::point(E::zero()));
        }
        return None;
    }
    let e: Iv = evaluate_at(exponent, b, p)?;
    if bv.a <= zero {
        return None;
    }
    Some(e.mul(&bv.log(p)?, p).exp(p))
}

fn function(f: Function, v: &Iv, p: usize) -> Option<Iv> {
    let two: Iv = Iv::from_int(&Int::from(2u8), p);
    let one: Iv = Iv::from_int(&Int::ONE, p);
    match f {
        Function::Exp => Some(v.exp(p)),
        Function::Log => {
            if v.a > E::zero() {
                v.log(p)
            } else {
                None
            }
        }
        Function::Sin => Some(v.cos_sin(p).1),
        Function::Cos => Some(v.cos_sin(p).0),
        Function::Tan => Some(v.tan(p)),
        Function::Atan => Some(v.atan(p)),
        Function::Sinh => Some(v.exp(p).sub(&v.neg().exp(p), p).div(&two, p)),
        Function::Cosh => Some(v.exp(p).add(&v.neg().exp(p), p).div(&two, p)),
        Function::Tanh => {
            let w: Iv = two.mul(v, p).exp(p);
            Some(w.sub(&one, p).div(&w.add(&one, p), p))
        }
        Function::Cot => {
            let (cosine, sine) = v.cos_sin(p);
            if contains_zero(&sine) {
                return None;
            }
            Some(cosine.div(&sine, p))
        }
        Function::Coth => {
            let w: Iv = two.mul(v, p).exp(p);
            let below: Iv = w.sub(&one, p);
            if contains_zero(v) || contains_zero(&below) {
                return None;
            }
            Some(w.add(&one, p).div(&below, p))
        }
        Function::Acot => {
            if contains_zero(v) {
                return None;
            }
            Some(one.div(v, p).atan(p))
        }
        Function::Asin => {
            if v.a >= E::int(-1) && v.b <= E::one() {
                increasing(asin_at, v, p)
            } else {
                None
            }
        }
        Function::Acos => {
            if v.a >= E::int(-1) && v.b <= E::one() {
                Some(Iv::pi(p).div(&two, p).sub(&increasing(asin_at, v, p)?, p))
            } else {
                None
            }
        }
        Function::Asinh => increasing(asinh_at, v, p),
        Function::Acosh => {
            if v.a >= E::one() {
                increasing(acosh_at, v, p)
            } else {
                None
            }
        }
        Function::Atanh => {
            if v.a > E::int(-1) && v.b < E::one() {
                increasing(atanh_at, v, p)
            } else {
                None
            }
        }
        Function::Abs => Some(v.abs(p)),
        _ => None,
    }
}

fn contains_zero(v: &Iv) -> bool {
    !(v.a > E::zero() || v.b < E::zero())
}

/// The range of an increasing function on `v` from its enclosures at the two
/// ends (`_increasing`).
fn increasing(f: fn(&Iv, usize) -> Option<Iv>, v: &Iv, p: usize) -> Option<Iv> {
    Some(Iv::new(
        f(&Iv::point(v.a.clone()), p)?.a,
        f(&Iv::point(v.b.clone()), p)?.b,
    ))
}

fn asin_at(t: &Iv, p: usize) -> Option<Iv> {
    let one: Iv = Iv::point(E::one());
    if *t == one || *t == one.neg() {
        return Some(t.mul(&Iv::pi(p), p).div(&Iv::from_int(&Int::from(2u8), p), p));
    }
    let cosine: Iv = one.sub(t, p).mul(&one.add(t, p), p).sqrt(p)?;
    Some(t.atan2_right(&cosine, p))
}

fn asinh_at(t: &Iv, p: usize) -> Option<Iv> {
    // (the odd continuation: t + sqrt(t**2 + 1) cancels for t < 0)
    let root: Iv = t.mul(t, p).add(&Iv::point(E::one()), p).sqrt(p)?;
    if t.b < E::zero() {
        Some(root.sub(t, p).log(p)?.neg())
    } else {
        t.add(&root, p).log(p)
    }
}

fn acosh_at(t: &Iv, p: usize) -> Option<Iv> {
    let one: Iv = Iv::point(E::one());
    t.add(&t.sub(&one, p).mul(&t.add(&one, p), p).sqrt(p)?, p).log(p)
}

fn atanh_at(t: &Iv, p: usize) -> Option<Iv> {
    let one: Iv = Iv::point(E::one());
    let two: Iv = Iv::from_int(&Int::from(2u8), p);
    Some(one.add(t, p).div(&one.sub(t, p), p).log(p)?.div(&two, p))
}

/// The sign of every number of the enclosure, `None` when it contains
/// numbers of different signs (`interval_sign`).
pub fn interval_sign(v: &Iv) -> Option<i32> {
    let zero: E = E::zero();
    if v.a > zero {
        return Some(1);
    }
    if v.b < zero {
        return Some(-1);
    }
    if v.a == zero && v.b == zero {
        return Some(0);
    }
    None
}

/// An endpoint as an exact number (`_to_expr`).
pub fn to_expr(value: &E) -> Basic {
    match value {
        E::PInf => Basic::oo(),
        E::NInf => Basic::negative_oo(),
        E::F(r) => Basic::from_rational(r.clone()),
    }
}

// -- branch and bound

/// The possible signs of an expression.
pub type Signs = BTreeSet<i32>;

/// For every variable of a box, whether its range is open at the left and
/// at the right end.
pub type Openness = Vec<(Basic, (bool, bool))>;

/// A corner: a value (or an infinity) for every variable.
pub type Corner = Vec<(Basic, Basic)>;

/// A way of finding the signs of an expression (a partial derivative).
pub type SignFinder<'a> = &'a dyn Fn(&Basic) -> PolyResult<Option<Signs>>;

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

fn plain_symbols(e: &Basic) -> Vec<Basic> {
    e.free_symbols()
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_) | Head::Dummy(..)))
        .collect()
}

fn in_box(e: &Basic, b: &[(Basic, (Basic, Basic))]) -> bool {
    plain_symbols(e).iter().all(|s| b.iter().any(|(v, _)| v == s))
}

/// `a > b` for numbers (`TypeError` when undecided).
fn greater(a: &Basic, b: &Basic) -> PolyResult<bool> {
    let d: Basic = crate::core::add::sub(a, b)?;
    is(&d, Predicate::extended_positive)
        .ok_or_else(|| PolyError::Type(format!("cannot determine truth value of {} > {}", a, b)))
}

fn sub(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    crate::core::add::sub(a, b)
}

/// Bisect the box along its widest finite direction, or cut an infinite
/// direction at a finite point (`_split`).
fn split(b: &Box) -> PolyResult<Option<Vec<Box>>> {
    let mut widest: Option<usize> = None;
    let mut width: Basic = Basic::negative_one();
    for (k, (_, (lo, hi))) in b.iter().enumerate() {
        if yes(lo, Predicate::finite) && yes(hi, Predicate::finite) {
            let w: Basic = sub(hi, lo)?;
            if greater(&w, &width)? {
                width = w;
                widest = Some(k);
            }
        }
    }
    if let Some(k) = widest {
        if greater(&width, &Basic::zero())? {
            let (lo, hi) = b[k].1.clone();
            let mid: Basic = crate::core::mul::div(&crate::core::add::add(&[lo.clone(), hi.clone()])?, &Basic::int(2))?;
            let (mut left, mut right) = (b.clone(), b.clone());
            left[k].1 = (lo, mid.clone());
            right[k].1 = (mid, hi);
            return Ok(Some(vec![left, right]));
        }
    }
    for (k, (_, (lo, hi))) in b.iter().enumerate() {
        let (lf, hf) = (yes(lo, Predicate::finite), yes(hi, Predicate::finite));
        if !(lf && hf) {
            let cut: Basic = if !lf && !hf {
                Basic::zero()
            } else if !lf {
                sub(
                    &sub(hi, &Basic::one())?,
                    &crate::functions::elementary::complexes::abs_(hi)?,
                )?
            } else {
                crate::core::add::add(&[
                    lo.clone(),
                    Basic::one(),
                    crate::functions::elementary::complexes::abs_(lo)?,
                ])?
            };
            let (mut left, mut right) = (b.clone(), b.clone());
            left[k].1 = (lo.clone(), cut.clone());
            right[k].1 = (cut, hi.clone());
            return Ok(Some(vec![left, right]));
        }
    }
    Ok(None)
}

/// The signs of `expr` on the box by branch and bound, `None` when the
/// budget of boxes is spent (`signs_on_box`).
pub fn signs_on_box(expr: &Basic, b: &Box, max_boxes: usize, weak: bool) -> PolyResult<Option<Signs>> {
    if !in_box(expr, b) {
        return Ok(None);
    }
    let mut queue: Vec<Box> = vec![b.clone()];
    let mut signs: Signs = Signs::new();
    let mut examined: usize = 0;
    while let Some(current) = queue.pop() {
        examined += 1;
        if examined > max_boxes {
            return Ok(None);
        }
        let Some(value) = evaluate(expr, &current) else {
            return Ok(None);
        };
        if let Some(s) = interval_sign(&value) {
            signs.insert(s);
            continue;
        }
        if weak && value.a >= E::zero() {
            signs.extend([0, 1]);
            continue;
        }
        if weak && value.b <= E::zero() {
            signs.extend([-1, 0]);
            continue;
        }
        let Some(halves) = split(&current)? else {
            return Ok(None);
        };
        queue.extend(halves);
    }
    Ok(Some(signs))
}

/// A set containing the values of `expr` on the box (`range_on_box`).
pub fn range_on_box(expr: &Basic, b: &Box) -> PolyResult<Option<Basic>> {
    let Some(value) = evaluate(expr, b) else {
        return Ok(None);
    };
    // an end too large or too small to be written as an exact number (the
    // OverflowError of Python's conversion of an mpmath end)
    let too_large = |end: &E| -> bool {
        match end {
            E::F(r) => {
                crate::numbers::bits(&crate::numbers::numer(r)).max(crate::numbers::bits(&crate::numbers::denom(r)))
                    > crate::error::MAX_EXACT_BITS
            }
            E::PInf | E::NInf => false,
        }
    };
    if too_large(&value.a) || too_large(&value.b) {
        return Ok(None);
    }
    let (lo, hi) = (to_expr(&value.a), to_expr(&value.b));
    if yes(&lo, Predicate::finite) && yes(&hi, Predicate::finite) && greater(&lo, &hi)? {
        return Ok(None);
    }
    Ok(Some(crate::sets::sets::interval(&lo, &hi, false, false)?))
}

/// The variables at an open end of their range at a corner of a box, and
/// whether the function is strictly monotone in one of them (`_OpenEnds`).
#[derive(Default)]
struct OpenEnds {
    variables: Vec<Basic>,
    strict: bool,
}

impl OpenEnds {
    fn push(&mut self, v: &Basic, strict: bool) {
        self.variables.push(v.clone());
        self.strict = self.strict || strict;
    }
}

/// The corners where a function monotone in every variable takes its minimum
/// and its maximum, with the variables at an open end of their range at each.
struct Corners {
    low: Corner,
    high: Corner,
    low_ends: OpenEnds,
    high_ends: OpenEnds,
}

/// A box with its open ends, and how the signs of the partial derivatives are
/// found on it.
struct Region<'a> {
    b: &'a Box,
    openness: &'a Openness,
    partial_sign: Option<SignFinder<'a>>,
    max_boxes: usize,
}

impl Region<'_> {
    /// Whether the range of `v` is open at its ends, as `openness` says.
    fn open_ends(&self, v: &Basic) -> (bool, bool) {
        self.openness
            .iter()
            .find(|(w, _)| w == v)
            .map(|(_, o)| *o)
            .unwrap_or((false, false))
    }

    /// The range of the variable `v`.
    fn range(&self, v: &Basic) -> &(Basic, Basic) {
        &self.b.iter().find(|(w, _)| w == v).expect("a variable of the box").1
    }

    /// The corners where a function monotone in every variable takes its
    /// minimum and its maximum, and the variables at an open end of their
    /// range at each (whether the extreme value is attained is decided by
    /// [`Region::unattained`]); `None` when some partial derivative has no
    /// definite sign (found with `partial_sign`, by default branch and bound
    /// accepting weak signs) (`_corners`).
    fn corners(&self, expr: &Basic) -> PolyResult<Option<Corners>> {
        let mut variables: Vec<Basic> = self.b.iter().map(|(v, _)| v.clone()).collect();
        variables.sort_by_key(crate::core::symbol::name_key);
        if variables.is_empty() || !in_box(expr, self.b) || !self.continuous(expr)? {
            return Ok(None);
        }
        let mut found: Corners = Corners {
            low: Vec::new(),
            high: Vec::new(),
            low_ends: OpenEnds::default(),
            high_ends: OpenEnds::default(),
        };
        for v in &variables {
            let (lo, hi) = self.range(v).clone();
            let (left_open, right_open) = self.open_ends(v);
            let left_open: bool = left_open || yes(&lo, Predicate::infinite);
            let right_open: bool = right_open || yes(&hi, Predicate::infinite);
            let Some(slope) = self.slope_signs(&crate::core::function::derivative(expr, v)?)? else {
                return Ok(None);
            };
            if slope.contains(&1) && slope.contains(&-1) {
                return Ok(None);
            }
            let strict: bool = !slope.contains(&0);
            let (low_at_open, high_at_open): (bool, bool) = if slope.contains(&1) {
                found.low.push((v.clone(), lo));
                found.high.push((v.clone(), hi));
                (left_open, right_open)
            } else if slope.contains(&-1) {
                found.low.push((v.clone(), hi));
                found.high.push((v.clone(), lo));
                (right_open, left_open)
            } else {
                // (constant in v: any value of its range will do)
                found.low.push((v.clone(), lo.clone()));
                found.high.push((v.clone(), lo));
                continue;
            };
            if low_at_open {
                found.low_ends.push(v, strict);
            }
            if high_at_open {
                found.high_ends.push(v, strict);
            }
        }
        Ok(Some(found))
    }

    /// Whether the extreme value of `expr`, monotone in every variable, at
    /// `corner` is not attained on the box, `ends` being the variables at an
    /// open end of their range there and whether `expr` is strictly monotone in
    /// one of them: `None` when this is not decided.
    ///
    /// The value is attained at a corner where no variable is at an open end,
    /// and not attained when the function is strictly monotone in one of the
    /// variables at an open end. Otherwise a point where it is attained can be
    /// moved, by monotonicity, to the face of the box through the corner on
    /// which the variables at the closed ends keep their values at the corner,
    /// and further, by continuity, to every segment through the corner along one
    /// of the other variables: the value is not attained when the function is
    /// strictly monotone on that face, or on such a segment, in one of the other
    /// variables, and attained when it is constant on that face. (The bug: the
    /// product of `x` in `[0, 1]` and `y` in `(-1, 0]`, whose partial
    /// derivatives vanish on the box, had the range `[-1, 0]`, although `-1 =
    /// 1*(-1)` needs `y = -1`; sympy/sympy#32183 TI8.) (`_unattained`)
    fn unattained(&self, expr: &Basic, corner: &Corner, ends: &OpenEnds) -> PolyResult<Option<bool>> {
        use crate::core::function::{derivative, xreplace_evaluated};
        use std::collections::HashMap;
        if ends.strict {
            return Ok(Some(true));
        }
        if ends.variables.is_empty() {
            return Ok(Some(false));
        }
        let face: HashMap<Basic, Basic> = corner
            .iter()
            .filter(|(v, _)| !ends.variables.contains(v))
            .cloned()
            .collect();
        if !plain_symbols(&xreplace_evaluated(expr, &face)?)
            .iter()
            .any(|s| ends.variables.contains(s))
        {
            return Ok(Some(false));
        }
        let strictly = |signs: Option<Signs>| signs.is_some_and(|s| !s.is_empty() && !s.contains(&0));
        for v in &ends.variables {
            if strictly(self.slope_signs(&xreplace_evaluated(&derivative(expr, v)?, &face)?)?) {
                return Ok(Some(true));
            }
            if corner.iter().all(|(w, c)| w == v || yes(c, Predicate::finite)) {
                let segment: HashMap<Basic, Basic> = corner.iter().filter(|(w, _)| w != v).cloned().collect();
                if strictly(self.slope_signs(&derivative(&xreplace_evaluated(expr, &segment)?, v)?)?) {
                    return Ok(Some(true));
                }
            }
        }
        Ok(None)
    }

    /// Whether the signs of `e` on the box are known and among `allowed`.
    fn signs_within(&self, e: &Basic, allowed: &[i32]) -> PolyResult<bool> {
        Ok(self
            .slope_signs(e)?
            .is_some_and(|found| !found.is_empty() && found.iter().all(|s| allowed.contains(s))))
    }

    /// Whether `expr` is real and continuous on the box without its open ends,
    /// as its nodes show: sums, products, numbers and the functions continuous
    /// on the real line (`exp`, `sin`, `atan`, `Abs`, `erf`, `Max`, ...); powers
    /// of a base which does not vanish where the exponent is a negative integer
    /// and is positive (nonnegative for a positive exponent) where it is not an
    /// integer; logarithms of positive arguments; `tan`, `cot`, `coth` and
    /// `acot` away from their poles and their jump (`acot` jumps from `-pi/2` to
    /// `pi/2` at 0); `asin`, `acos`, `acosh`, `atanh` inside their real domains.
    /// `false` for anything else (`floor`, `sign`, `arg`, ...): the derivative
    /// of a function says nothing of its jumps. (The bugs: `acot(x)` on `[-1,
    /// 1]`, whose derivative `-1/(x**2 + 1)` is negative, was taken for a
    /// decreasing function, with the range `EmptySet` and the sign of `acot(x) +
    /// y` positive for `0 <= y <= 1/10`; `tan(x)` on `[1, 2]` had the range
    /// `EmptySet`; `arg(x)`, whose derivative is 0, was taken for a constant;
    /// sympy/sympy#32183 TI10.) (`_continuous`)
    fn continuous(&self, expr: &Basic) -> PolyResult<bool> {
        const NONZERO: &[i32] = &[-1, 1];
        const POSITIVE: &[i32] = &[1];
        const NEGATIVE: &[i32] = &[-1];
        const NONNEGATIVE: &[i32] = &[0, 1];
        const NONPOSITIVE: &[i32] = &[-1, 0];
        for node in expr.preorder() {
            if node.is_symbol()
                || node.is_number_class()
                || node.is_add()
                || node.is_mul()
                || matches!(node.head(), Head::Pi | Head::Exp1)
            {
                continue;
            }
            if node.is_pow() {
                let (base, exponent): (&Basic, &Basic) = (&node.args()[0], &node.args()[1]);
                let ok: bool = match exponent.exact_value() {
                    Some(r) if exponent.is_integer_value() => {
                        !rat_is_negative(r) || self.signs_within(base, NONZERO)?
                    }
                    Some(r) if !exponent.is_float() => {
                        self.signs_within(base, if rat_is_negative(r) { POSITIVE } else { NONNEGATIVE })?
                    }
                    _ => self.signs_within(base, POSITIVE)?,
                };
                if !ok {
                    return Ok(false);
                }
                continue;
            }
            let Head::Function(f) = node.head() else {
                return Ok(false);
            };
            let Some(argument) = node.args().first() else {
                return Ok(false);
            };
            let above = || sub(argument, &Basic::one());
            let below = || crate::core::add::add(&[argument.clone(), Basic::one()]);
            let ok: bool = match f {
                Function::Exp
                | Function::Sin
                | Function::Cos
                | Function::Atan
                | Function::Sinh
                | Function::Cosh
                | Function::Tanh
                | Function::Asinh
                | Function::Abs
                | Function::Erf
                | Function::Erfc
                | Function::Erfi
                | Function::FresnelS
                | Function::FresnelC
                | Function::Max
                | Function::Min => true,
                Function::Log => self.signs_within(argument, POSITIVE)?,
                // (the nodes, which do not evaluate)
                Function::Tan => self.signs_within(
                    &Basic::new(Head::Function(Function::Cos), vec![argument.clone()]),
                    NONZERO,
                )?,
                Function::Cot => self.signs_within(
                    &Basic::new(Head::Function(Function::Sin), vec![argument.clone()]),
                    NONZERO,
                )?,
                Function::Coth | Function::Acot => self.signs_within(argument, NONZERO)?,
                Function::Asin | Function::Acos => {
                    self.signs_within(&above()?, NONPOSITIVE)? && self.signs_within(&below()?, NONNEGATIVE)?
                }
                Function::Acosh => self.signs_within(&above()?, NONNEGATIVE)?,
                Function::Atanh => self.signs_within(&above()?, NEGATIVE)? && self.signs_within(&below()?, POSITIVE)?,
                _ => false,
            };
            if !ok {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The signs of a partial derivative on the box: by `partial_sign` when it
    /// is given; otherwise, for a derivative of one variable, by isolation on
    /// the range of that variable without its open ends (`y` is negative on `-2
    /// <= y < 0`, which no closed box shows), and by branch and bound accepting
    /// weak signs (`_slope_signs`).
    fn slope_signs(&self, slope: &Basic) -> PolyResult<Option<Signs>> {
        if let Some(finder) = self.partial_sign {
            return finder(slope);
        }
        let inner: Vec<Basic> = plain_symbols(slope);
        if let [w] = inner.as_slice() {
            let (lo, hi) = self.range(w);
            let (left_open, right_open) = self.open_ends(w);
            if yes(lo, Predicate::finite) && yes(hi, Predicate::finite) {
                let piece: Basic = crate::sets::sets::interval_node(lo, hi, left_open, right_open);
                let found: Option<Signs> = isolate_signs(slope, w, &piece, self.max_boxes)?;
                if found.is_some() {
                    return Ok(found);
                }
            }
        }
        signs_on_box(slope, self.b, self.max_boxes, true)
    }
}

/// The exact range of `expr` on the box when it is monotone in every
/// variable: the interval between its values at two corners, open at an
/// unattained end (`None` when whether an end is attained is not decided)
/// (`monotone_range`).
pub fn monotone_range(
    expr: &Basic,
    b: &Box,
    openness: &Openness,
    partial_sign: Option<SignFinder>,
    max_boxes: usize,
) -> PolyResult<Option<Basic>> {
    let region: Region = Region {
        b,
        openness,
        partial_sign,
        max_boxes,
    };
    let Some(corners) = region.corners(expr)? else {
        return Ok(None);
    };
    let (Some(low), Some(high)) = (
        corner_value(expr, &corners.low, Some(b))?,
        corner_value(expr, &corners.high, Some(b))?,
    ) else {
        return Ok(None);
    };
    if is(&low, Predicate::real) == Some(false) || is(&high, Predicate::real) == Some(false) {
        return Ok(None);
    }
    let left_open: Option<bool> = if yes(&low, Predicate::finite) {
        region.unattained(expr, &corners.low, &corners.low_ends)?
    } else {
        Some(true)
    };
    let right_open: Option<bool> = if yes(&high, Predicate::finite) {
        region.unattained(expr, &corners.high, &corners.high_ends)?
    } else {
        Some(true)
    };
    let (Some(left_open), Some(right_open)) = (left_open, right_open) else {
        return Ok(None);
    };
    crate::sets::sets::interval(&low, &high, left_open, right_open).map(Some)
}

/// The signs of `expr` on the box when it is monotone in every variable: its
/// extreme values are taken at two corners (limits at infinite ones),
/// unattained when the function is strictly monotone in a variable whose range
/// is open there, or on the face or a segment of the box through the corner
/// (`corner_signs`).
pub fn corner_signs(
    expr: &Basic,
    b: &Box,
    openness: &Openness,
    partial_sign: Option<SignFinder>,
    max_boxes: usize,
) -> PolyResult<Option<Signs>> {
    let region: Region = Region {
        b,
        openness,
        partial_sign,
        max_boxes,
    };
    let Some(corners) = region.corners(expr)? else {
        return Ok(None);
    };
    let Some(low_value) = corner_value(expr, &corners.low, Some(b))? else {
        return Ok(None);
    };
    let Some(low) = super::analysis::certified_sign(&low_value)? else {
        return Ok(None);
    };
    if low == 1 || (low == 0 && region.unattained(expr, &corners.low, &corners.low_ends)? == Some(true)) {
        return Ok(Some([1].into_iter().collect()));
    }
    let Some(high_value) = corner_value(expr, &corners.high, Some(b))? else {
        return Ok(None);
    };
    let Some(high) = super::analysis::certified_sign(&high_value)? else {
        return Ok(None);
    };
    if high == -1 || (high == 0 && region.unattained(expr, &corners.high, &corners.high_ends)? == Some(true)) {
        return Ok(Some([-1].into_iter().collect()));
    }
    let mut signs: Signs = Signs::new();
    if low < 0 {
        signs.insert(-1);
    }
    if high > 0 {
        signs.insert(1);
    }
    if low <= 0 && 0 <= high {
        signs.insert(0);
    }
    Ok(Some(signs))
}

fn dummy_like(w: &Basic, assumptions: &[(Predicate, bool)]) -> Basic {
    let name: String = match w.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => w.to_string(),
    };
    crate::core::symbol::Dummy::new(&name, assumptions).0
}

/// The value of `expr` at a corner: the finite coordinates substituted,
/// the infinite ones taken as limits one at a time (`corner_value`).
pub fn corner_value(expr: &Basic, corner: &Corner, b: Option<&Box>) -> PolyResult<Option<Basic>> {
    let finite: std::collections::HashMap<Basic, Basic> = corner
        .iter()
        .filter(|(_, c)| yes(c, Predicate::finite))
        .map(|(v, c)| (v.clone(), c.clone()))
        .collect();
    let mut value: Basic = crate::core::function::xreplace_evaluated(expr, &finite)?;
    let mut infinite: Vec<Basic> = corner
        .iter()
        .map(|(v, _)| v.clone())
        .filter(|v| !finite.contains_key(v))
        .collect();
    infinite.sort_by_key(|v| v.to_string());
    for (i, v) in infinite.iter().enumerate() {
        let c: Basic = corner.iter().find(|(w, _)| w == v).expect("a coordinate").1.clone();
        let direction: &str = if matches!(c.head(), Head::Infinity) { "-" } else { "+" };
        let mut signed: Vec<(Basic, Basic)> = Vec::new();
        for w in &infinite[i + 1..] {
            if let Some(bx) = b {
                if let Some((_, (lo, hi))) = bx.iter().find(|(s, _)| s == w) {
                    let d: Basic = if yes(lo, Predicate::nonnegative) {
                        dummy_like(w, &[(Predicate::real, true), (Predicate::positive, true)])
                    } else if yes(hi, Predicate::nonpositive) {
                        dummy_like(w, &[(Predicate::real, true), (Predicate::negative, true)])
                    } else {
                        dummy_like(w, &[(Predicate::real, true)])
                    };
                    signed.push((w.clone(), d));
                }
            }
        }
        let forth: std::collections::HashMap<Basic, Basic> = signed.iter().cloned().collect();
        let current: Basic = crate::core::function::xreplace_evaluated(&value, &forth)?;
        let Some(found) = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
            crate::core::limits::limit(&current, v, &c, direction)
        })?
        else {
            return Ok(None);
        };
        let back: std::collections::HashMap<Basic, Basic> =
            signed.iter().map(|(w, d)| (d.clone(), w.clone())).collect();
        value = crate::core::function::xreplace_evaluated(&found, &back)?;
    }
    Ok(if plain_symbols(&value).is_empty() {
        Some(value)
    } else {
        None
    })
}

/// The signs of a continuous `f` on an interval by bisection with interval
/// arithmetic (`isolate_signs`).
pub fn isolate_signs(f: &Basic, x: &Basic, piece: &Basic, max_boxes: usize) -> PolyResult<Option<Signs>> {
    let derivative: Basic = crate::core::function::derivative(f, x)?;
    let (a, b) = (piece.args()[0].clone(), piece.args()[1].clone());
    let left_open: bool = matches!(piece.args()[2].head(), Head::BooleanTrue);
    let right_open: bool = matches!(piece.args()[3].head(), Head::BooleanTrue);
    let mut queue: Vec<(Basic, Basic)> = vec![(a.clone(), b.clone())];
    let mut signs: Signs = Signs::new();
    let mut examined: usize = 0;
    while let Some((lo, hi)) = queue.pop() {
        examined += 1;
        if examined > max_boxes {
            return Ok(None);
        }
        let bx: Box = vec![(x.clone(), (lo.clone(), hi.clone()))];
        let Some(value) = evaluate(f, &bx) else { return Ok(None) };
        if let Some(s) = interval_sign(&value) {
            signs.insert(s);
            continue;
        }
        if yes(&lo, Predicate::finite) && yes(&hi, Predicate::finite) {
            let slope: Option<Iv> = evaluate(&derivative, &bx);
            if slope
                .as_ref()
                .is_some_and(|sl| !matches!(interval_sign(sl), None | Some(0)))
            {
                let left = super::analysis::certified_sign(&crate::core::subs::subs(f, x, &lo)?)?;
                let right = super::analysis::certified_sign(&crate::core::subs::subs(f, x, &hi)?)?;
                let (Some(left), Some(right)) = (left, right) else {
                    return Ok(None);
                };
                if left == right {
                    signs.insert(left);
                    continue;
                }
                if left == 0 {
                    if !(lo == a && left_open) {
                        signs.insert(0);
                    }
                    signs.insert(right);
                } else if right == 0 {
                    if !(hi == b && right_open) {
                        signs.insert(0);
                    }
                    signs.insert(left);
                } else {
                    signs.extend([left, 0, right]);
                }
                continue;
            }
        }
        let Some(halves) = split(&bx)? else { return Ok(None) };
        queue.extend(halves.into_iter().map(|h| h[0].1.clone()));
    }
    Ok(Some(signs))
}
