//! Port of the `nsimplify` part of `sympy_extras/simplify/simplify.py`:
//! a simple exact expression whose value is a number, by mpmath's
//! `identify` (`crate::identification::identify`) at 30 digits and the
//! Python's reader of its formulas (`_FormulaParser`); the floats of an
//! expression made rational (`_real_to_rational`).

// PORTED FROM SYMPY: sympy/simplify/simplify.py:nsimplify, _real_to_rational (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::add::add;
use crate::core::basic::{Basic, Head};
use crate::core::evalf::{parts, Real};
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::error::{PolyError, PolyResult};
use crate::numbers::*;

type R = PolyResult<Basic>;

/// What the Python raises as `ValueError` inside `nsimplify` (a formula
/// not read, nothing identified): the caller falls back.
struct Unidentified;

/// A recursive-descent reader of the formulas `identify` returns
/// (numbers, `+ - * / **`, parentheses, `sqrt`, `exp`, `log` and the names
/// of the given constants) (`_FormulaParser`).
struct FormulaParser<'a> {
    text: Vec<char>,
    pos: usize,
    names: &'a HashMap<String, Basic>,
}

impl<'a> FormulaParser<'a> {
    fn new(text: &str, names: &'a HashMap<String, Basic>) -> FormulaParser<'a> {
        FormulaParser {
            text: text.chars().filter(|c| *c != ' ').collect(),
            pos: 0,
            names,
        }
    }

    fn parse(&mut self) -> PolyResult<Result<Basic, Unidentified>> {
        let e = match self.expression()? {
            Ok(e) => e,
            Err(u) => return Ok(Err(u)),
        };
        if self.pos != self.text.len() {
            return Ok(Err(Unidentified));
        }
        Ok(Ok(e))
    }

    fn peek(&self, token: &str) -> bool {
        let t: Vec<char> = token.chars().collect();
        self.text.len() >= self.pos + t.len() && self.text[self.pos..self.pos + t.len()] == t[..]
    }

    fn take(&mut self, token: &str) -> bool {
        if self.peek(token) {
            self.pos += token.chars().count();
            return true;
        }
        false
    }

    fn expression(&mut self) -> PolyResult<Result<Basic, Unidentified>> {
        let mut result: Basic = match self.term()? {
            Ok(t) => t,
            Err(u) => return Ok(Err(u)),
        };
        loop {
            if self.take("+") {
                let t = match self.term()? {
                    Ok(t) => t,
                    Err(u) => return Ok(Err(u)),
                };
                result = add(&[result, t])?;
            } else if self.peek("-") {
                self.pos += 1;
                let t = match self.term()? {
                    Ok(t) => t,
                    Err(u) => return Ok(Err(u)),
                };
                result = add(&[result, mul(&[Basic::negative_one(), t])?])?;
            } else {
                return Ok(Ok(result));
            }
        }
    }

    fn term(&mut self) -> PolyResult<Result<Basic, Unidentified>> {
        let mut result: Basic = match self.factor()? {
            Ok(f) => f,
            Err(u) => return Ok(Err(u)),
        };
        loop {
            if self.peek("**") {
                return Ok(Ok(result));
            }
            if self.take("*") {
                let f = match self.factor()? {
                    Ok(f) => f,
                    Err(u) => return Ok(Err(u)),
                };
                result = mul(&[result, f])?;
            } else if self.take("/") {
                let f = match self.factor()? {
                    Ok(f) => f,
                    Err(u) => return Ok(Err(u)),
                };
                result = mul(&[result, pow(&f, &Basic::negative_one())?])?;
            } else {
                return Ok(Ok(result));
            }
        }
    }

    fn factor(&mut self) -> PolyResult<Result<Basic, Unidentified>> {
        if self.take("-") {
            let f = match self.factor()? {
                Ok(f) => f,
                Err(u) => return Ok(Err(u)),
            };
            return Ok(Ok(mul(&[Basic::negative_one(), f])?));
        }
        if self.take("+") {
            return self.factor();
        }
        let base: Basic = match self.atom()? {
            Ok(b) => b,
            Err(u) => return Ok(Err(u)),
        };
        if self.take("**") {
            let exponent = match self.factor()? {
                Ok(f) => f,
                Err(u) => return Ok(Err(u)),
            };
            return Ok(Ok(pow(&base, &exponent)?));
        }
        Ok(Ok(base))
    }

    fn atom(&mut self) -> PolyResult<Result<Basic, Unidentified>> {
        if self.take("(") {
            let e = match self.expression()? {
                Ok(e) => e,
                Err(u) => return Ok(Err(u)),
            };
            if !self.take(")") {
                return Ok(Err(Unidentified));
            }
            return Ok(Ok(e));
        }
        let start: usize = self.pos;
        while self.pos < self.text.len() && (self.text[self.pos].is_ascii_digit() || self.text[self.pos] == '.') {
            self.pos += 1;
        }
        if self.pos > start {
            let digits: String = self.text[start..self.pos].iter().collect();
            return Ok(match decimal_fraction(&digits) {
                Some(v) => Ok(Basic::from_rational(v)),
                None => Err(Unidentified),
            });
        }
        while self.pos < self.text.len() && (self.text[self.pos].is_alphanumeric() || self.text[self.pos] == '_') {
            self.pos += 1;
        }
        let name: String = self.text[start..self.pos].iter().collect();
        if name.is_empty() {
            return Ok(Err(Unidentified));
        }
        if matches!(name.as_str(), "sqrt" | "exp" | "log") && self.take("(") {
            let argument = match self.expression()? {
                Ok(e) => e,
                Err(u) => return Ok(Err(u)),
            };
            if !self.take(")") {
                return Ok(Err(Unidentified));
            }
            use crate::functions::elementary::exponential::{exp, log};
            return Ok(Ok(match name.as_str() {
                "sqrt" => pow(&argument, &Basic::half())?,
                "exp" => exp(&argument)?,
                _ => log(&argument)?,
            }));
        }
        Ok(match self.names.get(&name) {
            Some(v) => Ok(v.clone()),
            None => Err(Unidentified),
        })
    }
}

/// Python's `Fraction(text)` of a decimal number (digits, a point, an
/// exponent `e±n`), `None` for another text.
fn decimal_fraction(text: &str) -> Option<Rat> {
    let (mantissa, exponent): (&str, i64) = match text.find(['e', 'E']) {
        Some(i) => (&text[..i], text[i + 1..].parse::<i64>().ok()?),
        None => (text, 0),
    };
    let (negative, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mantissa.strip_prefix('+').unwrap_or(mantissa)),
    };
    let (whole, fraction) = match mantissa.find('.') {
        Some(i) => (&mantissa[..i], &mantissa[i + 1..]),
        None => (mantissa, ""),
    };
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    if !whole.chars().chain(fraction.chars()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    let digits: String = format!("{}{}", whole, fraction);
    let n: Int = digits.parse::<Int>().ok()?;
    let shift: i64 = exponent - fraction.len() as i64;
    let ten: Int = Int::from(10u8);
    let value: Rat = if shift >= 0 {
        Rat::from(n * ten.pow(shift as usize))
    } else {
        rat_from_parts(n, ten.pow((-shift) as usize))
    };
    Some(if negative { -value } else { value })
}

/// Python's `Fraction.limit_denominator(max_denominator)`.
fn limit_denominator(value: &Rat, max_denominator: &Int) -> Rat {
    let (p, q) = (numer(value), denom(value));
    if q <= *max_denominator {
        return value.clone();
    }
    let (mut p0, mut q0, mut p1, mut q1) = (Int::ZERO, Int::ONE, Int::ONE, Int::ZERO);
    let (mut n, mut d) = (p, q);
    loop {
        let a: Int = div_floor(&n, &d);
        let q2: Int = &q0 + &a * &q1;
        if q2 > *max_denominator {
            break;
        }
        let p2: Int = &p0 + &a * &p1;
        p0 = std::mem::replace(&mut p1, p2);
        q0 = std::mem::replace(&mut q1, q2);
        let r: Int = &n - &a * &d;
        n = std::mem::replace(&mut d, r);
    }
    let k: Int = div_floor(&(max_denominator - &q0), &q1);
    let bound1: Rat = rat_from_parts(&p0 + &k * &p1, &q0 + &k * &q1);
    let bound2: Rat = rat_from_parts(p1, q1);
    let distance = |b: &Rat| -> Rat {
        let d: Rat = b - value;
        if rat_is_negative(&d) {
            -d
        } else {
            d
        }
    };
    if distance(&bound2) <= distance(&bound1) {
        bound2
    } else {
        bound1
    }
}

fn float_atoms(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        if node.is_float() && !found.contains(&node) {
            found.push(node);
        }
    }
    found
}

fn float_value(e: &Basic) -> Option<(Rat, u32)> {
    match e.head() {
        Head::Float { value, prec } => Some((value.clone(), *prec)),
        _ => None,
    }
}

fn is_zero_number(e: &Basic) -> bool {
    e.is_number_class() && e.as_rational().is_some_and(|v| v.is_zero())
        || float_value(e).is_some_and(|(v, _)| v.is_zero())
}

/// `_to_mpf(x, bprec)`: a rational or a float as a binary float of `bprec`
/// bits, another number by its value; `None` when it is not real.
fn to_mpf(x: &Basic, bprec: usize) -> Option<Real> {
    let exact: Option<Rat> = match x.head() {
        Head::Float { value, .. } => Some(value.clone()),
        _ => x.as_rational().cloned(),
    };
    if let Some(v) = exact {
        return Some(crate::core::evalf::real_rat(&v, bprec));
    }
    let value = crate::core::evalf::numeric_value(x, bprec + 10)?;
    let (re, im) = parts(&value);
    if im != Real::ZERO {
        return None;
    }
    Some(re.with_precision(bprec).value())
}

/// A simple exact expression whose value is `expr` (`nsimplify`): a
/// rational, or a combination of radicals and the `constants` found by
/// mpmath's `identify` at 30 digits; the floats of a symbolic expression
/// made rational.
pub fn nsimplify(
    expr: &Basic,
    constants: &[Basic],
    tolerance: Option<f64>,
    full: bool,
    rational: Option<bool>,
    rational_conversion: &str,
) -> R {
    let e: &Basic = expr;
    if e.as_rational().is_some_and(|v| denom(v) == Int::ONE) && !e.is_float() {
        return Ok(e.clone());
    }
    if matches!(e.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(e.clone());
    }
    if rational == Some(true) || !e.free_symbols().is_empty() {
        return real_to_rational(e, tolerance, rational_conversion);
    }
    let tol: f64 = match tolerance {
        Some(t) => t,
        None => {
            let mut dps: Vec<i64> = vec![15];
            for f in float_atoms(e) {
                if let Some((_, p)) = float_value(&f) {
                    dps.push(crate::core::float::prec_to_dps(p));
                }
            }
            10f64.powf(-(*dps.iter().min().expect("15") as f64))
        }
    };
    let prec_dps: usize = 30;
    let bprec: usize = (prec_dps as f64 * 3.33) as usize;
    let mut names: HashMap<String, Basic> = HashMap::new();
    names.insert("pi".to_string(), Basic::pi());
    names.insert("E".to_string(), Basic::e());
    let mut constants_dict: Vec<(String, Real)> = Vec::new();
    for c in constants {
        let name: String = c.to_string();
        let Some(v) = to_mpf(c, bprec) else {
            return Err(PolyError::Value(format!("a real number is expected, got {}", c)));
        };
        names.insert(name.clone(), c.clone());
        constants_dict.retain(|(n, _)| *n != name);
        constants_dict.push((name, v));
    }
    let wp: usize = crate::numeric::dps_to_prec(prec_dps);
    let Some(value) = crate::core::evalf::numeric_value(e, wp) else {
        return Ok(e.clone());
    };
    let (re_v, im_v) = parts(&value);
    let chop_bound: Rat = rat_from_parts(Int::ONE, Int::from(10u8).pow(prec_dps));
    let as_part = |v: &Real| -> Basic {
        let exact: Rat = crate::assumptions::ivarith::real_to_rat(&v.clone().with_precision(wp).value());
        let magnitude: Rat = if rat_is_negative(&exact) {
            -exact.clone()
        } else {
            exact.clone()
        };
        if exact.is_zero() || magnitude < chop_bound {
            Basic::zero()
        } else {
            Basic::float(&exact, wp as u32)
        }
    };
    let (re, im) = (as_part(&re_v), as_part(&im_v));
    let nsimplify_real = |x: &Basic| -> PolyResult<Result<Basic, Unidentified>> {
        let Some(xv) = to_mpf(x, bprec) else {
            return Ok(Err(Unidentified));
        };
        if !(tolerance.is_some_and(|t| t != 0.0) || full) {
            let one: Real = crate::core::evalf::real_int(&Int::ONE, 53);
            // (a relation 0*x + 1 = 0 at 15 digits, for a number beyond
            // 10**15, is no fraction: Rational(-1, 0) raised
            // ZeroDivisionError on nsimplify(exp(300)), where SymPy keeps the
            // number)
            if let Some(rat) = crate::identification::pslq(&[xv.clone(), one], 53, 1000, 100).filter(|rat| rat[0] != 0)
            {
                let (a, b) = (rat[0], rat[1]);
                return Ok(Ok(if a != 1 && a != -1 {
                    Basic::from_rational(rat_from_parts(Int::from(-b), Int::from(a)))
                } else {
                    Basic::int(-b * a)
                }));
            }
        }
        let t: Real = Real::try_from(tol).map_err(|_| PolyError::Value("a finite tolerance".to_string()))?;
        let found: Vec<String> = crate::identification::identify(&xv, &constants_dict, Some(&t), 1000, full, wp);
        let Some(text) = found.first() else {
            return Ok(Err(Unidentified));
        };
        let result: Basic = match FormulaParser::new(text, &names).parse()? {
            Ok(r) => r,
            Err(u) => return Ok(Err(u)),
        };
        if !is_zero_number(x) && is_zero_number(&result) {
            return Ok(Err(Unidentified));
        }
        if crate::core::expr::is(&result, crate::core::assumptions::Predicate::finite) == Some(false) {
            return Ok(Err(Unidentified));
        }
        Ok(Ok(result))
    };
    let mut parts_found: Vec<Basic> = vec![re.clone(), im.clone()];
    for part in parts_found.iter_mut() {
        if is_zero_number(part) {
            continue;
        }
        match nsimplify_real(part)? {
            Ok(v) => *part = v,
            Err(Unidentified) => {
                if rational.is_none() {
                    return real_to_rational(e, None, rational_conversion);
                }
                return Ok(e.clone());
            }
        }
    }
    let rv: Basic = add(&[
        parts_found[0].clone(),
        mul(&[parts_found[1].clone(), Basic::imaginary_unit()])?,
    ])?;
    if rv != *e || rational == Some(false) {
        return Ok(rv);
    }
    real_to_rational(e, None, rational_conversion)
}

/// The floats of `expr` replaced by rationals (`_real_to_rational`): by
/// `nsimplify` of each, in base 10 when that fails, or exactly.
pub fn real_to_rational(expr: &Basic, tolerance: Option<f64>, rational_conversion: &str) -> R {
    let reduce_num: Option<Int> = match tolerance {
        Some(t) if t < 1.0 => Some(Int::from((1.0 / t).ceil() as i64)),
        _ => None,
    };
    let mut reps: HashMap<Basic, Basic> = HashMap::new();
    for fl in float_atoms(expr) {
        let Some((value, _)) = float_value(&fl) else {
            continue;
        };
        let r: Basic = if let Some(limit) = &reduce_num {
            Basic::from_rational(limit_denominator(&value, limit))
        } else if let Some(t) = tolerance.filter(|t| *t >= 1.0 && denom(&value) != Int::ONE) {
            let v: f64 = rat_to_f64(&value);
            let scaled: f64 = t * python_round(v / t);
            let exact: Rat = f64_to_rat(scaled)?;
            Basic::from_rational(limit_denominator(&exact, &Int::from(t as i64)))
        } else if rational_conversion == "exact" {
            Basic::from_rational(value.clone())
        } else if rational_conversion != "base10" {
            return Err(PolyError::Value(
                "rational_conversion must be 'base10' or 'exact'".to_string(),
            ));
        } else {
            let r: Basic = nsimplify(&fl, &[], None, false, Some(false), "base10")?;
            if !value.is_zero() && is_zero_number(&r) {
                Basic::from_rational(value.clone())
            } else if r.as_rational().is_none() || r.is_float() {
                if !value.is_zero() {
                    let magnitude: Rat = if rat_is_negative(&value) {
                        -value.clone()
                    } else {
                        value.clone()
                    };
                    let exponent: i64 = rat_to_f64(&magnitude).log10() as i64;
                    let d: Rat = if exponent >= 0 {
                        Rat::from(Int::from(10u8).pow(exponent as usize))
                    } else {
                        Rat::ONE / Rat::from(Int::from(10u8).pow((-exponent) as usize))
                    };
                    let shown: Rat = crate::core::float::round_to_prec(&(magnitude / d.clone()), 53);
                    let text: String = crate::core::float::float_str(&shown, 53);
                    let Some(digits) = decimal_fraction(&text) else {
                        return Err(PolyError::Value(format!("the digits of {}", text)));
                    };
                    let signed: Rat = if rat_is_negative(&value) {
                        -(digits * d)
                    } else {
                        digits * d
                    };
                    Basic::from_rational(signed)
                } else {
                    Basic::zero()
                }
            } else {
                r
            }
        };
        reps.insert(fl, r);
    }
    if reps.is_empty() {
        return Ok(expr.clone());
    }
    crate::core::function::xreplace_evaluated(expr, &reps)
}

fn rat_to_f64(v: &Rat) -> f64 {
    crate::core::evalf::real_rat(v, 64).to_f64().value()
}

fn f64_to_rat(v: f64) -> PolyResult<Rat> {
    let r: Real = Real::try_from(v).map_err(|_| PolyError::Value("a finite float".to_string()))?;
    Ok(crate::assumptions::ivarith::real_to_rat(&r))
}

/// Python's `round` of a float: half to even.
fn python_round(v: f64) -> f64 {
    let r: f64 = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}
