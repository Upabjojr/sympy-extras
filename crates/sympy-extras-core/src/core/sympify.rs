//! `sympify`, ported from `sympy_extras.core.sympify`: the conversion of
//! the values a caller may give (nodes, integers, fractions, booleans,
//! floats, strings, sequences, mappings) to the expression tree. Python's
//! dynamic argument is the typed [`Sympifiable`]; the foreign objects of the
//! bridge do not exist here.

use crate::core::basic::{Basic, Head};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};

/// What `sympify` accepts.
#[derive(Debug, Clone)]
pub enum Sympifiable {
    Basic(Basic),
    Integer(Int),
    Fraction(Rat),
    Bool(bool),
    /// a Python float
    Float(f64),
    Str(String),
    Sequence(Vec<Sympifiable>),
    Mapping(Vec<(Sympifiable, Sympifiable)>),
}

/// `SympifyError`, a `ValueError`.
fn sympify_error(message: String) -> PolyError {
    PolyError::Value(format!("SympifyError: {}", message))
}

/// What the parser refused (`ParseUnsupported`), another error as it is.
fn refusal(error: PolyError) -> PolyResult<String> {
    match error {
        PolyError::Value(message) => match message.strip_prefix("ParseUnsupported: ") {
            Some(reason) => Ok(reason.to_string()),
            None => Err(PolyError::Value(message)),
        },
        other => Err(other),
    }
}

/// The node of a Python float: exact at 53 bits; an infinite float is the
/// infinity of its sign and nan is nan.
pub fn from_f64(v: f64) -> PolyResult<Basic> {
    if v.is_nan() {
        return Ok(Basic::nan());
    }
    if v.is_infinite() {
        return if v > 0.0 {
            Ok(Basic::oo())
        } else {
            crate::core::mul::neg(&Basic::oo())
        };
    }
    // the value is mantissa*2**exponent
    let bits: u64 = v.to_bits();
    let biased: i64 = ((bits >> 52) & 0x7ff) as i64;
    let fraction: u64 = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent): (u64, i64) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), biased - 1075)
    };
    let magnitude: Int = Int::from(mantissa);
    let signed: Int = if v.is_sign_negative() { -magnitude } else { magnitude };
    let power: Int = Int::from(2).pow(exponent.unsigned_abs() as usize);
    let value: Rat = if exponent >= 0 {
        crate::numbers::rat_from_int(&(signed * power))
    } else {
        crate::numbers::rat_from_int(&signed) / crate::numbers::rat_from_int(&power)
    };
    Ok(Basic::float(&value, 53))
}

/// The number of significant digits of a decimal number
/// (`_significant_digits`).
fn significant_digits(text: &str) -> usize {
    let mantissa: &str = text.split(['e', 'E']).next().unwrap_or("");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    digits.trim_start_matches('0').len()
}

/// `Float(text)` of a decimal number: the precision of its digits, 15 at
/// least.
pub fn float_from_str(text: &str) -> PolyResult<Basic> {
    let malformed = || PolyError::Value(format!("could not convert string to float: {:?}", text));
    let (mantissa, exponent): (&str, i64) = match text.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i64>().map_err(|_| malformed())?),
        None => (text, 0),
    };
    let (whole, decimals): (&str, &str) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits: String = format!("{}{}", whole, decimals);
    let value: Int = digits.parse::<Int>().map_err(|_| malformed())?;
    let scale: i64 = exponent - decimals.len() as i64;
    crate::error::check_exact_size(
        &(Int::from(exponent.unsigned_abs()) * Int::from(10) / Int::from(3)),
        &format!("the float {}", text.chars().take(40).collect::<String>()),
    )?;
    let power: Int = Int::from(10).pow(scale.unsigned_abs() as usize);
    let exact: Rat = if scale >= 0 {
        crate::numbers::rat_from_int(&(value * power))
    } else {
        crate::numbers::rat_from_int(&value) / crate::numbers::rat_from_int(&power)
    };
    let prec: u32 = crate::core::float::dps_to_prec(significant_digits(text).max(15) as i64);
    Ok(Basic::float(&exact, prec))
}

/// `a` as a node of the expression tree (`sympify`).
pub fn sympify(a: &Sympifiable) -> PolyResult<Basic> {
    match a {
        Sympifiable::Basic(b) => Ok(b.clone()),
        Sympifiable::Bool(v) => Ok(crate::core::logic::boolean(*v)),
        Sympifiable::Integer(n) => Ok(Basic::integer(n.clone())),
        Sympifiable::Fraction(q) => Ok(Basic::from_rational(q.clone())),
        Sympifiable::Float(v) => from_f64(*v),
        Sympifiable::Str(text) => {
            let evaluate: bool = crate::core::parameters::evaluate();
            let reason: String = match crate::core::parsing::parse(text, evaluate) {
                Ok(e) => return Ok(e),
                Err(error) => refusal(error)?,
            };
            // no expression: a Boolean formula ('y ^ x', which Xor(y, x) prints)
            match crate::core::parsing::parse_boolean(text, evaluate) {
                Ok(e) => Ok(e),
                // outside the native grammar: no foreign parser in the Rust core
                Err(error) => {
                    refusal(error)?;
                    Err(sympify_error(format!("cannot parse {:?}: {}", text, reason)))
                }
            }
        }
        Sympifiable::Sequence(items) => Ok(Basic::new(
            Head::Tuple,
            items.iter().map(sympify).collect::<PolyResult<Vec<Basic>>>()?,
        )),
        Sympifiable::Mapping(items) => {
            let mut pairs: Vec<(Basic, Basic)> = Vec::new();
            for (k, v) in items {
                pairs.push((sympify(k)?, sympify(v)?));
            }
            Ok(crate::core::containers::dict_node(&pairs))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions() {
        let s = |a: Sympifiable| sympify(&a).map(|b| b.to_string());
        assert_eq!(s(Sympifiable::Integer(Int::from(2))).unwrap(), "2");
        assert_eq!(s(Sympifiable::Fraction(crate::numbers::rat(1, 2))).unwrap(), "1/2");
        assert_eq!(s(Sympifiable::Bool(true)).unwrap(), "True");
        assert_eq!(s(Sympifiable::Str("x**2 + 1".to_string())).unwrap(), "x**2 + 1");
        assert_eq!(
            s(Sympifiable::Sequence(vec![
                Sympifiable::Integer(Int::from(1)),
                Sympifiable::Str("y".to_string())
            ]))
            .unwrap(),
            "(1, y)"
        );
        assert_eq!(s(Sympifiable::Float(2.5)).unwrap(), "2.50000000000000");
        assert_eq!(s(Sympifiable::Float(f64::NEG_INFINITY)).unwrap(), "-oo");
        assert_eq!(s(Sympifiable::Str("y ^ x".to_string())).unwrap(), "x ^ y");
        assert_eq!(
            s(Sympifiable::Mapping(vec![(
                Sympifiable::Str("x".to_string()),
                Sympifiable::Integer(Int::from(1))
            )]))
            .unwrap(),
            "{x: 1}"
        );
        assert!(
            matches!(s(Sympifiable::Str("x @ y".to_string())), Err(PolyError::Value(m)) if m.starts_with("SympifyError"))
        );
    }
}
