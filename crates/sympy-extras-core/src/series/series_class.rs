//! The base of the series, ported from `sympy_extras.series.series_class`
//! (SymPy's `SeriesBase`): an expression whose terms are indexed by the
//! integers of an interval `start, start + 1, ..., stop`, with `term`, the
//! iteration over the terms and their slicing. The Python class is a trait
//! here: an implementer gives `start`, `stop`, `length` and `eval_term`.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::is_true;
use crate::error::{value_error, PolyError, PolyResult};

/// `(b - a).is_extended_positive is True` (`_less`).
fn less(a: &Basic, b: &Basic) -> PolyResult<bool> {
    Ok(is_true(&crate::core::add::sub(b, a)?, Predicate::extended_positive))
}

/// The index of a term, a negative one counted from the end of a finite
/// sequence; `IndexError` outside it, and for a negative index of an infinite
/// sequence (`from_the_end`).
pub fn from_the_end(index: i64, length: &Basic) -> PolyResult<i64> {
    if index >= 0 {
        return Ok(index);
    }
    match integer_length(length) {
        Some(size) if index + size >= 0 => Ok(index + size),
        _ => Err(PolyError::Index(format!("Index {} out of bounds", index))),
    }
}

/// The length as a number, `None` when it is no integer.
fn integer_length(length: &Basic) -> Option<i64> {
    match (length.head(), length.as_rational()) {
        (
            Head::Rational {
                integer_class: true, ..
            },
            Some(v),
        ) => i64::try_from(v.numerator()).ok(),
        _ => None,
    }
}

/// The indices of the slice `start:stop:step` of a sequence of `length`
/// terms, the negative bounds counted from its end, as those of a Python
/// list (SymPy gives `[]` for `[1:-1]` and `[::-1]`); a bound past the end is
/// kept, and raises `IndexError` with the term (`slice_indices`).
pub fn slice_indices(
    start: Option<i64>,
    stop: Option<i64>,
    step: Option<i64>,
    length: &Basic,
) -> PolyResult<impl Iterator<Item = i64>> {
    let size: Option<i64> = integer_length(length);
    let step: i64 = step.unwrap_or(1);
    let bound = |given: Option<i64>, default: Option<i64>| -> PolyResult<i64> {
        let Some(value) = given else {
            return default.ok_or_else(|| value_error("an infinite sequence needs the end of the slice".to_string()));
        };
        if value >= 0 {
            return Ok(value);
        }
        let Some(size) = size else {
            return Err(value_error(format!(
                "a negative index needs the length of the sequence, not {}",
                length
            )));
        };
        Ok((value + size).max(if step > 0 { 0 } else { -1 }))
    };
    let (first, end): (i64, i64) = if step > 0 {
        (bound(start, Some(0))?, bound(stop, size)?)
    } else {
        (bound(start, size.map(|n| n - 1))?, bound(stop, Some(-1))?)
    };
    if step == 0 {
        return Err(value_error("range() arg 3 must not be zero".to_string()));
    }
    Ok(
        std::iter::successors(Some(first), move |i| i.checked_add(step)).take_while(move |i| {
            if step > 0 {
                *i < end
            } else {
                *i > end
            }
        }),
    )
}

/// A series (`SeriesBase`).
pub trait SeriesBase {
    /// The first point of the series (included).
    fn start(&self) -> PolyResult<Basic>;

    /// The last point of the series (included).
    fn stop(&self) -> PolyResult<Basic>;

    /// The number of terms (`oo` for an infinite series).
    fn length(&self) -> PolyResult<Basic>;

    /// The term at a point in the range (`_eval_term`).
    fn eval_term(&self, pt: &Basic) -> PolyResult<Basic>;

    /// The bound variables.
    fn variables(&self) -> Vec<Basic> {
        Vec::new()
    }

    /// The term at the point `pt`; `IndexError` outside the range.
    fn term(&self, pt: &Basic) -> PolyResult<Basic> {
        let (start, stop) = (self.start()?, self.stop()?);
        if less(pt, &start)? || less(&stop, pt)? {
            return Err(PolyError::Index(format!(
                "Index {} out of bounds ({}, {})",
                pt, start, stop
            )));
        }
        self.eval_term(pt)
    }

    /// The `i`-th point: from the start, or back from the stop when the
    /// series starts at `-oo` (`_ith_point`).
    fn ith_point(&self, i: i64) -> PolyResult<Basic> {
        let start: Basic = self.start()?;
        let offset: Basic = Basic::int(i);
        if matches!(start.head(), Head::NegativeInfinity) {
            return crate::core::add::sub(&self.stop()?, &offset);
        }
        crate::core::add::add(&[start, offset])
    }

    /// The number of terms as a bound, `None` for an infinite series
    /// (`_length_bound`).
    fn length_bound(&self) -> PolyResult<Option<i64>> {
        let length: Basic = self.length()?;
        if matches!(length.head(), Head::Infinity) {
            return Ok(None);
        }
        if let (
            Head::Rational {
                integer_class: true, ..
            },
            Some(v),
        ) = (length.head(), length.as_rational())
        {
            return i64::try_from(v.numerator())
                .map(Some)
                .map_err(|_| value_error(format!("the length {} is too large", length)));
        }
        Err(value_error(format!("the length of the series {} is not known", length)))
    }

    /// The `index`-th term, a negative index counted from the end of a
    /// finite series (`__getitem__` with an integer).
    fn item(&self, index: i64) -> PolyResult<Basic> {
        let index: i64 = if index < 0 {
            from_the_end(index, &self.length()?)?
        } else {
            index
        };
        self.term(&self.ith_point(index)?)
    }

    /// The terms of a slice `start:stop:step` (`__getitem__` with a slice;
    /// the stop may be left out for a finite series), see [`slice_indices`].
    fn slice(&self, start: Option<i64>, stop: Option<i64>, step: Option<i64>) -> PolyResult<Vec<Basic>> {
        slice_indices(start, stop, step, &self.length()?)?
            .map(|i| self.term(&self.ith_point(i)?))
            .collect()
    }

    /// The first `count` terms, at most the length (`__iter__`).
    fn first_terms(&self, count: usize) -> PolyResult<Vec<Basic>> {
        let bound: Option<i64> = self.length_bound()?;
        let mut terms: Vec<Basic> = Vec::new();
        let mut i: i64 = 0;
        while (terms.len() < count) && bound.map_or(true, |b| i < b) {
            terms.push(self.item(i)?);
            i += 1;
        }
        Ok(terms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The squares `k**2` for `k` from `start` to `stop`.
    struct Squares {
        start: Basic,
        stop: Basic,
    }

    impl SeriesBase for Squares {
        fn start(&self) -> PolyResult<Basic> {
            Ok(self.start.clone())
        }

        fn stop(&self) -> PolyResult<Basic> {
            Ok(self.stop.clone())
        }

        fn length(&self) -> PolyResult<Basic> {
            if matches!(self.stop.head(), Head::Infinity) || matches!(self.start.head(), Head::NegativeInfinity) {
                return Ok(Basic::oo());
            }
            crate::core::add::add(&[crate::core::add::sub(&self.stop, &self.start)?, Basic::one()])
        }

        fn eval_term(&self, pt: &Basic) -> PolyResult<Basic> {
            crate::core::power::pow(pt, &Basic::int(2))
        }
    }

    fn shown(v: &[Basic]) -> Vec<String> {
        v.iter().map(|e| e.to_string()).collect()
    }

    #[test]
    fn finite_and_infinite() {
        let s = Squares {
            start: Basic::int(-2),
            stop: Basic::int(3),
        };
        assert_eq!(
            shown(&s.slice(None, None, None).unwrap()),
            ["4", "1", "0", "1", "4", "9"]
        );
        assert_eq!(shown(&s.slice(Some(1), Some(5), Some(2)).unwrap()), ["1", "1"]);
        assert_eq!(
            shown(&s.slice(None, None, Some(-1)).unwrap()),
            ["9", "4", "1", "0", "1", "4"]
        );
        assert_eq!(shown(&s.slice(Some(1), Some(-1), None).unwrap()), ["1", "0", "1", "4"]);
        assert_eq!(s.item(-1).unwrap().to_string(), "9");
        assert!(matches!(s.item(-7), Err(PolyError::Index(_))));
        assert_eq!(s.item(5).unwrap().to_string(), "9");
        assert!(matches!(s.item(6), Err(PolyError::Index(_))));
        assert!(matches!(s.term(&Basic::int(-3)), Err(PolyError::Index(_))));
        let back = Squares {
            start: Basic::negative_oo(),
            stop: Basic::int(0),
        };
        assert_eq!(shown(&back.first_terms(3).unwrap()), ["0", "1", "4"]);
        assert!(back.slice(None, None, None).is_err());
        let up = Squares {
            start: Basic::int(1),
            stop: Basic::oo(),
        };
        assert_eq!(shown(&up.slice(None, Some(3), None).unwrap()), ["1", "4", "9"]);
    }
}
