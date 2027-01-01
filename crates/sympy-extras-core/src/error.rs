//! The errors of the algorithms: the Python exceptions which depend on the
//! data.

use std::fmt;

/// An error of a computation, named after the Python exception it stands
/// for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolyError {
    /// `ZeroDivisionError`: a division by zero.
    ZeroDivision(String),
    /// `ValueError`: a division which is not exact, an element which is not
    /// a unit, a conversion without an exact image, an invalid argument.
    Value(String),
    /// `polyerrors.HeuristicGCDFailed`: no evaluation point gave the gcd.
    HeuristicGCDFailed(String),
    /// `ArithmeticError`: an internal invariant of an exact computation
    /// failed (a bug, not a property of the data).
    Arithmetic(String),
    /// `NotImplementedError`: a case which needs a part of the Python core
    /// which is not ported yet (a function class, `Float`, `Order`).
    NotImplemented(String),
    /// `TypeError`: an operation on the wrong kind of object (a comparison
    /// of non-real numbers, a boolean where an expression is expected).
    Type(String),
    /// `RecursionError`: what Python's code runs into without end (the
    /// sum of accumulation bounds and `zoo`).
    Recursion(String),
    /// `IndexError`: an index out of its range (the index of a root).
    Index(String),
    /// `core.coreerrors.PoleError`: a series asked at a pole it cannot
    /// handle.
    Pole(String),
    /// One of the exceptions of `polys.polyerrors` (`PolynomialError`,
    /// `GeneratorsNeeded`, `CoercionFailed`, ...).
    Polys(PolysErrorKind, String),
    /// `_timeout.TimeLimitExceeded`: a time limit of [`crate::timeout`]
    /// expired (a `BaseException` in Python: only the `attempt` whose limit
    /// it is catches it).
    TimeLimit(String),
}

/// The classes of `polys.polyerrors` which the ported code raises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolysErrorKind {
    PolynomialError,
    GeneratorsError,
    GeneratorsNeeded,
    CoercionFailed,
    ExactQuotientFailed,
    OperationNotSupported,
    NotInvertible,
    NotAlgebraic,
    /// `polys.cad.lifting.NotWellOriented`, a `PolynomialError`.
    NotWellOriented,
    /// `OptionError` (an extension which cannot be adjoined).
    OptionError,
    /// An operation on expressions without generators (`div(4, 2)`).
    ComputationFailed,
    /// A division which cannot proceed.
    PolynomialDivisionFailed,
}

impl PolysErrorKind {
    /// The name of the Python class.
    pub fn name(self) -> &'static str {
        match self {
            PolysErrorKind::PolynomialError => "PolynomialError",
            PolysErrorKind::GeneratorsError => "GeneratorsError",
            PolysErrorKind::GeneratorsNeeded => "GeneratorsNeeded",
            PolysErrorKind::CoercionFailed => "CoercionFailed",
            PolysErrorKind::ExactQuotientFailed => "ExactQuotientFailed",
            PolysErrorKind::OperationNotSupported => "OperationNotSupported",
            PolysErrorKind::NotInvertible => "NotInvertible",
            PolysErrorKind::NotAlgebraic => "NotAlgebraic",
            PolysErrorKind::NotWellOriented => "NotWellOriented",
            PolysErrorKind::OptionError => "OptionError",
            PolysErrorKind::ComputationFailed => "ComputationFailed",
            PolysErrorKind::PolynomialDivisionFailed => "PolynomialDivisionFailed",
        }
    }
}

/// The exception `kind(message)` of `polys.polyerrors`.
pub fn polys_error(kind: PolysErrorKind, message: String) -> PolyError {
    PolyError::Polys(kind, message)
}

/// The result of a computation which may fail.
pub type PolyResult<T> = Result<T, PolyError>;

impl fmt::Display for PolyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PolyError::ZeroDivision(message) => write!(f, "{}", message),
            PolyError::Value(message) => write!(f, "{}", message),
            PolyError::HeuristicGCDFailed(message) => write!(f, "{}", message),
            PolyError::Arithmetic(message) => write!(f, "{}", without_marker(message)),
            PolyError::Polys(_, message) => write!(f, "{}", message),
            PolyError::Type(message) => write!(f, "{}", without_marker(message)),
            PolyError::Recursion(message) => write!(f, "{}", message),
            PolyError::Index(message) => write!(f, "{}", message),
            PolyError::Pole(message) => write!(f, "{}", message),
            PolyError::NotImplemented(message) => write!(f, "{}", without_marker(message)),
            PolyError::TimeLimit(message) => write!(f, "{}", message),
        }
    }
}

impl std::error::Error for PolyError {}

/// `ZeroDivisionError(message)`.
pub fn zero_division(message: &str) -> PolyError {
    PolyError::ZeroDivision(message.to_string())
}

/// `ValueError(message)`.
pub fn value_error(message: String) -> PolyError {
    PolyError::Value(message)
}

/// `ArithmeticError(message)`.
pub fn arithmetic_error(message: String) -> PolyError {
    PolyError::Arithmetic(message)
}

/// `NotImplementedError(message)`: a part of the Python core not ported yet.
/// The beginning of the messages of [`not_ported`].
pub const NOT_PORTED_PREFIX: &str = "not ported";

/// The marker of an `UnknownSignError` (a `NotImplementedError` of the
/// Python core: a limit or an expansion depends on the sign of an
/// expression with symbols which their assumptions do not decide), left
/// out of the printed message.
pub const UNKNOWN_SIGN_MARKER: &str = "\u{1}unknown sign\u{1}";

/// An `UnknownSignError`.
pub fn unknown_sign(message: String) -> PolyError {
    PolyError::NotImplemented(format!("{}{}", UNKNOWN_SIGN_MARKER, message))
}

/// Whether the error is an `UnknownSignError`.
pub fn is_unknown_sign(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(UNKNOWN_SIGN_MARKER))
}

/// The marker of a `NoLeadingTerm` (a `NotImplementedError` of the Python
/// core: Gruntz's algorithm found no leading term `c*w**e` in the most rapidly
/// varying `w`, the coefficient still depends on `w`: a bounded oscillation
/// such as `floor(1/w)*w`; `limit` leaves the limit unevaluated), left out of
/// the printed message.
pub const NO_LEADING_TERM_MARKER: &str = "\u{1}no leading term\u{1}";

/// A `NoLeadingTerm`.
pub fn no_leading_term(message: String) -> PolyError {
    PolyError::NotImplemented(format!("{}{}", NO_LEADING_TERM_MARKER, message))
}

/// Whether the error is a `NoLeadingTerm`.
pub fn is_no_leading_term(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(NO_LEADING_TERM_MARKER))
}

/// The message of a `NotImplementedError` as Python prints it.
pub fn without_marker(message: &str) -> &str {
    message
        .strip_prefix(UNKNOWN_SIGN_MARKER)
        .or_else(|| message.strip_prefix(NO_LEADING_TERM_MARKER))
        .or_else(|| message.strip_prefix(OVERFLOW_MARKER))
        .or_else(|| message.strip_prefix(NON_REAL_MARKER))
        .unwrap_or(message)
}

/// The marker of an `OverflowError` (an `ArithmeticError` in Python: every
/// handler of `ArithmeticError` catches it, as every match on
/// [`PolyError::Arithmetic`] does here), left out of the printed message.
pub const OVERFLOW_MARKER: &str = "\u{1}overflow\u{1}";

/// An `OverflowError`.
pub fn overflow(message: String) -> PolyError {
    PolyError::Arithmetic(format!("{}{}", OVERFLOW_MARKER, message))
}

/// Whether `e` is an `OverflowError` ([`overflow`]).
pub fn is_overflow(e: &PolyError) -> bool {
    matches!(e, PolyError::Arithmetic(m) if m.starts_with(OVERFLOW_MARKER))
}

/// The marker of a `NonRealComparison` (`core.basic`, a `TypeError`: every
/// match on [`PolyError::Type`] catches it), left out of the printed
/// message.
pub const NON_REAL_MARKER: &str = "\u{1}non-real comparison\u{1}";

/// A `NonRealComparison`: the `TypeError` of an inequality between numbers
/// which are not real (`I > 1`), told apart for the connectives and the
/// sets, which read such a relation as one which does not hold where
/// another argument decides them.
pub fn non_real_comparison(message: String) -> PolyError {
    PolyError::Type(format!("{}{}", NON_REAL_MARKER, message))
}

/// Whether `e` is a `NonRealComparison` ([`non_real_comparison`]).
pub fn is_non_real_comparison(e: &PolyError) -> bool {
    matches!(e, PolyError::Type(m) if m.starts_with(NON_REAL_MARKER))
}

/// The size, in bits, of the largest exact number made from a floating
/// point value or by a power of numbers, 16 MB (`numbers.MAX_EXACT_BITS`).
pub const MAX_EXACT_BITS: u64 = 1 << 27;

/// `OverflowError` when an exact number of about `bits` bits is about to
/// be built, `what` saying from what (`numbers.check_exact_size`). The
/// numbers of the core are exact: `3**(10**10)` is 2 GB of digits, which
/// no time limit interrupts while it is computed.
pub fn check_exact_size(bits: &crate::numbers::Int, what: &str) -> PolyResult<()> {
    if *bits > crate::numbers::Int::from(MAX_EXACT_BITS) {
        return Err(overflow(format!(
            "{} is an exact number of about {} bits, more than the {} bits allowed",
            what, bits, MAX_EXACT_BITS
        )));
    }
    Ok(())
}

pub fn not_ported(message: &str) -> PolyError {
    PolyError::NotImplemented(format!("not ported to the Rust core yet: {}", message))
}

/// A `PoleError`.
pub fn pole_error(message: &str) -> PolyError {
    PolyError::Pole(message.to_string())
}
