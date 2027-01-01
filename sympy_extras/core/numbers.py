"""Numbers: integers, rationals, floating point numbers, the constants.

The classes are ``Integer``, ``Rational`` (with ``Integer`` a subclass, as
in SymPy) and ``Float`` (``RealNumber`` is an alias), plus the infinities
``oo``, ``-oo``, ``zoo`` and ``nan``, the constants ``pi``, ``E``,
``EulerGamma``, ``Catalan``, ``GoldenRatio``, ``TribonacciConstant`` and
the imaginary unit ``I``; :class:`AlgebraicNumber` represents an element
of a number field as a polynomial in a root; :func:`comp` compares two
numbers approximately and :func:`seterr` makes a division by zero raise.

A ``Rational`` is stored in lowest terms with a positive denominator, so
``Rational(2, 4)`` is ``1/2``; this is a representation, not an
evaluation, and ``Rational(2, 1)`` is a ``Rational`` instance, equal to
``Integer(2)`` (the evaluating functions always return an ``Integer`` for
an integral value). A ``Float`` holds its value exactly as a dyadic
rational together with its precision in bits, which is what a binary
floating point number is; its printing and the transcendental operations
go through mpmath.

The arithmetic of numbers (``number_add``, ``number_mul``) is written here;
powers of numbers are in :mod:`sympy_extras.core.power` because they can
produce non-numbers (``sqrt(8)`` is ``2*sqrt(2)``).

References
==========

.. [1] SymPy Development Team, *SymPy documentation: Numbers*,
       https://docs.sympy.org/latest/modules/core.html#module-sympy.core.numbers
.. [2] F. Johansson et al., *mpmath: a Python library for
       arbitrary-precision floating-point arithmetic*, http://mpmath.org/
       (the representation of a float as mantissa and exponent).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd
from typing import Final, Iterable, Optional, Union

import mpmath

from ._precision import working_precision
from .basic import Basic, NodePrinter, register_singleton
from .expr import AtomicExpr, Expr, ExprLike, PolyLike, to_expr
from .sorting import ClassKey, CompareItem, SortKey
from .symbol import Symbol

__all__ = ['Number', 'Rational', 'Integer', 'Float', 'RealNumber', 'Infinity', 'NegativeInfinity',
    'ComplexInfinity', 'NaN', 'NumberSymbol', 'Pi', 'Exp1', 'EulerGammaType', 'CatalanType',
    'GoldenRatioType', 'TribonacciConstantType', 'ImaginaryUnit', 'AlgebraicNumber', 'pi', 'E',
    'EulerGamma', 'Catalan', 'GoldenRatio', 'TribonacciConstant', 'I', 'oo', 'zoo', 'nan',
    'number_from_fraction', 'number_add', 'number_mul', 'FloatLike', 'dps_to_prec', 'prec_to_dps',
    'comp', 'seterr', 'MAX_EXACT_BITS', 'check_exact_size', 'mpf_to_fraction']

#: what ``Float`` accepts
FloatLike = Union[int, float, str, Fraction, 'Rational', 'Float']


def dps_to_prec(dps: int) -> int:
    """The number of bits for ``dps`` decimal digits (mpmath's rule)."""
    return max(1, int(round((dps + 1) * 3.3219280948873626)))


def prec_to_dps(prec: int) -> int:
    """The number of decimal digits of ``prec`` bits (mpmath's rule)."""
    return max(1, int(round(prec / 3.3219280948873626) - 1))


class Number(AtomicExpr):
    """The base class of the numbers.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Rational, Float
    >>> Integer(2) + Rational(1, 2)
    5/2
    >>> Rational(1, 2) + Float(0.5)
    1.00000000000000
    """

    __slots__ = ()

    is_Number = True

    @classmethod
    def class_key(cls) -> ClassKey:
        return (1, 0, 'Number')

    def _compute_sort_key(self) -> SortKey:
        return (self.class_key(), (0, ()), (), self.sort_value())

    def sort_value(self) -> Fraction:
        """The value used to order numbers (``0`` for the infinities)."""
        return Fraction(0)

    def as_coeff_Mul(self, rational: bool = False) -> tuple[Number, Expr]:
        return (self, Integer(1))

    def as_coeff_Add(self) -> tuple[Number, Expr]:
        return (self, Integer(0))

    def number_add(self, other: Number) -> Number:
        """``self + other`` as a number."""
        return number_add(self, other)

    def number_mul(self, other: Number) -> Number:
        """``self * other`` as a number."""
        return number_mul(self, other)

    @property
    def is_finite_number(self) -> bool:
        """Whether the number is a rational or a float."""
        return isinstance(self, (Rational, Float))

    def exact_value(self) -> Optional[Fraction]:
        """The value of a rational or a float, ``None`` for the others."""
        return None

    def _sign(self) -> int:
        """``-1``, ``0`` or ``1``; ``0`` for the non-real numbers."""
        return 0

    def __bool__(self) -> bool:
        return True


class Rational(Number):
    """A rational number ``p/q`` in lowest terms.

    Examples
    ========

    >>> from sympy_extras.core import Rational
    >>> Rational(2, 4)
    1/2
    >>> Rational(2, 4).p, Rational(2, 4).q
    (1, 2)
    >>> Rational(3, 1) == 3
    True
    """

    __slots__ = ('p', 'q')

    is_Rational = True

    def __new__(cls, p: int, q: int = 1) -> 'Rational':
        # a rational with the denominator 1 is an ``Integer``, as in SymPy
        # (the bug: ``Rational(-3, 1)`` was a ``Rational`` which was not an
        # ``Integer`` instance, and hyperexpand failed an assertion on it);
        # the class only: ``__init__`` still checks and stores the values
        if cls is Rational and q != 0 and p % q == 0:
            return object.__new__(Integer)
        return object.__new__(cls)

    def __getnewargs__(self) -> tuple[int, int]:
        # unpickling calls ``__new__`` with the stored values
        return (self.p, self.q)

    def __init__(self, p: int, q: int = 1) -> None:
        if q == 0:
            raise ZeroDivisionError("Rational(%s, 0)" % (p,))
        if q < 0:
            p, q = -p, -q
        if q != 1:
            g = gcd(p, q)
            if g > 1:
                p, q = p // g, q // g
        self.p: Final[int] = p
        self.q: Final[int] = q
        Basic.__init__(self)

    def _compute_hash(self) -> int:
        # the hash of the Python number with the same value
        return hash(self.p) if self.q == 1 else hash(Fraction(self.p, self.q))

    def _hashable_content(self) -> tuple[Basic, ...]:
        return ()

    def _compare_name(self) -> str:
        if self.q == 1:
            return {0: 'Zero', 1: 'One', -1: 'NegativeOne'}.get(self.p, 'Integer')
        return 'Half' if (self.p, self.q) == (1, 2) else 'Rational'

    def _compare_content(self) -> tuple[CompareItem, ...]:
        return (self.p, self.q)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Rational):
            return self.p == other.p and self.q == other.q
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            return Fraction(self.p, self.q) == other
        if isinstance(other, Basic):
            return False
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    @property
    def is_Integer(self) -> bool:
        return self.q == 1

    def __str__(self) -> str:
        if self.q == 1:
            return str(self.p)
        return '%d/%d' % (self.p, self.q)

    def _sympystr(self, printer: NodePrinter) -> str:
        return str(self)

    def sort_value(self) -> Fraction:
        return Fraction(self.p, self.q)

    def exact_value(self) -> Optional[Fraction]:
        return Fraction(self.p, self.q)

    def as_fraction(self) -> Fraction:
        """The value as a Python :class:`~fractions.Fraction`."""
        return Fraction(self.p, self.q)

    def _sign(self) -> int:
        return (self.p > 0) - (self.p < 0)

    def primitive(self) -> tuple[Number, Expr]:
        # SymPy: the content of a rational is its absolute value, the rest its sign
        if self.p == 0:
            return (Integer(1), self)
        return (Rational(abs(self.p), self.q), Integer(1 if self.p > 0 else -1))

    def as_numer_denom(self) -> tuple[Expr, Expr]:
        return (Integer(self.p), Integer(self.q))

    def as_content_primitive(self, radical: bool = False, clear: bool = True) -> tuple[Number, Expr]:
        if self.p == 0:
            return (Integer(1), self)
        # an integer content is an Integer (Rational(2, 1) was returned, and
        # factor_terms(a*x**2) then had the exponent Rational(2, 1))
        return (number_from_fraction(Fraction(abs(self.p), self.q)), Integer(-1 if self.p < 0 else 1))

    def __int__(self) -> int:
        return int(Fraction(self.p, self.q))

    def __float__(self) -> float:
        return self.p / self.q


class Integer(Rational):
    """An integer.

    Examples
    ========

    >>> from sympy_extras.core import Integer
    >>> Integer(2)**10
    1024
    >>> Integer(7)/2
    7/2
    """

    __slots__ = ()

    def __init__(self, p: int, q: int = 1) -> None:
        # ``q`` only for ``Rational(p, q)`` whose value is an integer
        # (``Rational.__new__`` makes an ``Integer`` and Python then calls
        # this method with both arguments)
        if q == 0 or p % q != 0:
            raise ValueError("Integer(%s, %s) is not an integer" % (p, q))
        Rational.__init__(self, p, q)

    @property
    def is_Integer(self) -> bool:
        return True

    def __index__(self) -> int:
        return self.p


def number_from_fraction(value: Fraction) -> Rational:
    """The ``Integer`` or ``Rational`` with the value of a fraction."""
    if value.denominator == 1:
        return Integer(value.numerator)
    return Rational(value.numerator, value.denominator)


def _round_to_prec(value: Fraction, prec: int) -> Fraction:
    """``value`` rounded to ``prec`` significant bits (round half to even)."""
    if value == 0:
        return value
    sign = -1 if value < 0 else 1
    p, q = abs(value.numerator), value.denominator
    # 2**(e) <= p/q < 2**(e + 1)
    e = p.bit_length() - q.bit_length()
    if (p << max(0, -e)) < (q << max(0, e)):
        e -= 1
    shift = prec - 1 - e
    if shift >= 0:
        num, den = p << shift, q
    else:
        num, den = p, q << (-shift)
    mantissa, remainder = divmod(num, den)
    twice = 2 * remainder
    if twice > den or (twice == den and mantissa % 2 == 1):
        mantissa += 1
    # (by a shift: Fraction(2)**n squares its way up to a power of two)
    result = Fraction(mantissa << -shift) if shift <= 0 else Fraction(mantissa, 1 << shift)
    return sign * result


#: the size, in bits, of the largest exact number made from a floating
#: point value or by a power of numbers (16 MB)
MAX_EXACT_BITS: Final[int] = 1 << 27


def check_exact_size(bits: int, what: str) -> None:
    """``OverflowError`` when an exact number of about ``bits`` bits is
    about to be built (``what`` says from what).

    The numbers of the core are exact: a float is a dyadic rational, the
    value of ``exp(10**10)`` to 15 digits one of 14 thousand million
    bits. Python builds such an integer (and multiplies, divides and
    compares it afterwards) inside single calls which take hours and
    gigabytes, and which no time limit interrupts: a limit is an
    exception raised by a signal handler between two instructions of
    the interpreter. A number above :data:`MAX_EXACT_BITS` is refused
    instead (the numerical value of the expression, an ``mpmath``
    number, is not concerned:
    :func:`~sympy_extras.core.evalf.numeric_value`).

    >>> from sympy_extras.core.numbers import check_exact_size
    >>> check_exact_size(1000, 'a power')
    >>> check_exact_size(10**10, 'a power')
    Traceback (most recent call last):
    ...
    OverflowError: a power is an exact number of about 10000000000 bits, more than the 134217728 bits allowed
    """
    if bits > MAX_EXACT_BITS:
        raise OverflowError('%s is an exact number of about %d bits, more than the %d bits allowed'
                            % (what, bits, MAX_EXACT_BITS))


def _decimal_exponent(text: str) -> int:
    """The exponent written in a decimal number (``-300`` in
    ``'1.5e-300'``), 0 without one or when it is not a number."""
    parts = text.strip().lower().split('e')
    if len(parts) != 2:
        return 0
    try:
        return int(parts[1])
    except ValueError:
        return 0


def _significant_digits(text: str) -> int:
    mantissa = text.strip().lower().split('e')[0].lstrip('+-').replace('.', '').lstrip('0')
    return len(mantissa)


def _without_separators(text: str) -> str:
    """``text`` without the underscores which separate its digits, where
    Python's ``float`` accepts them (``'1.2_5'``; ``ValueError`` for
    ``'1__2'`` or ``'1._5'``): mpmath counted each underscore after the
    point as a digit, so that ``Float('1.2_5', 5)`` was ``0.125``, and
    failed on ``'1.5_0'`` (sympy/sympy#32168 EF1)."""
    if '_' not in text:
        return text
    float(text)
    return text.replace('_', '')


class Float(Number):
    """A floating point number of a given precision.

    The value is stored exactly (a dyadic rational) with the precision in
    bits; ``dps`` is the number of decimal digits.

    Examples
    ========

    >>> from sympy_extras.core import Float
    >>> Float(2.5)
    2.50000000000000
    >>> Float('0.1', 30)
    0.100000000000000000000000000000
    >>> Float(2.5) + 1
    3.50000000000000
    """

    __slots__ = ('_value', '_prec')

    is_Float = True

    def __init__(self, value: FloatLike, dps: Optional[int] = None, precision: Optional[int] = None) -> None:
        if isinstance(value, str):
            value = _without_separators(value)
        if precision is not None:
            if precision < 1:
                # (mpmath's rounding to 0 bits or fewer did not return:
                # sympy/sympy#32168 EF10)
                raise ValueError('the precision of a float is a positive number of bits, not %s' % (precision,))
            prec = precision
        elif dps is not None:
            prec = dps_to_prec(dps)
        elif isinstance(value, Float):
            prec = value._prec
        elif isinstance(value, str):
            prec = dps_to_prec(max(15, _significant_digits(value)))
        else:
            prec = 53
        if isinstance(value, Float):
            exact = value._value
        elif isinstance(value, Rational):
            exact = value.as_fraction()
        elif isinstance(value, str):
            # (before mpmath reads it: 10**exponent is computed there)
            check_exact_size(abs(_decimal_exponent(value))*10//3, 'the float %s' % (value[:40],))
            with working_precision(prec):
                exact = _mpf_to_fraction(mpmath.mpf(value))
        elif isinstance(value, bool):
            exact = Fraction(int(value))
        else:
            exact = Fraction(value)
            # (Python integers: a NumPy integer is kept by Fraction, and has
            # no bit_length, sympy/sympy#32168 EF17)
            exact = Fraction(int(exact.numerator), int(exact.denominator))
        self._value: Final[Fraction] = _round_to_prec(exact, prec)
        self._prec: Final[int] = prec
        Basic.__init__(self)

    def _compute_hash(self) -> int:
        return hash(self._value)

    def _hashable_content(self) -> tuple[Basic, ...]:
        return ()

    def _compare_content(self) -> tuple[CompareItem, ...]:
        # SymPy compares the sign, the mantissa and the exponent: the
        # negative floats sort after the positive ones
        return (int(self._value < 0), abs(self._value), self._prec)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Float):
            return self._value == other._value
        if isinstance(other, float):
            return self._value == Fraction(other)
        if isinstance(other, Basic):
            return False
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    @property
    def precision(self) -> int:
        """The precision in bits."""
        return self._prec

    @property
    def dps(self) -> int:
        """The precision in decimal digits."""
        return prec_to_dps(self._prec)

    def as_fraction(self) -> Fraction:
        """The exact value as a Python :class:`~fractions.Fraction`."""
        return self._value

    def exact_value(self) -> Optional[Fraction]:
        return self._value

    def sort_value(self) -> Fraction:
        return self._value

    def _sign(self) -> int:
        return (self._value > 0) - (self._value < 0)

    def __str__(self) -> str:
        with working_precision(self._prec):
            v = fraction_to_mpf(self._value)
            return str(mpmath.nstr(v, self.dps, strip_zeros=False))

    def repr_str(self) -> str:
        """The digits SymPy's ``srepr`` shows (``'0.10000000000000001'`` at 53 bits)."""
        from mpmath.libmp import repr_dps
        with working_precision(self._prec):
            return mpmath.nstr(fraction_to_mpf(self._value), repr_dps(self._prec))

    def short_str(self) -> str:
        """The value without trailing zeros, as printed inside an expression."""
        with working_precision(self._prec):
            v = fraction_to_mpf(self._value)
            return str(mpmath.nstr(v, self.dps))

    def _sympystr(self, printer: NodePrinter) -> str:
        return str(self)

    def __float__(self) -> float:
        return float(self._value)

    def __int__(self) -> int:
        return int(self._value)

    def as_numer_denom(self) -> tuple[Expr, Expr]:
        return (self, Integer(1))


def fraction_to_mpf(value: Fraction) -> mpmath.mpf:
    """``value`` as an mpmath float at the working precision. A dyadic
    value (the value of a :class:`Float`) is built from its mantissa and
    exponent: mpmath converts an integer of millions of bits (the
    denominator of ``1e-1000000``) in about a minute."""
    numerator, denominator = value.numerator, value.denominator
    if numerator == 0:
        return mpmath.mpf(0)
    if denominator & (denominator - 1) == 0:
        zeros = (numerator & -numerator).bit_length() - 1
        return mpmath.ldexp(mpmath.mpf(numerator >> zeros), zeros - (denominator.bit_length() - 1))
    return mpmath.mpf(numerator) / denominator


def _mpf_to_fraction(x: mpmath.mpf) -> Fraction:
    """The exact value of an mpmath float; ``OverflowError`` for an
    infinity or a ``nan`` (they were 0: ``N(elliptic_f(2, 1))``, which is
    infinite, printed ``0.0``) and for a value whose exact form is above :data:`MAX_EXACT_BITS` (:func:`check_exact_size`:
    ``exp(10**10)`` evaluated to 15 digits was an integer of 1.8 GB,
    built by squarings which took hours and which no time limit could
    interrupt)."""
    sign, man, exp, _ = x._mpf_
    mantissa, exponent = int(man), int(exp)
    if mantissa == 0:
        if exponent != 0:
            raise OverflowError("%s has no exact value" % (x,))
        return Fraction(0)
    check_exact_size(abs(exponent), 'a floating point number with the binary exponent %d' % (exponent,))
    # (by a shift: Fraction(2)**n squares its way up to the power of two)
    value = Fraction(mantissa << exponent) if exponent >= 0 else Fraction(mantissa, 1 << -exponent)
    return -value if int(sign) else value


def _float_from_fraction(value: Fraction, prec: int) -> Number:
    """The float result of an operation on floats; zero is the exact ``0``,
    as SymPy's ``Float._new`` makes it (``0*2.5`` and ``2.5 - 2.5`` are
    ``0``)."""
    if value == 0:
        return Integer(0)
    return Float(number_from_fraction(value), precision=prec)


class Infinity(Number):
    """Positive infinity, ``oo``."""

    __slots__ = ()

    def __init__(self) -> None:
        Basic.__init__(self)

    def _sort_name(self) -> str:
        return 'oo'

    def __str__(self) -> str:
        return 'oo'

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'oo'

    def _sign(self) -> int:
        return 1

    def __float__(self) -> float:
        return float('inf')


class NegativeInfinity(Number):
    """Negative infinity, ``-oo``."""

    __slots__ = ()

    def __init__(self) -> None:
        Basic.__init__(self)

    def _sort_name(self) -> str:
        return '-oo'

    def __str__(self) -> str:
        return '-oo'

    def _subs(self, old: Basic, new: Basic) -> Basic:
        """``-oo`` is ``-1*oo``: replacing ``oo`` replaces it too, in every
        part of an expression (``(f(oo) - oo).subs(oo, y)`` was
        ``f(y) - oo``, half substituted: sympy/sympy#31279, A5)."""
        if isinstance(old, Infinity) and isinstance(new, Expr):
            from .mul import neg
            return neg(new)
        return Number._subs(self, old, new)

    def _sympystr(self, printer: NodePrinter) -> str:
        return '-oo'

    def _sign(self) -> int:
        return -1

    def as_coeff_Mul(self, rational: bool = False) -> tuple[Number, Expr]:
        return (Integer(-1), oo)

    def __float__(self) -> float:
        return float('-inf')


class ComplexInfinity(Number):
    """The point at infinity of the Riemann sphere, ``zoo``."""

    __slots__ = ()

    def __init__(self) -> None:
        Basic.__init__(self)

    def _sort_name(self) -> str:
        return 'zoo'

    def __str__(self) -> str:
        return 'zoo'

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'zoo'


class NaN(Number):
    """Not a number, the result of ``oo - oo``."""

    __slots__ = ()

    def __init__(self) -> None:
        Basic.__init__(self)

    def _sort_name(self) -> str:
        return 'nan'

    def __str__(self) -> str:
        return 'nan'

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'nan'

    def __float__(self) -> float:
        return float('nan')


class NumberSymbol(AtomicExpr):
    """A named real constant such as ``pi`` and ``E``."""

    __slots__ = ()

    is_NumberSymbol = True

    def __init__(self) -> None:
        Basic.__init__(self)

    def _hashable_content(self) -> tuple[Basic, ...]:
        return ()

    @property
    def name(self) -> str:
        return 'constant'

    def __str__(self) -> str:
        return self.name

    def _sympystr(self, printer: NodePrinter) -> str:
        return self.name

    def __float__(self) -> float:
        from .evalf import to_float
        return to_float(self)

    def exact_value(self) -> Optional[Fraction]:
        return None


class Pi(NumberSymbol):
    """The constant pi."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return 'pi'


class Exp1(NumberSymbol):
    """The base of the natural logarithm, ``E``."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return 'E'


class EulerGammaType(NumberSymbol):
    """The Euler–Mascheroni constant, ``EulerGamma``."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return 'EulerGamma'

    def _compare_name(self) -> str:
        return 'EulerGamma'


class CatalanType(NumberSymbol):
    """Catalan's constant."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return 'Catalan'

    def _compare_name(self) -> str:
        return 'Catalan'


class GoldenRatioType(NumberSymbol):
    """The golden ratio ``(1 + sqrt(5))/2``."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return 'GoldenRatio'

    def _compare_name(self) -> str:
        return 'GoldenRatio'


class TribonacciConstantType(NumberSymbol):
    """The tribonacci constant, the real root of ``x**3 - x**2 - x - 1``."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return 'TribonacciConstant'

    def _compare_name(self) -> str:
        return 'TribonacciConstant'


class ImaginaryUnit(AtomicExpr):
    """The imaginary unit ``I``, ``I**2 == -1``."""

    __slots__ = ()

    def __init__(self) -> None:
        Basic.__init__(self)

    def _hashable_content(self) -> tuple[Basic, ...]:
        return ()

    def __str__(self) -> str:
        return 'I'

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'I'

    def as_base_exp(self) -> tuple[Expr, Expr]:
        return (Integer(-1), Rational(1, 2))


pi = Pi()
E = Exp1()
EulerGamma = EulerGammaType()
Catalan = CatalanType()
GoldenRatio = GoldenRatioType()
TribonacciConstant = TribonacciConstantType()
I = ImaginaryUnit()
#: SymPy's alias of ``Float``
RealNumber = Float
oo = Infinity()
zoo = ComplexInfinity()
nan = NaN()
for _constant in (pi, E, EulerGamma, Catalan, GoldenRatio, TribonacciConstant, I, oo, zoo, nan):
    register_singleton(_constant)


def number_add(a: Number, b: Number) -> Number:
    """The sum of two numbers.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Rational, Float, oo
    >>> from sympy_extras.core.numbers import number_add
    >>> number_add(Rational(1, 3), Rational(2, 3))
    1
    >>> number_add(oo, Integer(1))
    oo
    >>> number_add(oo, -oo)
    nan
    """
    if isinstance(a, NaN) or isinstance(b, NaN):
        return nan
    if isinstance(a, ComplexInfinity) or isinstance(b, ComplexInfinity):
        if a.is_finite_number and isinstance(b, ComplexInfinity):
            return zoo
        if b.is_finite_number and isinstance(a, ComplexInfinity):
            return zoo
        return nan
    if isinstance(a, (Infinity, NegativeInfinity)) or isinstance(b, (Infinity, NegativeInfinity)):
        sa, sb = a._sign() if not a.is_finite_number else 0, b._sign() if not b.is_finite_number else 0
        if sa and sb and sa != sb:
            return nan
        return oo if (sa or sb) > 0 else NegativeInfinity()
    va, vb = a.exact_value(), b.exact_value()
    if va is None or vb is None:
        raise TypeError("cannot add %s and %s" % (a, b))
    if isinstance(a, Float) or isinstance(b, Float):
        prec = max(a._prec if isinstance(a, Float) else 0, b._prec if isinstance(b, Float) else 0)
        return _float_from_fraction(va + vb, prec)
    return number_from_fraction(va + vb)


def number_mul(a: Number, b: Number) -> Number:
    """The product of two numbers.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Rational, Float, oo
    >>> from sympy_extras.core.numbers import number_mul
    >>> number_mul(Rational(2, 3), Rational(3, 4))
    1/2
    >>> number_mul(oo, Integer(-2))
    -oo
    >>> number_mul(oo, Integer(0))
    nan
    """
    if isinstance(a, NaN) or isinstance(b, NaN):
        return nan
    if not (a.is_finite_number and b.is_finite_number):
        if a.is_finite_number and a._sign() == 0 or b.is_finite_number and b._sign() == 0:
            return nan
        if isinstance(a, ComplexInfinity) or isinstance(b, ComplexInfinity):
            return zoo
        sign = a._sign() * b._sign()
        return oo if sign > 0 else NegativeInfinity()
    va, vb = a.exact_value(), b.exact_value()
    if va is None or vb is None:
        raise TypeError("cannot multiply %s and %s" % (a, b))
    if isinstance(a, Float) or isinstance(b, Float):
        prec = max(a._prec if isinstance(a, Float) else 0, b._prec if isinstance(b, Float) else 0)
        return _float_from_fraction(va * vb, prec)
    return number_from_fraction(va * vb)


def number_div(a: Number, b: Number) -> Optional[Number]:
    """The quotient of two finite numbers, rounded once when one of them is
    a float; ``None`` for an infinity, ``nan`` or a zero divisor.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Float, oo
    >>> from sympy_extras.core.numbers import number_div
    >>> number_div(Integer(6), Integer(4)), number_div(Integer(1), Float(4.0)), number_div(oo, Integer(2))
    (3/2, 0.250000000000000, None)
    """
    va, vb = a.exact_value(), b.exact_value()
    if va is None or vb is None or vb == 0:
        return None
    if isinstance(a, Float) or isinstance(b, Float):
        prec = max(a._prec if isinstance(a, Float) else 0, b._prec if isinstance(b, Float) else 0)
        return _float_from_fraction(va / vb, prec)
    return number_from_fraction(va / vb)


class AlgebraicNumber(Expr):
    """An element ``c[0]*r**(n-1) + ... + c[n-1]`` of the number field
    generated by the root ``r``, the coefficients being rationals (SymPy's
    representation [1]_); ``as_expr`` is the evaluated expression.

    Examples
    ========

    >>> from sympy_extras.core import AlgebraicNumber, sqrt
    >>> a = AlgebraicNumber(sqrt(2), [1, 1])
    >>> a, a.args, a.root, a.coeffs(), a.as_expr(), a.doit()
    (1 + sqrt(2), (sqrt(2), (1, 1)), sqrt(2), [1, 1], 1 + sqrt(2), 1 + sqrt(2))
    >>> a.minpoly
    Poly(_x**2 - 2*_x - 1, _x, domain='ZZ')
    >>> AlgebraicNumber(sqrt(2)).coeffs(), AlgebraicNumber(sqrt(2), alias='a').is_aliased
    ([1, 0], True)
    """

    __slots__ = ('_root', '_coeffs', '_alias')

    is_AlgebraicNumber = True

    def __init__(self, expr: ExprLike, coeffs: Optional[Iterable[ExprLike]] = None,
                 alias: Union[str, 'Symbol', None] = None) -> None:
        from .symbol import Symbol
        self._root: Final[Expr] = to_expr(expr)
        given: list[Rational] = [Integer(1), Integer(0)] if coeffs is None else [_as_rational(to_expr(c)) for c in coeffs]
        given = _reduced_coefficients(self._root, given)
        self._coeffs: Final[tuple[Rational, ...]] = tuple(given)
        self._alias: Final[Optional[Symbol]] = Symbol(alias) if isinstance(alias, str) else alias
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        from .containers import Tuple
        if self._alias is None:
            return (self._root, Tuple(*self._coeffs))
        return (self._root, Tuple(*self._coeffs), self._alias)

    @property
    def root(self) -> Expr:
        """The generator of the field."""
        return self._root

    @property
    def alias(self) -> Optional['Symbol']:
        """The symbol standing for the root, when one was given."""
        return self._alias

    @property
    def is_aliased(self) -> bool:
        return self._alias is not None

    def coeffs(self) -> list[Rational]:
        """The coefficients, highest power first."""
        return list(self._coeffs)

    @property
    def is_primitive_element(self) -> bool:
        """Whether the number is the root itself."""
        return self._coeffs == (Integer(1), Integer(0))

    @property
    def free_symbols(self) -> set['Symbol']:
        return set()

    @property
    def is_number(self) -> bool:
        return True

    def as_expr(self, x: Optional[Expr] = None) -> Expr:
        """The polynomial in the root (or in ``x``) evaluated."""
        from .add import add
        from .mul import mul
        from .power import pow
        base = self._root if x is None else x
        n = len(self._coeffs)
        return add(*[mul(c, pow(base, Integer(n - 1 - i))) for i, c in enumerate(self._coeffs)])

    def to_root(self) -> Expr:
        """The number as an expression in radicals (``as_expr``)."""
        return self.as_expr()

    @property
    def minpoly(self) -> PolyLike:
        """The minimal polynomial over the rationals, in a dummy
        (:mod:`sympy_extras.polys.numberfields.minpoly`)."""
        from sympy_extras.polys.numberfields.minpoly import minimal_polynomial
        from sympy_extras.polys.polytools import Poly
        from .symbol import Dummy
        x = Dummy('x')
        return Poly(minimal_polynomial(self.as_expr(), x), x)

    def as_poly(self, *gens: Symbol) -> Optional[PolyLike]:
        """The polynomial with the coefficients (highest degree first) in
        the first of ``gens`` (or in a dummy)."""
        from sympy_extras.polys.polytools import Poly
        from .add import add
        from .symbol import Dummy
        variable = Dummy('x') if not gens else gens[0]
        degree = len(self._coeffs) - 1
        return Poly(add(*[c * variable**(degree - i) for i, c in enumerate(self._coeffs)]), variable)

    def doit(self) -> Expr:
        return self.as_expr()

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self.as_expr()

    def _eval_facts(self) -> dict[str, bool]:
        from .assumptions import facts_of
        facts = dict(facts_of(self.as_expr()))
        facts['algebraic'] = True
        return facts

    def _sympystr(self, printer: NodePrinter) -> str:
        return printer.doprint(self.as_expr())


def _reduced_coefficients(root: Expr, given: list[Rational]) -> list[Rational]:
    """The coefficients of the element without leading zeros and reduced
    modulo the minimal polynomial of the root, so that equal elements of
    the field are equal nodes: ``AlgebraicNumber(sqrt(2), [1, 0, 0])`` was
    not ``AlgebraicNumber(sqrt(2), [2])``, and their difference ``-2 + 2``
    (sympy/sympy#31279, N16). As given when the minimal polynomial is not
    found."""
    from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
    from sympy_extras.polys.polyerrors import NotAlgebraic
    values = [c.as_fraction() for c in given]
    while len(values) > 1 and values[0] == 0:
        del values[0]
    # (an element of degree 1 in an irrational root is reduced)
    if len(values) > 2 or (len(values) == 2 and isinstance(root, Rational)):
        try:
            modulus = [Fraction(c) for c in minimal_polynomial_coeffs(root)]
        except (NotAlgebraic, NotImplementedError, ValueError):
            modulus = []
        while modulus and len(values) >= len(modulus):
            quotient = values[0]/modulus[0]
            for i, c in enumerate(modulus):
                values[i] -= quotient*c
            del values[0]
        while len(values) > 1 and values[0] == 0:
            del values[0]
    return [number_from_fraction(v) for v in values]


def _as_rational(e: Expr) -> Rational:
    if not isinstance(e, Rational):
        raise TypeError("a rational coefficient is expected, got %s" % (e,))
    return e


def comp(z1: ExprLike, z2: ExprLike, tol: Union[None, float, ExprLike] = None) -> bool:
    """Whether the numbers ``z1`` and ``z2`` agree: within ``tol*|z1|`` when
    ``tol`` is given, else to the precision of the less precise float
    among them (15 digits for exact numbers).

    Examples
    ========

    >>> from sympy_extras.core import pi, Float
    >>> from sympy_extras.core.numbers import comp
    >>> comp(pi, 3.1416), comp(pi, 3.1416, 1e-3), comp(Float(1.0), 1.1), comp(Float(0.1) + 0.2, 0.3)
    (False, True, False, True)
    """
    import mpmath
    from .evalf import numeric_value
    a, b = to_expr(z1), to_expr(z2)
    va, vb = numeric_value(a, 64), numeric_value(b, 64)
    if va is None or vb is None:
        raise ValueError("expecting 2 numbers")
    with working_precision(64):
        difference = abs(va - vb)
        if tol is None:
            if difference == 0:
                return True
            floats = [f for f in a.atoms(Float) | b.atoms(Float) if isinstance(f, Float)]
            dps = min([f.dps for f in floats] + [15])
            return bool(difference < mpmath.mpf(10) ** (1 - dps))
        tolerance = float(to_expr(tol))
        return bool(difference <= tolerance * abs(va))


def seterr(divide: Optional[bool] = None) -> None:
    """Make a division by zero raise ``ZeroDivisionError`` (``divide=True``)
    or give ``zoo`` (``divide=False``, the default); ``None`` leaves it.

    Examples
    ========

    >>> from sympy_extras.core import Integer, seterr
    >>> seterr(divide=True)
    >>> try:
    ...     Integer(1)/0
    ... except ZeroDivisionError:
    ...     print('raised')
    raised
    >>> seterr(divide=False)
    >>> Integer(1)/0
    zoo
    """
    from .parameters import global_parameters
    if divide is not None:
        global_parameters.divide_error = divide


#: the exact value of an mpmath float (:func:`_mpf_to_fraction`)
mpf_to_fraction = _mpf_to_fraction
