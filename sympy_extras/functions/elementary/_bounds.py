"""Elementary functions of accumulation bounds.

``function_of_bounds(cls, args)`` is the exact range of the function
``cls`` over ``AccumBounds(a, b)``: ``Abs(AccumBounds(-1, 1))`` is
``AccumBounds(0, 1)``, ``atan(AccumBounds(-1, 1))`` is
``AccumBounds(-pi/4, pi/4)``. The functions of this module are continuous
on the part of the real line where they are real: a monotone one takes
its extreme values at the ends of the bounds, an even one (``cosh``,
``Abs``) at the ends or at 0. ``exp``, ``log`` and the trigonometric
functions have rules of their own (ported from SymPy), the powers are
those of :mod:`sympy_extras.core.accumbounds`.

``sign`` is evaluated when 0 is outside the bounds or strictly inside
them. With 0 at an end the node stays: a quantity which accumulates on
``[0, 1]`` may take the value 0 or values of the other sign (``sin(x)**2
- 1/x``) on its way. ``floor``, ``ceiling`` and ``frac`` stay when an end
of the bounds is an integer for the same reason (but for ``frac`` with an
integer strictly inside, whose range is ``[0, 1]``).
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.accumbounds import AccumBounds, ab_abs, accum_bounds
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.numbers import Integer

__all__ = ['function_of_bounds']


def _monotone(cls: type[DefinedFunction], b: AccumBounds, increasing: bool) -> Optional[Expr]:
    first, last = (b.min, b.max) if increasing else (b.max, b.min)
    low, high = cls.apply(first), cls.apply(last)
    if low.is_extended_real is not True or high.is_extended_real is not True:
        return None
    return accum_bounds(low, high)


def _within(b: AccumBounds, low: Optional[int], high: Optional[int]) -> bool:
    return (low is None or (b.min - low).is_extended_nonnegative is True) and \
        (high is None or (high - b.max).is_extended_nonnegative is True)


def _extremum(b: AccumBounds, others: list[Expr], largest: bool) -> Optional[Expr]:
    """``Max`` (or ``Min``) of bounds, other bounds and real numbers."""
    from .miscellaneous import max_, min_
    low, high = b.min, b.max
    chosen = max_ if largest else min_
    for other in others:
        if isinstance(other, AccumBounds):
            low, high = chosen(low, other.min), chosen(high, other.max)
        elif other.is_extended_real is True:
            low, high = chosen(low, other), chosen(high, other)
        else:
            return None
    return accum_bounds(low, high)


def _rounded(cls: type[DefinedFunction], b: AccumBounds) -> Optional[Expr]:
    """``floor``, ``ceiling`` or ``frac`` of bounds whose ends are numbers
    and no integers."""
    from .integers import Frac, floor
    if cls is Frac and (b.max - floor(b.min) - 1).is_extended_positive is True:
        # an integer strictly inside: the values next to it on its two sides
        return AccumBounds(Integer(0), Integer(1))
    if b.min.is_number is not True or b.max.is_number is not True \
            or b.min.is_integer is not False or b.max.is_integer is not False:
        return None
    if b.min.is_finite is not True or b.max.is_finite is not True:
        return None
    if cls is not Frac:
        return _monotone(cls, b, True)
    whole = floor(b.min)
    return accum_bounds(b.min - whole, b.max - whole) if floor(b.max) == whole else None


def function_of_bounds(cls: type[DefinedFunction], args: tuple[Expr, ...]) -> Optional[Expr]:
    """The range of ``cls`` over the bounds among ``args``, ``None`` when
    it is not known (the function is not real there, or has a jump).

    Examples
    ========

    >>> from sympy_extras.core.accumbounds import AccumBounds
    >>> from sympy_extras.functions import abs_, atan, cosh, sign
    >>> b = AccumBounds(-1, 2)
    >>> abs_(b), cosh(AccumBounds(-1, 1)), sign(b), sign(b + 2)
    (AccumBounds(0, 2), AccumBounds(1, cosh(1)), AccumBounds(-1, 1), 1)
    >>> atan(AccumBounds(-1, 1))
    AccumBounds(-pi/4, pi/4)
    """
    from .complexes import Abs, Sign
    from .hyperbolic import Acosh, Asinh, Atanh, Cosh, Coth, Sinh, Tanh
    from .integers import Ceiling, Floor, Frac
    from .miscellaneous import Max, Min
    from .trigonometric import Acos, Acot, Asin, Atan
    from sympy_extras.functions.special.error_functions import Erf, Erfc
    if cls in (Max, Min):
        for i, a in enumerate(args):
            if isinstance(a, AccumBounds):
                return _extremum(a, [*args[:i], *args[i + 1:]], cls is Max)
        return None
    if len(args) != 1:
        return None
    b = args[0]
    if not isinstance(b, AccumBounds):
        return None
    if cls is Abs:
        return ab_abs(b)
    if cls is Sign:
        if b.min.is_extended_positive is True:
            return Integer(1)
        if b.max.is_extended_negative is True:
            return Integer(-1)
        if b.min.is_extended_negative is True and b.max.is_extended_positive is True:
            return AccumBounds(Integer(-1), Integer(1))
        return None
    if cls in (Floor, Ceiling, Frac):
        return _rounded(cls, b)
    if cls in (Acot, Coth):
        # decreasing on each side of 0, with a jump or a pole there
        return _monotone(cls, b, False) if b.min.is_extended_positive is True or b.max.is_extended_negative is True \
            else None
    if cls in (Atan, Sinh, Tanh, Asinh, Erf):
        return _monotone(cls, b, True)
    if cls is Erfc:
        return _monotone(cls, b, False)
    if cls is Cosh:
        size = ab_abs(b)
        return _monotone(cls, size, True) if isinstance(size, AccumBounds) else None
    if cls in (Asin, Atanh):
        return _monotone(cls, b, True) if _within(b, -1, 1) else None
    if cls is Acos:
        return _monotone(cls, b, False) if _within(b, -1, 1) else None
    if cls is Acosh:
        return _monotone(cls, b, True) if _within(b, 1, None) else None
    return None
