"""Values of mpmath's functions confirmed at a higher precision.

A function of mpmath called at the working precision returns a value
which it believes right to that precision; some are not, for some
arguments: ``mpmath.zeta(20, 20j)`` is wrong from the 7th digit,
``mpmath.ellipe(1 + 1e-25j)`` has no right digit, ``mpmath.fresnels(10**20)``
does not raise its precision for the reduction of ``pi*x**2/2``
(sympy/sympy#32168 EC8, EC13, EC14). :func:`confirmed` evaluates the
function at the working precision, then at twice the precision, and so
on until two values agree: the value of the numbers given, which a
higher precision does not change (the precision of the arguments is
the business of :func:`~sympy_extras.core.evalf.evalf`).

:func:`record_lost_bits` tells :func:`~sympy_extras.core.evalf.evalf`
that a value has lost bits with respect to its arguments (a function
with a large condition number there: ``fresnels`` at a large argument),
as a cancelling sum does, so that the arguments are evaluated again at a
higher precision.
"""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core._precision import working_precision

__all__ = ['confirmed', 'record_lost_bits']

#: the bits, under the precision of the evaluation, below which a part of
#: a value, relative to its modulus, is the rounding error of a part which
#: is zero
_NOISE_BITS = 16

#: the most evaluations of :func:`confirmed` after the first
_DOUBLINGS = 5


def _cleaned(z: mpmath.mpc, prec: int) -> mpmath.mpc:
    """``z``, computed at ``prec`` bits, with a part below its rounding
    error (relative to the modulus) put to zero."""
    size = abs(z)
    if size == 0 or not mpmath.isfinite(size):
        return z
    floor = mpmath.ldexp(size, _NOISE_BITS - prec)
    re, im = mpmath.re(z), mpmath.im(z)
    return mpmath.mpc(re if mpmath.fabs(re) > floor else 0, im if mpmath.fabs(im) > floor else 0)


def _agree(a: mpmath.mpc, b: mpmath.mpc, bits: int) -> bool:
    """Whether each part of ``a`` and ``b`` agrees to ``bits`` bits
    relative to the part (a part zero in both agrees)."""
    for x, y in ((mpmath.re(a), mpmath.re(b)), (mpmath.im(a), mpmath.im(b))):
        if x == y:
            continue
        if not (mpmath.isfinite(x) and mpmath.isfinite(y)):
            return False
        if mpmath.fabs(x - y) > mpmath.ldexp(mpmath.fabs(y), -bits):
            return False
    return True


def confirmed(compute: Callable[[], mpmath.mpc], extra: int = 0) -> Optional[mpmath.mpc]:
    """The value of ``compute()`` (mpmath's function of numbers given, at
    the precision of mpmath) right to the working precision: evaluated at
    the working precision plus ``extra`` bits, then at twice the
    precision until two values agree, each part to the working precision
    relative to itself (a part below the rounding error of the modulus at
    the higher precision is taken for zero). ``None`` when no two values
    agree.

    >>> import mpmath
    >>> from sympy_extras.core._precision import working_precision
    >>> from sympy_extras.functions._confirmed import confirmed
    >>> with working_precision(53):
    ...     print(confirmed(lambda: mpmath.zeta(20, 20j)))
    (4.76837158203125e-27 + 9.22812577375288e-27j)

    (``mpmath.zeta(20, 20j)`` alone is ``4.768372e-27 + 9.228129e-27j``
    at 53 bits.)
    """
    target = int(mpmath.mp.prec)
    prec = target + max(extra, 0)
    with working_precision(prec):
        previous = _cleaned(mpmath.mpc(compute()), prec)
    for _ in range(_DOUBLINGS):
        prec *= 2
        with working_precision(prec):
            value = _cleaned(mpmath.mpc(compute()), prec)
        if _agree(previous, value, target):
            return value
        previous = value
    return None


def record_lost_bits(bits: int) -> None:
    """Record for :func:`~sympy_extras.core.evalf.evalf` that the value
    being computed has lost ``bits`` bits with respect to the precision of
    its arguments, as a sum of two terms ``2**bits`` times larger than it
    would: the arguments are evaluated again at a precision raised by as
    many bits."""
    from sympy_extras.core.evalf import record_cancellation
    if bits <= 0:
        return
    with working_precision(max(int(mpmath.mp.prec), 53)):
        big = mpmath.mpc(mpmath.ldexp(1, bits))
        record_cancellation([big, -big], mpmath.mpc(1), int(mpmath.mp.prec))
