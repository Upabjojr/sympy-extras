"""Values of hypergeometric functions which are exactly zero.

mpmath sums a hypergeometric series at a working precision which it
raises until the digits asked for are there. Where the sum is exactly
zero (``besselk(-3/2, -1)``, ``chebyshevu(2, 1/2)``, ``laguerre(1, 1)``)
no precision is enough: at about 3600 bits it gives up with a
``ValueError``, which left ``evalf`` (and what is checked by a numerical
value). :func:`value_or_zero` evaluates again with mpmath's option
``zeroprec``, by which a sum smaller than ``2**(-zeroprec)`` is 0.
"""
from __future__ import annotations

from typing import Callable, Mapping

import mpmath

__all__ = ['value_or_zero']

#: the least size, in bits, below which a sum which did not converge is zero
_ZERO_BITS = 1000


def value_or_zero(f: Callable[[Mapping[str, int]], mpmath.mpc]) -> mpmath.mpc:
    """``f({})``, where ``f`` calls a function of mpmath with the options
    given, or 0 when the hypergeometric sum cancels to the last digit.

    >>> value_or_zero(lambda options: mpmath.chebyu(2, mpmath.mpf(1)/2, **options)) == 0
    True
    """
    try:
        return mpmath.mpc(f({}))
    except ValueError:
        return mpmath.mpc(f({'zeroprec': max(_ZERO_BITS, 8 * int(mpmath.mp.prec))}))
