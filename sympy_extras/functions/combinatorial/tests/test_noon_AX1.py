"""Regression tests of the noon round, task AX1: the facts (``is_*``) of the
combinatorial numbers, found by the cross-check of the assumptions against
their values; each value is checked with mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Symbol
from sympy_extras.functions import genocchi


def _genocchi(n: int) -> mpmath.mpf:
    """``G(n) = 2*(1 - 2**n)*B(n)`` by mpmath."""
    return mpmath.mpf(2 * (1 - 2**n)) * mpmath.bernoulli(n)


def test_genocchi_of_a_multiple_of_four() -> None:
    k = Symbol('k', integer=True, nonnegative=True)
    # genocchi(4*k) was is_positive True and is_zero False: genocchi(0) is 0
    assert _genocchi(0) == 0 and _genocchi(4) == 1 and _genocchi(8) == 17 and _genocchi(2) == -1
    assert [genocchi(Integer(n)) for n in (0, 2, 4, 8)] == [0, -1, 1, 17]
    e = genocchi(4*k)
    assert e.is_positive is None and e.is_zero is None and e.is_negative is False
    # positive from 4 on, negative at 2, 6, 10, ...
    assert genocchi(4*k + 4).is_positive is True and _genocchi(12) > 0
    assert genocchi(4*k + 2).is_negative is True and genocchi(4*k + 2).is_positive is False
    assert _genocchi(6) < 0 and _genocchi(10) < 0
