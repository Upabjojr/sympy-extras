"""``subfactorial(x).rewrite(factorial)`` (``factorial(x)`` times the
summation of ``(-1)**i/i!`` up to ``x``) against the Rust ``rewrite``,
which goes through the Rust ``summation``: symbolic, integer, nonnegative
and numerical arguments."""

from __future__ import annotations

from typing import Any

from ..conftest import load
from .test_integers_agree import outcome


def test_subfactorial_as_factorial(rust: Any) -> None:
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.functions import subfactorial
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    n = Symbol('n', integer=True, nonnegative=True)
    k = Symbol('k', integer=True)
    p = Symbol('p', positive=True)
    compared = 0
    for a in [x, n, k, p, x + 1, 2*n, n + 3, Integer(0), Integer(1), Integer(5), Integer(9), Rational(1, 2)]:
        e = subfactorial(a)
        got = outcome(lambda: rc.logic_call('rewrite', [e, Symbol('factorial'), Integer(0)]))
        if got == 'SKIP':
            continue
        compared += 1
        assert got == outcome(lambda: e.rewrite('factorial')), a
    assert compared >= 10, compared
