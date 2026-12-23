"""The combinatorial functions, the gamma and the zeta functions of the
Rust core at large integers, where the port refused them, against the
Python core."""

from __future__ import annotations

import zlib
from typing import Any, Callable

import mpmath
import pytest

from ..conftest import load


def outcome(f: Callable[[], Any]) -> Any:
    """The result, or the name of the exception."""
    try:
        return f()
    except Exception as exc:
        return 'ERROR ' + type(exc).__name__


def _digest(e: Any) -> Any:
    """An expression by its structure, a large number in it by a checksum."""
    from sympy_extras.core.numbers import Rational
    if isinstance(e, Rational):
        return (e.p.bit_length(), zlib.crc32(b'%x' % abs(e.p)), e.p < 0, zlib.crc32(b'%x' % e.q))
    if not e.args:
        return repr(e)
    return (type(e).__name__, tuple(_digest(a) for a in e.args))


def _cases() -> list[tuple[str, str, list[Any]]]:
    from sympy_extras.core.numbers import Integer, Rational
    n = Integer
    half = Rational(1, 2)
    numbers, factorials = 'combinatorial.numbers', 'combinatorial.factorials'
    return [
        (numbers, 'fibonacci', [n(300000)]), (numbers, 'fibonacci', [n(-20001)]), (numbers, 'lucas', [n(50001)]),
        (numbers, 'harmonic', [n(30000)]), (numbers, 'harmonic', [n(3000), n(3)]),
        (numbers, 'bernoulli', [n(256)]), (numbers, 'bernoulli', [n(400)]), (numbers, 'bernoulli', [n(600)]),
        (numbers, 'bernoulli', [n(20001)]), (numbers, 'euler', [n(500)]), (numbers, 'euler', [n(1000)]),
        (numbers, 'genocchi', [n(500)]), (numbers, 'bell', [n(300)]), (numbers, 'partition', [n(20500)]),
        (numbers, 'catalan', [n(30000)]), (numbers, 'primepi', [n(1000003)]), (numbers, 'motzkin', [n(3000)]),
        (numbers, 'tribonacci', [n(30000)]), (numbers, 'andre', [n(400)]),
        (numbers, 'divisor_sigma', [n(12), n(20000)]),
        (factorials, 'factorial', [n(100000)]), (factorials, 'factorial', [n(2)**70]),
        (factorials, 'subfactorial', [n(3000)]), (factorials, 'binomial', [n(200000), n(70000)]),
        (factorials, 'binomial', [n(10)**40, n(30)]), (factorials, 'binomial', [n(10)**40, n(10)**40 - 3]),
        (factorials, 'binomial', [half, n(500)]), (factorials, 'factorial2', [n(3001)]),
        ('special.gamma_functions', 'gamma', [Rational(40001, 2)]),
        ('special.gamma_functions', 'gamma', [Rational(-10001, 2)]),
        ('special.gamma_functions', 'digamma', [n(20001)]),
        ('special.gamma_functions', 'polygamma', [n(2), n(300)]),
        ('special.zeta_functions', 'zeta', [n(-101)]), ('special.zeta_functions', 'zeta', [n(400)]),
        ('special.zeta_functions', 'zeta', [n(3), n(2000)]), ('special.zeta_functions', 'zeta', [n(-500), n(1)]),
        ('special.polynomials', 'legendre', [n(200), half]), ('special.polynomials', 'hermite', [n(200), half]),
    ]


@pytest.mark.parametrize("index", range(38))
def test_huge_index(rust: Any, index: int) -> None:
    rc = load("sympy_extras_rs.core")
    module, name, arguments = _cases()[index]
    function = getattr(load('sympy_extras.functions.' + module), name)
    expected = outcome(lambda: _digest(function(*arguments)))
    assert outcome(lambda: _digest(rc.logic_call(name, arguments))) == expected, (name, arguments)


def test_beyond_the_reach_of_the_python(rust: Any) -> None:
    """Indices at which the Python core takes tens of seconds, against known
    values and mpmath."""
    from sympy_extras.core.numbers import Integer
    rc = load("sympy_extras_rs.core")

    def call(name: str, *arguments: int) -> Any:
        return rc.logic_call(name, [Integer(k) for k in arguments])
    assert call('primepi', 20000000) == Integer(1270607)
    assert call('primepi', 10**9) == Integer(50847534)
    number = call('bernoulli', 3000)
    assert (number.p, number.q) == mpmath.bernfrac(3000)
    # zeta(1 - n) = -B_n/n
    assert call('zeta', -2999) == -number/3000
    ratio = call('zeta', 3000)/_pi()**3000
    assert ratio == -number*Integer(2)**2999/_factorial(3000)
    assert call('euler', 4000) == Integer(int(mpmath.eulernum(4000, exact=True)))


def _pi() -> Any:
    from sympy_extras.core import pi
    return pi


def _factorial(n: int) -> Any:
    import math
    from sympy_extras.core.numbers import Integer
    return Integer(math.factorial(n))


def test_limit_without_a_huge_factorial(rust: Any) -> None:
    """``1/gamma(3 - x)`` at infinity, which took a factorial of about
    ``10**6``."""
    from sympy_extras.core import Integer, Symbol, oo
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import gamma
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    f = 1/gamma(Integer(3) - x)
    assert rc.logic_call('series', [Symbol('limit'), f, x, oo, Symbol('+')]) == limit(f, x, oo)
