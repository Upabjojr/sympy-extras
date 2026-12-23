"""The limits and the series of ``hyper`` in its parameters of the Rust
core against the Python: parameters which tend to ``+oo`` (the confluence:
``Hyper._confluence``, ``_confluent_value``, ``_confluent_nseries``,
``_confluent_expansion``) and lower parameters which tend to a nonpositive
integer (``_pole_in_a_lower_parameter``); the limits are checked against
the numerical values next to the point too."""

from __future__ import annotations

from typing import Any

import pytest

from ..conftest import load
from .test_rewrites_misc_agree import outcome


def _call(op: str, *args: Any) -> Any:
    from sympy_extras.core import Symbol
    rc = load("sympy_extras_rs.core")
    return rc.sstr(rc.logic_call('series', [Symbol(op), *args]))


def _at_infinity() -> list[Any]:
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.functions import sqrt
    from sympy_extras.functions.special.hyper import hyper
    x, one, half = Symbol('x', positive=True), Integer(1), Rational(1, 2)
    return [hyper((x,), (one,), 1/x), hyper((one,), (x,), one), hyper((x,), (x + 1,), one), hyper((x,), (x - 1,), one),
            hyper((one, one), (x,), half), hyper((x, half), (2*x,), Rational(1, 3)), hyper((), (x,), x),
            hyper((x,), (Integer(3),), -1/x), hyper((x, x), (one,), 1/x**2), hyper((one,), (sqrt(x),), one),
            hyper((x, one), (x**2,), Integer(2)), hyper((half,), (x, Integer(2)), 3*x), hyper((2*x,), (Integer(2),), 1/x),
            hyper((x,), (one, x + half), Integer(2)), hyper((x,), (one,), one), hyper((half, one), (x,), one)]


def _at_a_pole() -> list[Any]:
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.functions.special.hyper import hyper
    x, one, half = Symbol('x'), Integer(1), Rational(1, 2)
    return [hyper((one,), (x,), x), hyper((one,), (x,), half), hyper((one, half), (x - 1,), Rational(1, 3)),
            hyper((x,), (2*x,), one), hyper((x - 1, one), (x - 2,), Rational(1, 4)), hyper((Integer(-1),), (x - 2,), one),
            hyper((x,), (x - 1,), Integer(2)), hyper((one,), (x - 1,), x), hyper((one,), (x - 1, half), x**2),
            hyper((x + 1,), (x,), x**2), hyper((x, one), (3*x, one + x), half)]


@pytest.mark.parametrize("index", range(16))
def test_limits_and_series_at_infinity(rust: Any, index: int) -> None:
    from sympy_extras.core import Integer, oo
    from sympy_extras.core.limits import limit
    e = _at_infinity()[index]
    (x,) = e.free_symbols
    assert _limit(e, x, oo) == outcome(lambda: limit(e, x, oo)), e
    for n in (1, 3):
        assert outcome(lambda: _call('series', e, x, oo, Integer(n), _symbol('+'))) \
            == outcome(lambda: e.series(x, oo, n)), (e, n)


@pytest.mark.parametrize("index", range(11))
def test_limits_and_leading_terms_at_a_pole(rust: Any, index: int) -> None:
    from sympy_extras.core import Integer, Tuple
    from sympy_extras.core.limits import limit
    e = _at_a_pole()[index]
    (x,) = e.free_symbols
    for direction in ('+', '-'):
        assert outcome(lambda: _call('limit', e, x, Integer(0), _symbol(direction))) \
            == outcome(lambda: limit(e, x, Integer(0), direction)), (e, direction)
    assert outcome(lambda: _call('leading', e, Tuple(x))) == outcome(lambda: e.as_leading_term(x)), e
    assert outcome(lambda: _call('nseries', e, x, Integer(3))) == outcome(lambda: e.nseries(x, n=3)), e


def _symbol(name: str) -> Any:
    from sympy_extras.core import Symbol
    return Symbol(name)


def _limit(e: Any, x: Any, point: Any) -> str:
    return outcome(lambda: _call('limit', e, x, point, _symbol('+')))


def test_the_limits_are_those_of_the_values(rust: Any) -> None:
    """``hyper((x,), (x + 1,), 1)`` tends to ``E`` and ``hyper((x,), (1,),
    1/x)`` to ``besseli(0, 2)``: the values far away."""
    from sympy_extras.core import Integer, Symbol, oo
    from sympy_extras.core.evalf import numeric_value
    rc = load("sympy_extras_rs.core")
    far = Integer(10)**7
    for e in _at_infinity()[:6]:
        (x,) = e.free_symbols
        found = rc.numeric_value(rc.logic_call('series', [Symbol('limit'), e, x, oo, Symbol('+')]), 60)
        value = numeric_value(e.subs(x, far), 60)
        assert found is not None and value is not None, e
        assert abs(float(found[0]) - float(value.real)) < 1e-5 and found[1] == 0, e
