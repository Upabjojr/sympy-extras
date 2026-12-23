"""The Rust port of the limits of differences of symbolic powers and of
gamma quotients (``series/stirling.py``, ``core/limits.py``) and of the
signs of logarithms of a parameter (``assumptions/limits.py``) against the
Python, on the calls of ``assumptions/tests/test_limits_native.py``,
``core/tests/test_limits.py`` and ``series/tests/test_stirling.py``."""
from __future__ import annotations

import re
from typing import Callable, Optional

import pytest

from sympy_extras.assumptions.limits import limit
from sympy_extras.core import Eq, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit as core_limit
from sympy_extras.core.logic import Boolean, and_, to_boolean
from sympy_extras.functions import exp, gamma, log, loggamma

from ..conftest import load

rc = load("sympy_extras_rs.core")

x = Symbol('x')
u = Symbol('u')
a, b, c = Symbol('a', real=True), Symbol('b', real=True), Symbol('c', real=True)
d, e = Symbol('d'), Symbol('e')
p, t = Symbol('p', positive=True), Symbol('t', positive=True)


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as error:
        return 'SKIP' if 'not ported' in str(error) else 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+)\d+\b', r'\1', str(r))


POWERS = (x + 1)**u - x**u

UNDER_ASSUMPTIONS: list[tuple[Expr, Expr, Optional[Boolean]]] = [
    (gamma(x + c)/gamma(x) - x**c, oo, None), (gamma(x + c)/gamma(x) - x**c, oo, c > 1),
    (gamma(x + a)/gamma(x + b) - x**(a - b), oo, None),
    (loggamma(p*x) - p*x*log(x), oo, None), (gamma(a*x)/gamma(x)**a, oo, a > 0),
    (POWERS, oo, None), (POWERS, oo, u > 0), (3*POWERS + 2, oo, None), (3*POWERS + 2, oo, u > 0),
    (POWERS, oo, u > 1), (POWERS, oo, and_(u > 0, u < 1)), (POWERS, oo, to_boolean(Eq(u, 1))),
    ((x + d)**u - (x + e)**u, oo, u > 0), (x**d*POWERS, oo, None), ((x**2 + d*x + 1)**u - x**(2*u), oo, None),
    ((1 + 1/x)**u - x**(-u), Integer(0), u > 1), ((1 + 1/x)**u - x**(-u), Integer(0), and_(u > 0, u < 1)),
    (gamma(x + d)/gamma(x) - x**d - x**e, oo, d - e > 1), (gamma(x + d)/gamma(x) - x**d - x**e, oo, None),
]


@pytest.mark.parametrize('case', range(len(UNDER_ASSUMPTIONS)))
def test_limit_under_assumptions(case: int) -> None:
    f, point, given = UNDER_ASSUMPTIONS[case]
    facts = Tuple() if given is None else Tuple(given)
    rs = outcome(lambda: rc.logic_call('assumption_limits', [Symbol('limit'), f, x, point, Symbol('+'), facts]))
    assert rs == outcome(lambda: limit(f, x, point, '+', given))


CORE: list[tuple[Expr, Symbol]] = [
    ((t + 1)**p - t**p + 5, t), (t**p*(exp(1/t) - 1) + 5, t), (gamma(t + p)/gamma(t) - t**p + 5, t),
    *[((t + 1)**k - t**k + 5, t) for k in (Rational(1, 2), pi/4, 5*pi/4, Rational(5, 2))],
    *[(gamma(x + k)/gamma(x) - x**k, x) for k in (pi, Rational(3, 2), Integer(1), pi/4, Integer(0), -pi)],
    (gamma(x + p)/gamma(x) - x**p, x),
    (loggamma(x + d) - (x + d - Rational(1, 2))*log(x) + x, x), (x*(loggamma(x + d) - loggamma(x) - d*log(x)), x),
    (x**(1 - d)*(gamma(x + d)/gamma(x) - x**d), x), (loggamma(2*x) - 2*loggamma(x) - 2*x*log(2), x),
    (loggamma(x) - x*log(x) + x, x),
]


@pytest.mark.parametrize('case', range(len(CORE)))
def test_limit_of_the_core(case: int) -> None:
    f, v = CORE[case]
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), f, v, oo, Symbol('+')]))
    assert rs == outcome(lambda: core_limit(f, v, oo))


def test_the_values() -> None:
    # (the bugs: 0 for every c > 0, and an unevaluated limit)
    from sympy_extras.functions import Piecewise
    found = rc.logic_call('assumption_limits', [Symbol('limit'), gamma(x + c)/gamma(x) - x**c, x, oo, Symbol('+'), Tuple()])
    assert found == Piecewise((oo, c > 1), (Integer(0), True))
    found = rc.logic_call('assumption_limits', [Symbol('limit'), POWERS, x, oo, Symbol('+'), Tuple(to_boolean(Eq(u, 1)))])
    assert found == 1
