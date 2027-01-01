"""The Rust ports of ``series/oscillation.py``, ``functions/elementary/
_bounds.py`` and of the limits with waves in ``core/limits.py`` against the
Python modules, compared as strings."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.core import Expr, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import false, true
from sympy_extras.functions import (abs_, acos, acosh, acot, asin, asinh, atan, atanh, besselj, ceiling, cos, cosh, coth,
                                    erf, erfc, exp, floor, frac, log, max_, min_, sign, sin, sinh, tan, tanh)
from sympy_extras.series.oscillation import oscillation_limit

from ..conftest import load

rc = load("sympy_extras_rs.core")
x = Symbol('x')
a = Symbol('a', real=True)
half = Rational(1, 2)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


CASES: list[Expr] = [
    abs_(sin(x)), abs_(2*sin(x) + 1), abs_(sin(x))**3, sqrt(abs_(sin(x))), (2*sin(x) + 1)**4, sqrt(2 + sin(x)),
    exp(-sin(x)), 2**sin(x), log(2 + sin(x)), cos(2*sin(x)), atan(sin(x)), acos(sin(x)), sinh(sin(x)),
    cosh(sin(x) + 2), asinh(sin(x)), sign(sin(x)), frac(sin(x)), frac(sin(x)/4 + half), max_(sin(x), 0),
    min_(sin(x), 0), atan(x) + sin(x), sin(x) + cos(x), sin(x)*cos(x), sin(x) - sin(x + 1), sin(x)**2 + cos(x),
    sin(x) + cos(2*x), sin(x)*sin(2*x), cos(x)**3 - cos(x), sin(x)/(2 + cos(x)), (2 + sin(x))/(3 + cos(x)),
    1/(2 + sin(x) + cos(x)), exp(sin(x) + cos(x)), sin(2*x)/sin(x), x*(sin(x + 1/x) - sin(x)), cos(x)*cos(x + 1/x),
    tanh(x*sin(x)),
    # a constant behind the waves
    sin(x)**2 + cos(x)**2, sin(x)**2 + cos(x)**2 + a, sin(sqrt(x + 1)) - sin(sqrt(x)),
    x*(sin(x + 1/x) - sin(x) - cos(x)/x), sign(sin(x) + 2), sign(sin(x) - 2), (half + sin(x)/4)**x,
    atan(2*x + x*sin(x)), atan(x*(1 + sin(x))),
    # powers whose exponent is not bounded
    exp(x*sin(x)), (2 + sin(x))**x, (2 + sin(x))**(-x), x**(sin(x) - 2), x*abs_(sin(x)),
    # poles on the way
    (x + tan(x))/x, x + tan(x), 1/(x + tan(x)), tan(x)/x + sin(x), x + log(1 + sin(x)), exp(-x)*tan(x), -tan(x)/x,
    1/(x*sin(x)), exp(-x)/(1 + cos(x)), 1/(x*sin(x)**2), log(1 + sin(x))/x, tan(x), tan(x) + 1/x, atan(tan(x)),
    1/(sin(x)**2 - 1/x), 1/(sin(x)**2 + 1/x), 1/sin(x)**2, x**2*(1 + sin(x)) - x, x*(1 + sin(x)),
    sign(sin(x)**2 - 1/x), floor(sin(x)),
    # waves inside a function next to a vanishing term
    sqrt(atan(sin(x + 1/x)) + 2) - exp(-x), sqrt(atan(sin(x)) + 2) + 1 - 2*exp(-x), sqrt(atan(x*sin(x)) + 2),
    erf(sin(x)) + exp(-x), besselj(0, sin(x)), sin(x)/x + atan(x), cos(2*x) - cos(x + 1/x) + atan(3),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_waves_at_infinity(i: int) -> None:
    # the bug (d6afec74, f5e3bcda): Abs(sin(x)) had the limit Abs(AccumBounds(-1, 1)), sin(x) + cos(x) the bounds
    # -2 and 2, exp(-x)*tan(x) the limit 0
    e = CASES[i]
    py = outcome(lambda: limit(e, x, oo))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, oo, Symbol('-')]))
    if e == sqrt(atan(x*sin(x)) + 2):
        # the Python leaves it, though it has AccumBounds(-pi/2, pi/2) for atan(x*sin(x)); the Rust has the values
        assert rs == 'AccumBounds(sqrt(2 - pi/2), sqrt(pi/2 + 2))' and py in (rs, str(Limit(e, x, oo, '-')))
        return
    assert rs == py, e


@pytest.mark.parametrize('d', ['+', '-'])
def test_waves_at_zero(d: str) -> None:
    # the bug: exp(sin(1/x) + 1) from the left had the bounds exp(-2) and 1
    for e in (exp(sin(1/x) + 1), exp(x*log(sin(1/x) + 1)), abs_(cos(1/x)), sin(1/x) - 1/floor(x + Rational(1, 3)),
              log(x)*(abs_(sin(1/x)) - abs_(sin(1 + 1/x)))):
        py = outcome(lambda: limit(e, x, 0, d))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, Integer(0), Symbol(d)]))
        assert rs == py, (e, d)


def test_the_bounds_which_are_not_exact() -> None:
    for e in (sin(x)**2 + cos(x)**2, sin(x) + cos(x), sin(x)/(2 + cos(x)), sin(x) + sin(2*x) + sin(3*x)*atan(3),
              sin(x)*exp(cos(x)), sin(x)*sin(sqrt(2)*x), sin(x)*atan(x)):
        for exact in (True, False):
            found: Optional[Expr] = oscillation_limit(e, x, oo, '-', exact)
            rs = str(rc.logic_call('series', [Symbol('oscillation_limit'), e, x, oo, Symbol('-'),
                                              true if exact else false]))
            assert rs == ('Tuple()' if found is None else str(found)) or (rs == '()' and found is None), (e, exact)


def test_ranges_of_functions() -> None:
    # the bug: Abs(AccumBounds(-1, 1)) stayed a node
    q = Symbol('q')
    functions: list[Callable[[Expr], Expr]] = [
        abs_, acos, acosh, acot, asin, asinh, atan, atanh, ceiling, cosh, coth, erf, erfc, floor, frac, sign, sinh, tanh,
        exp, lambda b: max_(b, half), lambda b: min_(b, half)]
    pairs: list[tuple[Expr, Expr]] = [
        (Integer(-1), Integer(1)), (Integer(0), Integer(1)), (Integer(1), Integer(2)), (Integer(-2), Integer(-1)),
        (Integer(-1), Integer(0)), (Integer(-1), Integer(2)), (-half, half), (half, 5*half), (Integer(2), Integer(7)),
        (Rational(5, 4), Rational(7, 4)), (-oo, oo), (-oo, Integer(1)), (Integer(0), oo), (-oo, Integer(-3))]
    for f in functions:
        for low, high in pairs:
            b = AccumBounds(low, high)
            py = outcome(lambda: f(b))
            rs = outcome(lambda: rc.logic_call('series', [Symbol('subs'), f(q), q, b]))
            assert rs == py, (str(f(q)), low, high)


def test_bounds_plus_zoo() -> None:
    # the bug: RecursionError
    from sympy_extras.core import Tuple, zoo
    for terms in ((AccumBounds(-1, 1), zoo), (zoo, AccumBounds(-1, 1), Integer(3)), (AccumBounds(0, pi), zoo, x)):
        py = outcome(lambda: sum(terms[1:], terms[0]))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('add'), Tuple(*terms)]))
        assert rs == py, terms
