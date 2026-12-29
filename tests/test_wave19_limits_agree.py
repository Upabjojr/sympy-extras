"""The limits round in the Rust port (``core/limits.py``, ``core/gruntz.py``,
``assumptions/limits.py``, ``series/limitcases.py``, ``limitrules.py``,
``oscillation.py``): the Python regression tests with the functions of the
port in the place of the Python ones, and the two compared on the same
inputs."""
from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, Optional

import pytest

from sympy_extras.assumptions.limits import limit as limit_under
from sympy_extras.assumptions.tests import test_known_bugs_30 as assumptions_30
from sympy_extras.assumptions.tests import test_known_bugs_31 as assumptions_31
from sympy_extras.assumptions.tests import test_limits_round_LB as assumptions_LB
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import Eq, Expr, I, Integer, Rational, Symbol, Tuple, mod, oo, pi, sqrt
from sympy_extras.core.expr import to_expr
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.limits import Limit, heuristics, limit
from sympy_extras.core.logic import BooleanTrue
from sympy_extras.core.tests import test_known_bugs_31 as core_31
from sympy_extras.core.tests import test_limits_round_LA as core_LA
from sympy_extras.core.tests import test_limits_round_LB as core_LB
from sympy_extras.core.tests import test_sympy_issue_32055_F as core_32055
from sympy_extras.functions import (Ci, Si, airyai, airyaiprime, atan, ber, besselj, bernoulli, ceiling, cos, erf, exp,
                                    factorial, floor, frac, gamma, log, loggamma, sign, sin, struvel, zeta)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.integral import Integral
from sympy_extras.series.limitrules import airy_ray_limit
from sympy_extras.series.oscillation import sine_integrals_in_waves, takes_both_signs
from sympy_extras.series.tests import test_known_bugs_31 as series_31
from sympy_extras.series.tests import test_sympy_issue_32055_F as series_32055

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, s = Symbol('x'), Symbol('y'), Symbol('s')
a, b = Symbol('a'), Symbol('b')
t = Symbol('t', real=True)
p = Symbol('p', positive=True)
k = Symbol('k', integer=True)
m = Symbol('m', integer=True, positive=True)


def _optional(found: Any) -> Any:
    """The answer of a rule: an empty Tuple is Python's None."""
    return None if isinstance(found, Tuple) else found


def _limit(e: Any, z: Any, z0: Any, dir: str = '+', cases: bool = False) -> Any:
    op = Symbol('limit_with_cases' if cases else 'limit')
    return rc.logic_call('series', [op, to_expr(e), z, to_expr(z0), Symbol(dir)])


def _gruntz(e: Any, z: Any, z0: Any, dir: str = '+') -> Any:
    return rc.logic_call('series', [Symbol('gruntz'), to_expr(e), z, to_expr(z0), Symbol(dir)])


def _rule(name: str) -> Callable[..., Any]:
    def call(e: Any, z: Any, z0: Any, dir: str) -> Any:
        return _optional(rc.logic_call('series', [Symbol(name), to_expr(e), z, to_expr(z0), Symbol(dir)]))
    return call


def _takes_both_signs(e: Any, z: Any, z0: Any, dir: str) -> bool:
    found = rc.logic_call('series', [Symbol('takes_both_signs'), to_expr(e), z, to_expr(z0), Symbol(dir)])
    return isinstance(found, BooleanTrue)


def _items(given: Any) -> list[Any]:
    return [] if given is None else list(given) if isinstance(given, (list, tuple)) else [given]


def _limit_under(e: Any, z: Any, z0: Any, direction: str = '+', assumptions: Any = None, domain: Any = None,
                 cases: bool = False) -> Any:
    assert domain is None
    op = Symbol('limit_with_cases' if cases else 'limit')
    return rc.logic_call('assumption_limits', [op, to_expr(e), z, to_expr(z0), Symbol(direction),
                                               Tuple(*_items(assumptions))])


def _limit_seq(e: Any, n: Optional[Symbol] = None, trials: int = 5) -> Any:
    found = rc.logic_call('limit_seq', [Symbol('limit'), to_expr(e), NONE if n is None else n, Integer(trials)])
    return None if str(found) == 'NONE' else found


def _limit_seq_under(e: Any, n: Any, assumptions: Any = None) -> Any:
    return rc.logic_call('assumption_limits', [Symbol('limit_seq'), to_expr(e), n, Tuple(*_items(assumptions))])


# ---------------------------------------------------------------------------
# the Python regression tests

_CORE: dict[str, Any] = {'limit': _limit}
KNOWN: list[tuple[ModuleType, dict[str, Any]]] = [
    (core_LA, {**_CORE, 'limit_seq': _limit_seq}),
    # (the bridge raises an UnknownSignError as the NotImplementedError which it is a subclass of)
    (core_LB, {**_CORE, 'heuristics': _rule('heuristics'), 'UnknownSignError': NotImplementedError}),
    (core_31, _CORE),
    (core_32055, {**_CORE, 'gruntz': _gruntz}),
    (assumptions_30, {'limit': _limit_under}),
    (assumptions_31, {'limit': _limit_under, 'limit_seq': _limit_seq_under}),
    (assumptions_LB, {'limit': _limit_under}),
    (series_31, {**_CORE, 'limit_seq': _limit_seq, 'airy_ray_limit': _rule('airy_ray_limit'),
                 'sine_integrals_in_waves': _rule('sine_integrals_in_waves')}),
    (series_32055, {'limit_seq': _limit_seq}),
]
CASES: list[tuple[ModuleType, dict[str, Any], str]] = [
    (module, functions, name) for module, functions in KNOWN for name in sorted(dir(module))
    if name.startswith('test_')]


@pytest.mark.parametrize('case', range(len(CASES)),
                         ids=[f"{module.__name__.split('.')[1]}-{name[5:]}" for module, _, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, functions, name = CASES[case]
    for key, function in functions.items():
        monkeypatch.setattr(module, key, function)
    getattr(module, name)()


# ---------------------------------------------------------------------------
# the two on the same inputs

def _text(f: Callable[[], object]) -> str:
    """The answer as a string, or the class of the error; a function which
    is not ported is an error of its own, never equal to Python's."""
    try:
        return str(f())
    except NotImplementedError as e:
        return str(e) if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


LIMITS: list[tuple[Expr, Symbol, Expr, str]] = [
    # unevaluated nodes in the variable
    (Sum(x**k/factorial(k), (k, 0, oo)), x, Integer(0), '+'),
    (Integral(sin(s)/s, s, 0, x), x, oo, '-'),
    (Product(1 + 1/k**2, (k, 1, x)), x, oo, '-'),
    (Sum(1/k**2, (k, 1, x)), x, oo, '-'),
    (Limit(x**y, x, 0), y, Integer(1), '+'),
    # the pieces of a Piecewise next to the point
    (Piecewise((x, x < a), (x**2, True)), x, oo, '-'),
    (Piecewise((1, x < t), (2, True)), x, Integer(0), '+'),
    (Piecewise((x + 1, x > 0), (x - 1, True)), x, Integer(0), '+'),
    (Piecewise((x + 1, x > 0), (x - 1, True)), x, Integer(0), '-'),
    (Piecewise((1/x, Eq(a, 1)), (x, True)), x, oo, '-'),
    # roundings at a point with parameters, and of a variable
    (floor(x + t), x, Integer(0), '-'), (ceiling(x + t), x, Integer(0), '+'), (frac(x + t), x, Integer(0), '-'),
    (log(ceiling(x)), x, Integer(1), '-'), (mod(x, 2), x, Integer(2), '-'), (floor(m/2)/m, m, oo, '-'),
    # both sides
    (1/x, x, Integer(0), '+-'), (sign(x), x, Integer(0), '+-'), (x*loggamma(1/x), x, Integer(0), '+-'),
    (sin(x)/x, x, Integer(0), '+-'),
    # Gruntz's algorithm
    ((x**x/gamma(x + 1))**(1/x), x, oo, '-'), (exp(loggamma(x + p) - loggamma(x)) - x**p, x, oo, '-'),
    (erf((1 + I)*x), x, oo, '-'), (gamma(I*x), x, oo, '-'), (x*exp(-x/sqrt(2))*ber(0, x), x, oo, '-'),
    (exp(-x)*sqrt(x)*struvel(0, x), x, oo, '-'), (besselj(0, (1 + I)*x), x, oo, '-'), (besselj(x, 1), x, oo, '-'),
    (zeta(-x), x, oo, '-'), (bernoulli(x), x, oo, '-'),
    # waves
    (x*(Si(x) - pi/2) + cos(x), x, oo, '-'), (x*Ci(x) - sin(x), x, oo, '-'), (x*sin(x), x, oo, '-'),
    (x*(sin(x) + 2), x, oo, '-'), (airyai(I*x), x, oo, '-'), (airyaiprime((2 + I)*x), x, oo, '-'),
    (m*sin(pi/m), m, oo, '-'), (atan(1/(x - b)), x, b, '+'),
]


@pytest.mark.parametrize('case', range(len(LIMITS)))
def test_limits(case: int) -> None:
    e, z, z0, dir = LIMITS[case]
    assert _text(lambda: _limit(e, z, z0, dir)) == _text(lambda: limit(e, z, z0, dir)), (e, z0, dir)


def test_cases_of_the_parameters() -> None:
    inputs: list[tuple[Expr, Expr]] = [
        (exp(x)/(exp(x) + b), -oo), (x/(x - b), Integer(1)), ((exp(x) + 1)/(b*exp(x) + a), oo),
        (Piecewise((1, x < t), (2, True)), Integer(0)), (x**t, Integer(0)), (exp(t*x), oo)]
    for e, z0 in inputs:
        assert _text(lambda: _limit(e, x, z0, cases=True)) == _text(lambda: limit(e, x, z0, cases=True)), (e, z0)


def test_gruntz_and_heuristics() -> None:
    for e in (exp(-x)*x, erf((1 + I)*x), gamma(I*x), bernoulli(x), 1/(gamma(1 - I)*gamma(1 + I)) + 1/x):
        assert _text(lambda: _gruntz(e, x, oo)) == _text(lambda: gruntz(e, x, oo)), e
    for e, z in ((m*sin(pi/m), m), (x*sin(x), x), (sin(x) + cos(x), x), (x + sin(x), x)):
        assert _text(lambda: _rule('heuristics')(e, z, oo, '-')) == _text(lambda: heuristics(e, z, oo, '-')), e


def test_rules_for_waves_and_rays() -> None:
    inputs: list[tuple[Expr, Expr]] = [
        (x*(Si(x) - pi/2) + cos(x), oo), (x*(Si(x) + pi/2) + cos(x), -oo), (x*Ci(x) - sin(x), oo), (Si(x)**2, oo),
        (Si(2*x)*Ci(x), oo), (Si(1/x), oo), (x**2*(Si(x) - pi/2) + x*cos(x) + sin(x), oo), (sin(x), oo),
        (x*(Si(x) - pi/2), Integer(0))]
    for e, z0 in inputs:
        assert _text(lambda: _rule('sine_integrals_in_waves')(e, x, z0, '-')) == \
            _text(lambda: sine_integrals_in_waves(e, x, z0, '-')), (e, z0)
    rays: list[Expr] = [I*x, -I*x, (1 + I)*x, (2 + I)*x, (-1 + I*sqrt(3))*x, x, -x, (1 + I*sqrt(3))*x, (-2 + I)*x,
                        I*x**2, I*x + 1]
    for u in rays:
        for e, z0 in ((airyai(u), oo), (3*airyaiprime(u), oo), (airyai(u), -oo)):
            assert _text(lambda: _rule('airy_ray_limit')(e, x, z0, '-')) == \
                _text(lambda: airy_ray_limit(e, x, z0, '-')), (e, z0)
    for e in (sin(x), sin(x) + 2, sin(x) + Rational(1, 2), cos(x)**2, sin(x) + 1/x, sin(x)*exp(I*x), x*sin(x), x):
        assert _takes_both_signs(e, x, oo, '-') == takes_both_signs(e, x, oo, '-'), e


def test_limits_under_assumptions() -> None:
    inputs: list[tuple[Expr, Expr, str, Any]] = [
        (1/(x - a), a, '+', [a < 1]), (atan(1/(x - b)), b, '+', None), (atan(1/(x - b)), b, '-', [b > 0]),
        (x/(x - t), t, '+', [t > 0]), (exp(t*x), -oo, '+', [t > 0]), (exp(t*x), -oo, '+', None),
        (x**b, Integer(0), '+', [b > 0]), (x**b, Integer(0), '+', [b < 0]), (p**x, oo, '+', [p < 1]),
        (x**b*sin(1/(x - b)), b, '+', [b > 0])]
    for e, z0, direction, assumptions in inputs:
        assert _text(lambda: _limit_under(e, x, z0, direction, assumptions)) == \
            _text(lambda: limit_under(e, x, z0, direction, assumptions)), (e, z0, direction, assumptions)
