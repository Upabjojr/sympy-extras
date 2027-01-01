"""The limits and the core series of the series round in the Rust port
(``core/limits.py``, ``core/gruntz.py``, ``core/series.py``,
``core/order.py``, ``series/oscillation.py``,
``functions/_leading_terms.py``, ``functions/special/_tractable.py``): the
Python regression tests with the functions of the port in the place of the
Python ones, and the two compared on the same inputs."""
from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, Iterator, Optional

import pytest

from sympy_extras.core import E, Expr, Float, I, Integer, Rational, Symbol, Tuple, mod, oo, pi, sqrt, zoo
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.expr import to_expr
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.logic import And, BooleanTrue
from sympy_extras.core.order import Order, order
from sympy_extras.core.tests import test_known_bugs_38 as core_38
from sympy_extras.core.tests import test_series_round_GR as core_GR
from sympy_extras.core.tests import test_series_round_LM as core_LM
from sympy_extras.core.tests import test_series_round_SC as core_SC
from sympy_extras.functions import (Ei, Max, Min, abs_, acosh, acoth, airyai, asin, atan, atan2, besselj, besselk,
                                    bessely, beta, catalan, ceiling, chebyshevt, cos, digamma, erf, exp, factorial,
                                    fibonacci, floor, frac, fresnelc, gamma, log, loggamma, lowergamma, sign, sin,
                                    subfactorial, tan, tanh)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special._tractable import tractable_at_infinity
from sympy_extras.functions.special.whittaker import whitw
from sympy_extras.series.limitseq import limit_seq
from sympy_extras.series.oscillation import bessel_in_waves, bounds_are_values, takes_both_signs
from sympy_extras.series.tests import test_oscillation as series_oscillation
from sympy_extras.series.tests import test_series_round_LM as series_LM

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
a = Symbol('a', real=True)
b = Symbol('b')
p = Symbol('p', positive=True)
n = Symbol('n', integer=True, positive=True)


def _optional(found: Any) -> Any:
    """The answer of a rule: an empty Tuple is Python's None."""
    return None if isinstance(found, Tuple) and not found.args else found


def _direction(dir: Any) -> Any:
    return Symbol(dir) if isinstance(dir, str) else to_expr(dir)


def _call(op: str, *args: Any) -> Any:
    """An operation of the group ``series``, on arguments with floats too."""
    return rc.logic_call('floats', [Symbol('series'), Symbol(op), *args])


def _limit(e: Any, z: Any, z0: Any, dir: Any = '+', cases: bool = False) -> Any:
    return _call('limit_with_cases' if cases else 'limit', to_expr(e), z, to_expr(z0), _direction(dir))


def _gruntz(e: Any, z: Any, z0: Any, dir: str = '+') -> Any:
    return _call('gruntz', to_expr(e), z, to_expr(z0), Symbol(dir))


def _series(e: Any, z: Optional[Symbol] = None, x0: Any = 0, n: int = 6, dir: str = '+', logx: Any = None,
            cdir: Any = 0) -> Any:
    assert logx is None and cdir == 0
    return _call('series', e, x if z is None else z, to_expr(x0), Integer(n), Symbol(dir))


def _lseries(e: Any, z: Optional[Symbol] = None, x0: Any = 0, dir: str = '+', logx: Any = None,
             cdir: Any = 0) -> Iterator[Any]:
    """The first terms (the bridge gives a tuple of them)."""
    assert logx is None and cdir == 0
    return iter(_call('lseries', e, x if z is None else z, to_expr(x0), Symbol(dir), Integer(4)).args)


def _contains(o: Any, e: Any) -> Any:
    found = _optional(_call('contains', o, to_expr(e)))
    return None if found is None else isinstance(found, BooleanTrue)


def _in(o: Any, e: Any) -> bool:
    return isinstance(_call('order_in', o, to_expr(e)), BooleanTrue)


def _bounds_are_values(e: Any, found: Any, z: Any, z0: Any, dir: str) -> bool:
    return isinstance(_call('bounds_are_values', to_expr(e), found, z, to_expr(z0), Symbol(dir)), BooleanTrue)


def _takes_both_signs(e: Any, z: Any, z0: Any, dir: str, within_bounds: bool) -> bool:
    from sympy_extras.core.logic import false, true
    flag = true if within_bounds else false
    return isinstance(_call('takes_both_signs', to_expr(e), z, to_expr(z0), Symbol(dir), flag), BooleanTrue)


# ---------------------------------------------------------------------------
# the Python regression tests

KNOWN: list[tuple[ModuleType, dict[str, Any]]] = [
    (core_GR, {'limit': _limit, 'gruntz': _gruntz}),
    (core_LM, {'limit': _limit}),
    (core_SC, {}),
    (core_38, {'limit': _limit}),
    (series_oscillation, {'limit': _limit}),
    # (the bridge raises an UnknownSignError as the NotImplementedError which it is a subclass of)
    (series_LM, {'limit': _limit, 'bounds_are_values': _bounds_are_values, 'UnknownSignError': NotImplementedError}),
]
CASES: list[tuple[ModuleType, dict[str, Any], str]] = [
    (module, functions, name) for module, functions in KNOWN for name in sorted(dir(module))
    if name.startswith('test_')]


@pytest.mark.parametrize('case', range(len(CASES)),
                         ids=[f"{module.__name__.split('.')[1]}-{module.__name__[-2:]}-{name[5:]}"
                              for module, _, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, functions, name = CASES[case]
    for key, function in functions.items():
        monkeypatch.setattr(module, key, function)
    if module in (core_SC, core_38):
        # (these call the methods of the expressions)
        monkeypatch.setattr(Expr, 'series', _series)
        monkeypatch.setattr(Expr, 'lseries', _lseries)
    test = getattr(module, name)
    arguments: list[tuple[Any, ...]] = [()]
    for mark in getattr(test, 'pytestmark', []):
        if mark.name == 'parametrize':
            arguments = [given if isinstance(given, tuple) else (given,) for given in mark.args[1]]
    for given in arguments:
        test(*given)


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


LIMITS: list[tuple[Expr, Symbol, Expr, Any]] = [
    # directions of the complex plane
    (log(x), x, Integer(-1), I), (log(x), x, Integer(-1), -I), (exp(1/x), x, Integer(0), 1 + I),
    (exp(1/x), x, Integer(0), I), (acosh(x), x, Integer(0), -I), (1/x, x, Integer(0), Integer(-2)),
    (1/x, x, oo, I), (1/x, x, Integer(0), b), (1/x, x, Integer(0), Integer(0)), (loggamma(x), x, Integer(-2), -I),
    # the pieces of a Piecewise whose conditions mix the variable and the parameters
    (Piecewise((sin(x)/x, And(x < 1, a > 0)), (x, True)), x, Integer(0), '+'),
    (Piecewise((1, And(x < a, p > 2)), (2, True)), x, Integer(0), '+'),
    (Piecewise((1, x > 0), (2, a > 0)), x, Integer(0), '-'),
    # roundings
    (ceiling(a*x), x, Integer(0), '+'), (floor(x) - x + frac(x), x, oo, '-'), (frac(x) + frac(-x), x, oo, '-'),
    (mod(x, 2) + floor(x) - x, x, oo, '-'), (floor(sin(x)), x, oo, '-'), (frac(2*sin(x)), x, oo, '-'),
    # waves, in exponentials, of integers, of Bessel functions
    (exp(I*x) + exp(-I*x), x, oo, '-'), (exp(I*x), x, oo, '-'), (x*exp(I*x), x, oo, '-'),
    ((exp(x) + exp(-x))/2, x, I*oo, '-'), (exp(I/x) - exp(-I/x), x, Integer(0), '+'),
    (sin(pi*n/3)**2, n, oo, '-'), (sin(n)*cos(n), n, oo, '-'), (cos(pi*n)*(1 + 1/n), n, oo, '-'),
    (sqrt(x)*besselj(0, x), x, oo, '-'), (x*(besselj(0, x)**2 + bessely(0, x)**2), x, oo, '-'),
    (x*besselj(1, x)**2, x, oo, '-'), (airyai(-x)*x**Rational(1, 4), x, oo, '-'),
    (x*(fresnelc(x) - Rational(1, 2)), x, oo, '-'), (sin(1/x)**2 + cos(1/x)**2, x, Integer(0), '+-'),
    (exp(sin(x))*cos(x), x, oo, '-'), (sin(x) + sin(2*x), x, oo, '-'), (abs_(sin(x))**3 - sin(x)/2, x, oo, '-'),
    (x*log(sin(x) + 1), x, oo, '-'), ((sin(x) + 1)**x, x, oo, '-'), (x**sin(x), x, oo, '-'),
    ((2 + sin(x))**x, x, oo, '-'), (cos(x) + I*sin(x), x, oo, '-'), (Max(sin(x), cos(x)), x, oo, '-'),
    # functions of unknown growth
    (exp(-x)*chebyshevt(x, 2), x, oo, '-'), (exp(-x)/sin(x), x, oo, '-'), (exp(-x)/besselj(0, x), x, oo, '-'),
    (exp(-x)*tan(x), x, oo, '-'), (subfactorial(n)/factorial(n), n, oo, '-'), (exp(-x)/(2 + sin(x)), x, oo, '-'),
    (x/abs_(sqrt(x**2 - 1)), x, Integer(-1), '+'),
    # float points
    (x - Float('0.1'), x, Float('0.1'), '+'), (1/(x - Float('0.1')), x, Float('0.1'), '-'),
    (sin(x - Float('0.3'))/(x - Float('0.3')), x, Float('0.3'), '+'),
]


@pytest.mark.parametrize('case', range(len(LIMITS)))
def test_limits(case: int) -> None:
    e, z, z0, dir = LIMITS[case]
    assert _text(lambda: _limit(e, z, z0, dir)) == _text(lambda: limit(e, z, z0, dir)), (e, z0, dir)


def test_cases_of_the_parameters() -> None:
    inputs: list[tuple[Expr, Expr, Any]] = [
        (log(x + a), Integer(0), I), (log(x + a), Integer(0), -I), (ceiling(a*x), Integer(0), '+'),
        (floor(a*x), Integer(0), '-'), (Piecewise((1, And(x < a, p > 2)), (2, True)), Integer(0), '+')]
    for e, z0, dir in inputs:
        assert _text(lambda: _limit(e, x, z0, dir, cases=True)) == _text(lambda: limit(e, x, z0, dir, cases=True)), \
            (e, z0, dir)


def test_the_node_with_a_complex_direction() -> None:
    node = Limit(exp(1/x), x, 0, I)
    assert rc.logic_call('series', [Symbol('add'), Tuple(node, Integer(1))]) == node + 1
    renamed = _call('subs', Limit(exp(b/x), x, 0, I), b, Integer(2))
    assert renamed == Limit(exp(2/x), x, 0, I)


X = Symbol('X', positive=True)
GRUNTZ: list[Expr] = [
    factorial(X)*exp(-X), factorial(X)/(sqrt(2*pi*X)*(X/E)**X), catalan(X)*X**Rational(3, 2)/4**X,
    beta(X, Rational(1, 2))*sqrt(X), chebyshevt(X, 2)*exp(-X), exp(-X)/sin(X), X*cos(pi*X)/sin(pi*X),
    exp(-X)/besselj(0, X), exp(-X)/(X - floor(X)), fibonacci(X)**(1/X), log(X + sin(X))/log(X),
    exp(-X)/log(1 + sin(X)/X), exp(-X)*tan(2 + sin(X)), exp(-X)/(2 + sin(X)), exp(-X)*exp(sin(X)),
    exp(-X)/(1 + sin(X)), exp(-X)*sin(b*X), Max(X**2, 3*X)/X**2, Min(X**2, 3*X)/X, Max(X, b*X),
    exp(X)*(log(6) - log(2) - log(3)) + 1/X, exp(X)*(log(2*X) - log(X) - log(2)),
    exp(X)*(atan(X) + atan(1/X) - pi/2) - 2, exp(X**2)*(sqrt(X**2 + 2*X + 1) - X - 1),
    (2*X*sqrt(E) - 2*E*exp(exp(digamma(digamma(X)))) - E)/X,
    exp(2*X)*(besselk(0, X - exp(-X)) - besselk(0, X))*sqrt(2*X/pi),
    (gamma(X + 1) - lowergamma(X + 1, -1))*exp(-1)/gamma(X + 1), atan2(Integer(0), X)*X, tanh(X)*erf(X),
    whitw(Rational(1, 3), Rational(1, 4), X)*exp(X/2)/X**Rational(1, 3)]


@pytest.mark.parametrize('case', range(len(GRUNTZ)))
def test_gruntz(case: int) -> None:
    e = GRUNTZ[case]
    assert _text(lambda: _gruntz(e, X, oo)) == _text(lambda: gruntz(e, X, oo)), e


def test_limits_of_sequences() -> None:
    for e in (subfactorial(n)/factorial(n), sin(pi*n/3)**2, fibonacci(n)**(1/n), sin(n)**2 + sin(2*n)):
        found = rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)])
        assert str(found) == str(limit_seq(e, n)).replace('None', 'NONE'), e


SERIES: list[tuple[Expr, Expr, int, str]] = [
    (sqrt(1 - x**2), Float(0.1), 4, '+'), (log(x/(1 - x)), Float(0.491), 3, '+'),
    (log(x - Float(0.1)), Float(0.1), 2, '-'), (exp(x), Float(0.1), 3, '+'),
    (log((x + Float('0.491'))/(Float('0.509') - x)), Integer(0), 3, '+'),
    (log(x)/(1 + x*log(x)), Integer(0), 2, '+'), (1/(1 - x**2*log(x)), Integer(0), 2, '+'),
    (log(1 + x*log(x))/log(x), Integer(0), 3, '+'), (1/(1 + x*log(x)**2), Integer(0), 2, '+'),
    (besselk(0, x)/(1 + x*log(x)), Integer(0), 2, '+'), (atan(x*log(x))**2, Integer(0), 2, '+'),
    (x**x, Integer(0), 3, '+'), (log(sqrt(b**2) - b + x), Integer(0), 3, '+'),
    (sqrt(abs_(b) - b + x**2), Integer(0), 3, '+'), (log(sin(b)**2 + cos(b)**2 - 1 + x), Integer(0), 2, '+'),
    (log(exp(-50*b**2) + x), Integer(0), 2, '+'), (log(b + x), Integer(0), 2, '+'),
    (log(sqrt(p**2) - p + x), Integer(0), 2, '+'), (acosh(x), oo, 4, '+'), (asin(x), oo, 4, '+'),
    (acoth(x), oo, 4, '+'), (acosh(x), -oo, 4, '+'), (acosh(x**2 + x), oo, 3, '+'),
]


@pytest.mark.parametrize('case', range(len(SERIES)))
def test_series(case: int) -> None:
    e, x0, order_asked, dir = SERIES[case]
    assert _text(lambda: _series(e, x, x0, order_asked, dir)) == _text(lambda: e.series(x, x0, order_asked, dir)), \
        (e, x0)


def test_lazy_series() -> None:
    for e, x0, dir in ((x**Rational(1, 3) + x, 0, '+'), (log(x + sqrt(x)), 0, '+'), (asin(x), 1, '-'), (x**x, 0, '+')):
        ours = _lseries(e, x, x0, dir)
        theirs = e.lseries(x, x0, dir)
        # (the powers of the two are of the same terms, written by the same rules)
        assert [str(t) for t in ours] == [str(t) for _, t in zip(range(4), theirs)], e


def test_orders() -> None:
    pairs: list[tuple[Expr, Expr]] = [
        (order(x*y**2), order(x**2*y)), (order(x**2*y), order(x*y**2)), (order(x**2 + y**2, x, y), x*y),
        (order(x**2*y, x, y), x**3*y**2), (order(x**3*y**2, x, y), x**2*y), (order(x*y, (x, oo), (y, oo)), x/y**2),
        (order((x - Float(0.1))**3, (x, Float(0.1))), Float(1.1)),
        (order((x - Float(0.1))**3, (x, Float(0.1))), (x - Float(0.1))**4),
        (order(x), x**2), (order(1, x), order(x)), (order(x, x, y), order(y, x, y))]
    for o, e in pairs:
        assert isinstance(o, Order)
        assert _contains(o, e) is o.contains(e), (o, e)
        assert _text(lambda: _in(o, e)) == _text(lambda: e in o), (o, e)


LEADING: list[Expr] = [
    digamma(1/x), digamma(-1/x), digamma(I/x), digamma(-log(x)/x), loggamma(1/x), exp(digamma(1/x)), erf(1/x),
    erf(I/x), erf((1 + I)/x), Ei(1/x), Ei(-1/x), Ei(I/x), log(x)*digamma(3/x), exp(exp(digamma(digamma(1/x))))]


@pytest.mark.parametrize('case', range(len(LEADING)))
def test_leading_terms(case: int) -> None:
    e = LEADING[case]
    assert _text(lambda: _call('leading', e, Tuple(x))) == _text(lambda: e.as_leading_term(x)), e


def test_waves_and_bounds() -> None:
    for e, z0 in ((sqrt(x)*besselj(0, x), oo), (bessely(1, 2*x), oo), (besselj(0, x)*bessely(0, x), oo),
                  (besselj(b, x), oo), (sin(x), oo), (besselj(0, x), Integer(0)), (besselj(0, 1/x), oo)):
        assert _text(lambda: _optional(_call('bessel_in_waves', e, x, z0, Symbol('-')))) == \
            _text(lambda: bessel_in_waves(e, x, z0, '-')), e
    for e, found in ((exp(sin(x))*cos(x), AccumBounds(-E, E)), (sin(x)*sin(sqrt(2)*x), AccumBounds(-1, 1)),
                     (sin(x) + cos(x), AccumBounds(-2, 2)), (2*sin(x), AccumBounds(-2, 2))):
        assert _bounds_are_values(e, found, x, oo, '-') is bounds_are_values(e, found, x, oo, '-'), e
    for e in (sin(x), sin(x) + 2, sin(x) + 1, abs_(sin(x)) - Rational(1, 2), sin(x) + sin(sqrt(2)*x), sign(sin(x))):
        for within in (True, False):
            assert _takes_both_signs(e, x, oo, '-', within) is takes_both_signs(e, x, oo, '-', within), (e, within)


def test_tractable_forms() -> None:
    # (an integer first parameter and a symbolic one, along the real and the imaginary axis)
    for node in (whitw(Rational(1, 3), Rational(1, 4), X), whitw(b, Rational(1, 4), 2*X),
                 whitw(Rational(1, 3), Rational(1, 4), I*X), besselj(0, X), loggamma(X)):
        ours = _optional(rc.logic_call('series', [Symbol('tractable_at_infinity'), node, X]))
        assert str(ours) == str(tractable_at_infinity(node, node.args, X)), node


def test_the_point_at_complex_infinity_keeps_its_errors() -> None:
    assert _text(lambda: _limit(1/x, x, zoo)) == _text(lambda: limit(1/x, x, zoo))
