"""The open bugs of the definite integrals in the Rust port, against the
Python on the inputs of its regression tests
(``integrals/tests/test_open_bugs_b.py``, ``test_open_bugs_e.py``,
``test_open_bugs_g.py``, ``test_integral_node.py``)."""
from __future__ import annotations

import random
import re
from typing import Any, Callable, Optional, Sequence

import pytest

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import (E, EulerGamma, Expr, Float, Function, I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt)
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import Abs, Chi, Ci, DiracDelta, cos, cosh, exp, log, sin, sinh
from sympy_extras.integrals import definite as D
from sympy_extras.integrals.conditions import sample_values
from sympy_extras.integrals.definite import definite_integral, set_integral, verify_numerically
from sympy_extras.integrals.integral import Integral, is_unevaluated
from sympy_extras.integrals.mellin import mellin_transform
from sympy_extras.sets import FiniteSet, Interval, Reals, Set, Union

from ..conftest import load

rc = load("sympy_extras_rs.core")

x, y, z, t, u = (Symbol(name) for name in 'x y z t u'.split())
a, b, c, d, p = (Symbol(name) for name in 'a b c d p'.split())
q = Symbol('q', positive=True)
ZERO, ONE = Integer(0), Integer(1)
NONE = Symbol('NONE')


def _text(f: Callable[[], Any]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    if found is None or found == NONE:
        return 'None'
    if isinstance(found, tuple):
        found = Tuple(*found)
    return re.sub(r'\b_?([a-zA-Z]+)_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Any], python: Callable[[], Any]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _op(call: str, name: str, *args: Basic) -> Any:
    return rc.logic_call(call, [Symbol(name), *args])


def _definite(f: Expr, v: Symbol, lower: Expr, upper: Expr, assumptions: Sequence[Boolean] = ()) -> Any:
    return _op('definite', 'integral', f, v, lower, upper, Tuple(*assumptions), Tuple())


#: the integrals, with whether they have a value
INTEGRALS: list[tuple[Expr, tuple[Symbol, Expr, Expr], list[Boolean], bool]] = [
    # sympy/sympy#30869: a rational coefficient made a parameter; whole periods shorter than 2*pi
    (log((1 + cos(x)/2)/(1 - cos(x)/2))/cos(x), (x, ZERO, pi), [], True),
    (1/(1 - q**2*cos(x)**2), (x, ZERO, pi), [q < 1], True),
    # sympy/sympy#30448: sines and cosines over a linear denominator
    ((exp(I*x) + exp(-I*x) + 1)/(a + b*x), (x, ZERO, 2*pi), [], True),
    # sympy/sympy#31320: a finite sum of delta functions
    (Sum(DiracDelta(x - y), (y, 1, 3))/2, (x, ZERO, Integer(5)), [], True),
    (Sum(DiracDelta(x - y), (y, 1, 3)), (x, ZERO, Integer(5)), [], True),
    # sympy/sympy#22487: cosines of x and x**2
    ((cos(x**2) - cos(x))/x**2, (x, -oo, oo), [], True),
    ((cos(x**2) - cos(x))/x**2, (x, ZERO, oo), [], True),
    # the cuts of nested powers and of logarithms of exponentials
    ((z**(I/2))**I, (z, ZERO, ONE), [], True),
    (log(z**I)**2, (z, ZERO, ONE), [], True),
    (log(z)/z**2, (z, -I, Integer(-1)), [], True),
    (exp(I*t)**I, (t, ZERO, 4*pi), [], True),
    (exp(-I*t/2)**I, (t, ZERO, 4*pi), [], True),
    (exp(-I*t/2)**I*exp(-t), (t, ZERO, 4*pi), [], True),
    (log(exp(I*t))**2, (t, ZERO, 4*pi), [], True),
    # sympy/sympy#6875: squares of the hyperbolic secant and cosecant
    (x**2/cosh(x)**2, (x, ZERO, oo), [], True),
    (x**2/sinh(x)**2, (x, ZERO, oo), [], True),
    (x**3/cosh(2*x)**2, (x, ZERO, oo), [], True),
    (x**a/cosh(x)**2, (x, ZERO, oo), [], True),
    # sympy/sympy#6524: a Gaussian with products of parameters
    (exp(-2*c*d*x*(1 - x) - 2*c*x), (x, ZERO, p), [], True),
    # the cosine integrals as series
    ((EulerGamma + log(z) - Ci(z))/z, (z, ZERO, Integer(2)), [], True),
    ((Chi(z) - EulerGamma - log(z))/z, (z, ZERO, ONE), [], True)]


@pytest.mark.parametrize('case', range(len(INTEGRALS)))
def test_definite_integrals(case: int) -> None:
    f, (v, lower, upper), assumptions, found = INTEGRALS[case]
    text = _agree(lambda: _definite(f, v, lower, upper, assumptions),
                  lambda: definite_integral(f, (v, lower, upper), assumptions or None))
    assert ('Integral' not in text) is found or 'Piecewise' in text


def test_logarithmic_substitution_sympy_31029() -> None:
    # (its antiderivative is that of manualintegrate)
    f = 1/(x*sqrt(1 - log(x)**2))
    assert _agree(lambda: _definite(f, x, ONE, E), lambda: definite_integral(f, (x, 1, E))) == 'pi/2'


def test_square_root_of_one_plus_sine_sympy_5677() -> None:
    f = sqrt(2 + 2*sin(x))
    _agree(lambda: _definite(f, x, -pi/2, pi), lambda: definite_integral(f, (x, -pi/2, pi)))


def test_quadrature_of_a_chirp() -> None:
    f = (cos(x**2) - cos(x))/x**2
    expected = D._quadrature(f, x, ZERO, oo)
    found = _op('definite', 'quadrature', f, x, ZERO, oo, Tuple())
    assert expected is not None and found != NONE
    assert abs(complex(float(found.args[0]), float(found.args[1])) - expected) < 1e-8


def test_selberg_integral_at_beta_zero_sympy_6416() -> None:
    for flags in ({'real': True}, {}):
        t1, t2, t3 = (Symbol(name, **flags) for name in ('t1', 't2', 't3'))
        f = Abs((t1 - t2)*(t1 - t3)*(t2 - t3))
        rust: Expr = f
        python: Expr = f
        for v in (t1, t2, t3):
            rust, python = _definite(rust, v, ZERO, ONE), definite_integral(python, (v, 0, 1))
            if v == t1:
                for left, right in ((Rational(1, 5), Rational(4, 5)), (Rational(7, 8), Rational(3, 4)),
                                    (Rational(-1, 2), Rational(1, 3)), (Integer(2), Rational(-1, 3))):
                    at: list[tuple[Expr, Expr]] = [(t2, left), (t3, right)]
                    assert rust.subs(at) == python.subs(at), at
        assert rust == python == Rational(1, 30)


def test_samples_at_distinct_values() -> None:
    t1, t2, t3 = (Symbol(name, real=True) for name in ('t1', 't2', 't3'))
    f = Abs((t1 - t2)*(t1 - t3)*(t2 - t3))
    wrong = (t2 - t3)*(6*t2*t3 - 3*t2 - 3*t3 + 2)/6
    square = (t2 > 0) & (t3 > 0) & (t2 < 1) & (t3 < 1)
    assert str(_op('definite', 'verify', wrong, f, t1, ZERO, ONE, Tuple(square), Integer(3), Tuple(t2, t3))) == 'False'
    assert verify_numerically(wrong, f, t1, ZERO, ONE, [square], samples=3, inside=[t2, t3]) is False
    for seed in ('a', 'b', 'c', 'd'):
        def python() -> Optional[Tuple]:
            values = sample_values([t2, t3], [square], random.Random(seed))
            return None if values is None else Tuple(*[Tuple(s, v) for s, v in values.items()])
        _agree(lambda: _op('conditions', 'sample_values', Tuple(t2, t3), Tuple(square), Symbol(seed)), python)


def test_integrals_over_sets_sympy_9189() -> None:
    cases: list[tuple[Expr, Set]] = [
        (ONE, Union(Interval(1, 2), Interval(3, 5))), (x, Union(Interval(0, 2), Interval(1, 3))),
        (exp(-x**2), Reals), (x**2, Union(Interval(-1, 0), FiniteSet(5), Interval(2, 3))), (x, FiniteSet(1, 2)),
        (x, Union(Interval(0, a), Interval(1, b)))]
    for f, domain in cases:
        _agree(lambda: _op('definite', 'set_integral', f, x, domain, Tuple()), lambda: set_integral(f, x, domain))


def test_decimals_quickly_sympy_14637() -> None:
    f = Float('9.06603243541811e-6')*x**2*exp(-Float('2.26650810885453e-6')*x**2)
    lower = Float('10360.5809078537')
    found = rc.logic_call('floats', [Symbol('definite'), Symbol('integral'), f, x, lower, oo, Tuple(), Tuple()])
    ours, theirs = numeric_value(found, 53), numeric_value(definite_integral(f, (x, lower, oo)), 53)
    assert ours is not None and theirs is not None
    assert abs(complex(ours) - complex(theirs)) < 1e-12*abs(complex(theirs))


def test_absolute_value_orders() -> None:
    r, s = Symbol('r', real=True), Symbol('s', real=True)
    cases: list[tuple[Expr, list[Boolean]]] = [
        (pi*x*Abs(x - r), []), (sqrt(2)*x*Abs(x - r), []), (x*Abs(x - r), [r > 0]), (Abs(x - a), []),
        (Abs((x - r)*(2*x - 1)), []), (Abs(x - r)*Abs(x - s), [r < s]), (Abs(x**2 - r), []), (Abs(x)*sin(x), []),
        (exp(x)*Abs(x - r), [])]
    for f, assumptions in cases:
        def python() -> Optional[tuple[Expr, Boolean]]:
            found = D._absolute_value_orders(f, x, ZERO, ONE, assumptions)
            return None if found is None else (found.value, found.condition)
        _agree(lambda: _op('definite', 'absolute_value_orders', f, x, ZERO, ONE, Tuple(*assumptions)), python)


def test_iterated_integrals() -> None:
    # sympy/sympy#6427 and sympy/sympy#5741
    delta = Integral(Integral(Integral(DiracDelta(x - y - z), y, 0, 1), x, 0, 1), z, 0, oo)
    product = Integral(Integral(Integral(sin(x*y*z), x, 0, pi), y, 0, pi), z, 0, pi)
    # (the value itself: the Python leaves the outer integral unevaluated when its time is up, on a loaded machine
    # with a time scale of 4 too)
    assert _op('root_sum', 'doit', delta) == Rational(1, 2)
    assert 'Integral' not in _agree(lambda: _op('root_sum', 'doit', product), product.doit)


def test_undefined_functions_sympy_6407() -> None:
    f = Function('f')
    cases: list[tuple[Expr, Expr, Expr]] = [
        (f(t).diff(t), ZERO, x), (f(x).diff(x).subs(x, x - t), ZERO, x), (t*f(t), ZERO, ONE),
        (f(t)*f(t).diff(t), a, b), (f(t).diff(t)/t, ONE, Integer(2)), (f(t).diff(t), ZERO, oo)]
    for g, lower, upper in cases:
        _agree(lambda: _definite(g, t, lower, upper), lambda: definite_integral(g, (t, lower, upper)))
    assert _definite(f(t).diff(t), t, ZERO, x) == f(x) - f(0)
    assert is_unevaluated(_definite(t*f(t), t, ZERO, ONE))


def test_series_of_an_indefinite_integral_sympy_11394_11388() -> None:
    v = Symbol('v', positive=True)
    cases: list[tuple[Integral, Symbol, Expr, int, str]] = [
        (Integral(exp(x), x), x, ZERO, 6, '+'), (Integral(-cos(x), x), x, ZERO, 6, '+'),
        (Integral(exp(v), v), v, ZERO, 3, '+'), (Integral(exp(x), x), x, ONE, 3, '+'),
        (Integral(exp(x), x), x, ZERO, 3, '-'), (Integral(exp(-x), x), x, oo, 3, '+'),
        (Integral(1/(1 + x**2), x), x, oo, 4, '+')]
    for node, s, point, n, direction in cases:
        text = _agree(lambda: _op('series', 'series', node, s, point, Integer(n), Symbol(direction)),
                      lambda: node.series(s, point, n, dir=direction))
        assert 'Integral' not in text


def test_change_of_variable_of_an_indefinite_integral() -> None:
    cases: list[tuple[Integral, Expr]] = [
        (Integral(exp(x), x), 2*u), (Integral(exp(x), x), u), (Integral(exp(x), x), u**2), (Integral(exp(x), x), x + 1),
        (Integral(exp(x*u), x), 2*u), (Integral(exp(x), x), Integer(2)), (Integral(exp(x), x), u + t),
        (Integral(exp(x), x, ZERO, ONE), 2*u)]
    for node, new in cases:
        _agree(lambda: _op('integral', 'subs', node, x, new), lambda: node.subs(x, new))
    assert _op('integral', 'subs', cases[0][0], x, 2*u) == Integral(2*exp(2*u), u)


def test_kernels_of_the_squared_hyperbolic_functions() -> None:
    s = Symbol('s')
    for f in (1/cosh(x)**2, 1/sinh(x)**2, 1/cosh(3*x)**2, 1/sinh(x**2)**2):
        def python() -> Optional[tuple[Expr, Expr, Expr, Boolean]]:
            found = mellin_transform(f, x, s)
            return None if found is None else (found.transform, found.strip[0], found.strip[1], found.condition)
        assert _agree(lambda: _op('mellin', 'transform', f, x, s), python) != 'None'
