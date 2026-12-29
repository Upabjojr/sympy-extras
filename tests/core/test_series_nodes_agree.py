"""The series, leading terms, derivatives and expansions of nodes the Rust
core refused, against the Python: ``nseries`` of ``Piecewise`` and of the
classes without a method, the argument going to an infinity
logarithmically only, the derivative of ``LambertW`` in its branch and its
singularities, the derivative of ``Mod``, the complex expansion of nodes
with arguments which are not expressions, the B-splines of a negative
index, ``ceiling`` and ``floor`` at infinity."""

from __future__ import annotations

from typing import Any

import pytest

from ..conftest import load
from .test_rewrites_misc_agree import outcome


def _call(op: str, *args: Any) -> str:
    from sympy_extras.core import Symbol
    rc = load("sympy_extras_rs.core")
    return outcome(lambda: rc.sstr(rc.logic_call('series', [Symbol(op), *args])))


def _nodes() -> list[Any]:
    from sympy_extras.concrete.expr_with_limits import product_, sum_
    from sympy_extras.core import Function, Integer, Symbol
    from sympy_extras.core.relational import gt, lt
    from sympy_extras.functions import cos, exp, li, max_, min_, piecewise, sin, subfactorial
    x, y, i = Symbol('x'), Symbol('y'), Symbol('i', integer=True)
    f = Function('f')
    return [piecewise((exp(x), lt(x, 1)), (sin(x), True)), piecewise((cos(x), gt(y, 0)), (1/(1 - x), True)),
            piecewise((x + 1, lt(x, 1)), (x**2, True)), x*piecewise((sin(x), gt(y, 0)), (y, True)), sum_(x**i, (i, 0, y)),
            product_(x + i, (i, 1, y)), max_(x, y), min_(x, 1), subfactorial(x), f(x)*exp(x), f(x + 1), li(x + 2),
            sum_(x*i, (i, 1, 3)) + sin(x), Integer(3)*x]


@pytest.mark.parametrize("index", range(14))
def test_nseries_and_leading_terms(rust: Any, index: int) -> None:
    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.core.limits import limit
    e, x = _nodes()[index], Symbol('x')
    for n in (1, 4):
        assert _call('nseries', e, x, Integer(n)) == outcome(lambda: e.nseries(x, n=n)), (e, n)
    assert _call('leading', e, Tuple(x)) == outcome(lambda: e.as_leading_term(x)), e
    # (an UnknownSignError of the Rust comes through the bridge as its base class)
    wanted = outcome(lambda: limit(e, x, Integer(0))).replace('UnknownSignError', 'NotImplementedError')
    assert _call('limit', e, x, Integer(0), Symbol('+')) == wanted, e


def test_arguments_going_to_infinity_logarithmically(rust: Any) -> None:
    from sympy_extras.core import Function, Integer, Rational, Symbol, oo
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import Li, airyai, besselj, erf, erfc, exp, gamma, harmonic, li, log, zeta
    from sympy_extras.functions.special.hyper import hyper
    x, logx = Symbol('x'), Symbol('logx')
    X = Symbol('X', positive=True)
    f = Function('f')
    third = Rational(1, 3)
    for e in (f(1 + x + log(x)), f(log(x)), erf(log(x) + x), erfc(log(x)), exp(x + log(x)), airyai(log(x)),
              harmonic(x + log(x)), besselj(third, log(x) + x), zeta(log(x) + x, 2), zeta(3, log(x) + x),
              f(log(x), x), f(x + log(x), x**2), hyper((third,), (2*third,), log(x) + x)):
        for n in (1, 3):
            assert _call('nseries_logx', e, x, Integer(n), logx) == outcome(lambda: e.nseries(x, n=n, logx=logx)), (e, n)
    for e in (Li(1/X), li(1/X), gamma(log(X))/X, erf(log(X)), f(log(X))):
        for point in (Integer(0), oo):
            assert _call('limit', e, X, point, Symbol('+')) == outcome(lambda: limit(e, X, point)), (e, point)


def test_lambertw_in_its_branch(rust: Any) -> None:
    from sympy_extras.core import E, Integer, Rational, Symbol, Tuple, oo
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import LambertW, sin
    rc = load("sympy_extras_rs.core")
    x, k = Symbol('x'), Symbol('k', integer=True)
    for e in (LambertW(x, k), LambertW(2, x), LambertW(x, x**2), LambertW(sin(x), k + 1), LambertW(x), LambertW(x, -1),
              LambertW(x**2 + 1, 2), LambertW(1/x, 1)):
        for s in (x, k):
            assert outcome(lambda: rc.sstr(rc.diff(e, s))) == outcome(lambda: e.diff(s)), (e, s)
        for point in (Integer(0), Rational(1, 3), Integer(1), -1/E, oo):
            got = outcome(lambda: rc.logic_call('is_meromorphic', [e, x, point]))
            # (the binding gives 0 for None)
            assert ('None' if got == '0' else got) == outcome(lambda: e.is_meromorphic(x, point)), (e, point)
        assert _call('leading', e, Tuple(x)) == outcome(lambda: e.as_leading_term(x)), e
        assert _call('nseries', e, x, Integer(3)) == outcome(lambda: e.nseries(x, n=3)), e
        assert _call('limit', e, x, Integer(0), Symbol('+')) == outcome(lambda: limit(e, x, Integer(0))), e


def test_derivative_of_mod(rust: Any) -> None:
    from sympy_extras.core import Symbol
    rc = load("sympy_extras_rs.core")
    x, y = Symbol('x'), Symbol('y')
    for e in (x % 3, x % y, (x**2) % y, (x*y) % (x + 1), 2 % x, (x % 3)**2):
        for s in (x, y):
            assert outcome(lambda: rc.sstr(rc.diff(e, s))) == outcome(lambda: e.diff(s)), (e, s)


def test_complex_expansion_of_nodes_with_tuples_and_conditions(rust: Any) -> None:
    from sympy_extras.core import Integer, Rational, Symbol, expand
    from sympy_extras.core.relational import lt
    from sympy_extras.functions import piecewise
    from sympy_extras.functions.special.hyper import hyper, meijerg
    rc = load("sympy_extras_rs.core")
    x, a, b, r = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('r', real=True)
    half, one = Rational(1, 2), Integer(1)
    for e in (hyper((a, b), (a + 1,), x), hyper((one, one), (Integer(3),), x), hyper((half,), (), r), x*hyper((a,), (b,), r),
              meijerg((one,), (), (half,), (Integer(0),), x), piecewise((x + 1, lt(x, 1)), (x**2, True)),
              piecewise((x, lt(r, 1)), (a, True))):
        assert outcome(lambda: rc.sstr(rc.expand(e, complex=True))) == outcome(lambda: expand(e, complex=True)), e


def test_bsplines_of_a_negative_index(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.functions.special.bsplines import bspline_basis
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    knots = [Integer(k) for k in (0, 1, 2, 4, 5)]
    for d in range(3):
        for n in range(-7, 0):
            got = outcome(lambda: rc.sstr(rc.logic_call('bspline_basis', [Integer(d), Tuple(*knots), Integer(n), x])))
            assert got == outcome(lambda: bspline_basis(d, knots, n, x)), (d, n)


def test_rounding_at_infinity(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol, oo
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import ceiling, floor, frac
    X = Symbol('X', positive=True)
    for e in (ceiling(X), floor(X**2), frac(X), floor(X) + 1/X):
        assert _call('aseries', e, X, Integer(4), Integer(0), Symbol('False')) == outcome(lambda: e.aseries(X, n=4)), e
        assert _call('limit', e/X**2, X, oo, Symbol('+')) == outcome(lambda: limit(e/X**2, X, oo)), e


def test_the_variable_of_an_order_term_is_printed(rust: Any) -> None:
    """``O(1, x)``: read back, ``O(1)`` is another object."""
    from sympy_extras.core import Integer, Symbol, oo
    from sympy_extras.core.order import order
    from sympy_extras.functions import exp, sin
    rc = load("sympy_extras_rs.core")
    x, y, b = Symbol('x'), Symbol('y'), Symbol('b')
    for e in (order(Integer(1), x), order(x), order(x**b, x), order(x**2*y, x), order(x*y), order(1/x, (x, oo)),
              order(Integer(1), x, y), (x**b*exp(x)).series(x, 0, 3), sin(x).series(x, 0, 0)):
        assert rc.sstr(e) == str(e), str(e)


def test_unevaluated_derivative_at_a_point(rust: Any) -> None:
    # (the variable bound by the Subs was a dependence: the limit of x + Subs(Derivative(f(x), x), x, 0) at oo was -oo)
    from sympy_extras.core import Derivative, Function, Integer, Subs, Symbol, Tuple, oo
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import subfactorial
    rc = load("sympy_extras_rs.core")
    f = Function('f')
    for x in (Symbol('x'), Symbol('X', positive=True)):
        for value in (f(x), subfactorial(x)):
            s = Subs(Derivative(value, x), x, 0)
            for e in (s + 1/x, s*x + 1, 1 + s/x, s + x, s - x, s*x):
                # (as expressions: the cache of Python may give an equal one with another bound variable)
                assert rc.logic_call('series', [Symbol('leading'), e, Tuple(x)]) == e.as_leading_term(x), e
            for e in (s + 1/x, s + x, s - x, s*x, s*x + 1, 1 + s/x, s/x, s*x**2):
                for point in (Integer(0), oo):
                    got = rc.logic_call('series', [Symbol('limit'), e, x, point, Symbol('+')])
                    assert got == limit(e, x, point), (e, point)


def test_rounding_series_at_zero(rust: Any) -> None:
    # (the order term was added to the bounds as a term, not by their arithmetic)
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.functions import ceiling, floor
    k = Symbol('k', positive=True)
    for e in (floor(1/k), ceiling(1/k), floor(k + 1/k), floor(k), floor(1/k**2)):
        assert _call('series', e, k, Integer(0), Integer(4), Symbol('+')) == outcome(lambda: e.series(k, 0, 4)), e


def test_sum_as_a_numerical_coefficient(rust: Any) -> None:
    # (the factor Sum(i, (i, 1, 3)) counts with its value 6 when the terms are ordered)
    from sympy_extras.concrete.expr_with_limits import sum_
    from sympy_extras.core import Add, Symbol, pi, sqrt
    rc = load("sympy_extras_rs.core")
    x, i = Symbol('x'), Symbol('i', integer=True)
    s = sum_(i, (i, 1, 3))
    for e in (Add(x, x*s), x*s + x, x**2*s + x, x*s + pi*x, sqrt(2)*x + x*s, 7*x + x*s):
        assert rc.sstr(e) == str(e)


def test_rounding_series_at_infinity(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol, oo
    from sympy_extras.functions import ceiling, elliptic_f, floor
    rc = load("sympy_extras_rs.core")
    for x in (Symbol('x'), Symbol('r', real=True), Symbol('X', positive=True)):
        for g in (ceiling, floor):
            for e in (g(x), g(x**2), 2*g(x) + 1/x):
                assert _call('series', e, x, oo, Integer(3), Symbol('+')) == outcome(lambda: e.series(x, oo, 3)), e
            for e in (g(x), g(x**2)):
                got = _call('aseries', e, x, Integer(4), Integer(0), Symbol('False'))
                assert got == outcome(lambda: e.aseries(x, n=4)), e
    for g in (ceiling, floor):
        assert rc.numeric_value(g(elliptic_f(2, 1)), 80) is None
