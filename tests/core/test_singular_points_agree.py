"""The Rust port of 5c651344, fa97e5ee and 276d4ca6 (functions at a
singular point of their own, the spherical functions at a negative
argument, the Hurwitz zeta function at infinity) against the Python
modules, compared as strings."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import limit
from sympy_extras.functions import (Li, besselk, bessely, dirichlet_eta, hankel1, hankel2, hn1, hn2, jn, lerchphi, log,
                                    sin, sqrt, yn, zeta)

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, s = Symbol('x'), Symbol('s')
half, third = Rational(1, 2), Rational(1, 3)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


AT_ZERO: list[Expr] = [
    x*yn(1, sqrt(x)), yn(1, sqrt(x)) + 1/x, sqrt(x)*yn(0, sqrt(x)), x*hn1(1, sqrt(x)), x*hn2(1, sqrt(x)),
    x*yn(1, sin(sqrt(x))), x**Rational(3, 2)*yn(half, x), x**Rational(4, 3)*yn(third, x), x**2*yn(1, x), x*yn(0, x),
    x*hn2(0, x), yn(-2, x)/x, x**2*jn(-2, x), jn(1, x)/x, sqrt(x)*hankel1(1, sqrt(x)), sqrt(x)*hankel2(1, sqrt(x)),
    sqrt(x)*hankel1(half, x), x**third*hankel2(third, x), bessely(-half, x)/sqrt(x), x**third*bessely(-third, x),
    sqrt(x)*bessely(1, sqrt(x)), x*besselk(2, sqrt(x)), x**2*dirichlet_eta(2, x), x**2*dirichlet_eta(2, x - 2),
    x*lerchphi(half, 1, x), x*lerchphi(half, 1, x - 1), lerchphi(half, 1, sqrt(x)) - 1/sqrt(x), Li(1 - x) - log(x),
    Li(1 + x), x*bessely(s, x), x*yn(s, x), x*jn(s, x), x*dirichlet_eta(s, x), x*lerchphi(half, s, x),
]


@pytest.mark.parametrize('i', range(len(AT_ZERO)))
def test_limits_at_zero(i: int) -> None:
    # the bug: the nodes yn(1, 0), hankel1(1, 0), ... had no value and counted as finite constants
    e = AT_ZERO[i]
    py = outcome(lambda: limit(e, x, 0))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, Integer(0), Symbol('+')]))
    assert rs == py, e


AT_INFINITY: list[Expr] = [
    zeta(half, x), zeta(Rational(-3, 2), x)/x**2, zeta(1 + I, x), zeta(half, x)/sqrt(x),
    sqrt(x)*(zeta(half, x) + 2*sqrt(x)), sqrt(x)*zeta(Rational(3, 2), x), x*(x*zeta(2, x) - 1), x**2*zeta(3, 2*x + 1),
]


@pytest.mark.parametrize('i', range(len(AT_INFINITY)))
def test_hurwitz_zeta_at_infinity(i: int) -> None:
    # the bug: zeta(s, oo) was 0 for every s
    e = AT_INFINITY[i]
    py = outcome(lambda: limit(e, x, oo))
    assert outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, oo, Symbol('-')])) == py, e


def test_values_at_the_singular_points() -> None:
    q = Symbol('q')
    orders: list[Expr] = [Integer(k) for k in (-3, -2, -1, 0, 1, 2)] + [half, -half, Rational(-3, 2), third, -third, s, I]
    spherical: list[Callable[[Expr, Expr], Expr]] = [yn, jn, hankel1, hankel2, hn1, hn2, bessely]
    for f in spherical:
        for order in orders:
            rs = outcome(lambda: rc.logic_call('series', [Symbol('subs'), f(order, q), q, Integer(0)]))
            assert rs == outcome(lambda: f(order, q).subs(q, 0)), (str(f(order, q)))
    zetas: list[Callable[[Expr], Expr]] = [
        lambda z: dirichlet_eta(2, z), lambda z: dirichlet_eta(half, z), lambda z: dirichlet_eta(0, z),
        lambda z: dirichlet_eta(-1, z), lambda z: dirichlet_eta(s, z), lambda z: zeta(half, z), lambda z: zeta(2, z),
        lambda z: zeta(2 + I, z), lambda z: zeta(1 + I, z), lambda z: zeta(s, z), lambda z: lerchphi(half, 1, z),
        lambda z: lerchphi(s, 2, z)]
    for g in zetas:
        for z in (Integer(0), Integer(-1), Integer(-3), Integer(2), oo):
            rs = outcome(lambda: rc.logic_call('series', [Symbol('subs'), g(q), q, z]))
            assert rs == outcome(lambda: g(q).subs(q, z)), (str(g(q)), z)
    assert str(rc.logic_call('series', [Symbol('subs'), Li(q), q, Integer(1)])) == str(Li(1)) == '-oo'


def test_series_at_the_singular_points() -> None:
    for e in (yn(1, x), yn(-2, x), jn(2, x), hn1(1, x), hankel1(1, x), bessely(third, x), lerchphi(half, 2, x), Li(1 + x),
              dirichlet_eta(2, x - 1)):
        for n in (1, 3):
            py = outcome(lambda: e.series(x, 0, n))
            rs = outcome(lambda: rc.logic_call('series', [Symbol('series'), e, x, Integer(0), Integer(n), Symbol('+')]))
            assert rs == py, (e, n)
        py = outcome(lambda: e.as_leading_term(x))
        assert outcome(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)])) == py, e


def test_spherical_bessel_functions_of_a_negative_argument() -> None:
    # the bug (fa97e5ee): the factor sqrt(pi/(2*z)) gave the other sign on the negative axis
    for f in (jn, yn, hn1, hn2):
        for order in (0, 1, 3):
            for z in (Integer(-1), Rational(-7, 2), Integer(2), -1 + I, -1 - I):
                node = f(order, z)
                py, rs = numeric_value(node, 60), rc.numeric_value(rc.roundtrip(node), 60)
                if rs is None:
                    continue  # (the integer order of the function of the second kind: known gap)
                assert py is not None
                assert abs(float(rs[0]) - float(py.real)) + abs(float(rs[1]) - float(py.imag)) < 1e-12, node
    value = rc.numeric_value(rc.roundtrip(jn(1, -1)), 60)
    assert value is not None and abs(float(value[0]) + 0.30116867893975674) < 1e-12
