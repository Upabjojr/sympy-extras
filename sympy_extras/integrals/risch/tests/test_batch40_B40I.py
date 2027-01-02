"""Batch 40, task B40I: exponentials of a radical (round 32, task RTE)
with parameters and with the radicals of other radicands outside the
exponent, which :func:`integrate_exponential_of_radical` refused.

A radical ``z = y_2`` of another radicand outside the exponent
``v = r*y**s`` enters the Risch differential equation of the coefficient
of ``theta**m*z`` as a twist, ``Db + (Dz/z)*b + m*Dv*b = a``: the
automorphisms of ``K(y, y_2)`` over ``K(y)`` commute with ``D`` and with
the product by ``Dv``. Each antiderivative is checked by differentiation
with mpmath at real points of both signs and complex points, and at
values of the parameter of both signs and complex.
"""
from __future__ import annotations

from typing import Final

from sympy_extras.core import I, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.relational import eq
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import Piecewise, exp, sqrt
from sympy_extras.integrals.risch.mixed_exponential import integrate_exponential_of_radical
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate_separate

x = Symbol('x')
a = Symbol('a')
E: Final[Expr] = exp(x)
Y: Final[Expr] = sqrt(x + E)

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(-13, 10), Rational(23, 10),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I]
_VALUES: Final[list[Expr]] = [Rational(3, 2), Rational(-2, 3), 1 + I/2]


def _value(e: Expr) -> complex:
    found = numeric_value(e, 120)
    assert found is not None, e
    return complex(found)


def _is_antiderivative(F: Expr, f: Expr) -> bool:
    d = diff(F, x) - f
    for p in _POINTS:
        for value in _VALUES:
            at = {x: p, a: value}
            if abs(_value(d.subs(at))) > 1e-15*(1 + abs(_value(f.subs(at)))):
                return False
    return True


def test_parameters() -> None:
    for F in [x*exp(a*Y), Y*exp(a*Y), exp(sqrt(x + a*E))*x, exp(2*sqrt(E + a**2*x**2/4))/(x*(sqrt(E + a**2*x**2/4)
                                                                                                - a*x/2))]:
        f = diff(F, x)
        found = integrate_exponential_of_radical(f, x)
        assert found is not None and found[1] == 0, (F, found)
        assert _is_antiderivative(found[0], f), (F, found)
    # exp(a*y) is nonelementary for a != 0 (the verdict of Risch's
    # algorithm is the one of generic values of the parameters, as for
    # exp(a*x**2))
    assert integrate_exponential_of_radical(exp(a*Y), x) == (0, NonElementaryIntegral(exp(a*Y), x))
    # an antiderivative which divides by a parameter: the value a = 0
    # has its own case (Y there, the integrand being Y')
    found = integrate_exponential_of_radical(diff(exp(a*Y)/a, x), x)
    assert found == (Piecewise((Y, eq(a, 0)), (exp(a*Y)/a, True)), 0)


def test_other_radicands() -> None:
    for F in [sqrt(E - x)*exp(Y), x*sqrt(x)*exp(Y), sqrt(x)*exp(2*Y)/(x + 1), (E + 2)**Rational(1, 3)*Y*exp(Y),
              sqrt(x*E)*exp(Y), exp(2*sqrt(E + x**2/4))*sqrt(x + 1)/(x*(sqrt(E + x**2/4) - x/2)),
              sqrt(x)*exp(Y) + sqrt(E - x)*exp(-Y)]:
        f = diff(F, x)
        found = integrate_exponential_of_radical(f, x)
        assert found is not None and found[1] == 0, (F, found)
        assert _is_antiderivative(found[0], f), (F, found)
        A, rest = risch_integrate_separate(f, x)
        assert rest == 0 and _is_antiderivative(A, f), (F, A, rest)
    # sqrt(E - x)*exp(y): the coefficient of theta*z, z = sqrt(E - x), needs
    # b in K(y) with D(b*z) + D(y)*b*z = z; b*z has no pole at a finite
    # place (none in the data, D(y) regular there) and vanishes above
    # t = oo, where D(y) has a pole of order 1/2 and dominates: b = 0, no
    # solution
    found = integrate_exponential_of_radical(sqrt(E - x)*exp(Y), x)
    assert found == (0, NonElementaryIntegral(sqrt(E - x)*exp(Y), x))
    # the elementary part apart (another power of theta; in the same
    # coefficient the sum has no solution, and the whole coefficient is
    # left)
    found = integrate_exponential_of_radical(diff(sqrt(x)*exp(2*Y), x) + sqrt(E - x)*exp(Y), x)
    assert found is not None and found[0] == sqrt(x)*exp(2*Y)
    assert found[1] == NonElementaryIntegral(sqrt(E - x)*exp(Y), x)
    f = diff(sqrt(x)*exp(Y), x) + sqrt(x)*exp(Y)
    assert integrate_exponential_of_radical(f, x) == (0, NonElementaryIntegral(f, x))
