"""Algebraic functions over exponential towers (integration round 32,
task RTE): radicals of several radicands mixing ``x`` with ``exp(x)``
(:mod:`..mixed_exponential`). Every integrand here made ``risch_integrate``
raise ``NotImplementedError`` ("Couldn't find an elementary transcendental
extension") before. Each antiderivative is checked by differentiation,
evaluated with mpmath at real, negative and complex points (the radicals
on their principal branches); each nonelementary verdict names the theorem
it rests on."""
from __future__ import annotations

from typing import Final

from sympy_extras.core import I, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import atan, exp, log, sqrt
from sympy_extras.integrals.risch.mixed_exponential import integrate_mixed_radicals, mixed_exponential_antiderivative
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate

x = Symbol('x')
E: Final[Expr] = exp(x)

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(-13, 10), Rational(23, 10),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I,
                              Rational(1, 2) + 4*I, Rational(5, 2) + I/3, -4 + I/5]


def _value(e: Expr, point: Expr) -> complex:
    found = numeric_value(e.subs(x, point), 100)
    assert found is not None, (e, point)
    return complex(found)


def _is_antiderivative(F: Expr, f: Expr) -> bool:
    """``F' == f`` at the points (the derivative symbolic, the values by
    mpmath at 100 bits)."""
    d = diff(F, x) - f
    for p in _POINTS:
        if abs(_value(d, p)) > 1e-15*(1 + abs(_value(f, p))):
            return False
    return True


def _check(f: Expr) -> Expr:
    """The elementary antiderivative of ``f`` by ``risch_integrate``,
    checked."""
    F = risch_integrate(f, x)
    assert not F.has(NonElementaryIntegral), (f, F)
    assert _is_antiderivative(F, f), (f, F)
    return F


def _nonelementary(f: Expr) -> None:
    """``f`` proved nonelementary, the elementary part checked."""
    A, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral), (f, A, rest)
    if A != 0:
        assert _is_antiderivative(A, f - rest.function), (f, A, rest)


def test_several_radicands_elementary() -> None:
    # sqrt(exp(x) - x)*sqrt(exp(x) + x) and its relatives raised
    # NotImplementedError: the components y1**a1*y2**a2 of the integrand
    # are integrals over the fields of one radical each (Galois projections
    # of the Kummer extension; module docstring)
    for F in [sqrt(E + x)*sqrt(E - x)*exp(-x), x*sqrt(E + x)*sqrt(E - x),
              sqrt(E + x)*(E - x)**Rational(1, 3), sqrt(x)*sqrt(x + E) + 2*sqrt(x)]:
        f = diff(F, x)
        found = integrate_mixed_radicals(f, x)
        assert found is not None and found[1] == 0, (F, found)
        assert _is_antiderivative(found[0], f), (F, found)
        _check(f)
    # logarithms (residues and units of the curve z**2 = t**2 - x**2 of the
    # product) and arc tangents
    _check(diff(log(sqrt(E + x) + sqrt(E - x)), x))
    _check(diff(atan(sqrt(E + x)/sqrt(E - x)), x))
    _check(diff(log(sqrt(E + x) - 1) + sqrt(E - x), x))
    assert mixed_exponential_antiderivative(diff(x*sqrt(E + x)*sqrt(E - x), x), x) is not None


def test_several_radicands_nonelementary() -> None:
    # the component of y1*y2 (y1**2 = t + x, y2**2 = t - x) has no
    # elementary integral over QQ(x, t)(z), z**2 = t**2 - x**2 (the
    # verdict of radical_tower on that curve: no solution of the
    # parametric Risch differential equation with the units of its free
    # orbits); by the projection theorem of the module docstring the whole
    # integral has none
    _nonelementary(sqrt(E - x)*sqrt(E + x))
    _nonelementary(sqrt(E + x) + sqrt(E - x))
    _nonelementary(1/(sqrt(E + x) + sqrt(E - x)))
    _nonelementary(sqrt(E + x)/sqrt(E - x))
    _nonelementary(sqrt(E + x)*(E - x)**Rational(1, 3))
    # an elementary component next to a nonelementary one: the part of
    # sqrt(x) alone is integrated, that of sqrt(x)*sqrt(x + exp(x)) is not
    A, rest = risch_integrate_separate(sqrt(x)*sqrt(x + E) + sqrt(x), x)
    assert isinstance(rest, NonElementaryIntegral)
    assert _is_antiderivative(A, sqrt(x))


def test_dependent_radicals_are_refused() -> None:
    # sqrt(exp(x) + x)*sqrt(x**2*exp(x) + x**3) is +-x*(exp(x) + x): the
    # radicals are dependent and the decomposition into components is not
    # unique, so nothing is decided by it
    assert integrate_mixed_radicals(sqrt(E + x)*sqrt(x**2*E + x**3), x) is None
