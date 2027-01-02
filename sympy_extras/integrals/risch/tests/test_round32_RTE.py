"""Algebraic functions over exponential towers (integration round 32,
task RTE): radicals of several radicands mixing ``x`` with ``exp(x)``, and
exponentials of a radical whose radicand mixes them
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
from sympy_extras.integrals.risch.mixed_exponential import (integrate_exponential_of_radical, integrate_mixed_radicals,
                                                             mixed_exponential_antiderivative)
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


Y: Final[Expr] = sqrt(x + E)


def test_exponential_of_radical_nonelementary() -> None:
    # theta = exp(y), y**2 = x + t, t = exp(x), is a monomial over L =
    # QQ(x, t)(y) (y has a pole above t = oo, so Dy is no logarithmic
    # derivative), and by Liouville's theorem in the form of Risch (1969,
    # the exponential case, valid over any differential field of
    # characteristic 0) int(sum a_m*theta**m) is elementary iff every
    # D(b) + m*D(v)*b = a_m (m != 0) has a solution b in L and int(a_0) is
    # elementary. For exp(y): a solution of D(b) + D(y)*b = 1 has no pole
    # at a finite place (none in the data, and D(y) regular there) and
    # vanishes above t = oo (there D(y) has a pole of order 1/2 and
    # dominates: nu(b) = nu(1) - nu(D(y)) = 1/2), so b = 0, which is no
    # solution
    assert isinstance(risch_integrate(exp(Y), x), NonElementaryIntegral)
    _nonelementary(exp(Y))
    # D(b) + D(y)*b = 1/y: the same bounds, nu(b) >= 1 above t = oo
    _nonelementary(exp(Y)/Y)
    _nonelementary(exp(Y) + exp(-Y))
    _nonelementary(exp((x + E)**Rational(1, 3)))
    _nonelementary(exp(sqrt(1 + x*E)))
    _nonelementary(exp(1/Y))
    # y**2 = (t + 2)/(t + 1): y has a pole (ramified) above t = -1, so
    # exp(y) is a monomial; the bounds leave b = c0 + c1*y with c0, c1 in
    # QQ(x), and D(b) + D(y)*b = 1 reads c0' + c1*D(B)/2 = 1 (so c1 = 0,
    # c0 = x) and c1' + (c0 + c1)*D(B)/(2*B) = 0 (so c0 = 0): no solution
    _nonelementary(exp(sqrt(1 + 1/(E + 1))))
    # the elementary coefficient of theta is integrated, the rest proved
    # nonelementary (1/y: radical_tower's verdict over QQ(x, t)(y))
    A, rest = risch_integrate_separate(diff(exp(Y), x) + 1/Y, x)
    assert A == exp(Y) and isinstance(rest, NonElementaryIntegral) and rest.function == 1/Y
    assert integrate_exponential_of_radical(exp(Y), x) == (0, NonElementaryIntegral(exp(Y), x))


def test_exponential_of_radical_elementary() -> None:
    for F in [exp(Y), x*exp(Y), Y*exp(Y), exp(2*Y)/(x + 1), E*exp(-Y), exp(1/Y), exp((x + E)**Rational(1, 3))*x,
              x*exp(sqrt(1 + x*E)), exp(x*sqrt(E + 1)), E*exp(sqrt(exp(2*x) + x))]:
        f = diff(F, x)
        found = integrate_exponential_of_radical(f, x)
        assert found is not None and found[1] == 0, (F, found)
        assert _is_antiderivative(found[0], f), (F, found)
        _check(f)
    assert _check((1 + E)*exp(Y)/Y) == 2*exp(Y)


def test_exponential_of_radical_cancellation() -> None:
    # solutions with a pole above t = 0 (or oo) where the leading terms of
    # D(b) and m*D(v)*b cancel. With y**2 = t + x**2/4 and v = 2*y, at the
    # place above t = 0 where y = x/2: b = 1/(x*(y - x/2)) = (y +
    # x/2)/(x*t) has the leading coefficient c = 1, and D(c) - mu*c +
    # D(vbar)*c = 0 for mu = 1 (vbar = x): the order bound min(0, nu(a))
    # alone would exclude b and prove a wrong verdict. Likewise a cube
    # root, the square of the first, and a pole above t = oo
    # (v = x*w/t, w**2 = t**2 + t)
    y2 = sqrt(E + x**2/4)
    w = sqrt(exp(2*x) + E)
    z = (E + x**3/27)**Rational(1, 3)
    for F in [exp(2*y2)/(x*(y2 - x/2)), exp(-2*y2)/(x*(y2 + x/2)), exp(3*z)/(x**2*(z - x/3)), (E - w)*exp(x*w/E),
              exp(4*y2)/(x*(y2 - x/2))**2, exp(2*y2)*(1/(x*(y2 - x/2)) + x)]:
        f = diff(F, x)
        found = integrate_exponential_of_radical(f, x)
        assert found is not None and found[1] == 0, (F, found)
        assert _is_antiderivative(found[0], f), (F, found)
        _check(f)


def test_exponential_of_radical_refusals() -> None:
    # not decided here (None), never guessed: exp(v) in a denominator,
    # radicals of two radicands in the exponent, dependent radicals (a
    # parameter and a second radicand outside the exponent are decided
    # since batch 40, task B40I: test_batch40_B40I.py)
    assert integrate_exponential_of_radical(exp(Y)/(1 + exp(Y)), x) is None
    assert integrate_exponential_of_radical(exp(Y + sqrt(E - x)), x) is None
    assert integrate_exponential_of_radical(exp(Y)*sqrt(2*x + 2*E), x) is None
