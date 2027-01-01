"""Radicals over a transcendental tower (gaps round, task RT;
:mod:`..radical_tower`): logarithms of roots whose index is not 2, 3, 4 or
6, written without roots of unity, and the units of curves of positive
genus over ``QQ(x)`` whose radicand is of degree one in ``x`` (the pencil
theorem of the module docstring). Every integrand here made
``risch_integrate`` raise ``NotImplementedError`` before. Each
antiderivative is checked by differentiation, evaluated with mpmath at real
points of both signs and at complex points (the radicals on their
principal branches); each nonelementary verdict names the theorem it rests
on."""
from __future__ import annotations

from typing import Final

from pytest import raises

from sympy_extras.core import I, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import exp, log, sqrt, tan
from sympy_extras.functions.elementary.trigonometric import Atan
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate

x = Symbol('x')
a = Symbol('a')
E: Final[Expr] = exp(x)
L: Final[Expr] = log(x)

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(-13, 10), Rational(23, 10),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I,
                              Rational(1, 2) + 4*I, Rational(5, 2) + I/3]


def _value(e: Expr, point: Expr) -> complex:
    found = numeric_value(e.subs(x, point).subs(a, 2), 100)
    assert found is not None, (e, point)
    return complex(found)


def _is_antiderivative(F: Expr, f: Expr) -> bool:
    """``F' == f`` at the points (the derivative symbolic, the values by
    mpmath at 100 bits; a parameter ``a`` at 2)."""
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


def test_roots_of_any_index() -> None:
    # the logarithm of the unit w - 1, w**N = x*exp(x) + 1, in the
    # components j = 1..N-1: needed the roots of unity of order N in the
    # field, refused (NotImplementedError) for N = 5, 7, 8, 9, 10, 12
    for N in (5, 7, 8, 12):
        F = _check(diff(log((x*E + 1)**Rational(1, N) - 1), x))
        # the real form: no root of unity, the pairs of conjugates as
        # logarithms of real quadratics (no arc tangent: the components
        # have one coefficient, whose sines cancel)
        assert not F.has(I), (N, F)
    # the component j = 1 of D log(w - 1) alone: arc tangents too
    B = x*E + 1
    for N in (5, 8):
        F = _check(diff(B, x)*B**Rational(1, N)/(N*B*(B - 1)))
        assert not F.has(I), (N, F)
        assert F.has(Atan), (N, F)
    _check(diff(log((x*E + 1)**Rational(1, 10) + 1), x))
    # a unit of w**2 (index N' = 5 of the component j = 2)
    _check(diff(log((x*E + 1)**Rational(2, 5) - 1), x))
    # w + 2 at infinity, a constant 32 = 2**5 at t = 0, a negative radicand
    _check(diff(log((x*E + 1)**Rational(1, 5) + 2), x))
    _check(diff(log((x*E + 32)**Rational(1, 5) - 2), x))
    _check(diff(log((1 - x*E)**Rational(1, 5) - 1), x))
    # a polynomial part next to the logarithms
    _check(diff(log((x*E + 1)**Rational(1, 5) - 1) + x*(x*E + 1)**Rational(3, 5), x))


def test_ninth_root_cosines() -> None:
    # N' = 9: the cosines of 2*pi*k/9 of one coefficient over the
    # primitive ninth roots are written as their sum (Ramanujan's sum
    # mu(9)/2 = 0), not as cos(2*pi/9) + cos(4*pi/9) - cos(pi/9)
    F = _check(diff(log((x*E + 1)**Rational(1, 9) - 1), x))
    assert not F.has(I), F


def test_other_towers_and_residues() -> None:
    # a logarithm, a tangent, a residue unit w - x at the places above
    # w**5 = x**5, a parameter (generic; the check at a = 2)
    F = _check(diff(log((x*L + 1)**Rational(1, 5) - 1), x))
    assert not F.has(I), F
    _check(diff(log((x*tan(x) + 1)**Rational(1, 5) - 1), x))
    _check(diff(log((x*E + 1)**Rational(1, 5) - x), x))
    _check(diff(log((x + L)**Rational(1, 5) - x), x))
    _check(diff(log((a*x*E + 1)**Rational(1, 5) - 1), x))


def test_residue_of_several_places() -> None:
    # log(w**2 - 1) = log(w - 1) + log(w + 1), w**5 = x*log(x) + 2: the
    # places above x*log(x) + 1 and x*log(x) + 3 have the same residue and
    # no w - p vanishes at both; one unit per irreducible factor (refused
    # before, also after the roots of unity were no longer needed)
    _check(diff(log((x*L + 2)**Rational(2, 5) - 1), x))
    # w**2 + 1 = (w - I)*(w + I): the places above x*exp(x) + 3 = -+I are
    # conjugate over QQ, the units w -+ I need the factors over QQ(I) (the
    # answer keeps I: such pairs are not written in real form)
    _check(diff(log((x*E + 3)**Rational(2, 5) + 1), x))
    _check(diff(log((x*E + 3)**Rational(2, 3) + 1), x))


def test_roots_of_any_index_nonelementary() -> None:
    # no residue; the places above t = 0 (w**N = 1) split completely, and
    # by the pencil theorem (x*t + 1 of degree one in x) their units with
    # a component are those of the fibre x = 0, w - 1; with them the
    # parametric Risch differential equation has no solution
    _nonelementary((x*E + 1)**Rational(1, 5))
    _nonelementary((x*E + 1)**Rational(1, 7))
    _nonelementary(E*(x*E + 1)**Rational(1, 5))
    _nonelementary(1/(x*(x*E + 1)**Rational(1, 5)))


def test_pencil_units_elementary() -> None:
    # units w - h of the fibre x = 4 of t**4 + 2*t**3 + (c - 4)*t**2 + 2*t
    # + 1 = (t**2 + t + 1)**2 at c = 4 (and of two fibres x = +-2 of t**4
    # + c*t**2 + 1), over an exponential and a logarithm
    P = E**4 + 2*E**3 + (x - 4)*E**2 + 2*E + 1
    _check(diff(log(sqrt(P) - (E**2 + E + 1)), x))
    Q = L**4 + 2*L**3 + (x - 4)*L**2 + 2*L + 1
    _check(diff(log(sqrt(Q) - (L**2 + L + 1)), x))
    R = E**4 + x*E**2 + 1
    _check(diff(log(sqrt(R) - E**2 - 1) + 3*log(sqrt(R) - E**2 + 1), x))


def test_pencil_units_nonelementary() -> None:
    # y**2 = t**4 + x*t + 1 (genus one over QQ(x)): the place at infinity
    # splits completely, the fibres t**4 + c*t + 1 are never squares in
    # QQbar(t), so (pencil theorem) no unit above infinity or t = 0 has a
    # nonzero component, and the Risch differential equation of the
    # component has no solution: nonelementary (refused before)
    _nonelementary(exp(2*x)/sqrt(exp(4*x) + x*E + 1))
    _nonelementary(L/(x*sqrt(L**4 + x*L + 1)))
    _nonelementary(1/sqrt(tan(x)**4 + x*tan(x) + 1))
    _nonelementary((exp(3*x) + x*E + 1)**Rational(1, 3))
    _nonelementary(E/(exp(5*x) + x*E**2 + 1)**Rational(1, 5))
    # the fibres of t**4 + c*t**2 + 1 at c = +-2 are squares: their units
    # are tried, no combination fits
    _nonelementary((E**2 + 1)/sqrt(E**4 + x*E**2 + 1))
    # a parameter: t**4 + a*t**2 + c*t + 1 is a square for no c (generic a)
    _nonelementary(E**2/sqrt(E**4 + a*E**2 + x*E + 1))


def test_radicand_of_higher_degree_is_refused() -> None:
    # t**4 + x**2*t + 1 is of degree two in x: the pencil theorem does not
    # apply and the units above infinity are not bounded here
    with raises(NotImplementedError):
        risch_integrate_separate(E**2/sqrt(E**4 + x**2*E + 1), x)
