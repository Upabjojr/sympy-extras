"""Radicals whose radicand mixes the generators of a transcendental tower
(:mod:`..radical_tower`, integration round of 2026-12-29, task A1): every
integrand here made ``risch_integrate`` raise ``NotImplementedError``
("Couldn't find an elementary transcendental extension") before, or is
decided here by a method independent of the changes of variable of
:mod:`..algebraic`. Each antiderivative is checked by differentiation,
evaluated with mpmath at real, negative and complex points (the radicals
on their principal branches); each nonelementary verdict names the theorem
of the module docstring of :mod:`..radical_tower` it rests on."""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.core import I, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import atan, exp, log, sin, sinh, sqrt, tan
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.trigonometric import Atan
from sympy_extras.integrals.risch.algebraic import integrate_algebraic
from sympy_extras.integrals.risch.radical_tower import integrate_radical_tower
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate

x = Symbol('x')
E: Final[Expr] = exp(x)
L: Final[Expr] = log(x)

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


def _kind(found: Optional[tuple[Expr, Expr]]) -> Optional[str]:
    if found is None:
        return None
    return 'nonelementary' if isinstance(found[1], NonElementaryIntegral) else 'elementary'


def test_part_without_logarithms() -> None:
    # (1 + exp(x))/sqrt(x + exp(x)) is the derivative of 2*sqrt(x + exp(x)):
    # the Risch differential equation Dh + (1 + t)/(2*(x + t))*h = (1 + t)/(x + t)
    # over QQ(x, t = exp(x)) has the solution h = 2
    assert _check((1 + E)/sqrt(x + E)) == 2*sqrt(x + E)
    _check((1 + E)/(x + E)**Rational(3, 2))
    _check(diff(x*sqrt(x + E), x))
    _check(diff(exp(-x)*sqrt(x + E), x))
    _check(diff(E*(x + E)**Rational(2, 3), x))
    _check(diff((x + exp(2*x))**Rational(5, 2), x))
    _check(diff(sqrt(x*E), x))
    # logarithms and arc-tangents: primitive monomials
    _check(diff(L*sqrt(x + L), x))
    _check(diff(L/sqrt(x + L), x))
    _check(diff(sqrt(E + L), x))
    _check(diff(x*sqrt(atan(x) + x), x))
    # tangents, and sines, cosines, sinh rewritten for the tower
    _check(diff(sqrt(tan(x) + x), x))
    _check(diff(sqrt(sin(x) + x), x))
    _check(diff(sqrt(sinh(x) + x), x))


def test_several_components() -> None:
    # y = (x + exp(x))**(1/6): the component of y**3 is elementary, that of
    # y**4 (the cube root in the denominator) is not, and the parts are
    # decided apart (the Galois action y -> zeta*y decouples them)
    f = (1 + E)/sqrt(x + E) + E/(x + E)**Rational(1, 3)
    A, rest = risch_integrate_separate(f, x)
    assert A == 2*sqrt(x + E)
    assert isinstance(rest, NonElementaryIntegral)
    assert _is_antiderivative(A, f - rest.function)
    # the rational component goes to the transcendental algorithm
    _check(E + (1 + E)*sqrt(x + E))


def test_logarithms_of_S_units() -> None:
    # above t = exp(x) = 0 the curve y**2 = 1 + x*t has the two places
    # y = 1 and y = -1 (one free orbit of sigma), and u = y - 1 is a unit
    # away from t = 0 and t = oo (its norm is -x*t): the component of
    # D log(u) is (1 + x)/(2*x*(1 + x*t))*y, and the parametric Risch
    # equation finds c = 2
    F = _check((1 + x)/(x*sqrt(1 + x*E)))
    assert F.has(Log)
    _check((1 + x)/(x*sqrt(1 - x*E)))
    # the same through risch_integrate_separate's own changes of variable
    # and through the radical tower: equal derivatives
    for f in [sqrt(E - 2), sqrt(3*E - 2)/E, x*E/sqrt(E - 1)]:
        found = integrate_radical_tower(f, x)
        assert found is not None and found[1] == 0, f
        assert _is_antiderivative(found[0], f), (f, found)
    # gamma = sqrt(-1): written with atan, real for real x > 0
    found = integrate_radical_tower(x*E/sqrt(E - 1), x)
    assert found is not None and found[0].has(Atan) and not found[0].has(I)


def test_logarithms_of_residues() -> None:
    y = sqrt(x + E + 1)
    # residues +-1 at the two places over the normal prime x + t (y = +-1
    # there): u = y - 1 vanishes at the place with residue 1 and nowhere
    # else outside t = 0 and t = oo (its norm 1 - (x + t + 1) is -(x + t))
    F = _check((1 + E)/((x + E)*y))
    assert F.has(Log)
    _check((1 + 1/x)/((x + L)*sqrt(x + L + 1)))
    # residues +-I: the logarithm written as an arc-tangent
    F = _check((1 + 1/x)/((x + L)*sqrt(x + L - 1)))
    assert F.has(Atan) and not F.has(I)
    # two values of the squares of the residues (1 at x + t = 0, -2 at
    # x + t + 3 = 0), and a residue sqrt(2)
    _check(3*(1 + E)/((x + E)*y) - 2*(1 + E)/((x + E + 3)*y))
    _check((x + E)*(1 + E)/(((x + E)**2 - 1)*y))
    # with a part without logarithms
    _check((1 + E)/y + (1 + E)/((x + E)*y))
    # y**2 = t**2 + (3*x + 1)*t: the residues +-I/2 at the places above
    # V = 2*t + 3*x + 1, where y = +-I*(3*x + 1)/2 = beta; the unit
    # y - beta has the norm -V**2/4, a double zero at one place above each
    # root of V (it was refused while a simple zero was required)
    y2 = sqrt(exp(2*x) + 3*x*E + E)
    for F in [atan(y2/E), atan(y2/E) + 2*x/y2]:
        found = integrate_radical_tower(diff(F, x), x)
        assert found is not None and found[1] == 0, F
        assert _is_antiderivative(found[0], diff(F, x)), (F, found)
    # residues which are not constants: x + t = 0 gives the residues
    # +-1/(1 - x), so the integral is not elementary (Liouville's theorem)
    _nonelementary(1/((x + E)*y))
    # constant residues but no solution of the parametric equation: the
    # component of y has no elementary integral with these logarithms
    _nonelementary(y + (1 + E)/((x + E)*y))


def test_logarithms_of_completed_squares() -> None:
    # y**2 = t**2 + t + x (t = exp(x)): the place at infinity splits
    # completely, and the S-unit is y - (t + 1/2) (completing the square:
    # its norm x - 1/4 is in k), not y - t
    y = sqrt(exp(2*x) + E + x)
    for F in [log(y + E + Rational(1, 2)), E*y + log(y + E + Rational(1, 2))]:
        found = integrate_radical_tower(diff(F, x), x)
        assert found is not None and found[1] == 0, F
        assert _is_antiderivative(found[0], diff(F, x)), (F, found)
    y = sqrt(L**2 + L + x)
    found = integrate_radical_tower(diff(log(y + L + Rational(1, 2)), x), x)
    assert found is not None and found[1] == 0
    # no elementary integral: the parametric equation has no solution
    _nonelementary(sqrt(exp(2*x) + E + x))
    _nonelementary(sqrt(L**2 + x))


def test_two_free_orbits() -> None:
    # y**2 = t**2 + 1 (t = exp(x)) splits completely above t = 0 (y = +-1)
    # and above infinity (y = +-t): the S-units y - 1 and y - t, whose
    # divisors are independent on the two orbits (y - t has the same order
    # at the two places above t = 0)
    for f in [sqrt(exp(2*x) + 1), 1/sqrt(exp(2*x) + 1), sqrt(exp(2*x) - 1), E*sqrt(exp(2*x) + 1),
              diff(log(sqrt(exp(2*x) + x*E + 1) - 1) + log(sqrt(exp(2*x) + x*E + 1) - E - x/2), x)]:
        found = integrate_radical_tower(f, x)
        assert found is not None and found[1] == 0, f
        assert _is_antiderivative(found[0], f), (f, found)
    # the places above t = +-I of a tangent: since round 30 (task X1) their
    # units are compared by the eigencomponents of their divisors
    found = integrate_radical_tower(sqrt(tan(x)), x)
    assert found is not None and found[1] == 0
    assert _is_antiderivative(found[0], sqrt(tan(x)))


def test_nonelementary() -> None:
    # No residue at a normal place, no place over t = 0 or t = oo which
    # splits completely in QQ(x, t, y) (x is not a square in C(x); deg_t is
    # odd), so the logarithmic part of the component of y is zero, and
    # Dh + (1 + t)/(2*(x + t))*h = 1 has no solution in QQ(x, t)
    _nonelementary(sqrt(x + E))
    _nonelementary(1/sqrt(x + E))
    _nonelementary(E/sqrt(x + E))
    _nonelementary(sqrt(x*E))
    _nonelementary(E*(x + E)**Rational(1, 3))
    # primitive monomials: only infinity is special, ramified when deg_t is odd
    _nonelementary(sqrt(x + L))
    _nonelementary(sqrt(E + L))
    _nonelementary(sqrt(atan(x) + x))
    # hypertangent: t = +-I are not squares... x +- I is not a square in C(x)
    _nonelementary(sqrt(tan(x) + x))
    _nonelementary(sqrt(sin(x) + x))
    # one free orbit, with the S-unit w - gamma*s: the parametric equation
    # has no solution
    _nonelementary(x*E/sqrt(1 + x*E))
    _nonelementary(E/sqrt(1 + x*E))
    _nonelementary(sqrt(1 + x*E))
    _nonelementary(sqrt(x + exp(2*x)))
    # after the change of variable u = sqrt(x) of algebraic.py (valid for
    # the decision: D/Du), the radicand exp(u**2) + 1 involves the top of
    # the tower in u
    _nonelementary(sqrt(x)*sqrt(E + 1))
    # a part proved nonelementary next to an elementary one
    _nonelementary(sqrt(x + E) + (1 + E)/sqrt(x + E))


def test_agrees_with_changes_of_variable() -> None:
    # radicands rational in one generator: the changes of variable of
    # algebraic.py (Risch in the parameter u of the curve) and the
    # components of radical_tower.py are independent decisions; they agree
    cases = [x*sqrt(E + 1), sqrt(E + 1), 1/sqrt(E + 1), x/sqrt(E + 1), E*sqrt(E + 1), x*E*sqrt(E + 1),
             x*sqrt(E - 1), exp(2*x)/sqrt(E + 1), sqrt(L), sqrt(L)/x, L*sqrt(L), x*sqrt(L), sqrt(L + 1),
             1/sqrt(L), 1/(x*sqrt(L + 1)), x**2*sqrt(L), sqrt(atan(x)), E*(E + 1)**Rational(1, 3),
             x*(E + 1)**Rational(1, 3), (L + 2)**Rational(1, 3)/x, (L + 2)**Rational(1, 3), sqrt(E + 1)/x,
             exp(-x)*sqrt(E + 1), sqrt(exp(2*x) + 1), x*sqrt(E), sqrt(2*E + 3), sqrt(E + 1)*L, sqrt(1 - L),
             (E + 1)**Rational(3, 2), x/(E + 1)**Rational(3, 2), sqrt(E*x)]
    decided = 0
    for f in cases:
        tower = integrate_radical_tower(f, x)
        plans = integrate_algebraic(f, x)
        assert _kind(tower) == _kind(plans), (f, tower, plans)
        if tower is not None and tower[1] == 0:
            decided += 1
            assert _is_antiderivative(tower[0], f), (f, tower)
    assert decided >= 14


def test_refused() -> None:
    # nonzero constant residues of a cube root: decided since round 30
    # (task X1), the logarithms of the conjugates zeta**k*y - 1
    f = (1 + E)/((x + E)*(x + E + 1)**Rational(1, 3))
    found = integrate_radical_tower(f, x)
    assert found is not None and found[1] == 0
    assert _is_antiderivative(found[0], f)
    # several radicands; a radical inside an exponential; a radicand below
    # the top of the tower
    assert integrate_radical_tower(sqrt(x + E)*sqrt(x + L), x) is None
    assert integrate_radical_tower(exp(sqrt(x + E)), x) is None
    assert integrate_radical_tower(sqrt(x + E)*exp(x**2), x) is None


def test_stand_in_of_an_odd_arc_tangent() -> None:
    # theta = tan(x), u = sqrt(-tan(x)): x is the stand-in atan(-u**2),
    # which the core writes -atan(u**2); the stand-in was not recognised and
    # x came back as atan(tan(x)), wrong at x = 23/10 (off |Re x| < pi/2)
    for f in [x*(1 + tan(x)**2)/sqrt(-tan(x)),
              diff(-x*tan(x)**2/sqrt(-tan(x)) + atan(sqrt(-tan(x))), x)]:
        F = _check(f)
        assert not F.has(atan(tan(x))), F
