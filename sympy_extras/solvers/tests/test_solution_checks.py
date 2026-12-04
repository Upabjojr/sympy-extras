"""Tests of the two checks which accept a solution of a differential
equation: ``_special_values._solves`` (the value of a general solution at
an isolated value of the parameters) and ``abel._defines_solution`` (an
implicit relation for an Abel equation). Both prove the residual zero
first; what is not proved is accepted only when it is negligible at
every one of several points in general position, at a high precision,
by the reliable values of ``sympy_extras._numeric``. Before, the first
accepted a residual negligible at two points to 20 digits, and the
second a relation which agreed at one point, or at which no point could
be placed on a curve."""
from __future__ import annotations

from sympy_extras.core import Function, Integer, Pow, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Float
from sympy_extras.functions import atan, cos, erf, exp, log, sin
from sympy_extras.functions.special.bessel import besselj
from sympy_extras.polys.polytools import cancel
from sympy_extras.solvers._special_values import (_solves, _vanishes_numerically, _zero_at_samples,
    proved_identically_zero)
from sympy_extras.solvers.abel import (_agree_at, _defines_exactly, _defines_numerically, _defines_solution,
    _isolated_constant, _level_curves_agree, _radical_as_variable)

x, a, C1, C2 = Symbol('x'), Symbol('a'), Symbol('C1'), Symbol('C2')
y = Function('y')(x)
Y = Symbol('Y', real=True)


def test_proved_identically_zero() -> None:
    # rational identities of the kernels, the relations of sines and cosines, of exponentials, of roots
    assert proved_identically_zero((x**2 - 1)/(x - 1) - x - 1)
    assert proved_identically_zero(sin(x)**2 + cos(x)**2 - 1)
    assert proved_identically_zero(exp(a*x)*exp(-a*x) - 1)
    assert proved_identically_zero(sqrt(x)**2 - x)
    assert proved_identically_zero(sin(2*x) - 2*sin(x)*cos(x))
    # special functions: the derivative rules and the contiguous relations
    assert proved_identically_zero(erf(x).diff(x) - 2*exp(-x**2)/sqrt(pi))
    assert proved_identically_zero(besselj(0, x) + besselj(2, x) - 2*besselj(1, x)/x)
    # no proof of what is not zero, nor of what vanishes on a part of the plane only
    assert not proved_identically_zero(exp(x) - 1 - x)
    assert not proved_identically_zero(sin(x)**2 + cos(x)**2 - 1 + x/10**30)
    assert not proved_identically_zero(log(x**2) - 2*log(x))
    assert not proved_identically_zero(sqrt(x**2) - x)


def test_the_numerical_check_of_a_residual() -> None:
    # a residual of 1e-30 relative to its terms was negligible for the two points and 20 digits of the
    # old check, and is not for the 50 digits of the new one
    tiny = sin(x)**2 + cos(x)**2 - 1 + x/10**30
    assert _zero_at_samples(tiny, x) is True
    assert not _vanishes_numerically(tiny, x)
    assert not _vanishes_numerically(sin(x)**2 + cos(x)**2 - 1 + C1/10**35, x)
    # what vanishes does (here without the proof)
    assert _vanishes_numerically(sin(x)**2 + cos(x)**2 - 1, x)
    assert _vanishes_numerically(C1*(besselj(0, x) + besselj(2, x) - 2*besselj(1, x)/x), x)
    # the size of the residual against the size of its terms, not against 1: a residual of 1e-30 of
    # terms of size 1e-45 is not negligible
    assert not _vanishes_numerically((exp(x) - 1 - x)/10**45, x)
    # a point which cannot be evaluated: nothing is accepted
    assert not _vanishes_numerically((sin(x)**2 + cos(x)**2 - 1)/(x - Rational(7, 5)), x)


def test_solves() -> None:
    assert _solves(y.diff(x) - y, y, C1*exp(x))
    assert _solves(y.diff(x, 2) + y - sin(x), y, C1*sin(x) + C2*cos(x) - x*cos(x)/2)
    assert _solves(y.diff(x) + y**2, y, C1/(C1*x + 1))
    assert _solves(x**2*y.diff(x, 2) - 3*x*y.diff(x) + 4*y, y, C1*x**2 + C2*x**2*log(x))
    assert not _solves(y.diff(x) - y, y, C1*exp(2*x))
    assert not _solves(y.diff(x) - y, y, C1*exp(x) + Rational(1, 10**30))
    assert not _solves(y.diff(x, 2) + y, y, C1*sin(x) + C2*cos(x) + x/10**28)


def test_an_abel_relation_is_proved() -> None:
    # y' = -y**3/x + y**2/x**2 (the error function class): the constant is isolated in the relation
    # and G_x + G_y*(f3 y**3 + f2 y**2) vanishes identically
    relation = x - (C1 + sqrt(2)*sqrt(pi)*erf(sqrt(2)*(1/y - 1/x)/2)/2)*exp((1/y - 1/x)**2/2)
    F = relation.subs(y, Y)
    rhs = -Y**3/x + Y**2/x**2
    assert _defines_exactly(F, rhs, x, Y, C1)
    assert _defines_solution(relation, (-1/x, 1/x**2, Integer(0), Integer(0)), x, y, C1)
    # a separable one: y' = y**3 + 3*y**2 + 3*y
    relation = -C1 - x - log((y + 1)**2 + y + 2)/6 + log(-y)/3 - sqrt(3)*atan(2*sqrt(3)*(y + 1)/3 + sqrt(3)/3)/3
    assert _defines_exactly(relation.subs(y, Y), Y**3 + 3*Y**2 + 3*Y, x, Y, C1)
    # a relation which is none for the equation: not proved, and refuted at the points
    wrong = x - (C1 + erf((1/y - 1/x)/2))*exp((1/y - 1/x)**2/2)
    assert not _defines_exactly(wrong.subs(y, Y), rhs, x, Y, C1)
    assert not _defines_numerically(wrong.subs(y, Y), rhs, x, Y, C1)
    assert not _defines_solution(wrong, (-1/x, 1/x**2, Integer(0), Integer(0)), x, y, C1)
    # a relation without y, and one whose constant drops out with y
    assert not _defines_solution(C1 - log(x), (Integer(1), Integer(0), Integer(0), Integer(0)), x, y, C1)
    assert not _defines_exactly(C1 - log(x) + Y - Y, Y**3, x, Y, C1)


def test_an_abel_relation_is_checked_at_several_points() -> None:
    # the relation of y' = y**2 (f2 = 1): -1/y - x = C1. Without the proof, the check at points
    F = -1/Y - x - C1
    assert _defines_numerically(F, Y**2, x, Y, C1)
    # a relation off by 1e-20 in its derivative agreed to the 12 digits of the old check
    assert not _defines_numerically(-1/Y - x*(1 + Rational(1, 10**20)) - C1, Y**2, x, Y, C1)
    # no point can be placed on a curve (no real y): it was accepted, "nothing was shown either way"
    assert not _defines_numerically(Y**2 + x**2 + C1**2 + 1, Y**2, x, Y, C1)
    assert not _defines_solution(y**2 + x**2 + C1**2 + 1, (Integer(0), Integer(1), Integer(0), Integer(0)), x, y, C1)


def test_an_abel_relation_with_bessel_functions_is_proved() -> None:
    # y' = -y**3 - 2*x*y**2 (the Airy class, test_air_and_representatives): the relation has Bessel
    # functions of 2*w**(3/2)/3, w = 1/y - x**2, of six orders. It was accepted on one point; the
    # identity is proved with w = s**2 and the contiguous relations of the Bessel functions
    w = 1/Y - x**2
    z = 2*w**Rational(3, 2)/3
    F = x - (-C1*(w*(besselj(Rational(-4, 3), z)/2 - besselj(Rational(2, 3), z)/2)
                  + besselj(Rational(-1, 3), z)/(2*sqrt(w)))
             - w*(besselj(Rational(-2, 3), z)/2 - besselj(Rational(4, 3), z)/2)
             - besselj(Rational(1, 3), z)/(2*sqrt(w)))/(C1*sqrt(w)*besselj(Rational(-1, 3), z)
                                                        + sqrt(w)*besselj(Rational(1, 3), z))
    rhs = -Y**3 - 2*x*Y**2
    G = _isolated_constant(F, Y, C1)
    assert G is not None and not G.has(C1)
    residual = G.diff(x) + G.diff(Y)*rhs
    rational = _radical_as_variable(residual, Y)
    assert rational is not None and not rational.has(Y)
    assert not any(isinstance(p, Pow) and isinstance(p.exp, Rational) and p.exp.q != 1 and p.base.free_symbols
                   for p in rational.atoms(Pow))
    assert _defines_exactly(F, rhs, x, Y, C1)
    # with another equation the relation does not agree at the points
    assert not _level_curves_agree(G, -Y**3 - 3*x*Y**2, x, Y)


def test_the_points_of_a_relation_with_an_isolated_constant() -> None:
    # y' = y**3: 1/y**2 + 2*x = C1. The roots y of the relation at random x and C1 were real at too
    # few of them, and the true relation was refused by the check at points; every point (x, y) is
    # on the curve of the constant G(x, y)
    F = -C1 + 2*x + Y**(-2)
    G = _isolated_constant(F, Y, C1)
    assert G is not None and cancel(G - 2*x - Y**(-2)) == 0
    assert _defines_numerically(F, Y**3, x, Y, C1)
    assert not _defines_numerically(F, Y**3 + Y/10**20, x, Y, C1)
    # no constant to isolate
    assert _isolated_constant(Y**2 + x**2 + C1**2 + 1, Y, C1) is None
    assert _isolated_constant(C1 - log(x), Y, C1) is None
    # a G which is real nowhere: no point, nothing accepted
    assert not _level_curves_agree(sqrt(-1 - x**2 - Y**2), Y**2, x, Y)


def test_agree_at() -> None:
    values: dict[Symbol, Expr] = {x: Rational(7, 3), Y: Float('1.25', 60)}
    assert _agree_at(sin(x)**2 + cos(x)**2 + Y, 1 + Y, values) is True
    assert _agree_at(sin(x) + Y, sin(x) + Y*(1 + Rational(1, 10**25)), values) is False
    # a value which is not real, or not a number: no verdict
    assert _agree_at(sqrt(-x), sqrt(-x), values) is None
    assert _agree_at(1/(x - Rational(7, 3)), Y, values) is None
