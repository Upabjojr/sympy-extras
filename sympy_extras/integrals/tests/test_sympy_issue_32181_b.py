"""sympy/sympy#32181, group B: integrals of a ``Piecewise`` whose
conditions move with a parameter (items PI4 and PI5).

The expected values were checked with mpmath at 50 digits (a quadrature
split at the breakpoints, central differences of the evaluated
integral), never through the code under test.
"""
from sympy_extras.core import Integer, Rational, S, Symbol, pi, sqrt
from sympy_extras.core.logic import true
from sympy_extras.core.relational import le, lt
from sympy_extras.functions import DiracDelta, heaviside, piecewise
from sympy_extras.integrals.integral import Integral, jump_part

x, y = Symbol('x', real=True), Symbol('y', real=True)


def test_PI4_derivative_of_an_integral_with_a_moving_jump() -> None:
    # sympy/sympy#32181 PI4: Integral.diff differentiated under the integral sign, without the term of the
    # jump at x = y: y**2/2 for 0 < y < 2 instead of 3*y**2/2, and 0 for the indicator of x < y
    i0 = Integral(piecewise((x*y, lt(x, y)), (Integer(0), true)), x, Integer(0), Integer(2))
    d0 = i0.diff(y).doit()
    for value in (Rational(1, 2), Integer(1), Rational(3, 2)):
        assert d0.subs(y, value) == 3*value**2/2
    # (2*y for y >= 2, 0 for y <= 0)
    assert d0.subs(y, 3) == 2
    assert d0.subs(y, -1) == 0
    i1 = Integral(piecewise((Integer(1), lt(x, y)), (Integer(0), true)), x, Integer(0), Integer(2))
    i2 = Integral(piecewise((x, lt(x, y)), (Integer(0), true)), x, Integer(0), Integer(2))
    assert i1.diff(y).doit().subs(y, 1) == 1
    assert i2.diff(y).doit().subs(y, 1) == 1
    assert i2.diff(y).doit().subs(y, Rational(1, 3)) == Rational(1, 3)
    # the same integrand written with Heaviside, and an integrand without a moving jump, as before
    assert Integral(heaviside(y - x), x, Integer(0), Integer(2)).diff(y).doit().subs(y, 1) == 1
    smooth = Integral(piecewise((x*y, lt(x, 1)), (y**2, true)), x, Integer(0), Integer(2))
    assert smooth.diff(y) == Integral(piecewise((x, lt(x, 1)), (2*y, true)), x, Integer(0), Integer(2))


def test_PI4_jump_at_a_moving_end() -> None:
    # sympy/sympy#32181 PI4: a jump at an end which moves with y: its DiracDelta counts for half there, and the
    # term of the end takes the mean of the two sides (the value at the end gave 1/2 instead of 1)
    i1 = Integral(piecewise((Integer(1), lt(x, y)), (Integer(0), true)), x, Integer(0), y)
    d1 = i1.diff(y).doit()
    assert (d1.subs(y, Rational(1, 2)), d1.subs(y, Integer(3)), d1.subs(y, Rational(-1, 2))) == (1, 1, 0)
    # the integral of x over (y, 3) where x > y: the derivative is -y**2
    i3 = Integral(piecewise((x, lt(x, y)), (x**2, true)), x, y, Integer(3))
    d3 = i3.diff(y).doit()
    for value in (Rational(1, 2), Rational(3, 2), Rational(-1, 2)):
        assert d3.subs(y, value) == -value**2
    # the jump at 2*y and the end y meet at y = 0 only
    i4 = Integral(piecewise((x, lt(x, 2*y)), (Integer(1), true)), x, Integer(0), y)
    d4 = i4.diff(y).doit()
    assert (d4.subs(y, Rational(3, 2)), d4.subs(y, Rational(-1, 2))) == (Rational(3, 2), 1)


def test_PI4_jump_part() -> None:
    assert jump_part(piecewise((x*y, lt(x, y)), (Integer(0), true)), x, y) == x*y*DiracDelta(y - x)
    assert jump_part(piecewise((x*y, lt(x, 1)), (Integer(0), true)), x, y) == 0


def test_PI5_disc_by_cells() -> None:
    # sympy/sympy#32181 PI5 (sympy/sympy#12631, sympy/sympy#27358): the chord of the unit disc came out
    # 0 (creative telescoping on the whole range reads the indicator as one analytic function of y)
    u, v = Symbol('u'), Symbol('v')
    disc = piecewise((Integer(1), le(u**2 + v**2, 1)), (Integer(0), true))
    chord = disc.integrate((u, -2, 2))
    for value in (Integer(0), Rational(1, 2), Rational(-3, 5), Rational(99, 100)):
        assert chord.subs(v, value) == 2*sqrt(1 - value**2)
    for value in (Integer(1), Integer(-1), Integer(2), Rational(-7, 5)):
        assert chord.subs(v, value) == 0
    reversed_chord = disc.integrate((u, 2, -2))
    assert reversed_chord.subs(v, Rational(1, 2)) == -sqrt(3)
    assert disc.integrate((u, -2, 2), (v, -2, 2)) == pi


def test_PI5_shifted_disc() -> None:
    # sympy/sympy#32181 PI5: the numeric check of the chord 2*sqrt(1 - (y - 5)**2) at y = 47/8 missed the
    # short interval of the indicator (no node of the quadrature in it) and refuted the right value
    circle = piecewise((Integer(1), le((x - 5)**2 + (y - 5)**2, 1)), (Integer(0), true))
    assert circle.integrate((x, 0, 9)).subs(y, Rational(47, 8)) == 2*sqrt(1 - Rational(7, 8)**2)
    assert circle.integrate((x, 0, 9), (y, 0, 9)) == pi
    assert circle.integrate((x, 0, 9)).subs(y, S(7)) == 0
