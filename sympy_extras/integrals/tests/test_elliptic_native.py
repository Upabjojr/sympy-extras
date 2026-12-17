"""Tests of the native reduction to Legendre's elliptic integrals, on the
objects of the core (the values against mpmath's quadrature)."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import Integer, Ne, Rational, S, Symbol, oo, pi, sqrt, true
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import elliptic_e, elliptic_f, elliptic_k, elliptic_pi, sin
from sympy_extras.integrals._ellipticfractions import constant_field
from sympy_extras.integrals.elliptic import (Reduction, SettledValue, elliptic_integral, legendre_reduction,
                                             quadratic_cube_root, radicand, real_roots)
from sympy_extras.polys.cad.indexedroot import IndexedRoot

x, theta = Symbol('x'), Symbol('theta')
k = Symbol('k', positive=True)


def _value(e: Expr) -> complex:
    found = numeric_value(e, 80)
    assert found is not None, e
    return complex(found)


def _quadrature(f: Callable[[mpmath.mpf], mpmath.mpf], a: float, b: float) -> float:
    with mpmath.workdps(25):
        return float(mpmath.quad(f, [a, b]))


def _integral(f: Expr, a: Expr, b: Expr) -> Expr:
    found = elliptic_integral(f, x, a, b)
    assert found is not None, f
    return found.value


def test_radicand_and_roots() -> None:
    assert radicand(x / sqrt((1 - x**2) * (4 - x**2)), x) == (x, (1 - x**2) * (4 - x**2), -S.Half)
    assert radicand(1 / sqrt(x**5 - 1), x) is None
    assert real_roots(x**3 - x, x) == [-1, 0, 1]
    assert real_roots((1 - x**2) * (1 - k**2 * x**2), x, k < 1) == [-1 / k, -1, 1, 1 / k]
    assert real_roots(x**3 + 1, x) is None
    # an irreducible cubic: the roots are indexed roots, in increasing order
    found = real_roots(x**3 - 3 * x + 1, x)
    assert found is not None and all(isinstance(r, IndexedRoot) for r in found)
    values = [_value(r).real for r in found]
    assert values == sorted(values) and all(abs(v**3 - 3 * v + 1) < 1e-12 for v in values)


def test_legendre_reduction() -> None:
    s, m = Symbol('s', positive=True), Symbol('m', positive=True)
    assert legendre_reduction(Reduction(1, m, s, 0, 1)) == 2 * elliptic_k(m)
    assert legendre_reduction(Reduction(1 / (1 + 2 * s), m, s, 0, 1)) == 2 * elliptic_pi(-2, m)
    assert legendre_reduction(Reduction(1, m, s, 0, S.Half)) == 2 * elliptic_f(pi / 4, m)
    assert legendre_reduction(Reduction(1 / s, m, s, 0, 1)) is None
    # a double pole with a parameter: the leading coefficient of the
    # denominator depends on m (the fraction field the typed apart has not got)
    found = legendre_reduction(Reduction(1 / (1 + m * s)**2, m, s, 0, 1), m < 1)
    assert found is not None
    value = _value(found.subs(m, Rational(1, 3)))
    reference = _quadrature(lambda u: 1 / ((1 + u / 3)**2 * mpmath.sqrt(u * (1 - u) * (1 - u / 3))), 0, 1)
    assert abs(value - reference) < 1e-12


def test_partial_fractions_over_the_field_of_the_constants() -> None:
    # (240 sqrt(2) - 340) s**2 + ... is a constant times (s + 16 + 12 sqrt(2))**2,
    # which only the factorisation over QQ(sqrt(2)) sees
    s = Symbol('s')
    Q = 1 / ((-340 + 240 * sqrt(2)) * s**2 + (640 - 480 * sqrt(2)) * s - 640)
    found = constant_field([Q], [s]).partial_fractions(Q)
    assert found is not None and len(found.poles) == 1
    alpha, beta, powers = found.poles[0]
    assert alpha == 1 and beta == 16 + 12 * sqrt(2) and set(powers) == {2}
    field = constant_field([sqrt(2) + sqrt(3)], [s])
    assert field.normal(1 / (1 + sqrt(2))) == -1 + sqrt(2)


def test_values_against_quadrature() -> None:
    cases: list[tuple[Expr, Expr, Expr, Callable[[mpmath.mpf], mpmath.mpf]]] = [
        (1 / sqrt(x * (1 - x) * (4 - x)), Integer(0), S.Half, lambda u: 1 / mpmath.sqrt(u * (1 - u) * (4 - u))),
        (1 / sqrt(x * (x - 1) * (2 - x) * (3 - x)), Integer(1), Integer(2),
         lambda u: 1 / mpmath.sqrt(u * (u - 1) * (2 - u) * (3 - u))),
        (x**2 / sqrt((x**2 + 1) * (x + 2) * (3 - x)), Integer(-2), Integer(3),
         lambda u: u**2 / mpmath.sqrt((u**2 + 1) * (u + 2) * (3 - u))),
        (1 / ((x - 5) * sqrt((x**2 + 1) * (x + 2) * (3 - x))), Integer(-2), Integer(1),
         lambda u: 1 / ((u - 5) * mpmath.sqrt((u**2 + 1) * (u + 2) * (3 - u)))),
        (1 / sqrt(x**3 + 1), Integer(-1), Integer(2), lambda u: 1 / mpmath.sqrt(u**3 + 1)),
        (1 / sqrt((x**2 + 1) * (x**2 + 4)), Integer(-3), Integer(2),
         lambda u: 1 / mpmath.sqrt((u**2 + 1) * (u**2 + 4))),
        (1 / sqrt(x**4 + x - 1), Integer(1), Integer(2), lambda u: 1 / mpmath.sqrt(u**4 + u - 1)),
    ]
    for f, a, b, g in cases:
        value = _value(_integral(f, a, b))
        reference = _quadrature(g, float(a), float(b))
        assert abs(value.imag) < 1e-12 and abs(value.real - reference) < 1e-10, (f, value, reference)


def test_trigonometric_forms() -> None:
    # sin(asin(sqrt(s))) is not evaluated by the core's sin: the functions
    # of the variable are written in s first
    m = k**2
    found = elliptic_integral(sqrt(1 - m * sin(theta)**2), theta, 0, pi / 2, k < 1)
    assert found is not None and found.value == elliptic_e(m)
    found = elliptic_integral(1 / sqrt(1 - m * sin(theta)**2), theta, 0, pi / 3, k < 1)
    assert found is not None and found.value == elliptic_f(pi / 3, m)
    assert elliptic_integral(sin(theta) / sqrt(1 - m * sin(theta)**2), theta, 0, pi / 2, k < 1) is None


def test_refusals() -> None:
    # (a range which crosses a root was refused before sympy-extras#53:
    # K(1/4) - I*(K(3/4) - F(asin(sqrt(6)/3) | 3/4)))
    found = elliptic_integral(1 / sqrt(x * (1 - x) * (4 - x)), x, 0, 2)
    assert found is not None
    expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u * (1 - u) * (4 - u)), [0, 1, 2]))
    assert abs(_value(found.value) - expected) < 1e-7
    assert elliptic_integral(x / sqrt(x**3 + 1), x, 0, oo) is None
    assert elliptic_integral(1 / sqrt(-(x**2 + 1) * (x**2 + 4)), x, 0, 1) is None
    missing: Optional[object] = elliptic_integral(1 / sqrt(x**5 + 1), x, 0, 1)
    assert missing is None


def test_symbolic_radicals_are_distinct_symbols() -> None:
    # the radicals A and B of the cosine map were two dummies named A,
    # which the typed polynomials (mapping their symbols by name) took for
    # one: the value of x/sqrt(P) lost its third kind and was -46.40
    # instead of 0.794 at a = 2, b = -1, p = 1/3, q = 3/2; and a**(9/2)
    # beside sqrt(a) are powers of one generator, or the square in the
    # denominator of x**2/sqrt(P) is not seen
    a, b, p, q = (Symbol(n, real=True) for n in 'abpq')
    P = (a - x) * (x - b) * ((x - p)**2 + q**2)
    point = {a: Integer(2), b: Integer(-1), p: Rational(1, 3), q: Rational(3, 2)}
    for R, g in ((x, lambda u: u), (x**2, lambda u: u**2)):
        found = elliptic_integral(R / sqrt(P), x, b, a, [b < a, q > 0])
        assert found is not None, R
        value = _value(found.value.subs(point))
        reference = _quadrature(lambda u: g(u) / mpmath.sqrt((2 - u) * (u + 1) * ((u - mpmath.mpf(1) / 3)**2 + 2.25)),
                                -1, 2)
        assert abs(value - reference) < 1e-10, (R, value, reference)


def _against(found: Expr, f: Callable[[mpmath.mpf], mpmath.mpf], a: float, b: float) -> None:
    with mpmath.workdps(25):
        expected = mpmath.quad(f, [a, 2, 10, b] if b == mpmath.inf else [a, b])
    assert abs(_value(found) - complex(expected)) < 1e-12, (found, expected)


def test_cubic_with_one_irrational_real_root() -> None:
    # (the bug: sqrt(t**3 - 1/2)/(t + 2)**3 over (1, oo) took 135 s, 80% of
    # them in the cancellation of expressions over the placeholders of
    # the algebraic numbers; the constants are now the elements of the
    # number field of the root with the radical of the map adjoined)
    found = elliptic_integral(sqrt(x**3 - S.Half) / (x + 2)**3, x, 1, oo)
    assert found is not None and found.condition is true
    _against(found.value, lambda u: mpmath.sqrt(u**3 - 0.5) / (u + 2)**3, 1, mpmath.inf)
    assert len(str(found.value)) < 6000
    found = elliptic_integral(x / sqrt(x**3 + x + 1), x, 0, 1)
    assert found is not None and found.condition is true
    _against(found.value, lambda u: u / mpmath.sqrt(u**3 + u + 1), 0, 1)


def test_cubic_with_its_real_root_as_the_parameter() -> None:
    # (the bug: no value with the parameter; the decisions on the root r
    # and the radical A of the map, A**2 = 3*r**2, took the cylindrical
    # decomposition minutes each, and the image of the end 1 changes its
    # side of 0 inside the interval, at r = 1/(1 + sqrt(3)))
    r = Symbol('r', real=True)
    f = sqrt((x - r) * (x**2 + r * x + r**2)) / (x + 2)**3
    found = elliptic_integral(f, x, 1, oo, [r > 0, r < 1])
    # (the bug: the value divides by zero where the image is 0, and came
    # without a condition)
    assert found is not None and found.condition == Ne(r, sqrt(3) / 2 - S.Half)
    for at in (Rational(1, 7), S.Half, Rational(9, 10)):
        number = float(at.p) / at.q
        _against(found.value.subs(r, at), lambda u: mpmath.sqrt(u**3 - number**3) / (u + 2)**3, 1, mpmath.inf)
    # the pole -2 is sent to infinity by the map at r = 1 - sqrt(3), where
    # the value has no number: it holds off that point
    found = elliptic_integral(f, x, 1, oo, [(r > -2) & (r < 0)])
    assert found is not None and found.condition == Ne(r, 1 - sqrt(3)) & Ne(r, -S.Half - sqrt(3) / 2)
    for at in (Rational(-1, 10), Rational(-1, 2), Rational(-4, 5), Rational(-7, 5), Rational(-19, 10)):
        number = float(at.p) / at.q
        _against(found.value.subs(r, at), lambda u: mpmath.sqrt(u**3 - number**3) / (u + 2)**3, 1, mpmath.inf)
    # below -2 the range holds the mirror image of the pole -2 under the
    # even-odd split (the bug: no value there): the finite parts of the
    # two parts, real, with the same reduction as in the cell above
    found = elliptic_integral(f, x, 1, oo, [r < -2])
    assert found is not None and found.condition is true
    for at in (Rational(-201, 100), Rational(-21, 10), Rational(-5, 2), Integer(-3), Integer(-10), Integer(-40)):
        number = float(at.p) / at.q
        value = found.value.subs(r, at)
        assert abs(_value(value).imag) < 1e-15, at
        _against(value, lambda u: mpmath.sqrt(u**3 - number**3) / (u + 2)**3, 1, mpmath.inf)


def test_mirror_image_of_a_pole_in_the_range() -> None:
    # (the bug: sqrt(x**3 + 27)/(x + 2)**3 over (1, oo) had no value: the
    # pole -2 lies beyond the real root -3, its image under the cosine
    # map at tau in (0, 1), and the range holds -tau, where the even and
    # the odd part of the integrand both have the pole and the integrand
    # none)
    for cube in (Integer(27), Integer(64), Integer(9), Rational(25, 2), Integer(1000)):
        number = float(cube.p) / cube.q
        found = elliptic_integral(sqrt(x**3 + cube) / (x + 2)**3, x, 1, oo)
        assert found is not None and found.condition is true, cube
        assert abs(_value(found.value).imag) < 1e-15, cube
        _against(found.value, lambda u: mpmath.sqrt(u**3 + number) / (u + 2)**3, 1, mpmath.inf)
    # the same with the pole itself in the range: the integral diverges
    assert elliptic_integral(sqrt(x**3 + 27) / (x + 2)**3, x, Rational(-5, 2), 1) is None
    assert elliptic_integral(sqrt(x**3 + 27) / (x + 2)**3, x, -2, 1) is None
    assert elliptic_integral(sqrt(x**3 + 27) / (x + 2)**3, x, -3, oo) is None
    # (a simple pole in the range: divergent, whatever its principal value)
    assert elliptic_integral(1 / ((x + 2) * sqrt(x**3 + 27)), x, -3, 5) is None
    assert elliptic_integral(1 / ((x + 2) * sqrt(x**3 + 27)), x, -2, 5) is None
    # a range beyond the mirror image, on its side: the antiderivatives
    # of the parts continue through their pole, in principal values
    found = elliptic_integral(sqrt(x**3 + 27) / (x + 2)**3, x, 30, oo)
    assert found is not None and abs(_value(found.value).imag) < 1e-15
    with mpmath.workdps(25):
        expected = mpmath.quad(lambda u: mpmath.sqrt(u**3 + 27) / (u + 2)**3, [30, 100, 1000, mpmath.inf])
    assert abs(_value(found.value) - complex(expected)) < 1e-12


def test_below_the_real_root_by_the_position_of_the_pole() -> None:
    # sqrt(x**3 + x + a)/(x + 3)**3 = sqrt((x - r)*(x**2 + r*x + r**2 + 1))/(x + 3)**3
    # with the real root r > 0 (a < 0): between 0 and r, where the root
    # is imaginary, the image of the pole -3 under the cosine map
    # changes its side at r = 4 and its mirror image is in the range for
    # 1/2 < r < 1 (this one had no value). Each interval of r has its
    # value (on r > 0 as a whole the sign varies: see
    # test_mirror_image_of_a_pole_on_either_side_of_an_end)
    r = Symbol('r', real=True)
    f = sqrt((x - r) * (x**2 + r * x + r**2 + 1)) / (x + 3)**3
    for within, samples in (([r > 0, r < S.Half], [Rational(1, 4)]),
                            ([r > S.Half, r < 1], [Rational(3, 5), Rational(3, 4), Rational(9, 10)]),
                            ([r > 1, r < 4], [Integer(2), Integer(3)]),
                            ([r > 4], [Integer(5), Integer(10)])):
        found = elliptic_integral(f, x, 0, r, within)
        assert found is not None and found.condition is true, within
        for at in samples:
            c = mpmath.mpf(at.p) / at.q
            with mpmath.workdps(25):
                expected = complex(mpmath.quad(
                    lambda u: mpmath.sqrt(mpmath.mpc((u - c) * (u * u + c * u + c * c + 1))) / (u + 3)**3, [0, c]))
            assert abs(_value(found.value.subs(r, at)) - expected) < 1e-12, (within, at)


def test_third_kind_beyond_its_pole() -> None:
    # Integral(1/((1 - n*s)*sqrt(s*(1 - s)*(1 - m*s))), (s, lower, 1)) with
    # the pole 1/n below the range: the principal values of Pi(n; phi | m)
    # at both ends, real (the elliptic function there is the principal
    # value less an imaginary constant, which the difference lost only up
    # to the rounding)
    s = Symbol('s', positive=True)
    for n, m, lower in ((Integer(2), Rational(3, 10), Rational(3, 4)), (Rational(5, 4), S.Half, Rational(9, 10)),
                        (Integer(7), Rational(1, 9), Rational(1, 5))):
        found = legendre_reduction(Reduction(1 / (1 - n * s), m, s, lower, 1))
        assert found is not None, (n, m)
        assert not found.has(elliptic_pi(n, m)), found
        cn, cm = mpmath.mpf(n.p) / n.q, mpmath.mpf(m.p) / m.q
        expected = _quadrature(lambda u: 1 / ((1 - cn * u) * mpmath.sqrt(u * (1 - u) * (1 - cm * u))),
                               float(lower.p) / lower.q, 1)
        value = _value(found)
        assert value.imag == 0 and abs(value.real - expected) < 1e-10, (n, m, value, expected)


def test_binomial_cubic_with_a_quadratic_irrational_root() -> None:
    # the bug: sqrt(x**3 - 10 + 6*sqrt(3))/(x + 2)**3 over (1, oo) had no reduction (nor had the
    # integral at 10 + 6*sqrt(3)): the cubic has no factor over the rational numbers, its
    # coefficients are not rational, and its real root 1 - sqrt(3) was not found. These are the
    # values of the integral with the parameter a under the root at the two points where the
    # reduction in a sends the pole -2 to infinity. In the variable x/|root| the cubic is
    # y**3 + 1 (y**3 - 1), and sqrt(3) is a constant of the rational part
    assert quadratic_cube_root(10 - 6*sqrt(3)) == 1 - sqrt(3)
    assert quadratic_cube_root(10 + 6*sqrt(3)) == 1 + sqrt(3)
    assert quadratic_cube_root(-7 - 5*sqrt(2)) == -1 - sqrt(2)
    assert quadratic_cube_root(Rational(5, 4) - 3*sqrt(3)/4) == Rational(1, 2) - sqrt(3)/2
    # (no such root: the norm is not a cube, the number is rational, or not of the form)
    assert quadratic_cube_root(1 + sqrt(2)) is None
    assert quadratic_cube_root(Integer(8)) is None
    assert quadratic_cube_root(sqrt(2) + sqrt(3)) is None
    assert quadratic_cube_root(1 + k*sqrt(2)) is None
    for constant in (10 - 6*sqrt(3), 10 + 6*sqrt(3), -7 - 5*sqrt(2)):
        for f, lower in ((sqrt(x**3 - constant)/(x + 2)**3, Integer(1)), (1/sqrt(x**3 - constant), Integer(6)),
                         (x/((x + 1)*sqrt(x**3 - constant)), Integer(6))):
            found = elliptic_integral(f, x, lower, oo)
            assert found is not None and found.condition is true, (constant, f)
            with mpmath.workdps(40):
                number = numeric_value(constant, 200)
                assert number is not None
                c = mpmath.mpf(number.real)
                root = mpmath.cbrt(c) if c > 0 else -mpmath.cbrt(-c)
                start = mpmath.mpf(lower.p)
                # (in w = 1/sqrt(u), where the integrand is analytic at the infinite end w = 0; a node
                # at the root of the cubic when it is in the range)
                nodes = [mpmath.mpf(0)] + ([1/mpmath.sqrt(root)] if root > start else []) + [1/mpmath.sqrt(start)]
                if f.has(x + 2):
                    expected = mpmath.quad(lambda w: 2*mpmath.sqrt(mpmath.mpc(w**-6 - c))/(w**-2 + 2)**3/w**3, nodes)
                elif f.has(x + 1):
                    expected = mpmath.quad(lambda w: 2*w**-2/((w**-2 + 1)*mpmath.sqrt(mpmath.mpc(w**-6 - c)))/w**3,
                                           nodes)
                else:
                    expected = mpmath.quad(lambda w: 2/mpmath.sqrt(mpmath.mpc(w**-6 - c))/w**3, nodes)
                value = numeric_value(found.value, 200)
                assert value is not None and abs(value - expected) < mpmath.mpf(10)**(-30), \
                    (constant, f, value, expected)
    # (a rational constant is left to the reduction of the numeric factors, as before)
    rational = elliptic_integral(1/sqrt(x**3 - 2), x, Integer(2), oo)
    assert rational is not None


def _beyond(r: Rational, n: int, infinite: bool) -> complex:
    """``Integral(sqrt((x - r)*(x**2 + r*x + r**2 + 1))/(x + 3)**n, (x, 0, r))``,
    or to ``oo``, the root of a negative number on the imaginary axis."""
    with mpmath.workdps(25):
        c = mpmath.mpf(r.p) / r.q
        nodes = [mpmath.mpf(0), c] + ([c + 5, c + 100, mpmath.inf] if infinite else [])
        return complex(mpmath.quad(
            lambda u: mpmath.sqrt(mpmath.mpc((u - c) * (u**2 + c * u + c**2 + 1))) / (u + 3)**n, nodes))


def test_mirror_image_of_a_pole_on_either_side_of_an_end() -> None:
    # the bug: no value below the real root r of the cubic for r > 0 as a
    # parameter. The image of the pole -3 under the cosine map mirrors
    # into the range for 1/2 < r < 1 alone: the assumption r > 0 does not
    # place it, and the finite parts are now taken in the one form which
    # holds on both sides of the pole. At r = 1/2 and 1 the mirror image
    # is the end itself, at r = 4 the pole is sent to infinity
    r = Symbol('r', positive=True)
    for n, end in ((1, r), (3, r), (3, oo)):
        found = elliptic_integral(sqrt((x - r) * (x**2 + r * x + r**2 + 1)) / (x + 3)**n, x, 0, end)
        assert found is not None, (n, end)
        assert found.condition == Ne(r, S.Half) & Ne(r, 1) & Ne(r, 4), found.condition
        # (every point at which the value is not defined is left out)
        assert isinstance(found, SettledValue)
        for number in (Rational(1, 5), Rational(3, 4), Rational(9, 10), Rational(11, 10), Integer(3), Integer(40)):
            expected = _beyond(number, n, end == oo)
            assert abs(_value(found.value.subs(r, number)) - expected) < 1e-10 * (1 + abs(expected)), (n, number)


def test_mirror_image_of_a_pole_at_an_end() -> None:
    # the bugs: no value at the numbers 1/2 and 1 of r above, where the
    # terms of the two parts which are singular at the mirror image of the
    # pole, the end 0, cancel and the constant terms of their expansions
    # are left; nor at r = 4 for the fourth power, whose pole is a root of
    # the radicand of Legendre's form
    for number in (S.Half, Integer(1), Integer(4)):
        for n in (1, 2, 3, 4, 5):
            for end in (number, oo):
                if end == oo and n < 3:
                    continue
                found = elliptic_integral(sqrt((x - number) * (x**2 + number * x + number**2 + 1)) / (x + 3)**n,
                                          x, 0, end)
                assert found is not None and found.condition is true, (number, n, end)
                expected = _beyond(number, n, end == oo)
                assert abs(_value(found.value) - expected) < 1e-10 * (1 + abs(expected)), (number, n, end)


def test_points_at_which_a_value_is_not_defined() -> None:
    # the bug: the value of sqrt(x**3 + r**3)/(x + 2)**3 over (1, oo) for
    # 0 < r < 2 divides by zero at r = (1 + sqrt(3))/2, where the image
    # of the end 1 is the middle of the cell, and was given without a
    # condition there
    r = Symbol('r', positive=True)
    found = elliptic_integral(sqrt(x**3 + r**3) / (x + 2)**3, x, 1, oo, r < 2)
    assert isinstance(found, SettledValue)
    assert found.condition == Ne(r, sqrt(3) - 1) & Ne(r, S.Half + sqrt(3) / 2), found.condition
    beyond = elliptic_integral(sqrt(x**3 + r**3) / (x + 2)**3, x, 1, oo, r > 2)
    assert isinstance(beyond, SettledValue) and beyond.condition is true


def test_pole_whose_image_is_beyond_the_other_end() -> None:
    # the bug: no value for sqrt(x**3 - r**3)/(x + 1) over (r, 1) with 0 <
    # r < 1 (nor for its definite integral over (0, 1)): the image of the
    # end 1 changes its sign inside, and the one form which holds on both
    # sides of 0 was refused as the integrand has a pole at infinity, the
    # image -1, and the two parts of it at the root, the image 1, where
    # these terms cancel
    r = Symbol('r', positive=True)
    for shift, n in ((1, 0), (2, 1), (-2, 0)):
        found = elliptic_integral(sqrt(x**3 - r**3) * x**n / (x + shift), x, r, 1, r < 1)
        assert found is not None, (shift, n)
        for number in (Rational(1, 20), Rational(1, 3), Rational(3, 5), Rational(19, 20)):
            c = number.p / number.q
            _against(found.value.subs(r, number), lambda u: mpmath.sqrt(u**3 - c**3) * u**n / (u + shift), c, 1)


def test_roots_with_a_square_root_of_the_parameter() -> None:
    # the bug: no value when two real roots are conjugate over the field
    # of the parameter (sqrt(r) and -sqrt(r), the roots of x**2 + r*x + 1
    # for r < -2), which were not placed against the range: the root is
    # the parameter now
    r = Symbol('r', real=True)

    def check(f: Expr, g: Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc], ends: tuple[int, int],
              within: Sequence[Boolean], number: Rational, roots: list[float]) -> None:
        found = elliptic_integral(f, x, ends[0], ends[1], within)
        assert found is not None and found.condition is true, (f, within)
        c = mpmath.mpf(number.p) / number.q
        nodes = [ends[0]] + sorted(u for u in roots if ends[0] < u < ends[1]) + [ends[1]]
        with mpmath.workdps(25):
            expected = complex(mpmath.quad(lambda u: g(mpmath.mpc(u), c), nodes))
        # (the quadrature next to the roots, floats here, has eight digits)
        assert abs(_value(found.value.subs(r, number)) - expected) < 1e-7, (f, number)

    for within, number in (([r > 0, r < 1], Rational(9, 10)), ([r > 1, r < 4], Integer(3)), ([r > 4], Integer(50))):
        root = float(mpmath.sqrt(mpmath.mpf(number.p) / number.q))
        check(sqrt(x * (x**2 - r)), lambda u, c: mpmath.sqrt(u * (u * u - c)), (1, 2), within, number, [root])
    for within, number in (([r < Rational(-5, 2)], Integer(-30)), ([r > Rational(-5, 2), r < -2], Rational(-12, 5)),
                           ([r > 2, r < Rational(5, 2)], Rational(21, 10)), ([r > Rational(5, 2)], Integer(24))):
        c = float(number.p) / number.q
        pair = [(-c - (c * c - 4)**0.5) / 2, (-c + (c * c - 4)**0.5) / 2]
        check(x / (sqrt((x - 1) * (x**2 + r * x + 1)) * (x + 2)),
              lambda u, c: u / (mpmath.sqrt((u - 1) * (u * u + c * u + 1)) * (u + 2)), (0, 2), within, number,
              pair + [1])
