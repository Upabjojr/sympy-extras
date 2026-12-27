"""Tests of the native Marichev–Adamchik module
(:mod:`sympy_extras.integrals.marichev`) on the objects of the core: the
integrals against mpmath's quadrature (an independent source), the
rewritings of the values, and the agreement with the SymPy face; the
integrators test the face."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import I, Integer, Rational, S, Symbol, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import (Sin, asin, besseli, besselj, besselk, cos, elliptic_e, elliptic_f, elliptic_k,
                                    exp, exp_polar, gamma, log, lowergamma, polylog, sin)
from sympy_extras.integrals.marichev import (SharedTime, _legendre_reduction, bessel_k_forms, checked_tidy,
                                             evaluate_quotient, exponential_form, integrate_product,
                                             mellin_integrate, polar_elliptic, polar_lowergamma, real_logarithms,
                                             reduce_positive_powers, right_half_plane_powers, takes_time, tidy)
from sympy_extras.settings import configure, settings
from sympy_extras.integrals.mellin import GammaQuotient, decompose_integrand

x, k = Symbol('x'), Symbol('k')
a, b = Symbol('a', positive=True), Symbol('b', positive=True)


def _value(e: Expr) -> complex:
    found = numeric_value(e, 100)
    assert found is not None, e
    return complex(found)


def _quad(f: Callable[[mpmath.mpf], mpmath.mpf], lower: float = 0, upper: float = mpmath.inf) -> float:
    return float(mpmath.quad(f, [lower, 1, upper] if upper == mpmath.inf else [lower, upper]))


def test_integrals_against_quadrature() -> None:
    cases: list[tuple[Expr, Callable[[mpmath.mpf], mpmath.mpf], str]] = [
        (x**2 * exp(-3 * x), lambda t: t**2 * mpmath.exp(-3 * t), ''),
        (exp(-2 * x) * sin(3 * x), lambda t: mpmath.exp(-2 * t) * mpmath.sin(3 * t), ''),
        (exp(-x) * besselj(Integer(0), x), lambda t: mpmath.exp(-t) * mpmath.besselj(0, t), ''),
        (exp(-x**2) * log(x), lambda t: mpmath.exp(-t**2) * mpmath.log(t), ''),
        (sqrt(x) / (x + 3), lambda t: 0, 'divergent'),
        (x**Rational(-1, 2) / (x + 3), lambda t: t**-0.5 / (t + 3), ''),
        (log(x)**2, lambda t: mpmath.log(t)**2, 'lower'),
        (x * exp(-x), lambda t: t * mpmath.exp(-t), 'upper'),
        # the bug: refused, the expansion 1/sqrt(1 - polar_lift(w)) of a 1F0
        # left a polar number which unpolarify does not remove
        (exp(-x) * cos(2 * x) * besselj(Integer(0), x), lambda t: mpmath.exp(-t) * mpmath.cos(2 * t) * mpmath.besselj(0, t), ''),
    ]
    for f, g, kind in cases:
        cutoff = kind if kind in ('lower', 'upper') else None
        found = mellin_integrate(f, x, None, cutoff)
        if kind == 'divergent':
            # the strip of x**(1/2)/(x + 3) does not contain 3/2
            assert found is None, f
            continue
        assert found is not None and found.condition is S.true, f
        if kind == 'lower':
            expected = float(mpmath.quad(g, [0, 1]))
        elif kind == 'upper':
            expected = float(mpmath.quad(g, [1, mpmath.inf]))
        else:
            expected = float(mpmath.quad(g, [0, 1, mpmath.inf]))
        assert abs(_value(found.value) - expected) < 1e-8 * (1 + abs(expected)), f


def test_conditions_and_assumptions() -> None:
    found = mellin_integrate(x**k / (x + 3), x)
    assert found is not None and found.value == -3**k * pi / sin(pi * k)
    assert found.condition == ((k > -1) & (k < 0))
    found = mellin_integrate(x**k / (x + 3), x, [k > -1, k < 0])
    assert found is not None and found.condition is S.true
    assert mellin_integrate(x**k / (x + 3), x, k > 1) is None
    # the bug: the condition |4/a**2| != 1 was kept, the numerical
    # exp_polar(I*pi) (-1 + 6e-28*I) making elliptic_k(4*exp_polar(I*pi)/a**2)
    # look non-real at the sample, so that the two sides of |z| = 1 stayed apart
    found = mellin_integrate(besselj(Integer(0), x)**2 * exp(-a * x), x)
    assert found is not None and found.condition is S.true and found.value == 2 * elliptic_k(-4 / a**2) / (pi * a)
    # the bug: x**(1/3)/(1 + x) over (0, 1) was left as
    # -log(2) + 3 - (-1)**(2/3)*log(1 - (-1)**(1/3)) + (-1)**(1/3)*log(1 + (-1)**(2/3))
    found = mellin_integrate(x**Rational(1, 3) / (1 + x), x, None, 'lower')
    assert found is not None and found.value == 3 - log(2) - sqrt(3) * pi / 3
    # analytic regularisation: gamma(-1/2) beyond the strip
    found = mellin_integrate(x**Rational(-3, 2) * exp(-x), x, None, None, True)
    assert found is not None and found.value == -2 * sqrt(pi)


def test_the_pieces() -> None:
    assert evaluate_quotient(GammaQuotient(1, [], [(0, 1)], [(1, 1)], 0), Integer(2)) == Rational(1, 2)
    product = decompose_integrand(x**2 * exp(-x), x)
    assert product is not None
    found = integrate_product(product)
    assert found is not None and found.value == 2
    assert reduce_positive_powers(sqrt(1 + x), x) == x / sqrt(x + 1) + 1 / sqrt(x + 1)
    form = exponential_form(exp(-x) * sin(x), x)
    assert not form.has(Sin)
    assert abs(_value(form.subs(x, Rational(1, 3)) - (exp(-x) * sin(x)).subs(x, Rational(1, 3)))) < 1e-25
    c = Symbol('c')
    assert real_logarithms(I * c**2 * (log(c**2) - log(-c**2)), c < 0) == pi * c**2
    assert right_half_plane_powers(sqrt((a + I * b)**2) / (a + I * b)) == 1
    assert polar_elliptic(elliptic_k(4 * exp_polar(I * pi) / a**2)) == elliptic_k(-4 / a**2)
    w = Symbol('w', positive=True)
    assert not polar_lowergamma(lowergamma(Rational(1, 3), w * exp_polar(I * pi))).has(exp_polar(I * pi))
    n, z = Symbol('n'), Symbol('z')
    assert bessel_k_forms(pi * (besseli(-n, z) - besseli(n, z)) / sin(pi * n)) == 2 * besselk(n, z)
    assert tidy(gamma(a + 1) / gamma(a)) == a
    assert checked_tidy(sqrt(a**2) + log(a * exp_polar(Integer(0)))) == a + log(a)


def test_the_face_agrees() -> None:
    import sympy
    from sympy_extras._numeric_sympy import sympy_expr
    from sympy_extras.assumptions.ask_sympy import sympy_boolean
    from sympy_extras.integrals import marichev_sympy as face
    sx = sympy.Symbol('x')
    for f in [exp(-a * x) * sin(b * x), x**k / (x + 3), exp(-x**2) * log(x), exp(-x) * besselj(Integer(0), x)]:
        native = mellin_integrate(f, x)
        assert native is not None
        theirs = face.mellin_integrate(sympy_expr(f), sx)
        assert theirs is not None
        assert sympy_expr(native.value) == theirs.value and sympy_boolean(native.condition) == theirs.condition



def test_a_large_value_in_elliptic_integrals_is_not_tidied() -> None:
    # (the bug: the cases of t/sqrt(t**3 + t + a) over (0, 1), found in
    # sixteen seconds, were tidied for fifty-five against a time limit of
    # thirty: the simplification and the factorisation of every case ran
    # to their limits, a quarter of the time limit each, and what the
    # factorisation and the refinement did within theirs changed with the
    # load of the machine.) A value as Legendre's reduction writes it,
    # sums of the integrals with coefficients in a field of radicals, is
    # returned as it is; a short one is simplified as before
    r = a**Rational(1, 3)
    value: Expr = Integer(0)
    for n in range(1, 9):
        m = (n + sqrt(3) * r) / (2 * n + 4)
        phi = asin(sqrt((r**2 + n) / (r**2 + n + 1)))
        value = value + (r**2 - n * r + sqrt(3) * n) / (r + n) * (elliptic_f(phi, m) - n * elliptic_e(phi, m))
    assert _legendre_reduction(value)
    assert tidy(value, [a > 0]) is value and checked_tidy(value, [a > 0]) is value
    short = elliptic_k(a / (a + 1)) * (a**2 + 2 * a + 1) / (a + 1)
    assert not _legendre_reduction(short)
    assert tidy(short) == (a + 1) * elliptic_k(a / (a + 1))
    # (not a value in elliptic integrals: tidied whatever its size)
    large: Expr = Integer(0)
    for n in range(1, 40):
        large = large + (r**2 - n * r + sqrt(3) * n) / (r + n) * log(r + n)
    assert not _legendre_reduction(large)


def test_the_cases_share_the_time_of_their_last_step() -> None:
    # (the bug: the cases of Integral(1/sqrt(t**3 - a), (t, 1, oo)) were
    # tidied one after the other for eleven seconds, each simplification
    # of each under a quarter of the time limit, after the twenty which
    # finding them took of a limit of thirty.) The time is divided among
    # the cases to come, in the units of the settings
    with configure(time_scale=1.0):
        shared = SharedTime(8.0, 4)
        shared.next_case()
        assert 1.9 < shared.left() <= 2.0
        # (what a case leaves is for the ones after it)
        shared.next_case()
        assert 2.5 < shared.left() <= 8.0 / 3
    with configure(time_scale=3.0):
        shared = SharedTime(8.0, 2)
        shared.next_case()
        assert 3.9 < shared.left() <= 4.0
    # the cases which take no time have no share
    assert not takes_time(Integer(2)) and not takes_time(a) and takes_time(a**2 + 1)
    r = a**Rational(1, 3)
    value: Expr = Integer(0)
    for n in range(1, 9):
        m = (n + sqrt(3) * r) / (2 * n + 4)
        phi = asin(sqrt((r**2 + n) / (r**2 + n + 1)))
        value = value + (r**2 - n * r + sqrt(3) * n) / (r + n) * (elliptic_f(phi, m) - n * elliptic_e(phi, m))
    assert not takes_time(value)
    # once the time is spent the simplifications are skipped, the
    # rewritings which a value needs to be read (no polar numbers) are
    # not, and without a shared time everything is as before
    spent = SharedTime(0.0, 1)
    spent.next_case()
    assert spent.left() == 0.0
    f = gamma(a + 1) / gamma(a) + sqrt(a**2)
    assert tidy(f) == 2 * a and checked_tidy(f) == 2 * a
    assert tidy(f, None, S.true, spent) == f and checked_tidy(f, None, S.true, spent) == f
    assert tidy(-polylog(2, -k * exp_polar(I * pi)), None, S.true, spent) == -polylog(2, k)
    # with time left the simplifications run within it
    plenty = SharedTime(20.0, 1)
    plenty.next_case()
    assert checked_tidy(f, None, S.true, plenty) == 2 * a
    assert settings.timeout is not None


def test_the_derivative_in_the_beta_parameter_keeps_its_condition() -> None:
    # log(1 - t)**m is the m-th derivative of (1 - t)**(c - 1) in c, taken
    # with a positive symbol for c: the condition c > 0 of the kernel was
    # dropped, and (1 - t)**(c - 1)*log(1 - t) over (0, 1) was -1/c**2 for
    # every c, a finite value where the integral diverges (c <= 0)
    from sympy_extras.assumptions.facts import element
    from sympy_extras.core.logic import false, true
    from sympy_extras.sets import Reals
    c, t = Symbol('c'), Symbol('t', positive=True)
    found = mellin_integrate((1 - t)**(c - 1) * log(1 - t), t, element(c, Reals), 'lower')
    assert found is not None and found.value == -1 / c**2 and found.condition != true, found
    assert found.condition.subs({c: Rational(-1, 2)}) == false and found.condition.subs({c: Rational(1, 2)}) == true
    assert mellin_integrate((1 - t)**(c - 1) * log(1 - t), t, c < 0, 'lower') is None


def test_constant_radicands_are_factored_by_tidy() -> None:
    # the value of 1/(x*sqrt(1 - log(x)**2)) over (1, E) through the Risch
    # antiderivative I*log(sqrt(1 - log(x)**2) - I*log(x)) was left as
    # -2*atan(sqrt(-2*E + 1 + exp(2))/(1 - E)): the radicand is (E - 1)**2
    from sympy_extras.core import E as E_, pi as pi_, sqrt as sqrt_
    from sympy_extras.functions import atan as atan_, exp as exp_
    from sympy_extras.integrals.marichev import _factored_radicands, tidy as tidy_
    assert tidy_(-2*atan_(sqrt_(-2*E_ + 1 + exp_(2))/(1 - E_))) == pi_/2
    assert _factored_radicands(sqrt_(exp_(2) - 2*E_ + 1)) == E_ - 1
    # a radicand which does not factor is left as it is
    value = sqrt_(exp_(2) + 1)
    assert _factored_radicands(value) is value
