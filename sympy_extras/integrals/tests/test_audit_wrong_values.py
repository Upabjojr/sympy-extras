"""Regression tests of the wrong values which a random audit of
:func:`~sympy_extras.integrals.definite.definite_integral` and
:func:`~sympy_extras.integrals.indefinite.indefinite_integral` found
(December 2026): every value is compared with mpmath's quadrature, or an
antiderivative with a difference quotient, at sample values of the
parameters inside every case and at the isolated values."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import cos, exp, sin
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral

x = Symbol('x')
a = Symbol('a', real=True)


def _value_at(value: Expr, at: Rational) -> Optional[complex]:
    """The number ``value`` gives at ``a = at``; ``None`` for the
    unevaluated integral."""
    found = value.subs({a: at})
    if found.has(Integral):
        return None
    assert not found.has(nan, zoo, oo), (value, at, found)
    number = numeric_value(found, 80)
    assert number is not None, (value, at)
    return complex(number)


def _check(value: Expr, f: Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf], at: Rational) -> None:
    found = _value_at(value, at)
    assert found is not None, (value, at)
    with mpmath.workdps(30):
        s = mpmath.mpf(at.p) / at.q
        expected = complex(mpmath.quad(lambda t: f(t, s), [0, 1, mpmath.inf]))
    assert abs(found - expected) < 1e-9 * (1 + abs(expected)), (value, at, found, expected)


def test_zeros_of_a_periodic_denominator_inside_the_strip() -> None:
    # pi*a/sin(pi*a), the value for -1 < a < 1, had no case at a = 0
    # (nan there, where the integral is 1): the zeros of sin(pi*a) are
    # infinitely many, and only those inside the strip of the condition
    # are isolated values of the case
    value = definite_integral(x**a / (1 + x)**2, (x, 0, oo))
    for at in (Integer(0), Rational(1, 3), Rational(-2, 3)):
        _check(value, lambda t, s: t**s / (1 + t)**2, at)
    # pi*(1 - a)/(4*cos(pi*a/2)) for -1 < a < 3 at a = 1 (0/0, the integral is 1/2)
    value = definite_integral(x**a / (x**2 + 1)**2, (x, 0, oo))
    for at in (Integer(1), Integer(0), Rational(5, 2)):
        _check(value, lambda t, s: t**s / (t**2 + 1)**2, at)
    # a condition written with Max and Min: Max(0, a) < Min(1, a + 1); the
    # value pi*(2**a - 1)/sin(pi*a) at a = 0 is log(2)
    value = definite_integral(x**a / ((x + 1) * (x + 2)), (x, 0, oo))
    for at in (Integer(0), Rational(1, 2), Rational(-1, 2)):
        _check(value, lambda t, s: t**s / ((t + 1) * (t + 2)), at)


def _fourier(f: Callable[[mpmath.mpf], mpmath.mpc], omega: int) -> complex:
    with mpmath.workdps(30):
        return complex(mpmath.quadosc(f, [-mpmath.inf, 0], omega=omega)
                       + mpmath.quadosc(f, [0, mpmath.inf], omega=omega))


def test_cosine_transform_of_a_rational_function_with_complex_coefficients() -> None:
    # the value was the real part of the residue sum, right only for a real
    # rational factor: -pi*exp(-6)/2 + sqrt(3)*pi*exp(-3*sqrt(3))/3, the
    # integral of the real part of the integrand alone
    value = definite_integral((1 + I * x**2) * cos(3 * x) / ((x**2 + 3) * (x**2 + 4)), (x, -oo, oo))
    found = numeric_value(value, 80)
    assert found is not None
    expected = _fourier(lambda t: (1 + 1j * t**2) * mpmath.cos(3 * t) / ((t**2 + 3) * (t**2 + 4)), 3)
    assert abs(complex(found) - expected) < 1e-12, (value, expected)
    value = definite_integral((x + I) * sin(2 * x) / ((x**2 + 1) * (x**2 + 4)), (x, -oo, oo))
    found = numeric_value(value, 80)
    assert found is not None
    expected = _fourier(lambda t: (t + 1j) * mpmath.sin(2 * t) / ((t**2 + 1) * (t**2 + 4)), 2)
    assert abs(complex(found) - expected) < 1e-12, (value, expected)


def test_differentiation_in_a_parameter_which_may_be_complex() -> None:
    # -Ei(-a) was the value under Abs(arg(a)) < pi/2: the primitive in the
    # parameter was taken along the real line, across the cut of Ei(-a),
    # and off it the value was wrong by I*pi (at a = 1 - I the integral is
    # expint(1, 1 - I) = 0.00028 + 0.17932*I)
    p = Symbol('p')
    value = definite_integral(exp(-p / x) / x, (x, 0, 1))
    with mpmath.workdps(30):
        for at, point in ((1 - I, mpmath.mpc(1, -1)), (Integer(2), mpmath.mpf(2))):
            found = value.subs({p: at})
            if found.has(Integral):
                # not claimed there: right
                continue
            number = numeric_value(found, 80)
            assert number is not None, (value, at)
            expected = mpmath.quad(lambda t: mpmath.exp(-point / t) / t, [0, 1])
            assert abs(complex(number) - complex(expected)) < 1e-12, (value, at, number, expected)
    # the value for real a > 0 is still given
    positive = Symbol('q', positive=True)
    value = definite_integral(exp(-positive / x) / x, (x, 0, 1))
    assert not value.has(Integral), value


def test_divergent_integral_times_a_parameter_at_its_zero() -> None:
    # oo*a, the integral of a*exp(1/x) over (0, 1), was nan at a = 0,
    # where the integrand is 0 and so is the integral
    for f, lower, upper in ((a * exp(1 / x), Integer(0), Integer(1)), (a * x * exp(x), Integer(0), oo),
                            ((a**2 - 1) / x, Integer(0), Integer(1))):
        value = definite_integral(f, (x, lower, upper))
        for at in (Integer(0), Integer(1), Integer(-1)):
            if f.subs({a: at}) == 0:
                assert value.subs({a: at}) == 0, (f, value, at)
        assert value.subs({a: Integer(2)}) == oo, (f, value)
        assert value.subs({a: Integer(-2)}) in (oo, -oo), (f, value)


def _slope(F: Expr, at: Rational) -> complex:
    """The difference quotient of ``F`` in ``x`` at ``at``, at 60 digits."""
    h = Rational(1, 10**20)
    plus = numeric_value(F.subs({x: at + h}), 200)
    minus = numeric_value(F.subs({x: at - h}), 200)
    assert plus is not None and minus is not None, (F, at)
    with mpmath.workdps(60):
        return complex((plus - minus) / (2 * (mpmath.mpf(1) / 10**20)))


def test_antiderivative_where_a_radical_base_vanishes_on_an_interval() -> None:
    # (x + sqrt(a + x**2))**2/8 - a**2/(8*(x + sqrt(a + x**2))**2) + ... was
    # the antiderivative of sqrt(x**2 + a) for every a: at a = 0 it is
    # (x + Abs(x))**2/8, constant for x < 0 where the integrand is -x
    p = Symbol('p')
    for f, expected in ((sqrt(x**2 + p), lambda t: abs(t)), (x**2 * sqrt(x**2 + p), lambda t: t**2 * abs(t))):
        F = indefinite_integral(f, x).subs({p: Integer(0)})
        for at in (Rational(-3, 2), Rational(5, 7)):
            slope = _slope(F, at)
            value = float(expected(float(at)))
            assert abs(slope - value) < 1e-12, (f, F, at, slope)


def test_assumption_on_a_symbol_outside_the_integral() -> None:
    # with element(b, Reals) among the assumptions, b in neither the
    # integrand nor the ends, the samples of the case a >= 1 of
    # Abs(x - a) over (0, 1) never left the boundary a = 1, where the value
    # a**2 - a + 1/2 of 0 < a < 1 agrees with the integral, and the case
    # took it: 5/2 at a = 2, where the integral is 3/2 (and 2*sqrt(2) + 2*I
    # for 1/sqrt(Abs(x - a)))
    from sympy_extras.assumptions.facts import element
    from sympy_extras.functions import Abs
    from sympy_extras.sets import Reals
    p, q = Symbol('p'), Symbol('q')
    statements = element(p, Reals) & element(q, Reals)
    cases: list[tuple[Expr, Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf]]] = [
        (Abs(x - p), lambda t, s: abs(t - s)),
        (1 / sqrt(Abs(x - p)), lambda t, s: 1 / mpmath.sqrt(abs(t - s)))]
    for f, g in cases:
        value = definite_integral(f, (x, 0, 1), statements)
        for at in (Rational(-3, 2), Rational(1, 3), Integer(2), Rational(7, 2)):
            found = value.subs({p: at})
            assert not found.has(Integral, nan, zoo, oo), (f, value, at)
            number = numeric_value(found, 80)
            assert number is not None, (f, value, at)
            with mpmath.workdps(30):
                s = mpmath.mpf(at.p) / at.q
                expected = mpmath.quad(lambda t: g(t, s), [0, s, 1] if 0 < s < 1 else [0, 1])
            assert abs(complex(number) - complex(expected)) < 1e-12, (f, value, at, number, expected)


def test_isolated_value_inside_the_region_of_a_condition_on_another_parameter() -> None:
    # the value of sin(x)*x**(a - 1)*exp(-b*x) over (0, oo) for b > 0 and
    # a > -1 has gamma(a), and was nan at a = 0: the point, whose
    # condition b > 0 is left on the other parameter, was taken for a point
    # of the boundary of the region, and its integral, atan(1/b) for b > 0,
    # was not looked for (and when it was, the limit of the generic value
    # there took the budget of the case); likewise b = 0 of
    # x**(a - 1)*exp(-x)*cos(b*x), gamma(a) for a > 0
    from sympy_extras.assumptions.facts import element
    from sympy_extras.functions import atan, gamma
    from sympy_extras.sets import Reals
    from sympy_extras.settings import configure
    p, q = Symbol('p'), Symbol('q')
    statements = element(p, Reals) & element(q, Reals)
    # (the case at a = 0 takes most of the budget of the cases at the
    # default time limit)
    with configure(timeout=120):
        value = definite_integral(sin(x) * x**(p - 1) * exp(-q * x), (x, 0, oo), statements)
    for at, expected in ((Rational(1, 2), atan(2)), (Integer(3), atan(Rational(1, 3)))):
        found = value.subs({p: Integer(0), q: at})
        assert found == expected, (value, at, found)
    with configure(timeout=120):
        value = definite_integral(x**(p - 1) * exp(-x) * cos(q * x), (x, 0, oo), statements)
    for at in (Rational(1, 2), Rational(5, 2)):
        found = value.subs({p: at, q: Integer(0)})
        assert found == gamma(at), (value, at, found)


def test_ends_with_parameters_are_checked_in_both_orders() -> None:
    # the antiderivative of 1/sqrt((x - a)*(b - x)) between the ends,
    # I*(log(I*sqrt(a - b)) - log(-I*sqrt(a - b))), is -pi for every real a
    # and b: right for a > b, wrong for a < b, where the integral is pi.
    # Its check sampled a = b and a > b, and the last method returned it
    # for every a and b when the others ran out of time
    from sympy_extras.assumptions.facts import element
    from sympy_extras.functions import log
    from sympy_extras.integrals.definite import _Integrator, verify_numerically
    from sympy_extras.sets import Reals
    # (the samples are seeded by the integral: these names gave a = b and a > b)
    p, q = Symbol('a'), Symbol('b')
    statements = element(p, Reals) & element(q, Reals)
    f = 1 / sqrt((x - p) * (q - x))
    wrong = I * (log(I * sqrt(p - q)) - log(-I * sqrt(p - q)))
    assert verify_numerically(wrong, f, x, p, q, statements) is False
    assert verify_numerically(wrong, f, x, p, q, statements & (p > q)) is True
    found = _Integrator(statements)._last(f, x, p, q)
    if found is not None:
        for at in ({p: Integer(0), q: Integer(1)}, {p: Integer(1), q: Integer(0)}):
            number = numeric_value(found.value.subs(at), 60)
            assert number is not None, found
            expected = mpmath.pi if at[q] == 1 else -mpmath.pi
            assert abs(complex(number) - complex(expected)) < 1e-12, (found, at)


def test_the_value_of_another_case_keeps_its_condition() -> None:
    # x**a/(x + b) over (0, 1): the value lerchphi(-1/b, 1, a + 1)/b of the
    # case b > 0, found for a > -1, was taken for the case b < -1 with no
    # condition on a (its samples a <= -1, where the integral diverges,
    # checked nothing): a finite value, 0.3767..., at a = -3/2, b = -2
    from sympy_extras.assumptions.facts import element
    from sympy_extras.sets import Reals
    p, q = Symbol('p'), Symbol('q')
    value = definite_integral(x**p / (x + q), (x, 0, 1), element(p, Reals) & element(q, Reals))
    for at in ({p: Rational(-3, 2), q: Integer(-2)}, {p: Integer(-2), q: Integer(3)}):
        found = value.subs(at)
        assert found.has(Integral) or found in (oo, -oo), (value, at, found)
    for pa, qa in ((Rational(-1, 2), Integer(-2)), (Rational(1, 3), Integer(3))):
        found = value.subs({p: pa, q: qa})
        if found.has(Integral):
            continue
        number = numeric_value(found, 80)
        assert number is not None, (value, pa, qa)
        with mpmath.workdps(30):
            s, t = mpmath.mpf(pa.p) / pa.q, mpmath.mpf(qa.p) / qa.q
            expected = mpmath.quad(lambda u: u**s / (u + t), [0, 1])
        assert abs(complex(number) - complex(expected)) < 1e-12, (value, pa, qa, number, expected)


def test_logarithm_of_the_beta_kernel_where_the_integral_diverges() -> None:
    # (1 - x)**(b - 1)*log(1 - x) over (0, 1) was -1/b**2 for every real b,
    # and x**(a - 1)*(1 - x)**(b - 1)*log(1 - x) had the condition a > 0
    # alone: finite values where the integrals diverge (b <= 0), -4 at
    # b = -1/2 and -10.366... at a = 1/2, b = -1/3
    from sympy_extras.assumptions.facts import element
    from sympy_extras.functions import log
    from sympy_extras.sets import Reals
    p, q = Symbol('p'), Symbol('q')
    value = definite_integral((1 - x)**(q - 1) * log(1 - x), (x, 0, 1), element(q, Reals))
    found = value.subs({q: Rational(-1, 2)})
    assert found.has(Integral) or found == -oo, (value, found)
    assert value.subs({q: Integer(2)}) == Rational(-1, 4), value
    value = definite_integral(x**(p - 1) * (1 - x)**(q - 1) * log(1 - x), (x, 0, 1),
                              element(p, Reals) & element(q, Reals))
    for at in ({p: Rational(1, 2), q: Rational(-1, 3)}, {p: Integer(2), q: Integer(-1)}):
        found = value.subs(at)
        assert found.has(Integral) or found == -oo, (value, at, found)
    found = value.subs({p: Integer(1), q: Integer(1)})
    assert found == -1, (value, found)


def test_hypergeometric_function_at_one_only_where_it_converges() -> None:
    # the Meijer G-function of x**(a - 1)*log(1 + x)/(1 + x)**b at 1 was
    # expanded with hyper((1, 1, a + 1), (2, a - b + 2), 1), whose series
    # diverges for b >= 1: the value was -oo at a = 1/3, b = 5/2, where the
    # integral is 0.3885...
    from sympy_extras._numeric import reliable_value
    from sympy_extras.assumptions.facts import element
    from sympy_extras.functions import log
    from sympy_extras.sets import Reals
    p, q = Symbol('p'), Symbol('q')
    value = definite_integral(x**(p - 1) * log(1 + x) / (1 + x)**q, (x, 0, oo), element(p, Reals) & element(q, Reals))
    for at in ({p: Rational(1, 3), q: Rational(5, 2)}, {p: Integer(0), q: Rational(5, 2)}):
        found = value.subs(at)
        if not found.has(Integral):
            expected = mpmath.quad(lambda t: mpmath.exp(t * at[p]) * mpmath.log(1 + mpmath.exp(t))
                                   / (1 + mpmath.exp(t))**at[q], [-mpmath.inf, -10, 0, 10, 50, mpmath.inf])
            number = reliable_value(found, 30)
            assert number is not None and abs(complex(number) - complex(expected)) < 1e-10, (value, at, found)
    at = {p: Rational(1, 3), q: Rational(1, 2)}
    number = reliable_value(value.subs(at), 30)
    assert number is not None and abs(complex(number) - 36.75358352736874597) < 1e-10, value


def test_no_unevaluated_limit_of_a_mellin_transform() -> None:
    # sin(a*x)*sin(b*x)/x over (0, oo) was the Limit at 1 of a Piecewise in
    # the variable of a Mellin transform, a value with -I*pi/2 besides
    # log((a + b)/(a - b))/2 for |a| > |b|. The value is compared as a
    # number: which method answers first decides its form (log(3)/2 or the
    # equal atanh(1/2)), so a structural comparison failed under load
    from sympy_extras._numeric import reliable_value
    from sympy_extras.assumptions.facts import element
    from sympy_extras.core.limits import Limit
    from sympy_extras.sets import Reals
    p, q = Symbol('p'), Symbol('q')
    value = definite_integral(sin(p * x) * sin(q * x) / x, (x, 0, oo), element(p, Reals) & element(q, Reals))
    assert not value.has(Limit), value
    for at, expected in (({p: Integer(2), q: Integer(1)}, mpmath.log(3) / 2),
                         ({p: Integer(-1), q: Rational(1, 2)}, -mpmath.log(3) / 2)):
        found = value.subs(at)
        if not found.has(Integral):
            number = reliable_value(found, 30)
            assert number is not None and abs(complex(number) - complex(expected)) < 1e-20, (value, at, found)
