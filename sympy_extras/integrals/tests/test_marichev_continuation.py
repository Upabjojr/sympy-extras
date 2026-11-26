"""Regression tests of sympy-extras#53: the wrong branch of the
Marichev–Slater continuation of ``Integral(1/(t**2 - a), (t, 0, 1))`` for
``-1 < a < 0`` and its siblings, and the check which let it through.
Every value is compared with mpmath's quadrature at values of the
parameter on both sides of every case boundary."""
from __future__ import annotations

import random
from typing import Callable

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import and_, or_
from sympy_extras.functions import Abs, Piecewise, acot, arg, atan, atanh, cos, log, sin
from sympy_extras.integrals.conditions import ConditionalValue, sample_values, satisfiable_region
from sympy_extras.integrals.definite import (_guarded, _Integrator, _pole_guard, _refuted, definite_integral,
                                             verify_numerically)
from sympy_extras.integrals.integral import Integral, is_unevaluated
from sympy_extras.integrals.marichev import mellin_integrate
from sympy_extras.integrals.parametric import parametric_integral
from sympy_extras.integrals.slater import MeijerG, expand_meijerg

t = Symbol('t', positive=True)
x = Symbol('x')
a = Symbol('a', real=True)

#: values of the parameter on both sides of -1 (and of -4, -8, -16, the
#: boundaries of the ranges mapped from (0, 2))
_NEGATIVE: list[Rational] = [Rational(-1, 4), Rational(-1, 2), Rational(-9, 10), Rational(-11, 10), Rational(-3, 2),
                             Integer(-3), Integer(-5), Integer(-20)]


#: a region which is not empty, which the solver cannot decide and in
#: which no candidate of the sampler falls
_THIN = sin(a) > Rational(999999, 1000000)


def _number(e: Expr, point: Rational) -> complex:
    value = numeric_value(e.subs(a, point), 80)
    assert value is not None, (e, point)
    return complex(value)


def _float(point: Rational) -> float:
    return point.p / point.q


def _agrees(value: Expr, g: Callable[[mpmath.mpf, float], mpmath.mpf], ends: list[float]) -> None:
    """``value`` against the quadrature of ``g(t, a)`` at every point."""
    for point in _NEGATIVE:
        expected = complex(mpmath.quad(lambda u: g(u, float(_float(point))), ends))
        assert abs(_number(value, point) - expected) < 1e-9 * (1 + abs(expected)), (value, point)


def test_g_function_on_the_principal_sheet() -> None:
    # #53: wrong branch of the Marichev continuation
    # hyperexpand lifts -a as exp_polar(I*pi)*a, of argument 2*pi for a < 0:
    # the G-function of Integral(1/(t**2 - a), (t, 0, 1)) at -a came out
    # 2*(acoth(sqrt(1/a)) - I*pi/2)/sqrt(1/a) for |a| < 1, which is
    # -2.034 at a = -1/4, where the function is 1.107
    half = Rational(1, 2)
    found = expand_meijerg(MeijerG(Integer(1), [Integer(1)], [Integer(1), 3 * half], [half, Integer(1), Integer(1)],
                                   [], -a))
    assert found is not None
    for point in _NEGATIVE:
        with mpmath.workdps(30):
            expected = complex(mpmath.meijerg([[1], [1, 1.5]], [[0.5, 1, 1], []], -_float(point)))
        assert abs(_number(found.value, point) - expected) < 1e-9, point


def test_wrong_branch_of_the_marichev_continuation() -> None:
    # #53: wrong branch of the Marichev continuation
    # -(acot(1/sqrt(-a)) + pi/2)/sqrt(-a) for a > -1, a negative value
    # (-4.0689 at a = -1/4) of the integral of a positive function, whose
    # value is atan(1/sqrt(-a))/sqrt(-a) (2.2143)
    found = mellin_integrate(1 / (t**2 - a), t, None, 'lower')
    assert found is not None
    _agrees(found.value, lambda u, c: 1 / (u**2 - c), [0, 1])
    assert abs(_number(found.value, Rational(-1, 4)) - 2 * float(mpmath.atan(2))) < 1e-12


def test_marichev_continuation_over_the_mapped_range() -> None:
    # #53: wrong branch of the Marichev continuation
    # Integral(1/(t**2 - a), (t, 0, 2)), mapped onto (0, 1): negative
    # for -4 < a < 0 (-3.6315 at a = -1/4 for 2.6516)
    found = mellin_integrate(2 / (4 * t**2 - a), t, None, 'lower')
    assert found is not None
    _agrees(found.value, lambda u, c: 2 / (4 * u**2 - c), [0, 1])


def test_marichev_continuation_over_the_upper_range() -> None:
    # #53: wrong branch of the Marichev continuation
    # Integral(1/(t**2 - a), (t, 1, oo)) was (acoth(sqrt(a)) - I*pi/2)/sqrt(a)
    # for a < -1: -1.2092 at a = -3 for 0.6046
    found = mellin_integrate(1 / (t**2 - a), t, None, 'upper')
    assert found is not None
    _agrees(found.value, lambda u, c: 1 / (u**2 - c), [1, 10, mpmath.inf])


def test_marichev_continuation_of_a_logarithm() -> None:
    # #53: wrong branch of the Marichev continuation
    # Integral(t/(t**2 - a), (t, 0, 1)) was log(1 - 1/a)/2 + I*pi for
    # a > -1: a complex value of a real integral
    found = mellin_integrate(t / (t**2 - a), t, None, 'lower')
    assert found is not None
    _agrees(found.value, lambda u, c: u / (u**2 - c), [0, 1])


def test_marichev_continuation_of_a_cubic() -> None:
    # #53: wrong branch of the Marichev continuation
    # the G-function expanded at a symbol leaves polar numbers in sums
    # (1 - exp_polar(5*I*pi/3)/w**(1/3)), which have no value: the two
    # sides of |a| = 8 are compared with them projected, and are one formula
    found = mellin_integrate(2 / (8 * t**3 - a), t, None, 'lower')
    assert found is not None
    assert not found.value.has(Piecewise)
    _agrees(found.value, lambda u, c: 2 / (8 * u**3 - c), [0, 1])


def test_no_value_where_the_integral_diverges() -> None:
    # #53: wrong branch of the Marichev continuation
    # a > 0 with the pole sqrt(a) inside the range: no finite value there,
    # and the value on the other side of the case boundary a = 1
    positive = Symbol('a', positive=True)
    value = definite_integral(1 / (x**2 - positive), (x, 0, 1))
    for point in (Rational(1, 4), Rational(1, 2), Rational(9, 10)):
        assert is_unevaluated(value.subs(positive, point)) or value.subs(positive, point).has(oo), point
    for point in (Rational(11, 10), Integer(3), Integer(17)):
        number = numeric_value(value.subs(positive, point), 80)
        assert number is not None
        expected = complex(mpmath.quad(lambda u: 1 / (u**2 - _float(point)), [0, 1]))
        assert abs(complex(number) - expected) < 1e-9, point


def test_constant_of_the_parametric_method_under_a_condition() -> None:
    # #53: wrong branch of the Marichev continuation
    # log(t**2 - a) over (0, 1) by differentiation in a: the derivative
    # holds under a < 0, and the constant was fixed by the limit a -> 0
    # from the right, across the cut of the primitive (a value off by
    # log(-a), -2.056 at a = -1/4 for -0.670), checked at samples a > 0
    # only, where the value does not hold
    found = parametric_integral(log(x**2 - a), x, Integer(0), Integer(1), a)
    assert found is not None
    _agrees(found.value, lambda u, c: mpmath.log(u**2 - c), [0, 1])


def test_no_value_where_an_unplaced_pole_is_in_the_range() -> None:
    # #53: wrong branch of the Marichev continuation (a sibling)
    # Integral(1/(x**2 - a*x + 1), (x, 0, 1)) was (-log(a + sqrt(a**2 - 4))
    # + log(2) + I*pi)/sqrt(a**2 - 4) for every real a: the poles a/2 +-
    # sqrt(a**2 - 4)/2, real for some a only, are not placed against the
    # range, and for a > 2 one of them is inside, where the integral
    # diverges (a finite complex value, -0.43 + 1.40*I at a = 3)
    f = 1 / (x**2 - a * x + 1)
    integrator = _Integrator(None)
    # (the poles as the integrator finds them, which takes it seconds)
    key = (f, Integer(0), Integer(1))
    integrator._singular_points[key] = [a / 2 - sqrt(a**2 - 4) / 2, a / 2 + sqrt(a**2 - 4) / 2]
    integrator._singular_cache[key] = None
    guard = _pole_guard(integrator, f, x, Integer(0), Integer(1), None)
    for point in (Rational(5, 2), Integer(3), Integer(17)):
        assert guard.subs(a, point) == False, point  # noqa: E712
    # no pole in the range: complex poles, and real ones outside
    for point in (Integer(-17), Integer(-3), Rational(-1, 2), Integer(1), Rational(3, 2)):
        assert guard.subs(a, point) == True, point  # noqa: E712
    value = ConditionalValue(Integer(1), a < 5)
    guarded = _guarded(value, guard, None)
    assert guarded is not None and guarded.condition.subs(a, Integer(3)) == False  # noqa: E712
    # nothing to exclude where the singularities are placed
    assert _pole_guard(_Integrator(None), 1 / (x - a), x, Integer(0), Integer(1), None) == True  # noqa: E712


def test_samples_under_conditions_beyond_the_solver() -> None:
    # #53: wrong branch of the Marichev continuation
    # no sample was found under Abs(arg(-1/a)) < pi, the condition of the
    # value of the Marichev method (the solver cannot decide it), so that
    # the wrong branch was checked nowhere
    rng = random.Random(7)
    for statements in ([Abs(arg(-1 / a)) < pi], [a < 0, Abs(arg(-1 / a)) < pi],
                       [a > -1, a < 0, or_(Abs(a) > 1, Abs(a) < 1), Abs(arg(-1 / a)) < pi],
                       [a < -1, Abs(arg(-1 / a)) < pi], [Abs(-a / 8) > 1, Abs(arg(-a / 8)) < pi]):
        point = sample_values([a], statements, rng)
        assert point is not None, statements
        for statement in statements:
            assert statement.subs(a, point[a]) == True, (statement, point)  # noqa: E712
    # a region which is empty, and one of which nothing is known
    assert sample_values([a], [a > 1, a < 0], rng) is None
    assert satisfiable_region([a], [a > 1, a < 0]) is False
    assert sample_values([a], [_THIN], rng) is None
    assert satisfiable_region([a], [_THIN]) is None
    # a region the solver cannot decide, which is empty by ask
    assert satisfiable_region([a], [cos(a) > 2]) is False


def _cases(inner: Expr) -> tuple[Expr, Expr]:
    f = 1 / (x**2 - a)
    condition = and_(a < 0, or_(Abs(a) > 1, Abs(a) < 1), Abs(arg(-1 / a)) < pi)
    outer = -atanh(1 / sqrt(a)) / sqrt(a)
    return f, Piecewise((Piecewise((inner, a > -1), (outer, True)), condition),
                        (Integral(f, x, Integer(0), Integer(1)), True))


def test_wrong_branch_is_refuted() -> None:
    # #53: wrong branch of the Marichev continuation
    # verify_numerically gave None for the value with the wrong branch (no
    # sample under its condition), and nothing checked the values of the
    # Marichev method: both are closed
    f, wrong = _cases(-(acot(1 / sqrt(-a)) + pi / 2) / sqrt(-a))
    assert verify_numerically(wrong, f, x, Integer(0), Integer(1)) is False
    f, right = _cases(atan(1 / sqrt(-a)) / sqrt(-a))
    assert verify_numerically(right, f, x, Integer(0), Integer(1)) is not False
    condition = and_(a < 0, Abs(arg(-1 / a)) < pi)
    inner = Piecewise((-(acot(1 / sqrt(-a)) + pi / 2) / sqrt(-a), a > -1), (-atanh(1 / sqrt(a)) / sqrt(a), True))
    assert _refuted(ConditionalValue(inner, condition), f, x, Integer(0), Integer(1), None)
    inner = Piecewise((atan(1 / sqrt(-a)) / sqrt(-a), a > -1), (-atanh(1 / sqrt(a)) / sqrt(a), True))
    assert not _refuted(ConditionalValue(inner, condition), f, x, Integer(0), Integer(1), None)


def test_branch_without_a_sample_is_not_verified() -> None:
    # #53: wrong branch of the Marichev continuation
    # a branch which gives a value in a region no sample is found in, the
    # region not proved empty, passed as "nothing to check"; an empty
    # region and the unevaluated branch need no sample
    f = 1 / (x**2 + 1 + a**2)
    right = atan(1 / sqrt(a**2 + 1)) / sqrt(a**2 + 1)
    unknown = Piecewise((Integer(7), _THIN), (right, True))
    assert verify_numerically(unknown, f, x, Integer(0), Integer(1)) is False
    empty = Piecewise((Integer(7), and_(a > 1, a < 0)), (right, True))
    assert verify_numerically(empty, f, x, Integer(0), Integer(1)) is True
    unevaluated = Piecewise((Integral(f, x, Integer(0), Integer(1)), _THIN), (right, True))
    assert verify_numerically(unevaluated, f, x, Integer(0), Integer(1)) is True
