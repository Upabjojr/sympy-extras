"""Regression tests of sympy-extras#53: the cases of a definite integral
which were missing on sets of measure zero of the real parameters (a
pole which is removable on a curve of their plane, the walls where a
singularity is at an end with parameters, the isolated values which a
condition leaves out), and the integrals of ``exp(a*x)*log(x)`` and
``Ei(a*x)`` for a real ``a`` of either sign. Every value is compared
with mpmath's quadrature on both sides of every condition and at the
isolated values."""
from __future__ import annotations

from typing import Callable, Mapping, Optional

import mpmath

from sympy_extras.core import EulerGamma, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.logic import true
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.core.relational import Ne, eq, ne
from sympy_extras.functions import Ei, Piecewise, Si, cos, exp, log, sin
from sympy_extras.functions.elementary.complexes import Arg, abs_, arg
from sympy_extras.functions.elementary.piecewise import ExprCondPair
from sympy_extras.integrals.antiderivative import antiderivative, continuous_at, generic_antiderivative
from sympy_extras.integrals.conditions import ConditionalValue, real_form
from sympy_extras.integrals.definite import _monotone_cubic, _parameter_cases, definite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.parameterline import removable_polynomials
from sympy_extras.integrals.parameterspace import parameter_space
from sympy_extras.polys.cad.indexedroot import indexed_root

t = Symbol('t')
x = Symbol('x')
a = Symbol('a', real=True)
b = Symbol('b', real=True)
p, q = Symbol('p'), Symbol('q')

_Values = Mapping[Symbol, Rational]


def _float(point: Rational) -> mpmath.mpf:
    return mpmath.mpf(point.p) / point.q


def _value_at(value: Expr, values: _Values) -> Optional[complex]:
    """The number the value gives at the values of the parameters;
    ``None`` where it is the unevaluated integral, an infinity or
    undefined."""
    at = value.subs(dict(values))
    assert not isinstance(at, Piecewise), (value, values)
    if at.has(Integral, oo, -oo, nan, zoo):
        return None
    number = numeric_value(at, 80)
    assert number is not None, (value, values)
    return complex(number)


def _close(found: Optional[complex], expected: complex, where: object) -> None:
    assert found is not None, where
    assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (where, found, expected)


def _log_ratio(v: mpmath.mpf) -> mpmath.mpc:
    """``log(v)/(v - 1)`` with the principal logarithm, by its series
    near the removable singularity ``v = 1`` (the quotient cancels
    there)."""
    u = v - 1
    if abs(u) < mpmath.mpf('1e-6'):
        return mpmath.mpc(1 - u / 2 + u * u / 3)
    return mpmath.log(mpmath.mpc(v)) / u


def test_removable_polynomials() -> None:
    # the curves on which the logarithm vanishes at a pole
    assert removable_polynomials(log(x**2 + p) / (x**2 + q), x) == [p - q - 1]
    assert removable_polynomials(log(x + p) / (x**2 - 2), x) == [p**2 - 2 * p - 1]
    assert removable_polynomials(log(x + p)**2 / ((x - q) * (x - 1)), x) == [p, p + q - 1]
    # no logarithm of a polynomial among the factors, no parameter
    assert removable_polynomials(1 / (x**2 + q), x) == []
    assert removable_polynomials(log(x) / (x - 1), x) == []
    assert removable_polynomials(exp(p * x) * log(x), x) == []


def test_pole_removable_on_a_line_of_the_parameter_plane() -> None:
    # the bug: log(t**2 + a)/(t**2 + b) over (0, oo) had the cases of
    # b > 0 alone. For b < 0 the pole sqrt(-b) lies in the range and the
    # integral diverges, except on the line a = b + 1, where the
    # logarithm vanishes at the pole: it converges there (to
    # pi*asin(sqrt(-b))/sqrt(-b) for -1 < b < 0), and at (a, b) = (1, 0)
    value = definite_integral(log(t**2 + a) / (t**2 + b), (t, 0, oo))
    for number in (Rational(-1, 2), Rational(-1, 4), Rational(-3, 4), Integer(-1), Rational(-3, 2), Integer(-2),
                   Integer(-3), Integer(-5)):
        c = _float(number)
        above = Rational(number.p + number.q, number.q)
        shifted = _float(above)
        nodes = [mpmath.mpf(0), mpmath.sqrt(-c), mpmath.sqrt(-c) + 10, mpmath.inf]
        if c < -1:
            nodes.insert(1, mpmath.sqrt(-c - 1))
        # (the argument of the logarithm from a = b + 1 itself: t**2 + b + 1 loses t**2 next to 0 for b = -1)
        expected = complex(mpmath.quad(lambda u: _log_ratio(u * u + shifted), nodes))
        _close(_value_at(value, {a: above, b: number}), expected, number)
        if -1 < c < 0:
            assert abs(expected - complex(mpmath.pi * mpmath.asin(mpmath.sqrt(-c)) / mpmath.sqrt(-c))) < 1e-9
    _close(_value_at(value, {a: Integer(1), b: Integer(0)}), float(mpmath.pi), 'the point (1, 0)')
    # off the line the pole is not removable: no finite value
    for values in ({a: Integer(1), b: Rational(-1, 2)}, {a: Rational(1, 3), b: Integer(-2)},
                   {a: Integer(-3), b: Integer(-1)}, {a: Integer(2), b: Integer(0)}):
        assert _value_at(value, values) is None, values
    # the cases of b > 0 as before, on the line a = b + 1 too
    for values in ({a: Integer(2), b: Integer(1)}, {a: Rational(1, 2), b: Integer(3)}, {a: Integer(0), b: Integer(2)},
                   {a: Integer(4), b: Integer(3)}):
        ca, cb = _float(values[a]), _float(values[b])
        expected = complex(mpmath.quad(lambda u: mpmath.log(u * u + ca) / (u * u + cb), [0, 1, 10, mpmath.inf]))
        _close(_value_at(value, values), expected, values)


def test_pole_removable_at_a_value_of_one_parameter() -> None:
    # the same with one parameter: log(t + a)/(t - 1) over (0, 2)
    # diverges for every a but 0 (it was left unevaluated there too),
    # where it is pi**2/4
    value = definite_integral(log(t + a) / (t - 1), (t, 0, 2))
    assert value == Piecewise((pi**2 / 4, eq(a, 0)), (Integral(log(t + a) / (t - 1), t, Integer(0), Integer(2)), true))
    expected = complex(mpmath.quad(_log_ratio, [0, 1, 2]))
    _close(_value_at(value, {a: Integer(0)}), expected, 'a = 0')


def test_walls_of_a_singularity_at_an_end_with_parameters() -> None:
    # the bug: 1/sqrt(t - a) over (0, b) was 2*(sqrt(b - a) - sqrt(-a))
    # under Ne(a, 0) & Ne(a, b) and the unevaluated integral at a = 0 and
    # a = b, where the singularity at an end is integrable and the same
    # formula holds: the regions of the plane of the parameters give the
    # walls, and the point where they meet
    def root(u: mpmath.mpf, ca: mpmath.mpf) -> mpmath.mpc:
        return 1 / mpmath.sqrt(mpmath.mpc(u - ca))

    def third(u: mpmath.mpf, ca: mpmath.mpf) -> mpmath.mpc:
        return mpmath.power(mpmath.mpc(u - ca), -mpmath.mpf(1) / 3)

    def logarithm(u: mpmath.mpf, ca: mpmath.mpf) -> mpmath.mpc:
        return mpmath.log(mpmath.mpc(u - ca))

    points = [(Integer(-1), Integer(2)), (Integer(1), Integer(3)), (Integer(3), Integer(1)), (Integer(1), Integer(-2)),
              (Integer(-2), Integer(-1)), (Integer(-1), Integer(-3)), (Integer(0), Integer(2)), (Integer(0), Integer(-2)),
              (Integer(2), Integer(2)), (Integer(-2), Integer(-2)), (Rational(1, 2), Integer(0)), (Integer(0), Integer(0))]
    cases: list[tuple[Expr, Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc]]] = [
        (1 / sqrt(t - a), root), ((t - a)**Rational(-1, 3), third), (log(t - a), logarithm)]
    for f, kernel in cases:
        value = definite_integral(f, (t, 0, b))
        for ca_, cb_ in points:
            ca, cb = _float(ca_), _float(cb_)
            nodes = [mpmath.mpf(0), cb]
            if min(nodes) < ca < max(nodes):
                nodes.insert(1, ca)
            expected = complex(mpmath.quad(lambda u: kernel(u, ca), nodes)) if cb != 0 else 0j
            _close(_value_at(value, {a: ca_, b: cb_}), expected, (f, ca_, cb_))
    # one formula without a condition for the root
    assert not definite_integral(1 / sqrt(t - a), (t, 0, b)).has(Integral, Piecewise)
    # both ends with parameters: 1/sqrt(t) over (a, b), which had its
    # value under Ne(a, 0) & Ne(b, 0)
    value = definite_integral(1 / sqrt(t), (t, a, b))
    assert not value.has(Integral, Piecewise)
    for ca_, cb_ in ((Integer(0), Integer(2)), (Integer(1), Integer(0)), (Integer(-1), Integer(2)), (Integer(3), Integer(1)),
                     (Integer(-2), Integer(0)), (Integer(0), Integer(0)), (Integer(2), Integer(2))):
        ca, cb = _float(ca_), _float(cb_)
        nodes = [ca, cb]
        if min(nodes) < 0 < max(nodes):
            nodes.insert(1, mpmath.mpf(0))
        expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(mpmath.mpc(u)), nodes)) if ca != cb else 0j
        _close(_value_at(value, {a: ca_, b: cb_}), expected, (ca_, cb_))
    # a pole which is not integrable: no value where it is in the closed range
    value = definite_integral((t - a)**Rational(-3, 2), (t, 0, b))
    for ca_, cb_ in ((Integer(1), Integer(2)), (Integer(0), Integer(2)), (Integer(2), Integer(2)), (Integer(-1), Integer(-2))):
        assert _value_at(value, {a: ca_, b: cb_}) is None, (ca_, cb_)
    _close(_value_at(value, {a: Integer(-1), b: Integer(2)}), 2 - 2 / 3**0.5, 'outside the range')


def test_value_refuted_in_a_region_of_the_ends() -> None:
    # the bug: log(t) over (0, b) with a real b was b*log(Abs(b)) - b,
    # the integral of log(Abs(t)): without I*pi*b for b < 0, where the
    # numbers gave 2 - 2*log(2) - 2*I*pi at b = -2; log(b - t) over (0, b)
    # was b*(log(-b) - 1 - I*pi), right for b > 0 alone. A value for
    # every value of the parameters of the ends is checked in each
    # region of their space
    def plain(u: mpmath.mpf, cb: mpmath.mpf) -> mpmath.mpc:
        return mpmath.log(mpmath.mpc(u))

    def square(u: mpmath.mpf, cb: mpmath.mpf) -> mpmath.mpc:
        return mpmath.log(mpmath.mpc(u))**2

    def mirrored(u: mpmath.mpf, cb: mpmath.mpf) -> mpmath.mpc:
        return mpmath.log(mpmath.mpc(cb - u))

    cases: list[tuple[Expr, Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc]]] = [
        (log(t), plain), (log(t)**2, square), (log(b - t), mirrored)]
    for f, kernel in cases:
        value = definite_integral(f, (t, 0, b))
        for number in (Integer(2), Integer(-2), Rational(1, 3), Rational(-5, 2), Integer(0)):
            cb = _float(number)
            expected = complex(mpmath.quad(lambda u: kernel(u, cb), [0, cb])) if cb != 0 else 0j
            _close(_value_at(value, {b: number}), expected, (f, number))
    # the singularity of log(b - x) is at the end b for every b: it cuts
    # nothing, and the space of the parameter (refused for it) is the
    # line cut at b = 0, where the ends meet
    space = parameter_space(log(q - x), x, Integer(0), q, [q], [])
    assert space is not None and space.factors == [q] and len(space.regions) == 2


def test_points_where_the_walls_meet() -> None:
    # the cells of dimension zero of the space of the parameters, and the
    # relation of a wall p = q written on the two parameters
    space = parameter_space(1 / sqrt(x - p), x, Integer(0), q, [p, q], [])
    assert space is not None and space.points == [((0, 0, 0), {p: Integer(0), q: Integer(0)})]
    assert space.condition(list(range(len(space.regions)))) == (ne(p, 0) & ne(p, q) & ne(q, 0))


def test_value_at_zero_of_a_parameter_which_a_condition_leaves_out() -> None:
    # the bug: (1 - cos(a*x))/x**2 over (0, 1) was a*Si(a) + cos(a) - 1
    # under Abs(arg(a**(-2))) <= 0, which is Ne(a, 0) for a real a, and
    # the unevaluated integral at a = 0, where it is 0
    for upper in (1, 2):
        value = definite_integral((1 - cos(a * x)) / x**2, (x, 0, upper))
        assert isinstance(value, Piecewise) and not value.has(Integral, Arg), value
        for number in (Integer(0), Integer(2), Integer(-2), Rational(1, 2), Rational(-7, 3)):
            c = _float(number)
            expected = complex(mpmath.quad(lambda u: 2 * mpmath.sin(c * u / 2)**2 / u**2, [0, upper]))
            _close(_value_at(value, {a: number}), expected, (upper, number))
    assert definite_integral((1 - cos(a * x)) / x**2, (x, 0, 1)) == Piecewise(
        (Integer(0), eq(a, 0)), (a * Si(a) + cos(a) - 1, true))
    # the condition in its real form
    assert real_form(abs_(arg(a**(-2))) <= 0, None) == ne(a, 0)
    assert real_form(abs_(arg(Symbol('s', positive=True))) <= 0, None) is true
    assert real_form(abs_(arg(p**(-2))) <= 0, None) == (abs_(arg(p**(-2))) <= 0)


def test_antiderivatives_by_parts_with_a_parameter() -> None:
    # the bug: exp(a*t)*log(t) and Ei(a*t) had no antiderivative with a
    # parameter a (the rules give the exponential with the case a = 0,
    # which was not integrated again): the generic branch, by parts
    for f in (exp(a * t) * log(t), t * exp(a * t) * log(t), Ei(a * t), t * Ei(a * t), Si(a * t), Ei(a * t + b),
              exp(2 * t) * Ei(a * t)):
        F = antiderivative(f, t, None)
        assert F is not None and not F.has(Integral, Piecewise), f
        difference = diff(F, t) - f
        for values in ({t: Rational(7, 3), a: Rational(5, 7), b: Rational(1, 3)},
                       {t: Rational(1, 3), a: Rational(-5, 7), b: Rational(-2, 3)}):
            number = numeric_value(difference.subs(values), 100)
            assert number is not None and abs(complex(number)) < 1e-25, (f, values)
    assert antiderivative(Ei(a * t), t, None) == t * Ei(a * t) - exp(a * t) / a
    # the generic branch of the form of the rules for one value
    assert generic_antiderivative(Piecewise((exp(a * t) / a, ne(a, 0)), (t, true)), t) == exp(a * t) / a
    # continuity for the generic values of the parameters
    assert continuous_at(Ei(a * t), t, Integer(1), None, True) and not continuous_at(Ei(a * t), t, Integer(1))
    assert not continuous_at(Ei(a * t), t, Integer(0), None, True)


def test_exponential_times_logarithm_with_a_parameter_of_either_sign() -> None:
    # the bug: exp(a*x)*log(x) and Ei(a*x) over (0, 1) with a real a
    # came back unevaluated (they had values for a symbol declared
    # positive only)
    cases: list[tuple[Expr, tuple[int, int], Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf], bool]] = [
        (exp(a * x) * log(x), (0, 1), lambda u, c: mpmath.exp(c * u) * mpmath.log(u), True),
        (exp(a * x) * log(x), (0, 2), lambda u, c: mpmath.exp(c * u) * mpmath.log(u), True),
        (exp(a * x) * log(x), (1, 2), lambda u, c: mpmath.exp(c * u) * mpmath.log(u), True),
        (Ei(a * x), (0, 1), lambda u, c: mpmath.ei(c * u), False)]
    for f, (lower, upper), kernel, at_zero in cases:
        value = definite_integral(f, (x, lower, upper))
        assert not value.has(Integral), (f, lower, upper, value)
        numbers = [Integer(-2), Rational(-1, 2), Rational(1, 2), Integer(3)] + ([Integer(0)] if at_zero else [])
        for number in numbers:
            c = _float(number)
            expected = complex(mpmath.quad(lambda u: kernel(u, c), [lower, upper]))
            _close(_value_at(value, {a: number}), expected, (f, lower, upper, number))
    assert definite_integral(exp(a * x) * log(x), (x, 0, 1)) == Piecewise(
        (Integer(-1), eq(a, 0)), ((log(abs_(a)) - Ei(a) + EulerGamma) / a, true))
    # Ei(0*x) is -oo: no finite value at a = 0
    assert _value_at(definite_integral(Ei(a * x), (x, 0, 1)), {a: Integer(0)}) is None


def test_cubic_with_one_real_root_for_every_parameter() -> None:
    # the bug: 1/sqrt(t**3 + t + a) over (0, oo) came back unevaluated
    # (the real root of the cubic is not a rational function of a): the
    # root as the parameter, and the value with it as an indexed root
    def increasing(u: mpmath.mpf, c: mpmath.mpf) -> mpmath.mpf:
        return u**3 + u + c

    def decreasing(u: mpmath.mpf, c: mpmath.mpf) -> mpmath.mpf:
        return c - u**3 - 2 * u

    first = t**3 + t + a
    second = a - t**3 - 2 * t
    numbers = [Integer(-10), Integer(-3), Integer(-2), Rational(-1, 2), Integer(0), Rational(1, 2), Integer(1),
               Integer(3), Integer(10)]
    cases: list[tuple[Expr, Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf], bool]] = [
        (first, increasing, False), (first, increasing, True), (second, decreasing, False)]
    for P, polynomial, from_the_root in cases:
        root = indexed_root(P, t, 0)
        value = definite_integral(1 / sqrt(P), (t, root if from_the_root else Integer(0), oo))
        assert not value.has(Integral), (P, from_the_root)
        for number in numbers:
            c = _float(number)
            at_root = mpmath.findroot(lambda u: polynomial(u, c), (-100, 100), solver='bisect')
            lower = at_root if from_the_root else mpmath.mpf(0)
            nodes = [lower, abs(at_root) * 10 + 10, mpmath.inf]
            if lower < at_root:
                nodes.insert(1, at_root)
            expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(mpmath.mpc(polynomial(u, c))), nodes))
            found = _value_at(value, {a: number})
            assert found is not None and abs(found - expected) < 1e-6, (P, from_the_root, number, found, expected)
    # the cases on the line of the root are intervals of the parameter:
    # the root of t**3 + t + a is positive for a < 0 (the last one, which
    # the others leave, is written true: the cases cover the line)
    value = definite_integral(1 / sqrt(first), (t, 0, oo))
    assert isinstance(value, Piecewise) and {pair.cond for pair in value.args if isinstance(pair, ExprCondPair)} \
        == {a >= 0, true} and not value.has(Integral)
    # the bugs: t/sqrt(t**3 + t + a) over (0, 1) came back unevaluated
    # (the reduction to Legendre's integrals with the root as the
    # parameter did not end in the time of its cell); then, with the
    # case Eq(r, 0) found on the line of the root, which no sample
    # between the bounds of the cases confirms, it had no value at all;
    # and a = -2, where the root is the end 1, had no case
    value = definite_integral(t / sqrt(first), (t, 0, 1))
    assert isinstance(value, Piecewise)
    conditions = {pair.cond for pair in value.args if isinstance(pair, ExprCondPair)}
    assert eq(a, 0) in conditions and eq(a, -2) in conditions, conditions
    for number in (Integer(10), Rational(10, 27), Integer(0), Rational(-5, 8), Integer(-2), Rational(-100, 27),
                   Integer(-30)):
        c = _float(number)
        at_root = mpmath.findroot(lambda u: increasing(u, c), (-100, 100), solver='bisect')
        nodes = [mpmath.mpf(0), mpmath.mpf(1)]
        if 0 < at_root < 1:
            nodes.insert(1, at_root)
        expected = complex(mpmath.quad(lambda u: u / mpmath.sqrt(mpmath.mpc(increasing(u, c))), nodes))
        found = _value_at(value, {a: number})
        assert found is not None and abs(found - expected) < 1e-6, (number, found, expected)
    # the bug: sqrt(t**3 + t + a)/(t + 3)**3 over (0, oo) came back
    # unevaluated; the value of its case holds off the root -1 (a = 2),
    # where the reduction sends the pole -3 to infinity: that point
    # leaves the condition of the case and gets one of its own. (Such a
    # value is not offered to the other cells: on the cell of the positive
    # roots the samples confirmed it, with no case at the root 1 where it
    # has no value, and the check at that root then left no value at all.)
    value = definite_integral(sqrt(first) / (t + 3)**3, (t, 0, oo))
    assert isinstance(value, Piecewise)
    conditions = {pair.cond for pair in value.args if isinstance(pair, ExprCondPair)}
    assert eq(a, 2) in conditions, conditions
    # the bug: the case a < 0 had no value. The radicand is negative from
    # 0 to the root r, where its principal root is I times a positive
    # number, and the image of the pole -3 under the cosine map of that
    # piece mirrors into the range for 1/2 < r < 1 alone; at r = 1/2 and
    # r = 1 (a = -5/8 and a = -2) it is the image of the end 0, at r = 4
    # (a = -68) the pole is sent to infinity: cases of their own
    # (the cases cover the line: the last one, a < 0, is written true)
    assert true in conditions and {eq(a, Rational(-5, 8)), eq(a, -2), eq(a, -68)} <= conditions, conditions
    assert not value.has(Integral)
    for number in (Rational(-1, 100), Rational(-1, 5), Rational(-5, 8), Integer(-1), Rational(-7, 4), Integer(-2),
                   Integer(-3), Integer(-30), Integer(-68), Integer(-130), Integer(-1000)):
        c = _float(number)
        real = [z.real for z in mpmath.polyroots([1, 0, 1, c]) if abs(z.imag) < 1e-12][0]
        expected = complex(mpmath.quad(lambda u: mpmath.sqrt(mpmath.mpc(increasing(u, c))) / (u + 3)**3,
                                       [0, real, real + 1, real + 10, real + 100, mpmath.inf]))
        assert expected.imag > 0
        found = _value_at(value, {a: number})
        assert found is not None and abs(found - expected) < 1e-6 * (1 + abs(expected)), (number, found, expected)
    # (the bug: no value for a > 30, where the root lies below the pole -3
    # and the range holds the mirror image of the pole under the cosine
    # map; the cut a = 30 is a case of its own)
    assert (a > 30) in conditions and eq(a, 30) in conditions, conditions
    for number in (Rational(1, 2), Integer(0), Integer(2), Integer(3), Integer(29), Rational(59, 2), Integer(30),
                   Rational(61, 2), Integer(31), Integer(40), Integer(130), Integer(1000)):
        c = _float(number)
        expected = complex(mpmath.quad(lambda u: mpmath.sqrt(increasing(u, c)) / (u + 3)**3, [0, 1, 10, mpmath.inf]))
        found = _value_at(value, {a: number})
        assert found is not None and abs(found - expected) < 1e-6, (number, found, expected)
    # a cubic with three real roots for some values of the parameter, a
    # root which is a radical of it, a parameter in another coefficient
    assert _monotone_cubic(x**3 + x + p, x, p) is not None
    assert _monotone_cubic(x**3 - 3 * x + p, x, p) is None
    assert _monotone_cubic(x**3 + p, x, p) is None
    assert _monotone_cubic(x**3 + p * x + 1, x, p) is None
    assert _monotone_cubic(x**2 + x + p, x, p) is None


def test_cube_root_radicand_times_a_rational_function_with_a_pole() -> None:
    # the bugs: sqrt(t**3 - a)/(t + 2)**3 over (1, oo) had its cases or
    # not as the load of the machine left time for them (the reductions
    # to Legendre's integrals ran after the antiderivatives and the
    # methods on the whole line, which have nothing for it, under what
    # these had left of the time of the cells), no value for a < -8
    # (the mirror image of the pole -2 in the range), and took twice the
    # time limit. Every cell and every cut is a case, in this order of
    # the line
    f = sqrt(t**3 - a) / (t + 2)**3
    line = _parameter_cases(f, t, Integer(1), oo, None)
    assert line is not None and line._legendre_first()
    whole: list[int] = []

    def generic() -> Optional[ConditionalValue]:
        whole.append(1)
        return None

    completed = line.complete(generic)
    # (the methods on the whole line are not run: every cell has its value)
    assert completed is not None and not whole
    assert all(state.value is not None for state in line.states)
    assert sum(1 for state in line.states if any(state.value is c for c in line._legendre)) == 4
    value = definite_integral(f, (t, 1, oo))
    assert isinstance(value, Piecewise)
    conditions = [pair.cond for pair in value.args if isinstance(pair, ExprCondPair)]
    # the bug: the exceptional points of the cells -8 < a < 0 and a > 1 (the pole -2 is sent to
    # infinity by the map of the reduction there) were left out of the values of these cells, inside
    # them (Piecewise((v, Ne(a, 10 - 6*sqrt(3)))), and the integral had no value at them: they are
    # cases of their own, each before its cell, with the integral at the point (the cubic in the
    # variable t/|r|, r its real root 1 - sqrt(3) or 1 + sqrt(3), has rational roots)
    low, high = 10 - 6 * sqrt(3), 10 + 6 * sqrt(3)
    # (the bug: the values of the cells -8 < a < 0 and 0 < a < 1 divided by zero at two other points,
    # where the image of the end 1 under the cosine map is 0, and nothing said so)
    left, right = Rational(-5, 4) - 3 * sqrt(3) / 4, Rational(-5, 4) + 3 * sqrt(3) / 4
    # (the last one, a > 1, is written true: the cases cover the line)
    assert conditions == [a < -8, eq(a, -8), eq(a, low), eq(a, left), (a > -8) & (a < 0), eq(a, 0),
                               eq(a, right), (a > 0) & (a < 1), eq(a, 1), eq(a, high), true], conditions
    assert not value.atoms(Ne)
    assert not any(isinstance(pair.expr, Piecewise) for pair in value.args) and not value.has(Integral)
    for point in (low, high, left, right):
        with mpmath.workdps(40):
            exact = numeric_value(point, 200)
            assert exact is not None
            c = mpmath.mpf(exact.real)
            # (in w = 1/sqrt(u), where the integrand is analytic at the infinite end w = 0; a node at
            # the root of the cubic when it is in the range)
            nodes = [mpmath.mpf(0)] + ([1 / mpmath.sqrt(mpmath.cbrt(c))] if c > 1 else []) + [mpmath.mpf(1)]
            expected = mpmath.quad(lambda w: 2 * mpmath.sqrt(mpmath.mpc(w**-6 - c)) / (w**-2 + 2)**3 / w**3, nodes)
            at_point = numeric_value(value.subs(a, point), 200)
            assert at_point is not None and abs(at_point - expected) < mpmath.mpf(10)**(-30), (point, at_point, expected)
    for number in (Integer(-1000), Integer(-109), Integer(-27), Integer(-10), Rational(-17, 2), Rational(-65, 8),
                   Integer(-8), Rational(-63, 8), Rational(-15, 2), Integer(-4), Integer(-1), Rational(-2, 5),
                   Rational(-1, 100), Integer(0), Rational(1, 100), Rational(1, 2), Rational(99, 100), Integer(1),
                   Rational(101, 100), Integer(2), Integer(8), Integer(27), Integer(1000)):
        c = _float(number)
        root = mpmath.cbrt(c) if c > 1 else mpmath.mpf(1)
        nodes = sorted({mpmath.mpf(1), root, root + 20, root + 300}) + [mpmath.inf]
        with mpmath.workdps(25):
            expected = complex(mpmath.quad(lambda u: mpmath.sqrt(mpmath.mpc(u**3 - c)) / (u + 2)**3, nodes))
        # (a plain substitution: the cases whose condition fails at the number are not evaluated there,
        # where the value of a cell at a cut on its edge divides by a hidden zero and took minutes)
        found = _value_at(value, {a: number})
        assert found is not None and abs(found - expected) < 1e-8 * (1 + abs(expected)), (number, found, expected)
    # the reduction is not the first method where the methods on the
    # whole line have the short forms: a monomial beside the root
    for g in (1 / sqrt(t**3 - a), t**2 * sqrt(t**3 - a), sqrt(t**2 - a) / (t + 2)**3, log(t**2 + a) / (t + 2)**2):
        other = _parameter_cases(g, t, Integer(1), oo, None)
        assert other is not None and not other._legendre_first(), g


def test_isolated_values_of_an_integer_parameter() -> None:
    # sin(x)**2*cos(n*x) over (-pi, pi) for a positive integer n: the
    # generic value -4*sin(pi*n)/(n*(n**2 - 4)) is 0 under the flags,
    # which hides its singular point n = 2 from the cases of the driver
    # (the bug: the value was 0, without -pi/2 at n = 2, and the Fourier
    # series of sin(x)**2 had no term but its constant)
    from sympy_extras.series.fourier import FourierSeries, fourier_series
    n = Symbol('n', integer=True, positive=True)
    value = definite_integral(sin(x)**2 * cos(n * x), (x, -pi, pi))
    assert value == Piecewise((-pi / 2, eq(n, 2)), (Integer(0), true))
    for k in range(1, 6):
        expected = mpmath.quad(lambda u: mpmath.sin(u)**2 * mpmath.cos(k * u), [-mpmath.pi, mpmath.pi])
        assert abs(float(value.subs(n, Integer(k))) - float(expected)) < 1e-12, k
    # the values which the flags leave the parameter keep their cases
    m = Symbol('m', positive=True)
    assert definite_integral(sin(x)**2 * cos(m * x), (x, -pi, pi)) \
        == Piecewise((-pi / 2, eq(m, 2)), (-4 * sin(pi * m) / (m * (m**2 - 4)), true))
    series = fourier_series(sin(x)**2, (x, -pi, pi), finite=False)
    assert isinstance(series, FourierSeries)
    assert series.truncate(2) == Rational(1, 2) - cos(2 * x) / 2
