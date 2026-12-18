"""Regression tests of sympy-extras#53: the cases of a real parameter of
a definite integral, complete on the line of the parameter. Every value
is compared with mpmath's quadrature on both sides of every boundary of
the cases, and no finite value is given where the integral diverges."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, or_, true
from sympy_extras.core.relational import Ne, Relational, eq
from sympy_extras.functions import Abs, Piecewise, arg, atan, erf, exp, log
from sympy_extras.integrals.conditions import ConditionalValue, decide, without_reciprocals
from sympy_extras.integrals.definite import (_agrees, _covers_the_line, _Integrator, _parameter_cases,
                                             _parametric_polynomial_zeros, _pole_guard, _quadrature, _refuted,
                                             definite_integral, verify_numerically)
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.parameterline import merged_condition, parameter_line, singular_polynomials

t = Symbol('t')
x = Symbol('x')
a = Symbol('a', real=True)

_Kernel = Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc]


def _float(point: Rational) -> mpmath.mpf:
    return mpmath.mpf(point.p) / point.q


def _expected(g: _Kernel, point: Rational, nodes: Sequence[mpmath.mpf]) -> complex:
    c = _float(point)
    return complex(mpmath.quad(lambda u: g(u, c), list(nodes)))


def _value_at(value: Expr, point: Rational) -> Optional[complex]:
    """The number the value gives at the point; ``None`` where it is the
    unevaluated integral or an infinity."""
    # (a plain substitution: the conditions of the cases are resolved by the core, which does not
    # evaluate the cases which do not apply; the matching case was picked by hand here before, and a
    # point at which no condition held was evaluated in the whole Piecewise)
    at = value.subs(a, point)
    if at.has(Integral, oo, -oo):
        return None
    number = numeric_value(at, 80)
    assert number is not None, (value, point)
    return complex(number)


def _check(value: Expr, g: _Kernel, ends: tuple[float, float], finite: Sequence[Rational],
           divergent: Sequence[Rational], singular: Optional[Callable[[mpmath.mpf], mpmath.mpf]] = None) -> None:
    """``value`` against the quadrature of ``g(t, a)`` at the points
    where the integral converges (cut at the ``singular`` point of the
    range when there is one), and no finite value at the others."""
    for point in finite:
        nodes = [mpmath.mpf(ends[0]), mpmath.mpf(ends[1])]
        if singular is not None:
            inside = singular(_float(point))
            if nodes[0] < inside < nodes[1]:
                nodes.insert(1, inside)
        if nodes[-1] == mpmath.inf:
            nodes[-1:] = [nodes[-2] + 10, mpmath.inf]
        expected = _expected(g, point, nodes)
        found = _value_at(value, point)
        assert found is not None, (value, point)
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (value, point, found, expected)
    for point in divergent:
        assert _value_at(value, point) is None, (value, point)


def _points(*numbers: tuple[int, int]) -> list[Rational]:
    return [Rational(p, q) for p, q in numbers]


_NEGATIVE = _points((-20, 1), (-3, 1), (-11, 10), (-9, 10), (-1, 4))
_ABOVE_ONE = _points((11, 10), (3, 2), (3, 1), (17, 1))
_UNIT = _points((0, 1), (1, 4), (1, 2), (9, 10), (1, 1))


def test_line_of_the_parameter() -> None:
    # #53: complete cases in a real parameter
    # the line of the parameter is cut where a zero of a denominator, a
    # radicand or the argument of a logarithm crosses an end of the range,
    # meets another or goes to infinity
    zero, one, two = Integer(0), Integer(1), Integer(2)
    cases: list[tuple[Expr, Expr, Expr, list[Expr]]] = [
        (1 / (x**2 - a), zero, one, [zero, one]), (1 / (x**2 - a), zero, two, [zero, Integer(4)]),
        (1 / (x**2 - a), one, oo, [zero, one]), (log(x**2 - a), zero, two, [zero, Integer(4)]),
        (1 / sqrt(x**2 - a), zero, one, [zero, one]), (1 / (a * x - 1), zero, one, [zero, one]),
        (1 / (x**2 + a), zero, one, [Integer(-1), zero]), (1 / (x**3 - a), zero, one, [zero, one]),
        (1 / (x**2 - a * x + 1), zero, one, [Integer(-2), two]), (x / (x**2 + 1), zero, one, [])]
    for f, lower, upper, cuts in cases:
        line = parameter_line(f, x, lower, upper, a, [])
        if not f.has(a):
            assert line is None
            continue
        assert line is not None and line.cuts == cuts, (f, lower, upper)
        assert len(line.cells) == 2 * len(cuts) + 1
        for cell, bound in zip(line.cells[::2], cuts + [oo]):
            assert len(cell.samples) == 5 and all((sample < bound) == True for sample in cell.samples)  # noqa: E712
    # the bounds of the assumptions are cuts: an assumption holds in the
    # whole of a cell or nowhere in it
    line = parameter_line(1 / (x**2 - a), x, zero, one, a, [a > Rational(1, 2)])
    assert line is not None and line.cuts == [zero, Rational(1, 2), one]
    # nothing for an integrand which is not built from polynomials by
    # powers, logarithms and exponentials above the line, or whose
    # exponents have the parameter
    assert parameter_line(exp(-x) / (exp(x) + a), x, zero, oo, a, []) is None
    # the cut of an exponential is where it changes from a decaying one
    # to a growing one
    line = parameter_line(exp(-a * x) / (x**2 + 1), x, zero, oo, a, [])
    assert line is not None and line.cuts == [zero]
    assert parameter_line(x**a, x, zero, one, a, []) is None
    assert singular_polynomials(exp(-a * x), x) is None
    line = parameter_line(1 / (x**2 - a * x + 1), x, zero, one, a, [])
    assert line is not None
    assert merged_condition(line, [0, 1, 2]) == (a < 2)
    assert merged_condition(line, [0, 1, 2, 3, 4]) is true
    assert merged_condition(line, [3]) == eq(a, 2)


def test_cases_of_the_inverse_quadratic() -> None:
    # #53: complete cases in a real parameter
    # Integral(1/(t**2 - a), (t, 0, 1)) had the value for a < 0 only: it
    # converges for a > 1 too (-atanh(1/sqrt(a))/sqrt(a)), and diverges
    # for 0 <= a <= 1, the pole sqrt(a) in the closed range
    value = definite_integral(1 / (t**2 - a), (t, 0, 1))
    _check(value, lambda u, c: 1 / (u**2 - c), (0, 1), _NEGATIVE + _ABOVE_ONE, _UNIT)
    found = _value_at(value, Integer(3))
    assert found is not None and abs(found + float(mpmath.atanh(1 / mpmath.sqrt(3)) / mpmath.sqrt(3))) < 1e-12


def test_cases_over_the_mapped_range() -> None:
    # #53: complete cases in a real parameter
    # over (0, 2) the boundary is a = 4: the value for a > 4 was missing
    value = definite_integral(1 / (t**2 - a), (t, 0, 2))
    _check(value, lambda u, c: 1 / (u**2 - c), (0, 2), _NEGATIVE + _points((41, 10), (5, 1), (17, 1)),
           _points((0, 1), (1, 2), (1, 1), (39, 10), (4, 1)))


def test_cases_over_the_upper_range() -> None:
    # #53: complete cases in a real parameter
    # over (1, oo) the integral converges for a < 1 (the value for
    # 0 <= a < 1 was missing) and diverges for a >= 1
    value = definite_integral(1 / (t**2 - a), (t, 1, oo))
    _check(value, lambda u, c: 1 / (u**2 - c), (1, mpmath.inf),
           _NEGATIVE + _points((0, 1), (1, 4), (1, 2), (9, 10)), _points((1, 1), (11, 10), (3, 1)))


def test_cases_of_a_logarithmic_value() -> None:
    # #53: complete cases in a real parameter
    # t/(t**2 - a) over (0, 1): log(1 - 1/a)/2 on both sides, real for a > 1
    value = definite_integral(t / (t**2 - a), (t, 0, 1))
    _check(value, lambda u, c: u / (u**2 - c), (0, 1), _NEGATIVE + _ABOVE_ONE, _UNIT)


def test_cases_of_a_double_pole() -> None:
    # #53: complete cases in a real parameter
    value = definite_integral(1 / (t**2 - a)**2, (t, 0, 1))
    _check(value, lambda u, c: 1 / (u**2 - c)**2, (0, 1), _NEGATIVE + _ABOVE_ONE, _UNIT)


def test_cases_of_a_linear_denominator() -> None:
    # #53: complete cases in a real parameter
    # 1/(a*t - 1) over (0, 1): the pole 1/a is in the range for a >= 1,
    # and the value at a = 0 is a case of its own
    value = definite_integral(1 / (a * t - 1), (t, 0, 1))
    _check(value, lambda u, c: 1 / (c * u - 1), (0, 1), _NEGATIVE + _points((0, 1), (1, 4), (1, 2), (9, 10)),
           _points((1, 1), (11, 10), (3, 1), (17, 1)))


def test_cases_of_the_other_sign() -> None:
    # #53: complete cases in a real parameter
    # 1/(t**2 + a) over (0, 1): the value for a < -1 was missing
    value = definite_integral(1 / (t**2 + a), (t, 0, 1))
    _check(value, lambda u, c: 1 / (u**2 + c), (0, 1),
           _points((-20, 1), (-3, 1), (-11, 10), (1, 4), (1, 1), (3, 1), (17, 1)),
           _points((-1, 1), (-9, 10), (-1, 2), (-1, 4), (0, 1)))


def test_cases_of_a_cubic_and_a_quartic() -> None:
    # #53: complete cases in a real parameter
    # 1/(t**3 - a) and 1/(t**4 - a) over (0, 1) were unevaluated for a > 1
    # (and for a positive a at all, within the time limit or not)
    line = _parameter_cases(1 / (t**3 - a), t, Integer(0), Integer(1), None)
    assert line is not None
    found = line.complete(lambda: None)
    assert found is not None
    cubic = found.as_piecewise(Integral(1 / (t**3 - a), t, Integer(0), Integer(1)))
    _check(cubic, lambda u, c: 1 / (u**3 - c), (0, 1), _NEGATIVE + _ABOVE_ONE, _UNIT)
    line = _parameter_cases(1 / (t**4 - a), t, Integer(0), Integer(1), None)
    assert line is not None
    found = line.complete(lambda: None)
    assert found is not None
    quartic = found.as_piecewise(Integral(1 / (t**4 - a), t, Integer(0), Integer(1)))
    _check(quartic, lambda u, c: 1 / (u**4 - c), (0, 1), _NEGATIVE + _ABOVE_ONE, _UNIT)


def test_cases_of_an_integrable_singularity() -> None:
    # #53: complete cases in a real parameter
    # 1/sqrt(t**2 - a) over (0, 1) converges for every a but 0, the
    # singularity sqrt(a) inside the range for 0 < a < 1 being integrable
    # (a complex value: the principal root of a negative number)
    f = 1 / sqrt(t**2 - a)
    line = _parameter_cases(f, t, Integer(0), Integer(1), None)
    assert line is not None
    found = line.complete(lambda: None)
    assert found is not None
    value = found.as_piecewise(Integral(f, t, Integer(0), Integer(1)))
    _check(value, lambda u, c: 1 / mpmath.sqrt(u**2 - c), (0, 1),
           _NEGATIVE + _points((1, 4), (1, 2), (9, 10), (1, 1)) + _ABOVE_ONE, _points((0, 1)),
           lambda c: mpmath.sqrt(abs(c)))


def test_cases_of_a_logarithm() -> None:
    # #53: complete cases in a real parameter
    # log(t**2 - a) over (0, 1) converges for every a (log(t**2 - a) is
    # log(a - t**2) + I*pi below sqrt(a)): the values for a > 0 were missing
    f = log(t**2 - a)
    line = _parameter_cases(f, t, Integer(0), Integer(1), None)
    assert line is not None
    found = line.complete(lambda: None)
    assert found is not None
    value = found.as_piecewise(Integral(f, t, Integer(0), Integer(1)))
    _check(value, lambda u, c: mpmath.log(u**2 - c), (0, 1),
           _NEGATIVE + _points((0, 1), (1, 4), (1, 2), (9, 10)) + _ABOVE_ONE, [], lambda c: mpmath.sqrt(abs(c)))


def test_cases_under_assumptions() -> None:
    # #53: complete cases in a real parameter
    # the cells are those which the assumptions admit: under a > 1/2 the
    # value for a > 1 alone, with no condition under a > 1 (a single cell
    # is left to the methods on the whole line)
    line = _parameter_cases(1 / (t**2 - a), t, Integer(0), Integer(1), a > Rational(1, 2))
    assert line is not None and len(line.admissible) == 3
    found = line.complete(lambda: None)
    assert found is not None and found.condition == (a > 1)
    line = _parameter_cases(1 / (t**2 - a), t, Integer(0), Integer(1), a > 1)
    assert line is not None and len(line.admissible) == 1
    positive = Symbol('a', positive=True)
    line = _parameter_cases(1 / (t**2 - positive), t, Integer(0), Integer(1), None)
    assert line is not None and len(line.admissible) == 3
    # no line for two parameters, a parameter not known real, a parameter in a bound
    b, c = Symbol('b', real=True), Symbol('c')
    assert _parameter_cases(1 / (t**2 - a - b), t, Integer(0), Integer(1), None) is None
    assert _parameter_cases(1 / (t**2 - c), t, Integer(0), Integer(1), None) is None
    assert _parameter_cases(1 / (t**2 + 1), t, Integer(0), a, None) is None


def test_exact_pole_guard() -> None:
    # #53: complete cases in a real parameter
    # the guard of Integral(1/(x**2 - a*x + 1), (x, 0, 1)) was (re(a/2 -
    # sqrt(a**2 - 4)/2) > 1) | (re(...) < 0) | Ne(im(...), 0) for each of
    # the two poles, on the evidence of one sample: it is a < 2, each cell
    # of the line of the parameter decided at its sample
    f = 1 / (x**2 - a * x + 1)
    integrator = _Integrator(None)
    key = (f, Integer(0), Integer(1))
    integrator._singular_points[key] = [a / 2 - sqrt(a**2 - 4) / 2, a / 2 + sqrt(a**2 - 4) / 2]
    integrator._singular_cache[key] = None
    assert _pole_guard(integrator, f, x, Integer(0), Integer(1), None) == (a < 2)
    line = _parameter_cases(f, x, Integer(0), Integer(1), None)
    assert line is not None
    line.classify()
    assert [state.divergent for state in line.states] == [False, False, False, True, True]


def test_zeros_of_a_parametric_polynomial() -> None:
    # #53: complete cases in a real parameter
    # the zeros of x**2 - a*x + 1 took the solver 5 s under the bounds of
    # the range (a ConditionSet) and 3 s without them
    found = _parametric_polynomial_zeros(x**2 - a * x + 1, x)
    assert found is not None and len(found) == 2
    for root in found:
        assert (root**2 - a * root + 1).subs(a, 3).expand() == 0
    assert _parametric_polynomial_zeros(x**2 - 2, x) is None
    assert _parametric_polynomial_zeros(exp(x) - a, x) is None


def test_quadrature_at_an_integrable_singularity() -> None:
    # #53: complete cases in a real parameter
    # the node sqrt(2)/2 of 1/sqrt(x**2 - 1/2) is not a binary number, the
    # Gauss-Legendre rule does not resolve the singularity, and the
    # quadrature gave nothing to check the case 0 < a < 1 with
    f = 1 / sqrt(x**2 - Rational(1, 2))
    node = sqrt(2) / 2
    found = _quadrature(f, x, Integer(0), Integer(1), [node], True)
    assert found is not None
    expected = complex(mpmath.asinh(1), -mpmath.pi / 2)
    assert abs(found - expected) < 1e-8
    # a half-line is cut at the points inside it too
    g = 1 / ((x + 1) * sqrt(x**2 - 2))
    found = _quadrature(g, x, Integer(1), oo, [sqrt(2)], True)
    assert found is not None
    with mpmath.workdps(25):
        reference = complex(mpmath.quad(lambda u: 1 / ((u + 1) * mpmath.sqrt(u**2 - 2)),
                                        [1, mpmath.sqrt(2), 3, 10, 100, mpmath.inf]))
    assert abs(found - reference) < 1e-7


def test_unconditional_continued_value_is_checked() -> None:
    # #53: complete cases in a real parameter
    # a plain value of a continuation method was not checked: the wrong
    # branch without a condition passed
    f = 1 / (x**2 + a**2 + 1)
    right = atan(1 / sqrt(a**2 + 1)) / sqrt(a**2 + 1)
    wrong = (atan(1 / sqrt(a**2 + 1)) - pi) / sqrt(a**2 + 1)
    zero, one = Integer(0), Integer(1)
    assert _refuted(ConditionalValue(wrong), f, x, zero, one, None, True)
    assert not _refuted(ConditionalValue(right), f, x, zero, one, None, True)
    # (the values of the other methods are proofs)
    assert not _refuted(ConditionalValue(wrong), f, x, zero, one, None)


def test_value_branches_verified_in_their_regions() -> None:
    # #53: complete cases in a real parameter
    # verify_numerically gave None when the samples under the assumptions
    # fell in the unevaluated branch, although every branch which gives a
    # value agrees in its own region
    f = 1 / (x**2 - a)
    zero, one = Integer(0), Integer(1)
    unevaluated = Integral(f, x, zero, one)
    right = Piecewise((atan(1 / sqrt(-a)) / sqrt(-a), a < 0), (unevaluated, true))
    assert verify_numerically(right, f, x, zero, one) is True
    both = Piecewise((atan(1 / sqrt(-a)) / sqrt(-a), a < 0),
                     ((log(a - sqrt(a)) - log(a + sqrt(a))) / (2 * sqrt(a)), a > 1), (unevaluated, true))
    assert verify_numerically(both, f, x, zero, one) is True
    wrong = Piecewise((atan(1 / sqrt(-a)) / sqrt(-a), a < 0),
                      ((log(a - sqrt(a)) + log(a + sqrt(a))) / (2 * sqrt(a)), a > 1), (unevaluated, true))
    assert verify_numerically(wrong, f, x, zero, one) is False
    # a branch which gives a value and could not be confirmed leaves the
    # answer open
    thin = and_(a > 5, or_(a < 6, a > 7))
    assert verify_numerically(Piecewise((unevaluated, thin), (unevaluated, true)), f, x, zero, one) is None


def test_cases_substituted_at_a_pole_of_a_branch() -> None:
    # .subs(a, 0) on the cases of the integral of 1/(t**3 - a) raised
    # RecursionError: the branch a < 0 has zoo*atan(zoo)*sqrt(3) at a = 0,
    # a product of zoo and accumulation bounds which the core opened
    # without end; the integral diverges there and stays unevaluated
    result = definite_integral(1/(t**3 - a), (t, 0, 1))
    assert isinstance(result, Piecewise)
    assert result.subs(a, 0) == Integral(t**(-3), t, Integer(0), Integer(1))
    # every branch, whatever the order in which subs meets the conditions,
    # and the branch a < 0 with its terms apart (the form which recursed:
    # the one above, on a common denominator, did not)
    for pair in result.args:
        assert isinstance(pair.expr.subs(a, 0), Expr)
    c = (-a)**Rational(1, 3)
    arctangent = sqrt(3)*atan(sqrt(3)*(1 - 2/c)/3)/(3*c**2)
    apart = log(c + 1)/(3*c**2) - log(c**2 - c + 1)/(6*c**2) - arctangent + sqrt(3)*pi/(18*c**2)
    at_point = mpmath.mpf(-3)
    value = numeric_value(apart.subs(a, -3), 80)
    assert value is not None and abs(value - mpmath.quad(lambda u: 1/(u**3 - at_point), [0, 1])) < 1e-12
    unevaluated = Integral(1/(t**3 - a), t, Integer(0), Integer(1))
    assert not arctangent.subs(a, 0).has(a)
    assert Piecewise((apart, a < 0), (unevaluated, true)).subs(a, 0) == unevaluated.subs(a, 0)
    assert not apart.subs(a, 0).is_finite
    want = mpmath.quad(lambda u: 1/(u**3 + 1), [0, 1])
    found = numeric_value(result.subs(a, -1), 80)
    assert found is not None and abs(found - want) < mpmath.mpf(10)**(-12)


def test_cases_do_not_depend_on_the_load_of_the_machine() -> None:
    # the case a > 1 of the integral of 1/(t**2 - a) over (0, 1) came out
    # as (log(sqrt(a) - 1) - log(sqrt(a) + 1))/(2*sqrt(a)) on a free
    # machine and as (-log(sqrt(a) + 1) + log(Abs(sqrt(a) - 1)))/(2*sqrt(a))
    # (or with the value of a < 0, or of the methods on the whole line) on
    # a loaded one: the steps which decide the form (the candidates of a
    # cell, the simplifications of the last step) ran out of their time
    # limits, which were those of the wall clock. With forty processes
    # for each processor and the limits divided by forty the time is that
    # of a free machine, and the answer must be too
    from sympy_extras._testing import simulated_load
    from sympy_extras.core.cache import clear_cache
    from sympy_extras.functions import Abs
    from sympy_extras.settings import configure, settings
    f = 1/(t**2 - a)
    clear_cache()
    # (the limits a fortieth of the unscaled ones, whatever the scale of
    # the session: without the fix the form with Abs on the machine where
    # this was written)
    load = 40*settings.time_scale
    with simulated_load(load), configure(time_scale=settings.time_scale/load):
        loaded = definite_integral(f, (t, 0, 1))
    clear_cache()
    free = definite_integral(f, (t, 0, 1))
    assert loaded == free
    assert isinstance(free, Piecewise) and not free.has(Abs)
    conditions = [pair.cond for pair in free.args]
    assert conditions == [a < 0, a > 1, true]
    assert verify_numerically(free, f, t, Integer(0), Integer(1)) is True


def test_a_check_cut_short_is_taken_up_again() -> None:
    # the bug: a cell whose check ran out of the time of the cells was
    # left without its value, with the candidate found and confirmed at
    # the samples before (the case a > 1 of sqrt(t**3 - a)/(t + 2)**3
    # over (1, oo) on a loaded machine, at its third sample), and the
    # cell then took the value of another cell or of the methods on the
    # whole line, or none: the cases changed with the load. Here the
    # time cuts the check of every candidate of the cell a > 1 at its
    # third sample, once: the check goes on from that sample when the
    # cells have had their turn, the samples before it are not computed
    # again, and the value is that of a free machine
    from sympy_extras._timeout import TimeLimitExceeded
    from sympy_extras.core.cache import clear_cache
    from sympy_extras.integrals import definite
    f = 1/(t**2 - a)
    clear_cache()
    free = definite_integral(f, (t, 0, 1))
    genuine = definite._agrees
    calls: list[tuple[int, Expr]] = []

    def cut_once(value: Expr, expected: complex, values: dict[Symbol, Expr]) -> Optional[bool]:
        v = values.get(a)
        if isinstance(v, Rational) and v > 1:
            calls.append((id(value), v))
            if v == 12 and calls.count((id(value), v)) == 1:
                raise TimeLimitExceeded()
        return genuine(value, expected, values)

    clear_cache()
    definite._agrees = cut_once
    try:
        cut = definite_integral(f, (t, 0, 1))
    finally:
        definite._agrees = genuine
    assert any(v == 12 for _, v in calls), calls
    assert all(calls.count(call) == 1 for call in calls if call[1] != 12), calls
    assert cut == free
    assert isinstance(free, Piecewise) and [pair.cond for pair in free.args] == [a < 0, a > 1, true]


def test_a_cell_left_without_its_value_is_a_named_case() -> None:
    # the bug: a cell whose computation ran out of its time was left
    # out without a trace: the same integral had more or fewer cases as
    # the machine was loaded, and the last case (the unevaluated integral
    # without a condition) did not tell a cell which was not finished
    # from one where the integral diverges (0 <= a <= 1 here). With no
    # time at all for the checks of the cell a > 1 the cell is a case
    # with the unevaluated integral, and the case a < 0 keeps its value
    from sympy_extras._timeout import TimeLimitExceeded
    from sympy_extras.core.cache import clear_cache
    from sympy_extras.integrals import definite
    f = 1/(t**2 - a)
    genuine = definite._agrees

    def never(value: Expr, expected: complex, values: dict[Symbol, Expr]) -> Optional[bool]:
        v = values.get(a)
        if isinstance(v, Rational) and v > 1:
            raise TimeLimitExceeded()
        return genuine(value, expected, values)

    clear_cache()
    definite._agrees = never
    try:
        cut = definite_integral(f, (t, 0, 1))
    finally:
        definite._agrees = genuine
    clear_cache()
    assert isinstance(cut, Piecewise)
    unevaluated = Integral(f, t, Integer(0), Integer(1))
    pairs = [(pair.expr, pair.cond) for pair in cut.args]
    assert [condition for _, condition in pairs] == [a < 0, a > 1, true], pairs
    assert pairs[1][0] == unevaluated and pairs[2][0] == unevaluated
    assert verify_numerically(pairs[0][0], f, t, Integer(0), Integer(1), a < 0) is True
    # (no case for the cells where the integral diverges, nor for a cell with its value)
    free = definite_integral(f, (t, 0, 1))
    assert isinstance(free, Piecewise) and [pair.cond for pair in free.args] == [a < 0, a > 1, true]
    assert not any(isinstance(pair.expr, Integral) for pair in free.args[:-1])


def test_the_cases_on_a_slow_machine_are_those_of_a_fast_one() -> None:
    # the bugs: sqrt(t**3 - a)/(t + 2)**3 over (1, oo) lost its case
    # a > 1 on a machine half as fast (the third sample of its check ran
    # out of the time of the cells), and the cases a < -8, 0 < a < 1 and
    # a > 1 on one three times slower, the others being returned as if
    # they were all. With the time limits a third of those of the
    # machine this was written on (whatever the scale of the session)
    # every cell and every cut of the line is a case, with its value or
    # with the unevaluated integral, and every value given is right (the
    # last cell is the last case, True, when every cell has its value)
    from sympy_extras.core import Ne
    from sympy_extras.core import sqrt as sqrt_
    from sympy_extras.core.cache import clear_cache
    from sympy_extras.settings import configure
    f = sqrt_(t**3 - a)/(t + 2)**3
    clear_cache()
    with configure(time_scale=0.35):
        slow = definite_integral(f, (t, 1, oo))
    clear_cache()
    if isinstance(slow, Integral):
        # (a machine on which no cell has its time: nothing is claimed)
        return
    assert isinstance(slow, Piecewise)
    assert slow.args[-1].cond is true
    covered = not isinstance(slow.args[-1].expr, Integral)
    pairs = [(pair.expr, pair.cond) for pair in slow.args]
    if covered:
        pairs[-1] = (pairs[-1][0], a > 1)
    conditions = [cond for _, cond in pairs]
    cells = [a < -8, eq(a, -8), and_(a > -8, a < 0), eq(a, 0), and_(a > 0, a < 1), eq(a, 1), a > 1]
    # (the isolated points at which the values of the cells -8 < a < 0, 0
    # < a < 1 and a > 1 do not hold are cases when, and only when, their
    # cells have their values)
    low, high = 10 - 6*sqrt_(3), 10 + 6*sqrt_(3)
    left, right = Rational(-5, 4) - 3*sqrt_(3)/4, Rational(-5, 4) + 3*sqrt_(3)/4
    isolated = {eq(a, low), eq(a, high), eq(a, left), eq(a, right)}
    last: set[Boolean] = set() if covered else {true}
    assert set(cells) | last <= set(conditions) <= set(cells) | last | isolated, conditions
    assert len(set(conditions)) == len(conditions)
    assert not slow.atoms(Ne)
    by_condition = {cond: value for value, cond in pairs}
    for point, cell in ((low, cells[2]), (left, cells[2]), (right, cells[4]), (high, cells[6])):
        assert (eq(a, point) in by_condition) is (not isinstance(by_condition[cell], Integral)), conditions
    samples = {cells[0]: Integer(-27), cells[1]: Integer(-8), cells[2]: Integer(-4), cells[3]: Integer(0),
               cells[4]: Rational(1, 2), cells[5]: Integer(1), cells[6]: Integer(8),
               eq(a, low): low, eq(a, high): high, eq(a, left): left, eq(a, right): right}
    valued = 0
    for value, condition in pairs if covered else pairs[:-1]:
        if isinstance(value, Integral):
            assert not covered and value == slow.args[-1].expr
            continue
        valued += 1
        number = samples[condition]
        with mpmath.workdps(40):
            exact = numeric_value(number, 200)
            assert exact is not None
            c = mpmath.mpf(exact.real)
            # (in w = 1/sqrt(u), where the integrand is analytic at the
            # infinite end w = 0; a node at the root of the cubic in the range)
            nodes = [mpmath.mpf(0)] + ([1/mpmath.sqrt(mpmath.cbrt(c))] if c > 1 else []) + [mpmath.mpf(1)]
            expected = mpmath.quad(lambda w: 2*mpmath.sqrt(mpmath.mpc(w**-6 - c))/(w**-2 + 2)**3/w**3, nodes)
            found = numeric_value(value.subs(a, number), 200)
            assert found is not None and abs(found - expected) < mpmath.mpf(10)**(-30), (number, found, expected)
    assert valued >= 1


def test_an_integral_which_diverges_in_every_cell_is_not_integrated() -> None:
    # the bug: log(t**2 + a)/t**2 over (0, oo) (the wall b = 0 of
    # log(t**2 + a)/(t**2 + b)) diverges at 0 for every a but the
    # isolated a = 1, where the singularity is removable; the cells of
    # the line say so at once, and the methods on the whole line were
    # run all the same, for an eighth of the time limit and a second of
    # the last method (seven seconds for this integral, seventeen to
    # twenty for sqrt(t**2 + a)/t**2 and log(t + a)/t**2 over (0, 1)),
    # for values which the guard of the cells then left out
    from sympy_extras.core.cache import clear_cache
    f = log(t**2 + a)/t**2
    line = _parameter_cases(f, t, Integer(0), oo, None)
    assert line is not None and line.diverges_everywhere()
    other = _parameter_cases(1/(t**2 - a), t, Integer(0), Integer(1), None)
    assert other is not None and not other.diverges_everywhere()
    # (the methods on the whole line took an eighth of the time limit and
    # the last method a second more; the cells alone take a tenth of a second)
    from sympy_extras._timeout import clock
    from sympy_extras.integrals.definite import _conditional_integral
    from sympy_extras.settings import settings
    clear_cache()
    started = clock()
    assert _conditional_integral(f, t, Integer(0), oo, None, False, False, False) is None
    spent = (clock() - started)/settings.time_scale
    assert settings.timeout is None or spent < settings.timeout/20, spent
    value = definite_integral(f, (t, 0, oo))
    assert value == Piecewise((pi, eq(a, 1)), (Integral(f, t, Integer(0), oo), true))
    for g, upper in ((sqrt(t**2 + a)/t**2, Integer(1)), (1/(t*(t + a)), Integer(1))):
        assert definite_integral(g, (t, 0, upper)) == Integral(g, t, Integer(0), upper)


def test_the_exact_number_of_a_negative_float_keeps_its_sign() -> None:
    # the bug: _fraction read the mantissa of an mpmath number, which has
    # no sign: the exact number of -2 was 2. An inner integrand of a
    # numerical check was evaluated at -x for a negative x, and the sign
    # of the integrand at a cut was read at the mirror image of the
    # middle of a piece of a negative range
    from fractions import Fraction

    from sympy_extras.core import I
    from sympy_extras.integrals.definite import _fraction, _number_of
    assert _fraction(mpmath.mpf(-2)) == Fraction(-2)
    assert _fraction(mpmath.mpf('-0.75')) == Fraction(-3, 4)
    assert _fraction(mpmath.mpf('0.75')) == Fraction(3, 4) and _fraction(mpmath.mpf(0)) == 0
    assert _number_of(mpmath.mpc('-0.75', '-0.5')) == Rational(-3, 4) - I/2


def test_rational_functions_by_their_partial_fractions() -> None:
    # the bugs: (t + 1)/((t**2 + 1)*(t + a + 1)) over (0, 3) had no value
    # after 23 s: the logarithmic part took its arithmetic on expressions,
    # each operation cancelled, and its logarithms had the roots of the
    # resultant of the whole, with poles at the roots of 5*a**3 + 12*a**2
    # + 6*a + 4. The partial fractions are integrated one by one, over
    # QQ(a)
    from sympy_extras.integrals.antiderivative import antiderivative
    from sympy_extras.functions import Log
    f = (t + 1)/((t**2 + 1)*(t + a + 1))
    F = antiderivative(f, t)
    assert F is not None
    assert {entry.args[0] for entry in F.atoms(Log)} == {t**2 + 1, t + a + 1}, F
    value = definite_integral(f, (t, 0, 3))
    _check(value, lambda u, c: (u + 1)/((u**2 + 1)*(u + c + 1)), (0, 3),
           [Integer(-40), Integer(-5), Rational(-41, 10), Rational(-9, 10), Rational(-1, 2), Integer(0), Rational(1, 10),
            Integer(1), Integer(30)], [Integer(-4), Integer(-2), Integer(-1)])


def test_exponentials_have_the_cells_of_their_parameter() -> None:
    # the bugs: exp(-a*t)/sqrt(t) over (0, 3) had the value for a > 0 and a
    # = 0 alone, sqrt(t + a)*exp(-a**2*t) over (0, 3), and exp(-a**2*t)/sqrt(t)
    # over (1, 2) none: an integrand with an exponential had no line of
    # the parameter, and no antiderivative in error functions
    value = definite_integral(exp(-a*t)/sqrt(t), (t, 0, 3))
    _check(value, lambda u, c: mpmath.exp(-c*u)/mpmath.sqrt(u), (0, 3),
           [Integer(-7), Rational(-1, 5), Integer(0), Rational(1, 5), Integer(7)], [])
    value = definite_integral(exp(-a**2*t)/sqrt(t), (t, 1, 2))
    _check(value, lambda u, c: mpmath.exp(-c*c*u)/mpmath.sqrt(u), (1, 2),
           [Integer(-3), Rational(-1, 5), Integer(0), Rational(1, 5), Integer(3)], [])
    value = definite_integral(exp(a*t)/sqrt(t + a), (t, 0, oo))
    _check(value, lambda u, c: mpmath.exp(c*u)/mpmath.sqrt(mpmath.mpc(u + c)), (0, mpmath.inf),
           [Integer(-3), Rational(-1, 2)], [Integer(0), Integer(1)], lambda c: -c)


def test_radicand_negative_next_to_an_end_under_an_exponential() -> None:
    # the bugs: the value for a > 0, exp(a**3)*(1 - erf(a**(3/2))) and an
    # algebraic term, was refuted at the sample a = 11, where the error
    # function is 1 but for the 579th digit (an exact 0 at the working
    # precision); and there was no candidate for a < 0, where the branch
    # point -a lies inside the range
    value = definite_integral(sqrt(t + a)*exp(-a**2*t), (t, 0, oo))
    assert isinstance(value, Piecewise)
    assert {a < 0, a > 0} <= {pair.cond for pair in value.args}
    assert not any(isinstance(pair.expr, Integral) for pair in value.args[:-1])
    _check(value, lambda u, c: mpmath.sqrt(mpmath.mpc(u + c))*mpmath.exp(-c*c*u), (0, mpmath.inf),
           [Integer(-3), Rational(-1, 2), Rational(1, 2), Integer(3)], [], lambda c: -c)
    assert _agrees(exp(a**3)*(1 - erf(a**Rational(3, 2))), 0.0154587026, {a: Integer(11)}) is True
    assert _agrees(exp(a**3)*(1 - erf(a**Rational(3, 2))), 0.0165, {a: Integer(11)}) is False


def test_an_integral_which_converges_at_a_cut_alone() -> None:
    # the bug: a/(t**2 + a*t)**2 over (-1, 1) diverges for every a but 0,
    # where the integrand is 0, and came back without that case
    f = a/(t**2 + a*t)**2
    assert definite_integral(f, (t, -1, 1)) == Piecewise((0, eq(a, 0)), (Integral(f, t, Integer(-1), Integer(1)), true))


def test_no_case_under_a_contradiction() -> None:
    # the bug: exp(-a*t)*log(t) over (-oo, oo), which diverges for every
    # a, had a value for (a > 0) & (a < 0)
    b = Symbol('b', real=True)
    assert decide((a > 0) & (a < 0), None) is None
    assert decide((a > 0) & (b > a) & (b < 0), None) is None
    assert definite_integral(exp(-a*t)*log(t), (t, -oo, oo)) == Integral(exp(-a*t)*log(t), t, -oo, oo)
    # (and Abs(arg(1/a)) < pi was left as it is for a real a)
    assert without_reciprocals(Piecewise((a, Abs(arg(1/a)) < pi), (0, True)), None) == Piecewise((a, a > 0), (0, True))


def test_walls_without_a_value_are_named() -> None:
    # the bug: the conditions of the cases of two parameters leave out the
    # walls (Ne(a, b) here), and the ones beyond the number which is
    # computed had no case which said so
    from sympy_extras.core.cache import clear_cache
    from sympy_extras.integrals import definite
    b = Symbol('b', real=True)
    f = 1/((t + a)**2*(t + b))
    most = definite._MAX_WALLS
    clear_cache()
    definite._MAX_WALLS = 0
    try:
        value = definite_integral(f, (t, 0, 1))
    finally:
        definite._MAX_WALLS = most
        clear_cache()
    assert isinstance(value, Piecewise) and value.has(Ne)
    by_condition = {pair.cond: pair.expr for pair in value.args}
    assert by_condition.get(eq(a, b)) == Integral(f, t, Integer(0), Integer(1)), by_condition.keys()


def test_square_root_of_a_cubic_with_a_quadratic_factor() -> None:
    # the bugs: no value for a < -2 and a > 2, where the quadratic factor
    # has two real roots, nor, over (0, 1), at the points -1 and 1 at
    # which the value for -2 < a < 2 does not hold (the root 1 of the
    # radicand is the end there)
    def kernel(u: mpmath.mpf, c: mpmath.mpf) -> mpmath.mpc:
        return mpmath.sqrt(mpmath.mpc((u - 1)*(u*u + c*u + 1)))/(u + 2)**2

    value = definite_integral(sqrt((t - 1)*(t**2 + a*t + 1))/(t + 2)**2, (t, 0, 1))
    assert isinstance(value, Piecewise)
    assert not any(isinstance(pair.expr, Integral) for pair in value.args[:-1])

    def root(c: mpmath.mpf) -> mpmath.mpf:
        return (-c - mpmath.sqrt(c*c - 4))/2 if c < -2 else mpmath.mpf(0)

    _check(value, kernel, (0, 1),
           [Integer(-10), Rational(-5, 2), Rational(-21, 10), Integer(-2), Rational(-3, 2), Integer(-1), Rational(1, 2),
            Integer(1), Integer(2), Rational(9, 4), Rational(5, 2), Integer(8)], [], root)


def _complete(value: Expr) -> bool:
    """Whether the value has a number in every case but the last."""
    return isinstance(value, Piecewise) and not any(pair.expr.has(Integral) for pair in value.args[:-1])


def test_algebraic_antiderivative_at_infinity() -> None:
    # the bug: no value at all, the limits at infinity of the algebraic
    # antiderivative and those at the zero of the radicand inside the
    # range taking the time of the cells
    value = definite_integral(1/(sqrt((a + t)*(t + 1))*(t + 1)**3), (t, 1, oo))
    assert _complete(value)
    _check(value, lambda u, c: 1/(mpmath.sqrt(mpmath.mpc((u + c)*(u + 1)))*(u + 1)**3), (1, mpmath.inf),
           [Integer(-9), Integer(-2), Integer(-1), Rational(-1, 2), Integer(0), Integer(1), Integer(8)], [],
           lambda c: -c)


def test_cases_which_cover_the_line_have_no_other() -> None:
    # the bug: the cases a <= 0, a < 2, Eq(a, 2) and a > 2 were followed
    # by the unevaluated integral for the other values, of which there
    # are none
    value = definite_integral(1/(sqrt((t + 1)*(a + t))*(t + 2)), (t, 0, oo))
    assert isinstance(value, Piecewise) and not value.has(Integral)
    _check(value, lambda u, c: 1/(mpmath.sqrt(mpmath.mpc((u + c)*(u + 1)))*(u + 2)), (0, mpmath.inf),
           [Integer(-9), Integer(-1), Integer(0), Integer(1), Integer(2), Integer(8)], [], lambda c: -c)


def test_numerator_of_two_terms_over_a_square_root() -> None:
    # the bug: no value for 0 < a < 9, (t + 1)*g having no antiderivative
    # where t*g and g have theirs
    value = definite_integral((t + 1)/(sqrt(a - t**2)*(t**2 + 1)), (t, 0, 3))
    assert _complete(value)
    _check(value, lambda u, c: (u + 1)/(mpmath.sqrt(mpmath.mpc(c - u*u))*(u*u + 1)), (0, 3),
           [Integer(-5), Integer(-1), Rational(1, 5), Integer(1), Integer(2), Integer(9), Integer(20)], [Integer(0)],
           lambda c: mpmath.sqrt(c) if c > 0 else mpmath.mpf(0))


def test_singular_points_on_the_whole_line() -> None:
    # the bug: the quadrature over the whole line left out the singular
    # points it was given, and the right value for a < 0 was not confirmed
    value = definite_integral(1/sqrt(t*(t**2 + a)), (t, -oo, oo))
    assert isinstance(value, Piecewise)
    for point in (Integer(-3), Rational(-1, 5), Rational(1, 2), Integer(4)):
        found = _value_at(value, point)
        assert found is not None
        # (Beta functions: the integral over (0, oo) at a = 1, and its scale)
        size = float(mpmath.beta(0.25, 0.25))/2*float(abs(_float(point)))**-0.25
        parts = size if point.p > 0 else size*2**0.5
        assert abs(found - complex(parts, -parts)) < 1e-9*(1 + size), (point, found, parts)


def test_case_at_an_irrational_value_of_the_real_root() -> None:
    # the bug: no value at all, the case at the root r = -1 - sqrt(10)/2
    # of the radicand being confirmed by no rational sample
    value = definite_integral(t/sqrt(t**3 + t + a), (t, 0, 2))
    assert isinstance(value, Piecewise)
    _check(value, lambda u, c: u/mpmath.sqrt(mpmath.mpc(u**3 + u + c)), (0, 2),
           [Integer(-20), Integer(-10), Integer(-9), Rational(-1, 3), Integer(0), Rational(1, 3), Integer(50)], [],
           lambda c: mpmath.findroot(lambda u: u**3 + u + c, (-5, 5), solver='anderson') if -10 < c < 0
           else mpmath.mpf(0))
    at = value.subs(a, Rational(19, 2) + 13*sqrt(10)/4)
    number = numeric_value(at, 80)
    assert number is not None and abs(complex(number) - 0.40770807583616736) < 1e-10


def test_cover_of_the_line() -> None:
    # the bug: the general ask was run on every prefix of the cases, two
    # seconds each, a third of the time of sqrt(t**3 - a)/(t + 2)**3
    irrational = 10 - 6*sqrt(3)
    assert _covers_the_line([a <= 0, a < 2, eq(a, 2), a > 2], None) is True
    assert _covers_the_line([a <= 0, a < 2, a > 2], None) is False
    assert _covers_the_line([and_(a < 0, Ne(a, irrational)), a >= 0], None) is False
    assert _covers_the_line([and_(a < 0, Ne(a, irrational)), a >= 0, eq(a, irrational)], None) is True
    assert _covers_the_line([and_(a > 0, a < 1), a > 1], a > 0) is False
    assert _covers_the_line([and_(a > 0, a <= 1), a > 1], a > 0) is True
    # (a parameter which is not known real, other conditions: not decided)
    assert _covers_the_line([x <= 0, x > 0], None) is None
    assert _covers_the_line([a**2 >= 0], None) is None
    assert _covers_the_line([Abs(arg(a)) < pi], None) is None


def test_a_long_value_gives_way_to_the_short_one_of_another_cell() -> None:
    # the bug: (t + 1)/(sqrt(a - t**2)*(t**2 + 1)) over (0, 3) had one value for a > 0 with a time limit
    # of 30 seconds and a second one, ten times as long, for a > 9 with 90
    cases = _parameter_cases(1 / (t + a), t, Integer(0), Integer(1), None)
    assert cases is not None
    cases.classify()
    intervals = [state for state in cases.states if state.cell.point is None and state.divergent is False]
    assert len(intervals) == 2
    short = log((a + 1) / a)
    long = short + (a + 1) * (a + 2) * (a + 3) * (a + 4) * (a + 5) - a**5 - 15 * a**4 - 85 * a**3 - 225 * a**2 \
        - 274 * a - 120
    intervals[0].value, intervals[1].value = long, short
    cases._unify_lengths(intervals)
    assert intervals[0].value == short and intervals[1].value == short
    # (and not one which is another number there)
    intervals[0].value, intervals[1].value = long, log(a)
    cases._unify_lengths(intervals)
    assert intervals[0].value == long


def test_a_linear_denominator_has_no_complex_logarithms() -> None:
    # the bug: 1/(r*x - 1) over (0, 1) was (log((r - 1)/r) - log(-1/r))/r,
    # a difference of complex logarithms for 0 < r < 1
    x, r = Symbol('x'), Symbol('r', real=True)
    value = definite_integral(1/(r*x - 1), (x, 0, 1))
    assert isinstance(value, Piecewise)
    assert value.args[0].expr == log(1 - r)/r
    s = Symbol('s', real=True)
    value = definite_integral(1/((s + x)*(r*x - 1)), (x, 0, 1))
    assert value.has(log(1 - r)) and not value.has(log(-1/r)) and eq(r, 0) not in value.atoms(Relational)
    found = numeric_value(value.subs({r: Rational(1, 2), s: Integer(2)}), 60)
    expected = mpmath.quad(lambda t: 1/((2 + t)*(t/2 - 1)), [0, 1])
    assert found is not None and abs(found - expected) < 1e-12


def test_exponentials_with_a_pole_in_the_exponent() -> None:
    # the bug: exp(a/t) over (0, 1) came back unevaluated for every real a
    # (it diverges for a > 0, is 1 at a = 0 and -a*Ei(a) + exp(a) for a <
    # 0): the line of the parameter refused an exponential of a rational
    # function, whose principal part at the pole changes its sign at a = 0
    zero = Integer(0)
    line = parameter_line(exp(a / x), x, zero, Integer(1), a, [])
    assert line is not None and line.cuts == [zero]
    below = _points((-3, 1), (-1, 1), (-1, 4))
    above = _points((1, 4), (2, 1))
    value = definite_integral(exp(a/t), (t, 0, 1))
    assert value.subs(a, zero) == 1
    _check(value, lambda u, c: mpmath.exp(c/u), (0, 1), below, above)
    # and from the other side of the pole, where the signs change places
    value = definite_integral(exp(a/t), (t, -1, 0))
    assert value.subs(a, zero) == 1
    _check(value, lambda u, c: mpmath.exp(c/u), (-1, 0), above, below)
    # exp(-a/t**2) over (0, 2) had a value for a > 0 alone: it is 2 at a =
    # 0 and diverges for a < 0
    value = definite_integral(exp(-a/t**2), (t, 0, 2))
    assert value.subs(a, zero) == 2
    _check(value, lambda u, c: mpmath.exp(-c/u**2), (0, 2), above, below)
    # the bug: t*exp(2*a/t**3) over (0, 2) had no case at all, the
    # antiderivative of the cell a < 0 having no limit at 0 in its forms
    # (the methods under a < 0 give an incomplete gamma function at once)
    value = definite_integral(t*exp(2*a/t**3), (t, 0, 2))
    assert value.subs(a, zero) == 2
    _check(value, lambda u, c: u*mpmath.exp(2*c/u**3), (0, 2), below, above)
