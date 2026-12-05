"""Tests of the real solutions of equations with functions defined by
cases on the sign of real expressions (``Abs``, ``sign``, ``Max``,
``Min``, ``Heaviside``, ``Piecewise``) and the unknown beside them:
``Abs(x) + x = r``, ``Abs(x - 1) + Abs(x + 1) = r``, ``x*Abs(x) = r``.
With a parameter they were left unsolved (``ConditionSet(x, Eq(x +
Abs(x), r), Reals)``).

The oracle is independent of the solver: each function is written again
as a Python function of a float, and at each value of the parameter its
level set is found by a scan of the real line (the changes of sign, the
isolated zeros and the intervals where the function is the value). The
solution set at that value (by substitution, which evaluates the
conditions of each case) must be the same set: every element at a
scanned root, every scanned root at an element or in an interval, every
interval of the set an interval of zeros of the scan. The values of the
parameter are on both sides of each condition and at the ends."""
from __future__ import annotations

import math
from typing import Callable, Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.functions import Abs, Heaviside, Piecewise, exp, max_, min_, sign, sin
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import EmptySet, EmptySetClass, FiniteSet, Interval, Set, Union, finite_set
from sympy_extras.solvers.solvers import sign_statement
from sympy_extras.solvers.solveset import solveset

x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)

#: the scan: the points k/64 of [-12, 12]
_STEP = 1.0/64
_POINTS = [k*_STEP for k in range(-768, 769)]


def _sgn(t: float) -> float:
    return 0.0 if t == 0 else math.copysign(1.0, t)


def _step(t: float) -> float:
    return 0.5 if t == 0 else (1.0 if t > 0 else 0.0)


class _Level:
    """The level set of a function on [-12, 12] by a scan: the isolated
    roots and the intervals where the function is the value."""

    def __init__(self, function: Callable[[float], float], value: float) -> None:
        self.roots: list[float] = []
        self.intervals: list[tuple[float, float]] = []
        residuals = [function(point) - value for point in _POINTS]
        zero = [abs(residual) < 1e-12 for residual in residuals]
        index = 0
        while index < len(_POINTS):
            if zero[index]:
                last = index
                while last + 1 < len(_POINTS) and zero[last + 1]:
                    last += 1
                if last > index:
                    self.intervals.append((_POINTS[index], _POINTS[last]))
                else:
                    self.roots.append(_POINTS[index])
                index = last + 1
                continue
            if index + 1 < len(_POINTS) and not zero[index + 1] and residuals[index]*residuals[index + 1] < 0:
                low, high = _POINTS[index], _POINTS[index + 1]
                for _ in range(60):
                    middle = (low + high)/2
                    if (function(middle) - value)*(function(low) - value) <= 0:
                        high = middle
                    else:
                        low = middle
                # (a jump of the function is a change of sign which is no root, even where the function
                # tends to the value on one side)
                root = (low + high)/2
                if abs(function(root) - value) < 1e-9 and abs(function(root + 1e-6) - function(root - 1e-6)) < 1e-3:
                    self.roots.append(root)
            index += 1


def _real(e: Expr) -> float:
    number = reliable_complex(e, 20)
    assert number is not None and abs(number.imag) < 1e-12, e
    return number.real


def _pieces(solutions: Set) -> tuple[list[float], list[tuple[float, float]]]:
    """The elements and the intervals of a solution set without
    parameters."""
    if isinstance(solutions, EmptySetClass):
        return [], []
    if isinstance(solutions, FiniteSet):
        return [_real(as_expr(e)) for e in solutions.args], []
    if isinstance(solutions, Interval):
        low = -math.inf if solutions.start.is_infinite else _real(solutions.start)
        high = math.inf if solutions.end.is_infinite else _real(solutions.end)
        return [], [(low, high)]
    assert isinstance(solutions, Union), solutions
    elements: list[float] = []
    intervals: list[tuple[float, float]] = []
    for member in solutions.args:
        assert isinstance(member, Set)
        found = _pieces(member)
        elements.extend(found[0])
        intervals.extend(found[1])
    return elements, intervals


def _agrees(solutions: Set, function: Callable[[float], float], value: float) -> Optional[str]:
    """``None`` when the solution set is the level set of the function
    on [-12, 12], a description of the difference otherwise."""
    level = _Level(function, value)
    elements, intervals = _pieces(solutions)
    for element in elements:
        if abs(function(element) - value) > 1e-9:
            return "%s is no root" % element
    for low, high in intervals:
        for fraction in (0.01, 0.5, 0.99):
            point = max(low, -11.0) + fraction*(min(high, 11.0) - max(low, -11.0))
            if abs(function(point) - value) > 1e-9:
                return "%s of an interval is no root" % point
    for root in level.roots:
        if not any(abs(root - element) < 1e-6 for element in elements) \
                and not any(low - 1e-9 <= root <= high + 1e-9 for low, high in intervals):
            return "the root %s is missing" % root
    for low, high in level.intervals:
        middle = (low + high)/2
        if not any(a_ <= middle <= b_ for a_, b_ in intervals):
            return "the interval (%s, %s) is missing" % (low, high)
    inside = [element for element in elements if -12 < element < 12]
    for element in inside:
        if not any(abs(root - element) < 1e-6 for root in level.roots) \
                and not any(low - _STEP <= element <= high + _STEP for low, high in level.intervals):
            return "%s is not found by the scan" % element
    if len(set(round(element, 6) for element in inside)) != len(inside):
        return "an element is repeated"
    return None


#: the values of the parameter: on both sides of the conditions of the cases, and at their ends
_VALUES: list[Expr] = [Integer(v) for v in (-5, -2, -1, 0, 1, 2, 3, 5)] + [
    Rational(-7, 3), Rational(-5, 4), Rational(-1, 2), Rational(-1, 4), Rational(1, 4), Rational(1, 2),
    Rational(5, 4), Rational(7, 3), Rational(31, 10)]

_CASES: list[tuple[Expr, Callable[[float], float]]] = [
    (Abs(x) + x, lambda t: abs(t) + t),
    (Abs(x) - x, lambda t: abs(t) - t),
    (Abs(x - 1) + Abs(x + 1), lambda t: abs(t - 1) + abs(t + 1)),
    (Abs(x - 1) - Abs(x + 1), lambda t: abs(t - 1) - abs(t + 1)),
    (x*Abs(x), lambda t: t*abs(t)),
    (x*Abs(x - 1), lambda t: t*abs(t - 1)),
    (Abs(x**2 - 1) + x, lambda t: abs(t*t - 1) + t),
    (Abs(Abs(x) - 1) + x, lambda t: abs(abs(t) - 1) + t),
    (2*Abs(x - 1) - 3*Abs(x + 2) + x, lambda t: 2*abs(t - 1) - 3*abs(t + 2) + t),
    (sign(x)*x**2 + x, lambda t: _sgn(t)*t*t + t),
    (sign(x - 1) + x/2, lambda t: _sgn(t - 1) + t/2),
    (max_(x, 1) + x, lambda t: max(t, 1.0) + t),
    (min_(x, 2*x), lambda t: min(t, 2*t)),
    (max_(x, -x, 1), lambda t: max(t, -t, 1.0)),
    (min_(x**2, x + 2), lambda t: min(t*t, t + 2)),
    (Heaviside(x) + x, lambda t: _step(t) + t),
    (x*Heaviside(x - 1), lambda t: t*_step(t - 1)),
    (Piecewise((x**2, x < 0), (2*x, True)), lambda t: t*t if t < 0 else 2*t),
    (Piecewise((-x, x < -1), (Integer(1), x <= 1), (x**2, True)), lambda t: -t if t < -1 else (1.0 if t <= 1 else t*t)),
    (Abs(exp(x) - 2) + exp(x), lambda t: abs(math.exp(t) - 2) + math.exp(t)),
]


def test_equations_with_functions_defined_by_cases() -> None:
    for f, function in _CASES:
        # solveset(Eq(Abs(x) + x, r), x, Reals) was ConditionSet(x, Eq(x + Abs(x), r), Reals)
        found = solveset(Eq(f, r), x, Reals)
        assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), (f, found)
        for value in _VALUES:
            at_value = found.subs(r, value)
            assert isinstance(at_value, Set)
            difference = _agrees(at_value, function, _real(value))
            assert difference is None, (f, value, found, at_value, difference)


def test_a_parameter_beside_the_function() -> None:
    cases: list[tuple[Expr, Callable[[float, float], float]]] = [
        (2*Abs(x) + r*x - 1, lambda t, p: 2*abs(t) + p*t - 1),
        (Abs(x - r) + x - 1, lambda t, p: abs(t - p) + t - 1),
        (Abs(x - r) + Abs(x + r) - 3, lambda t, p: abs(t - p) + abs(t + p) - 3),
        (r*Abs(x) - x**2 + 1, lambda t, p: p*abs(t) - t*t + 1),
    ]
    for f, function in cases:
        found = solveset(Eq(f, 0), x, Reals)
        assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), (f, found)
        for value in _VALUES:
            number = _real(value)
            at_value = found.subs(r, value)
            assert isinstance(at_value, Set)
            difference = _agrees(at_value, lambda t: function(t, number), 0.0)
            assert difference is None, (f, value, found, at_value, difference)


def test_the_forms_of_the_cases() -> None:
    from sympy_extras.sets.conditionset import condition_set
    from sympy_extras.sets.sets import interval, union
    from sympy_extras.core import oo, sqrt, eq
    assert solveset(Eq(Abs(x) + x, r), x, Reals) == union(
        condition_set(x, eq(r, 0), interval(-oo, 0, True, True)), condition_set(x, r >= 0, finite_set(r/2)))
    assert solveset(Eq(x*Abs(x), r), x, Reals) == union(
        condition_set(x, r >= 0, finite_set(sqrt(r))), condition_set(x, r < 0, finite_set(-sqrt(-r))))
    assert solveset(Eq(Abs(x - 1) + Abs(x + 1), r), x, Reals) == union(
        condition_set(x, eq(r, 2), interval(-1, 1, False, True)), condition_set(x, r >= 2, finite_set(r/2)),
        condition_set(x, r > 2, finite_set(-r/2)))
    # without a parameter, as before
    assert solveset(Eq(Abs(x) + x, 2), x, Reals) == finite_set(Integer(1))
    assert solveset(Eq(Abs(x - 1) + Abs(x + 1), 4), x, Reals) == finite_set(Integer(-2), Integer(2))
    assert solveset(Eq(Abs(x) + sign(x), 2), x, Reals) == finite_set(Integer(-3), Integer(1))
    # through solve, with the assumptions on the parameter
    assert solve(Eq(Abs(x) + x, r), x, domain=Reals) == solveset(Eq(Abs(x) + x, r), x, Reals)
    assert solve(Eq(Abs(x) + x, a), x, a > 0, domain=Reals) == finite_set(a/2)
    assert solve(Eq(x*Abs(x), a), x, a < 0, domain=Reals) == finite_set(-sqrt(-a))


def test_a_parameter_which_is_not_known_to_be_real() -> None:
    # the left side is a real number: a parameter which is not real is no value of it, and no value of the
    # parameter is an error of the core in the conditions
    found = solveset(Eq(Abs(x) + x, a), x, Reals)
    assert found.subs(a, Integer(4)) == finite_set(Integer(2)) and found.subs(a, Integer(-4)) == EmptySet
    assert found.subs(a, I) == EmptySet and found.subs(a, 1 + I) == EmptySet
    at_zero = found.subs(a, Integer(0))
    assert isinstance(at_zero, Set) and _agrees(at_zero, lambda t: abs(t) + t, 0.0) is None
    found = solveset(Eq(x*Abs(x), a), x, Reals)
    assert [found.subs(a, value) for value in (Integer(4), Integer(-4), I)] \
        == [finite_set(Integer(2)), finite_set(Integer(-2)), EmptySet]


def test_what_is_not_solved_by_cases() -> None:
    # an argument which is not real at a real x, a case which is not solved, roots which are cases
    # themselves: the equation as it is
    for f in (Abs(x + a) + x, Abs(x) + sin(x), x**3*Abs(x) + x):
        found = solveset(Eq(f, r), x, Reals)
        assert isinstance(found, ConditionSet) and found.condition.has(x), (f, found)


def test_sign_of_a_square_root_beside_a_number() -> None:
    from sympy_extras.core import sqrt
    # c*sqrt(w) + d op 0 as a statement on w (it was (w >= 0) & (re(c*sqrt(w) + d) op 0))
    cases: list[tuple[Expr, str, Callable[[float], bool]]] = [
        (sqrt(r) - 2, '>', lambda t: t > 4), (sqrt(r) - 2, '>=', lambda t: t >= 4),
        (sqrt(r) - 2, '<', lambda t: 0 <= t < 4), (sqrt(r) - 2, '<=', lambda t: 0 <= t <= 4),
        (2 - sqrt(r), '>', lambda t: 0 <= t < 4), (2 - 3*sqrt(r), '<=', lambda t: 9*t >= 4),
        (sqrt(r) + 2, '>', lambda t: t >= 0), (sqrt(r) + 2, '<', lambda t: False),
        (-sqrt(r) - 2, '<', lambda t: t >= 0), (sqrt(4*r + 1)/2 - Rational(1, 2), '>=', lambda t: t >= 0),
        (sqrt(4*r + 1)/2 - Rational(1, 2), '<', lambda t: -0.25 <= t < 0),
    ]
    values: list[Expr] = [Integer(v) for v in (-3, -1, 0, 1, 4, 5, 16)] + [
        Rational(-1, 4), Rational(-1, 8), Rational(4, 9), Rational(1, 3), Rational(9, 2)]
    for e, op, expected in cases:
        statement = sign_statement(e, op)
        assert not statement.has(sqrt(r)), (e, op, statement)
        for value in values:
            truth = statement.subs(r, value)
            assert isinstance(truth, (BooleanTrue, BooleanFalse)), (e, op, value, truth)
            assert isinstance(truth, BooleanTrue) == expected(_real(value)), (e, op, value, statement)
