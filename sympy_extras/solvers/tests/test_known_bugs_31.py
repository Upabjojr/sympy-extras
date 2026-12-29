"""Regression tests of the known bugs, batch 31: the equation solvers
inside ``with evaluate(False):`` (sympy/sympy#32043 GP17), and the cases of
the parameters of a recurrence when their time runs out."""
from __future__ import annotations

from typing import Callable, TypeVar

from fractions import Fraction

from sympy_extras.core import Eq, Expr, Function, Integer, Rational, S, Symbol, evaluate
from sympy_extras.concrete.zeilberger import creative_telescoping_sum
from sympy_extras.functions import exp, factorial
from sympy_extras.polys.polytools import cancel
from sympy_extras.sets import Complexes, Reals
from sympy_extras.settings import configure
from sympy_extras.solvers.dsolve import dsolve
from sympy_extras.solvers.recurr import _value, rsolve_linear
from sympy_extras.solvers.rsolve import rsolve
from sympy_extras.solvers.solveset import solveset

x = Symbol('x')
n = Symbol('n', integer=True)

T = TypeVar('T')


def _same_inside(compute: Callable[[], T]) -> None:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)


def test_solvers_inside_the_block() -> None:
    y = Function('y')
    shifted = [y(n + i) for i in range(3)]
    with evaluate(False):
        e = (Integer(1) + 3)*S.Half + x*x + (x + 1)**2
        ode = y(x).diff(x, 2) - (Integer(1) + 1)*y(x).diff(x) + y(x) - exp(x + x)
        recurrence = shifted[2] - shifted[1] - (Integer(1) + 1)*shifted[0]
    # (solveset gave a ConditionSet with the terms of the block)
    _same_inside(lambda: solveset(Eq(e, 0), x, Complexes))
    _same_inside(lambda: solveset(Eq(e, 5), x, Reals))
    _same_inside(lambda: dsolve(ode, y(x)))
    _same_inside(lambda: rsolve(recurrence, y(n), {y(0): 1, y(1): 1}))
    assert solveset(Eq(e, 0), x, Reals) == solveset(Eq(2*x**2 + 2*x + 3, 0), x, Reals)


def _iterated(a: Fraction, count: int) -> list[Fraction]:
    """y(0), ..., y(count - 1) of a*(a + n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) = 2**n, y(0) = 1."""
    values = [Fraction(1)]
    for m in range(count - 1):
        values.append((2**m - a*(a + m)*values[m])/((m - a + 2)*(m + a + 2)))
    return values


def _agrees(solution: Expr, a: Symbol, value: Fraction, count: int = 6) -> bool:
    at = solution.subs(a, Rational(value.numerator, value.denominator))
    expected = _iterated(value, count)
    return all(cancel(_value(at, n, i) - Rational(v.numerator, v.denominator)) == 0 for i, v in enumerate(expected))


def test_recurrence_cases_when_their_time_runs_out() -> None:
    a = Symbol('a')
    y = Function('y')
    equation = a*(a + n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) - 2**n
    # (with the time of the cases spent before a = -1 the generic solution was returned, 0*zoo there: 0 from n = 2
    # on instead of 1/4, 17/60, ...; now no solution is found rather than a wrong one)
    with configure(timeout=1.0):
        solution = rsolve_linear(equation, y(n), {y(0): 1})
    assert solution is None or all(_agrees(solution, a, v) for v in (Fraction(-1), Fraction(0), Fraction(1, 2)))
    # (with the time of the settings the case a = -1 is found: test_recurr.py,
    # test_contradicting_initial_values_do_not_use_up_the_cases)


def test_creative_telescoping_leaves_indefinite_sums_to_gosper() -> None:
    # (the sum of 2**k*k*factorial(k + 2) up to n - 1, free of n, was solved by creative telescoping through
    # S(n + 1) - S(n) = 2**n*n*(n + 2)!, whose solution in rsolve_linear tried the sum again: 10 s more at a = -1
    # in the recurrence above)
    k = Symbol('k', integer=True)
    m = Symbol('m', integer=True, nonnegative=True)
    assert creative_telescoping_sum(2**k*k*factorial(k + 2), k, Integer(2), m - 1) is None
