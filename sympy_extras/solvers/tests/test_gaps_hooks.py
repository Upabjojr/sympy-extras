"""The gaps-round hook of the native solveset: inequalities in one real
variable which the direct methods leave go to the inequality solver (task SI,
hooked at the merge)."""

from __future__ import annotations

from sympy_extras.core import Mod, Symbol, oo, pi
from sympy_extras.functions import Max, cos, exp, log, sin
from sympy_extras.sets import ConditionSet, Interval, Reals
from sympy_extras.solvers.solveset import solveset

x = Symbol('x', real=True)


def test_periodic_and_rounding_inequalities_are_solved() -> None:
    # they were ConditionSet(x, sin(x) > 0, Reals) and the like: the native
    # solveset had no route to the inequality solver
    assert str(solveset(sin(x) > 0, x, Reals)) == \
        'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi)), Reals)'
    assert str(solveset(Mod(x, pi) < 1, x, Reals)) == \
        'ConditionSet(x, Contains(Mod(x, pi), Interval.Ropen(0, 1)), Reals)'
    assert solveset(Max(x, exp(x)) < 2, x, Reals) == Interval(-oo, log(2), True, True)


def test_unsolved_inequalities_stay_as_they_are() -> None:
    found = solveset(sin(x) + cos(x**2) > 0, x, Reals)
    assert isinstance(found, ConditionSet)
    assert str(found) == 'ConditionSet(x, sin(x) + cos(x**2) > 0, Reals)'
