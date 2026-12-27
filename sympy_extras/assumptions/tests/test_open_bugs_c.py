"""Regression test of the open bugs of group C (2026-12) on solve:
sympy/sympy#26632, checked against brute force."""
from __future__ import annotations

from sympy_extras.core import Eq, Function, Ge, Integer, Le, Symbol
from sympy_extras.core.mod import Mod
from sympy_extras.assumptions.solve import solve
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import FiniteSet


def test_sympy_26632_integer_solutions_in_a_bounded_range() -> None:
    s0 = Symbol('s0', integer=True)
    # with Mod the condition is decided at every integer of [2, 100]: s0 = 3,
    # where the modulus is 0, is undefined and no solution
    found = solve([Ge(s0, 2), Eq(Mod(2*s0 + 3, s0 - 3), 0), Le(s0, 100)], s0)
    brute = [v for v in range(2, 101) if v != 3 and (2*v + 3) % (v - 3) == 0]
    assert found == FiniteSet(*[Integer(v) for v in brute])
    assert brute == [2, 4, 6, 12]
    # an undefined function (SymPy's RecursionError): the condition stays
    P = Function('P')
    unknown = solve([Ge(s0, 2), Eq(P(2*s0 + 3, s0 - 3), 0), Le(s0, 100)], s0)
    assert isinstance(unknown, ConditionSet)
