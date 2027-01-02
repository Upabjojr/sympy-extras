"""Regression tests of known bugs fixed beside batch 40.

``solve`` over the reals adds a case for each value of a parameter which
the generic solutions exclude, and solved the equation at that value
after putting it in: a factor which vanishes there removed the terms it
multiplies, with their conditions of definition, so ``a*sqrt(x) = 0`` had
every real number for solution at ``a = 0``, the negative ones included,
against the rule of the terms which cancel in a relation
(docs/conventions.md)."""
from __future__ import annotations

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Symbol, sqrt
from sympy_extras.core.relational import Eq, Ne
from sympy_extras.functions import log
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import FiniteSet, Reals, Union, interval
from sympy_extras.core.numbers import oo

a, b, x = Symbol('a'), Symbol('b'), Symbol('x')


def _pieces(s: object) -> list[object]:
    return list(s.args) if isinstance(s, Union) else [s]


def _no_whole_line(s: object) -> bool:
    return all(not (isinstance(p, ConditionSet) and p.base_set == Reals) for p in _pieces(s))


def test_vanishing_factor_keeps_the_conditions_of_definition() -> None:
    found = solve(a*sqrt(x), x, domain=Reals)
    assert found == Union(ConditionSet(x, Eq(a, 0), interval(0, oo)), ConditionSet(x, Ne(a, 0), FiniteSet(Integer(0))))
    assert solve(a*log(x), x, domain=Reals) == \
        Union(ConditionSet(x, Eq(a, 0), interval(0, oo, True, True)), ConditionSet(x, Ne(a, 0), FiniteSet(Integer(1))))
    # the condition of definition with another parameter in it
    assert solve(a*log(x - b), x, domain=Reals) == \
        Union(ConditionSet(x, Eq(a, 0), interval(b, oo, True, True)), ConditionSet(x, Ne(a, 0), FiniteSet(b + 1)))
    for e in (a*sqrt(x) - 2*a, a*sqrt(x + a), a*log(x + a), a*sqrt(x) - a*b):
        assert _no_whole_line(solve(e, x, domain=Reals)), e


def test_vanishing_factor_without_conditions() -> None:
    # a term defined on the whole line: every real number at a = 0, as before
    assert solve(a*(x - 1), x, domain=Reals) == Union(ConditionSet(x, Eq(a, 0), Reals), ConditionSet(x, Ne(a, 0),
                                                                                                   FiniteSet(Integer(1))))
