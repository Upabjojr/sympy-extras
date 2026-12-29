"""Regression tests of the known bugs of batch 34 in the solvers: the
native ``solveset`` takes a bare expression as the equation ``expr = 0``,
as SymPy's does (it raised ``TypeError: expecting bool or Boolean``).
Every solution is checked by substitution, and the answer against that of
the equation written with ``Eq``."""
from __future__ import annotations

from sympy_extras.core import Eq, I, Integer, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, exp
from sympy_extras.sets import (Complexes, ConditionSet, EmptySet, FiniteSet, ImageSet, Integers, Reals, Set,
                               interval)
from sympy_extras.solvers.solveset import solveset

x = Symbol('x')


def _solves(f: Expr, s: Set) -> bool:
    """Every element of the finite set ``s`` makes ``f`` zero."""
    assert isinstance(s, FiniteSet)
    return all(f.subs(x, v).expand() == 0 for v in s.elements)


def test_solveset_takes_a_bare_expression() -> None:
    # solveset(x**2 - 1, x, Reals) raised TypeError (expecting bool or Boolean), where SymPy's solveset reads a bare
    # expression as expr = 0
    one, two = Integer(1), Integer(2)
    cases: list[tuple[Expr, Set, list[Expr]]] = [(x**2 - 1, Reals, [-one, one]), (x**2 + 1, Complexes, [-I, I]),
                                                 (x**2 - 4, Integers, [-two, two]), (x**2 - 1, interval(0, 5), [one])]
    for f, domain, expected in cases:
        found = solveset(f, x, domain)
        assert found == FiniteSet(*expected), (f, found)
        assert _solves(f, found)
        assert found == solveset(Eq(f, 0), x, domain)
    # an image of the integers (a new dummy at each call): checked at three integers
    images = solveset(exp(x) - 1, x, Complexes)
    assert isinstance(images, ImageSet) and images.base_sets == (Integers,)
    image = images.image
    assert isinstance(image, Expr)
    for k in (-1, 0, 2):
        value = image.subs(images.variables[0], Integer(k))
        assert exp(value).expand() == 1


def test_solveset_of_an_expression_left_unsolved_and_of_numbers() -> None:
    # the condition set of an equation not solved is that of expr = 0 (SymPy's ConditionSet(x, Eq(x - cos(x), 0),
    # Reals)); a number is an equation without the unknown: 0 = 0 holds everywhere, 1 = 0 nowhere
    unsolved = solveset(x - cos(x), x, Reals)
    assert unsolved == ConditionSet(x, Eq(x - cos(x), 0), Reals)
    assert solveset(0, x, Reals) == Reals and solveset(Integer(0), x, Complexes) == Complexes
    assert solveset(1, x, Reals) == EmptySet and solveset(1.5, x, Reals) == EmptySet
    assert solveset(True, x, Reals) == Reals and solveset(False, x, Reals) == EmptySet
