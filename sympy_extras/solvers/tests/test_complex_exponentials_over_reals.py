"""Real solutions of equations with exponentials of imaginary arguments.

The real solvers took ``exp(I*x)`` for a real exponential, which has no
period: ``exp(I*x) + 1 + exp(-I*x) = 0`` (``2*cos(x) + 1 = 0``) had no
real solution and ``exp(I*x) = 1`` had ``0`` alone. Found while fixing
sympy/sympy#30448 (the poles of ``(exp(I*x) + exp(-I*x) + 1)/(a + b*x)``).
"""
from __future__ import annotations

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import I, Integer, Symbol, pi
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.relational import eq, ge, le
from sympy_extras.functions import exp
from sympy_extras.sets import FiniteSet, Reals
from sympy_extras.sets.sets import EmptySet, Set
from sympy_extras.solvers.solveset import solveset

x = Symbol('x')


def _values(found: Set, count: int = 4) -> set[Expr]:
    """The members of a union of images of the integers at ``n = -count ..
    count`` (each image an ``ImageSet(Lambda(n, a*n + b), Integers)``)."""
    from sympy_extras.core.containers import Tuple
    from sympy_extras.sets.fancysets import ImageSet
    from sympy_extras.sets.sets import Union as SetUnion
    values: set[Expr] = set()
    for piece in (found.args if isinstance(found, SetUnion) else (found,)):
        assert isinstance(piece, ImageSet), piece
        variables, image = piece.args[0], piece.args[1]
        assert isinstance(variables, Tuple) and isinstance(image, Expr)
        for k in range(-count, count + 1):
            values.add(as_expr(image.subs(variables.args[0], Integer(k))))
    return values


def _holds(found: Set, values: list[Expr], others: list[Expr]) -> None:
    """``values`` are members of ``found`` (within the first periods),
    ``others`` are not."""
    members = _values(found)
    assert set(values) <= members, (found, set(values) - members)
    assert not set(others) & members, (found, others)


def test_cosine_written_with_exponentials_over_the_reals() -> None:
    found = solveset(eq(exp(I*x) + 1 + exp(-I*x), 0), x, Reals)
    _holds(found, [s*2*pi/3 + 2*k*pi for k in range(-2, 3) for s in (1, -1)], [Integer(0), pi, pi/3])
    assert solve([eq(exp(I*x) + 1 + exp(-I*x), 0), ge(x, Integer(0)), le(x, 2*pi)], x, domain=Reals) == \
        FiniteSet(2*pi/3, 4*pi/3)


def test_periodic_solutions_of_exponentials_of_imaginary_arguments() -> None:
    _holds(solveset(eq(exp(I*x), 1), x, Reals), [2*k*pi for k in range(-2, 3)], [pi, pi/2])
    _holds(solveset(eq(exp(2*I*x) + exp(-2*I*x), 1), x, Reals),
           [k*pi + s*pi/6 for k in range(-2, 3) for s in (1, -1)], [Integer(0), pi/3])
    assert solveset(eq(exp(I*x) + exp(-I*x), 3), x, Reals) == EmptySet
    assert solveset(eq(x*exp(I*x), 0), x, Reals) == FiniteSet(0)
