"""The exact membership of the points of a grid of rational numbers in a
set of real numbers, for the oracles of the tests of the real solvers.

``Set.contains`` at each point compares the point with both ends of each
interval through the core, which is slow where an end is not a rational
number (a root at a value of the parameter): most of the time of these
tests went there. Here the points are sorted and each end is placed
among them by bisection: a rational end by a comparison of fractions,
another one by the same exact comparisons of the core (``point < end``;
where the core does not decide one, by the sign of a reliable numerical
value of the difference, clear of zero), about ``log2(len(points))`` of them instead of
``len(points)``. The answers are those of ``contains``
(:func:`slow_members`, with which a test compares them)."""
from __future__ import annotations

from fractions import Fraction
from typing import Sequence

from sympy_extras._numeric import reliable_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.core.numbers import Rational
from sympy_extras.core.relational import eq, le, lt
from sympy_extras.sets.sets import EmptySetClass, FiniteSet, Interval, Set, Union


def rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _decided(statement: object, context: object) -> bool:
    assert isinstance(statement, (BooleanTrue, BooleanFalse)), (statement, context)
    return isinstance(statement, BooleanTrue)


def _below(point: Rational, end: Expr, inclusive: bool) -> bool:
    """``point < end`` (or ``<=``) for a real number ``end``: by the
    core, and where it does not decide (a point within some millionths
    of an end with a large radicand) by the sign of a numerical value of
    the difference which no rounding error decides, clear of zero."""
    statement = le(point, end) if inclusive else lt(point, end)
    if isinstance(statement, (BooleanTrue, BooleanFalse)):
        return isinstance(statement, BooleanTrue)
    value = reliable_value(end - point, 40)
    assert value is not None and value.is_real is True, (point, end, value)
    difference = float(value)
    assert abs(difference) > 1e-25, (point, end, value)
    return difference > 0


def _count_below(points: Sequence[Fraction], end: Expr, inclusive: bool) -> int:
    """The number of the points (sorted) which are below ``end``, or
    below or equal to it."""
    if end.is_infinite is True:
        return len(points) if end.is_extended_positive is True else 0
    if isinstance(end, Rational):
        exact = Fraction(end.p, end.q)
        return sum(1 for p in points if (p <= exact if inclusive else p < exact))
    low, high = 0, len(points)
    while low < high:
        middle = (low + high)//2
        if _below(rational(points[middle]), end, inclusive):
            low = middle + 1
        else:
            high = middle
    return low


def members(solutions: Set, points: Sequence[Fraction]) -> list[bool]:
    """Whether each point is in the set, for points sorted in increasing
    order without repetitions and a set which is a union of intervals
    and finite sets of real numbers (any other set by
    :func:`slow_members`)."""
    assert all(p < q for p, q in zip(points, points[1:])), points
    inside = [False]*len(points)
    index = {p: i for i, p in enumerate(points)}
    for piece in (solutions.args if isinstance(solutions, Union) else (solutions,)):
        if isinstance(piece, EmptySetClass):
            continue
        if isinstance(piece, Interval):
            first = _count_below(points, piece.start, piece.left_open)
            last = _count_below(points, piece.end, not piece.right_open)
            for i in range(first, last):
                inside[i] = True
        elif isinstance(piece, FiniteSet):
            for element in piece.args:
                e = as_expr(element)
                if isinstance(e, Rational):
                    at = index.get(Fraction(e.p, e.q))
                    if at is not None:
                        inside[at] = True
                    continue
                assert e.is_real is True, (solutions, e)
                at = _count_below(points, e, False)
                if at < len(points) and _decided(eq(rational(points[at]), e), (points[at], e)):
                    inside[at] = True
        else:
            return slow_members(solutions, points)
    return inside


def slow_members(solutions: Set, points: Sequence[Fraction]) -> list[bool]:
    """Whether each point is in the set, by ``Set.contains``."""
    return [_decided(solutions.contains(rational(point)), (solutions, point)) for point in points]
