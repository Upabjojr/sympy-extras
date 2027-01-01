"""The integers of a solution set: bounded sets listed, unbounded ones as ranges.

The solution set of an inequality over the integers is found over the
reals and met with the integers (:mod:`sympy_extras.assumptions.solve`
writes ``Intersection(Integers, Interval.open(-sqrt(10), sqrt(10)))`` for
``x**2 < 10``). Here such a set is written as Mathematica's ``Reduce``
writes it over the integers: a bounded one as the finite set of its
elements (``{-3, -2, -1, 0, 1, 2, 3}``), an unbounded one as a range of
integers with integer, closed ends (``Intersection(Integers, Interval(3,
oo))`` for ``2*x + 3 > 7``, ``Intersection(Integers, Interval(-oo, 6))``
for ``2**x < 100``), the counterpart of SymPy's ``Range``.

The least integer of an interval with a constant end ``a`` is found
from a reliable value of ``a`` (:func:`sympy_extras._numeric.reliable_complex`,
which no rounding error decides) and confirmed by the exact membership
of the integers next to it: an end which is an integer in disguise
(``log(8)/log(2)``) is decided by the membership, or left as it is.

Examples
========

>>> from sympy_extras.core import Rational, oo, sqrt
>>> from sympy_extras.sets import Integers, Interval, intersection
>>> from sympy_extras.solvers.inequalities_integers import integer_points
>>> integer_points(intersection(Integers, Interval(-sqrt(10), sqrt(10), True, True)))
{-3, -2, -1, 0, 1, 2, 3}
>>> integer_points(intersection(Integers, Interval(Rational(5, 2), oo, True, True)))
Intersection(Integers, Interval(3, oo))
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.numbers import Integer, NegativeInfinity, oo
from sympy_extras.core.symbol import Symbol
from sympy_extras.sets.fancysets import Integers, IntegersClass
from sympy_extras.sets.sets import (Complement, EmptySet, EmptySetClass, FiniteSet, Intersection, Interval, Set, Union,
                                    finite_set, union)

__all__ = ['integer_bounds', 'integer_ranges', 'integer_points', 'range_set', 'MAX_LISTED',
           'tightened_over_integers', 'solve_over_integers']

#: the most integers listed for a bounded set
MAX_LISTED = 1000

#: an integer range: its least and its greatest element, ``None`` for an infinite side
IntegerRange = tuple[Optional[int], Optional[int]]


def _decided(s: Set, k: int) -> Optional[bool]:
    """The exact membership of the integer ``k`` in ``s``, ``None`` when
    it is not decided."""
    found = s.contains(Integer(k))
    if found is true:
        return True
    if found is false:
        return False
    return None


def _approximate(e: Expr) -> Optional[float]:
    """A reliable approximation of a real constant, ``None`` when there is
    none (not a real number, or no reliable value)."""
    from sympy_extras._numeric import reliable_complex
    if e.free_symbols:
        return None
    value = reliable_complex(e, 30)
    if value is None or value.imag != 0 or not math.isfinite(value.real):
        return None
    return value.real


def integer_bounds(s: Interval) -> Optional[IntegerRange]:
    """The least and the greatest integer of an interval with constant
    ends: ``None`` for an infinite side; ``None`` altogether when an end
    is not a real constant, or the membership of an integer next to it
    is not decided. An interval without an integer gives a pair with the
    first element above the second.

    >>> from sympy_extras.core import oo, pi, sqrt
    >>> from sympy_extras.sets import Interval
    >>> from sympy_extras.solvers.inequalities_integers import integer_bounds
    >>> integer_bounds(Interval(-sqrt(10), pi, True, False))
    (-3, 3)
    >>> integer_bounds(Interval(2, oo, True, True))
    (3, None)
    """
    low: Optional[int] = None
    high: Optional[int] = None
    if not isinstance(s.start, NegativeInfinity):
        value = _approximate(s.start)
        if value is None:
            return None
        # (the least integer of the interval is ceiling(start) or the next one)
        candidate = math.floor(value) - 1
        while True:
            inside = _decided(s, candidate)
            if inside is None:
                return None
            if inside:
                break
            if candidate > value + 2:
                # no integer at all near the start: the interval has none
                return (candidate, candidate - 1)
            candidate += 1
        if _decided(s, candidate - 1) is not False:
            return None
        low = candidate
    if s.end != oo:
        value = _approximate(s.end)
        if value is None:
            return None
        candidate = math.ceil(value) + 1
        while True:
            inside = _decided(s, candidate)
            if inside is None:
                return None
            if inside:
                break
            if candidate < value - 2:
                return (candidate + 1, candidate)
            candidate -= 1
        if _decided(s, candidate + 1) is not False:
            return None
        high = candidate
    return (low, high)


def _ranges_of(s: Set) -> Optional[list[IntegerRange]]:
    if isinstance(s, EmptySetClass):
        return []
    if isinstance(s, IntegersClass):
        return [(None, None)]
    if isinstance(s, FiniteSet):
        found: list[IntegerRange] = []
        for e in s.elements:
            if not isinstance(e, Integer):
                return None
            found.append((e.p, e.p))
        return found
    if isinstance(s, Union):
        collected: list[IntegerRange] = []
        for part in s.args:
            if not isinstance(part, Set):
                return None
            ranges = _ranges_of(part)
            if ranges is None:
                return None
            collected.extend(ranges)
        return collected
    if isinstance(s, Intersection):
        parts = [a for a in s.args if isinstance(a, Set)]
        intervals = [a for a in parts if isinstance(a, Interval)]
        if len(parts) != len(s.args) or len(intervals) != 1 \
                or not all(isinstance(a, IntegersClass) for a in parts if a is not intervals[0]):
            return None
        bounds = integer_bounds(intervals[0])
        if bounds is None:
            return None
        if bounds[0] is not None and bounds[1] is not None and bounds[0] > bounds[1]:
            return []
        return [bounds]
    if isinstance(s, Complement):
        whole, removed = s.args
        if not isinstance(whole, Set) or not isinstance(removed, FiniteSet):
            return None
        ranges = _ranges_of(whole)
        if ranges is None:
            return None
        for e in removed.elements:
            if not isinstance(e, Integer):
                if e.is_integer is False:
                    continue
                return None
            ranges = _without(ranges, e.p)
        return ranges
    return None


def _without(ranges: Sequence[IntegerRange], k: int) -> list[IntegerRange]:
    """The ranges without the integer ``k``."""
    kept: list[IntegerRange] = []
    for low, high in ranges:
        if (low is None or low <= k) and (high is None or k <= high):
            if low is None or low <= k - 1:
                kept.append((low, k - 1))
            if high is None or k + 1 <= high:
                kept.append((k + 1, high))
        else:
            kept.append((low, high))
    return kept


def _key(r: IntegerRange) -> float:
    return -math.inf if r[0] is None else float(r[0])


def _merged(ranges: Sequence[IntegerRange]) -> list[IntegerRange]:
    """The ranges sorted, the overlapping and adjacent ones joined."""
    merged: list[IntegerRange] = []
    for low, high in sorted(ranges, key=_key):
        if merged:
            last_low, last_high = merged[-1]
            if last_high is None or low is None or low <= last_high + 1:
                if last_high is None or high is None:
                    merged[-1] = (last_low, None)
                else:
                    merged[-1] = (last_low, max(last_high, high))
                continue
        merged.append((low, high))
    return merged


def integer_ranges(s: Set) -> Optional[list[IntegerRange]]:
    """A set of integers as disjoint ranges ``(least, greatest)`` in
    increasing order, ``None`` for an infinite side: the sets which
    :func:`~sympy_extras.assumptions.solve.solve` returns over the
    integers (finite sets, ``Integers`` met with intervals with constant
    ends, their unions, ``Complement`` of finitely many integers).
    ``None`` for another set, or when an end is not decided.

    >>> from sympy_extras.core import oo, sqrt
    >>> from sympy_extras.sets import Integers, Interval, finite_set, intersection, union
    >>> from sympy_extras.solvers.inequalities_integers import integer_ranges
    >>> integer_ranges(union(intersection(Integers, Interval(sqrt(2), oo)), finite_set(-1, 0, 1)))
    [(-1, None)]
    """
    ranges = _ranges_of(s)
    if ranges is None:
        return None
    return _merged([r for r in ranges if r[0] is None or r[1] is None or r[0] <= r[1]])


def range_set(r: IntegerRange) -> Set:
    """The set of the integers of a range: listed when bounded (and at most
    :data:`MAX_LISTED`), otherwise ``Integers`` met with a closed interval
    with integer ends."""
    low, high = r
    if low is not None and high is not None:
        if high < low:
            return EmptySet
        if high - low < MAX_LISTED:
            return finite_set(*[Integer(k) for k in range(low, high + 1)])
    if low is None and high is None:
        return Integers
    start: Expr = NegativeInfinity() if low is None else Integer(low)
    end: Expr = oo if high is None else Integer(high)
    return Intersection(Integers, Interval(start, end))


def integer_points(s: Set) -> Set:
    """``s`` with each part which is a set of integers with constant
    bounds written as its elements when it is bounded (at most
    :data:`MAX_LISTED` of them) and as a range with closed integer ends
    when it is not; the other parts, and the parts whose ends are not
    decided, are kept as they are.

    >>> from sympy_extras.core import oo
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.sets import Integers, Interval, intersection
    >>> from sympy_extras.solvers.inequalities_integers import integer_points
    >>> integer_points(intersection(Integers, Interval(-oo, 2*log(10)/log(2), True, True)))
    Intersection(Integers, Interval(-oo, 6))
    """
    if isinstance(s, Union):
        parts = [integer_points(a) for a in s.args if isinstance(a, Set)]
        if len(parts) != len(s.args):
            return s
        return union(*parts)
    if not isinstance(s, (Intersection, Complement)):
        return s
    ranges = integer_ranges(s)
    if ranges is None:
        return s
    return union(*[range_set(r) for r in ranges]) if ranges else EmptySet



def _tightened_relation(relation: Boolean, unknowns: frozenset[Symbol]) -> Optional[Boolean]:
    from sympy_extras.core.function import expand
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.relational import Relational, eq, ge, le, ne
    if not isinstance(relation, Relational):
        return None
    d = expand(relation.lhs - relation.rhs)
    if not d.free_symbols <= unknowns or not d.is_polynomial(*sorted(unknowns, key=str)):
        return None
    if not all(isinstance(c, Rational) for c in d.as_coefficients_dict().values()):
        return None
    _, p = d.as_content_primitive()
    c, q = p.as_independent(*unknowns, as_Add=True)
    op = relation.rel_op
    if op == '>':
        return ge(q, 1 - c)
    if op == '<':
        return le(q, -1 - c)
    return {'>=': ge, '<=': le, '==': eq, '!=': ne}[op](q, -c)


def tightened_over_integers(formula: Boolean, unknowns: Sequence[Symbol]) -> Optional[Boolean]:
    """The formula with its strict polynomial relations made non-strict,
    true at the same integer points: a polynomial ``p`` with integer
    coefficients is an integer at an integer point, so ``p > 0`` is ``p >=
    1`` there (rational coefficients are cleared first, by the content of
    ``p``). Over the reals the new formula may describe a bounded set where
    the old one did not: ``x > 0, y > 0, x*y < 6`` is unbounded, ``x >= 1,
    y >= 1, x*y <= 5`` is not. ``None`` when a relation is not polynomial
    with rational coefficients in the unknowns.

    >>> from sympy_extras.core import Rational, symbols
    >>> from sympy_extras.solvers.inequalities_integers import tightened_over_integers
    >>> x, y = symbols('x y')
    >>> tightened_over_integers((x > 0) & (y > 0) & (x*y < 6), [x, y])
    (x >= 1) & (y >= 1) & (x*y <= 5)
    >>> tightened_over_integers(x/2 + y/3 > 1, [x, y])
    3*x + 2*y >= 7
    """
    from sympy_extras.core.relational import Relational
    known = frozenset(unknowns)
    if not formula.free_symbols <= known:
        return None
    rule: dict[Basic, Basic] = {}
    for atom in formula.atoms(Relational):
        assert isinstance(atom, Relational)
        new = _tightened_relation(atom, known)
        if new is None:
            return None
        rule[atom] = new
    found = formula._xreplace_evaluated(rule)
    assert isinstance(found, Boolean)
    return found


def solve_over_integers(formula: Boolean, unknowns: Sequence[Symbol]) -> Optional[Set]:
    """The integer solutions of a formula in polynomial relations with
    rational coefficients: :func:`~sympy_extras.assumptions.solve.solve`
    over the integers of the formula :func:`tightened_over_integers`,
    whose real solutions may be bounded where those of the formula are
    not (bounded sets of integer points are listed), and
    :func:`integer_points` of the answer in one unknown. ``None`` when the
    formula is not of that kind.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.inequalities_integers import solve_over_integers
    >>> x, y = symbols('x y')
    >>> solve_over_integers((x > 0) & (y > 0) & (x*y < 4), [x, y])
    {(1, 1), (1, 2), (1, 3), (2, 1), (3, 1)}
    """
    from sympy_extras.assumptions.solve import solve
    tight = tightened_over_integers(formula, unknowns)
    if tight is None:
        return None
    found = solve(tight, list(unknowns), domain=Integers)
    return integer_points(found) if len(unknowns) == 1 else found
