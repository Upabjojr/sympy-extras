"""Inequalities and equations in one real unknown with ``floor``, ``ceiling``, ``frac`` and ``Mod``.

``ceiling(u)`` is ``-floor(-u)``, ``frac(u)`` is ``u - floor(u)`` and
``Mod(u, c)`` (``c`` a real constant other than 0) is ``u - c*floor(u/c)``,
so that only ``floor`` is left. Two methods follow.

**One floor of any argument, the unknown nowhere else.** With
``n = floor(g(x))`` the formula is a formula ``F(n)`` in an integer; its
solutions over the integers are ranges ``m1 <= n <= m2`` (found by
:func:`~sympy_extras.assumptions.solve.solve` over the integers and
:func:`~sympy_extras.solvers.inequalities_integers.integer_ranges`), and
the solutions in ``x`` are those of ``m1 <= g(x) < m2 + 1``:
``floor(x)**2 - 3*floor(x) + 2 <= 0`` is ``[1, 3)``, ``floor(log(x)) = 0``
is ``[1, E)``; for a periodic ``g`` the solutions are periodic,
``floor(sin(x)) = 0`` is ``Contains(Mod(x, 2*pi), [0, pi/2) U (pi/2,
pi])``. When the integers found are residue classes modulo ``N`` (batch
40, task B40S) and ``g = p*x + q`` with ``p``, ``q`` rational, the
solutions repeat with the period ``N/|p|``: ``sin(pi*floor(x)/2) > 0``
holds for ``floor(x)`` congruent to 1 modulo 4, ``Contains(Mod(x, 4),
Interval.Ropen(1, 2))``. Integers which are neither ranges nor residue
classes (``sin(n) > 0``) leave the formula unsolved: its set is a union
over the integers without a period, which the sets module cannot write.

**Floors of linear arguments ``p*x + q`` (``p``, ``q`` rational), the
unknown anywhere.** The points where one of the floors jumps, ``x = (m -
q)/p`` for the integers ``m``, repeat with the period ``P``, the least
common multiple of the ``1/|p|``. Writing ``x = x0 + n*P + s`` with an
integer ``n`` and ``0 <= s < P`` (``x0`` the first jump), each floor is
``k*n`` plus a constant on each *cell* of ``[0, P)``: the jumps themselves
and the open intervals between them (``k = p*P`` is an integer). On each
cell the formula becomes a formula in ``s`` alone (it holds on the same
part of the cell for every ``n``: a periodic set, written as Mathematica
does with the remainder, ``Contains(Mod(x, P), S)``), in ``n`` alone
(solved over the integers: whole cells for ranges of ``n``), or in both,
which is solved for each ``n`` when the ``n`` for which it has solutions
are bounded (found by the cylindrical description of the formula in
``(n, s)``, :func:`~sympy_extras.assumptions.solve.solve` in two unknowns).
The cells with the same ranges of ``n`` are put together, so that whole
periods become intervals: ``floor(x) >= 2`` is ``[2, oo)``, ``x - floor(x)
< 1/2`` is ``ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0,
1/2)), Reals)``, ``ceiling(x) - floor(x) > 0`` is the set of the real
numbers which are not integers, ``floor(x) > x/2`` is ``[1, oo)``.

**Slopes which are rational multiples of one real number** (``frac(pi*x)``,
``Mod(x, pi)``, whose floor has the slope ``1/pi``), the offsets rational:
the formula in ``t = |c|*x`` has rational slopes, and its solutions are
scaled back by ``1/|c|``; a periodic part ``Contains(Mod(t, P), S)``
becomes ``Contains(Mod(x, P/|c|), S/|c|)`` (``Mod(c*x, P)`` is
``c*Mod(x, P/c)`` for ``c > 0``): ``Mod(x, pi) < 1`` is
``Contains(Mod(x, pi), Interval.Ropen(0, 1))``. Offsets which are not
rational (``Mod(x + 1, pi)``, ``frac(x + sqrt(2))``) are moved into the
unknown, ``x = y - q/p``, and the answer in ``y`` is translated back, its
residue brought into ``[0, P)``: ``Mod(x + 1, pi) < 1`` is
``Contains(Mod(x, pi), Interval.Ropen(pi - 1, pi))``.

**One rounding function and real parameters** (gaps round, task SI): a
relation ``c*floor(g(x)) + d op 0`` with ``c`` a number and ``d`` free of
``x`` is ``floor(g) op v``, and over the integers ``floor(g) > v`` is
``floor(g) >= floor(v) + 1``, that is ``g >= floor(v) + 1``; likewise
``g >= ceiling(v)`` for ``>=``, ``g < ceiling(v)`` for ``<``, ``g <
floor(v) + 1`` for ``<=``, ``v`` an integer and ``v <= g < v + 1`` for
``==`` (``ceiling`` with the mirrored rules), solved by
:func:`~sympy_extras.assumptions.solve.solve` with its cases on the
parameters. ``frac(x) op v`` and ``Mod(x, P) op v`` are the residue ``t``
of ``x`` solved in ``[0, P)`` with the cases on the parameters, each case
``Contains(Mod(x, P), T)``: ``frac(x) < a`` is ``Contains(Mod(x, 1),
Interval.Ropen(0, a))`` for ``0 < a < 1``, every real for ``a >= 1`` and
none for ``a <= 0``.

The answer is exact: every step is an equivalence, the sets of each cell
are exact sets of :func:`~sympy_extras.assumptions.solve.solve`, and a
cell whose formula is not solved, or whose solutions in ``n`` are neither
ranges nor bounded, makes the whole refused (``None``). Parameters are
handled in a relation with one rounding function only.

References: the decomposition of the line by the jumps of the floors is
the method of the floor-function chapters of the competition literature
(for example A. Engel, *Problem-Solving Strategies*, Springer 1998,
chapter 6), here with the period of all the jumps so that infinitely
many cells are finitely many classes.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional, Sequence, Union as TUnion

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import diff, expand
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Not, Or, and_, false, true
from sympy_extras.core.mod import Mod
from sympy_extras.core.numbers import Integer, NegativeInfinity, Rational, number_from_fraction, oo
from sympy_extras.core.relational import Relational, ge, gt, lt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, floor
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.fancysets import Integers
from sympy_extras.sets.sets import (Contains, EmptySet, EmptySetClass, FiniteSet, Interval, Reals, Set, Union,
                                    finite_set, intersection, interval, union)

from .inequalities_integers import IntegerRange, integer_ranges

__all__ = ['solve_floor_relations']

#: the most cells in a period, and the most values of ``n`` listed
_MAX_CELLS = 200
_MAX_LISTED = 200

_ROUNDING = (Floor, Ceiling, Frac, Mod)


def _boolean(b: Basic) -> Boolean:
    if not isinstance(b, Boolean):
        raise TypeError('a condition is expected, not %s' % (b,))
    return b


def _set(b: Basic) -> Set:
    if not isinstance(b, Set):
        raise TypeError('a set is expected, not %s' % (b,))
    return b


def _relations_only(b: Basic) -> bool:
    if isinstance(b, (Relational, BooleanTrue, BooleanFalse)):
        return True
    if isinstance(b, (And, Or, Not)):
        return all(_relations_only(a) for a in b.args)
    return False


def _with_floors(formula: Boolean, x: Symbol) -> Optional[Boolean]:
    """The formula with ``ceiling``, ``frac`` and ``Mod`` written with
    ``floor``; ``None`` when a rounding function holds another one, or a
    modulus is not a real constant other than 0."""
    rule: dict[Basic, Basic] = {}
    for atom in formula.atoms(*_ROUNDING):
        if not atom.has(x):
            continue
        arguments = [as_expr(a) for a in atom.args if isinstance(a, Expr)]
        if any(a.has(*_ROUNDING) for a in arguments if a.has(x)):
            return None
        if isinstance(atom, Floor):
            continue
        u = arguments[0]
        if isinstance(atom, Ceiling):
            rule[atom] = -floor(-u)
        elif isinstance(atom, Frac):
            rule[atom] = u - floor(u)
        else:
            c = arguments[1]
            if c.free_symbols or c.is_real is not True or c.is_zero is not False:
                return None
            rule[atom] = u - c*floor(u/c)
    return _boolean(formula._xreplace_evaluated(rule)) if rule else formula


def _floors_of(formula: Boolean, x: Symbol) -> list[Floor]:
    found = [a for a in formula.atoms(Floor) if isinstance(a, Floor) and a.has(x)]
    return sorted(found, key=str)


def _solve(formula: Boolean, v: Symbol, domain: Set) -> Optional[Set]:
    """The solutions by :func:`~sympy_extras.assumptions.solve.solve`,
    ``None`` when they are not a plain set (a ``ConditionSet`` of the
    formula, or an error)."""
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets.conditionset import ConditionSet
    try:
        found = solve(formula, v, domain=domain)
    except (NotImplementedError, ValueError, TypeError):
        return None
    if found.has(ConditionSet):
        return None
    return found


def _solve_or_periodic(formula: Boolean, v: Symbol) -> Optional[Set]:
    """The solutions by :func:`~sympy_extras.assumptions.solve.solve`
    over the reals when they are explicit: unions of intervals and
    points, or periodic condition sets ``Contains(Mod(v, T), S)``
    (``0 <= sin(x) < 1``); ``None`` otherwise."""
    from sympy_extras.assumptions.solve import solve
    from .inequalities import is_solved
    try:
        found = solve(formula, v, domain=Reals)
    except (NotImplementedError, ValueError, TypeError):
        return None
    return found if is_solved(found) else None


def _by_one_floor(formula: Boolean, x: Symbol, atom: Floor) -> Optional[Set]:
    """The unknown only in ``floor(g(x))``: the integer solutions ``n`` of
    the formula in ``n``, as ranges, and ``m1 <= g(x) < m2 + 1`` (periodic
    for a periodic ``g``: ``floor(sin(x)) = 0`` is ``0 <= sin(x) < 1``)."""
    n = Dummy('n')
    reduced = _boolean(formula._xreplace_evaluated({atom: n}))
    if reduced.has(x):
        return None
    values = _solve(reduced, n, Integers) if n in reduced.free_symbols else (
        Integers if reduced is true else EmptySet if reduced is false else None)
    if values is None:
        values = _solved_integers(reduced, n)
    if values is None:
        return None
    g = as_expr(atom.args[0])
    ranges = integer_ranges(values)
    if ranges is None:
        # (integers in residue classes, sin(pi*floor(x)/2) > 0: periodic for a linear g; batch 40, task B40S)
        residues = _residues(values, n)
        line = None if residues is None else _linear(g, x)
        if residues is None or line is None:
            return None
        return _periodic_cells(x, line[0], line[1], residues[0], residues[1])
    pieces: list[Set] = []
    for low, high in ranges:
        bounds: list[Boolean] = []
        if low is not None:
            bounds.append(ge(g, Integer(low)))
        if high is not None:
            bounds.append(lt(g, Integer(high + 1)))
        if not bounds:
            # (every integer: where g is a real number)
            bounds.append(lt(g, oo))
        found = _solve_or_periodic(and_(*bounds), x)
        if found is None:
            return None
        pieces.append(found)
    return union(*pieces) if pieces else EmptySet


#: the largest period of the residue classes of :func:`_residues`
_MAX_RESIDUE_PERIOD = 360


def _solved_integers(formula: Boolean, n: Symbol) -> Optional[Set]:
    """The integer solutions of a formula in ``n`` as
    :func:`~sympy_extras.assumptions.solve.solve` gives them, a
    ``ConditionSet`` on ``Mod(n, N)`` among them (``sin(pi*n/2) > 0`` is
    ``ConditionSet(n, (0 < Mod(n, 4)) & (Mod(n, 4) < 2), Integers)``);
    ``None`` otherwise."""
    from sympy_extras.assumptions.solve import solve
    try:
        found = solve(formula, n, domain=Integers)
    except (NotImplementedError, ValueError, TypeError):
        return None
    return found if _residues(found, n) is not None else None


def _residues(s: Set, n: Symbol) -> Optional[tuple[int, list[int]]]:
    """A set of integers as residue classes ``(N, [r, ...])``, ``0 <= r <
    N``: ``Integers``, the images ``a*k + b`` of the integers with integer
    ``a`` and ``b``, a ``ConditionSet`` of the integers whose condition
    holds ``n`` only in remainders ``Mod(n, N_i)`` by positive integers
    (decided exactly at each residue), their unions and intersections;
    ``None`` for another set, a condition not decided, or a period
    beyond :data:`_MAX_RESIDUE_PERIOD`."""
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.fancysets import ImageSet, IntegersClass
    from sympy_extras.sets.sets import Intersection
    if isinstance(s, IntegersClass):
        return 1, [0]
    if isinstance(s, EmptySetClass):
        return 1, []
    if isinstance(s, ImageSet) and len(s.variables) == 1 and len(s.base_sets) == 1 \
            and isinstance(s.base_sets[0], IntegersClass) and isinstance(s.image, Expr):
        k = s.variables[0]
        a = diff(s.image, k)
        b = expand(s.image - a*k)
        if not isinstance(a, Integer) or not isinstance(b, Integer) or a == 0 or abs(int(a.p)) > _MAX_RESIDUE_PERIOD:
            return None
        period = abs(int(a.p))
        return period, [int(b.p) % period]
    if isinstance(s, ConditionSet) and isinstance(s.base_set, IntegersClass):
        condition = s.condition._xreplace_evaluated({s.sym: n})
        if not isinstance(condition, Boolean):
            return None
        period = 1
        rule: dict[Basic, Basic] = {}
        for m in condition.atoms(Mod):
            if not m.has(n):
                continue
            modulus = m.args[1]
            if as_expr(m.args[0]) != n or not isinstance(modulus, Integer) or modulus.p <= 0:
                return None
            period = math.lcm(period, int(modulus.p))
            rule[m] = Dummy('r')
        if n in condition._xreplace_evaluated(rule).free_symbols or period > _MAX_RESIDUE_PERIOD:
            return None
        kept: list[int] = []
        for r in range(period):
            value = condition._xreplace_evaluated({n: Integer(r)})
            if value is true:
                kept.append(r)
            elif value is not false:
                return None
        return period, kept
    if isinstance(s, (Union, Intersection)):
        parts = [_residues(_set(a), n) for a in s.args]
        if any(p is None for p in parts):
            return None
        known = [p for p in parts if p is not None]
        period = 1
        for p in known:
            period = math.lcm(period, p[0])
        if period > _MAX_RESIDUE_PERIOD:
            return None
        sets = [{r + j*q for r in rs for j in range(period//q)} for q, rs in known]
        joined = set.union(*sets) if isinstance(s, Union) else set.intersection(*sets)
        return period, sorted(joined)
    return None


def _periodic_cells(x: Symbol, p: Fraction, q: Fraction, period: int, residues: list[int]) -> Set:
    """The real ``x`` with ``floor(p*x + q)`` in the residue classes
    ``residues`` modulo ``period``: the cell of each residue ``r``
    (``[(r - q)/p, (r + 1 - q)/p)`` for ``p > 0``, ``((r + 1 - q)/p, (r -
    q)/p]`` for ``p < 0``) brought into ``[0, T)``, ``T = period/|p|``,
    as ``Contains(Mod(x, T), ...)``."""
    if not residues:
        return EmptySet
    width = Fraction(period)/abs(p)
    parts: list[Set] = []
    for r in residues:
        if p > 0:
            low, high, low_open, high_open = (r - q)/p, (r + 1 - q)/p, False, True
        else:
            low, high, low_open, high_open = (r + 1 - q)/p, (r - q)/p, True, False
        shift = math.floor(low/width)*width
        low, high = low - shift, high - shift
        if high < width or (high == width and high_open):
            parts.append(interval(_fraction(low), _fraction(high), low_open, high_open))
        else:
            parts.append(interval(_fraction(low), _fraction(width), low_open, True))
            parts.append(interval(Integer(0), _fraction(high - width), False, high_open))
    inside = union(*parts)
    if inside == Interval(Integer(0), _fraction(width), False, True):
        return Reals
    return condition_set(x, Contains(Mod(x, _fraction(width)), inside), Reals)


def _linear(g: Expr, x: Symbol) -> Optional[tuple[Fraction, Fraction]]:
    """``(p, q)`` with ``g = p*x + q``, both rational, ``p`` not 0."""
    p = diff(g, x)
    if p.free_symbols or not isinstance(p, Rational) or p == 0:
        return None
    q = expand(g - p*x)
    if q.free_symbols or not isinstance(q, Rational):
        return None
    return Fraction(p.p, p.q), Fraction(q.p, q.q)


def _fraction(e: Fraction) -> Expr:
    return number_from_fraction(e)


def _period(slopes: Sequence[Fraction]) -> Fraction:
    """The least common multiple of the ``1/|p|``: of fractions ``a/b`` in
    lowest terms, ``lcm(a)/gcd(b)``."""
    numerator, denominator = 1, 0
    for p in slopes:
        t = 1/abs(p)
        numerator = numerator*t.numerator//math.gcd(numerator, t.numerator)
        denominator = math.gcd(denominator, t.denominator)
    return Fraction(numerator, denominator)


class _Cell:
    """A cell of the period: a jump ``{c}`` (``end`` is ``None``) or the
    open interval ``(c, end)``, in the coordinate ``s`` from the first
    jump."""

    def __init__(self, start: Fraction, end: Optional[Fraction]) -> None:
        self.start = start
        self.end = end

    def sample(self) -> Fraction:
        return self.start if self.end is None else (self.start + self.end)/2

    def as_set(self) -> Set:
        if self.end is None:
            return finite_set(_fraction(self.start))
        return Interval(_fraction(self.start), _fraction(self.end), True, True)

    def region(self, s: Symbol) -> Boolean:
        assert self.end is not None
        return and_(gt(s, _fraction(self.start)), lt(s, _fraction(self.end)))


def _cells(jumps: Sequence[Fraction], period: Fraction) -> list[_Cell]:
    cells: list[_Cell] = []
    for i, c in enumerate(jumps):
        cells.append(_Cell(c, None))
        cells.append(_Cell(c, jumps[i + 1] if i + 1 < len(jumps) else period))
    return cells


#: what a cell gives: for each range of ``n``, the part of the cell (in ``s``) which is a solution
_Parts = list[tuple[IntegerRange, Set]]


def _cell_parts(formula: Boolean, cell: _Cell, n: Symbol, s: Symbol) -> Optional[_Parts]:
    if cell.end is None:
        formula = _boolean(formula._xreplace_evaluated({s: _fraction(cell.start)}))
    has_n, has_s = formula.has(n), formula.has(s)
    whole = cell.as_set()
    if not has_n and not has_s:
        if formula is true:
            return [((None, None), whole)]
        if formula is false:
            return []
        return None
    if not has_n:
        found = _solve(and_(formula, cell.region(s)), s, Reals)
        if found is None:
            return None
        return [] if isinstance(found, EmptySetClass) else [((None, None), found)]
    if not has_s:
        values = _solve(formula, n, Integers)
        if values is None:
            return None
        ranges = integer_ranges(values)
        if ranges is None:
            return None
        return [(r, whole) for r in ranges]
    return _mixed_parts(formula, cell, n, s)


def _conjuncts(b: Boolean) -> list[Boolean]:
    return [_boolean(a) for a in b.args] if isinstance(b, And) else [b]


def _mixed_parts(formula: Boolean, cell: _Cell, n: Symbol, s: Symbol) -> Optional[_Parts]:
    """The formula in both ``n`` and ``s`` on an open cell, by its
    cylindrical description in ``(n, s)`` (:func:`~sympy_extras.assumptions.solve.solve`
    in two unknowns): each piece bounds ``n`` by numbers and ``s`` by
    functions of ``n``. Where the bounds of ``s`` do not hold ``n``, the
    part of the cell is the same for each integer ``n`` of the piece;
    otherwise each integer ``n`` is solved on its own, which needs them to
    be finitely many."""
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets.conditionset import ConditionSet
    region = cell.region(s)
    try:
        described = solve(and_(formula, region), [n, s], domain=Reals)
    except (NotImplementedError, ValueError, TypeError):
        return None
    if isinstance(described, EmptySetClass):
        return []
    if not isinstance(described, ConditionSet):
        return None
    condition = _boolean(described.condition)
    parts: _Parts = []
    listed = 0
    for piece in (condition.args if isinstance(condition, Or) else (condition,)):
        conjuncts = _conjuncts(_boolean(piece))
        on_n = [c for c in conjuncts if c.free_symbols == {n}]
        on_s = [c for c in conjuncts if c not in on_n]
        values = _solve(and_(*on_n), n, Integers) if on_n else Integers
        if values is None:
            return None
        ranges = integer_ranges(values)
        if ranges is None:
            return None
        bounds = and_(*on_s, region)
        if not bounds.has(n):
            found = _solve(bounds, s, Reals)
            if found is None:
                return None
            if not isinstance(found, EmptySetClass):
                parts.extend((r, found) for r in ranges)
            continue
        for low, high in ranges:
            if low is None or high is None:
                return None
            listed += high - low + 1
            if listed > _MAX_LISTED:
                return None
            for k in range(low, high + 1):
                found = _solve(_boolean(bounds._xreplace_evaluated({n: Integer(k)})), s, Reals)
                if found is None:
                    return None
                if not isinstance(found, EmptySetClass):
                    parts.append(((k, k), found))
    return parts


def _translated(s: Set, offset: Expr) -> Optional[Set]:
    """``s + offset`` for a union of intervals and finite sets."""
    if isinstance(s, EmptySetClass):
        return s
    if isinstance(s, Interval):
        return interval(s.start + offset, s.end + offset, s.left_open, s.right_open)
    if isinstance(s, FiniteSet):
        return finite_set(*[e + offset for e in s.elements])
    if isinstance(s, Union):
        parts = [_translated(_set(a), offset) for a in s.args]
        if any(p is None for p in parts):
            return None
        return union(*[p for p in parts if p is not None])
    return None


def _modular_condition(x: Symbol, part: Set, shift: Fraction, period: Fraction) -> Optional[Boolean]:
    """``Mod(x - shift, P)`` in ``part`` (a subset of ``[0, P)``) as a
    condition on ``Mod(x, P)``: ``part + shift`` brought back into ``[0,
    P)``."""
    p = _fraction(period)
    moved = _translated(part, _fraction(shift))
    back = _translated(part, _fraction(shift - period))
    if moved is None or back is None:
        return None
    window = Interval(Integer(0), p, False, True)
    inside = union(intersection(moved, window), intersection(back, window))
    if inside == window:
        return true
    if isinstance(inside, EmptySetClass):
        return false
    return Contains(Mod(x, p), inside)


def _covers_period(part: Set, period: Fraction) -> bool:
    return part == Interval(Integer(0), _fraction(period), False, True)


def _contains_range(outer: IntegerRange, inner: IntegerRange) -> bool:
    return (outer[0] is None or (inner[0] is not None and outer[0] <= inner[0])) \
        and (outer[1] is None or (inner[1] is not None and inner[1] <= outer[1]))


def _elementary(parts: _Parts) -> list[tuple[IntegerRange, Set]]:
    """The parts on a common partition of the integers: the ranges cut at
    every end of a range of a part, the parts of each piece put together,
    and the consecutive pieces with the same parts joined again."""
    cuts = sorted({r[0] for r, _ in parts if r[0] is not None} | {r[1] + 1 for r, _ in parts if r[1] is not None})
    pieces: list[IntegerRange] = []
    if not cuts:
        pieces.append((None, None))
    else:
        pieces.append((None, cuts[0] - 1))
        pieces.extend((cuts[i], cuts[i + 1] - 1) for i in range(len(cuts) - 1))
        pieces.append((cuts[-1], None))
    joined: list[tuple[IntegerRange, Set]] = []
    for piece in pieces:
        part = union(*[p for r, p in parts if _contains_range(r, piece)])
        if isinstance(part, EmptySetClass):
            continue
        if joined and joined[-1][1] == part and joined[-1][0][1] is not None and piece[0] is not None \
                and joined[-1][0][1] + 1 == piece[0]:
            joined[-1] = ((joined[-1][0][0], piece[1]), part)
            continue
        joined.append((piece, part))
    return joined


def _assembled(x: Symbol, parts: _Parts, shift: Fraction, period: Fraction) -> Optional[Set]:
    """The solutions in ``x`` from the parts of every cell, on a common
    partition of the ranges of ``n``: whole periods as intervals, a
    bounded range listed, an unbounded one as a condition on ``Mod(x,
    P)``."""
    p = _fraction(period)
    x0 = _fraction(shift)
    pieces: list[Set] = []
    for (low, high), part in _elementary(parts):
        start: Expr = NegativeInfinity() if low is None else x0 + Integer(low)*p
        end: Expr = oo if high is None else x0 + Integer(high + 1)*p
        if _covers_period(part, period):
            pieces.append(interval(start, end, low is None, True))
            continue
        if low is not None and high is not None and high - low < _MAX_LISTED:
            for k in range(low, high + 1):
                moved = _translated(part, x0 + Integer(k)*p)
                if moved is None:
                    return None
                pieces.append(moved)
            continue
        condition = _modular_condition(x, part, shift, period)
        if condition is None:
            return None
        base = Reals if low is None and high is None else interval(start, end, low is None, True)
        pieces.append(condition_set(x, condition, base))
    return union(*pieces) if pieces else EmptySet


def _normalized(formula: Boolean, symbols: set[Symbol]) -> Boolean:
    """Each relation as ``lhs - rhs op 0`` with the difference expanded
    (``n`` cancels in ``n > n + s - 1/3``), beside the conditions of
    definition which the difference lost."""
    from sympy_extras.core.logic import not_, or_
    from sympy_extras.solvers.domainrule import lost_conditions
    if isinstance(formula, And):
        return and_(*[_normalized(_boolean(a), symbols) for a in formula.args])
    if isinstance(formula, Or):
        return or_(*[_normalized(_boolean(a), symbols) for a in formula.args])
    if isinstance(formula, Not):
        return not_(_normalized(_boolean(formula.args[0]), symbols))
    if not isinstance(formula, Relational):
        return formula
    difference = expand(as_expr(formula.lhs) - as_expr(formula.rhs))
    return and_(_relation(formula.rel_op, difference, Integer(0)), *lost_conditions(formula, symbols))


def _relation(op: str, lhs: Expr, rhs: Expr) -> Boolean:
    from sympy_extras.core.relational import eq, le, ne
    return {'<': lt, '<=': le, '>': gt, '>=': ge, '==': eq, '!=': ne}[op](lhs, rhs)


def _by_cells(formula: Boolean, x: Symbol, atoms: Sequence[Floor]) -> Optional[Set]:
    lines: list[tuple[Fraction, Fraction]] = []
    for atom in atoms:
        line = _linear(as_expr(atom.args[0]), x)
        if line is None:
            return None
        lines.append(line)
    period = _period([p for p, _ in lines])
    jumps: set[Fraction] = set()
    for p, q in lines:
        # the m with 0 <= (m - q)/p < P: m between q and q + p*P
        ends = sorted([q, q + p*period])
        first = math.ceil(ends[0])
        for m in range(first, math.ceil(ends[1]) + 1):
            point = (m - q)/p
            if 0 <= point < period:
                jumps.add(point)
        if len(jumps) > _MAX_CELLS:
            return None
    ordered = sorted(jumps)
    shift = ordered[0]
    relative = [c - shift for c in ordered]
    n, s = Dummy('n'), Dummy('s', real=True)
    parts: _Parts = []
    for cell in _cells(relative, period):
        at = shift + cell.sample()
        rule: dict[Basic, Basic] = {}
        for atom, (p, q) in zip(atoms, lines):
            k = p*period
            assert k.denominator == 1
            rule[atom] = Integer(math.floor(p*at + q)) + Integer(k.numerator)*n
        there = _boolean(formula._xreplace_evaluated(rule))
        there = _boolean(there._xreplace_evaluated({x: _fraction(shift) + _fraction(period)*n + s}))
        there = _normalized(there, {n, s})
        found = _cell_parts(there, cell, n, s)
        if found is None:
            return None
        parts.extend(found)
    return _assembled(x, parts, shift, period)


def _slope_and_offset(g: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(p, q)`` with ``g = p*x + q``, ``p`` a real number other than 0
    and ``q`` a real number."""
    p = diff(g, x)
    if p.free_symbols or p.is_real is not True or p.is_zero is not False:
        return None
    q = expand(g - p*x)
    if q.free_symbols or q.is_real is not True:
        return None
    return p, q


def _scaled_set(found: Set, factor: Expr, t: Symbol, x: Symbol) -> Optional[Set]:
    """``factor*found`` (``factor`` positive) in ``x`` for a set in ``t``:
    unions of intervals and points, and periodic condition sets
    ``Contains(Mod(t, P), S)`` on an interval, whose residue is
    ``Mod(x, factor*P)`` in ``factor*S`` (``Mod(c*t, c*P)`` is
    ``c*Mod(t, P)`` for ``c > 0``); ``None`` for another set."""
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import RealsClass
    if isinstance(found, (EmptySetClass, RealsClass)):
        return found
    if isinstance(found, Interval):
        # (expanded: 2*pi*(1/(2*pi) + 1/2) was an end of the residues of Mod(x + pi, 2*pi) < 1)
        return interval(expand(found.start*factor), expand(found.end*factor), found.left_open, found.right_open)
    if isinstance(found, FiniteSet):
        return finite_set(*[expand(e*factor) for e in found.elements])
    if isinstance(found, Union):
        parts = [_scaled_set(_set(a), factor, t, x) for a in found.args]
        if any(p is None for p in parts):
            return None
        return union(*[p for p in parts if p is not None])
    if isinstance(found, ConditionSet) and found.sym == t:
        condition = found.condition
        if not isinstance(condition, Contains) or not isinstance(condition.args[0], Mod) \
                or condition.args[0].args[0] != t or not isinstance(condition.args[1], Set):
            return None
        residues = _scaled_set(condition.args[1], factor, t, x)
        base = _scaled_set(found.base_set, factor, t, x)
        if residues is None or base is None:
            return None
        return condition_set(x, Contains(Mod(x, as_expr(condition.args[0].args[1])*factor), residues), base)
    return None


def _by_scaled_cells(formula: Boolean, x: Symbol, atoms: Sequence[Floor]) -> Optional[Set]:
    """Floors of linear arguments ``p_i*x + q_i`` whose slopes are rational
    multiples of one real number ``c`` (``frac(pi*x)``, ``Mod(x, pi)``, whose
    slope is ``1/pi``) and whose offsets are rational: solved in ``t =
    |c|*x``, where the slopes are rational, and the solutions scaled back
    by ``1/|c|``."""
    lines: list[tuple[Expr, Expr]] = []
    for atom in atoms:
        line = _slope_and_offset(as_expr(atom.args[0]), x)
        if line is None:
            return None
        lines.append(line)
    c = lines[0][0]
    if c.is_negative is True:
        c = -c
    if c.is_positive is not True or isinstance(c, Rational):
        return None
    for p, q in lines:
        if not isinstance(p/c, Rational) or not isinstance(q, Rational):
            return None
    t = Dummy('t', real=True)
    scaled = _boolean(formula._xreplace_evaluated({x: t/c}))
    if scaled.free_symbols != {t}:
        return None
    found = solve_floor_relations(scaled, t)
    return None if found is None else _scaled_set(found, 1/c, t, x)


def _by_translated_cells(formula: Boolean, x: Symbol, atoms: Sequence[Floor]) -> Optional[Set]:
    """Floors of linear arguments ``p_i*x + q_i`` with offsets which are
    not all rational but become so, the slopes kept, when ``x`` is
    translated by ``d = q_0/p_0`` (``Mod(x + 1, pi)``, whose floor is
    ``floor((x + 1)/pi)``): solved in ``y = x + d`` by the methods
    above, and the solutions translated back, a periodic part
    ``Contains(Mod(y, P), S)`` as ``Contains(Mod(x, P), S - d)`` with
    ``S - d`` brought back into ``[0, P)``: ``Mod(x + 1, pi) < 1`` is
    ``Contains(Mod(x, pi), Interval.Ropen(pi - 1, pi))`` (batch 40, task
    B40S; it was left unsolved)."""
    lines: list[tuple[Expr, Expr]] = []
    for atom in atoms:
        line = _slope_and_offset(as_expr(atom.args[0]), x)
        if line is None:
            return None
        lines.append(line)
    if all(isinstance(q, Rational) for _, q in lines):
        return None
    d = lines[0][1]/lines[0][0]
    for p, q in lines:
        if not isinstance(expand(q - p*d), Rational):
            return None
    y = Dummy('y', real=True)
    moved = _boolean(formula._xreplace_evaluated({x: y - d}))
    if moved.free_symbols != {y}:
        return None
    found = solve_floor_relations(moved, y)
    return None if found is None else _translated_set(found, -d, y, x)


def _translated_set(found: Set, shift: Expr, y: Symbol, x: Symbol) -> Optional[Set]:
    """``found + shift`` in ``x`` for a set in ``y``: unions of intervals
    and points, and periodic condition sets ``Contains(Mod(y, P), S)`` on
    an interval, ``Mod(x, P)`` then in ``S + shift`` brought back into
    ``[0, P)``; ``None`` for another set, or when a remainder is not
    decided."""
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import RealsClass
    if isinstance(found, (EmptySetClass, RealsClass)):
        return found
    if isinstance(found, (Interval, FiniteSet)):
        return _translated(found, shift)
    if isinstance(found, Union):
        parts = [_translated_set(_set(a), shift, y, x) for a in found.args]
        if any(p is None for p in parts):
            return None
        return union(*[p for p in parts if p is not None])
    if isinstance(found, ConditionSet) and found.sym == y:
        condition = found.condition
        if not isinstance(condition, Contains) or not isinstance(condition.args[0], Mod) \
                or condition.args[0].args[0] != y or not isinstance(condition.args[1], Set):
            return None
        period = as_expr(condition.args[0].args[1])
        turns = floor(shift/period)
        base = _translated_set(found.base_set, shift, y, x)
        if not isinstance(turns, Integer) or period.is_positive is not True or base is None:
            return None
        inside_shift = expand(shift - turns*period)
        moved = _translated(condition.args[1], inside_shift)
        back = _translated(condition.args[1], expand(inside_shift - period))
        if moved is None or back is None:
            return None
        window = Interval(Integer(0), period, False, True)
        inside = union(intersection(moved, window), intersection(back, window))
        if inside == window:
            return base
        if isinstance(inside, EmptySetClass):
            return EmptySet
        return condition_set(x, Contains(Mod(x, period), inside), base)
    return None


def _as_relation_in(relation: Relational, atom: Expr, x: Symbol) -> Optional[tuple[str, Expr]]:
    """``(op, v)`` with the relation equivalent to ``atom op v``: its
    difference is ``c*atom + d`` with ``c`` a number of known sign and
    ``d`` free of ``x`` (``op`` reversed for a negative ``c``)."""
    n = Dummy('n')
    difference = as_expr(expand(relation.lhs - relation.rhs)._xreplace_evaluated({atom: n}))
    if difference.has(x):
        return None
    c = diff(difference, n)
    if c.free_symbols or c.is_positive is not True and c.is_negative is not True:
        return None
    v = expand(-(difference - c*n)/c)
    if v.has(n) or v.is_real is not True:
        return None
    reversed_op = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}
    return (relation.rel_op if c.is_positive is True else reversed_op[relation.rel_op]), v


def _parametric_explicit(found: Set) -> bool:
    """Whether every condition set of ``found`` is periodic or has a
    condition on the parameters only."""
    from sympy_extras.sets.conditionset import ConditionSet
    for c in found.atoms(ConditionSet):
        assert isinstance(c, ConditionSet)
        if c.sym in c.condition.free_symbols and not any(
                m.args[0] == c.sym for m in c.condition.atoms(Mod)):
            return False
    return True


def _parametric_floor(relation: Relational, x: Symbol, atom: TUnion[Floor, Ceiling]) -> Optional[Set]:
    """``floor(g(x)) op v`` with ``v`` a real expression in the parameters:
    ``g >= floor(v) + 1`` for ``>``, ``g >= ceiling(v)`` for ``>=``, ``g <
    ceiling(v)`` for ``<``, ``g < floor(v) + 1`` for ``<=`` and ``v`` an
    integer with ``v <= g < v + 1`` for ``==``; ``ceiling(g(x)) op v``
    likewise (``g > floor(v)`` for ``>``, ..., ``v - 1 < g <= v`` for
    ``==``). For ``!=`` (``g`` defined on the whole line only): every
    ``x`` when ``v`` is not an integer, the complement of the case ``==``
    when it is."""
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.core.logic import not_, or_
    from sympy_extras.core.relational import le
    from sympy_extras.functions.elementary.integers import ceiling
    from sympy_extras.solvers.domainrule import defined_where
    found = _as_relation_in(relation, atom, x)
    if found is None:
        return None
    op, v = found
    g = as_expr(atom.args[0])
    rule: dict[str, Boolean]
    if isinstance(atom, Floor):
        rule = {'>': ge(g, floor(v) + 1), '>=': ge(g, ceiling(v)), '<': lt(g, ceiling(v)),
                '<=': lt(g, floor(v) + 1), '==': and_(ge(g, v), lt(g, v + 1)), '!=': or_(lt(g, v), ge(g, v + 1))}
    else:
        rule = {'>': gt(g, floor(v)), '>=': gt(g, ceiling(v) - 1), '<': le(g, ceiling(v) - 1),
                '<=': le(g, floor(v)), '==': and_(gt(g, v - 1), le(g, v)), '!=': or_(le(g, v - 1), gt(g, v))}
    if op == '!=' and defined_where(g, {x}):
        return None
    try:
        solved = solve(rule[op], x, domain=Reals)
    except (NotImplementedError, ValueError, TypeError):
        return None
    if not _parametric_explicit(solved):
        return None
    integer = Contains(v, Integers)
    if op == '==':
        return condition_set(x, integer, solved)
    if op == '!=':
        return union(condition_set(x, not_(integer), Reals), condition_set(x, integer, solved))
    return solved


def _parametric_residue(relation: Relational, x: Symbol, atom: Expr) -> Optional[Set]:
    """``frac(x) op v`` or ``Mod(x, P) op v`` (``P`` a positive constant)
    with ``v`` a real expression in the parameters: the residue ``t`` of
    ``x`` modulo ``P`` (``P = 1`` for ``frac``) solved in ``[0, P)`` with
    its cases on the parameters, each case ``Contains(Mod(x, P), T)``."""
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets.conditionset import ConditionSet
    period: Expr
    if isinstance(atom, Frac) and atom.args[0] == x:
        period = Integer(1)
    elif isinstance(atom, Mod) and atom.args[0] == x and not as_expr(atom.args[1]).free_symbols \
            and as_expr(atom.args[1]).is_positive is True:
        period = as_expr(atom.args[1])
    else:
        return None
    found = _as_relation_in(relation, atom, x)
    if found is None:
        return None
    op, v = found
    t = Dummy('t', real=True)
    try:
        residues = solve(and_(_relation(op, t, v), ge(t, Integer(0)), lt(t, period)), t, domain=Reals)
    except (NotImplementedError, ValueError, TypeError):
        return None
    window = Interval(Integer(0), period, False, True)
    pieces: list[Set] = []
    for piece in (residues.args if isinstance(residues, Union) else (residues,)):
        condition: Boolean = true
        part = _set(piece)
        if isinstance(part, ConditionSet):
            if part.sym != t or part.condition.has(t):
                return None
            condition, part = part.condition, part.base_set
        if part.has(t) or not isinstance(part, (EmptySetClass, FiniteSet, Interval, Union)):
            return None
        if isinstance(part, EmptySetClass):
            continue
        if part != window:
            condition = and_(condition, Contains(Mod(x, period), part))
        pieces.append(condition_set(x, condition, Reals))
    return union(*pieces) if pieces else EmptySet


def _parametric(formula: Boolean, x: Symbol) -> Optional[Set]:
    """A relation with one rounding function of ``x`` and real parameters
    (see :func:`_parametric_floor` and :func:`_parametric_residue`)."""
    if not isinstance(formula, Relational) or any(s.is_real is not True for s in formula.free_symbols - {x}):
        return None
    atoms = [a for a in formula.atoms(*_ROUNDING) if a.has(x)]
    if len(atoms) != 1:
        return None
    atom = as_expr(atoms[0])
    if any(a.has(x) for a in atom.args[1:]) or any(a.has(*_ROUNDING) for a in atom.args):
        return None
    if isinstance(atom, (Floor, Ceiling)):
        return _parametric_floor(formula, x, atom)
    return _parametric_residue(formula, x, atom)


def solve_floor_relations(formula: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a formula in one unknown ``x`` with
    ``floor``, ``ceiling``, ``frac`` or ``Mod`` of it, ``None`` when the
    formula has none of them, has parameters which are not real or more
    than one rounding function besides them, or is not solved (see the
    module docstring for the methods).

    Periodic solutions are written with the remainder, as the periodic
    inequalities of :func:`~sympy_extras.assumptions.solve.solve` are
    (``Contains(Mod(x, 2*pi), ...)`` for ``sin(x) > 1/2``).

    >>> from sympy_extras.core import Rational, Symbol, Eq, Mod
    >>> from sympy_extras.functions import ceiling, floor, frac, log
    >>> from sympy_extras.solvers.inequalities_floor import solve_floor_relations
    >>> x = Symbol('x', real=True)
    >>> solve_floor_relations(floor(x)**2 - 3*floor(x) + 2 <= 0, x)
    Interval.Ropen(1, 3)
    >>> solve_floor_relations(Eq(floor(log(x)), 0), x)
    Interval.Ropen(1, E)
    >>> solve_floor_relations(x - floor(x) < Rational(1, 2), x)
    ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0, 1/2)), Reals)
    >>> solve_floor_relations(Mod(x, 3) < 1, x)
    ConditionSet(x, Contains(Mod(x, 3), Interval.Ropen(0, 1)), Reals)
    >>> solve_floor_relations(floor(x) > x/2, x)
    Interval(1, oo)
    >>> solve_floor_relations(frac(2*x) >= Rational(1, 2), x)
    ConditionSet(x, Contains(Mod(x, 1/2), Interval.Ropen(1/4, 1/2)), Reals)

    Slopes which are rational multiples of one real number, a floor of a
    periodic function, and one rounding function with real parameters:

    >>> from sympy_extras.core import pi
    >>> from sympy_extras.functions import sin
    >>> solve_floor_relations(Mod(x, pi) < 1, x)
    ConditionSet(x, Contains(Mod(x, pi), Interval.Ropen(0, 1)), Reals)
    >>> solve_floor_relations(Eq(floor(sin(x)), 0), x)
    ConditionSet(x, Contains(Mod(x, 2*pi), Union(Interval.Ropen(0, pi/2), Interval.Lopen(pi/2, pi))), Reals)
    >>> a = Symbol('a', real=True)
    >>> solve_floor_relations(floor(x) > a, x), solve_floor_relations(Eq(floor(x), a), x)
    (Interval(floor(a) + 1, oo), ConditionSet(x, Contains(a, Integers), Interval.Ropen(a, a + 1)))
    >>> solve_floor_relations(frac(x) < a, x)  # doctest: +NORMALIZE_WHITESPACE
    Union(ConditionSet(x, (a > 0) & (a < 1) & Contains(Mod(x, 1), Interval.Ropen(0, a)), Reals),
          ConditionSet(x, a >= 1, Reals))
    """
    if not formula.atoms(*_ROUNDING) or x not in formula.free_symbols or not _relations_only(formula):
        return None
    if formula.free_symbols != {x}:
        return _parametric(formula, x)
    normalized = _with_floors(formula, x)
    if normalized is None:
        return None
    atoms = _floors_of(normalized, x)
    if not atoms:
        return None
    if len(atoms) == 1:
        found = _by_one_floor(normalized, x, atoms[0])
        if found is not None:
            return found
    found = _by_cells(normalized, x, atoms)
    if found is None:
        found = _by_scaled_cells(normalized, x, atoms)
    if found is None:
        found = _by_translated_cells(normalized, x, atoms)
    return found

