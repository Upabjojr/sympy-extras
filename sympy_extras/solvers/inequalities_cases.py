"""A formula in one real unknown with ``Max`` or ``Min`` of it, solved case by case.

``Max(u1, ..., uk)`` is ``ui`` where ``ui`` is the first of the largest
arguments: ``ui > uj`` for the arguments before it and ``ui >= uj`` for
those after it (``Min`` likewise with the smallest), and these cases
cover the real line where the arguments are defined, without
overlapping. The formula is the disjunction of ``case & formula[Max ->
ui]``, each disjunct solved by :func:`~sympy_extras.assumptions.solve.solve`
(rational ones by the cylindrical decomposition, periodic ones over a
period), and the solutions are their union. The kernel reduction of
:mod:`~sympy_extras.solvers.transcendental` splits such functions
likewise, but needs each region to be polynomial; here a region may be
rational (``x >= 1/x``) or periodic (``sin(x) >= cos(x)``).

Each disjunct is equivalent to the formula on its case (the arguments
are defined wherever ``Max`` is, and the cases need nothing else), so
the union is exact; a disjunct which is not solved makes the whole
refused (``None``).
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, and_
from sympy_extras.core.relational import ge, gt, le, lt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.miscellaneous import Max, Min
from sympy_extras.sets.sets import Reals, Set, union

__all__ = ['solve_by_cases_of_extrema']

#: the most disjuncts solved
_MAX_CASES = 16


def _boolean(b: Basic) -> Boolean:
    if not isinstance(b, Boolean):
        raise TypeError('a condition is expected, not %s' % (b,))
    return b


def _innermost(formula: Boolean, x: Symbol) -> Optional[Expr]:
    found = [as_expr(a) for a in formula.atoms(Max, Min) if a.has(x)]
    for a in sorted(found, key=str):
        if not any(o != a and a.has(o) for o in found):
            return a
    return None


def _cases(atom: Expr) -> list[tuple[Boolean, Expr]]:
    arguments = [as_expr(a) for a in atom.args]
    largest = isinstance(atom, Max)
    cases: list[tuple[Boolean, Expr]] = []
    for i, u in enumerate(arguments):
        before = [(gt(u, v) if largest else lt(u, v)) for v in arguments[:i]]
        after = [(ge(u, v) if largest else le(u, v)) for v in arguments[i + 1:]]
        cases.append((and_(*before, *after), u))
    return cases


def _disjuncts(formula: Boolean, x: Symbol) -> Optional[list[Boolean]]:
    """The formula as disjuncts without ``Max`` and ``Min`` of ``x``."""
    pending: list[Boolean] = [formula]
    done: list[Boolean] = []
    while pending:
        current = pending.pop()
        atom = _innermost(current, x)
        if atom is None:
            done.append(current)
            continue
        for condition, value in _cases(atom):
            pending.append(and_(condition, _boolean(current._xreplace_evaluated({atom: value}))))
        if len(pending) + len(done) > _MAX_CASES:
            return None
    return done


def solve_by_cases_of_extrema(formula: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a formula in one unknown with ``Max`` or
    ``Min`` of it, case by case; ``None`` without them, with parameters,
    or when a case is not solved.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import Max, Min, cos, sin
    >>> from sympy_extras.solvers.inequalities_cases import solve_by_cases_of_extrema
    >>> x = Symbol('x', real=True)
    >>> solve_by_cases_of_extrema(Max(x, 1/x) > 2, x)
    Union(Interval.open(0, 1/2), Interval.open(2, oo))
    >>> solve_by_cases_of_extrema(Min(sin(x), cos(x)) > 0, x)
    ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi/2)), Reals)
    """
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets.conditionset import ConditionSet
    if formula.free_symbols != {x} or _innermost(formula, x) is None:
        return None
    disjuncts = _disjuncts(formula, x)
    if disjuncts is None:
        return None
    pieces: list[Set] = []
    for d in disjuncts:
        try:
            found = solve(d, x, domain=Reals)
        except (NotImplementedError, ValueError, TypeError):
            return None
        if found.has(ConditionSet) and not _periodic(found):
            return None
        pieces.append(found)
    return _joined(union(*pieces), x)


def _periodic(s: Set) -> bool:
    """Whether every condition set of ``s`` is a periodic one,
    ``Contains(Mod(x, T), ...)`` over the reals."""
    from sympy_extras.core.mod import Mod
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import Union as SetUnion
    if isinstance(s, SetUnion):
        return all(isinstance(a, Set) and _periodic(a) for a in s.args)
    if isinstance(s, ConditionSet):
        return s.condition.has(Mod)
    return True


def _joined(s: Set, x: Symbol) -> Set:
    """The periodic parts ``ConditionSet(x, Contains(Mod(x, T), S),
    Reals)`` of a union with the same period ``T`` as one, their sets
    ``S`` joined."""
    from sympy_extras.core.mod import Mod
    from sympy_extras.sets.conditionset import ConditionSet, condition_set
    from sympy_extras.sets.sets import Contains, RealsClass
    from sympy_extras.sets.sets import Union as SetUnion
    if not isinstance(s, SetUnion):
        return s
    by_period: dict[Expr, list[Set]] = {}
    others: list[Set] = []
    for part in s.args:
        assert isinstance(part, Set)
        condition = part.condition if isinstance(part, ConditionSet) else None
        if isinstance(part, ConditionSet) and isinstance(part.base_set, RealsClass) and part.sym == x \
                and isinstance(condition, Contains) and isinstance(condition.args[0], Mod) \
                and condition.args[0].args[0] == x and isinstance(condition.args[1], Set):
            by_period.setdefault(as_expr(condition.args[0].args[1]), []).append(condition.args[1])
        else:
            others.append(part)
    joined = [condition_set(x, Contains(Mod(x, period), union(*sets)), Reals) for period, sets in by_period.items()]
    return union(*joined, *others)
