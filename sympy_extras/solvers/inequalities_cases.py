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

:func:`solve_by_constant_pieces` solves a relation ``f(x) op 0`` whose
side ``f`` has the derivative zero (as a rational function of its atoms):
``f`` is constant on each interval of its domain where it is continuous,
which it is on the whole of its domain when it is built from functions
continuous where they are defined (no ``floor``, ``sign``, ``acot``, which
jumps at 0 though defined there), so the relation holds on a whole
interval of the domain or nowhere on it, decided at one rational point.
``atan(x) + atan(1/x) > 0`` is ``x > 0``.

:func:`solve_by_disjuncts` solves a disjunction disjunct by disjunct,
the union intersected with the set where every side is defined.

:func:`solve_by_conjuncts` solves a conjunction which
:func:`~sympy_extras.assumptions.solve.solve` leaves unsolved as a whole
(``(exp(x) > x) & (exp(x) < 2)``, ``(x > 0) & (sin(x) > 0)``) conjunct
by conjunct: the conjuncts whose solutions are unions of intervals and
points are intersected into a region, and the periodic ones are solved
together over that region, tiled explicitly over a few periods or
written with the residue ``Mod(x, T)`` on it. A conjunction holds where
each conjunct holds (a conjunct which is not defined at a point is false
there, as the whole formula is), so the intersection is exact. The
disjuncts of the ``Max``/``Min`` cases go through it when ``solve``
leaves them, so that ``Max(x, exp(x)) < 2`` is ``(-oo, log(2))`` and
``Min(x, sin(x)) > 0`` is the positive part of the periodic set of
``sin(x) > 0``.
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

__all__ = ['solve_by_cases_of_extrema', 'solve_by_constant_pieces', 'solve_by_conjuncts', 'solve_by_disjuncts']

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
    if formula.free_symbols != {x} or _innermost(formula, x) is None:
        return None
    disjuncts = _disjuncts(formula, x)
    if disjuncts is None:
        return None
    pieces: list[Set] = []
    for d in disjuncts:
        found = _explicit(d, x)
        if found is None:
            # (solve leaves (exp(x) > x) & (exp(x) < 2) as a ConditionSet of the first conjunct: conjunct by conjunct)
            found = solve_by_conjuncts(d, x)
        if found is None:
            return None
        pieces.append(found)
    return _joined(union(*pieces), x)


def _explicit(formula: Boolean, x: Symbol, assumptions: Optional[Boolean] = None) -> Optional[Set]:
    """The solutions by :func:`~sympy_extras.assumptions.solve.solve`
    when they are explicit (unions of intervals and points, periodic
    condition sets ``Contains(Mod(x, T), S)``), ``None`` otherwise."""
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets.conditionset import ConditionSet
    try:
        found = solve(formula, x, assumptions, domain=Reals)
    except (NotImplementedError, ValueError, TypeError):
        return None
    if found.has(ConditionSet) and not _periodic(found):
        return None
    return found


#: the conjunctions being solved by :func:`solve_by_conjuncts` (a periodic part solved over the region of the
#: others comes back to it through the hook of ``solve``, with the region among its facts)
_ACTIVE: set[Boolean] = set()

#: the most conjuncts solved one by one
_MAX_CONJUNCTS = 8


def _plain(s: Set) -> bool:
    """Whether ``s`` is a union of intervals and finite sets."""
    from sympy_extras.sets.sets import EmptySetClass, FiniteSet, Interval, RealsClass
    from sympy_extras.sets.sets import Union as SetUnion
    if isinstance(s, (EmptySetClass, FiniteSet, Interval, RealsClass)):
        return True
    return isinstance(s, SetUnion) and all(isinstance(a, Set) and _plain(a) for a in s.args)


def solve_by_conjuncts(formula: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a conjunction in one unknown, conjunct by
    conjunct: the conjuncts solved by unions of intervals and points are
    intersected into a region, the periodic ones solved together over it
    (:func:`~sympy_extras.assumptions.solve.solve` with the region as an
    assumption). ``None`` for another formula, with parameters, or when
    a conjunct is not solved.

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.core.logic import and_
    >>> from sympy_extras.functions import exp, sin
    >>> from sympy_extras.solvers.inequalities_cases import solve_by_conjuncts
    >>> x = Symbol('x', real=True)
    >>> solve_by_conjuncts(and_(exp(x) > x, exp(x) < 2), x)
    Interval.open(-oo, log(2))
    >>> solve_by_conjuncts(and_(x > 0, sin(x) > 0), x)
    ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi)), Interval.open(0, oo))
    >>> solve_by_conjuncts(and_(x > -1, x < 7, sin(x) > Rational(1, 2)), x)
    Union(Interval.open(pi/6, 5*pi/6), Interval.open(13*pi/6, 7))
    """
    from sympy_extras.core.logic import And
    from sympy_extras.sets.sets import EmptySetClass, intersection
    if not isinstance(formula, And) or formula.free_symbols != {x} or len(formula.args) > _MAX_CONJUNCTS \
            or formula in _ACTIVE:
        return None
    _ACTIVE.add(formula)
    try:
        region: Set = Reals
        periodic: list[tuple[Boolean, Set]] = []
        for c in formula.args:
            conjunct = _boolean(c)
            found = _explicit(conjunct, x)
            if found is None:
                return None
            if _plain(found):
                region = intersection(region, found)
                if isinstance(region, EmptySetClass):
                    return region
            elif _residue_condition(found, x) is not None:
                periodic.append((conjunct, found))
            else:
                # (an ImageSet of an equation, sets of other forms: left to solve)
                return None
        if not periodic:
            return region if _plain(region) else None
        if not _plain(region):
            return None
        together = _explicit(and_(*[c for c, _ in periodic]), x, None if region == Reals else region.as_relational(x))
        if together is not None:
            return together if _within(together, region) else intersection(together, region)
        # (periods which solve does not combine, 2*pi and 1: the conditions on the residues side by side)
        residues: list[Boolean] = []
        for _, found in periodic:
            residue = _residue_condition(found, x)
            if residue is None:
                return None
            residues.append(residue)
        from sympy_extras.sets.conditionset import condition_set
        return condition_set(x, and_(*residues), region)
    finally:
        _ACTIVE.discard(formula)


def solve_by_disjuncts(formula: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a disjunction in one unknown, disjunct by
    disjunct, where :func:`~sympy_extras.assumptions.solve.solve` leaves a
    disjunct unsolved inside the union (``(x < 0) | (sin(x) > 1/2)``): the
    union of the solutions of the disjuncts, when they are all defined on
    the same set (so that the domain rules agree, docs/conventions.md, "A
    disjunction with an undefined part"). ``None`` for another formula,
    or when a disjunct is not solved.

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.core.logic import or_
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.solvers.inequalities_cases import solve_by_disjuncts
    >>> x = Symbol('x', real=True)
    >>> solve_by_disjuncts(or_(x < 0, sin(x) > Rational(1, 2)), x)
    Union(ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(pi/6, 5*pi/6)), Reals), Interval.open(-oo, 0))
    """
    from sympy_extras.core.logic import Or
    from sympy_extras.core.relational import Relational
    from sympy_extras.solvers.domainrule import defined_where
    if not isinstance(formula, Or) or formula.free_symbols != {x} or len(formula.args) > _MAX_CONJUNCTS:
        return None
    domains: list[set[Boolean]] = []
    for d in formula.args:
        conditions: set[Boolean] = set()
        for relation in d.atoms(Relational):
            assert isinstance(relation, Relational)
            conditions.update(defined_where(as_expr(relation.lhs), {x}) + defined_where(as_expr(relation.rhs), {x}))
        domains.append(conditions)
    if any(c != domains[0] for c in domains):
        return None
    parts: list[Set] = []
    for d in formula.args:
        found = _explicit(_boolean(d), x)
        if found is None:
            return None
        parts.append(found)
    return _joined(union(*parts), x)


def _within(s: Set, region: Set) -> bool:
    """Whether ``s`` is known to lie in ``region``: its intervals and
    points, and the base sets of its condition sets."""
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import RealsClass
    from sympy_extras.sets.sets import Union as SetUnion
    if isinstance(region, RealsClass):
        return True
    if isinstance(s, SetUnion):
        return all(isinstance(a, Set) and _within(a, region) for a in s.args)
    if isinstance(s, ConditionSet):
        return _within(s.base_set, region)
    return s.is_subset(region) is True


def _residue_condition(s: Set, x: Symbol) -> Optional[Boolean]:
    """The condition ``Contains(Mod(x, T), S)`` of a periodic set
    ``ConditionSet(x, Contains(Mod(x, T), S), Reals)``."""
    from sympy_extras.core.mod import Mod
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import Contains, RealsClass
    if not isinstance(s, ConditionSet) or s.sym != x or not isinstance(s.base_set, RealsClass):
        return None
    condition = s.condition
    if not isinstance(condition, Contains) or not isinstance(condition.args[0], Mod) or condition.args[0].args[0] != x:
        return None
    return condition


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


def _continuous_where_defined(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is built from functions which are continuous on the
    set where :func:`~sympy_extras.solvers.domainrule.defined_where` says
    they are defined, by sums, products, powers with a constant exponent
    or a positive constant base."""
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.elementary.complexes import Abs
    from sympy_extras.functions.elementary.exponential import Exp, Log
    from sympy_extras.functions.elementary.hyperbolic import Acosh, Asinh, Atanh, Cosh, Sinh, Tanh
    from sympy_extras.functions.elementary.trigonometric import Acos, Asin, Atan, Cos, Sin
    if not e.has(x) or e == x:
        return True
    if isinstance(e, (Add, Mul)):
        return all(_continuous_where_defined(as_expr(a), x) for a in e.args)
    if isinstance(e, Pow):
        if e.exp.has(x) and not (not e.base.has(x) and e.base.is_positive is True):
            return False
        return _continuous_where_defined(e.base, x) and _continuous_where_defined(e.exp, x)
    # (not tan: its domain is no finite union of intervals)
    if isinstance(e, (Exp, Log, Abs, Sin, Cos, Asin, Acos, Atan, Sinh, Cosh, Tanh, Asinh, Acosh, Atanh)):
        return all(_continuous_where_defined(as_expr(a), x) for a in e.args)
    return False


def _inside(part: Set) -> Optional[Expr]:
    """A rational point inside an interval with constant ends."""
    from fractions import Fraction
    from sympy_extras.core.logic import true
    from sympy_extras.core.numbers import Integer, NegativeInfinity, Rational
    from sympy_extras.core.numbers import Infinity
    from sympy_extras.sets.sets import Interval
    from .inequalities_integers import _approximate
    if not isinstance(part, Interval):
        return None
    low = None if isinstance(part.start, NegativeInfinity) else _approximate(part.start)
    high = None if isinstance(part.end, Infinity) else _approximate(part.end)
    if (low is None and not isinstance(part.start, NegativeInfinity)) or \
            (high is None and not isinstance(part.end, Infinity)):
        return None
    candidates: list[Expr] = []
    if low is None and high is None:
        candidates.append(Integer(0))
    elif low is None:
        assert high is not None
        candidates.append(Integer(int(high) - 2))
    elif high is None:
        candidates.append(Integer(int(low) + 2))
    else:
        for denominator in (2, 10, 1000, 10**6, 10**12):
            f = Fraction((low + high)/2).limit_denominator(denominator)
            candidates.append(Rational(f.numerator, f.denominator))
    for c in candidates:
        if part.contains(c) is true:
            return c
    return None


def _sign_at(f: Expr, x: Symbol, point: Expr) -> Optional[int]:
    from sympy_extras._numeric import proved_zero
    from sympy_extras.core.numbers import Integer
    from .inequalities_integers import _approximate
    value = as_expr(f._xreplace_evaluated({x: point}))
    if value == Integer(0) or proved_zero(value):
        return 0
    approximate = _approximate(value)
    if approximate is None or abs(approximate) < 1e-25:
        return None
    return 1 if approximate > 0 else -1


def _holds(op: str, sign: int) -> bool:
    return {'<': sign < 0, '<=': sign <= 0, '>': sign > 0, '>=': sign >= 0, '==': sign == 0, '!=': sign != 0}[op]


def solve_by_constant_pieces(formula: Boolean, x: Symbol) -> Optional[Set]:
    """The real solutions of a relation ``f op g`` in one unknown when
    ``f - g`` is constant on each interval of its domain (its derivative
    is zero as a rational function, and its functions are continuous
    where they are defined); ``None`` otherwise, or when the domain is
    not a finite union of intervals and points, or a sign is not decided.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import asin, acos, atan
    >>> from sympy_extras.solvers.inequalities_cases import solve_by_constant_pieces
    >>> x = Symbol('x', real=True)
    >>> solve_by_constant_pieces(atan(x) + atan(1/x) > 0, x)
    Interval.open(0, oo)
    >>> solve_by_constant_pieces(asin(x) + acos(x) >= 1, x)
    Interval(-1, 1)
    """
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.core.function import diff
    from sympy_extras.core.relational import Relational
    from sympy_extras.polys.polytools import cancel
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.sets.sets import FiniteSet, Interval
    from sympy_extras.sets.sets import Union as SetUnion
    from sympy_extras.solvers.domainrule import defined_where
    if not isinstance(formula, Relational) or formula.free_symbols != {x}:
        return None
    f = formula.lhs - formula.rhs
    if not f.has(x) or not _continuous_where_defined(f, x):
        return None
    try:
        if cancel(together(diff(f, x))) != 0:
            return None
        domain = solve(and_(*defined_where(f, {x})), x, domain=Reals)
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return None
    parts = [a for a in domain.args] if isinstance(domain, SetUnion) else [domain]
    kept: list[Set] = []
    for part in parts:
        if isinstance(part, FiniteSet):
            points = [as_expr(p) for p in part.args]
            signs = [_sign_at(f, x, p) for p in points]
            if any(sign is None for sign in signs):
                return None
            kept.extend(FiniteSet(p) for p, sign in zip(points, signs) if sign is not None
                        and _holds(formula.rel_op, sign))
            continue
        if not isinstance(part, Interval):
            return None
        point = _inside(part)
        if point is None:
            return None
        sign = _sign_at(f, x, point)
        if sign is None:
            return None
        if _holds(formula.rel_op, sign):
            kept.append(part)
    return union(*kept)
