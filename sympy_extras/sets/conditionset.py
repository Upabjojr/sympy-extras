"""Sets of the elements of a set satisfying a condition on the typed core:
:class:`ConditionSet` (unevaluated) and :func:`condition_set`
(evaluated), as SymPy's ``sympy.sets.conditionset``.

The unknown of the condition is a symbol, or a tuple of symbols for a
set of points (``ConditionSet((x, y), x < y, ProductSet(Reals, Reals))``).
:func:`condition_set` applies the rules of SymPy's constructor: a true
condition gives the base set, a false one or an empty base set the empty
set, the elements of a finite base set at which the condition is decided
are sorted out, nested condition sets on the same unknown are merged and
``Contains(x, A)`` as the condition is the intersection with ``A``.
The intersection with a set is the condition set of the intersection
of the base set (SymPy's rule); two condition sets meet in one of both
conditions and, with the same base set, unite in one of either; a set
is subtracted from the base set (the last three are not SymPy's).

Examples
========

>>> from sympy_extras.core import Symbol, Tuple
>>> from sympy_extras.sets import Reals, finite_set, interval
>>> from sympy_extras.sets.conditionset import ConditionSet, condition_set
>>> x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
>>> condition_set(x, x > 0, finite_set(-1, 2, a))
Union(ConditionSet(x, x > 0, {a}), {2})
>>> condition_set(x, x > 0, interval(-1, 1)), condition_set(x, x > 0, finite_set(3))
(ConditionSet(x, x > 0, Interval(-1, 1)), {3})
>>> c = ConditionSet(Tuple(x, y), x < y, Reals)
>>> c, c.sym, c.free_symbols
(ConditionSet((x, y), x < y, Reals), (x, y), set())
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/sets/conditionset.py,
# sympy/sets/handlers/intersection.py (ConditionSet) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the class never evaluates and condition_set holds the
# rules of SymPy's __new__ (no deprecated set conditions, no signature
# check of nested tuples); a tuple unknown only takes points; the
# intersection of two condition sets, the union of two with the same base
# set and the complement of a set in one are original.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Final, Iterable, Mapping, Optional, Union as TUnion

from sympy_extras.core.basic import Basic, NodePrinter, NonRealComparison, ReplacementRule
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanLike, and_, false, or_, to_boolean, true
from sympy_extras.core.symbol import Symbol

from .sets import (Contains, EmptySet, EmptySetClass, FiniteSet, PointSet, ProductSet, Set, SetLike, UniversalSet,
    _may_be_a_tuple, _to_set, finite_set, intersection, point_set, union)

__all__ = ['ConditionSet', 'condition_set']


def _unknowns(sym: Basic) -> tuple[Symbol, ...]:
    """The symbols of the unknown of a condition set: a symbol or a tuple
    of symbols."""
    if isinstance(sym, Symbol):
        return (sym,)
    if isinstance(sym, Tuple) and all(isinstance(s, Symbol) for s in sym.args):
        return tuple(s for s in sym.args if isinstance(s, Symbol))
    raise TypeError('the unknown of a ConditionSet is a symbol or a tuple of symbols, got %s' % (sym,))


# PORTED FROM SYMPY: sympy/sets/conditionset.py:ConditionSet
class ConditionSet(Set):
    """The elements of ``base_set`` at which ``condition`` holds, as a
    condition on ``sym`` (unevaluated: :func:`condition_set` evaluates)."""

    __slots__ = ('_sym', '_condition', '_base_set')

    def __init__(self, sym: Basic, condition: BooleanLike, base_set: Set = UniversalSet) -> None:
        _unknowns(sym)
        self._sym: Final[Basic] = sym
        self._condition: Final[Boolean] = to_boolean(condition)
        self._base_set: Final[Set] = base_set
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._sym, self._condition, self._base_set)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        sym, condition, base_set = args
        if not isinstance(condition, Boolean) or not isinstance(base_set, Set):
            raise TypeError('ConditionSet takes an unknown, a condition and a set')
        return ConditionSet(sym, condition, base_set)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        sym, condition, base_set = args
        if not isinstance(condition, Boolean) or not isinstance(base_set, Set):
            raise TypeError('ConditionSet takes an unknown, a condition and a set')
        return condition_set(sym, condition, base_set)

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # the condition first: a parameter value which makes it false
        # gives the empty set, even when it makes the base set invalid
        # (Interval(-sqrt(a), sqrt(a)) under a >= 0 at a = -1: SymPy
        # rebuilds the base set first and raises, issue #25)
        if self == old:
            return new
        bound = set(self.symbols)
        if old.free_symbols & bound and not (isinstance(new, Symbol) and old in bound and new not in bound
                                             and new not in self.free_symbols):
            # The unknown is bound: it is renamed to a symbol which occurs
            # nowhere in the set, but neither it nor an expression of it is
            # replaced by anything else; only its occurrences in the base
            # set, which is outside of its scope, are (the bugs:
            # ConditionSet(x, x < y, Reals).subs(x, y) was ConditionSet(y,
            # y < y, Reals), and ConditionSet(n, n > 0, Interval(-1,
            # n)).subs(n, 1) kept the n of the interval; sympy/sympy#32183
            # TI7).
            base_set = self._base_set._subs(old, new)
            if base_set is self._base_set:
                return self
            return self._at_values(self._sym, self._condition, base_set)
        safe = self._without_capture(old, new)
        if safe is not self:
            return safe._subs(old, new)
        # (a condition which is an inequality between numbers which are not real there, b < -sqrt(a) of a
        # cylindrical case at a = -1, holds at no value of the unknown: the substitution raised TypeError)
        try:
            condition = self._condition._subs(old, new)
        except NonRealComparison:
            return EmptySet
        if condition is false:
            return EmptySet
        return self._at_values(self._sym._subs(old, new), to_boolean(condition), self._base_set._subs(old, new))

    def _at_values(self, sym: Basic, condition: Boolean, base_set: Basic) -> Basic:
        """The set with values put in: empty where the base set has no
        element with the flags of the unknown any more (``Interval.open(b,
        -4)`` for a positive one, at ``a = -4`` of ``Interval.open(b,
        a)``), of which :func:`condition_set` makes a ``TypeError``."""
        if isinstance(sym, Symbol) and isinstance(base_set, Set) and condition is not true \
                and base_set.contains(sym) is false:
            return EmptySet
        return self._evaluated((sym, condition, base_set))

    def _xreplace_evaluated(self, rule: ReplacementRule) -> Basic:
        if self in rule:
            return rule[self]
        try:
            condition = self._condition._xreplace_evaluated(rule)
        except NonRealComparison:
            return EmptySet
        if condition is false:
            return EmptySet
        return self._at_values(self._sym._xreplace_evaluated(rule), to_boolean(condition),
                               self._base_set._xreplace_evaluated(rule))

    @property
    def sym(self) -> Basic:
        """The unknown: a symbol, or a tuple of symbols."""
        return self._sym

    @property
    def symbols(self) -> tuple[Symbol, ...]:
        """The symbols of the unknown."""
        return _unknowns(self._sym)

    @property
    def bound_symbols(self) -> tuple[Symbol, ...]:
        return self.symbols

    def _rename_bound(self, rule: Mapping[Basic, Basic]) -> Basic:
        # (the base set is outside of the scope of the unknown)
        return self._rebuild((self._sym._xreplace_evaluated(rule), self._condition._xreplace_evaluated(rule),
                              self._base_set))

    def _scopes(self) -> Iterable[tuple[Basic, frozenset[Symbol]]]:
        inside = frozenset(self.symbols)
        return [(self._sym, inside), (self._condition, inside), (self._base_set, frozenset())]

    @property
    def condition(self) -> Boolean:
        return self._condition

    @property
    def base_set(self) -> Set:
        return self._base_set

    # PORTED FROM SYMPY: sympy/sets/conditionset.py:ConditionSet.free_symbols
    @property
    def free_symbols(self) -> set[Symbol]:
        return (self._condition.free_symbols - set(self.symbols)) | self._base_set.free_symbols

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'ConditionSet(%s, %s, %s)' % (printer.doprint(self._sym), printer.doprint(self._condition),
                                             printer.doprint(self._base_set))

    # PORTED FROM SYMPY: sympy/sets/conditionset.py:ConditionSet._contains
    def _contains(self, other: Expr) -> Optional[Boolean]:
        if not isinstance(self._sym, Symbol):
            # an expression is not a point, but a symbol may stand for one
            # of a set of points (not SymPy's, whose ok_sig says false for
            # a symbol too, where its Eq of a tuple and a symbol is
            # undecided)
            points = isinstance(self._base_set, (PointSet, ProductSet))
            return None if points and _may_be_a_tuple(other) else false
        # SymPy's Contains(other, base_set): kept unevaluated unless decided
        decided = self._base_set.contains(other)
        base_cond = decided if decided is true or decided is false else Contains(other, self._base_set)
        if base_cond is false:
            return false
        # (an inequality holds between real numbers: ConditionSet(x, x > 1, Complexes) does not contain
        # I; the substitution raised TypeError here, and SymPy leaves Contains(I, ConditionSet(x, x > 1,
        # Complexes)) unevaluated)
        try:
            holds = _asked_of_numbers(to_boolean(self._condition.subs(self._sym, other)))
        except NonRealComparison:
            return false
        return and_(base_cond, holds)

    # PORTED FROM SYMPY: sympy/sets/conditionset.py:ConditionSet._contains (ok_sig, a tuple)
    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        if not isinstance(self._sym, Tuple) or len(self._sym.args) != len(other.args):
            # an unknown which is a symbol stands for an expression, and a
            # tuple of another length is no element
            return false
        if not all(isinstance(u, Symbol) for u in self._sym.args) \
                or not all(isinstance(c, Expr) for c in other.args):
            return None
        decided = self._base_set.contains(other)
        base_cond = decided if decided is true or decided is false else Contains(other, self._base_set)
        if base_cond is false:
            return false
        at_point: dict[Basic, Basic] = {u: c for u, c in zip(self._sym.args, other.args)}
        try:
            holds = _asked_of_numbers(to_boolean(self._condition._xreplace_evaluated(at_point)))
        except NonRealComparison:
            return false
        return and_(base_cond, holds)

    # PORTED FROM SYMPY: sympy/sets/conditionset.py:ConditionSet.as_relational
    def as_relational(self, x: Expr) -> Boolean:
        if not isinstance(self._sym, Symbol):
            raise TypeError('the condition of a set of points is not a relation of an expression')
        return and_(to_boolean(self._condition.subs(self._sym, x)), self._base_set.contains(x))


def _fuzzy(b: Basic) -> Optional[bool]:
    if b is true:
        return True
    if b is false:
        return False
    return None


def _asked_of_numbers(condition: Boolean) -> Boolean:
    """The condition with the predicates of ``Q`` applied to numbers
    decided (``Q.prime(2)``, which never evaluates by itself): the
    condition of a set at values of its parameters is a truth value
    where the core knows it. SymPy's ``ConditionSet`` keeps
    ``ConditionSet(p, Q.prime(2), {2})``."""
    from sympy_extras.core.assume import AppliedPredicate
    rule: dict[Basic, Basic] = {}
    for atom in condition.atoms(AppliedPredicate):
        if not isinstance(atom, AppliedPredicate) or atom.free_symbols:
            continue
        from sympy_extras.core.ask import ask
        try:
            truth = ask(atom)
        except (TypeError, ValueError, NotImplementedError):
            truth = None
        if truth is not None:
            rule[atom] = to_boolean(truth)
    return to_boolean(condition._xreplace_evaluated(rule)) if rule else condition


def _equations_of_numbers(condition: Boolean) -> Boolean:
    """The condition with its equations and inequations between numbers
    decided by ``Expr.equals`` (exact: a value far from zero, or a
    minimal polynomial), which ``Eq`` never does by itself: the
    condition of a solution set at values of its parameters
    (``Eq(sqrt(x + 3), x)`` at ``x = 1/2 + sqrt(13)/2``)."""
    from sympy_extras.core.numbers import nan, zoo
    from sympy_extras.core.relational import Eq, Ne
    rule: dict[Basic, Basic] = {}
    for atom in condition.atoms(Eq, Ne):
        if not isinstance(atom, (Eq, Ne)) or atom.free_symbols or atom.has(nan, zoo):
            continue
        try:
            equal = atom.lhs.equals(atom.rhs)
        except (TypeError, ValueError, NotImplementedError, ZeroDivisionError):
            equal = None
        if equal is not None:
            rule[atom] = to_boolean(equal if isinstance(atom, Eq) else not equal)
    return to_boolean(condition._xreplace_evaluated(rule)) if rule else condition


def condition_set(sym: TUnion[Basic, tuple[Symbol, ...]], condition: BooleanLike, base_set: SetLike = UniversalSet) -> Set:
    """The elements of ``base_set`` at which ``condition`` holds, evaluated
    as SymPy's ``ConditionSet`` constructor does. The unknown may be a
    Python tuple of symbols and the base set a Python set or frozenset
    (the finite set of its elements), as SymPy converts them (known bugs,
    batch 34: they raised ``TypeError`` and ``AttributeError``); the
    condition is a Boolean, as in SymPy (a bare expression raises
    ``TypeError``).

    The unknown may also be an undefined function applied to arguments,
    ``f(x)``, which SymPy accepts as a symbol-like unknown: it is replaced
    by a dummy symbol named after the function (the class takes symbols
    only; sympy/sympy#32183 TI15, where SymPy's ``contains`` and
    ``as_relational`` raise). A condition with a derivative or an
    unevaluated substitution of the unknown raises ``TypeError``.

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.sets import Reals, condition_set
    >>> x, y = Symbol('x'), Symbol('y')
    >>> condition_set(x, Eq(x**2, 1), {1, 2}), condition_set((x, y), Eq(x, y), {(1, 1), (1, 2)})
    ({1}, {(1, 1)})
    >>> f = Function('f')
    >>> c = condition_set(f(x), f(x) < 1, Reals)
    >>> c, c.contains(0), condition_set(f(x), f(x) < x, {0, 2})
    (ConditionSet(_f, _f < 1, Reals), True, ConditionSet(_f, _f < x, {0, 2}))
    """
    from sympy_extras.core.function import AppliedUndef, Derivative, Subs
    if isinstance(sym, AppliedUndef):
        cond = to_boolean(condition)
        if any(node.has(sym) for node in cond.atoms(Derivative, Subs)):
            raise TypeError('the unknown %s of a ConditionSet is differentiated in the condition %s' % (sym, cond))
        from sympy_extras.core.symbol import Dummy
        unknown = Dummy(sym.name)
        return _condition_set(unknown, to_boolean(cond._xreplace_evaluated({sym: unknown})), _to_set(base_set))
    return _condition_set(Tuple(*sym) if isinstance(sym, tuple) else sym, condition, _to_set(base_set))


# PORTED FROM SYMPY: sympy/sets/conditionset.py:ConditionSet.__new__
def _condition_set(sym: Basic, condition: BooleanLike, base_set: Set) -> Set:
    unknowns = _unknowns(sym)
    if len(set(unknowns)) != len(unknowns):
        raise ValueError('Duplicate symbols detected')
    cond = _asked_of_numbers(to_boolean(condition))
    if cond is true:
        return base_set
    if cond is false:
        return EmptySet
    if isinstance(base_set, EmptySetClass):
        return EmptySet
    if isinstance(sym, Symbol) and base_set.contains(sym) is false:
        raise TypeError('sym `%s` is not in base_set `%s`' % (sym, base_set))
    know: Optional[Set] = None
    base = base_set
    if isinstance(base, FiniteSet) and isinstance(sym, Symbol):
        kept: list[Expr] = []
        undecided: list[Expr] = []
        for e in base.elements:
            try:
                at = to_boolean(cond.subs(sym, e))
                value = _fuzzy(at)
                if value is None and not at.free_symbols:
                    value = _fuzzy(_equations_of_numbers(at))
            except NonRealComparison:
                # (a relation between numbers which are not both real does not hold, as for the points below:
                # ConditionSet(x, asin(x) <= 1/2, {3*pi/4}) raised)
                value = False
            if value is True:
                kept.append(e)
            elif value is None:
                undecided.append(e)
        if not undecided:
            return finite_set(*kept)
        know = finite_set(*kept)
        base = finite_set(*undecided)
    elif isinstance(base, PointSet) and isinstance(sym, Tuple) \
            and all(len(point.args) == len(unknowns) for point in base.points):
        # (the points of a system as well: ConditionSet((x, y), 2 >= x**2, {(0, 1)}) stayed)
        sure: list[Tuple] = []
        open_: list[Tuple] = []
        for point in base.points:
            at_point: dict[Basic, Basic] = {u: value for u, value in zip(unknowns, point.args)}
            try:
                holds = _fuzzy(to_boolean(cond._xreplace_evaluated(at_point)))
            except NonRealComparison:
                holds = False
            if holds is True:
                sure.append(point)
            elif holds is None:
                open_.append(point)
        if not open_:
            return point_set(*sure)
        know = point_set(*sure)
        base = point_set(*open_)
    if isinstance(base, ConditionSet):
        s, c, b = base.sym, base.condition, base.base_set
        inner = set(base.symbols)
        if s == sym:
            cond = and_(cond, c)
            base = b
        elif not (c.free_symbols & set(unknowns)):
            reps: dict[Basic, Basic] = {v: k for k, v in zip(unknowns, base.symbols)}
            cond = and_(cond, to_boolean(c._xreplace_evaluated(reps)))
            base = b
        elif not (cond.free_symbols & inner):
            reps_: dict[Basic, Basic] = {k: v for k, v in zip(unknowns, base.symbols)}
            sym = sym._xreplace_evaluated(reps_)
            cond = and_(to_boolean(cond._xreplace_evaluated(reps_)), c)
            base = b
    if cond is false:
        # (the conditions of nested sets which contradict each other: Eq(c, 0) under Ne(c, 0))
        return EmptySet if know is None else know
    if isinstance(cond, Contains) and sym == cond.args[0]:
        member_of = cond.args[1]
        if isinstance(member_of, Set):
            return intersection(member_of, base)
    rv = ConditionSet(sym, cond, base)
    return rv if know is None else union(know, rv)


# ---------------------------------------------------------------------------
# intersections, unions and complements (the intersection with a set which
# is not a condition set is SymPy's rule; the others are not SymPy's)


def _fresh_unknown(c: ConditionSet) -> Basic:
    """Dummies of the shape of the unknown of ``c``."""
    from sympy_extras.core.symbol import Dummy
    if isinstance(c.sym, Symbol):
        return Dummy(c.sym.name)
    return Tuple(*[Dummy(s.name) for s in c.symbols])


def _renamed(c: ConditionSet, unknown: Basic) -> Boolean:
    """The condition of ``c`` on ``unknown``, of the same shape as its own."""
    rule: dict[Basic, Basic] = {old: new for old, new in zip(c.symbols, _unknowns(unknown))}
    return to_boolean(c.condition._xreplace_evaluated(rule))


def _common_unknown(a: ConditionSet, b: Set) -> Optional[Basic]:
    """An unknown for a condition set made of ``a`` and ``b``: that of
    ``a`` when it is free in neither ``b`` nor the base set of ``a``,
    dummies otherwise; ``None`` when ``b`` is a condition set whose unknown
    has another shape."""
    if isinstance(b, ConditionSet) and len(b.symbols) != len(a.symbols) \
            or isinstance(b, ConditionSet) and isinstance(a.sym, Symbol) != isinstance(b.sym, Symbol):
        return None
    if set(a.symbols) & (b.free_symbols | a.base_set.free_symbols):
        return _fresh_unknown(a)
    return a.sym


def _condition_intersection(a: Set, b: Set) -> Optional[Set]:
    """``a & b`` for a condition set ``a``: the condition set of the
    intersection of the base sets, with both conditions for two condition
    sets (SymPy keeps ``Intersection`` of two condition sets), ``None``
    otherwise.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.sets import Reals, condition_set, intersection, interval
    >>> x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
    >>> intersection(condition_set(x, x > a, Reals), interval(-1, 1))
    ConditionSet(x, x > a, Interval(-1, 1))
    >>> intersection(condition_set(x, x > a, Reals), condition_set(x, x < b, interval(0, 1)))
    ConditionSet(x, (x > a) & (x < b), Interval(0, 1))
    """
    if not isinstance(a, ConditionSet):
        return None
    unknown = _common_unknown(a, b)
    if unknown is None:
        return None
    try:
        if isinstance(b, ConditionSet):
            return condition_set(unknown, and_(_renamed(a, unknown), _renamed(b, unknown)),
                                 intersection(a.base_set, b.base_set))
        # PORTED FROM SYMPY: sympy/sets/handlers/intersection.py:intersection_sets (ConditionSet, Set)
        return condition_set(unknown, _renamed(a, unknown), intersection(a.base_set, b))
    except TypeError:
        return None


def _condition_union(a: Set, b: Set) -> Optional[Set]:
    """``a | b`` for two condition sets with the same base set whose
    conditions are on the parameters only (cases): the condition set of
    either condition; for two memberships of one expression, the
    membership of the union (``None`` otherwise: an ``Or`` of two
    conditions on the unknown is no simpler than the union).

    >>> from sympy_extras.core import Eq, Ne, Symbol
    >>> from sympy_extras.sets import Complexes, condition_set, union
    >>> x, a = Symbol('x'), Symbol('a')
    >>> union(condition_set(x, Eq(a, 0), Complexes), condition_set(x, Ne(a, 0), Complexes))
    Complexes
    """
    if not isinstance(a, ConditionSet) or not isinstance(b, ConditionSet) or a.base_set != b.base_set:
        return None
    unknown = _common_unknown(a, b)
    if unknown is None:
        return None
    first, second = _renamed(a, unknown), _renamed(b, unknown)
    try:
        if isinstance(first, Contains) and isinstance(second, Contains) and first.args[0] == second.args[0]:
            # (one membership of the union, kept as a membership where it is not decided: Mod(x, 2*pi) in
            # (0, pi/4] or in (pi/4, pi/2) is in (0, pi/2))
            element, one = first.args
            other = second.args[1]
            if isinstance(element, (Expr, Tuple, Set)) and isinstance(one, Set) and isinstance(other, Set):
                joined = union(one, other)
                found = joined.contains(element)
                return condition_set(unknown, found if found is true or found is false else Contains(element, joined),
                                     a.base_set)
        if (first.free_symbols | second.free_symbols) & unknown.free_symbols:
            return None
        return condition_set(unknown, or_(first, second), a.base_set)
    except TypeError:
        return None


def _condition_complement(a: Set, b: Set) -> Optional[Set]:
    """``a - b`` for a condition set ``a``: the condition set of the
    complement of its base set (``None`` otherwise).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.sets import Reals, complement, condition_set, interval
    >>> x, a = Symbol('x'), Symbol('a')
    >>> complement(condition_set(x, x > a, Reals), interval(0, 1))
    ConditionSet(x, x > a, Union(Interval.open(-oo, 0), Interval.open(1, oo)))
    """
    if not isinstance(a, ConditionSet):
        return None
    unknown = _common_unknown(a, b)
    if unknown is None:
        return None
    from .sets import complement
    try:
        return condition_set(unknown, _renamed(a, unknown), complement(a.base_set, b))
    except TypeError:
        return None
