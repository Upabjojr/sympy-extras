"""Sets of numbers on the typed core: the empty and the universal set,
intervals, the real line, finite sets, unions, intersections,
complements, the unevaluated membership ``Contains``, Cartesian products
and finite sets of points.

Ported from SymPy's ``sympy.sets.sets`` with the handlers of
``sympy.sets.handlers`` (union, intersection, subset) for these classes.
The classes are immutable and unevaluating; the functions ``interval``,
``finite_set``, ``union``, ``intersection``, ``complement`` and
``contains`` (and the methods of :class:`Set`) evaluate as SymPy's
constructors do.

Examples
========

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.sets import Reals, finite_set, interval, union
>>> x = Symbol('x')
>>> union(interval(0, 1), interval(2, 3)), union(interval(0, 2), interval(1, 3))
(Union(Interval(0, 1), Interval(2, 3)), Interval(0, 3))
>>> Reals - finite_set(1), interval(0, 5) - interval(1, 2)
(Union(Interval.open(-oo, 1), Interval.open(1, oo)), Union(Interval.Ropen(0, 1), Interval.Lopen(2, 5)))
>>> interval(0, 1).contains(x), finite_set(x, 2, 1), interval(0, 1, True) & interval(0.5, 3)
((0 <= x) & (x <= 1), {1, 2, x}, Interval(0.500000000000000, 1))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/sets/sets.py, sympy/sets/contains.py,
# sympy/sets/fancysets.py (Reals), sympy/sets/handlers/union.py,
# sympy/sets/handlers/intersection.py, sympy/sets/handlers/issubset.py
# (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the dispatchers are functions over the classes ported
# (ImageSet, the number sets other than Reals and ConditionSet are in
# their own modules, ProductSet has no rules); SymPy's Python sets of
# arguments are lists without duplicates (deterministic order); Reals is
# an Interval subclass equal to Interval(-oo, oo), as in SymPy; a finite
# set of tuples is a PointSet, a finite set of sets a SetOfSets.
# ---------------------------------------------------------------------
from __future__ import annotations

from itertools import combinations, product
from typing import AbstractSet, Final, Iterator, Optional, Sequence, Union as TUnion

from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.fuzzy import fuzzy_and, fuzzy_not, fuzzy_or
from sympy_extras.core.logic import Boolean, BooleanLike, and_, false, not_, or_, to_boolean, true
from sympy_extras.core.numbers import ComplexInfinity, Float, Infinity, NaN, NegativeInfinity, oo
from sympy_extras.core.sorting import ClassKey, default_sort_key, ordered, total_key

__all__ = ['Set', 'EmptySetClass', 'UniversalSetClass', 'Interval', 'RealsClass', 'FiniteSet', 'Union',
           'Intersection', 'Complement', 'Contains', 'EmptySet', 'UniversalSet', 'Reals', 'interval', 'finite_set',
           'union', 'intersection', 'complement', 'contains', 'ProductSet', 'product_set', 'PointSet', 'point_set',
           'SetOfSets', 'set_of_sets', 'finite_elements']

Truth = Optional[bool]


def _fuzzy_bool(b: Boolean) -> Truth:
    """SymPy's ``fuzzy_bool`` of a condition."""
    if b is true:
        return True
    if b is false:
        return False
    return None


def _order_of_ends(a: Expr, b: Expr) -> Optional[int]:
    """The sign of ``a - b`` for two ends of intervals, by the core, then,
    for two numbers, by the reliable value of the difference when it is
    the same at two precisions, and 0 when it is proved zero (its minimal
    polynomial) or is 0 at every precision; ``None`` when it is not
    decided (a hidden zero which is not proved)."""
    if a == b:
        return 0
    below, above = _fuzzy_bool(a < b), _fuzzy_bool(a > b)
    if below is True:
        return -1
    if above is True:
        return 1
    if below is False and above is False:
        return 0   # (0.5 and 1/2, which are not == as written)
    if a.free_symbols or b.free_symbols or a.is_infinite is True or b.is_infinite is True:
        return 0 if (a - b).is_zero is True else None
    from sympy_extras._numeric import _PROOF_SECONDS, proved_zero, reliable_value
    from sympy_extras._timeout import attempt
    from sympy_extras.core.expr import _nonzero_at_a_point
    difference = a - b
    # (a difference which is zero without being written 0 has a value which is a rounding error, taken for
    # its sign: (1 + sqrt(2))**2 was below 3 + 2*sqrt(2), so Interval.open((1 + sqrt(2))**2, 10) swallowed the
    # closed end of Interval(3 + 2*sqrt(2), 9), sympy/sympy#32183 TA5; a sign is taken from a value which is
    # the same at two precisions, well above the noise, a zero from a proof, or from a value which is 0 at
    # every precision)
    nonzero = _nonzero_at_a_point(difference)
    if not nonzero and attempt(lambda: proved_zero(difference), _PROOF_SECONDS, native=True) is True:
        return 0
    value = reliable_value(difference, 20)
    if value is None or value.is_real is not True:
        return None
    # (a zero which is a Float is not == 0: it was taken for a negative value)
    if value.is_zero is True:
        return 0
    if not nonzero:
        return None
    return 1 if value.is_positive is True else -1


# PORTED FROM SYMPY: sympy/sets/sets.py:Set
class Set(Basic):
    """The base class of the sets."""

    __slots__ = ()

    is_Interval = False
    is_FiniteSet = False
    is_Union = False
    is_Intersection = False
    is_Complement = False
    is_EmptySet = False
    is_UniversalSet = False

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, cls.__name__)

    # the operations

    # (the other set may be a Python set or frozenset: the finite set of its elements, see SetLike)

    def union(self, other: SetLike) -> Set:
        return union(self, other)

    def intersect(self, other: SetLike) -> Set:
        return intersection(self, other)

    def complement(self, universe: SetLike) -> Set:
        """``universe - self``."""
        return complement(universe, self)

    def __or__(self, other: SetLike) -> Set:
        return union(self, other)

    def __and__(self, other: SetLike) -> Set:
        return intersection(self, other)

    def __sub__(self, other: SetLike) -> Set:
        return complement(self, other)

    # PORTED FROM SYMPY: sympy/sets/sets.py:Set.contains
    def contains(self, other: FiniteElement) -> Boolean:
        """Whether ``other`` (an expression, a tuple or a set) is an
        element: ``true``, ``false``, a condition or an unevaluated
        :class:`Contains`. A Python tuple is a point (a ``Tuple``), a
        Python set or frozenset the finite set of its elements, as SymPy
        converts them (known bugs, batch 34: a Python tuple raised
        ``TypeError``)."""
        given = _to_element(other)
        if isinstance(given, Set):
            s = self._contains_set(given)
            if s is None:
                return Contains(given, self)
            return s
        if isinstance(given, Tuple):
            p = self._contains_point(given)
            if p is None:
                return Contains(given, self)
            return p
        element = given
        c = self._contains(element)
        if c is None:
            return Contains(element, self)
        return c

    def _contains(self, other: Expr) -> Optional[Boolean]:
        raise NotImplementedError('%s._contains' % type(self).__name__)

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        """Whether the set ``other`` is an element (SymPy's ``_contains``
        of a set), ``None`` when it is not decided; the sets of numbers and
        of points have no set as an element."""
        return None

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        """Whether the tuple ``other`` is an element (SymPy's ``_contains``
        of a ``Tuple``), ``None`` when it is not decided; the sets of
        numbers and of sets have no tuple as an element."""
        return None

    # PORTED FROM SYMPY: sympy/sets/sets.py:Set.powerset, Set._eval_powerset
    def powerset(self) -> Set:
        """The set of the subsets: the finite set of them for a finite
        set, a :class:`~sympy_extras.sets.powerset.PowerSet` otherwise.

        Examples
        ========

        >>> from sympy_extras.sets import EmptySet, finite_set, interval
        >>> EmptySet.powerset(), finite_set(1, 2).powerset(), interval(1, 2).powerset()
        ({EmptySet}, FiniteSet(EmptySet, {1}, {2}, {1, 2}), PowerSet(Interval(1, 2)))
        """
        elements = finite_elements(self)
        if elements is None:
            from .powerset import PowerSet
            return PowerSet(self)
        return set_of_sets(*[_finite_of(sub) for k in range(len(elements) + 1)
                             for sub in combinations(elements, k)])

    # PORTED FROM SYMPY: sympy/sets/sets.py:Set._complement
    def _complement(self, other: Set) -> Optional[Set]:
        """``other - self``, ``None`` when there is no rule."""
        if isinstance(other, Interval):
            if isinstance(self, (Interval, FiniteSet)):
                return intersection(other, self.complement(Reals))
            return None
        if isinstance(other, Union):
            return union(*[complement(o, self) for o in other.sets])
        if isinstance(other, Complement):
            return Complement(other.args_sets[0], union(other.args_sets[1], self))
        if other is EmptySet:
            return EmptySet
        if isinstance(other, (FiniteSet, PointSet, SetOfSets)):
            false_part: list[Basic] = []
            unknown: list[Basic] = []
            for x in other.args:
                c = _fuzzy_bool(_member(self, x))
                if c is False:
                    false_part.append(x)
                elif c is None:
                    unknown.append(x)
            return union(_finite_of(false_part), Complement(_finite_of(unknown), self) if unknown else EmptySet)
        return None

    # PORTED FROM SYMPY: sympy/sets/sets.py:Set.is_subset
    def is_subset(self, other: Set) -> Truth:
        """Whether ``self`` is a subset of ``other`` (``None`` when it is
        not decided)."""
        if self == other:
            return True
        is_empty = self.is_empty
        if is_empty is True:
            return True
        if fuzzy_not(is_empty) and other.is_empty:
            return False
        if self.is_finite_set is False and other.is_finite_set:
            return False
        ret = self._eval_is_subset(other)
        if ret is not None:
            return ret
        ret = _is_subset_sets(self, other)
        if ret is not None:
            return ret
        if intersection(self, other) == self:
            return True
        return None

    def is_superset(self, other: Set) -> Truth:
        return other.is_subset(self)

    def is_proper_subset(self, other: Set) -> Truth:
        if self == other:
            return False
        # (not SymPy's, which compares the two sets as written: {1/2} was a proper subset of {0.5})
        return fuzzy_and([self.is_subset(other), fuzzy_not(other.is_subset(self))])

    def _eval_is_subset(self, other: Set) -> Truth:
        return None

    @property
    def is_empty(self) -> Truth:
        return None

    @property
    def is_finite_set(self) -> Truth:
        return None

    @property
    def inf(self) -> Expr:
        """The infimum."""
        return self._inf()

    @property
    def sup(self) -> Expr:
        """The supremum."""
        return self._sup()

    def _inf(self) -> Expr:
        raise NotImplementedError('(%s)._inf' % self)

    def _sup(self) -> Expr:
        raise NotImplementedError('(%s)._sup' % self)

    def as_relational(self, x: Expr) -> Boolean:
        """The condition that ``x`` is an element."""
        raise NotImplementedError('%s.as_relational' % type(self).__name__)

    @property
    def sets(self) -> tuple[Set, ...]:
        return tuple(a for a in self.args if isinstance(a, Set))


def _infimum_key(s: Basic) -> tuple[float, object]:
    """SymPy's ``Set._infimum_key`` (the infimum evaluated, ``oo`` when it
    is not a comparable number), with the canonical key breaking ties."""
    value = float('inf')
    if isinstance(s, Set):
        try:
            infimum = s.inf
        except (NotImplementedError, ValueError):
            # SymPy's key catches the ValueError of Min with an element
            # which is not comparable (a complex number) as well
            infimum = oo
        if infimum.is_comparable:
            try:
                value = float(infimum.evalf())
            except TypeError:
                # a real number written with complex radicals, whose value
                # has a rounding error in its imaginary part (the bug:
                # Intersection({(-1/2 - sqrt(3)*I/2)*(...)**(1/3) + ...},
                # Reals), a root of a cubic, raised a TypeError when the
                # parameter of a solution set was substituted): its real
                # part
                from sympy_extras.core.evalf import numeric_value
                z = numeric_value(infimum, 53)
                if z is not None:
                    value = float(z.real)
    return (value, total_key(s))


# PORTED FROM SYMPY: sympy/sets/sets.py:EmptySet
class EmptySetClass(Set):
    """The empty set (the singleton :data:`EmptySet`)."""

    __slots__ = ()

    is_EmptySet = True
    is_FiniteSet = True

    @property
    def args(self) -> tuple[Basic, ...]:
        return ()

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'EmptySet'

    @property
    def is_empty(self) -> Truth:
        return True

    @property
    def is_finite_set(self) -> Truth:
        return True

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return false

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        return false

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        return false

    def _complement(self, other: Set) -> Optional[Set]:
        return other

    def as_relational(self, x: Expr) -> Boolean:
        return false

    def __iter__(self) -> Iterator[Expr]:
        return iter(())

    def __len__(self) -> int:
        return 0


# PORTED FROM SYMPY: sympy/sets/sets.py:UniversalSet
class UniversalSetClass(Set):
    """The universal set (the singleton :data:`UniversalSet`)."""

    __slots__ = ()

    is_UniversalSet = True

    @property
    def args(self) -> tuple[Basic, ...]:
        return ()

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'UniversalSet'

    @property
    def is_empty(self) -> Truth:
        return False

    @property
    def is_finite_set(self) -> Truth:
        return False

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return true

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        return true

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        return true

    def _complement(self, other: Set) -> Optional[Set]:
        return EmptySet

    def as_relational(self, x: Expr) -> Boolean:
        return true


EmptySet: Final[EmptySetClass] = EmptySetClass()
UniversalSet: Final[UniversalSetClass] = UniversalSetClass()


def _bool_arg(b: BooleanLike) -> Boolean:
    r = to_boolean(b)
    if r is not true and r is not false:
        raise NotImplementedError('left_open and right_open can have only true/false values, got %s' % (b,))
    return r


# PORTED FROM SYMPY: sympy/sets/sets.py:Interval
class Interval(Set):
    """The interval between ``start`` and ``end``, each end open or closed
    (``interval`` evaluates: empty and degenerate intervals, infinite ends
    open)."""

    __slots__ = ('_start', '_end', '_left_open', '_right_open')

    is_Interval = True

    def __init__(self, start: ExprLike, end: ExprLike, left_open: BooleanLike = False,
                 right_open: BooleanLike = False) -> None:
        self._start: Final[Expr] = to_expr(start)
        self._end: Final[Expr] = to_expr(end)
        self._left_open: Final[Boolean] = _bool_arg(left_open)
        self._right_open: Final[Boolean] = _bool_arg(right_open)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._start, self._end, self._left_open, self._right_open)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        start, end, lo, ro = args
        if not isinstance(start, Expr) or not isinstance(end, Expr) or not isinstance(lo, Boolean) \
                or not isinstance(ro, Boolean):
            raise TypeError('Interval takes two expressions and two truth values')
        return interval(start, end, lo is true, ro is true)

    @property
    def start(self) -> Expr:
        return self._start

    @property
    def end(self) -> Expr:
        return self._end

    @property
    def left(self) -> Expr:
        return self._start

    @property
    def right(self) -> Expr:
        return self._end

    @property
    def left_open(self) -> bool:
        return self._left_open is true

    @property
    def right_open(self) -> bool:
        return self._right_open is true

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RealsClass) and not isinstance(self, RealsClass):
            return self._is_whole_line()
        return Basic.__eq__(self, other)

    def __hash__(self) -> int:
        return Basic.__hash__(self)

    def _is_whole_line(self) -> bool:
        return isinstance(self._start, NegativeInfinity) and isinstance(self._end, Infinity) \
            and self.left_open and self.right_open

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_Interval
    def _sympystr(self, printer: NodePrinter) -> str:
        a, b, lo, ro = self._start, self._end, self.left_open, self.right_open
        if a.is_infinite and b.is_infinite:
            m = ''
        elif a.is_infinite and not ro:
            m = ''
        elif b.is_infinite and not lo:
            m = ''
        elif not lo and not ro:
            m = ''
        elif lo and ro:
            m = '.open'
        elif lo:
            m = '.Lopen'
        else:
            m = '.Ropen'
        # SymPy formats the ends with str(): a printing of their own (a
        # Float in full)
        from sympy_extras.core.printing import sstr
        return 'Interval%s(%s, %s)' % (m, sstr(a), sstr(b))

    def _inf(self) -> Expr:
        return self._start

    def _sup(self) -> Expr:
        return self._end

    @property
    def measure(self) -> Expr:
        """The length, ``Max(0, end - start)`` when the interval may be
        empty (as in SymPy: ``interval(0, x).measure`` was ``x``, -1 at
        ``x = -1``, where the interval is empty, found with
        sympy/sympy#32183 TA7)."""
        if self.is_empty is False:
            return self._end - self._start
        from sympy_extras.functions.elementary.miscellaneous import max_
        return max_(0, self._end - self._start)

    @property
    def is_empty(self) -> Truth:
        if self.left_open or self.right_open:
            found = _fuzzy_bool(self._start >= self._end)
        else:
            found = _fuzzy_bool(self._start > self._end)
        if found is not None or self._start.free_symbols or self._end.free_symbols:
            return found
        # (numbers which the core does not compare, as interval does)
        order = _order_of_ends(self._start, self._end)
        if order is None:
            return None
        return order > 0 or (order == 0 and (self.left_open or self.right_open))

    @property
    def is_finite_set(self) -> Truth:
        # (an interval of nonzero length may be empty, Interval(0, x) at x = -1: SymPy looks at the length only)
        if self.measure.is_zero is True:
            return True
        is_empty = self.is_empty
        if is_empty is True:
            return True
        return False if is_empty is False and self.measure.is_zero is False else None

    def _is_comparable(self, other: Interval) -> bool:
        return all(e.is_comparable for e in (self._start, self._end, other._start, other._end))

    # PORTED FROM SYMPY: sympy/sets/sets.py:Interval.as_relational
    def as_relational(self, x: Expr) -> Boolean:
        right = x < self._end if self.right_open else x <= self._end
        left = self._start < x if self.left_open else self._start <= x
        return and_(left, right)

    # PORTED FROM SYMPY: sympy/sets/sets.py:Interval._contains
    def _contains_set(self, other: Set) -> Optional[Boolean]:
        # PORTED FROM SYMPY: sympy/sets/sets.py:Interval._contains (not an expression)
        return false

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        # a tuple is not a number
        return false

    def _contains(self, other: Expr) -> Optional[Boolean]:
        if isinstance(other, NaN) or other.is_real is False or other.has(ComplexInfinity):
            return false
        if isinstance(self._start, NegativeInfinity) and isinstance(self._end, Infinity):
            if other.is_real is not None:
                return true if other.is_real else false
        found = self.as_relational(other)
        if found is true or found is false or other.free_symbols or self._start.free_symbols \
                or self._end.free_symbols:
            return found
        # (numbers which the core does not compare: by their values, a hidden zero proved; 3 + 2*sqrt(2) was
        # left undecided in Interval.Ropen(0, (1 + sqrt(2))**2), sympy/sympy#32183 TA5)
        after_start, before_end = _order_of_ends(self._start, other), _order_of_ends(other, self._end)
        if after_start is None or before_end is None:
            return found
        inside = (after_start < 0 or (after_start == 0 and not self.left_open)) \
            and (before_end < 0 or (before_end == 0 and not self.right_open))
        return true if inside else false

    # PORTED FROM SYMPY: sympy/sets/sets.py:Interval._complement
    def _complement(self, other: Set) -> Optional[Set]:
        if other == Reals:
            a = interval(NegativeInfinity(), self._start, True, not self.left_open)
            b = interval(self._end, oo, not self.right_open, True)
            return union(a, b)
        if isinstance(other, FiniteSet):
            if not [m for m in other.elements if m.is_number]:
                return None
        return Set._complement(self, other)


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Reals
class RealsClass(Interval):
    """The real line (the singleton :data:`Reals`), equal to
    ``Interval(-oo, oo)``."""

    __slots__ = ()

    def __init__(self) -> None:
        Interval.__init__(self, NegativeInfinity(), oo, True, True)

    @property
    def args(self) -> tuple[Basic, ...]:
        return ()

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'Reals'

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Interval):
            return other._is_whole_line()
        return False

    def __hash__(self) -> int:
        return hash(Interval(NegativeInfinity(), oo, True, True))


Reals: Final[RealsClass] = RealsClass()


# PORTED FROM SYMPY: sympy/sets/sets.py:Interval.__new__
def interval(start: ExprLike, end: ExprLike, left_open: BooleanLike = False, right_open: BooleanLike = False) -> Set:
    """The interval, evaluated: empty when ``end < start``, ``{start}``
    when degenerate and closed, infinite ends open."""
    a, b = to_expr(start), to_expr(end)
    lo, ro = _bool_arg(left_open) is true, _bool_arg(right_open) is true
    if fuzzy_not(fuzzy_and([a.is_extended_real, b.is_extended_real, (b - a).is_extended_real])):
        raise ValueError('Non-real intervals are not supported')
    if _fuzzy_bool(b < a) is True:
        return EmptySet
    if (b - a).is_negative is True:
        return EmptySet
    # (numbers which the core does not compare, equal or very close: by their values, a hidden zero proved;
    # Interval((1 + sqrt(2))**2, 3 + 2*sqrt(2)) was no finite set, sympy/sympy#32183 TA5)
    order = None if a.free_symbols or b.free_symbols or b == a or _fuzzy_bool(a < b) is not None \
        else _order_of_ends(a, b)
    if order is not None and order > 0:
        return EmptySet
    # (equal ends by their values, not as written: SymPy's Interval(0.5, 1/2) is no finite set, sympy/sympy#31288 A2)
    if b == a or order == 0 or (_fuzzy_bool(b < a) is False and _fuzzy_bool(a < b) is False):
        if lo or ro or isinstance(a, (Infinity, NegativeInfinity)):
            return EmptySet
        return finite_set(a if a.has(Float) else b)
    if isinstance(a, NegativeInfinity):
        lo = True
    if isinstance(b, Infinity):
        ro = True
    if isinstance(a, Infinity) or isinstance(b, NegativeInfinity):
        return EmptySet
    return Interval(a, b, lo, ro)


# PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet
class FiniteSet(Set):
    """A finite set of expressions, in SymPy's order (``finite_set``
    evaluates: no duplicates, empty is :data:`EmptySet`).

    The class holds expressions only, one type of element: a finite set of
    tuples is a :class:`PointSet`, a finite set of sets a
    :class:`SetOfSets`, and :func:`finite_set`, which evaluates as SymPy's
    ``FiniteSet(...)`` does, builds each of them (the union of them for
    elements of several kinds). ``FiniteSet(Tuple(1, 2))`` raises
    ``TypeError``, naming :func:`finite_set`.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Tuple
    >>> from sympy_extras.sets import FiniteSet, finite_set
    >>> x = Symbol('x')
    >>> FiniteSet(1, x), finite_set((1, 2), (3, 4)), finite_set(1, (1, 2))
    ({1, x}, {(1, 2), (3, 4)}, Union({1}, {(1, 2)}))
    >>> FiniteSet(Tuple(1, 2))
    Traceback (most recent call last):
    ...
    TypeError: FiniteSet holds expressions, got (1, 2): finite_set builds a finite set of tuples or of sets
    """

    __slots__ = ('_elements',)

    is_FiniteSet = True

    def __init__(self, *elements: ExprLike) -> None:
        self._elements: Final[tuple[Expr, ...]] = tuple(_expression_element(e) for e in elements)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._elements

    @property
    def elements(self) -> tuple[Expr, ...]:
        return self._elements

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        if not all(isinstance(a, Expr) for a in args):
            raise TypeError('FiniteSet takes expressions')
        return finite_set(*[a for a in args if isinstance(a, Expr)])

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_FiniteSet
    def _sympystr(self, printer: NodePrinter) -> str:
        items = sorted(self._elements, key=total_key)
        return '{' + ', '.join(printer.doprint(e) for e in items) + '}'

    def __iter__(self) -> Iterator[Expr]:
        return iter(self._elements)

    def __len__(self) -> int:
        return len(self._elements)

    @property
    def is_empty(self) -> Truth:
        return len(self._elements) == 0

    @property
    def is_finite_set(self) -> Truth:
        return True

    @property
    def measure(self) -> Expr:
        from sympy_extras.core.numbers import Integer
        return Integer(0)

    def _inf(self) -> Expr:
        from sympy_extras.functions.elementary.miscellaneous import min_
        return min_(*self._elements)

    def _sup(self) -> Expr:
        from sympy_extras.functions.elementary.miscellaneous import max_
        return max_(*self._elements)

    # PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._contains
    def _contains_set(self, other: Set) -> Optional[Boolean]:
        # SymPy's Eq of an expression and a set is false
        return false

    def _contains(self, other: Expr) -> Optional[Boolean]:
        from sympy_extras.core.relational import eq
        if other in self._elements:
            return true
        return or_(*[eq(e, other) for e in self._elements])

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        # SymPy's Eq of an expression and a tuple: false, undecided for an
        # element which may stand for a tuple (a symbol)
        return None if any(_may_be_a_tuple(e) for e in self._elements) else false

    def _eval_is_subset(self, other: Set) -> Truth:
        results: list[Truth] = []
        for e in self._elements:
            c = other._contains(e)
            results.append(None if c is None else _fuzzy_bool(c))
        return fuzzy_and(results)

    # PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet.as_relational
    def as_relational(self, x: Expr) -> Boolean:
        from sympy_extras.core.relational import Eq
        return or_(*[Eq(x, e) for e in self._elements])

    # PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._complement
    def _complement(self, other: Set) -> Optional[Set]:
        if isinstance(other, Interval):
            nums: list[Expr] = []
            syms: list[Expr] = []
            for m in self._elements:
                if m.is_number and m.is_real is True:
                    nums.append(m)
                elif m.is_real is False:
                    pass
                else:
                    syms.append(m)
            if other == Reals and nums:
                nums.sort(key=_NumberKey)
                intervals: list[Set] = [interval(NegativeInfinity(), nums[0], True, True)]
                for a, b in zip(nums[:-1], nums[1:]):
                    intervals.append(interval(a, b, True, True))
                intervals.append(interval(nums[-1], oo, True, True))
                if syms:
                    return Complement(Union(*intervals), finite_set(*syms))
                return Union(*intervals)
            if not nums:
                if syms:
                    return Complement(other, finite_set(*syms))
                return other
        elif isinstance(other, FiniteSet):
            # (not SymPy's, which subtracts only the elements whose membership in other is not decided: {x, 1} - {1}
            # was {x}, sympy/sympy#31288 A1; an element which is in other may equal an undecided one of other)
            left = [i for i in other.elements if self.contains(i) is not true]
            subtracted = [i for i in self._elements if other.contains(i) is not false]
            if len(left) == len(other.elements) and len(subtracted) == len(self._elements):
                return None
            return complement(finite_set(*left), finite_set(*subtracted))
        from .conditionset import ConditionSet
        from .fancysets import ImageSet, _NamedSet
        if isinstance(other, (ImageSet, _NamedSet, ConditionSet)):
            # (not SymPy's: the elements which are not in other are not subtracted; 2*pi*k - {1} was a Complement)
            kept = [e for e in self._elements if other.contains(e) is not false]
            if len(kept) == len(self._elements):
                return None
            return complement(other, finite_set(*kept))
        return Set._complement(self, other)


class _NumberKey:
    """The order of real numbers (SymPy's ``nums.sort()``)."""

    __slots__ = ('e',)

    def __init__(self, e: Expr) -> None:
        self.e = e

    def __lt__(self, other: _NumberKey) -> bool:
        r = self.e < other.e
        if r is true:
            return True
        if r is false:
            return False
        raise TypeError('cannot determine truth value of %s' % (r,))


def _dedupe(items: Sequence[Basic]) -> list[Basic]:
    out: list[Basic] = []
    for i in items:
        if i not in out:
            out.append(i)
    return out


def _expression_element(e: ExprLike) -> Expr:
    """An element of a :class:`FiniteSet`: an expression (a tuple or a set
    raises ``TypeError``, naming :func:`finite_set`)."""
    if isinstance(e, Expr):
        return e
    try:
        return to_expr(e)
    except TypeError:
        raise TypeError('FiniteSet holds expressions, got %s: finite_set builds a finite set of tuples or of sets'
                        % (e,)) from None


#: an element of :func:`finite_set`: an expression, a tuple (a point; a
#: Python tuple of expressions too) or a set (a Python set or frozenset
#: of expressions too: the finite set of them)
FiniteElement = TUnion[ExprLike, Tuple, Set, tuple[ExprLike, ...], AbstractSet[ExprLike]]

#: a set: a set of this module, or a Python set or frozenset of elements,
#: which is the finite set of them (SymPy's ``sympify`` of a Python set);
#: the evaluating functions and the methods of :class:`Set` take it
SetLike = TUnion[Set, AbstractSet[FiniteElement]]


def _to_set(s: SetLike) -> Set:
    """``s`` as a set of this module: a Python set or frozenset is the
    finite set of its elements, as SymPy's ``sympify`` makes it."""
    if isinstance(s, Set):
        return s
    if isinstance(s, AbstractSet):
        return finite_set(*s)
    raise TypeError('a set is expected, got %r' % (s,))


def _to_element(x: FiniteElement) -> TUnion[Expr, Tuple, Set]:
    """``x`` as an element of a set: a Python tuple is a point (a
    ``Tuple``), a Python set or frozenset the finite set of its elements,
    a number an expression."""
    if isinstance(x, (Expr, Tuple, Set)):
        return x
    if isinstance(x, tuple):
        return Tuple(*x)
    if isinstance(x, AbstractSet):
        return finite_set(*x)
    return to_expr(x)


# PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet.__new__
def finite_set(*elements: FiniteElement) -> Set:
    """The finite set, evaluated: duplicates removed, empty is
    :data:`EmptySet`. The elements are expressions (a :class:`FiniteSet`),
    tuples (a :class:`PointSet`) or sets (a :class:`SetOfSets`); elements
    of several kinds give the union of a finite set of each kind (SymPy's
    ``FiniteSet`` of elements of any kind).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Tuple
    >>> from sympy_extras.sets import finite_set
    >>> x = Symbol('x')
    >>> finite_set(2, 1, 2), finite_set((1, 2), Tuple(x, 3)), finite_set(finite_set(1), 3)
    ({1, 2}, {(1, 2), (x, 3)}, Union({3}, FiniteSet({1})))
    >>> finite_set(frozenset({1, 2}))
    FiniteSet({1, 2})
    """
    exprs: list[Expr] = []
    points: list[Tuple] = []
    sets: list[Set] = []
    for e in elements:
        given = _to_element(e)
        if isinstance(given, Set):
            sets.append(given)
        elif isinstance(given, Tuple):
            points.append(given)
        else:
            exprs.append(given)
    if points or sets:
        parts: list[Set] = []
        if exprs:
            parts.append(finite_set(*exprs))
        if points:
            parts.append(point_set(*points))
        if sets:
            parts.append(set_of_sets(*sets))
        return parts[0] if len(parts) == 1 else union(*parts)
    if not exprs:
        return EmptySet
    unique = _dedupe(exprs)
    ordered_items = sorted(unique, key=_infimum_key)
    return FiniteSet(*[e for e in ordered_items if isinstance(e, Expr)])


def _sorted_sets(sets: Sequence[Set]) -> list[Set]:
    """SymPy's ``ordered(args, Set._infimum_key)``."""
    return sorted(sets, key=_infimum_key)


# PORTED FROM SYMPY: sympy/sets/sets.py:Union
class Union(Set):
    """The union of sets, unevaluated (``union`` evaluates); the sets in
    SymPy's order (by infimum). Its infimum and supremum leave out the
    members which are empty, with cases for an interval which may be
    (:meth:`_bound`)."""

    __slots__ = ('_sets',)

    is_Union = True

    def __init__(self, *sets: Set) -> None:
        self._sets: Final[tuple[Set, ...]] = tuple(_sorted_sets(_dedupe_sets(sets)))
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._sets

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return union(*[a for a in args if isinstance(a, Set)])

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_LatticeOp
    def _sympystr(self, printer: NodePrinter) -> str:
        return 'Union(%s)' % ', '.join(printer.doprint(s) for s in sorted(self._sets, key=default_sort_key))

    @property
    def is_empty(self) -> Truth:
        return fuzzy_and(s.is_empty for s in self._sets)

    @property
    def is_finite_set(self) -> Truth:
        return fuzzy_and(s.is_finite_set for s in self._sets)

    def _inf(self) -> Expr:
        return self._bound(True)

    def _sup(self) -> Expr:
        return self._bound(False)

    # PORTED FROM SYMPY: sympy/sets/sets.py:Union._inf, Union._sup (members which may be empty: not SymPy's)
    def _bound(self, lowest: bool) -> Expr:
        """The infimum (``lowest``) or the supremum: the least infimum, or
        the greatest supremum, of the members which are not empty. An
        interval which may be empty (symbolic ends) counts only where it
        is not: ``Piecewise((its bound, start <= end), (oo, True))`` for
        the infimum (``-oo`` for the supremum, the bounds of the empty
        set), folded when there are at most two such members; without a
        case when its other end lies within a member known not to be
        empty (an empty ``[x, y]`` has ``y < x``: ``[0, a] | [0, 3]`` has
        the supremum ``Max(3, a)`` for every real ``a``). SymPy takes
        ``Min``/``Max`` over all the members: the supremum of ``[0, 1] |
        [5, x]`` was ``Max(1, x)``, 3 at ``x = 3``, where ``[5, 3]`` is
        empty and the supremum is 1 (sympy/sympy#32183 TA7). Another
        member which may be empty raises ``NotImplementedError``, as the
        infimum of the empty set does.

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.sets import interval, union
        >>> x, a = Symbol('x', real=True), Symbol('a', real=True)
        >>> union(interval(0, 1), interval(5, x)).sup
        Piecewise((Max(1, x), x >= 5), (1, True))
        >>> union(interval(0, a), interval(0, 3)).sup, union(interval(x, 1), interval(5, 6)).inf
        (Max(3, a), Piecewise((Min(5, x), x <= 1), (5, True)))
        """
        from sympy_extras.core.numbers import NegativeInfinity as _NegativeInfinity
        from sympy_extras.functions.elementary.miscellaneous import max_, min_
        from sympy_extras.functions.elementary.piecewise import piecewise, piecewise_fold
        known = [s for s in self._sets if s.is_empty is False]
        bounds: list[Expr] = [s.inf if lowest else s.sup for s in known]
        cases = 0
        for s in self._sets:
            if s.is_empty is not None:
                continue
            if not isinstance(s, Interval):
                raise NotImplementedError('the %s of %s, whose member %s may be empty'
                                          % ('infimum' if lowest else 'supremum', self, s))
            bound = s.start if lowest else s.end
            # (empty, the interval has its end at or below its start: its bound is then beyond the other end)
            other_end = s.end if lowest else s.start
            if any(_fuzzy_bool(other_end >= t.inf if lowest else other_end <= t.sup) is True for t in known):
                bounds.append(bound)
                continue
            not_empty = s.start <= s.end if not (s.left_open or s.right_open) else s.start < s.end
            filler: Expr = oo if lowest else _NegativeInfinity()
            bounds.append(piecewise((bound, not_empty), (filler, true)))
            cases += 1
        if not bounds:
            raise NotImplementedError('the %s of %s, whose members are empty'
                                      % ('infimum' if lowest else 'supremum', self))
        found = min_(*bounds) if lowest else max_(*bounds)
        return piecewise_fold(found) if 0 < cases <= 2 else found

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return or_(*[s.contains(other) for s in self._sets])

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        return or_(*[s.contains(other) for s in self._sets])

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        return or_(*[s.contains(other) for s in self._sets])

    # PORTED FROM SYMPY: sympy/sets/sets.py:Union.is_subset
    def is_subset(self, other: Set) -> Truth:
        return fuzzy_and(s.is_subset(other) for s in self._sets)

    def _complement(self, universe: Set) -> Optional[Set]:
        return intersection(*[s.complement(universe) for s in self._sets])

    # PORTED FROM SYMPY: sympy/sets/sets.py:Union.as_relational
    def as_relational(self, x: Expr) -> Boolean:
        from sympy_extras.core.relational import Ne
        if len(self._sets) == 2 and all(isinstance(s, Interval) for s in self._sets):
            a, b = self._sets
            assert isinstance(a, Interval) and isinstance(b, Interval)
            # (only for two intervals known not to be empty: (0, x) | (x, 2) is (0, 3) at x = 3; SymPy asks for the
            # common end only, sympy/sympy#31288 A5)
            if a.sup == b.inf and a.right_open and b.left_open and a.is_empty is False and b.is_empty is False:
                mincond = x > a.inf if a.left_open else x >= a.inf
                maxcond = x < b.sup if b.right_open else x <= b.sup
                return and_(Ne(x, a.sup), mincond, maxcond)
        return or_(*[s.as_relational(x) for s in self._sets])


def _dedupe_sets(sets: Sequence[Set]) -> list[Set]:
    out: list[Set] = []
    for s in sets:
        if s not in out:
            out.append(s)
    return out


# PORTED FROM SYMPY: sympy/sets/sets.py:Intersection
class Intersection(Set):
    """The intersection of sets, unevaluated (``intersection``
    evaluates)."""

    __slots__ = ('_sets',)

    is_Intersection = True

    def __init__(self, *sets: Set) -> None:
        self._sets: Final[tuple[Set, ...]] = tuple(_sorted_sets(_dedupe_sets(sets)))
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._sets

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return intersection(*[a for a in args if isinstance(a, Set)])

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_LatticeOp
    def _sympystr(self, printer: NodePrinter) -> str:
        return 'Intersection(%s)' % ', '.join(printer.doprint(s) for s in sorted(self._sets, key=default_sort_key))

    @property
    def is_finite_set(self) -> Truth:
        if fuzzy_or(s.is_finite_set for s in self._sets):
            return True
        return None

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return and_(*[s.contains(other) for s in self._sets])

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        return and_(*[s.contains(other) for s in self._sets])

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        return and_(*[s.contains(other) for s in self._sets])

    def as_relational(self, x: Expr) -> Boolean:
        return and_(*[s.as_relational(x) for s in self._sets])


# PORTED FROM SYMPY: sympy/sets/sets.py:Complement
class Complement(Set):
    """The elements of ``a`` not in ``b``, unevaluated (``complement``
    evaluates)."""

    __slots__ = ('_a', '_b')

    is_Complement = True

    def __init__(self, a: Set, b: Set) -> None:
        self._a: Final[Set] = a
        self._b: Final[Set] = b
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._a, self._b)

    @property
    def args_sets(self) -> tuple[Set, Set]:
        return (self._a, self._b)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        a, b = args
        if not isinstance(a, Set) or not isinstance(b, Set):
            raise TypeError('Complement takes two sets')
        return complement(a, b)

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'Complement(%s, %s)' % (printer.doprint(self._a), printer.doprint(self._b))

    @property
    def is_finite_set(self) -> Truth:
        a_finite = self._a.is_finite_set
        if a_finite is True:
            return True
        if a_finite is False and self._b.is_finite_set:
            return False
        return None

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return and_(self._a.contains(other), not_(self._b.contains(other)))

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        return and_(self._a.contains(other), not_(self._b.contains(other)))

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        return and_(self._a.contains(other), not_(self._b.contains(other)))

    def as_relational(self, x: Expr) -> Boolean:
        return and_(self._a.as_relational(x), not_(self._b.as_relational(x)))


# PORTED FROM SYMPY: sympy/sets/contains.py:Contains
class Contains(Boolean):
    """The unevaluated membership ``x`` in ``s`` (``x`` an expression, a
    tuple or a set)."""

    __slots__ = ('_x', '_s')

    def __init__(self, x: TUnion[ExprLike, Set, Tuple], s: Set) -> None:
        self._x: Final[Basic] = x if isinstance(x, (Set, Tuple)) else to_expr(x)
        self._s: Final[Set] = s
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._x, self._s)

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, 'Contains')

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        x, s = args
        if not isinstance(x, (Expr, Set, Tuple)) or not isinstance(s, Set):
            raise TypeError('Contains takes an expression, a tuple or a set and a set')
        return contains(x, s)

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'Contains(%s, %s)' % (printer.doprint(self._x), printer.doprint(self._s))


def contains(x: FiniteElement, s: SetLike) -> Boolean:
    """Whether ``x`` is an element of ``s``, evaluated (a Python tuple is
    a point, a Python set or frozenset the finite set of its elements).

    >>> from sympy_extras.sets import contains, finite_set
    >>> contains((1, 2), finite_set((1, 2), (3, 4))), contains(3, {1, 2})
    (True, False)
    """
    return _to_set(s).contains(x)


def _member(s: Set, e: Basic) -> Boolean:
    """``s.contains(e)`` for an element of a finite set of any kind: an
    expression, a tuple or a set."""
    if isinstance(e, (Expr, Tuple, Set)):
        return s.contains(e)
    raise TypeError('an element of a set is an expression, a tuple or a set, got %s' % (e,))


# ---------------------------------------------------------------------
# the handlers (SymPy's dispatchers, for the classes ported)


def _contains_true(s: Set, x: Expr) -> bool:
    return s.contains(x) is true


# PORTED FROM SYMPY: sympy/sets/handlers/union.py:union_sets
def _union_sets(a: Set, b: Set) -> TUnion[None, Set, list[Set]]:
    """The union of two sets when a rule applies (a list of two sets for
    the rules which only change ``a``), ``None`` otherwise."""
    if isinstance(a, EmptySetClass):
        return b
    if isinstance(a, UniversalSetClass):
        return a
    if isinstance(a, Interval) and isinstance(b, Interval):
        if not a._is_comparable(b):
            return None
        # (the ends compared by their values, not as written: SymPy joined [0, 1/2) and (0.5, 1] to [0, 1],
        # sympy/sympy#31288 A2)
        first_to_end, second_to_end = _order_of_ends(a.start, b.end), _order_of_ends(b.start, a.end)
        starts, ends = _order_of_ends(a.start, b.start), _order_of_ends(a.end, b.end)
        if first_to_end is None or second_to_end is None or starts is None or ends is None:
            return None
        if first_to_end > 0 or second_to_end > 0 or (first_to_end == 0 and a.left_open and b.right_open) \
                or (second_to_end == 0 and b.left_open and a.right_open):
            return None
        left_open = (starts > 0 or a.left_open) and (starts < 0 or b.left_open)
        right_open = (ends < 0 or a.right_open) and (ends > 0 or b.right_open)
        return interval(a.start if starts <= 0 else b.start, a.end if ends >= 0 else b.end, left_open, right_open)
    if isinstance(a, Interval) and isinstance(b, UniversalSetClass):
        return UniversalSet
    if isinstance(a, Interval):
        open_left = a.left_open and b.contains(a.start) is true and a.start.is_finite is True
        open_right = a.right_open and b.contains(a.end) is true and a.end.is_finite is True
        if open_left or open_right:
            new_a = interval(a.start, a.end, a.left_open and not _contains_true(b, a.start),
                             a.right_open and not _contains_true(b, a.end))
            return [new_a, b]
        return None
    if isinstance(a, FiniteSet) and isinstance(b, FiniteSet):
        return finite_set(*(list(a.elements) + [e for e in b.elements if e not in a.elements]))
    if isinstance(a, FiniteSet):
        if any(b.contains(x) is true for x in a.elements):
            return [finite_set(*[x for x in a.elements if b.contains(x) is not true]), b]
        return None
    # the finite sets of points and of sets as SymPy's finite sets
    a_elements = _finite_kind_elements(a)
    if a_elements is not None:
        b_elements = _finite_kind_elements(b)
        if b_elements is not None and type(a) is type(b):
            return _finite_of(list(a_elements) + [e for e in b_elements if e not in a_elements])
        if any(_member(b, x) is true for x in a_elements):
            return [_finite_of([x for x in a_elements if _member(b, x) is not true]), b]
        return None
    # not SymPy's but for the named sets: the rules of the images of the integers and of the condition sets
    from .conditionset import _condition_union
    from .fancysets import _image_union
    found = _condition_union(a, b)
    return found if found is not None else _image_union(a, b)


def _finite_kind_elements(s: Set) -> Optional[tuple[Basic, ...]]:
    """The elements of a finite set of points or of sets."""
    if isinstance(s, (PointSet, SetOfSets)):
        return s.args
    return None


# PORTED FROM SYMPY: sympy/sets/sets.py:simplify_union
def union(*sets: SetLike) -> Set:
    """The union, evaluated (SymPy's ``Union``; a Python set or frozenset
    is the finite set of its elements, as in SymPy).

    >>> from sympy_extras.sets import interval, union
    >>> union({2, 3}, interval(0, 1))
    Union({2, 3}, Interval(0, 1))
    """
    args: list[Set] = []
    for given in sets:
        if not isinstance(given, (Set, AbstractSet)):
            raise TypeError('Input args to Union must be Sets')
        s = _to_set(given)
        # SymPy's _new_args_filter: nested unions flattened
        args.extend(s.sets if isinstance(s, Union) else [s])
    if not args:
        return EmptySet
    finite = [x for x in args if isinstance(x, FiniteSet)]
    if len(finite) > 1:
        elements = [e for f in finite for e in f.elements]
        args = [finite_set(*elements)] + [x for x in args if not isinstance(x, FiniteSet)]
    for kind in (PointSet, SetOfSets):
        same = [x for x in args if type(x) is kind]
        if len(same) > 1:
            args = [_finite_of([e for f in same for e in f.args])] + [x for x in args if type(x) is not kind]
    work = _dedupe_sets(_sorted_sets(args))
    from .fancysets import ImageSet, _merged_families
    if sum(1 for s in work if isinstance(s, ImageSet)) > 1:
        # (the families step*k + offset of the integers which make up the residues of a smaller step joined)
        work = _dedupe_sets(_merged_families(work))
    changed = True
    while changed:
        changed = False
        for s in work:
            for t in work:
                if t is s:
                    continue
                new = _union_sets(s, t)
                if new is None:
                    continue
                rest = [w for w in work if w is not s and w is not t]
                work = _dedupe_sets(rest + (new if isinstance(new, list) else [new]))
                changed = True
                break
            if changed:
                break
    if len(work) == 1:
        return work[0]
    return Union(*work)


# PORTED FROM SYMPY: sympy/sets/handlers/intersection.py:intersection_sets
def _intersection_sets(a: Set, b: Set) -> Optional[Set]:
    """The intersection of two sets when a rule applies."""
    if isinstance(a, Interval) and isinstance(b, Interval):
        if a == Interval(NegativeInfinity(), oo, True, True):
            l_, r_ = a.left, a.right
            if l_.is_real or isinstance(l_, (NegativeInfinity, Infinity)) or r_.is_real \
                    or isinstance(r_, (NegativeInfinity, Infinity)):
                return b
        if not a._is_comparable(b):
            return None
        # (not SymPy's, where the comparison of two numbers is decided: the first of the ends was taken for the
        # greater one, Interval(LambertW(1), oo) & Interval.open(0, oo) was Interval.open(0, oo))
        first_to_end, second_to_end = _order_of_ends(a.start, b.end), _order_of_ends(b.start, a.end)
        starts, ends = _order_of_ends(a.start, b.start), _order_of_ends(a.end, b.end)
        if first_to_end is None or second_to_end is None or starts is None or ends is None:
            return None
        if first_to_end <= 0 and second_to_end <= 0:
            if starts < 0:
                start, left_open = b.start, b.left_open
            elif starts > 0:
                start, left_open = a.start, a.left_open
            else:
                start = a.start
                if a.start != b.start:   # SymPy's not _aresame
                    if b.start.has(Float) and not a.start.has(Float):
                        start = b.start
                    elif a.start.has(Float) and not b.start.has(Float):
                        start = a.start
                    else:
                        first = ordered([a, b])[0]
                        assert isinstance(first, Interval)
                        start = first.start
                left_open = a.left_open or b.left_open
            if ends < 0:
                end, right_open = a.end, a.right_open
            elif ends > 0:
                end, right_open = b.end, b.right_open
            else:
                end = a.end
                if a.end != b.end:
                    if b.end.has(Float) and not a.end.has(Float):
                        end = b.end
                    elif a.end.has(Float) and not b.end.has(Float):
                        end = a.end
                    else:
                        first = ordered([a, b])[0]
                        assert isinstance(first, Interval)
                        end = first.end
                right_open = a.right_open or b.right_open
            if (end - start).is_zero is True and (left_open or right_open):
                return EmptySet
            return interval(start, end, left_open, right_open)
        return EmptySet
    if isinstance(a, EmptySetClass):
        return EmptySet
    if isinstance(a, UniversalSetClass):
        return b
    # PORTED FROM SYMPY: sympy/sets/handlers/intersection.py:intersection_sets (ProductSet, ProductSet)
    if isinstance(a, ProductSet) and isinstance(b, ProductSet):
        if len(a.sets) != len(b.sets):
            return EmptySet
        return product_set(*[intersection(i, j) for i, j in zip(a.sets, b.sets)])
    if isinstance(a, FiniteSet) and isinstance(b, FiniteSet):
        return finite_set(*[e for e in a.elements if e in b.elements])
    if isinstance(a, FiniteSet):
        kept: list[Expr] = []
        for el in a.elements:
            c = b.contains(el)
            if c is true:
                kept.append(el)
            elif c is not false:
                return None   # SymPy's TypeError on `el in b`
        return finite_set(*kept)
    # the condition sets, the named sets and the images of the integers
    from .conditionset import _condition_intersection
    from .fancysets import _image_intersection
    found = _condition_intersection(a, b)
    return found if found is not None else _image_intersection(a, b)


def _handle_finite_sets(args: list[Set]) -> Optional[Set]:
    """SymPy's ``Intersection._handle_finite_sets``: the elements of the
    finite sets (of expressions, of points, of sets) in all the sets, with
    the undecided ones kept."""
    fs_args = [s for s in args if isinstance(s, (FiniteSet, PointSet, SetOfSets))]
    others = [s for s in args if not isinstance(s, (FiniteSet, PointSet, SetOfSets))]
    if not fs_args:
        return None
    fs_sets: list[list[Basic]] = [list(fs.args) for fs in fs_args]
    all_elements: list[Basic] = []
    for fs in fs_sets:
        for e in fs:
            if e not in all_elements:
                all_elements.append(e)
    definite: list[Basic] = []
    for e in all_elements:
        inall = fuzzy_and(_fuzzy_bool(_member(s, e)) for s in args)
        if inall is True and e not in definite:
            definite.append(e)
        if inall is not None:
            for fs in fs_sets:
                if e in fs:
                    fs.remove(e)
    fs_elements: list[Basic] = []
    for fs in fs_sets:
        for e in fs:
            if e not in fs_elements:
                fs_elements.append(e)
    fs_symsets: list[Set] = [_finite_of(fs) for fs in fs_sets]
    while fs_elements:
        for e in fs_elements:
            infs = fuzzy_and(_fuzzy_bool(_member(s, e)) for s in fs_symsets)
            if infs is True and e not in definite:
                definite.append(e)
            if infs is not None:
                for n, fs in enumerate(fs_sets):
                    if e in fs:
                        fs.remove(e)
                        fs_symsets[n] = _finite_of(fs)
                fs_elements.remove(e)
                break
        else:
            break
    if not all(fs_sets):
        fs_sets = [[]]
    if definite:
        fs_sets = [fs + [d for d in definite if d not in fs] for fs in fs_sets]
    if fs_sets == [[]]:
        return EmptySet
    sets: list[Set] = [_finite_of(fs) for fs in fs_sets]
    every: list[Basic] = [e for fs in fs_sets for e in fs]
    others = [o for o in others if not all(_fuzzy_bool(_member(o, e)) is True for e in every)]
    if others:
        rest = intersection(*others)
        if rest is EmptySet:
            return EmptySet
        if isinstance(rest, Intersection):
            sets.extend(rest.sets)
        else:
            sets.append(rest)
    if len(sets) == 1:
        return sets[0]
    return Intersection(*sets)


# PORTED FROM SYMPY: sympy/sets/sets.py:simplify_intersection
def intersection(*sets: SetLike) -> Set:
    """The intersection, evaluated (SymPy's ``Intersection``; a Python set
    or frozenset is the finite set of its elements, as in SymPy)."""
    args: list[Set] = []
    for given in sets:
        if not isinstance(given, (Set, AbstractSet)):
            raise TypeError('Input args to Intersection must be Sets')
        s = _to_set(given)
        args.extend(s.sets if isinstance(s, Intersection) else [s])
    args = _dedupe_sets(args)
    ordered_args = ordered(args)
    args = [s for s in ordered_args if isinstance(s, Set)]
    if not args:
        return UniversalSet
    if EmptySet in args:
        return EmptySet
    rv = _handle_finite_sets(args)
    if rv is not None:
        return rv
    for s in args:
        if isinstance(s, Union):
            other_sets = [o for o in args if o is not s]
            if other_sets:
                other = intersection(*other_sets)
                return union(*[intersection(arg, other) for arg in s.sets])
            return union(*s.sets)
    for s in args:
        if isinstance(s, Complement):
            rest = [o for o in args if o is not s] + [s.args_sets[0]]
            return complement(intersection(*rest), s.args_sets[1])
    work = list(args)
    changed = True
    while changed:
        changed = False
        for s in work:
            for t in work:
                if t is s:
                    continue
                new = _intersection_sets(s, t)
                if new is None:
                    continue
                work = _dedupe_sets([w for w in work if w is not s and w is not t] + [new])
                changed = True
                break
            if changed:
                break
    if len(work) == 1:
        return work[0]
    return Intersection(*work)


def complement(a: SetLike, b: SetLike) -> Set:
    """``a - b``, evaluated (SymPy's ``Complement``; a Python set or
    frozenset is the finite set of its elements, as in SymPy)."""
    return _complement_sets(_to_set(a), _to_set(b))


# PORTED FROM SYMPY: sympy/sets/sets.py:Complement.reduce
def _complement_sets(a: Set, b: Set) -> Set:
    if b == UniversalSet or a.is_subset(b) is True:
        return EmptySet
    if isinstance(b, Union):
        return intersection(*[s.complement(a) for s in b.sets])
    result = b._complement(a)
    if result is not None:
        return result
    from .conditionset import _condition_complement
    result = _condition_complement(a, b)
    if result is not None:
        return result
    return Complement(a, b)


# PORTED FROM SYMPY: sympy/sets/handlers/issubset.py:is_subset_sets
def _is_subset_sets(a: Set, b: Set) -> Truth:
    """The subset rules between intervals and unions of intervals. They
    find a point of ``a`` outside of ``b``: ``a`` is known not to be empty,
    and to have a positive length for the rules which may be wrong at a
    single point (not SymPy's, for which ``Interval(0, x)`` is no subset of
    ``Interval(1, 2)``: it is at ``x = -1``, sympy/sympy#31288 A6)."""
    if not isinstance(a, Interval) or a.is_empty is not False:
        return None
    if isinstance(b, Interval):
        if _fuzzy_bool(a.start < b.start) is True:
            return False
        if _fuzzy_bool(a.end > b.end) is True:
            return False
        if b.left_open and not a.left_open and _fuzzy_bool(_eq(a.start, b.start)) is True:
            return False
        if b.right_open and not a.right_open and _fuzzy_bool(_eq(a.end, b.end)) is True:
            return False
        return None
    if a.measure.is_zero is not False:
        return None
    if isinstance(b, FiniteSet):
        return False
    from .fancysets import ImageSet, NaturalsClass, Naturals0Class, IntegersClass, RationalsClass
    if isinstance(b, (NaturalsClass, Naturals0Class, IntegersClass, RationalsClass)) \
            or (isinstance(b, ImageSet) and b.is_finite_set is False and len(b.variables) == 1
                and len(b.base_sets) == 1 and isinstance(b.base_sets[0], (NaturalsClass, Naturals0Class, IntegersClass))):
        # (SymPy's rules for an interval in the rationals and in a Range: a set of numbers which is countable)
        return False
    if isinstance(b, Union):
        if all(isinstance(s, (Interval, FiniteSet)) for s in b.sets):
            intervals = [s for s in b.sets if isinstance(s, Interval)]
            if all(_fuzzy_bool(a.start < s.start) is True for s in intervals):
                return False
            if all(_fuzzy_bool(a.end > s.end) is True for s in intervals):
                return False

            def no_overlap(s1: Interval, s2: Interval) -> Truth:
                return fuzzy_or([_fuzzy_bool(s1.end <= s2.start), _fuzzy_bool(s1.start >= s2.end)])
            if all(no_overlap(s, a) for s in intervals):
                return False
        return None
    return None


def _eq(a: Expr, b: Expr) -> Boolean:
    from sympy_extras.core.relational import eq
    return eq(a, b)



#: the most tuples of a product of finite sets which ``is_subset`` checks one by one
_ITERATED_TUPLES: Final[int] = 1000


# PORTED FROM SYMPY: sympy/sets/sets.py:ProductSet
class ProductSet(Set):
    """The Cartesian product of sets, unevaluated (``product_set``
    evaluates); its elements are tuples."""

    __slots__ = ('_sets',)

    is_ProductSet = True

    def __init__(self, *sets: Set) -> None:
        self._sets: Final[tuple[Set, ...]] = sets
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._sets

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return product_set(*[a for a in args if isinstance(a, Set)])

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'ProductSet(%s)' % ', '.join(printer.doprint(s) for s in self._sets)

    @property
    def is_empty(self) -> Truth:
        return fuzzy_or(s.is_empty for s in self._sets)

    # PORTED FROM SYMPY: sympy/sets/sets.py:ProductSet.is_finite_set
    @property
    def is_finite_set(self) -> Truth:
        all_finite = fuzzy_and(s.is_finite_set for s in self._sets)
        return fuzzy_or([self.is_empty, all_finite])

    def _contains(self, other: Expr) -> Optional[Boolean]:
        # the elements are tuples: an expression is not one, but a symbol
        # may stand for one (:func:`_may_be_a_tuple`)
        return None if _may_be_a_tuple(other) else false

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        return false

    # PORTED FROM SYMPY: sympy/sets/sets.py:ProductSet._contains
    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        if len(other.args) != len(self._sets):
            return false
        return and_(*[_member(s, c) for s, c in zip(self._sets, other.args)])

    # PORTED FROM SYMPY: sympy/sets/handlers/issubset.py:is_subset_sets (ProductSet, ProductSet)
    def _eval_is_subset(self, other: Set) -> Truth:
        if not isinstance(other, ProductSet):
            # a product of finite sets given by their elements, of a few tuples: each of them (SymPy iterates any
            # product, and raised TypeError for [x, y] x {1} and did not end for (Naturals & [0, x]) x {1},
            # sympy/sympy#32183 TA12; here {1} x {1} was not found a subset of {(1, 1)})
            factors = [finite_elements(s) for s in self._sets]
            size = 1
            for f in factors:
                size *= len(f) if f is not None else _ITERATED_TUPLES + 1
            if size > _ITERATED_TUPLES:
                return None
            return fuzzy_and(_fuzzy_bool(other.contains(t)) for t in self)
        # (not SymPy's, which says False for a product with a factor which
        # may be empty: the empty product is a subset of any set)
        if len(self._sets) != len(other.sets):
            return False if self.is_empty is False else None
        found = fuzzy_and(s.is_subset(t) for s, t in zip(self._sets, other.sets))
        return None if found is False and self.is_empty is not False else found

    def _factors(self) -> list[tuple[Basic, ...]]:
        factors: list[tuple[Basic, ...]] = []
        for s in self._sets:
            elements = finite_elements(s)
            if elements is None:
                raise TypeError('the product %s of a set which is not finite is not iterable' % (self,))
            factors.append(elements)
        return factors

    # PORTED FROM SYMPY: sympy/sets/sets.py:ProductSet.__iter__ (finite factors)
    def __iter__(self) -> Iterator[Tuple]:
        """The tuples of a product of finite sets, in the order of
        ``itertools.product`` (``TypeError`` for another factor)."""
        for combination in product(*self._factors()):
            yield Tuple(*combination)

    def __len__(self) -> int:
        size = 1
        for f in self._factors():
            size *= len(f)
        return size


# PORTED FROM SYMPY: sympy/sets/sets.py:ProductSet.__new__
def product_set(*sets: SetLike) -> Set:
    """The Cartesian product, evaluated (empty when a factor is; a Python
    set or frozenset is the finite set of its elements, as in SymPy)."""
    if not sets:
        raise ValueError('the product of no set is not ported (SymPy gives FiniteSet(()))')
    factors = [_to_set(s) for s in sets]
    if any(isinstance(s, EmptySetClass) for s in factors):
        return EmptySet
    return ProductSet(*factors)


class PointSet(Set):
    """A finite set of points, tuples of expressions (SymPy's ``FiniteSet``
    of ``Tuple``; ``point_set`` evaluates: no duplicates, empty is
    :data:`EmptySet`)."""

    __slots__ = ('_points',)

    def __init__(self, *points: Tuple) -> None:
        self._points: Final[tuple[Tuple, ...]] = points
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._points

    @property
    def points(self) -> tuple[Tuple, ...]:
        return self._points

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        return PointSet(*[_as_point(a) for a in args])

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return point_set(*[_as_point(a) for a in args])

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_FiniteSet
    def _sympystr(self, printer: NodePrinter) -> str:
        items = sorted(self._points, key=total_key)
        return '{' + ', '.join(printer.doprint(p) for p in items) + '}'

    def __iter__(self) -> Iterator[Tuple]:
        return iter(self._points)

    def __len__(self) -> int:
        return len(self._points)

    @property
    def is_empty(self) -> Truth:
        return len(self._points) == 0

    @property
    def is_finite_set(self) -> Truth:
        return True

    # PORTED FROM SYMPY: sympy/core/relational.py:_eval_is_eq (Tuple and Expr, Symbol, AppliedUndef)
    def _contains(self, other: Expr) -> Optional[Boolean]:
        # SymPy's Eq of a tuple and an expression is false, and undecided
        # for a symbol or an undefined function, which may stand for a
        # tuple (the bug: x was no element of {(1, 2), (3, 4)}, and {x} no
        # element of its power set; SymPy leaves both undecided)
        return None if _may_be_a_tuple(other) else false

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        return false

    # PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._contains (the equations of tuples, coordinate by coordinate)
    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        if other in self._points:
            return true
        found = [_points_equal(p, other) for p in self._points]
        if any(f is true for f in found):
            return true
        if any(f is None for f in found):
            return None
        return or_(*[f for f in found if f is not None])

    # PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._eval_is_subset
    def _eval_is_subset(self, other: Set) -> Truth:
        # (each point an element of the other set; a point is not a number,
        # nor an element of an interval, but an element which is a symbol
        # may stand for one)
        return fuzzy_and(_fuzzy_bool(other.contains(p)) for p in self._points)

    def _complement(self, other: Set) -> Optional[Set]:
        return _finite_complement(self, other)


def _may_be_a_tuple(e: Expr) -> bool:
    """Whether the expression may stand for a tuple (a point): a symbol
    or an undefined function applied (SymPy's ``Eq`` of a tuple and one
    of these is undecided, of a tuple and another expression false),
    unless its assumptions make it a number (``Symbol('t', real=True)``,
    which SymPy leaves undecided too).

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.sets.sets import _may_be_a_tuple
    >>> x, t, f = Symbol('x'), Symbol('t', real=True), Function('f')
    >>> _may_be_a_tuple(x), _may_be_a_tuple(f(x)), _may_be_a_tuple(t), _may_be_a_tuple(x + 1)
    (True, True, False, False)
    """
    from sympy_extras.core.function import AppliedUndef
    from sympy_extras.core.symbol import Symbol
    if not isinstance(e, (Symbol, AppliedUndef)):
        return False
    return e.is_complex is not True and e.is_extended_real is not True


def _elements_equal(u: Basic, v: Basic) -> Optional[Boolean]:
    """SymPy's ``Eq`` of two elements of sets (expressions, tuples, sets):
    a condition, ``None`` when it is not decided (a tuple and a symbol,
    which may stand for one)."""
    if u == v:
        return true
    if isinstance(u, Expr) and isinstance(v, Expr):
        return _eq(u, v)
    if isinstance(u, Tuple) and isinstance(v, Tuple):
        return _points_equal(u, v)
    if isinstance(u, Set) and isinstance(v, Set):
        equal = _set_equal(u, v)
        return None if equal is None else (true if equal else false)
    if isinstance(u, Tuple) and isinstance(v, Expr):
        u, v = v, u
    if isinstance(u, Expr) and isinstance(v, Tuple):
        return None if _may_be_a_tuple(u) else false
    # (a set and an expression or a tuple: SymPy's Eq is false)
    return false


def _points_equal(a: Tuple, b: Tuple) -> Optional[Boolean]:
    """SymPy's ``Eq`` of two tuples: false for tuples of different
    lengths, the equations of the coordinates otherwise."""
    if len(a.args) != len(b.args):
        return false
    parts: list[Boolean] = []
    undecided = False
    for u, v in zip(a.args, b.args):
        e = _elements_equal(u, v)
        if e is false:
            return false
        if e is None:
            undecided = True
        else:
            parts.append(e)
    return None if undecided else and_(*parts)


def _finite_complement(subtracted_set: Set, other: Set) -> Optional[Set]:
    """``other - subtracted_set`` for a finite set of points or of sets
    (SymPy's ``FiniteSet._complement``): with ``other`` finite, the
    elements of ``other`` not surely subtracted minus the subtracted
    elements which may be in ``other``; when none of the subtracted
    elements is decided, the elements of ``other`` which are surely not
    subtracted apart (``Set._complement``: ``{1, x} - {(1, 2), (3, 4)}`` is
    ``{1}`` and the complement of ``{x}``)."""
    mine = finite_elements(subtracted_set)
    theirs = finite_elements(other)
    if mine is None or theirs is None or isinstance(other, EmptySetClass):
        return Set._complement(subtracted_set, other)
    left = [i for i in theirs if _member(subtracted_set, i) is not true]
    subtracted = [i for i in mine if _member(other, i) is not false]
    if len(left) == len(theirs) and len(subtracted) == len(mine):
        return Set._complement(subtracted_set, other)
    return complement(_finite_of(left), _finite_of(subtracted))


def _as_point(b: Basic) -> Tuple:
    if not isinstance(b, Tuple):
        raise TypeError('a point is a tuple, got %s' % (b,))
    return b


# PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet.__new__
def point_set(*points: TUnion[Tuple, tuple[ExprLike, ...]]) -> Set:
    """The finite set of points, evaluated: duplicates removed, in SymPy's
    canonical order, empty is :data:`EmptySet` (a Python tuple is a
    point)."""
    unique: list[Tuple] = []
    for given in points:
        p = given if isinstance(given, Tuple) else Tuple(*given)
        if p not in unique:
            unique.append(p)
    if not unique:
        return EmptySet
    return PointSet(*[p for p in ordered(unique) if isinstance(p, Tuple)])


def _set_equal(a: Set, b: Set) -> Truth:
    """Whether two sets are equal (each a subset of the other)."""
    if a == b:
        return True
    return fuzzy_and([a.is_subset(b), b.is_subset(a)])


# PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet (of sets)
class SetOfSets(Set):
    """A finite set of sets (SymPy's ``FiniteSet`` of sets, as the power
    set of a finite set rewritten; ``set_of_sets`` evaluates: no
    duplicates, empty is :data:`EmptySet`).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.sets import EmptySet, finite_set, interval, set_of_sets
    >>> x = Symbol('x')
    >>> s = set_of_sets(finite_set(1), EmptySet, finite_set(1))
    >>> s, set_of_sets(EmptySet, interval(0, 1)), len(s)
    (FiniteSet(EmptySet, {1}), {EmptySet, Interval(0, 1)}, 2)
    >>> s.contains(EmptySet), s.contains(finite_set(2)), s.contains(finite_set(x)), s.contains(x)
    (True, False, Contains({x}, FiniteSet(EmptySet, {1})), False)
    """

    __slots__ = ('_elements',)

    def __init__(self, *elements: Set) -> None:
        self._elements: Final[tuple[Set, ...]] = elements
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return self._elements

    @property
    def elements(self) -> tuple[Set, ...]:
        return self._elements

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        return SetOfSets(*[_as_set(a) for a in args])

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return set_of_sets(*[_as_set(a) for a in args])

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_FiniteSet
    def _sympystr(self, printer: NodePrinter) -> str:
        items = sorted(self._elements, key=total_key)
        body = ', '.join(printer.doprint(e) for e in items)
        if any(e.has(FiniteSet, PointSet, SetOfSets) for e in items):
            return 'FiniteSet(%s)' % body
        return '{' + body + '}'

    def __iter__(self) -> Iterator[Set]:
        return iter(self._elements)

    def __len__(self) -> int:
        return len(self._elements)

    @property
    def is_empty(self) -> Truth:
        return len(self._elements) == 0

    @property
    def is_finite_set(self) -> Truth:
        return True

    def _contains(self, other: Expr) -> Optional[Boolean]:
        # the elements are sets: SymPy's Eq of a set and an expression is
        # false (a symbol too)
        return false

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        # a tuple is not a set
        return false

    def _complement(self, other: Set) -> Optional[Set]:
        return _finite_complement(self, other)

    # PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._contains (the equations of sets decided by inclusion)
    def _contains_set(self, other: Set) -> Optional[Boolean]:
        if other in self._elements:
            return true
        found = [_set_equal(e, other) for e in self._elements]
        if any(f is True for f in found):
            return true
        if all(f is False for f in found):
            return false
        return None

    # PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._eval_is_subset
    def _eval_is_subset(self, other: Set) -> Truth:
        results: list[Truth] = []
        for e in self._elements:
            c = other._contains_set(e)
            results.append(None if c is None else _fuzzy_bool(c))
        return fuzzy_and(results)


def _as_set(b: Basic) -> Set:
    if not isinstance(b, Set):
        raise TypeError('an element of a set of sets is a set, got %s' % (b,))
    return b


# PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet.__new__
def set_of_sets(*elements: SetLike) -> Set:
    """The finite set of sets, evaluated: duplicates removed, in SymPy's
    order (by infimum), empty is :data:`EmptySet` (a Python set or
    frozenset is the finite set of its elements)."""
    unique: list[Set] = []
    for given in elements:
        e = _to_set(given)
        if e not in unique:
            unique.append(e)
    if not unique:
        return EmptySet
    return SetOfSets(*_sorted_sets(unique))


def finite_elements(s: Set) -> Optional[tuple[Basic, ...]]:
    """The elements of a finite set given by its elements (the empty set,
    a :class:`FiniteSet`, a :class:`PointSet`, a :class:`SetOfSets`),
    ``None`` for another set."""
    if isinstance(s, (EmptySetClass, FiniteSet, PointSet, SetOfSets)):
        return s.args
    return None


def _finite_of(elements: Sequence[Basic]) -> Set:
    """The finite set of ``elements``, of their kind (SymPy's
    ``self.func(*elements)``; the union of a set of each kind for
    elements of several kinds)."""
    items: list[FiniteElement] = []
    for e in elements:
        if not isinstance(e, (Expr, Tuple, Set)):
            raise TypeError('an element of a set is an expression, a tuple or a set, got %s' % (e,))
        items.append(e)
    return finite_set(*items)
