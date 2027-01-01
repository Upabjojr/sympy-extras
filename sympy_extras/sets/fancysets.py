"""The named sets of numbers on the typed core: the natural numbers (from 1
and from 0), the integers, the rationals and the complex numbers
(:data:`~sympy_extras.sets.sets.Reals` is in :mod:`~sympy_extras.sets.sets`).

Ported from SymPy's ``sympy.sets.fancysets``, as far as the memberships
go: each set is a singleton which decides the membership of an
expression from its assumptions (``contains(2, Integers)`` is ``True``,
``contains(x, Integers)`` stays unevaluated), and of a number from its
value too. The named sets are ordered (``Naturals`` is a subset of
``Integers``, ...) as SymPy orders them.

The images of sets (:class:`ImageSet`, :func:`image_set`) are written
by the variables and the image of their function. The images ``p*k + q``
of the integers (the families, with parameters in ``p`` and ``q``), the
lattices ``a*m + b*n + c`` and the polynomial images of the integers have
their memberships (conditions where they are not decided), and the
families their intersections, unions and complements, which SymPy does
not have but for the intersection of two families (by its Diophantine
solver; the linear equation is solved here by the extended Euclidean
algorithm): see "Images of the integers, lattices and condition sets" in
``docs/conventions.md``.

Examples
========

>>> from sympy_extras.core import Symbol, Rational, sqrt
>>> from sympy_extras.sets import Integers, Naturals0, Rationals, contains
>>> x = Symbol('x')
>>> contains(2, Integers), contains(Rational(1, 2), Integers), contains(x, Integers)
(True, False, Contains(x, Integers))
>>> contains(0, Naturals0), contains(sqrt(2), Rationals)
(True, False)
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/sets/fancysets.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the singletons, their memberships and the relations
# of Naturals, Naturals0 and Integers, and ImageSet
# without SymPy's rules of membership and iteration (no ranges; the
# memberships, intersections, unions and complements of the images of the
# integers are original code); the function of an ImageSet is its
# variables and its image (a tuple of expressions for a function with
# tuple values); Complexes decides by is_complex instead of the real and
# imaginary parts of a CartesianComplexRegion.
# ---------------------------------------------------------------------
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Final, Iterable, Mapping, Optional, Sequence, Union as TUnion

from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.fuzzy import fuzzy_and, fuzzy_or
from sympy_extras.core.logic import Boolean, and_, false, or_, true
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, oo
from sympy_extras.core.sorting import ClassKey
from sympy_extras.core.symbol import Dummy, Symbol

from .sets import (EmptySet, EmptySetClass, FiniteSet, Intersection, Interval, Set, SetLike, finite_set, interval,
                   intersection, union)

#: the signature of the function of an image set: a symbol, or a tuple of
#: signatures which unpacks a tuple (SymPy's ``Lambda(((x, y),), x)``
#: takes one argument, a pair)
Signature = TUnion[Symbol, Tuple, tuple['Signature', ...]]

__all__ = ['NaturalsClass', 'Naturals0Class', 'IntegersClass', 'RationalsClass', 'ComplexesClass',
           'Naturals', 'Naturals0', 'Integers', 'Rationals', 'Complexes', 'ImageSet', 'image_set']


def _tfn(value: Optional[bool]) -> Optional[Boolean]:
    """SymPy's ``tfn``: ``true``, ``false`` or ``None``."""
    if value is None:
        return None
    return true if value else false


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals.as_relational, Integers.as_relational
def _integer_relation(x: Expr, low: Expr) -> Boolean:
    """``x`` is an integer greater than ``-oo`` (``low`` is ``-oo``) or at
    least ``low``, and less than ``oo``: SymPy's ``Eq(floor(x), x)`` with
    the bounds, which also keep out the complex numbers whose parts are
    integers (``floor(1 + I)`` is ``1 + I``)."""
    from sympy_extras.core.logic import and_
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.integers import floor
    lower = low < x if isinstance(low, NegativeInfinity) else x >= low
    return and_(eq(floor(x), x), lower, x < oo)


class _NamedSet(Set):
    """A singleton set of numbers, printed by its name."""

    __slots__ = ()

    #: the printed name (SymPy's)
    set_name: str = ''

    @property
    def args(self) -> tuple[Basic, ...]:
        return ()

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, cls.set_name)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self

    def _sympystr(self, printer: NodePrinter) -> str:
        return self.set_name

    @property
    def is_empty(self) -> Optional[bool]:
        return False

    @property
    def is_finite_set(self) -> Optional[bool]:
        return False

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        # a set is not a number
        return false

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        # a tuple is not a number
        return false

    def _eval_is_subset(self, other: Set) -> Optional[bool]:
        """The inclusions of the named sets (SymPy's, through its
        ``Range``: ``Naturals`` is a subset of ``Integers``, the
        ``Integers`` of the ``Rationals``, ...), and of the integers in an
        image ``step*k + offset`` of them (:func:`_family_subset`)."""
        mine, theirs = _rank(self), _rank(other)
        if mine is not None and theirs is not None:
            return mine <= theirs
        if isinstance(self, IntegersClass):
            f, g = _family(self), _family(other)
            if f is not None and g is not None:
                return _family_subset(f, g)
        return None


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals
class NaturalsClass(_NamedSet):
    """The natural numbers ``1, 2, 3, ...`` (the singleton :data:`Naturals`)."""

    __slots__ = ()

    set_name = 'Naturals'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        integer = _integer_truth(other)
        if other.is_positive and integer:
            return true
        if integer is False or other.is_positive is False:
            return false
        return None

    def _inf(self) -> Expr:
        return Integer(1)

    def _sup(self) -> Expr:
        return oo

    # PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals.as_relational
    def as_relational(self, x: Expr) -> Boolean:
        """``x`` is an integer, at least the infimum, and finite (it
        raised ``NotImplementedError``, sympy/sympy#32183 TF9).

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.sets import Naturals, Naturals0
        >>> x = Symbol('x')
        >>> Naturals.as_relational(x), Naturals0.as_relational(x)
        ((x >= 1) & (x < oo) & Eq(floor(x), x), (x >= 0) & (x < oo) & Eq(floor(x), x))
        """
        return _integer_relation(x, self._inf())


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals0
class Naturals0Class(_NamedSet):
    """The natural numbers with zero (the singleton :data:`Naturals0`)."""

    __slots__ = ()

    set_name = 'Naturals0'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        integer = _integer_truth(other)
        if integer and other.is_nonnegative:
            return true
        if integer is False or other.is_nonnegative is False:
            return false
        return None

    def _inf(self) -> Expr:
        return Integer(0)

    def _sup(self) -> Expr:
        return oo

    # PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals.as_relational
    def as_relational(self, x: Expr) -> Boolean:
        return _integer_relation(x, self._inf())


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Integers
class IntegersClass(_NamedSet):
    """The integers (the singleton :data:`Integers`)."""

    __slots__ = ()

    set_name = 'Integers'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        # (a number is decided by its value too, as the ends of the intervals are: log(3)/log(2) was left
        # undecided, and so was log(3) in the image log(2)*k of the integers)
        return _tfn(_integer_truth(other))

    def _inf(self) -> Expr:
        return NegativeInfinity()

    def _sup(self) -> Expr:
        return oo

    def _complement(self, other: Set) -> Optional[Set]:
        """``other - Integers`` for an image of the integers
        (:func:`_families_complement`)."""
        f, g = _family(self), _family(other)
        if f is not None and g is not None:
            found = _families_complement(g, f, other)
            if found is not None:
                return found
        return Set._complement(self, other)

    # PORTED FROM SYMPY: sympy/sets/fancysets.py:Integers.as_relational
    def as_relational(self, x: Expr) -> Boolean:
        """``x`` is a finite real number equal to its floor (it raised
        ``NotImplementedError``, and so did the relations of the unions
        and intersections with the integers, sympy/sympy#32183 TF9).

        >>> from sympy_extras.core import Rational, Symbol
        >>> from sympy_extras.sets import Integers, finite_set, union
        >>> x = Symbol('x')
        >>> Integers.as_relational(x)
        (-oo < x) & (x < oo) & Eq(floor(x), x)
        >>> union(Integers, finite_set(Rational(1, 2))).as_relational(x)
        Eq(x, 1/2) | ((-oo < x) & (x < oo) & Eq(floor(x), x))
        """
        return _integer_relation(x, NegativeInfinity())


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Rationals
class RationalsClass(_NamedSet):
    """The rational numbers (the singleton :data:`Rationals`)."""

    __slots__ = ()

    set_name = 'Rationals'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return _tfn(other.is_rational)

    def _inf(self) -> Expr:
        return NegativeInfinity()

    def _sup(self) -> Expr:
        return oo


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Complexes
class ComplexesClass(_NamedSet):
    """The complex numbers (the singleton :data:`Complexes`)."""

    __slots__ = ()

    set_name = 'Complexes'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return _tfn(other.is_complex)


Naturals: Final[NaturalsClass] = NaturalsClass()
Naturals0: Final[Naturals0Class] = Naturals0Class()
Integers: Final[IntegersClass] = IntegersClass()
Rationals: Final[RationalsClass] = RationalsClass()
Complexes: Final[ComplexesClass] = ComplexesClass()


# PORTED FROM SYMPY: sympy/sets/fancysets.py:ImageSet
class ImageSet(Set):
    """The image of sets under a function: ``variables`` (a tuple of
    symbols, one for each base set) mapped to ``image``, an expression or
    a tuple of expressions (SymPy's ``ImageSet(Lambda(variables, image),
    *base_sets)``; unevaluated, :func:`image_set` evaluates)."""

    __slots__ = ('_variables', '_image', '_base_sets')

    def __init__(self, variables: Tuple, image: Basic, *base_sets: Set) -> None:
        if not all(isinstance(v, Symbol) for v in variables.args):
            raise TypeError('the variables of an ImageSet are symbols, got %s' % (variables,))
        if not (isinstance(image, Expr) or (isinstance(image, Tuple)
                                            and all(isinstance(e, Expr) for e in image.args))):
            raise TypeError('the image of an ImageSet is an expression or a tuple of them, got %s' % (image,))
        self._variables: Final[Tuple] = variables
        self._image: Final[Basic] = image
        self._base_sets: Final[tuple[Set, ...]] = base_sets
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._variables, self._image) + self._base_sets

    @property
    def bound_symbols(self) -> tuple[Symbol, ...]:
        return self.variables

    def _rename_bound(self, rule: Mapping[Basic, Basic]) -> Basic:
        # (the base sets are outside of the scope of the variables)
        variables = Tuple(*[rule.get(v, v) for v in self._variables.args])
        return self._rebuild((variables, self._image._xreplace_evaluated(rule), *self._base_sets))

    def _scopes(self) -> Iterable[tuple[Basic, frozenset[Symbol]]]:
        inside = frozenset(self.variables)
        parts: list[tuple[Basic, frozenset[Symbol]]] = [(self._variables, inside), (self._image, inside)]
        return parts + [(s, frozenset()) for s in self._base_sets]

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        variables, image, base_sets = _image_set_args(args)
        return ImageSet(variables, image, *base_sets)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        variables, image, base_sets = _image_set_args(args)
        return image_set(variables, image, *base_sets)

    def _subs_partial(self, old: Basic, new: Basic) -> Optional[Basic]:
        # The variables are bound: one is renamed to a symbol which occurs
        # nowhere in the set, but neither it nor an expression of the
        # variables is replaced by anything else; only their occurrences in
        # the base sets, which are outside of their scope, are (the bugs:
        # ImageSet(Lambda(n, n**2), Naturals).subs(n, 10) was {100},
        # ImageSet(Lambda(n, n*y), Naturals).subs(n, y) the set of the
        # squares, ImageSet(Lambda(n, n**2 + n), Interval(0, n)).subs(n, 1)
        # {2}; sympy/sympy#32183 TI7).
        variables = set(self.variables)
        if not (old.free_symbols & variables):
            return None
        if isinstance(new, Symbol) and old in variables and new not in variables and new not in self.free_symbols:
            return None
        base_sets = tuple(s._subs(old, new) for s in self._base_sets)
        if all(a is b for a, b in zip(base_sets, self._base_sets)):
            return self
        return self._evaluated((self._variables, self._image) + base_sets)

    @property
    def variables(self) -> tuple[Symbol, ...]:
        return tuple(v for v in self._variables.args if isinstance(v, Symbol))

    @property
    def image(self) -> Basic:
        """The value of the function: an expression or a tuple."""
        return self._image

    @property
    def base_sets(self) -> tuple[Set, ...]:
        return self._base_sets

    @property
    def free_symbols(self) -> set[Symbol]:
        result = self._image.free_symbols - set(self.variables)
        for s in self._base_sets:
            result |= s.free_symbols
        return result

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_ImageSet
    def _sympystr(self, printer: NodePrinter) -> str:
        variables = self.variables
        shown = printer.doprint(variables[0]) if len(variables) == 1 else \
            '(%s)' % ', '.join(printer.doprint(v) for v in variables)
        return 'ImageSet(Lambda(%s, %s), %s)' % (shown, printer.doprint(self._image),
                                                 ', '.join(printer.doprint(s) for s in self._base_sets))

    @property
    def is_empty(self) -> Optional[bool]:
        # the image of an empty set (whether the image of other sets is
        # empty is not decided: the function may be undefined on them, but
        # a linear function with finite coefficients is defined everywhere)
        empty = fuzzy_or(s.is_empty for s in self._base_sets)
        if empty is True:
            return True
        if empty is False and isinstance(self._image, Expr) \
                and _linear_parts(self._image, self.variables) is not None:
            return False
        return None

    @property
    def is_finite_set(self) -> Optional[bool]:
        """Whether the image is finite: the image of a finite set is, the
        image of an infinite set under a linear function with a coefficient
        which vanishes at no value of the parameters is not (that of one
        variable on an infinite base set; ``None`` otherwise)."""
        if self.is_empty is True or fuzzy_and(s.is_finite_set for s in self._base_sets) is True:
            return True
        if len(self._base_sets) == 1 and self._base_sets[0].is_finite_set is False \
                and isinstance(self._image, Expr):
            parts = _linear_parts(self._image, self.variables)
            if parts is not None and _nonzero(parts[0][0]) is True:
                return False
        return None

    def _contains(self, other: Expr) -> Optional[Boolean]:
        """SymPy solves the equation of the image: not ported, but for an
        image ``p*k + q`` of one set (``k`` in it is ``(other - q)/p``, with
        the case ``p = 0`` where ``p`` may vanish), a polynomial image of
        the integers, the natural numbers or the rationals with rational
        coefficients at a number (its rational roots), and a lattice
        ``a*m + b*n + c`` of the integers with numbers ``a``, ``b`` linearly
        independent over the reals (the coordinates of ``other - c``):
        conditions on the parameters and on ``other`` where they are not
        decided (0 and pi/2 in the families ``pi*k`` and ``2*pi*k + pi/2``
        were left undecided, and so were all the memberships with a
        symbol).

        >>> from sympy_extras.core import I, Symbol, pi
        >>> from sympy_extras.sets import Integers, contains, image_set
        >>> k, m, n, a, x = Symbol('k'), Symbol('m'), Symbol('n'), Symbol('a'), Symbol('x')
        >>> contains(x, image_set(k, 2*pi*k, Integers)), contains(4, image_set(k, k**2, Integers))
        (Contains(x/(2*pi), Integers), True)
        >>> contains(3, image_set(k, a*k + 1, Integers)), contains(1, image_set(k, a*k + 1, Integers))
        (Ne(a, 0) & Contains(2/a, Integers), True)
        >>> contains(1 + 2*I, image_set((m, n), m + n*I, Integers, Integers))
        True
        """
        # nothing is in the image of an empty set (the bug in SymPy: 3 was
        # in ImageSet(Lambda((x, y), x), Integers, EmptySet), whose
        # variable y does not occur in the image; sympy/sympy#32183 TI5)
        if self.is_empty:
            return false
        image = self._image
        if not isinstance(image, Expr):
            return None
        variables = self.variables
        if len(variables) == 1 and len(self._base_sets) == 1:
            k, base = variables[0], self._base_sets[0]
            parts = _linear_parts(image, (k,))
            if parts is not None and parts[0][0] != Integer(0):
                return _family_member(other, parts[0][0], parts[1], base)
            return _polynomial_member(other, image, k, base)
        if len(variables) >= 2 and all(s == Integers for s in self._base_sets):
            reduced = _reduced_lattice(self._variables, image, self._base_sets)
            if reduced is not None:
                return reduced.contains(other)
            return _lattice_member(other, image, variables)
        return None

    def as_relational(self, x: Expr) -> Boolean:
        """The condition that ``x`` is an element, for an image ``p*k + q``
        of one set with ``p`` nonzero at every value of the parameters: the
        relation of ``(x - q)/p`` in the base set (``NotImplementedError``
        for another image, as in SymPy).

        >>> from sympy_extras.core import Symbol, pi
        >>> from sympy_extras.sets import Integers, image_set, interval
        >>> k, x = Symbol('k'), Symbol('x')
        >>> image_set(k, pi*k + 1, interval(0, 1)).as_relational(x)
        (0 <= (x - 1)/pi) & ((x - 1)/pi <= 1)
        """
        if len(self.variables) == 1 and len(self._base_sets) == 1 and isinstance(self._image, Expr):
            parts = _linear_parts(self._image, self.variables)
            if parts is not None and _nonzero(parts[0][0]) is True:
                (p,), q = parts
                return self._base_sets[0].as_relational((x - q)/p)
        raise NotImplementedError('%s.as_relational' % type(self).__name__)

    def _eval_is_subset(self, other: Set) -> Optional[bool]:
        """The inclusions of the images ``step*k + offset`` of the integers
        in each other and in the named sets (:func:`_family_subset`)."""
        f = _family(self)
        if f is None:
            return None
        g = _family(other)
        if g is not None:
            return _family_subset(f, g)
        if _rank(other) == _COMPLEXES_RANK:
            return True
        if isinstance(other, Interval) or _rank(other) is not None:
            # (an infinite family is unbounded, and has at most one real element if it is not real)
            real = _family_real(self, f)
            if real is None or _nonzero(f.step) is not True:
                return None
            if real is not self:
                return False
            if isinstance(other, Interval) and other._is_whole_line():
                return True
            if isinstance(other, Interval) or isinstance(other, (NaturalsClass, Naturals0Class)):
                return False
        return None

    def _complement(self, other: Set) -> Optional[Set]:
        """``other - self``: for two images of the integers, ``other`` when
        they are disjoint, the other residues of the finer one when ``self``
        is part of ``other`` (at most :data:`_MAX_RESIDUES` of them), the
        complement of their common points when they are finitely many.

        >>> from sympy_extras.core import Symbol, pi
        >>> from sympy_extras.sets import Integers, complement, image_set
        >>> k = Symbol('k')
        >>> complement(Integers, image_set(k, 2*k, Integers)), complement(image_set(k, pi*k, Integers), image_set(k, 2*pi*k, Integers))
        (ImageSet(Lambda(k, 2*k + 1), Integers), ImageSet(Lambda(k, 2*pi*k + pi), Integers))
        """
        f, g = _family(self), _family(other)
        if f is not None and g is not None:
            found = _families_complement(g, f, other)
            if found is not None:
                return found
        return Set._complement(self, other)

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        # the images are expressions or tuples of them
        return false

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        # an image which is an expression is no tuple, nor a tuple of
        # another length (SymPy solves the equations of the image: not
        # ported)
        if not isinstance(self._image, Tuple) or len(self._image.args) != len(other.args) or self.is_empty:
            return false
        # a coordinate which is a tuple or a set is no value of a coordinate which is a number (SymPy raised
        # AttributeError on ((1, 2), 3) in the image of (a, b) on the integers, sympy/sympy#32183 TA21)
        for value, given in zip(self._image.args, other.args):
            if isinstance(given, (Tuple, Set)) and isinstance(value, Expr) and self._never_equal(value, given):
                return false
        return None

    def _never_equal(self, value: Expr, given: TUnion[Tuple, Set]) -> bool:
        """Whether the coordinate ``value`` of the image never equals the
        tuple or set ``given``: a variable on a base set of numbers (an
        interval, a named set, a finite set of expressions which are not
        symbols standing for tuples) is a number; a symbol which is not a
        variable is no set and may stand for a tuple (SymPy's ``Eq``,
        :func:`~sympy_extras.sets.sets._may_be_a_tuple`); an expression of
        another kind (a sum, a product, a number) is a number."""
        from .sets import FiniteSet, Interval, _may_be_a_tuple
        if isinstance(value, Symbol) and value in self.variables:
            base = self._base_sets[self.variables.index(value)]
            if isinstance(base, (Interval, _NamedSet)):
                return True
            return isinstance(base, FiniteSet) and not any(_may_be_a_tuple(e) for e in base.elements)
        return isinstance(given, Set) or not _may_be_a_tuple(value)


def _image_set_args(args: tuple[Basic, ...]) -> tuple[Tuple, Basic, list[Set]]:
    variables, image = args[0], args[1]
    if not isinstance(variables, Tuple):
        raise TypeError('the variables of an ImageSet are a tuple, got %s' % (variables,))
    base_sets = [s for s in args[2:] if isinstance(s, Set)]
    if len(base_sets) != len(args) - 2:
        raise TypeError('the base sets of an ImageSet are sets')
    return variables, image, base_sets


def _monotone_image(t: Symbol, f: Expr, base: Set) -> Optional[Set]:
    """The image of ``base``, a closed interval or an intersection of
    closed intervals with real ends, under ``f``, a polynomial in ``t``
    with numerical coefficients and no critical point inside the
    intersection ``H`` of the intervals with numerical ends: with ``L``
    and ``U`` the greatest start and the least end, the interval between
    ``f(L)`` and ``f(U)``. When the ends are symbolic, ``L <= U`` is not
    known: the interval is then the base set of a ``ConditionSet`` whose
    condition is ``L <= U`` (empty otherwise), except for an ``f``
    increasing on the whole real line, whose interval is empty when ``L >
    U``. The image of ``t**2`` on ``[-2, 0] & [x, y]`` is ``[Min(0, y)**2,
    Max(-2, x)**2]`` where ``Max(-2, x) <= Min(0, y)`` and empty elsewhere
    (sympy/sympy#31275 V224); ``None`` when not handled."""
    from sympy_extras.core.numbers import Number
    from sympy_extras.functions.elementary.miscellaneous import max_, min_
    from sympy_extras.polys.complexrootof import real_roots
    from .conditionset import condition_set
    from .sets import EmptySet, Intersection, Interval, interval
    parts = list(base.args) if isinstance(base, Intersection) else [base]
    intervals = [p for p in parts if isinstance(p, Interval)]
    if len(intervals) != len(parts) or any(p.left_open or p.right_open for p in intervals):
        return None
    if f.free_symbols != {t} or not f.is_polynomial(t):
        return None
    ends = [e for p in intervals for e in (p.start, p.end)]
    if any(e.is_extended_real is not True for e in ends):
        return None

    def numerical(e: Expr) -> bool:
        return isinstance(e, Number) or e.is_infinite is True and e.is_number is True

    starts = [p.start for p in intervals]
    stops = [p.end for p in intervals]
    lo: Expr = NegativeInfinity() if not any(numerical(e) for e in starts) else \
        max_(*[e for e in starts if numerical(e)])
    hi: Expr = oo if not any(numerical(e) for e in stops) else min_(*[e for e in stops if numerical(e)])
    if lo.is_comparable and hi.is_comparable and bool(lo > hi):
        return EmptySet
    derivative = f.diff(t)
    if derivative == Integer(0):
        return None
    try:
        critical = real_roots(derivative, t)
    except (ValueError, NotImplementedError):
        return None
    inside = sorted({r for r in critical if bool(r > lo) and bool(r < hi)}, key=lambda r: float(r))
    # a sample point of each piece between the critical points: the
    # derivative keeps its sign on every one (t**3 is increasing, 0 a
    # critical point)
    cuts: list[Expr] = [lo] + inside + [hi]
    signs: set[bool] = set()
    for left, right in zip(cuts, cuts[1:]):
        if left.is_infinite is True and right.is_infinite is True:
            probe: Expr = Integer(0)
        elif left.is_infinite is True:
            probe = right - 1
        elif right.is_infinite is True:
            probe = left + 1
        else:
            # a rational point between the ends, which may be algebraic
            from fractions import Fraction
            from sympy_extras.core.numbers import Rational
            middle = Fraction((float(left) + float(right))/2).limit_denominator(10**12)
            probe = Rational(middle.numerator, middle.denominator)
            if not (bool(probe > left) and bool(probe < right)):
                return None
        slope = derivative.subs(t, probe)
        if not isinstance(slope, Number) or slope == Integer(0):
            return None
        signs.add(bool(slope > 0))
    if len(signs) != 1:
        return None
    increasing = signs.pop()
    L = max_(*starts)
    U = min_(*stops)
    a, b = f.subs(t, L), f.subs(t, U)
    found = interval(a, b) if increasing else interval(b, a)
    if all(numerical(e) for e in ends):
        return found
    if increasing and lo.is_infinite is True and hi.is_infinite is True:
        return found
    from sympy_extras.core.symbol import Dummy
    return condition_set(Dummy('t'), L <= U, found)


def image_set(variables: Signature, image: TUnion[Basic, ExprLike, tuple[ExprLike, ...]], *base_sets: SetLike) -> Set:
    """The image of the base sets, evaluated as SymPy's ``ImageSet``
    constructor does: the base set itself for the identity, a single
    point for a constant function. Not SymPy's: the image of a closed
    interval, or of an intersection of closed intervals, under a
    polynomial with numerical coefficients monotone on the numerical part
    of the intersection is an interval (:func:`_monotone_image`), and the
    image of an empty set is empty whether or not the variables occur in
    the image (SymPy keeps ``ImageSet(Lambda((x, y), x), {3},
    EmptySet)``).

    The variables are bound: a substitution renames one to a symbol
    which occurs nowhere in the set and otherwise only replaces its
    occurrences in the base sets, outside of its scope (SymPy raises for
    a value, sympy/sympy#32183 TI7).

    The variables may be a symbol or a Python tuple of symbols and the
    image a Python tuple (a point), as SymPy's ``Lambda`` takes them, and
    a base set a Python set or frozenset, the finite set of its elements
    (known bugs, batch 34: they raised ``AttributeError``).

    A variable which is a tuple of symbols unpacks the tuples of its base
    set, as in SymPy's ``Lambda(((x, y),), x)``: on a product of as many
    sets, it is a variable on each factor (the image of a set of pairs
    being the image of the pairs of its factors); on a finite set of
    points, the union of the images at the points; on a union, the union
    of the images; another set of tuples raises ``NotImplementedError``.
    Not SymPy's either: the image under the projection to one variable
    is its base set when the other base sets are not empty (SymPy leaves
    ``ImageSet(Lambda((x, y), x), A, B)`` unevaluated, and took the
    projection ``Lambda(((x, y),), x)`` for the identity: the image of
    ``{1, 2} x {5, 6}`` was the product itself, sympy/sympy#32183 TA3).
    Not SymPy's either: a linear image ``a*m + b*n + ... + c`` of the
    integers in several variables whose coefficients are rational
    multiples of fewer numbers is written with one variable for each
    (:func:`_reduced_lattice`: ``2*m + 3*n`` is ``Integers``, ``2*pi*m +
    3*pi*n`` is ``pi*m``); SymPy leaves it as it is.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.sets import Integers, Naturals, finite_set, image_set, interval, product_set
    >>> x, y = Symbol('x'), Symbol('y')
    >>> image_set(x, x**2, interval(0, 2)), image_set((x,), (x, 2*x), {1})
    (Interval(0, 4), ImageSet(Lambda(x, (x, 2*x)), {1}))
    >>> image_set(((x, y),), x, product_set(finite_set(1, 2), finite_set(5, 6)))
    {1, 2}
    >>> image_set((x, y), x, Integers, Naturals), image_set(((x, y),), x + y, finite_set((1, 2), (3, 5)))
    (Integers, {3, 8})
    >>> from sympy_extras.sets import EmptySet, Naturals
    >>> n, y = Symbol('n'), Symbol('y')
    >>> image_set((x, y), x, {3}, EmptySet), image_set(n, n**2 + y, Naturals).subs({n: 10, y: 1})
    (EmptySet, ImageSet(Lambda(n, n**2 + 1), Naturals))
    """
    from .sets import _to_set
    if isinstance(variables, Tuple):
        signature = variables
    elif isinstance(variables, Symbol):
        signature = Tuple(variables)
    else:
        signature = Tuple(*variables)
    if isinstance(image, Basic):
        mapped = image
    elif isinstance(image, tuple):
        mapped = Tuple(*image)
    else:
        mapped = to_expr(image)
    return _image_set(signature, mapped, *[_to_set(b) for b in base_sets])


# PORTED FROM SYMPY: sympy/sets/fancysets.py:ImageSet.__new__
def _image_set(variables: Tuple, image: Basic, *base_sets: Set) -> Set:
    from .sets import EmptySet, finite_set, point_set
    if len(variables.args) != len(base_sets):
        raise ValueError('Incompatible signature')
    if any(isinstance(v, Tuple) for v in variables.args):
        return _unpacked_image(variables, image, base_sets)
    if not all(isinstance(v, Symbol) for v in variables.args):
        raise TypeError('the variables of an ImageSet are symbols or tuples of them, got %s' % (variables,))
    if len(base_sets) == 1 and variables.args == (image,):
        return base_sets[0]
    is_empty = fuzzy_or(s.is_empty for s in base_sets)
    if is_empty is True:
        # the image of an empty set, whatever the function (not SymPy's
        # constructor, which keeps ImageSet(Lambda((x, y), x), {3},
        # EmptySet) when the image has a variable; sympy/sympy#32183 TI5)
        return EmptySet
    if isinstance(image, Symbol) and image in variables.args:
        # (the projection to one variable: its base set, when none of the others is empty)
        position = variables.args.index(image)
        if all(s.is_empty is False for i, s in enumerate(base_sets) if i != position):
            return base_sets[position]
        if any(s.is_empty is True for s in base_sets):
            return EmptySet
    lattice = _reduced_lattice(variables, image, base_sets)
    if lattice is not None:
        return lattice
    if len(base_sets) == 1 and isinstance(variables.args[0], Symbol) and isinstance(image, Expr):
        monotone = _monotone_image(variables.args[0], image, base_sets[0])
        if monotone is not None:
            return monotone
    if not (set(variables.args) & image.free_symbols) and is_empty is False:
        if isinstance(image, Tuple):
            return point_set(image)
        if isinstance(image, Expr):
            return finite_set(image)
    return ImageSet(variables, image, *base_sets)


def _unpacked_image(variables: Tuple, image: Basic, base_sets: Sequence[Set]) -> Set:
    """The image under a function whose signature unpacks tuples (SymPy's
    ``Lambda(((x, y),), x)``): the first variable which is a tuple of
    signatures, on a product of as many sets, becomes a variable on each
    factor; on a finite set of points, the image is the union of the
    images with the coordinates of each point put in; on a union, the
    union of the images; the image of an empty base set is empty.
    ``ValueError`` for a point or a product of another length (no element
    matches the signature), ``NotImplementedError`` for another set."""
    from .sets import EmptySet, PointSet, ProductSet, Union, finite_set, point_set, union
    position = next(i for i, v in enumerate(variables.args) if isinstance(v, Tuple))
    unpacked = variables.args[position]
    base = base_sets[position]
    assert isinstance(unpacked, Tuple)
    before, after = list(variables.args[:position]), list(variables.args[position + 1:])
    sets_before, sets_after = list(base_sets[:position]), list(base_sets[position + 1:])
    if base.is_empty is True:
        return EmptySet
    if isinstance(base, ProductSet):
        if len(base.sets) != len(unpacked.args):
            raise ValueError('Incompatible signature: %s on %s' % (unpacked, base))
        return _image_set(Tuple(*(before + list(unpacked.args) + after)), image,
                          *(sets_before + list(base.sets) + sets_after))
    if isinstance(base, Union):
        return union(*[_image_set(variables, image, *(sets_before + [member] + sets_after)) for member in base.sets])
    if isinstance(base, PointSet):
        images: list[Set] = []
        for point in base.points:
            rule = _bound_values(unpacked, point)
            value = image._xreplace_evaluated(rule)
            if before or after:
                images.append(_image_set(Tuple(*(before + after)), value, *(sets_before + sets_after)))
            elif isinstance(value, Tuple):
                images.append(point_set(value))
            elif isinstance(value, Expr):
                images.append(finite_set(value))
            else:
                raise TypeError('the image of an ImageSet is an expression or a tuple of them, got %s' % (value,))
        return union(*images)
    raise NotImplementedError('the image of %s under a signature which unpacks tuples, %s' % (base, variables))


def _bound_values(signature: Tuple, point: Tuple) -> dict[Basic, Basic]:
    """The values of the symbols of a signature (a tuple of symbols and
    signatures) at a point of the same shape (``ValueError`` otherwise)."""
    if len(signature.args) != len(point.args):
        raise ValueError('Incompatible signature: %s at %s' % (signature, point))
    rule: dict[Basic, Basic] = {}
    for v, c in zip(signature.args, point.args):
        if isinstance(v, Tuple):
            if not isinstance(c, Tuple):
                raise ValueError('Incompatible signature: %s at %s' % (signature, point))
            rule.update(_bound_values(v, c))
        elif isinstance(v, Symbol):
            rule[v] = c
        else:
            raise TypeError('the variables of an ImageSet are symbols or tuples of them, got %s' % (signature,))
    return rule


# ---------------------------------------------------------------------------
# The images step*k + offset of the integers (the families), the lattices of
# several variables and the relations of the named sets. Not SymPy's but
# where marked: SymPy meets two images of the integers by solving the
# Diophantine equation of their values (diophantine), which is solved here
# by the extended Euclidean algorithm for the linear ones, and has no rule
# for the unions and the complements of images.


#: the most points of an image listed for its part in a bounded interval (as
#: :data:`sympy_extras.solvers.inequalities_integers.MAX_LISTED`)
_MAX_LISTED: Final[int] = 1000

#: the most families the complement of a family in a coarser one is written with
_MAX_RESIDUES: Final[int] = 12

#: the rank of ``Complexes`` in :func:`_rank`
_COMPLEXES_RANK: Final[int] = 5


class _Family:
    """The image ``step*k + offset`` of the integers ``k``: ``step`` and
    ``offset`` free of ``k`` and finite, ``step`` not the expression 0 (it
    may vanish at values of the parameters)."""

    __slots__ = ('variable', 'step', 'offset')

    def __init__(self, variable: Symbol, step: Expr, offset: Expr) -> None:
        self.variable: Final[Symbol] = variable
        self.step: Final[Expr] = step
        self.offset: Final[Expr] = offset


def _rank(s: Set) -> Optional[int]:
    """The place of a named set in ``Naturals < Naturals0 < Integers <
    Rationals < Reals < Complexes``, ``None`` for another set."""
    from .sets import RealsClass
    if isinstance(s, NaturalsClass):
        return 0
    if isinstance(s, Naturals0Class):
        return 1
    if isinstance(s, IntegersClass):
        return 2
    if isinstance(s, RationalsClass):
        return 3
    if isinstance(s, RealsClass) or (isinstance(s, Interval) and s._is_whole_line()):
        return 4
    if isinstance(s, ComplexesClass):
        return _COMPLEXES_RANK
    return None


def _unbounded(e: Expr) -> bool:
    """Whether an infinity or ``nan`` occurs in ``e``."""
    return e.has(Infinity, NegativeInfinity, ComplexInfinity, NaN)


def _linear_parts(image: Expr, variables: Sequence[Symbol]) -> Optional[tuple[list[Expr], Expr]]:
    """The coefficients and the constant term of ``image`` as a polynomial
    of degree at most one in ``variables``, finite and free of them;
    ``None`` for another image."""
    found = _cached_linear_parts(image, tuple(variables))
    return None if found is None else (list(found[0]), found[1])


@lru_cache(maxsize=4096)
def _cached_linear_parts(image: Expr, variables: tuple[Symbol, ...]) -> Optional[tuple[tuple[Expr, ...], Expr]]:
    found = _computed_linear_parts(image, variables)
    return None if found is None else (tuple(found[0]), found[1])


def _computed_linear_parts(image: Expr, variables: Sequence[Symbol]) -> Optional[tuple[list[Expr], Expr]]:
    from sympy_extras.core.add import add
    from sympy_extras.core.function import expand
    bound = set(variables)
    if not image.free_symbols & bound:
        return None
    coefficients: list[Expr] = []
    try:
        for v in variables:
            c = image.diff(v)
            if c.free_symbols & bound:
                return None
            coefficients.append(c)
    except (TypeError, ValueError, NotImplementedError):
        return None
    at_zero: dict[Basic, Basic] = {v: Integer(0) for v in variables}
    constant = as_expr(image._xreplace_evaluated(at_zero))
    if constant.free_symbols & bound or any(_unbounded(e) for e in coefficients + [constant]):
        return None
    if expand(image - add(constant, *[c*v for c, v in zip(coefficients, variables)])) != Integer(0):
        return None
    return coefficients, constant


def _ratio(a: Expr, b: Expr) -> Expr:
    """``a/b``, cancelled when it has a sum (``(1 + sqrt(2))/(2 +
    2*sqrt(2))``, ``(a + 1)/(2*a + 2)``)."""
    from sympy_extras.core.add import Add
    q = a/b
    if isinstance(q, Rational) or not q.has(Add):
        return q
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import cancel
    try:
        return cancel(q)
    except (BasePolynomialError, TypeError, ValueError, NotImplementedError):
        return q


def _nonzero(e: Expr) -> Optional[bool]:
    """Whether ``e`` is nonzero at every finite value of its parameters at
    which it is defined (``pi/a``: its numerator is a nonzero number);
    ``False`` when it is zero, ``None`` when it may vanish (``a``)."""
    found = e.is_zero
    if found is not None:
        return not found
    found = e.as_numer_denom()[0].is_zero
    return None if found is None else not found


def _integer_truth(e: Expr) -> Optional[bool]:
    """Whether ``e`` is an integer: by the core, and for a number by its
    value to 30 digits (:func:`sympy_extras._numeric.reliable_complex`): not
    an integer when it is away from the integers, an integer when its
    difference with the nearest one is proved zero."""
    from sympy_extras.core.numbers import Float
    found = e.is_integer
    if found is not None or e.free_symbols or e.is_number is not True or e.has(Float):
        # (a float stands for an approximate value: SymPy leaves Contains(2.0, Integers))
        return found
    from sympy_extras._numeric import _PROOF_SECONDS, proved_zero, reliable_complex
    from sympy_extras._timeout import attempt
    z = reliable_complex(e, 30)
    if z is None or abs(z.real) > 2.0**40:
        return None
    nearest = round(z.real)
    scale = max(1.0, abs(z.real))
    if abs(z.imag) > 1e-12*scale or abs(z.real - nearest) > 1e-12*scale:
        return False
    difference = e - Integer(nearest)
    # (the numerator of the difference too, which the proofs know more often: log(8)/log(2) - 3 is
    # (log(8) - 3*log(2))/log(2), and the value of the difference is finite)
    numerator = difference.as_numer_denom()[0]
    for candidate in (difference, numerator):
        if attempt(lambda: proved_zero(candidate), _PROOF_SECONDS, native=True) is True:
            return True
    return None


def _family_of(s: ImageSet) -> Optional[_Family]:
    if len(s.variables) != 1 or s.base_sets != (Integers,) or not isinstance(s.image, Expr):
        return None
    k = s.variables[0]
    parts = _linear_parts(s.image, (k,))
    if parts is None or parts[0][0] == Integer(0):
        return None
    return _Family(k, parts[0][0], parts[1])


_cached_family = lru_cache(maxsize=4096)(_family_of)


#: the variable of the integers as the family ``k`` (a variable of an image of another family is preferred)
_INTEGERS_VARIABLE: Final[Dummy] = Dummy('n')


def _family(s: Set) -> Optional[_Family]:
    """The family of ``s``: the integers, or an image ``step*k + offset``
    of them; ``None`` for another set."""
    if isinstance(s, IntegersClass):
        return _Family(_INTEGERS_VARIABLE, Integer(1), Integer(0))
    if isinstance(s, ImageSet):
        return _cached_family(s)
    return None


def _family_set(k: Symbol, step: Expr, offset: Expr) -> Set:
    """The image ``step*k + offset`` of the integers, with a positive step
    and the offset in ``[0, step)`` when they are real numbers, and the
    offset ``c*step`` with ``c`` in ``[0, 1)`` when it is a rational
    multiple of the step (``pi*k/a + pi/a`` is ``pi*k/a``)."""
    from sympy_extras.core.function import expand
    from sympy_extras.functions.elementary.integers import floor as floor_
    if not (step.free_symbols or offset.free_symbols) and step.is_extended_real is True \
            and offset.is_extended_real is True:
        if step.is_negative is True:
            step = -step
        if step.is_positive is True:
            n = floor_(offset/step)
            if isinstance(n, Integer) and n != Integer(0):
                offset = expand(offset - n*step)
    elif offset != Integer(0):
        c = _ratio(offset, step)
        if isinstance(c, Rational) and not 0 <= c.p < c.q:
            offset = step*(c - Integer(c.p//c.q))
    return image_set(Tuple(k), step*k + offset, Integers)


def _half_family(k: Symbol, step: Expr, first: Expr) -> Set:
    """``first + step*k`` for the natural numbers ``k`` from 0: the part of
    an image of the integers beyond one end (``Naturals0`` and
    ``Naturals`` themselves for the steps 1 from 0 and 1)."""
    if step == Integer(1) and first == Integer(0):
        return Naturals0
    if step == Integer(1) and first == Integer(1):
        return Naturals
    return image_set(Tuple(k), first + step*k, Naturals0)


def _family_member(x: Expr, step: Expr, offset: Expr, base: Set) -> Optional[Boolean]:
    """Whether ``x`` is ``step*k + offset`` for a ``k`` of ``base``:
    ``(x - offset)/step`` in ``base``, and where ``step`` may vanish, the
    case ``step = 0``, where the image is ``{offset}``."""
    from sympy_extras.core.relational import eq, ne
    if x.is_finite is False or x.has(ComplexInfinity, NaN):
        # (the values of a function with finite coefficients at numbers are finite)
        return false if isinstance(base, (_NamedSet, Interval)) else None
    nonzero = _nonzero(step)
    if nonzero is False:
        return eq(x, offset) if base.is_empty is False else None
    # (a number is decided by its value where the core does not simplify it: see _integer_truth)
    index = (x - offset)/step
    if nonzero is True:
        return base.contains(index)
    if base.is_empty is not False:
        return None
    return or_(and_(ne(step, 0), base.contains(index)), and_(eq(step, 0), eq(x, offset)))


def _polynomial_member(x: Expr, f: Expr, k: Symbol, base: Set) -> Optional[Boolean]:
    """Whether the number ``x`` is ``f(k)`` for a ``k`` of ``base``, a
    named set of numbers other than the reals, for a polynomial ``f`` of
    positive degree with rational coefficients: by the rational roots of
    ``f - x`` (every complex number is a value)."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    if not isinstance(base, (NaturalsClass, Naturals0Class, IntegersClass, RationalsClass, ComplexesClass)) \
            or x.free_symbols or x.is_number is not True or f.free_symbols != {k}:
        return None
    try:
        if not f.is_polynomial(k):
            return None
        poly = Poly(f, k)
        coefficients = poly.all_coeffs()
        if poly.degree() < 1 or not all(isinstance(c, Rational) for c in coefficients):
            return None
        if x.is_finite is False or x.has(ComplexInfinity, NaN):
            return false
        if isinstance(base, ComplexesClass):
            return true
        # (the values at rational points are rational)
        if x.is_rational is False:
            return false
        if not isinstance(x, Rational):
            return None
        roots: list[Expr] = []
        for factor, _ in Poly(f - x, k).factor_list()[1]:
            if factor.degree() == 1:
                c1, c0 = factor.all_coeffs()
                roots.append(-c0/c1)
    except (BasePolynomialError, TypeError, ValueError, NotImplementedError):
        return None
    verdicts = [base.contains(r) for r in roots]
    if any(v is true for v in verdicts):
        return true
    if all(v is false for v in verdicts):
        return false
    return None


def _lattice_member(x: Expr, image: Expr, variables: Sequence[Symbol]) -> Optional[Boolean]:
    """Whether ``x`` is ``a*m + b*n + c`` for integers ``m``, ``n``, with
    numbers ``a`` and ``b`` linearly independent over the reals: the
    coordinates of ``x - c`` in the basis ``a``, ``b`` are integers."""
    from sympy_extras.core.function import expand
    from sympy_extras.functions.elementary.complexes import im, re
    if len(variables) != 2:
        return None
    parts = _linear_parts(image, variables)
    if parts is None:
        return None
    (a, b), c = parts
    if (x - c).is_zero is True:
        return true
    if a.free_symbols or b.free_symbols:
        return None
    ar, ai = a.as_real_imag()
    br, bi = b.as_real_imag()
    determinant = expand(ai*br - ar*bi)
    if _nonzero(determinant) is not True:
        return None
    if x.is_finite is False or x.has(ComplexInfinity, NaN):
        return false
    w = x - c
    if w.free_symbols:
        wr, wi = re(w), im(w)
    else:
        wr, wi = w.as_real_imag()
    first = expand((wi*br - wr*bi)/determinant)
    second = expand((wr*ai - wi*ar)/determinant)
    return and_(Integers.contains(first), Integers.contains(second))


def _reduced_lattice(variables: Tuple, image: Basic, base_sets: Sequence[Set]) -> Optional[Set]:
    """The image of the integers in several variables under a linear
    function whose coefficients are rational multiples of fewer numbers:
    with one variable for each of them, its coefficient the greatest
    common divisor of the multiples (``6*m + 4*n`` is ``2*m``; the
    variables which do not occur are left out); ``None`` when no
    variable goes."""
    from sympy_extras.core.add import add
    symbols = [v for v in variables.args if isinstance(v, Symbol)]
    if len(symbols) != len(variables.args) or len(symbols) < 2 or not isinstance(image, Expr) \
            or len(base_sets) != len(symbols) or any(s != Integers for s in base_sets):
        return None
    parts = _linear_parts(image, symbols)
    if parts is None:
        return None
    coefficients, constant = parts
    classes: list[tuple[Symbol, Expr, list[Rational]]] = []
    for v, c in zip(symbols, coefficients):
        if c == Integer(0):
            continue
        for _, representative, multiples in classes:
            ratio = _ratio(c, representative)
            if isinstance(ratio, Rational):
                multiples.append(ratio)
                break
        else:
            classes.append((v, c, [Integer(1)]))
    if len(classes) == len(symbols):
        return None
    kept: list[Symbol] = []
    terms: list[Expr] = []
    for v, representative, multiples in classes:
        denominator = math.lcm(*[m.q for m in multiples])
        divisor = math.gcd(*[m.p*(denominator//m.q) for m in multiples])
        kept.append(v)
        terms.append(representative*Integer(divisor)/Integer(denominator)*v)
    if not kept:
        return finite_set(constant)
    return _image_set(Tuple(*kept), add(constant, *terms), *[Integers for _ in kept])


# ---------------------------------------------------------------------------
# intersections


def _families_meet(f: _Family, g: _Family) -> Optional[Set]:
    """The common part of two images of the integers, ``None`` when it is
    not found. ``f.step*k + f.offset = g.step*m + g.offset`` is ``r*k - m =
    d`` with ``r = f.step/g.step`` and ``d = (g.offset - f.offset)/g.step``:
    for rational numbers ``r`` and ``d``, a linear Diophantine equation
    (PORTED FROM SYMPY in its purpose: sympy/sets/handlers/intersection.py,
    intersection_sets(ImageSet, Set) solves it by diophantine); for a
    rational ``r`` and an irrational number ``d``, no solution; for an
    integer ``r`` (or ``1/r``) and a ``d`` with parameters, one family
    within the other where ``d`` (``d/r``) is an integer; for an irrational
    real ``r``, at most one solution, found when ``d`` or ``d/r`` is
    rational; for a number ``r`` which is not real, the one ``k`` of the
    imaginary parts. Where the steps (proportional) may vanish, the families
    are the points ``f.offset`` and ``g.offset``: a case of its own where
    the generic answer does not hold there."""
    from sympy_extras.core.relational import eq
    from .conditionset import condition_set
    ratio = _ratio(f.step, g.step)
    delta = _ratio(g.offset - f.offset, g.step)
    if ratio.free_symbols or ratio.is_number is not True or ratio.is_zero is not False:
        return None
    if isinstance(ratio, Rational):
        if isinstance(delta, Rational):
            found = _lattice_solution(f, g, ratio, delta)
        elif not delta.free_symbols and delta.is_number and delta.is_rational is False:
            found = EmptySet
        else:
            return _conditional_meet(f, g, ratio, delta)
        if found is EmptySet and _nonzero(g.step) is not True:
            # (the offsets differ by d*g.step: where the steps vanish, both families are the point f.offset)
            return condition_set(Dummy('x'), eq(g.step, 0), finite_set(f.offset))
        return found
    if any(e.free_symbols for e in (f.step, f.offset, g.step, g.offset)):
        return None
    imaginary = ratio.as_real_imag()[1]
    nonreal = _nonzero(imaginary)
    if nonreal is True:
        # (the imaginary parts of r*k - m = d decide k)
        k0 = delta.as_real_imag()[1]/imaginary
        integral = _integer_truth(k0)
        if integral is not True:
            return None if integral is None else EmptySet
        integral = _integer_truth(ratio*k0 - delta)
        if integral is not True:
            return None if integral is None else EmptySet
        from sympy_extras.core.function import expand
        return finite_set(expand(f.step*k0 + f.offset))
    if nonreal is False and ratio.is_rational is False:
        # (r*k - m = d with r irrational: k = 0 for a rational d, m = 0 for a rational d/r)
        if isinstance(delta, Rational):
            return finite_set(f.offset) if delta.is_integer else EmptySet
        rho = _ratio(delta, ratio)
        if isinstance(rho, Rational):
            return finite_set(g.offset) if rho.is_integer else EmptySet
    return None


def _variable(f: _Family, g: _Family) -> Symbol:
    """The variable of ``f`` for a family made of ``f`` and ``g``, that of
    ``g`` when ``f`` is the integers."""
    return g.variable if f.variable is _INTEGERS_VARIABLE else f.variable


def _lattice_solution(f: _Family, g: _Family, ratio: Rational, delta: Rational) -> Set:
    """The values of ``f`` at the integers ``k`` with ``ratio*k - m =
    delta`` for an integer ``m``: a family of a larger step, or empty."""
    L = math.lcm(ratio.q, delta.q)
    A, B, C = ratio.p*(L//ratio.q), L, delta.p*(L//delta.q)
    divisor = math.gcd(A, B)
    if C % divisor:
        return EmptySet
    period = B//divisor
    k0 = (C//divisor)*pow(A//divisor, -1, period) % period if period > 1 else 0
    return _family_set(_variable(f, g), f.step*Integer(period), f.step*Integer(k0) + f.offset)


def _conditional_meet(f: _Family, g: _Family, ratio: Rational, delta: Expr) -> Optional[Set]:
    """The common part of two families with a rational ratio ``r`` of the
    steps and a ratio ``d`` of the offsets with parameters: for ``r`` an
    integer, ``f`` where ``d`` is an integer (``f`` is then part of ``g``),
    for ``1/r`` an integer, ``g`` where ``d/r`` is an integer, as a
    condition set on the parameters; ``None`` otherwise."""
    from sympy_extras.core.relational import eq, ne
    from .conditionset import condition_set
    if ratio.q == 1:
        condition = Integers.contains(delta)
        part = _family_set(_variable(f, g), f.step, f.offset)
    elif abs(ratio.p) == 1:
        condition = Integers.contains(Integer(ratio.q)*delta)
        part = _family_set(_variable(g, f), g.step, g.offset)
    else:
        return None
    if _nonzero(g.step) is not True:
        condition = or_(and_(ne(g.step, 0), condition), and_(eq(g.step, 0), eq(f.offset, g.offset)))
    return condition_set(Dummy('x'), condition, part)


def _family_real(s: Set, f: _Family) -> Optional[Set]:
    """The real numbers of the family ``f`` of ``s``: ``s`` itself when its
    step and offset are real, the one point with an integer ``k`` where the
    imaginary part vanishes for numbers, the empty set."""
    p, q = f.step, f.offset
    if p.is_extended_real is True and q.is_extended_real is True:
        return s
    if p.free_symbols or q.free_symbols:
        return None
    pr, pi_ = p.as_real_imag()
    qr, qi = q.as_real_imag()
    moving = _nonzero(pi_)
    if moving is None:
        return None
    if moving is False:
        shifted = _nonzero(qi)
        if shifted is None:
            return None
        return EmptySet if shifted else s
    k0 = -qi/pi_
    integral = _integer_truth(k0)
    if integral is None:
        return None
    if integral is False:
        return EmptySet
    from sympy_extras.core.function import expand
    return finite_set(expand(pr*k0 + qr))


def _bounds(low: Expr, high: Expr) -> Optional[tuple[int, int]]:
    """Integers ``m <= n`` with every integer of ``[low, high]`` (finite
    ends) between them, from the reliable values of the ends."""
    from sympy_extras._numeric import reliable_complex
    lo, hi = reliable_complex(low, 30), reliable_complex(high, 30)
    if lo is None or hi is None or abs(lo.real) > 2.0**50 or abs(hi.real) > 2.0**50:
        return None
    return math.floor(lo.real) - 1, math.ceil(hi.real) + 1


def _family_in_interval(f: _Family, region: Interval) -> Optional[Set]:
    """The points of a real family with a numerical step and offset in an
    interval with numerical ends which is not the real line: listed when it
    is bounded (at most :data:`_MAX_LISTED` of them), an image of the
    natural numbers from the first (the last) point beyond the finite end
    of a half line."""
    p, q = f.step, f.offset
    if any(e.free_symbols for e in (p, q, region.start, region.end)):
        return None
    if p.is_negative is True:
        p = -p
    elif p.is_positive is not True:
        return None
    start_finite, end_finite = region.start.is_finite is True, region.end.is_finite is True
    if not (start_finite or end_finite):
        return None
    low = (region.start - q)/p if start_finite else None
    high = (region.end - q)/p if end_finite else None

    def inside(n: int) -> Optional[bool]:
        found = region.contains(p*Integer(n) + q)
        return True if found is true else (False if found is false else None)

    if low is not None and high is not None:
        bounds = _bounds(low, high)
        if bounds is None or bounds[1] - bounds[0] > _MAX_LISTED + 2:
            return None
        kept: list[Expr] = []
        for n in range(bounds[0], bounds[1] + 1):
            verdict = inside(n)
            if verdict is None:
                return None
            if verdict:
                kept.append(p*Integer(n) + q)
        return finite_set(*kept)
    end = low if low is not None else high
    assert end is not None
    bounds = _bounds(end, end)
    if bounds is None:
        return None
    # (the first point inside from the finite end: the one before it is outside)
    candidates = range(bounds[0], bounds[1] + 1) if low is not None else range(bounds[1], bounds[0] - 1, -1)
    previous: Optional[bool] = None
    for n in candidates:
        verdict = inside(n)
        if verdict is None:
            return None
        if verdict and previous is False:
            if low is not None:
                return _half_family(f.variable, p, p*Integer(n) + q)
            return _half_family(f.variable, -p, p*Integer(n) + q)
        previous = verdict
    return None


def _polynomial_in_interval(s: ImageSet, region: Interval) -> Optional[Set]:
    """The values in a bounded interval with numerical ends of a polynomial
    with rational coefficients at the integers (the natural numbers): the
    ``k`` with ``|k| <= B``, beyond which ``|f(k)| > max(|start|, |end|)``
    (``B`` the sum of the absolute values of the other coefficients and of
    that maximum, over the absolute leading coefficient), listed when there
    are at most :data:`_MAX_LISTED` of them."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import Poly
    if len(s.variables) != 1 or len(s.base_sets) != 1 or not isinstance(s.image, Expr):
        return None
    k, base, f = s.variables[0], s.base_sets[0], s.image
    if not isinstance(base, (IntegersClass, NaturalsClass, Naturals0Class)) or f.free_symbols != {k}:
        return None
    if any(e.free_symbols or e.is_finite is not True for e in (region.start, region.end)):
        return None
    try:
        if not f.is_polynomial(k):
            return None
        coefficients = Poly(f, k).all_coeffs()
    except (BasePolynomialError, TypeError, ValueError, NotImplementedError):
        return None
    if len(coefficients) < 2 or not all(isinstance(c, Rational) for c in coefficients):
        return None
    bounds = _bounds(region.start, region.end)
    if bounds is None:
        return None
    largest = max(abs(bounds[0]), abs(bounds[1]))
    fractions = [Fraction(c.p, c.q) for c in coefficients if isinstance(c, Rational)]
    reach = (sum(abs(c) for c in fractions[1:]) + largest)/abs(fractions[0])
    limit = max(1, math.ceil(reach))
    if limit > _MAX_LISTED:
        return None
    first = 1 if isinstance(base, NaturalsClass) else (0 if isinstance(base, Naturals0Class) else -limit)
    kept: list[Expr] = []
    for n in range(first, limit + 1):
        value = Fraction(0)
        for c in fractions:
            value = value*n + c
        point = Integer(value.numerator)/Integer(value.denominator)
        found = region.contains(point)
        if found is true:
            kept.append(point)
        elif found is not false:
            return None
    return finite_set(*kept)


def _lattice_real(s: ImageSet) -> Optional[Set]:
    """The real numbers of a lattice ``a*m + b*n + c`` of the integers with
    numbers ``a``, ``b``, ``c``: those with ``Im(a)*m + Im(b)*n =
    -Im(c)``, a family in one variable when ``Im(a)/Im(b)`` is rational;
    ``s`` itself when it is real."""
    from sympy_extras.core.function import expand
    from sympy_extras.core.intfunc import igcdex
    variables = s.variables
    if len(variables) != 2 or s.base_sets != (Integers, Integers) or not isinstance(s.image, Expr):
        return None
    parts = _linear_parts(s.image, variables)
    if parts is None:
        return None
    (a, b), c = parts
    if a.free_symbols or b.free_symbols or c.free_symbols:
        return None
    (ar, ai), (br, bi), (cr, ci) = a.as_real_imag(), b.as_real_imag(), c.as_real_imag()
    za, zb = _nonzero(ai), _nonzero(bi)
    if za is None or zb is None:
        return None
    m, n = variables
    if not za and not zb:
        shifted = _nonzero(ci)
        return None if shifted is None else (EmptySet if shifted else s)
    if not za or not zb:
        # (one coordinate is fixed: the family of the other)
        fixed, moving_real, fixed_real, fixed_imaginary = (n, ar, br, bi) if not za else (m, br, ar, ai)
        value = -ci/fixed_imaginary
        integral = _integer_truth(value)
        if integral is not True:
            return None if integral is None else EmptySet
        free = m if fixed is n else n
        return _family_set(free, moving_real, expand(fixed_real*value + cr))
    ratio = _ratio(ai, bi)
    gamma = _ratio(-ci, bi)
    if not isinstance(ratio, Rational):
        if ratio.is_rational is False and _nonzero(ci) is False:
            # (Im(a)*m + Im(b)*n = 0 with an irrational ratio: m = n = 0)
            return finite_set(cr)
        return None
    if not isinstance(gamma, Rational):
        return EmptySet if gamma.is_number and gamma.is_rational is False else None
    # ratio*m + n = gamma: A*m + B*n = C
    L = math.lcm(ratio.q, gamma.q)
    A, B, C = ratio.p*(L//ratio.q), L, gamma.p*(L//gamma.q)
    x0, y0, divisor = igcdex(A, B)
    if C % divisor:
        return EmptySet
    m0, n0 = x0*(C//divisor), y0*(C//divisor)
    um, un = B//divisor, -(A//divisor)
    step = expand(ar*Integer(um) + br*Integer(un))
    offset = expand(ar*Integer(m0) + br*Integer(n0) + cr)
    return _family_set(m, step, offset)


def _image_intersection(a: Set, b: Set) -> Optional[Set]:
    """The rules of the intersection of ``a`` (a named set or an image)
    with ``b``, ``None`` when none applies: the smaller of two named sets
    (SymPy's rules for ``Naturals``, ``Integers``, ``Rationals``,
    ``Reals``; ``Complexes`` contains the images, the intervals and the
    named sets); for an image ``step*k + offset`` of the integers, its
    common part with another one or with the integers
    (:func:`_families_meet`), the natural numbers, the reals
    (:func:`_family_real`) and an interval (:func:`_family_in_interval`:
    the integers themselves in an interval are left as they are, the
    counterpart of SymPy's ``Range``, see
    :mod:`sympy_extras.solvers.inequalities_integers`); for a polynomial
    image of the integers, its values in a bounded interval; for a lattice
    in two variables, its real numbers."""
    mine, theirs = _rank(a), _rank(b)
    if mine is not None and theirs is not None:
        return a if mine <= theirs else b
    if mine == _COMPLEXES_RANK and (isinstance(b, Interval) or _family(b) is not None):
        return b
    if not isinstance(a, ImageSet):
        return None
    f = _family(a)
    if f is not None:
        g = _family(b)
        if g is not None:
            return _families_meet(f, g)
        if isinstance(b, (NaturalsClass, Naturals0Class)):
            integral = _families_meet(f, _Family(_INTEGERS_VARIABLE, Integer(1), Integer(0)))
            if integral is None or isinstance(integral, Intersection):
                return None
            if isinstance(integral, IntegersClass):
                return b
            g = _family(integral)
            ray = interval(1 if isinstance(b, NaturalsClass) else 0, oo)
            if g is not None and isinstance(ray, Interval):
                return _family_in_interval(g, ray)
            if isinstance(integral, (EmptySetClass, FiniteSet)):
                return intersection(integral, ray)
            return None
        if isinstance(b, Interval):
            real = _family_real(a, f)
            if real is None:
                return None
            if real is not a:
                return intersection(real, b)
            if b._is_whole_line():
                return a
            return _family_in_interval(f, b)
        return None
    if isinstance(b, Interval) and not b._is_whole_line():
        return _polynomial_in_interval(a, b)
    if len(a.variables) == 2:
        if isinstance(b, Interval) and b._is_whole_line():
            return _lattice_real(a)
        if isinstance(b, (Interval, NaturalsClass, Naturals0Class, IntegersClass, RationalsClass)):
            real = _lattice_real(a)
            if real is None or real is a:
                return None
            return intersection(real, b)
    return None


# ---------------------------------------------------------------------------
# inclusions, unions and complements


def _family_subset(f: _Family, g: _Family) -> Optional[bool]:
    """Whether the family ``f`` is part of ``g``: its step and its offset
    less that of ``g`` are integer multiples of the step of ``g``; not
    decided where these ratios have parameters, nor ``False`` where the
    steps may vanish (both families are then points)."""
    ratio = _ratio(f.step, g.step)
    delta = _ratio(f.offset - g.offset, g.step)
    if ratio.free_symbols or delta.free_symbols:
        return None
    found = fuzzy_and([_integer_truth(ratio), _integer_truth(delta)])
    if found is False and _nonzero(g.step) is not True:
        return None
    return found


def _image_union(a: Set, b: Set) -> Optional[Set]:
    """The rules of the union of ``a`` (a named set or an image) with
    ``b``: ``b`` when ``a`` is part of it (SymPy's rules for the named
    sets; the images ``step*k + offset`` of the integers), one family of
    half the step for two families of the same step whose offsets differ
    by half of it."""
    if isinstance(a, (_NamedSet, ImageSet)) and a._eval_is_subset(b) is True:
        return b
    mine = _rank(a)
    if mine == _COMPLEXES_RANK and isinstance(b, Interval):
        return a
    f, g = _family(a), _family(b)
    if f is None or g is None:
        return None
    ratio = _ratio(f.step, g.step)
    delta = _ratio(g.offset - f.offset, f.step)
    if ratio in (Integer(1), Integer(-1)) and isinstance(delta, Rational) and delta.q == 2:
        return _family_set(_variable(f, g), f.step/2, f.offset)
    return None


def _merged_families(sets: list[Set]) -> list[Set]:
    """The members of a union with the families ``step*k + offset`` of the
    same step (up to the sign) and rational ratios of their offsets
    differences to it joined where their offsets make up all the residues
    of a smaller step: ``3*k``, ``3*k + 1`` and ``3*k + 2`` are the
    integers (the offsets are taken as fractions of the step in ``[0,
    1)``; the cosets of the largest subgroups first)."""
    groups: list[tuple[_Family, list[Fraction], list[Set], list[Symbol]]] = []
    rest: list[Set] = []
    for s in sets:
        f = _family(s)
        if f is None:
            rest.append(s)
            continue
        for base, residues, members, names in groups:
            ratio = _ratio(f.step, base.step)
            delta = _ratio(f.offset - base.offset, base.step)
            if ratio in (Integer(1), Integer(-1)) and isinstance(delta, Rational):
                residue = Fraction(delta.p, delta.q) % 1
                if residue not in residues:
                    residues.append(residue)
                members.append(s)
                names.append(f.variable)
                break
        else:
            groups.append((f, [Fraction(0)], [s], [f.variable]))
    out = list(rest)
    changed = False
    for base, residues, members, names in groups:
        variable = next((v for v in names if v is not _INTEGERS_VARIABLE), base.variable)
        left = sorted(residues)
        joined: list[tuple[int, Fraction]] = []
        for size in range(len(left), 1, -1):
            for c in list(left):
                if c not in left:
                    continue
                coset = [(c + Fraction(j, size)) % 1 for j in range(size)]
                if all(r in left for r in coset):
                    for r in coset:
                        left.remove(r)
                    joined.append((size, c % Fraction(1, size)))
        if not joined:
            out.extend(members)
            continue
        changed = True
        for size, c in joined:
            out.append(_family_set(variable, base.step/size,
                                   base.offset + base.step*Integer(c.numerator)/Integer(c.denominator)))
        for c in left:
            out.append(_family_set(variable, base.step,
                                   base.offset + base.step*Integer(c.numerator)/Integer(c.denominator)))
    return out if changed else sets


def _families_complement(g: _Family, f: _Family, whole: Set) -> Optional[Set]:
    """``whole - F`` for ``whole`` the family ``g`` and ``F`` the family
    ``f``: ``whole`` when they are disjoint, the residues of the common part
    other than its own in ``whole`` when it is a family whose step is a
    multiple of at most :data:`_MAX_RESIDUES` of that of ``g``, the
    complement of the common points when they are finitely many."""
    meet = _families_meet(g, f)
    if meet is None:
        return None
    if meet is EmptySet:
        return whole
    h = _family(meet)
    if h is None:
        if isinstance(meet, FiniteSet):
            from .sets import complement
            return complement(whole, meet)
        return None
    size = _ratio(h.step, g.step)
    start = _ratio(h.offset - g.offset, g.step)
    if not isinstance(size, Rational) or not isinstance(start, Rational) or size.q != 1 or start.q != 1 \
            or not 2 <= abs(size.p) <= _MAX_RESIDUES:
        return None
    width = abs(size.p)
    variable = f.variable if g.variable is _INTEGERS_VARIABLE else g.variable
    found = union(*[_family_set(variable, g.step*Integer(width), g.offset + g.step*Integer(j))
                    for j in range(width) if (j - start.p) % width])
    if _nonzero(g.step) is not True:
        # (where the steps vanish, both families are the same point and nothing is left: (a*k + b) - (3*a*k + b)
        # was 3*a*k + a + b | 3*a*k + 2*a + b, {b} at a = 0)
        from sympy_extras.core.relational import ne
        from .conditionset import condition_set
        return condition_set(Dummy('x'), ne(g.step, 0), found)
    return found
