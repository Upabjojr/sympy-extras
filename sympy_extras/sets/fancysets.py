"""The named sets of numbers on the typed core: the natural numbers (from 1
and from 0), the integers, the rationals and the complex numbers
(:data:`~sympy_extras.sets.sets.Reals` is in :mod:`~sympy_extras.sets.sets`).

Ported from SymPy's ``sympy.sets.fancysets``, as far as the memberships
go: each set is a singleton which decides the membership of an
expression from its assumptions (``contains(2, Integers)`` is ``True``,
``contains(x, Integers)`` stays unevaluated).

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
# Changes: typed; the singletons and their memberships, and ImageSet
# without its rules of membership and iteration (no ranges); the
# function of an ImageSet is its variables and its image (a tuple of
# expressions for a function with tuple values); Complexes decides by
# is_complex instead of the real and imaginary parts of a
# CartesianComplexRegion.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Final, Iterable, Mapping, Optional, Union as TUnion

from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.fuzzy import fuzzy_or
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.numbers import Integer, NegativeInfinity, oo
from sympy_extras.core.sorting import ClassKey
from sympy_extras.core.symbol import Symbol

from .sets import Set, SetLike

__all__ = ['NaturalsClass', 'Naturals0Class', 'IntegersClass', 'RationalsClass', 'ComplexesClass',
           'Naturals', 'Naturals0', 'Integers', 'Rationals', 'Complexes', 'ImageSet', 'image_set']


def _tfn(value: Optional[bool]) -> Optional[Boolean]:
    """SymPy's ``tfn``: ``true``, ``false`` or ``None``."""
    if value is None:
        return None
    return true if value else false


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


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals
class NaturalsClass(_NamedSet):
    """The natural numbers ``1, 2, 3, ...`` (the singleton :data:`Naturals`)."""

    __slots__ = ()

    set_name = 'Naturals'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        if other.is_positive and other.is_integer:
            return true
        if other.is_integer is False or other.is_positive is False:
            return false
        return None

    def _inf(self) -> Expr:
        return Integer(1)

    def _sup(self) -> Expr:
        return oo


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Naturals0
class Naturals0Class(_NamedSet):
    """The natural numbers with zero (the singleton :data:`Naturals0`)."""

    __slots__ = ()

    set_name = 'Naturals0'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        if other.is_integer and other.is_nonnegative:
            return true
        if other.is_integer is False or other.is_nonnegative is False:
            return false
        return None

    def _inf(self) -> Expr:
        return Integer(0)

    def _sup(self) -> Expr:
        return oo


# PORTED FROM SYMPY: sympy/sets/fancysets.py:Integers
class IntegersClass(_NamedSet):
    """The integers (the singleton :data:`Integers`)."""

    __slots__ = ()

    set_name = 'Integers'

    def _contains(self, other: Expr) -> Optional[Boolean]:
        return _tfn(other.is_integer)

    def _inf(self) -> Expr:
        return NegativeInfinity()

    def _sup(self) -> Expr:
        return oo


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
        # empty is not decided: the function may be undefined on them)
        return True if fuzzy_or(s.is_empty for s in self._base_sets) is True else None

    def _contains(self, other: Expr) -> Optional[Boolean]:
        # nothing is in the image of an empty set (the bug in SymPy: 3 was
        # in ImageSet(Lambda((x, y), x), Integers, EmptySet), whose
        # variable y does not occur in the image; sympy/sympy#32183 TI5);
        # SymPy solves the equation of the image: not ported
        if self.is_empty:
            return false
        return None

    def _contains_set(self, other: Set) -> Optional[Boolean]:
        # the images are expressions or tuples of them
        return false

    def _contains_point(self, other: Tuple) -> Optional[Boolean]:
        # an image which is an expression is no tuple, nor a tuple of
        # another length (SymPy solves the equations of the image: not
        # ported)
        if not isinstance(self._image, Tuple) or len(self._image.args) != len(other.args) or self.is_empty:
            return false
        return None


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


def image_set(variables: TUnion[Tuple, Symbol, tuple[Symbol, ...]], image: TUnion[Basic, ExprLike, tuple[ExprLike, ...]],
              *base_sets: SetLike) -> Set:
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

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.sets import image_set, interval
    >>> x = Symbol('x')
    >>> image_set(x, x**2, interval(0, 2)), image_set((x,), (x, 2*x), {1})
    (Interval(0, 4), ImageSet(Lambda(x, (x, 2*x)), {1}))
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
    if len(base_sets) == 1 and variables.args == (image,):
        return base_sets[0]
    is_empty = fuzzy_or(s.is_empty for s in base_sets)
    if is_empty is True:
        # the image of an empty set, whatever the function (not SymPy's
        # constructor, which keeps ImageSet(Lambda((x, y), x), {3},
        # EmptySet) when the image has a variable; sympy/sympy#32183 TI5)
        return EmptySet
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
