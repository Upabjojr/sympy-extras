"""Symbols.

``Symbol(name, **assumptions)`` is a leaf identified by its name and its
assumptions (``Symbol('x', positive=True)`` is not ``Symbol('x')``), as in
SymPy; ``Dummy`` is a symbol equal only to itself; ``Wild`` is a symbol
which matches any subtree in :meth:`~sympy_extras.core.basic.Basic.match`;
``symbols`` parses ``'x y'``, ``'x:3'``, ``'a1:3'``; ``var`` also injects
the symbols into the namespace of the caller.

The assumptions are stored as given and completed by the implications of
:mod:`sympy_extras.core.assumptions` (``positive`` implies ``real``,
``nonzero``, ...) when they are queried.
"""
from __future__ import annotations

import inspect
import itertools
import re
from fractions import Fraction
from typing import Callable, Final, Iterable, Optional, Sequence, Union

from .basic import Basic, NodePrinter
from .expr import AtomicExpr, Expr
from .logic import Boolean
from .sorting import ArgsKey, ClassKey, CompareItem

__all__ = ['Symbol', 'Dummy', 'BoundedDummy', 'Wild', 'symbols', 'var', 'Assumptions']

#: the assumptions of a symbol, sorted by name (hashable)
Assumptions = tuple[tuple[str, bool], ...]


class Symbol(AtomicExpr, Boolean):
    """A symbol with a name and optional assumptions.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> x = Symbol('x')
    >>> x.name
    x
    >>> p = Symbol('p', positive=True)
    >>> p.is_positive, p.is_real, p.is_zero, x.is_positive
    (True, True, False, None)
    >>> Symbol('x') == Symbol('x'), Symbol('x') == p
    (True, False)
    >>> Symbol('p', positive=True, real=True) == p
    True
    """

    __slots__ = ('name', '_given', '_assumptions')

    is_Symbol = True
    is_symbol = True

    # PORTED FROM SYMPY: sympy/core/symbol.py:Symbol._eval_subs
    def _subs(self, old: Basic, new: Basic) -> Basic:
        """``x`` is ``x**1`` when the old expression is a power:
        ``x.subs(1/x, y)`` is ``1/y``."""
        if self == old:
            return new
        from .power import Pow, power_subs
        if isinstance(old, Pow) and isinstance(new, Expr):
            from .numbers import Integer
            replaced = power_subs(self, Integer(1), old, new)
            if replaced is not None:
                return replaced
        return self

    def __init__(self, name: str, **assumptions: bool) -> None:
        from .assumptions import PREDICATES, closed_consistently, closure
        if not isinstance(name, str):
            raise TypeError("the name of a symbol is a string, got %r" % (name,))
        for k in assumptions:
            if k not in PREDICATES:
                raise ValueError("unknown assumption %r" % (k,))
        self.name: Final[str] = name
        self._given: Final[Assumptions] = tuple(sorted((k, bool(v)) for k, v in assumptions.items()))
        closed = closure(dict(self._given))
        if len(self._given) > 1 and not closed_consistently(closed):
            # (as SymPy's InconsistentAssumptions, a ValueError: the
            # symbol was built, positive and negative)
            raise ValueError("inconsistent assumptions of %s: %s" % (
                name, ', '.join('%s=%s' % a for a in self._given)))
        closed.setdefault('commutative', True)
        self._assumptions: Final[Assumptions] = tuple(sorted(closed.items()))
        Basic.__init__(self)

    def _hashable_content(self) -> tuple[Basic, ...]:
        return ()

    def _compare_content(self) -> tuple[CompareItem, ...]:
        # SymPy's content of a symbol: its name and the closure of its
        # assumptions, so that the symbols with assumptions sort after the
        # plain ones
        return (self.name,) + self._assumptions

    def __hash__(self) -> int:
        return hash((self.name, self._assumptions))

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other) or not isinstance(other, Symbol):
            if isinstance(other, Basic):
                return False
            return NotImplemented
        return self.name == other.name and self._assumptions == other._assumptions

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    @classmethod
    def class_key(cls) -> ClassKey:
        return (2, 0, 'Symbol')

    def _sort_atom_args(self) -> ArgsKey:
        # (SymPy's (1, (name,)) for a symbol without assumptions; the
        # others were tied with it, and the order of a set or of the rules
        # of subs({x: ..., x_positive: ...}) was an accident)
        extra = tuple(a for a in self._assumptions if a != ('commutative', True))
        if not extra:
            return (1, (self._sort_name(),))
        return (1, (self._sort_name(), ' '.join('%s=%s' % a for a in extra)))

    @property
    def binary_symbols(self) -> set[Basic]:
        return {self}

    @property
    def assumptions0(self) -> dict[str, bool]:
        """The assumptions of the symbol with their consequences; two
        symbols with the same name and the same consequences are equal,
        as in SymPy."""
        return dict(self._assumptions)

    @property
    def given_assumptions(self) -> dict[str, bool]:
        """The assumptions as given to the constructor."""
        return dict(self._given)

    def _eval_facts(self) -> dict[str, bool]:
        facts = dict(self._given)
        facts.setdefault('commutative', True)
        return facts

    @property
    def free_symbols(self) -> set[Symbol]:
        return {self}

    def __str__(self) -> str:
        return self.name

    def _sympystr(self, printer: NodePrinter) -> str:
        return self.name


_dummy_counter = itertools.count()


class Dummy(Symbol):
    """A symbol equal only to itself.

    Examples
    ========

    >>> from sympy_extras.core import Dummy
    >>> Dummy('x') == Dummy('x')
    False
    >>> d = Dummy('x')
    >>> d == d, d
    (True, _x)
    """

    __slots__ = ('dummy_index',)

    is_Dummy = True

    def __init__(self, name: str = 'Dummy', dummy_index: Optional[int] = None, **assumptions: bool) -> None:
        # (an explicit index rebuilds a dummy, as srepr prints it: Dummy('x', dummy_index=3))
        self.dummy_index: Final[int] = next(_dummy_counter) if dummy_index is None else dummy_index
        Symbol.__init__(self, name, **assumptions)

    def _compare_content(self) -> tuple[CompareItem, ...]:
        return Symbol._compare_content(self) + (self.dummy_index,)

    # PORTED FROM SYMPY: sympy/core/symbol.py:Dummy.sort_key
    def _sort_atom_args(self) -> ArgsKey:
        # SymPy's (2, (name, dummy_index)): two dummies of the same name
        # are ordered by creation
        return (2, (self.name, self.dummy_index))

    def __hash__(self) -> int:
        return hash((self.name, self.dummy_index, self._assumptions))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Dummy):
            if isinstance(other, Basic):
                return False
            return NotImplemented
        return self.dummy_index == other.dummy_index and self.name == other.name

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    @classmethod
    def class_key(cls) -> ClassKey:
        return (2, 0, 'Dummy')

    def __str__(self) -> str:
        return '_' + self.name

    def _sympystr(self, printer: NodePrinter) -> str:
        return '_' + self.name


class BoundedDummy(Dummy):
    """A real dummy known to lie in the open interval ``(low, high)`` of
    two rational numbers: the facts of a symbol say on which side of zero
    it is, and nothing of ``d - 1``; this one answers for every ``k*d +
    c`` with rational ``k`` and ``c`` (:func:`~sympy_extras.core.assumptions.add_facts`
    asks :meth:`~sympy_extras.core.expr.Expr._open_interval`), and is not
    an integer when the interval holds none. The limits under assumptions
    write a parameter confined between two numbers with it.

    Examples
    ========

    >>> from fractions import Fraction
    >>> from sympy_extras.core.symbol import BoundedDummy
    >>> d = BoundedDummy('d', Fraction(0), Fraction(1))
    >>> d.is_positive, (d - 1).is_negative, (1 - 2*d).is_positive, (2*d - 3).is_negative, d.is_integer
    (True, True, None, True, False)
    """

    __slots__ = ('low', 'high')

    def __init__(self, name: str, low: Fraction, high: Fraction, dummy_index: Optional[int] = None) -> None:
        # (an explicit index rebuilds the dummy, as srepr prints it)
        if not low < high:
            raise ValueError('an empty interval: (%s, %s)' % (low, high))
        self.low: Final[Fraction] = low
        self.high: Final[Fraction] = high
        assumptions: dict[str, bool] = {'real': True}
        if low >= 0:
            assumptions['positive'] = True
        elif high <= 0:
            assumptions['negative'] = True
        if low.__floor__() + 1 >= high:
            assumptions['integer'] = False
        Dummy.__init__(self, name, dummy_index, **assumptions)

    def _open_interval(self) -> Optional[tuple[Fraction, Fraction]]:
        return (self.low, self.high)


#: a predicate a value must satisfy to be bound to a ``Wild``
WildProperty = Callable[[Basic], bool]


class Wild(Symbol):
    """A symbol which matches any subtree, except those containing one of
    ``exclude`` or failing one of the predicates ``properties``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Wild
    >>> x, y = symbols('x y')
    >>> a, b = Wild('a', exclude=[x]), Wild('b', exclude=[x])
    >>> (2*x + y).match(a*x + b) == {a: 2, b: y}
    True
    >>> (x**2 + y).match(a*x + b)
    >>> Wild('k', properties=[lambda k: k.is_Integer])
    k_
    """

    __slots__ = ('exclude', 'properties')

    is_Wild = True

    def __init__(self, name: str, exclude: Iterable[Union[Basic, int, float, Fraction]] = (), properties: Iterable[WildProperty] = (),
                 **assumptions: bool) -> None:
        from .sympify import sympify
        self.exclude: Final[tuple[Basic, ...]] = tuple(sympify(e) for e in exclude)
        self.properties: Final[tuple[WildProperty, ...]] = tuple(properties)
        Symbol.__init__(self, name, **assumptions)

    def _compare_content(self) -> tuple[CompareItem, ...]:
        from .printing import srepr
        # SymPy adds the exclusions and the properties: two wilds which are
        # not equal are not tied (their sum depended on the order)
        return Symbol._compare_content(self) + (
            '\0'.join(srepr(e) for e in self.exclude), '\0'.join('%r %d' % (p, id(p)) for p in self.properties))

    def __hash__(self) -> int:
        return hash((self.name, self.exclude, self.properties, self._assumptions))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Wild):
            if isinstance(other, Basic):
                return False
            return NotImplemented
        return (self.name == other.name and self.exclude == other.exclude
                and self.properties == other.properties and self._assumptions == other._assumptions)

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    @classmethod
    def class_key(cls) -> ClassKey:
        return (2, 0, 'Wild')

    def accepts(self, value: Basic) -> bool:
        """Whether ``value`` may be bound to this wild."""
        if any(value.has(e) for e in self.exclude):
            return False
        return all(p(value) for p in self.properties)

    def __str__(self) -> str:
        return self.name + '_'

    def _sympystr(self, printer: NodePrinter) -> str:
        return self.name + '_'


_RANGE = re.compile(r'^(?P<name>[^:]*?)(?P<start>\d*):(?P<end>\d+)$')


def _expand_names(text: str) -> list[str]:
    names: list[str] = []
    for part in re.split(r'[\s,]+', text.strip()):
        if not part:
            continue
        m = _RANGE.match(part)
        if m is None:
            names.append(part)
            continue
        start = int(m.group('start')) if m.group('start') else 0
        end = int(m.group('end'))
        names.extend('%s%d' % (m.group('name'), i) for i in range(start, end))
    return names


def symbols(names: Union[str, Sequence[str]], **assumptions: bool) -> Union[Symbol, tuple[Symbol, ...]]:
    """Symbols from their names.

    Several names separated by spaces or commas, or a range ``'x:3'``,
    give a tuple; one name gives one symbol (SymPy's convention; a typed
    caller which wants one symbol uses ``Symbol``).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> symbols('x y')
    (x, y)
    >>> symbols('x:3')
    (x0, x1, x2)
    >>> symbols('a1:3')
    (a1, a2)
    >>> symbols('x')
    x
    """
    if isinstance(names, str):
        expanded = _expand_names(names)
        single = len(expanded) == 1 and not re.search(r'[\s,:]', names.strip())
    else:
        expanded = list(names)
        single = False
    result = tuple(Symbol(name, **assumptions) for name in expanded)
    if single:
        return result[0]
    return result


def var(names: Union[str, Sequence[str]], **assumptions: bool) -> Union[Symbol, tuple[Symbol, ...]]:
    """:func:`symbols`, with the symbols also injected into the global
    namespace of the caller (for interactive use).

    Examples
    ========

    >>> from sympy_extras.core import var
    >>> var('u v')
    (u, v)
    >>> u + v
    u + v
    """
    result = symbols(names, **assumptions)
    frame = inspect.currentframe()
    if frame is None or frame.f_back is None:
        raise RuntimeError("var needs the frame of its caller")
    namespace = frame.f_back.f_globals
    for s in (result,) if isinstance(result, Symbol) else result:
        namespace[s.name] = s
    return result
