"""The names of the constants, parameters and functions which a solution
introduces, kept apart from the names of the caller.

A solver which writes the constants of its solution as ``C1, C2, ...``
must not meet a symbol of the equation named ``C1``: ``y' = y**3 + C1*
x**(-3/2)`` was given the relation ``Integral(...) = C1 + C1**(2/3)*
log(x)``, where one symbol is the parameter and the constant. The solvers
rename such symbols (:class:`Aside`), solve, name the constants of the
solution with the names which are free and put the symbols of the caller
back.
"""
from __future__ import annotations

from typing import Callable, Final, Iterable, Optional, Sequence, TypeVar

from sympy_extras.core.basic import Basic
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['Aside', 'free_name', 'is_constant_name', 'names_in']

B = TypeVar('B', bound=Basic)


def is_constant_name(name: str) -> bool:
    """Whether ``name`` is one of ``C0, C1, ...``, the names of the
    constants of the solutions.

    >>> from sympy_extras.solvers._names import is_constant_name
    >>> is_constant_name('C1'), is_constant_name('C'), is_constant_name('Cd')
    (True, False, False)
    """
    return name[:1] == 'C' and name[1:].isdecimal()


def names_in(expressions: Iterable[Basic]) -> set[str]:
    """The names of the free symbols and of the undefined functions.

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers._names import names_in
    >>> sorted(names_in([Function('f')(Symbol('x')) + Symbol('a')]))
    ['a', 'f', 'x']
    """
    names: set[str] = set()
    for e in expressions:
        names |= {s.name for s in e.free_symbols if isinstance(s, Symbol)}
        names |= {g.name for g in e.atoms(AppliedUndef) if isinstance(g, AppliedUndef)}
    return names


def free_name(base: str, taken: set[str]) -> str:
    """``base``, or the first of ``base1, base2, ...`` not in ``taken``.

    >>> from sympy_extras.solvers._names import free_name
    >>> free_name('z', {'x'}), free_name('z', {'z', 'z1'})
    ('z', 'z2')
    """
    name, k = base, 0
    while name in taken:
        k += 1
        name = '%s%d' % (base, k)
    return name


class Aside:
    """The symbols of ``expressions`` whose names a solution uses -- those
    of its constants ``C0, C1, ...`` and the names ``others`` of its
    parameters -- renamed while an equation is solved.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers._names import Aside
    >>> a, x = Symbol('C1'), Symbol('x')
    >>> aside = Aside([a*x])
    >>> aside.clashing, aside.out(a*x)
    (True, k_C1*x)
    >>> aside.back([aside.out(a*x) + Symbol('C1')])
    [C1*x + C2]
    """

    def __init__(self, expressions: Sequence[Basic], others: Sequence[str] = (), start: int = 1) -> None:
        self._taken: Final[set[str]] = names_in(expressions)
        self._others: Final[tuple[str, ...]] = tuple(others)
        self._start: Final[int] = start
        self._renamed: Final[dict[Basic, Basic]] = {}
        symbols: set[Symbol] = set()
        for e in expressions:
            symbols |= {s for s in e.free_symbols if isinstance(s, Symbol) and self._reserved(s)}
        names = set(self._taken)
        for s in sorted(symbols, key=lambda s: s.name):
            name = free_name('k_' + s.name, names)
            names.add(name)
            self._renamed[s] = Symbol(name, **s.given_assumptions)

    def _reserved(self, s: Symbol) -> bool:
        return not isinstance(s, Dummy) and (is_constant_name(s.name) or s.name in self._others)

    @property
    def clashing(self) -> bool:
        """Whether a symbol had to be renamed."""
        return bool(self._renamed)

    def out(self, e: B) -> B:
        """``e`` with the symbols renamed."""
        return _same_type(e, e._xreplace_evaluated(self._renamed))

    def back(self, solutions: Sequence[B]) -> list[B]:
        """The solutions with the symbols of the caller, the constants and
        the parameters of the solutions under names which are free."""
        found: set[Symbol] = set()
        for e in solutions:
            found |= {s for s in e.free_symbols if isinstance(s, Symbol) and self._reserved(s)}
        rule: dict[Basic, Basic] = {v: k for k, v in self._renamed.items()}
        index = self._start
        for c in sorted([s for s in found if is_constant_name(s.name)], key=lambda s: int(s.name[1:])):
            while 'C%d' % index in self._taken:
                index += 1
            rule[c] = Symbol('C%d' % index)
            index += 1
        for s in found:
            if not is_constant_name(s.name):
                rule[s] = Symbol(free_name(s.name, self._taken))
        return [_same_type(e, e._xreplace_evaluated(rule)) for e in solutions]

    def solve(self, solver: Callable[[], Optional[B]]) -> Optional[B]:
        """The one solution of ``solver`` (``None``: none) put back."""
        solution = solver()
        return None if solution is None else self.back([solution])[0]


def _same_type(e: B, replaced: Basic) -> B:
    if isinstance(replaced, type(e)):
        return replaced
    raise TypeError('%s is no %s after the renaming' % (replaced, type(e).__name__))
