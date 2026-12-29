"""The comparison by values of two closed forms of a sum whose
``Piecewise`` have other branches.

``factor`` of the Python leaves the branches of a ``Piecewise`` as they are,
the one of the Rust (and SymPy's) expands them. Since the limits at a symbolic
point have cases (known bugs, batch 30) the Gosper sum of ``(-1)**j*j**2*
binomial(k, j)`` from 0 to ``k`` is in the Python 0 written as ``k**2*(k**2*
(-k - 1) + 2*k**2 + ...)*exp(I*pi*k)/(...)`` for ``k <= -1``, and 0 in the
Rust."""
from __future__ import annotations

from itertools import product

from sympy_extras.core import Integer, Rational, nan, zoo
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr

#: the values of a symbol: the integers of a limit, and an argument inside the unit disc
_INTEGERS = [Integer(v) for v in range(-4, 6)]
_OTHERS = [Integer(-1), Rational(1, 3)]


def has_hidden_zero(e: object) -> bool:
    """Whether ``e`` has the case of the limits at a symbolic integer point."""
    return 'exp(I*pi*' in str(e)


def same_values(p: object, q: object) -> bool:
    """Whether ``p`` and ``q`` have one value at every point of a grid at which
    both have one (at least five points)."""
    if not isinstance(p, Expr) or not isinstance(q, Expr):
        return False
    symbols = sorted(p.free_symbols | q.free_symbols, key=str)
    compared = 0
    for point in product(*[_OTHERS if str(s) == 'z' else _INTEGERS for s in symbols]):
        values = []
        for e in (p, q):
            at: Basic = e.subs(dict(zip(symbols, point)))
            value = None if at.has(nan, zoo) or not isinstance(at, Expr) else numeric_value(at, 60)
            values.append(value)
        if values[0] is None or values[1] is None:
            continue
        if abs(values[0] - values[1]) > 1e-12:
            return False
        compared += 1
    return compared >= 5
