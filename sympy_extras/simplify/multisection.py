"""Generalised hypergeometric functions as multisections of simpler
series: ``pFq`` whose parameters come in complete sets ``x, x + 1/k, ...,
x + (k - 1)/k``.

By Gauss's multiplication formula (DLMF 5.5.6) a rising factorial of
``k*n`` splits into ``k`` rising factorials of ``n``,

``(alpha)_(k*n) = k**(k*n) * prod((alpha + j)/k)_n, j = 0..k-1)``,

so when the upper parameters and the lower ones together with the ``1``
of ``n!`` (``(1)_n``) are unions of such sets (after a parameter ``c``
is added to both sides, which changes nothing: ``(c)_n/(c)_n``), the
term of ``hyper(ap, bq, z)`` is ``T(k*n)`` for the term ``T(m) =
prod((alpha)_m)/prod((beta)_m)*w**m`` of a function of lower order, with
``w = k**(G_b - G_a)*z**(1/k)`` (``G_a``, ``G_b`` the numbers of sets
above and below). Keeping the terms of ``F(w) = sum(T(m))`` whose index
is a multiple of ``k`` is the multisection

``hyper(ap, bq, z) = 1/k * sum(F(omega**j*w), j = 0..k-1)``, ``omega =
exp(2*I*pi/k)``,

which does not depend on the branch of ``z**(1/k)`` (another branch
permutes the terms). ``F = hyper(alphas + [1], betas, w)`` is expanded
by ``hyperexpand``; the sum is the expansion when every term is closed.
Examples are ``0F2(; 1/3, 2/3; z)``, a sum of three exponentials of
``3*z**(1/3)``, and ``3F2(a, a + 1/3, a + 2/3; 1/3, 2/3; z)``, the
mean of ``(1 - omega**j*z**(1/3))**(-3*a)`` (Prudnikov, Brychkov and
Marichev's reductions 7.2.3.1 and 7.2.3.2, Luke's 'decomposition' of a
series with periodic coefficients).

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 5.5.6,
   https://dlmf.nist.gov/5.5.
.. [PBM3] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, *Integrals
   and series, volume 3: more special functions*, Gordon and Breach,
   1990, section 7.2.3.

Examples
========

>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.simplify.hyperexpand import HyperFunction
>>> from sympy_extras.simplify.multisection import multisection
>>> m = multisection(HyperFunction([], [Rational(1, 3), Rational(2, 3)]))
>>> m.k, m.scale, m.function
(3, 3, HyperFunction((1,), (1,)))
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Integer, Rational

from .hyperexpand import HyperFunction

__all__ = ['Multisection', 'multisection', 'multisection_expansion']

_KS: Final = (2, 3, 4, 5, 6, 8)
_MAX_EXTRAS: Final = 4


class Multisection:
    """``hyper(ap, bq, z) = 1/k*sum(F(omega**j*scale*z**(1/k)))`` for the
    function ``F`` (module docstring)."""

    __slots__ = ('k', 'scale', 'function')

    def __init__(self, k: int, scale: Expr, function: HyperFunction) -> None:
        self.k: Final[int] = k
        self.scale: Final[Expr] = scale
        self.function: Final[HyperFunction] = function


def _offset(x: Expr, y: Expr, k: int) -> Optional[int]:
    """``k*(x - y)`` when it is an integer."""
    d = expand(k * (x - y))
    return d.p if isinstance(d, Integer) else None


def _cover(values: Sequence[Expr], k: int) -> tuple[list[Expr], list[Expr]]:
    """The sets ``{(alpha + j)/k}`` covering ``values`` with the fewest
    parameters added: their ``alpha`` and the added parameters. The values
    fall into chains whose members are ``x0 + m/k``; in each, a set
    starting at the lowest uncovered ``m`` is the best choice (it covers
    every element the sets containing that one can)."""
    chains: list[tuple[Expr, list[int]]] = []
    for v in values:
        for base, offsets in chains:
            m = _offset(v, base, k)
            if m is not None:
                offsets.append(m)
                break
        else:
            chains.append((v, [0]))
    alphas: list[Expr] = []
    extras: list[Expr] = []
    for base, offsets in chains:
        remaining = sorted(offsets)
        while remaining:
            start = remaining[0]
            for j in range(k):
                if start + j in remaining:
                    remaining.remove(start + j)
                else:
                    extras.append(expand(base + Rational(start + j, k)))
            alphas.append(expand(k * base + start))
    return alphas, extras


def _union(first: Sequence[Expr], second: Sequence[Expr]) -> list[Expr]:
    """The union of two multisets (the larger count of each element): the
    parameters added to both sides serve both."""
    out = list(first)
    rest = list(first)
    for c in second:
        if c in rest:
            rest.remove(c)
        else:
            out.append(c)
    return out


def _bad_extra(c: Expr) -> bool:
    """A parameter which may not be added: ``(c)_n`` vanishes."""
    return c.is_integer is True and c.is_nonpositive is True


def multisection(func: HyperFunction) -> Optional[Multisection]:
    """The multisection of ``func`` (module docstring) with the smallest
    ``k`` that has one, ``None`` when there is none (or only by adding more
    than four parameters, or a parameter which is a nonpositive integer).

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.simplify.hyperexpand import HyperFunction
    >>> from sympy_extras.simplify.multisection import multisection
    >>> a = Symbol('a')
    >>> m = multisection(HyperFunction([a, a + Rational(1, 3), a + Rational(2, 3)], [Rational(1, 3), Rational(2, 3)]))
    >>> m.k, m.scale, m.function
    (3, 1, HyperFunction((3*a, 1), (1,)))
    >>> multisection(HyperFunction([Rational(1, 2)], [Rational(2, 3)])) is None
    True
    """
    upper = list(func.ap)
    lower = list(func.bq) + [Integer(1)]
    for k in _KS:
        added: list[Expr] = []
        found: Optional[tuple[list[Expr], list[Expr]]] = None
        for _ in range(_MAX_EXTRAS + 1):
            top = _cover(upper + added, k)
            bottom = _cover(lower + added, k)
            more = _union(top[1], bottom[1])
            if not more:
                found = (top[0], bottom[0])
                break
            added = added + more
            if len(added) > _MAX_EXTRAS or any(_bad_extra(c) for c in added):
                break
        if found is None:
            continue
        alphas, betas = found
        if len(alphas) + len(betas) >= len(upper) + len(lower):
            # (nothing gained: the parameters were not in sets of k)
            continue
        if any(_bad_extra(b) for b in betas):
            continue
        scale = Integer(k)**(len(betas) - len(alphas))
        return Multisection(k, scale, HyperFunction(alphas + [Integer(1)], betas))
    return None


def multisection_expansion(func: HyperFunction, z: Expr) -> Optional[Expr]:
    """``hyper(func.ap, func.bq, z)`` as the mean of the expansions of the
    function of its multisection (module docstring), ``None`` when there is
    no multisection or a term is not expanded.

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.simplify.hyperexpand import HyperFunction
    >>> from sympy_extras.simplify.multisection import multisection_expansion
    >>> z = Symbol('z')
    >>> multisection_expansion(HyperFunction([], [Rational(1, 2)]), z)
    exp(2*sqrt(z))/2 + exp(-2*sqrt(z))/2
    """
    from sympy_extras.core.add import add
    from sympy_extras.core.numbers import I, pi
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.hyper import Hyper, hyper
    from .hyperexpand import hyperexpand
    m = multisection(func)
    if m is None:
        return None
    x = Dummy('x')
    closed = hyperexpand(hyper(m.function.ap, m.function.bq, x))
    if closed.has(Hyper):
        return None
    w = m.scale * z**Rational(1, m.k)
    terms: list[Expr] = []
    for j in range(m.k):
        rotated = w if j == 0 else exp(2*I*pi*Rational(j, m.k)) * w
        term = closed._xreplace_evaluated({x: rotated})
        assert isinstance(term, Expr)
        terms.append(term)
    return add(*terms) / m.k
