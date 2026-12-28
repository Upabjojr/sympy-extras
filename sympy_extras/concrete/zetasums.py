"""Series of values of the Riemann zeta function at integers,
`\\sum_k c(k)\\, \\zeta(\\alpha k + \\beta)`, summed by exchanging the sums.

For `\\alpha k + \\beta \\ge 2` on the range,
`\\zeta(\\alpha k + \\beta) - 1 = \\sum_{n \\ge 2} n^{-\\alpha k - \\beta}`, so that

.. math::

    \\sum_{k \\ge L} c(k) \\left(\\zeta(\\alpha k + \\beta) - 1\\right)
    = \\sum_{n \\ge 2} n^{-\\beta}\\, G(n^{-\\alpha}), \\qquad
    G(y) = \\sum_{k \\ge L} c(k)\\, y^k,

when the power series `G` converges absolutely at `y = 2^{-\\alpha}` (then
the double series converges absolutely and the sums may be exchanged).
`G` is found by the summation of the core (a geometric or a rational
times geometric series for the usual `c`), and the outer sum of
`n^{-\\beta} G(n^{-\\alpha})` too (a rational function of `n` for those):
`\\sum_{k \\ge 2} (\\zeta(k) - 1) = \\sum_{n \\ge 2} 1/(n(n - 1)) = 1`,
`\\sum_{k \\ge 1} (\\zeta(2k) - 1) = \\sum_{n \\ge 2} 1/(n^2 - 1) = 3/4`. The
remaining `\\sum_k c(k)` (the ``1`` of ``zeta - 1``) is summed on its own and
must converge.

The coefficients `c(k)` here are free of other symbols: a parameter
would make the condition of convergence of `G` a condition of the
answer, which is not given.
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.logic import true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.special.zeta_functions import Zeta

from .eulersums import _sub_sum

__all__ = ['zeta_value_series']

ZERO, ONE = Integer(0), Integer(1)

#: the points ``y`` of the inner series checked against the condition of
#: its value, besides ``2**-alpha`` (an interval of convergence contains them)
_SMALL_POINTS = (Rational(1, 1000), Rational(1, 7))


def _linear(e: Expr, k: Symbol) -> Optional[tuple[int, int]]:
    """``(alpha, beta)`` with ``e == alpha*k + beta``, integers, ``alpha > 0``."""
    alpha = e.diff(k)
    beta = (e - alpha * k).expand()
    if isinstance(alpha, Integer) and isinstance(beta, Integer) and int(alpha) > 0:
        return int(alpha), int(beta)
    return None


def _finite(value: Optional[Expr]) -> Optional[Expr]:
    """``value`` when it is a single finite value of the summation."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from .expr_with_limits import Sum
    if value is None or value.has(Sum, Piecewise) or value.has(Infinity, NegativeInfinity, ComplexInfinity, NaN):
        return None
    return value


def _inner_series(c: Expr, k: Symbol, start: int, alpha: int) -> Optional[tuple[Expr, Dummy]]:
    """``G(y) = Sum(c*y**k, (k, start, oo))`` with the branch of its value
    which holds for ``0 < y <= 2**-alpha``."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from .expr_with_limits import Sum
    y = Dummy('y', positive=True)
    value = _sub_sum(c * y**k, k, Integer(start))
    if value is None:
        return None
    if isinstance(value, Piecewise):
        # the first branch, which must hold on the whole interval (a later one could be overridden at some points)
        first = value.args[0]
        if not all(first.cond.subs(y, point) is true for point in (Rational(1, 2**alpha),) + _SMALL_POINTS):
            return None
        value = first.expr
    if value.has(Sum, Piecewise):
        return None
    return value, y


def zeta_value_series(term: ExprLike, k: Symbol, lower: ExprLike = 2) -> Optional[Expr]:
    """``Sum(term, (k, lower, oo))`` for a summand
    ``sum(c_j(k)*zeta(alpha_j*k + beta_j)) + d(k)`` (integers ``alpha_j >
    0``, ``beta_j``, ``alpha_j*lower + beta_j >= 2``, numeric coefficients),
    by ``zeta(s) - 1 = Sum(n**-s, (n, 2, oo))`` and the exchange of the
    sums (see the module docstring); ``None`` when a series diverges or is
    not found.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import zeta
    >>> from sympy_extras.concrete.zetasums import zeta_value_series
    >>> k = Symbol('k', integer=True)
    >>> zeta_value_series(zeta(k) - 1, k, 2)
    1
    >>> zeta_value_series(zeta(2*k) - 1, k, 1)
    3/4
    >>> zeta_value_series((-1)**k*(zeta(k) - 1), k, 2)
    1/2
    >>> zeta_value_series(zeta(2*k)/4**k, k, 1)
    1/2
    """
    f = to_expr(term).expand()
    low = to_expr(lower)
    if not isinstance(low, Integer):
        return None
    start = int(low)
    families: dict[tuple[int, int], Expr] = {}
    rest: Expr = ZERO
    for t in (f.args if isinstance(f, Add) else (f,)):
        if not isinstance(t, Expr):
            return None
        zetas = [g for g in (t.args if isinstance(t, Mul) else (t,))
                 if isinstance(g, Zeta) and g.has(k)]
        if not zetas:
            rest = rest + t
            continue
        if len(zetas) != 1 or len(zetas[0].args) != 1:
            return None
        node = zetas[0]
        argument = node.args[0]
        assert isinstance(argument, Expr)
        line = _linear(argument, k)
        others = [g for g in (t.args if isinstance(t, Mul) else (t,)) if g is not node and isinstance(g, Expr)]
        c = mul(*others)
        if line is None or c.has(Zeta) or c.free_symbols - {k}:
            return None
        if line[0] * start + line[1] < 2:
            return None
        families[line] = families.get(line, ZERO) + c
    if not families:
        return None
    total: Expr = ZERO
    for (alpha, beta), c in families.items():
        inner = _inner_series(c, k, start, alpha)
        if inner is None:
            return None
        g, y = inner
        n = Dummy('n', integer=True, positive=True)
        rule: dict[Basic, Basic] = {y: n**(-alpha)}
        outer = g.xreplace(rule)
        assert isinstance(outer, Expr)
        value = _finite(_sub_sum((n**(-beta) * outer).cancel(), n, Integer(2)))
        if value is None:
            return None
        total = total + value
        rest = rest + c
    rest = rest.expand()
    if rest != ZERO:
        if rest.free_symbols - {k}:
            return None
        value = _finite(_sub_sum(rest, k, Integer(start)))
        if value is None:
            return None
        total = total + value
    return total.expand()
