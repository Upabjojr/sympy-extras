r"""Multiple sums: the order of summation exchanged, and the summands
with cases in the index left by an inner sum (not in SymPy).

A double sum $\sum_{k=a}^{b} \sum_{j=c(k)}^{d(k)} F(k, j)$ is evaluated
by summing over ``j`` first, then over ``k``, each sum by all the methods
of :func:`~sympy_extras.concrete.summations.eval_sum` (iterated
summation: the hypergeometric closed forms, Gosper's and Zeilberger's
algorithms, creative telescoping, whatever the inner sum needs). Two
things stop it, and are handled here:

* **The inner sum has no closed form**, as the partial row sum
  $\sum_{j=0}^{k} \binom{n}{j}$, while the sum over ``k`` first has one:
  :func:`double_sum` exchanges the order of summation,

  .. math::

      \sum_{k=a}^{b} \sum_{j=c(k)}^{d(k)} F(k, j) =
      \sum_{j=c^*}^{d^*} \sum_{k=a(j)}^{b(j)} F(k, j),

  for integer limits linear in the outer index with slopes ``-1``, ``0``
  or ``1`` (triangles, trapezoids and rectangles of lattice points; no
  infinite limit: a double series is not rearranged). The new limits are
  the projection of the region and its fibres; the exchange is made only
  where it is an identity of finite sums, that is when no range of the
  original sum or of the exchanged one is reversed (Karr's convention
  gives a reversed range a negative sum, which is no sum over the lattice
  points of a region), decided by :func:`~sympy_extras.assumptions.ask.ask`
  under the assumptions of the symbols. The sum is evaluated in its given
  order first, and in the exchanged one only when the given one leaves a
  sum unevaluated. A summand symmetric in the two indices over a triangle
  $a \le j \le k \le b$ is half the sum over the square $[a, b]^2$ plus
  that over its diagonal ([GKP]_, (2.33)), and over $j < k$ half their
  difference: neither order of $\sum_{k} \sum_{j \le k} \binom{n}{j}
  \binom{n}{k}$ has a closed form inside.
* **The inner sum has cases in the outer index**: the sum of
  ``(-1)**j*binomial(n, k)*binomial(k, j)`` over ``j`` is
  ``Piecewise((1, Eq(k, 0)), (0, True))``, and a sum over ``j`` from 0 to
  ``n - k`` holds on a condition ``k <= n`` which the range of ``k``
  satisfies. :func:`piecewise_sum` sums a ``Piecewise`` whose conditions
  depend on the index: a condition which holds (or fails) on the whole
  range keeps (or drops) its branch, and a branch at a single point
  ``Eq(k, c)`` is the sum of the other branches corrected at ``c``,

  .. math::

      \sum_{k=a}^{b} \begin{cases} g(k) & k = c \\ h(k) & \text{otherwise}
      \end{cases} = \sum_{k=a}^{b} h(k) + \chi(c) \bigl(g(c) - h(c)\bigr),

  with $\chi(c) = 1$ for $a \le c \le b$, $-1$ for $b < c < a$ (the
  reversed ranges, by Karr's convention) and 0 otherwise.

:func:`~sympy_extras.concrete.summations.sum_doit` tries
:func:`multiple_sum` first, for the double sums and the sums of a
``Piecewise`` (``eval_sum`` gives the methods of
:mod:`~sympy_extras.concrete._sum_methods` no ``Piecewise`` with
conditions in the index); :func:`piecewise_sum` is also one of those
methods, for a product with such a ``Piecewise``.

The module works on the expressions of the core and imports no SymPy.

References
==========

.. [GKP] R. L. Graham, D. E. Knuth, O. Patashnik, Concrete Mathematics,
   2nd ed., Addison-Wesley (1994), section 2.4 (multiple sums, the
   exchange of the order of summation).
.. [Karr] M. Karr, Summation in finite terms, J. ACM 28 (1981) 305-350
   (the convention for reversed ranges).
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import diff
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, not_, true
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise, piecewise_fold

from .expr_with_limits import Sum

__all__ = ['piecewise_sum', 'on_range', 'multiple_sum', 'double_sum', 'exchanged_limits']

ZERO = Integer(0)
ONE = Integer(1)

#: a limit ``(index, lower, upper)``
Limit = tuple[Symbol, Expr, Expr]

#: the double sum being evaluated by :func:`double_sum`: the sums met during
#: its evaluation (itself, renamed or in the other order, and the inner
#: ones) are not exchanged again
_EXCHANGING: list[Sum] = []


def _holds(condition: Boolean, premise: Boolean) -> bool:
    """Whether ``condition`` is proved under ``premise`` (and the
    assumptions of the symbols)."""
    if isinstance(condition, BooleanTrue):
        return True
    if isinstance(condition, BooleanFalse):
        return False
    from sympy_extras.assumptions.ask import ask
    return ask(condition, premise) is True


def _holds_on_range(condition: Boolean, i: Expr, a: Expr, b: Expr) -> bool:
    """Whether ``condition`` is proved for every ``i`` among the terms of
    the sum from ``a`` to ``b``: between them, or strictly between ``b``
    and ``a`` for a reversed range (Karr's convention), each part asked
    on its own unless it is known to be empty."""
    parts: list[Boolean] = []
    if not _holds(b < a, true):
        parts.append(and_(a <= i, i <= b))
    if not _holds(b >= a - 1, true):
        parts.append(and_(b < i, i < a))
    return all(_holds(condition, part) for part in parts)


def _point(condition: Boolean, i: Symbol) -> Optional[Expr]:
    """``c`` when ``condition`` is ``Eq(i, c)`` (or ``Eq(-i + c, 0)``, ...)
    with ``c`` free of ``i``."""
    if not isinstance(condition, Eq):
        return None
    lhs, rhs = condition.args
    if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
        return None
    d = lhs - rhs
    slope = diff(d, i)
    if slope not in (ONE, -ONE):
        return None
    rest = (d - slope*i).expand()
    if rest.has(i):
        return None
    return -rest/slope


def _decided(condition: Boolean) -> Boolean:
    """``condition``, or ``true``/``false`` when the assumptions of the
    symbols decide it."""
    if isinstance(condition, (BooleanTrue, BooleanFalse)):
        return condition
    if _holds(condition, true):
        return BooleanTrue()
    if _holds(not_(condition), true):
        return BooleanFalse()
    return condition


def piecewise_sum(f: Expr, i: Symbol, a: ExprLike, b: ExprLike) -> Optional[Expr]:
    """The sum of ``f`` from ``a`` to ``b`` over ``i`` when ``f`` is a
    ``Piecewise`` with conditions in ``i``, each of which holds or fails on
    the whole range, or is a single point ``Eq(i, c)`` (``c`` an integer);
    ``None`` otherwise, or when a branch has no sum.

    Examples
    ========

    >>> from sympy_extras.core import Eq, symbols
    >>> from sympy_extras.functions import Piecewise, binomial
    >>> from sympy_extras.concrete.multisums import piecewise_sum
    >>> k = symbols('k', integer=True)
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> piecewise_sum(Piecewise((1, Eq(k, 0)), (0, True)), k, 0, n)
    1
    >>> piecewise_sum(Piecewise((binomial(n, k), k <= n), (0, True)), k, 0, n)
    2**n
    >>> m = symbols('m', integer=True)
    >>> piecewise_sum(Piecewise((1, Eq(k, 1)), (0, True)), k, 2, m)
    Piecewise((-1, m < 1), (0, True))
    """
    if not f.has(Piecewise):
        return None
    if not isinstance(f, Piecewise):
        if not any(isinstance(node, Piecewise) and any(i in pair.cond.free_symbols for pair in node.args)
                   for node in f.atoms(Piecewise)):
            return None
        folded = piecewise_fold(f)
        if not isinstance(folded, Piecewise):
            return None
        f = folded
    pairs = [(pair.expr, pair.cond) for pair in f.args]
    if not any(i in condition.free_symbols for _, condition in pairs):
        return None
    return _summed(pairs, i, to_expr(a), to_expr(b))


def _summed(pairs: list[tuple[Expr, Boolean]], i: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """The sum of ``Piecewise(*pairs)`` from ``a`` to ``b``."""
    from .summations import eval_sum
    if not pairs:
        # (no branch left: the Piecewise is undefined there)
        return None
    g, condition = pairs[0]
    rest = pairs[1:]
    index = Dummy('i', integer=True)
    if i not in condition.free_symbols:
        decided = _decided(condition)
        if isinstance(decided, BooleanTrue):
            return eval_sum(g, (i, a, b))
        if isinstance(decided, BooleanFalse):
            return _summed(rest, i, a, b)
        value = eval_sum(g, (i, a, b))
        others = _summed(rest, i, a, b)
        if value is None or others is None:
            return None
        return piecewise((value, condition), (others, true))
    c = _point(condition, i)
    if c is not None:
        if c.is_integer is False:
            return _summed(rest, i, a, b)
        if c.is_integer is not True or not rest:
            return None
        others = _summed(rest, i, a, b)
        if others is None:
            return None
        correction = as_expr(g.subs(i, c)) - as_expr(piecewise(*rest).subs(i, c))
        if correction.has(NaN, ComplexInfinity, Infinity, NegativeInfinity):
            # (the other branches undefined at the point: their sum is no sum of the Piecewise)
            return None
        inside, reversed_ = _decided(and_(a <= c, c <= b)), _decided(and_(b < c, c < a))
        return piecewise((others + correction, inside), (others - correction, reversed_), (others, true))
    held = condition.xreplace({i: index})
    if not isinstance(held, Boolean):
        return None
    if _holds_on_range(held, index, a, b):
        return eval_sum(g, (i, a, b))
    if _holds_on_range(not_(held), index, a, b):
        return _summed(rest, i, a, b)
    return None


def on_range(f: Expr, i: Symbol, a: Expr, b: Expr) -> Expr:
    """``f`` with each ``Piecewise`` with conditions in ``i`` replaced by
    its branch for the ``i`` of the range from ``a`` to ``b``, where the
    conditions decide it on the whole range (the closed form of an inner
    sum on the condition that its range is not reversed).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import Piecewise, binomial
    >>> from sympy_extras.concrete.multisums import on_range
    >>> k = symbols('k', integer=True)
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> on_range(Piecewise((binomial(2*k, k), k >= 0), (0, True))*binomial(n, k), k, 0, n)
    binomial(2*k, k)*binomial(n, k)
    """
    index = Dummy('i', integer=True)

    def branch(node: Basic) -> Basic:
        if not isinstance(node, Piecewise) or not any(i in pair.cond.free_symbols for pair in node.args):
            return node
        for pair in node.args:
            condition = pair.cond
            if i not in condition.free_symbols:
                decided = _decided(condition)
                if isinstance(decided, BooleanTrue):
                    return pair.expr
                if isinstance(decided, BooleanFalse):
                    continue
                return node
            held = condition.xreplace({i: index})
            if not isinstance(held, Boolean):
                return node
            if _holds_on_range(held, index, a, b):
                return pair.expr
            if not _holds_on_range(not_(held), index, a, b):
                return node
        return node
    return as_expr(f.replace(lambda e: isinstance(e, Piecewise), branch))


def _flattened(s: Sum) -> Optional[tuple[Expr, Limit, Limit]]:
    """``(F, inner, outer)`` of ``Sum(F, inner, outer)`` or of
    ``Sum(Sum(F, inner), outer)``, ``None`` for other sums."""
    limits = list(s.limits)
    function = s.function
    if len(limits) == 1 and isinstance(function, Sum) and len(function.limits) == 1:
        limits = [function.limits[0], limits[0]]
        function = function.function
    if len(limits) != 2:
        return None
    (j, c, d), (k, a, b) = limits
    if not isinstance(j, Symbol) or not isinstance(k, Symbol) or j == k:
        return None
    if j in (a.free_symbols | b.free_symbols):
        return None
    return function, (j, c, d), (k, a, b)


def _linear(e: Expr, k: Symbol) -> Optional[tuple[Expr, int]]:
    """``(e0, slope)`` with ``e = e0 + slope*k``, ``slope`` in -1, 0, 1."""
    slope = diff(e, k)
    if slope not in (ZERO, ONE, -ONE):
        return None
    rest = (e - slope*k).expand()
    if rest.has(k):
        return None
    return rest, int(slope == ONE) - int(slope == -ONE)


def _extreme(candidates: list[Expr], premise: Boolean, largest: bool) -> Optional[Expr]:
    """The candidate which is the largest (or the smallest) under
    ``premise``, ``None`` when it is not decided."""
    for c in candidates:
        if all(_holds(c >= o if largest else c <= o, premise) for o in candidates if o != c):
            return c
    return None


def exchanged_limits(inner: tuple[Symbol, ExprLike, ExprLike], outer: tuple[Symbol, ExprLike, ExprLike]
                     ) -> Optional[tuple[Limit, Limit]]:
    """The limits ``(k, a(j), b(j)), (j, c, d)`` of the sum over the same
    lattice points as ``(j, c(k), d(k)), (k, a, b)`` in the other order,
    for limits ``c(k)``, ``d(k)`` with slopes -1, 0 or 1 in ``k``; ``None``
    when a range of either order may be reversed (it is not decided that
    none is) or the new limits are not single linear expressions.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.multisums import exchanged_limits
    >>> j, k = symbols('j k', integer=True)
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> exchanged_limits((j, 0, k), (k, 0, n))
    ((k, j, n), (j, 0, n))
    >>> exchanged_limits((j, 0, n - k), (k, 0, n))
    ((k, 0, -j + n), (j, 0, n))
    """
    j, c, d = inner[0], to_expr(inner[1]), to_expr(inner[2])
    k, a, b = outer[0], to_expr(outer[1]), to_expr(outer[2])
    if k in (a.free_symbols | b.free_symbols):
        return None
    lower, upper = _linear(c, k), _linear(d, k)
    if lower is None or upper is None or not all(e.is_integer is True for e in (a, b, lower[0], upper[0])):
        # (the lattice points of a range up to a limit which is no integer are not those of the exchanged ranges)
        return None
    (c0, c1), (d0, d1) = lower, upper
    K, J = Dummy('k', integer=True), Dummy('j', integer=True)
    # no reversed range in the given order
    on_outer = and_(a <= K, K <= b)
    if not _holds(b - a + 1 >= 0, true) or not _holds(d.subs(k, K) - c.subs(k, K) + 1 >= 0, on_outer):
        return None
    # the projection on j
    low = c0 + c1*(a if c1 >= 0 else b)
    high = d0 + d1*(b if d1 >= 0 else a)
    if not _holds(high - low + 1 >= 0, true):
        return None
    # the fibre in k of each j: a <= k <= b, c0 + c1*k <= j <= d0 + d1*k
    lowers: list[Expr] = [a]
    uppers: list[Expr] = [b]
    if c1 == 1:
        uppers.append(j - c0)
    elif c1 == -1:
        lowers.append(c0 - j)
    if d1 == 1:
        lowers.append(j - d0)
    elif d1 == -1:
        uppers.append(d0 - j)
    on_projection = and_(low <= J, J <= high)
    first = _extreme([e.subs(j, J) for e in lowers], on_projection, largest=True)
    last = _extreme([e.subs(j, J) for e in uppers], on_projection, largest=False)
    if first is None or last is None or not _holds(last - first + 1 >= 0, on_projection):
        return None
    back: dict[Basic, Basic] = {J: j}
    return (k, as_expr(first.xreplace(back)), as_expr(last.xreplace(back))), (j, low, high)


def _cases_summed(value: Expr) -> Expr:
    """``value`` with each sum over one limit of a ``Piecewise`` with
    conditions in the index evaluated by :func:`piecewise_sum` where it
    can be (the summation methods are not given such a summand)."""
    def is_summed(node: Basic) -> bool:
        return isinstance(node, Sum) and len(node.limits) == 1 and isinstance(node.function, Piecewise)

    def summed(node: Basic) -> Basic:
        if not isinstance(node, Sum):
            return node
        i, a, b = node.limits[0]
        found = piecewise_sum(node.function, i, a, b)
        return node if found is None else found
    return as_expr(value.replace(is_summed, summed))


def multiple_sum(s: Sum, special_values: bool = True) -> Optional[Expr]:
    """The value of ``s`` by the methods of this module, ``None`` when
    they do not apply: a sum over one limit of a ``Piecewise`` with
    conditions in the index (:func:`piecewise_sum`), or a double sum
    (:func:`double_sum`). It is tried first by
    :func:`~sympy_extras.concrete.summations.sum_doit` (the methods of
    :mod:`~sympy_extras.concrete._sum_methods` are given neither).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> j, k = symbols('j k', integer=True)
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> Sum(Sum(binomial(n, k)*binomial(k, j)*(-1)**j, (j, 0, k)), (k, 0, n)).doit()
    1
    """
    if len(s.limits) == 1 and isinstance(s.function, Piecewise):
        i, a, b = s.limits[0]
        a, b = a.doit(), b.doit()
        terms = b - a
        if isinstance(terms, Integer) and terms.p < 100:
            # (a few terms: added up by eval_sum)
            return None
        return piecewise_sum(s.function, i, a, b)
    if len(s.limits) == 2 or isinstance(s.function, Sum):
        return double_sum(s, special_values)
    return None


def double_sum(s: Sum, special_values: bool = True) -> Optional[Expr]:
    """The value of the double sum ``s`` (two limits, or a sum whose
    summand is a sum): in the order of its limits, the cases in the outer
    index which the inner sum leaves summed by :func:`piecewise_sum`, or
    in the exchanged order (:func:`exchanged_limits`) when the given one
    leaves a sum unevaluated and the exchanged one does not. ``None`` for
    other sums, and for the double sums met while one is evaluated here
    (their order is not exchanged again).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> from sympy_extras.concrete.multisums import double_sum
    >>> j, k = symbols('j k', integer=True)
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> double_sum(Sum(binomial(n, j), (j, 0, k), (k, 0, n)))
    2**n*(n + 2)/2
    """
    if _EXCHANGING:
        return None
    flat = _flattened(s)
    if flat is None:
        return None
    F, inner, outer = flat
    from .summations import sum_doit
    _EXCHANGING.append(s)
    try:
        value = _cases_summed(sum_doit(s, special_values=special_values))
        if not value.has(Sum):
            return value
        # (a symmetric summand first: its exchanged sum is the mirror image of the given one, as hard)
        symmetric = _symmetric_triangle(F, inner, outer)
        if symmetric is not None:
            square, diagonal, sign = symmetric
            whole = _cases_summed(sum_doit(square, special_values=special_values))
            line = _cases_summed(sum_doit(diagonal, special_values=special_values))
            if not whole.has(Sum) and not line.has(Sum):
                return _tidy((whole + sign*line)/2)
        exchanged = exchanged_limits(inner, outer)
        if exchanged is not None:
            swapped = _cases_summed(sum_doit(Sum(F, *exchanged), special_values=special_values))
            if not swapped.has(Sum):
                return _tidy(swapped)
        return value
    finally:
        _EXCHANGING.pop()


def _tidy(value: Expr) -> Expr:
    """The shortest of ``value`` and a few simplifications of it
    (``factorial(n)/factorial(n - 1)`` is ``n``)."""
    from sympy_extras._timeout import attempt
    from sympy_extras.core.exprtools import factor_terms
    from sympy_extras.core.function import count_ops
    from sympy_extras.simplify.gammasimp import combsimp
    if value.has(Piecewise):
        return value
    candidates = [value]
    simplified = attempt(lambda: combsimp(value, generic=True), 10.0, native=True)
    if simplified is not None:
        candidates.append(simplified)
        factored = attempt(lambda: factor_terms(simplified), 10.0, native=True)
        if factored is not None:
            candidates.append(factored)

    def size(e: Expr) -> tuple[int, int]:
        ops = count_ops(e)
        return (ops.p if isinstance(ops, Integer) else 0, len(str(e)))
    return min(candidates, key=size)


def _symmetric_triangle(F: Expr, inner: Limit, outer: Limit) -> Optional[tuple[Sum, Sum, int]]:
    """For a summand symmetric in its two indices summed over the
    triangle ``a <= j <= k <= b`` (or ``a <= k <= j <= b``, with ``j < k``
    the sign -1): the sums over the square ``[a, b]**2`` and over its
    diagonal, the triangle being half their sum (with ``sign`` 1, or half
    their difference). ``None`` for other sums."""
    j, c, d = inner
    k, a, b = outer
    if not (a.is_integer is True and b.is_integer is True):
        # (finite sums only: the series of a square are not rearranged)
        return None
    if (c, d) == (a, k) or (c, d) == (k, b):
        sign = 1
    elif (c, d) == (a, k - 1) or (c, d) == (k + 1, b):
        sign = -1
    else:
        return None
    if not _holds(b - a + 1 >= 0, true):
        return None
    swapped = F.xreplace({j: k, k: j})
    if swapped != F:
        from sympy_extras.polys.polytools import cancel
        from sympy_extras.simplify.gammasimp import combsimp
        if cancel(combsimp(swapped - F, generic=True)) != ZERO:
            return None
    return Sum(F, (j, a, b), (k, a, b)), Sum(as_expr(F.xreplace({j: k})), (k, a, b)), sign
