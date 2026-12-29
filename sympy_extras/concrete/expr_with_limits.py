"""Sums and products with limits on the typed core: ``Sum(f, (i, a, b),
...)`` and ``Product(f, (i, a, b), ...)``, unevaluated, with the
constructing functions ``sum_`` and ``product_`` (SymPy's constructors:
nested sums of the same kind merged, the ``Piecewise`` factors free of
the variables kept and the others folded).

Ported from SymPy's ``sympy.concrete.expr_with_limits``,
``sympy.concrete.summations`` and ``sympy.concrete.products``: the bound
variables (``free_symbols``, substitution), the printing. The
evaluation (``doit``) is native: ``Sum`` and ``Product`` by
:mod:`~sympy_extras.concrete.summations` and
:mod:`~sympy_extras.concrete.products`.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.concrete.expr_with_limits import sum_, product_
>>> i, j, n, x = Symbol('i'), Symbol('j'), Symbol('n'), Symbol('x')
>>> s = sum_(x**i, (i, 0, n))
>>> s, s.free_symbols == {x, n}, s.subs(i, j), s.subs(n, 3)
(Sum(x**i, (i, 0, n)), True, Sum(x**i, (i, 0, n)), Sum(x**i, (i, 0, 3)))
>>> sum_(sum_(i*j, (i, 0, j)), (j, 0, n)), product_(i, (i, 1, n)).doit()
(Sum(i*j, (i, 0, j), (j, 0, n)), factorial(n))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/concrete/expr_with_limits.py (ExprWithLimits,
# _common_new), sympy/concrete/summations.py (Sum),
# sympy/concrete/products.py (Product) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the limits are (variable, lower, upper) triples (Sum and
# Product require them); the classes are unevaluated and sum_/product_
# construct as SymPy's __new__; doit is native.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Final, Iterable, Mapping, Optional, Sequence, Union

import mpmath

from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.sorting import ClassKey
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.sets.sets import Interval

__all__ = ['ExprWithLimits', 'Sum', 'Product', 'sum_', 'product_', 'Limits', 'LimitLike']

#: a limit: the variable with its lower and upper bound
Limits = tuple[Symbol, Expr, Expr]
#: a limit as given: ``(variable, lower, upper)``, or ``(variable, interval)``
#: for the integers in the interval (:func:`_integer_ends`)
LimitLike = Union[tuple[Symbol, ExprLike, ExprLike], tuple[Symbol, Interval], Tuple]


def _integer_ends(interval: Interval) -> tuple[Expr, Expr]:
    """The least and the greatest integer of ``interval``: a sum or a
    product over an interval runs over the integers in it, an open end
    excluded (``(x, Interval.open(2, 5))`` is ``(x, 3, 4)``, where SymPy
    took ``(x, 2, 5)``, sympy/sympy#14587), a non-integer end rounded
    inwards (``ceiling`` of the start, ``floor`` of the end)."""
    from sympy_extras.functions.elementary.integers import ceiling, floor
    a, b = interval.start, interval.end
    if a.is_infinite is True:
        lo = a
    elif a.is_integer is True:
        lo = a + 1 if interval.left_open else a
    else:
        lo = floor(a) + 1 if interval.left_open else ceiling(a)
    if b.is_infinite is True:
        hi = b
    elif b.is_integer is True:
        hi = b - 1 if interval.right_open else b
    else:
        hi = ceiling(b) - 1 if interval.right_open else floor(b)
    return (lo, hi)


def _limit(lim: LimitLike) -> Limits:
    items: Sequence[Union[Basic, ExprLike]] = lim.args if isinstance(lim, Tuple) else lim
    if len(items) == 2 and isinstance(items[0], Symbol) and isinstance(items[1], Interval):
        lo, hi = _integer_ends(items[1])
        return (items[0], lo, hi)
    if len(items) != 3:
        raise ValueError('a limit is (variable, lower, upper), not %s' % (lim,))
    v, a, b = items
    if not isinstance(v, Symbol):
        raise TypeError('the variable of a limit is a symbol, not %s' % (v,))
    if isinstance(a, Basic) and not isinstance(a, Expr) or isinstance(b, Basic) and not isinstance(b, Expr):
        raise TypeError('the bounds of a limit are expressions')
    lo = a if isinstance(a, Expr) else to_expr(a)
    hi = b if isinstance(b, Expr) else to_expr(b)
    return (v, lo, hi)


# PORTED FROM SYMPY: sympy/concrete/expr_with_limits.py:ExprWithLimits
class ExprWithLimits(Expr):
    """An expression with limits: the function and the limits, the
    variables bound."""

    __slots__ = ('_function', '_limits')

    #: the name printed and of the SymPy class
    name: str = 'ExprWithLimits'

    def __init__(self, function: ExprLike, *limits: LimitLike) -> None:
        self._function: Final[Expr] = to_expr(function)
        self._limits: Final[tuple[Limits, ...]] = tuple(_limit(lim) for lim in limits)
        if not self._limits:
            raise ValueError('%s requires limits' % self.name)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._function,) + tuple(Tuple(*lim) for lim in self._limits)

    @property
    def function(self) -> Expr:
        return self._function

    @property
    def limits(self) -> tuple[Limits, ...]:
        return self._limits

    @property
    def variables(self) -> list[Symbol]:
        return [lim[0] for lim in self._limits]

    @property
    def bound_symbols(self) -> tuple[Symbol, ...]:
        return tuple(lim[0] for lim in self._limits)

    def _rename_bound(self, rule: Mapping[Basic, Basic]) -> Basic:
        # (the bounds of a limit are in the scope of the variables of the
        # limits after it, outside of the one of its own: the canonical
        # form of Sum(x, (x, 0, x)) had the bound 0 to _0)
        limits: list[Tuple] = []
        for i, (v, a, b) in enumerate(self._limits):
            outer: dict[Basic, Basic] = {w: rule[w] for w, _, _ in self._limits[i + 1:] if w in rule}
            limits.append(Tuple(rule.get(v, v), a._xreplace_evaluated(outer), b._xreplace_evaluated(outer)))
        return self._evaluated((self._function._xreplace_evaluated(rule), *limits))

    def _scopes(self) -> Iterable[tuple[Basic, frozenset[Symbol]]]:
        yield (self._function, frozenset(self.bound_symbols))
        for i, (v, a, b) in enumerate(self._limits):
            yield (v, frozenset((v,)))
            outer = frozenset(self.bound_symbols[i + 1:])
            yield (a, outer)
            yield (b, outer)

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, cls.name)

    def _compare_name(self) -> str:
        return self.name

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        function, limits = args[0], args[1:]
        if not isinstance(function, Expr) or not all(isinstance(lim, Tuple) for lim in limits):
            raise TypeError('%s takes an expression and limits' % self.name)
        return type(self)(function, *[lim for lim in limits if isinstance(lim, Tuple)])

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        return self._evaluated(args)

    # PORTED FROM SYMPY: sympy/printing/str.py:StrPrinter._print_Sum
    def _sympystr(self, printer: NodePrinter) -> str:
        limits = ', '.join('(%s)' % ', '.join(printer.doprint(e) for e in lim) for lim in self._limits)
        return '%s(%s, %s)' % (self.name, printer.doprint(self._function), limits)

    def _eval_facts(self) -> dict[str, bool]:
        commutative = self._function.is_commutative
        return {} if commutative is None else {'commutative': commutative}

    # PORTED FROM SYMPY: sympy/concrete/expr_with_limits.py:ExprWithLimits.free_symbols
    @property
    def free_symbols(self) -> set[Symbol]:
        symbols = set(self._function.free_symbols)
        for v, a, b in self._limits:
            symbols.discard(v)
            symbols |= a.free_symbols | b.free_symbols
        return symbols

    @property
    def is_number(self) -> bool:
        return not self.free_symbols

    # PORTED FROM SYMPY: sympy/concrete/expr_with_limits.py:ExprWithLimits.has_finite_limits
    @property
    def has_finite_limits(self) -> Optional[bool]:
        """Whether every bound is finite (``None`` when not known)."""
        ret_none = False
        for v, a, b in self._limits:
            if a.is_infinite is True or b.is_infinite is True:
                return False
            if (a.is_infinite is None or b.is_infinite is None) and v.is_infinite is None:
                ret_none = True
        return None if ret_none else True

    # PORTED FROM SYMPY: sympy/concrete/expr_with_limits.py:ExprWithLimits._eval_subs
    def _subs_partial(self, old: Basic, new: Basic) -> Optional[Basic]:
        func = self._function
        limits: list[tuple[Basic, ...]] = [tuple(lim) for lim in reversed(self._limits)]
        if not isinstance(old, Symbol) or old.free_symbols & self.free_symbols:
            sub_into_func = True
            for i, xab in enumerate(limits):
                limits[i] = (xab[0],) + tuple(e._subs(old, new) for e in xab[1:])
                if xab[0].free_symbols & old.free_symbols:
                    sub_into_func = False
                    break
            if sub_into_func:
                replaced = func._subs(old, new)
                assert isinstance(replaced, Expr)
                func = replaced
        else:
            for i, xab in enumerate(limits):
                limits[i] = (xab[0],) + tuple(e._subs(old, new) for e in xab[1:])
                if old == xab[0]:
                    break
        limits.reverse()
        new_limits: list[LimitLike] = [Tuple(*lim) for lim in limits]
        return type(self)(func, *new_limits)

    # PORTED FROM SYMPY: sympy/core/basic.py:Basic.doit
    def doit(self) -> Expr:
        """The node with its function and bounds evaluated (SymPy's
        ``Basic.doit``: ``Sum`` and ``Product`` evaluate themselves)."""
        limits: list[LimitLike] = [(v, a.doit(), b.doit()) for v, a, b in self._limits]
        return type(self)(self._function.doit(), *limits)


# PORTED FROM SYMPY: sympy/concrete/summations.py:Sum
class Sum(ExprWithLimits):
    """The sum of ``function`` over the limits, unevaluated (``sum_``
    constructs as SymPy's ``Sum``)."""

    __slots__ = ()

    name = 'Sum'

    def doit(self) -> Expr:
        """The sum evaluated (:func:`~sympy_extras.concrete.summations.sum_doit`)."""
        from .summations import sum_doit
        return sum_doit(self)

    def _evalf_form(self, prec: int) -> Optional[Expr]:
        """The closed form of a sum without free symbols, which ``evalf``
        evaluates instead of summing (not SymPy's ``evalf``, which sums):
        ``None`` when :func:`~sympy_extras.concrete.summations.sum_doit`
        leaves an unevaluated sum, product, integral or limit, the closed
        form has no value at ``prec`` bits, or the work takes more than a
        tenth of the time limit. Inside the closed form of a sum the sums
        are summed (``sum_doit`` evaluates sums numerically). The sum of
        ``(k - 1)/2**k`` from 0 is ``0``; summed it was
        ``-6.70016296167952e-23``. A sum inside another expression is
        summed. See ``docs/conventions.md``."""
        if _closing or not self.is_number:
            return None
        from sympy_extras._timeout import attempt
        from sympy_extras.settings import settings
        _closing.append(self)
        try:
            return attempt(lambda: _closed_form(self, prec), None if settings.timeout is None else settings.timeout/10,
                           native=True)
        finally:
            _closing.pop()

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        # PORTED FROM SYMPY: sympy/core/evalf.py:evalf_sum (sympy_extras.concrete._evalf)
        from ._evalf import evalf_sum
        if len(self._limits) != 1:
            return None
        i, a, b = self._limits[0]
        # (the limits evaluated: with the unevaluated upper limit -1 + 1, no Integer, the Euler-Maclaurin
        # summation added its 2*prec terms past it, 1/k! summed to e instead of 1)
        return evalf_sum(self._function, i, a.doit(), b.doit(), prec)

    # PORTED FROM SYMPY: sympy/concrete/summations.py:Sum.euler_maclaurin
    def euler_maclaurin(self, m: int = 0, n: int = 0, eps: ExprLike = 0,
                        eval_integral: bool = True) -> tuple[Expr, Expr]:
        """SymPy's ``Sum.euler_maclaurin``: ``(s, e)``, the
        Euler-Maclaurin approximation with ``m`` leading terms summed
        directly and ``n`` terms in the tail, and the estimated error
        (:func:`~sympy_extras.concrete._evalf.euler_maclaurin`).

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.concrete.expr_with_limits import Sum
        >>> k, b = Symbol('k'), Symbol('b')
        >>> Sum(k, (k, 2, b)).euler_maclaurin()
        (b**2/2 + b/2 - 1, 0)
        """
        from ._evalf import euler_maclaurin
        if len(self._limits) != 1:
            raise ValueError("More than 1 limit")
        i, a, b = self._limits[0]
        found = euler_maclaurin(self._function, i, a, b, m, n, eps, eval_integral)
        if found is None:
            raise TypeError("cannot determine truth value of Relational")
        return found

    def _eval_facts(self) -> dict[str, bool]:
        facts = ExprWithLimits._eval_facts(self)
        if self._function.is_zero is True:
            facts['zero'] = True
        return facts


#: the sums whose closed forms are being computed for ``evalf``
#: (:meth:`Sum._evalf_form`): no closed form is computed inside one
_closing: list[Sum] = []


def _closed_form(s: Sum, prec: int) -> Optional[Expr]:
    """The closed form of the sum ``s`` without free symbols when it has
    no unevaluated sum, product, integral or limit and a value at ``prec``
    bits; ``None`` otherwise."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.limits import Limit
    from sympy_extras.integrals.integral import is_unevaluated
    from .summations import sum_doit
    found = sum_doit(s)
    if not found.is_number or is_unevaluated(found):
        return None
    if any(isinstance(node, (ExprWithLimits, Limit)) for node in preorder_traversal(found)):
        return None
    if numeric_value(found, prec) is None:
        return None
    return found


# PORTED FROM SYMPY: sympy/concrete/products.py:Product
class Product(ExprWithLimits):
    """The product of ``function`` over the limits, unevaluated
    (``product_`` constructs as SymPy's ``Product``)."""

    __slots__ = ()

    name = 'Product'

    def doit(self) -> Expr:
        """The product evaluated (:func:`~sympy_extras.concrete.products.product_doit`)."""
        from .products import product_doit
        return product_doit(self)

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        # PORTED FROM SYMPY: sympy/core/evalf.py:evalf_prod (the product with integer bounds, term by term;
        # the other products stay: Product(n, (n, 1, 4)).evalf() was the node, sympy/sympy#30925)
        from sympy_extras.core.evalf import numeric_value
        from sympy_extras.core.numbers import Integer
        if len(self._limits) != 1:
            return None
        i, a, b = self._limits[0]
        a, b = a.doit(), b.doit()
        if not (isinstance(a, Integer) and isinstance(b, Integer)) or not -1 <= b.p - a.p < _DIRECT_FACTORS:
            return None
        work = prec + 10 + (b.p - a.p + 2).bit_length()
        total = mpmath.mpc(1)
        for k in range(a.p, b.p + 1):
            factor = self._function.subs(i, Integer(k))
            if not isinstance(factor, Expr):
                return None
            value = numeric_value(factor, work)
            if value is None:
                return None
            total *= value
        return total


#: the most factors which the numerical value of a :class:`Product` multiplies one by one
_DIRECT_FACTORS = 10000


# PORTED FROM SYMPY: sympy/concrete/expr_with_limits.py:_common_new
def _common_new(cls: type[ExprWithLimits], function: ExprLike, limits: Sequence[LimitLike]) -> Expr:
    """SymPy's constructor: ``nan`` stays, nested nodes of the same class
    merged, the ``Piecewise`` depending on the variables folded."""
    from sympy_extras.core.numbers import NaN
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise_fold
    f = to_expr(function)
    lims: list[LimitLike] = [_limit(lim) for lim in limits]
    if isinstance(f, NaN):
        return f
    while type(f) is cls:
        assert isinstance(f, ExprWithLimits)
        lims = list(f.limits) + lims
        f = f.function
    variables = {_limit(lim)[0] for lim in lims}
    reps: dict[Basic, Basic] = {}
    for p in f.atoms(Piecewise):
        if not p.has(*variables):
            reps[p] = Dummy()
    if f.has(Piecewise):
        g = f.xreplace(reps)
        assert isinstance(g, Expr)
        g = piecewise_fold(g)
        back = g.xreplace({v: k for k, v in reps.items()})
        assert isinstance(back, Expr)
        f = back
    return cls(f, *lims)


def sum_(function: ExprLike, *limits: LimitLike) -> Expr:
    """``Sum(function, *limits)`` as SymPy's constructor builds it."""
    return _common_new(Sum, function, limits)


def product_(function: ExprLike, *limits: LimitLike) -> Expr:
    """``Product(function, *limits)`` as SymPy's constructor builds it."""
    return _common_new(Product, function, limits)
