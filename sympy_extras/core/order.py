"""The order term of a series: the class ``Order`` and the function ``order``.

``Order(expr, (x, 0), (y, 0))`` is the unevaluated ``O(expr)`` at the
given points (``0`` when not given, every free symbol of ``expr`` when no
variable is given); it prints as ``O(x)``, ``O(x, (x, oo))``,
``O(x*y, x, y)``. The function ``order`` evaluates it as SymPy's ``Order``
does (``order(x**2 + x)`` is ``O(x)``): the leading term of the
expression at the point, without its coefficient. ``contains`` decides
whether a term is absorbed by the order term (sums and products with
order terms use it), and the substitution of a variable moves the point
(``O(x).subs(x, x - 1)`` is ``O(x - 1, (x, 1))``). ``series`` returns
sums with order terms; ``removeO``, ``getO`` and ``getn`` of ``Expr``
take them apart.

The evaluation is ported from SymPy's ``sympy.series.order``; the limits
of ``contains`` and of the substitution are SymPy's (through the
conversion) until the limit algorithm is ported.

References
==========

.. [1] SymPy Development Team, *SymPy documentation: Order*,
       https://docs.sympy.org/latest/modules/series/series.html#order-terms
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/order.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the unevaluated class and the evaluating function
# order are separate; the variables without given ones are sorted.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Final, Optional, Union

from .basic import Basic, NodePrinter
from .cache import cacheit
from .coreerrors import PoleError
from .containers import Tuple
from .expr import Expr, ExprLike, as_expr, factors_of, to_expr
from .kind import Kind, NumberKind
from .numbers import Integer
from .sorting import ClassKey
from .symbol import Symbol

__all__ = ['Order', 'order', 'O']

#: a variable of an order with its point
OrderSpec = Union[Symbol, tuple[Symbol, ExprLike], Tuple]


class Order(Expr):
    """The unevaluated order term ``O(expr, (x, point), ...)``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Order, oo
    >>> x, y = symbols('x y')
    >>> Order(x), Order(x, (x, oo)), Order(x*y), Order(x + x**2).doit()
    (O(x), O(x, (x, oo)), O(x*y, x, y), O(x))
    >>> Order(x**2).expr, Order(x**2).variables, Order(x**2).point, Order(x**2).getn()
    (x**2, (x,), (0,), 2)
    >>> x + Order(x**2) + x**2
    x + O(x**2)

    A substitution of the variable by an expression of other symbols
    takes the one symbol which alone moves the variable to its point
    (``y`` for ``p*y`` with a positive ``p``), and raises
    ``NotImplementedError`` when the point is decided by the sign of a
    symbol (``x*y`` at ``oo``) or the symbol is not known (see
    docs/conventions.md, "Order terms after a substitution").

    >>> p = symbols('p', positive=True)
    >>> Order(1/x, (x, oo)).subs(x, p*y)
    O(1/y, (y, oo))
    """

    __slots__ = ('_expr', '_limits')

    is_Order = True

    def __init__(self, expr: ExprLike, *variables: OrderSpec) -> None:
        self._expr: Final[Expr] = to_expr(expr)
        limits = _limits_of(variables)
        if not limits:
            from .sorting import default_sort_key
            limits = [(s, Integer(0)) for s in sorted(self._expr.free_symbols, key=default_sort_key)]
        self._limits: Final[tuple[tuple[Symbol, Expr], ...]] = tuple(limits)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._expr,) + tuple(Tuple(s, p) for s, p in self._limits)

    @property
    def expr(self) -> Expr:
        return self._expr

    @property
    def variables(self) -> tuple[Symbol, ...]:
        return tuple(s for s, _ in self._limits)

    @property
    def point(self) -> tuple[Expr, ...]:
        return tuple(p for _, p in self._limits)

    @property
    def kind(self) -> Kind:
        return NumberKind

    @classmethod
    def class_key(cls) -> ClassKey:
        return (5, 0, 'Order')

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        expr, rest = args[0], args[1:]
        return Order(as_expr(expr), *[_as_tuple(t) for t in rest])

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        expr, rest = args[0], args[1:]
        return order(as_expr(expr), *[_as_tuple(t) for t in rest])

    def removeO(self) -> Expr:
        return Integer(0)

    def getO(self) -> Optional[Expr]:
        return self

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        return self

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        return self

    # PORTED FROM SYMPY: sympy/series/order.py:Order.as_expr_variables
    def as_expr_variables(self, order_symbols: Optional[tuple[tuple[Symbol, Expr], ...]]
                          ) -> tuple[Expr, tuple[tuple[Symbol, Expr], ...]]:
        """The expression and the variables merged with ``order_symbols``
        (used by products)."""
        if order_symbols is None:
            return self._expr, self._limits
        if (not all(o[1] == order_symbols[0][1] for o in order_symbols) and
                not all(p == self.point[0] for p in self.point)):
            raise NotImplementedError('Order at points other than 0 or oo not supported, got %s as a point.'
                                      % (self.point,))
        if order_symbols and order_symbols[0][1] != self.point[0]:
            raise NotImplementedError("Multiplying Order at different points is not supported.")
        merged = dict(order_symbols)
        for s, p in self._limits:
            if s not in merged:
                merged[s] = p
        from .sorting import default_sort_key
        return self._expr, tuple(sorted(merged.items(), key=lambda item: default_sort_key(item[0])))

    def contains(self, expr: ExprLike) -> Optional[bool]:
        """``True`` when ``expr`` belongs to this order term, ``False``
        when this order term belongs to ``expr``, ``None`` when it cannot
        be decided. When the answer depends on the sign of an expression of
        symbols which their assumptions do not decide (``O(x**a, x)`` and
        ``x**b``: the sign of ``re(a - b)``), ``UnknownSignError`` (a
        ``NotImplementedError``) is raised rather than ``None``: the leading
        terms of sums and Gruntz's algorithm refuse by it (``log(n**a +
        n**b)/log(n)`` at ``oo``) where ``None`` would let them go on with a
        term which may not be the leading one.

        In several variables, which go to the point together, a quotient
        ``expr/self`` which is a monomial is decided by the signs of its
        exponents; a sum is not decided by its terms alone (``x*y`` is in
        ``O(x**2 + y**2, x, y)``, in neither ``O(x**2, x, y)`` nor ``O(y**2,
        x, y)``).

        Examples
        ========

        >>> from sympy_extras.core import symbols, order
        >>> x, y = symbols('x y')
        >>> order(x).contains(x**2), order(x**2).contains(x), order(x).contains(order(y))
        (True, False, None)
        >>> order(x**2*y, x, y).contains(x**3*y**2), order(x*y**2).contains(order(x**2*y))
        (True, None)
        """
        return _contains(self, to_expr(expr))

    # PORTED FROM SYMPY: sympy/series/order.py:Order.__contains__
    def __contains__(self, other: object) -> bool:
        """``other in O(...)``: :meth:`contains` as a truth value,
        ``TypeError`` when it is not decided (SymPy's ``in``).

        Examples
        ========

        >>> from sympy_extras.core import symbols, order
        >>> x = symbols('x')
        >>> x**2 in order(x), order(1, x) in order(x)
        (True, False)
        """
        from fractions import Fraction
        if not isinstance(other, (Expr, int, float, Fraction)):
            raise TypeError("an expression is expected, got %s" % (other,))
        result = self.contains(other)
        if result is None:
            raise TypeError('contains did not evaluate to a bool')
        return result

    def _subs(self, old: Basic, new: Basic) -> Basic:
        if self == old:
            return new
        if isinstance(old, Symbol) and isinstance(new, Expr):
            replaced = _subs_variable(self, old, new)
            if replaced is not None:
                return replaced
        return super()._subs(old, new)

    def __neg__(self) -> Expr:
        return self

    def _eval_facts(self) -> dict[str, bool]:
        # SymPy's Order has no facts: not even real for a real expression
        # (AccumBounds(0, 1) + O(x**3) stays a sum); commutative is kept
        # for the products here
        from .assumptions import facts_of
        facts: dict[str, bool] = {}
        if facts_of(self._expr).get('commutative') is True:
            facts['commutative'] = True
        return facts

    def _sympystr(self, printer: NodePrinter) -> str:
        if all(p.is_Number and p == 0 for _, p in self._limits):
            # O(expr) is read back with the free symbols of expr as its
            # variables: a variable which expr has not is printed, O(1, x)
            # (SymPy prints O(1), which is another object: sympy/sympy#30844)
            if len(self._limits) <= 1 and {s for s, _ in self._limits} == self._expr.free_symbols:
                return 'O(%s)' % printer.doprint(self._expr)
            return 'O(%s, %s)' % (printer.doprint(self._expr), ', '.join(printer.doprint(s) for s, _ in self._limits))
        return 'O(%s, %s)' % (printer.doprint(self._expr),
                              ', '.join('(%s, %s)' % (printer.doprint(s), printer.doprint(p)) for s, p in self._limits))


def _as_tuple(b: Basic) -> Tuple:
    if not isinstance(b, Tuple):
        raise TypeError("a tuple is expected, got %s" % (b,))
    return b


def _limits_of(variables: tuple[OrderSpec, ...]) -> list[tuple[Symbol, Expr]]:
    """The variables and points of the arguments of ``Order``."""
    limits: list[tuple[Symbol, Expr]] = []
    for v in variables:
        if isinstance(v, Symbol):
            limits.append((v, Integer(0)))
        elif isinstance(v, Tuple):
            s, point = v[0], v[1]
            if not (isinstance(s, Symbol) and isinstance(point, Expr)):
                raise TypeError('Variables are not symbols, got %s' % (v,))
            limits.append((s, point))
        else:
            limits.append((v[0], to_expr(v[1])))
    return limits


def order(expr: ExprLike, *variables: OrderSpec) -> Expr:
    """The evaluated order term, as SymPy's ``Order`` constructor gives it.

    Examples
    ========

    >>> from sympy_extras.core import symbols, order, oo
    >>> x, y = symbols('x y')
    >>> order(x**2 + x), order(2*x), order(1), order(x**2 + x, (x, oo)), order(x*(x + y), x, y)
    (O(x), O(x), O(1), O(x**2, (x, oo)), O(x**2 + x*y, x, y))

    A function without a bound near the point has no simpler form.

    >>> from sympy_extras.functions import sin
    >>> order(sin(x), (x, oo)), order(1/sin(x), (x, oo))
    (O(1, (x, oo)), O(1/sin(x), (x, oo)))
    """
    return _order(to_expr(expr), tuple(_limits_of(variables)), bool(variables))


# PORTED FROM SYMPY: sympy/series/order.py:Order.__new__
@cacheit
def _order(expr: Expr, given: tuple[tuple[Symbol, Expr], ...], explicit: bool) -> Expr:
    from .add import Add, add
    from .function import Application, expand_log, expand_power_base
    from .mul import Mul, mul
    from .numbers import Infinity, NaN, NegativeInfinity, nan
    from .power import Pow, pow
    from .sorting import default_sort_key
    from .symbol import Dummy
    from sympy_extras.functions.elementary.exponential import exp, log
    variables: list[Symbol]
    point: list[Expr]
    if not explicit:
        if isinstance(expr, Order):
            variables = list(expr.variables)
            point = list(expr.point)
        else:
            variables = sorted(expr.free_symbols, key=default_sort_key)
            point = [Integer(0)] * len(variables)
    else:
        variables = [v for v, _ in given]
        point = [p for _, p in given]
    if len(set(variables)) != len(variables):
        raise ValueError('Variables are supposed to be unique symbols, got %s' % (variables,))
    if isinstance(expr, Order):
        expr_vp = dict(zip(expr.variables, expr.point))
        new_vp = dict(expr_vp)
        for v, p in zip(variables, point):
            if v in new_vp:
                if p != new_vp[v]:
                    raise NotImplementedError("Mixing Order at different points is not supported.")
            else:
                new_vp[v] = p
        if set(expr_vp) == set(new_vp):
            return expr
        variables = list(new_vp)
        point = [new_vp[v] for v in variables]
    if isinstance(expr, NaN):
        return nan
    if any(x in p.free_symbols for x in variables for p in point):
        raise ValueError('Got %s as a point.' % (point,))
    if variables:
        if any(p != point[0] for p in point):
            raise NotImplementedError("Multivariable orders at different points are not supported.")
        p0 = point[0]
        s: dict[Basic, Basic] = {}
        rs: dict[Basic, Basic] = {}
        dummies: list[Symbol] = []
        ahead: dict[Basic, Basic] = {}
        if isinstance(p0, Infinity) or _is_infinity_times_i(p0, Infinity):
            for k in variables:
                # (positive, not in SymPy: the variable goes to 0 from the right; without it sqrt(x)*sqrt(x + 1) - x
                # had the leading term x*(sqrt(x)*sqrt(1/x) - 1) at oo, which is 0, and its order was O(0))
                d, large = Dummy(positive=True), Dummy(positive=True)
                s[k] = pow(d, Integer(-1))
                rs[d] = pow(large, Integer(-1))
                ahead[large] = k
                dummies.append(d)
        elif isinstance(p0, NegativeInfinity) or _is_infinity_times_i(p0, NegativeInfinity):
            for k in variables:
                d = Dummy(positive=True)
                s[k] = mul(Integer(-1), pow(d, Integer(-1)))
                rs[d] = mul(Integer(-1), pow(k, Integer(-1)))
                dummies.append(d)
        elif not (isinstance(p0, Integer) and p0.p == 0):
            for k in variables:
                d = Dummy()
                s[k] = add(d, p0)
                rs[d] = add(k, mul(Integer(-1), p0))
                dummies.append(d)
        ps: list[Expr] = [Integer(0)] * len(point) if s else list(point)
        if s:
            expr = expr.subs(s)
        if isinstance(expr, Add):
            expr = expr.factor()
        args: tuple[Symbol, ...] = tuple(dummies) if s else tuple(variables)
        if len(variables) > 1:
            # SymPy expands (x*(x + y)).as_leading_term(x, y) is x*y, the
            # wrong order term
            expr = expr.expand()
        old_expr: Optional[Expr] = None
        given_expr = expr
        while old_expr != expr:
            old_expr = expr
            if isinstance(expr, Add):
                # the leading term of the whole sum first: the orders of
                # the terms of exp(x) - 1 are both O(1), which loses the
                # cancellation (O(exp(x) - 1) was O(1), sympy/sympy#31925)
                # (without parameters only: the leading term of n**a + n**b
                # depends on the sign of a - b, which as_leading_term does not ask)
                lead: Optional[Expr] = None
                if len(args) == 1 and expr.free_symbols <= set(args):
                    try:
                        lead = expr.as_leading_term(*args)
                    except (PoleError, NotImplementedError, ValueError):
                        lead = None
                if lead is not None and not isinstance(lead, (Add, Order)) and lead.is_zero is not True:
                    expr = lead
                    continue
                lst = expr.extract_leading_order(args)
                expr = add(*[f.expr for (_, f) in lst])
            elif not (isinstance(expr, Integer) and expr.p == 0):
                try:
                    expr = expr.as_leading_term(*args)
                except PoleError:
                    if isinstance(expr, Application) or all(isinstance(a, Application) for a in expr.args):
                        # an expression of functions only (which raise on
                        # their leading term) cannot be simplified further
                        pass
                    else:
                        orders: list[Expr] = []
                        pts = tuple(zip(args, ps))
                        for a in expr.args:
                            if not isinstance(a, Expr):
                                continue
                            try:
                                lt = a.as_leading_term(*args)
                            except PoleError:
                                lt = a
                            if not any(v in lt.free_symbols for v in args):
                                # a factor free of the variables is O(1): an
                                # order term in its own symbols may be 0
                                # (Subs(Derivative(chebyshevt(xi, a), xi), xi, 0)
                                # at a = 0, issue #78)
                                orders.append(order(Integer(1), *pts))
                            elif lt not in args:
                                orders.append(order(lt))
                            else:
                                orders.append(order(lt, *pts))
                        if isinstance(expr, Add):
                            new_expr = order(add(*orders), *pts)
                            if isinstance(new_expr, Add):
                                new_expr = order(add(*[_order_expr(a) for a in new_expr.args]), *pts)
                            expr = _order_expr(new_expr)
                        elif isinstance(expr, Mul):
                            expr = mul(*[_order_expr(a) for a in orders])
                        elif isinstance(expr, Pow):
                            expr = exp(mul(expr.exp, log(expr.base)))
                if _unbounded_oscillation(expr) or _moving_bounds(expr, args):
                    # 1/sin(x) at oo is not O(1), and x*tan(x) is not O(x) (they were); bounds which
                    # move with the variable are no leading term (floor(sqrt(n)) at n = oo, whose
                    # accumulation bounds in 1/n could not be written back in n: sympy/sympy#31933)
                    expr = given_expr
                    break
                # a symbol with zero=True
                if expr.is_zero is True:
                    expr = Integer(0)
                else:
                    expr = expr.as_independent(*args, as_Add=False)[1]
                expr = expand_power_base(expr)
                expr = expand_log(expr)
                if len(args) == 1:
                    # the argument of f(x) in O(f(x)) is irrelevant: the
                    # exponents on top of the tree combine, x**p*(-x)**q is
                    # x**(p + q) for real p, q
                    expr = _combine_exponents(expr, args[0])
        if rs:
            expr = expr.subs(rs)
        if ahead:
            # (log(1/x) is -log(x): the sign is dropped)
            expr = as_expr(expr.as_independent(*ahead, as_Add=False)[1]._xreplace_evaluated(ahead))
    if isinstance(expr, Order):
        expr = expr.expr
    if expr.is_zero is True:
        return Integer(0)
    if not expr.has(*variables):
        expr = Integer(1)
    vp = dict(zip(variables, point))
    variables.sort(key=default_sort_key)
    if not variables:
        return Order(expr)
    return Order(expr, *[Tuple(v, vp[v]) for v in variables])


def _unbounded_oscillation(e: Expr) -> bool:
    """Whether ``e``, a leading term, has accumulation bounds with an
    infinite end: the function has no bound near the point."""
    from .accumbounds import AccumBounds
    from .numbers import Infinity, NegativeInfinity
    return any(isinstance(b, AccumBounds) and (isinstance(b.max, Infinity) or isinstance(b.min, NegativeInfinity))
               for b in e.atoms(AccumBounds))


def _moving_bounds(e: Expr, variables: tuple[Symbol, ...]) -> bool:
    """Whether ``e`` has accumulation bounds whose ends depend on the
    variables."""
    from .accumbounds import AccumBounds
    return any(isinstance(b, AccumBounds) and b.has(*variables) for b in e.atoms(AccumBounds))


def _is_infinity_times_i(p: Expr, infinity: type) -> bool:
    """Whether ``p`` is ``oo*I`` (``-oo*I`` with ``NegativeInfinity``)."""
    from .mul import Mul
    from .numbers import ImaginaryUnit
    return (isinstance(p, Mul) and len(p.args) == 2 and isinstance(p.args[0], infinity)
            and isinstance(p.args[1], ImaginaryUnit))


def _order_contains_or_none(o: Expr, e: Expr) -> Optional[bool]:
    """``o.contains(e)`` of an order term, ``None`` for ``nan``."""
    return o.contains(e) if isinstance(o, Order) else None


def _order_expr(e: Basic) -> Expr:
    """``e.expr`` of an order term (SymPy's ``a.expr``)."""
    if not isinstance(e, Order):
        raise TypeError("an order term is expected, got %s" % (e,))
    return e.expr


def _combine_exponents(expr: Expr, x: Symbol) -> Expr:
    """The factors ``x**q``, ``(-x)**q``, ``(x**r)**q`` and ``(-x**r)**q``
    of ``expr`` with real exponents made powers of ``x`` (SymPy's loop
    over the factors of the dependent part)."""
    from .mul import mul
    from .power import Pow, pow
    margs = list(factors_of(expr.as_independent(x, as_Add=False)[1]))
    minus_x = mul(Integer(-1), x)
    for i, t in enumerate(margs):
        if isinstance(t, Pow):
            b, q = t.base, t.exp
            if (b == x or b == minus_x) and q.is_real is True and not q.has(x):
                margs[i] = pow(x, q)
            elif isinstance(b, Pow) and not b.exp.has(x):
                b2, r = b.base, b.exp
                if (b2 == x or b2 == minus_x) and r.is_real is True:
                    margs[i] = pow(x, mul(r, q))
            elif b.is_Mul and isinstance(b.args[0], Integer) and b.args[0] == -1:
                nb = mul(Integer(-1), b)
                if isinstance(nb, Pow) and not nb.exp.has(x):
                    b2, r = nb.base, nb.exp
                    if (b2 == x or b2 == minus_x) and r.is_real is True:
                        margs[i] = pow(x, mul(r, q))
    return mul(*margs)


def _limit_is_nonzero(ratio: Expr, s: Symbol, point: Expr) -> Optional[bool]:
    """``Limit(ratio, s, point).doit(heuristics=False) != 0``, ``None``
    when the limit is not found."""
    from .limits import Limit
    from .accumbounds import AccumBounds
    from .numbers import ComplexInfinity, Float, Infinity, NegativeInfinity
    if point.is_finite is True and not _is_zero_number(point) and point.has(Float):
        # the limit at a float point rationalises it, and x - 0.1 at x = 1/10 is 5.6e-18: moved to 0 (the
        # series of exp(x) at 0.1 was O((x - 0.1)**3, (x, 0.1)), every term found O((x - 0.1)**3) there)
        from .add import add
        from .symbol import Dummy
        t = Dummy('t')
        ratio, s, point = ratio.subs(s, add(t, point)), t, Integer(0)
    try:
        value = Limit(ratio, s, point).doit()
    except NotImplementedError:
        from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
        if ratio.has(AccumBounds, Floor, Ceiling, Frac):
            # Gruntz's algorithm has no leading term of a function which jumps (floor(sqrt(n)) at
            # n = oo: O(sqrt(n), (n, oo)).contains(1/(1 + floor(sqrt(n)) - sqrt(n))) raised,
            # sympy/sympy#31933); undecided. The other refusals propagate: Gruntz's algorithm
            # relies on them (test_exponentials_of_one_class_with_symbolic_ratio)
            return None
        raise
    if isinstance(value, Limit):
        return None
    if isinstance(value, AccumBounds):
        # the ratio oscillates: the order term contains the expression when the ratio stays away from 0
        # (not SymPy's, for which any limit but 0 meant True: O(exp(-3*x), (x, oo)) contained
        # sin(exp(x)), whose ratio accumulates on AccumBounds(-oo, oo), and the aseries of Ci(x) was
        # O(x**(-3), (x, oo)))
        lower, upper = value.min, value.max
        if lower.is_extended_positive is True or upper.is_extended_negative is True:
            return True
        # or when the inverse ratio is bounded (exp(-4*x)*sin(exp(x)) in O(exp(-3*x), (x, oo)))
        inverse = Limit(1 / ratio, s, point).doit()
        if isinstance(inverse, AccumBounds):
            if inverse.min.is_finite is True and inverse.max.is_finite is True:
                return True
        elif not isinstance(inverse, Limit) and inverse.is_finite is True:
            return True
        return None
    if value.is_zero is None and value.has(Infinity, NegativeInfinity, ComplexInfinity):
        # oo**(-a - 3), the limit of x**(-3)/x**a at oo, is 0, 1 or oo as a symbol decides: undecided (not
        # SymPy's, for which any limit but 0 meant True: x**a + O(x**(-3), (x, oo)) was O(x**(-3), (x, oo)),
        # and the series at oo of every product with x**a a bare order term, sympy/sympy#32055 LO1, LO2)
        return None
    return not (isinstance(value, Integer) and value.p == 0)


def _smaller_together(ratio: Expr, symbols: tuple[Symbol, ...], point: Expr) -> bool:
    """Whether ``ratio`` tends to 0 when the variables go to the point
    together, on the diagonal and where each in turn is the square of the
    others, although it does not in each variable alone: ``(x + y)/(x*y)``
    at infinity, for which ``O(x + y, (x, oo), (y, oo))`` contained ``x*y``
    (SymPy too)."""
    from .numbers import Infinity, NegativeInfinity
    from .power import pow
    from .symbol import Dummy
    t = Dummy('t', positive=True)
    way: Expr = t if isinstance(point, Infinity) else mul_neg(t) if isinstance(point, NegativeInfinity) else add_all(point, t)
    if ratio.free_symbols - set(symbols):
        return False
    for faster in (None, *symbols):
        square = pow(t, Integer(2))
        fast: Expr = square if isinstance(point, Infinity) else mul_neg(square) \
            if isinstance(point, NegativeInfinity) else add_all(point, square)
        rule: dict[Basic, Basic] = {s: fast if s == faster else way for s in symbols}
        try:
            zero = _limit_is_nonzero(as_expr(ratio._xreplace_evaluated(rule)), t,
                                     Infinity() if point.is_infinite is True else Integer(0))
        except (NotImplementedError, ValueError, PoleError):
            return False
        if zero is not False:
            return False
    return True


def mul_neg(a: Expr) -> Expr:
    """``-a``."""
    from .mul import mul
    return mul(Integer(-1), a)


def add_all(*terms: Expr) -> Expr:
    from .add import add
    return add(*terms)


def _power_rule(self: Order, other_expr: Expr, point: Expr) -> Optional[bool]:
    """The comparison of the exponents of ``x**a`` and ``x**b`` in the
    single variable of the order term."""
    from .power import Pow
    from .add import add
    from .mul import mul
    symbol = self.variables[0]
    other = other_expr.as_independent(symbol, as_Add=False)[1]
    mine = self.expr
    # only for exponents free of the variable: n**(2 + 1/n) is O(n**2) at
    # oo although its exponent is larger (sympy/sympy#31923)
    if isinstance(other, Pow) and other.base == symbol and isinstance(mine, Pow) and mine.base == symbol \
            and not other.exp.has(symbol) and not mine.exp.has(symbol):
        rv: Optional[bool] = None
        difference = add(mine.exp, mul(Integer(-1), other.exp))
        if point.is_zero is True:
            rv = difference.is_nonpositive
        if point.is_infinite is True:
            rv = difference.is_nonnegative
        if rv is not None:
            return rv
    return None


def _monomial_rule(quotient: Expr, symbols: tuple[Symbol, ...], point: Expr) -> Optional[bool]:
    """Whether ``O(f)`` contains ``g`` in several variables going to ``0``
    (or all to ``oo``) together, for a quotient ``g/f`` which is a monomial
    ``c*x**a*y**b*...`` (``c`` free of the variables): bounded, so
    contained, when every exponent is nonnegative (nonpositive at
    ``oo``); ``False`` when every one is of the other sign, one of them
    strictly (``f/g`` bounded, ``g`` unbounded); ``None`` for exponents of
    both signs (``y/x``) or of unknown sign, and for other quotients
    (``O(x**2*y, x, y)`` contains ``x**3*y**2``: the ratio was asked of
    the limits in each variable alone, ``1/x`` and ``1/y``, which have no
    sign)."""
    from .mul import Mul
    from .power import Pow
    from .numbers import Infinity
    from sympy_extras.simplify.powsimp import powsimp
    if point.is_zero is True:
        at_zero = True
    elif isinstance(point, Infinity):
        at_zero = False
    else:
        return None
    exponents: dict[Symbol, Expr] = {s: Integer(0) for s in symbols}
    for factor in Mul.make_args(powsimp(quotient)):
        if not isinstance(factor, Expr):
            return None
        if not factor.has(*symbols):
            if factor.is_zero is not False:
                return None
            continue
        if isinstance(factor, Symbol) and factor in exponents:
            exponents[factor] = add_all(exponents[factor], Integer(1))
        elif isinstance(factor, Pow) and isinstance(factor.base, Symbol) and factor.base in exponents \
                and not factor.exp.has(*symbols):
            exponents[factor.base] = add_all(exponents[factor.base], factor.exp)
        else:
            return None
    values = list(exponents.values())
    if any(e.is_extended_real is not True for e in values):
        return None
    # bounded in each variable: nonnegative exponents at 0, nonpositive ones at oo
    if all((e.is_nonnegative if at_zero else e.is_nonpositive) is True for e in values):
        return True
    if all((e.is_nonpositive if at_zero else e.is_nonnegative) is True for e in values) \
            and any((e.is_negative if at_zero else e.is_positive) is True for e in values):
        return False
    return None


# PORTED FROM SYMPY: sympy/series/order.py:Order.contains
@cacheit
def _contains(self: Order, expr: Expr) -> Optional[bool]:
    from .add import Add
    from .mul import mul
    from .numbers import NaN
    from .power import Pow, pow
    from sympy_extras.simplify.powsimp import powsimp
    if expr.is_zero is True:
        return True
    if isinstance(expr, NaN):
        return False
    point = self.point[0] if self.point else Integer(0)
    if isinstance(expr, Order):
        if any(p != point for p in expr.point) or any(p != point for p in self.point):
            return None
        if expr.expr == self.expr:
            # O(1) + O(1), O(1) + O(1, x), ...
            return all(t in self.args[1:] for t in expr.args[1:])
        if isinstance(expr.expr, Add) and (point.is_zero is True or point.is_infinite is True):
            # (at another point the terms of x - 1 are not of its order: O(sqrt(x - 1), (x, 1)) did not contain it)
            return all(self.contains(t) for t in expr.expr.args if isinstance(t, Expr))
        if isinstance(self.expr, Add) and point.is_zero is True:
            found = [_order_contains_or_none(_order(t, self._limits, True), expr)
                     for t in self.expr.args if isinstance(t, Expr)]
            if any(f is True for f in found):
                return True
            # in several variables a sum is larger than each of its terms where they take turns: x*y is in
            # O(x**2 + y**2, x, y) and in neither O(x**2, x, y) nor O(y**2, x, y) (False was returned)
            return False if len(self.variables) == 1 and all(f is False for f in found) else None
        common_symbols: tuple[Symbol, ...]
        if self.variables and expr.variables:
            common_symbols = tuple(s for s in self.variables if s in expr.variables)
        elif self.variables:
            common_symbols = self.variables
        else:
            common_symbols = expr.variables
        if not common_symbols:
            return None
        if _moving_bounds(self.expr, common_symbols) or _moving_bounds(expr.expr, common_symbols):
            # (the leading term of floor(1/sqrt(x)) at 0 is accumulation bounds in x, which have no
            # inverse when their ends are not known real: order(floor(sqrt(n)) - sqrt(n), (n, oo))
            # raised ValueError, sympy/sympy#31933)
            return None
        if isinstance(self.expr, Pow) and len(self.variables) == 1 and self.variables == expr.variables:
            rv = _power_rule(self, expr.expr, point)
            if rv is not None:
                return rv
        if len(common_symbols) > 1 and set(self.variables) == set(expr.variables) == set(common_symbols):
            rv = _monomial_rule(mul(expr.expr, pow(self.expr, Integer(-1))), common_symbols, point)
            if rv is not None:
                return rv
        r: Optional[bool] = None
        ratio = powsimp(mul(self.expr, pow(expr.expr, Integer(-1))), deep=True, combine='exp')
        for s in common_symbols:
            l = _limit_is_nonzero(ratio, s, point)
            if l is None:
                # undecided in one variable: undecided (the limit of y/x is oo*sign(y) as x goes to 0, 0 as y
                # does, and O(x*y**2).contains(O(x**2*y)) was False, the second limit only being used)
                return None
            if r is None:
                r = l
            elif r != l:
                return None
        if r is True and len(common_symbols) > 1 and _smaller_together(ratio, common_symbols, point):
            return False
        return r
    if isinstance(self.expr, Pow) and len(self.variables) == 1:
        rv = _power_rule(self, expr, point)
        if rv is not None:
            return rv
    obj = _order(expr, self._limits, True)
    if not isinstance(obj, Order):
        return None
    return self.contains(obj)


# PORTED FROM SYMPY: sympy/series/order.py:Order._eval_subs
def _subs_variable(self: Order, old: Symbol, new: Expr) -> Optional[Expr]:
    from .symbol import Dummy
    if old not in self.variables:
        return None
    newexpr = self.expr.subs(old, new)
    i = self.variables.index(old)
    newvars: list[Symbol] = list(self.variables)
    newpt: list[Expr] = list(self.point)
    if isinstance(new, Symbol):
        newvars[i] = new
    else:
        syms = new.free_symbols
        if len(syms) == 1 or old in syms:
            var = self.variables[i] if old in syms else next(iter(syms))
            o = new.getO()
            if isinstance(o, Order) and o.expr.limit(var, o.point[0]) == self.point[i]:
                return order(newexpr, (var, o.point[0]))
            point = new.subs(var, self.point[i])
            if point != self.point[i]:
                d = Dummy()
                solution = _solve_for(add_neg(old, new.subs(var, d)), d)
                if solution is None:
                    return None
                linear = _linear_value(solution, old, self.point[i])
                point = linear if linear is not None else solution.limit(old, self.point[i])
                if not _definite_point(point, var):
                    # O(1/x**2, (x, oo)).subs(x, x*y): x goes to oo*sign(y), a point which the sign of y
                    # decides; the order term became 0 (SymPy raised ValueError on the nan it made of it,
                    # sympy/sympy#32055 LO15)
                    raise NotImplementedError("the point of %s after replacing %s by %s is not known: %s"
                                              % (self, old, new, point))
            newvars[i] = var
            newpt[i] = point
        elif not syms:
            # a constant: the variable goes away, as SymPy has it (O(x - 1, (x, 1)) at x = 1 is the order of
            # 0, which is 0, sympy/sympy#31282 O10)
            del newvars[i], newpt[i]
        elif old not in syms:
            found = _variable_of_replacement(old, new, self.point[i])
            if found is not None:
                # O(1/x, (x, oo)).subs(x, p*y) for a positive p is O(1/y, (y, oo)): y is the only symbol
                # which moves x to its point alone. SymPy dropped the point and made an order at 0 in p and
                # y, which absorbed the terms of every series at oo with a symbolic rate (sympy/sympy#32055 LO4)
                newvars[i], newpt[i] = found
            elif _is_zero_number(self.point[i]) and _vanishes_at_zero(new):
                # O(x).subs(x, y*z): the order as y and z go to 0 together, as SymPy gives it
                del newvars[i], newpt[i]
            else:
                raise NotImplementedError("the point of %s after replacing %s by %s is not known"
                                          % (self, old, new))
        else:
            return None
    merged: dict[Symbol, Expr] = {}
    for v, p in zip(newvars, newpt):
        # (a variable replaced by one of the others, or by a function of it: one entry; SymPy's constructor raises
        # "Variables are supposed to be unique symbols" for O(x*y, x, y).subs(x, y))
        if merged.setdefault(v, p) != p:
            raise NotImplementedError("Mixing Order at different points is not supported.")
    return order(newexpr, *[Tuple(v, p) for v, p in merged.items()])


def _is_zero_number(e: Expr) -> bool:
    return e.is_Number and e == 0


def _linear_value(solution: Expr, old: Symbol, p0: Expr) -> Optional[Expr]:
    """The value at a finite point ``p0`` of a ``solution`` linear in
    ``old`` (``old + 0.1`` for the shift ``x -> x - 0.1`` of a series at
    ``0.1``), by substitution; ``None`` otherwise. The limit which the
    other solutions take rationalises the floats: the point ``0.1`` became
    ``1/10``, where every term in ``x - 0.1`` is ``O(1)``, and the series of
    ``sqrt(1 - x**2)`` at ``0.1`` was ``O(1, (x, 1/10))`` (sympy/sympy#23727)."""
    from .function import diff
    if p0.is_finite is not True:
        return None
    slope = diff(solution, old)
    if slope.has(old) or slope.is_zero is not False:
        return None
    value = solution.subs(old, p0)
    return value if value.is_finite is True else None


def _definite_point(point: Expr, var: Symbol) -> bool:
    """Whether ``point`` can be the point of an order term in ``var``: a
    finite expression or a signed infinity, not ``oo*sign(y)``, ``nan``,
    ``zoo`` or an unevaluated limit."""
    from .numbers import ComplexInfinity, Infinity, NaN, NegativeInfinity
    from .limits import Limit
    if point.has(var):
        return False
    if isinstance(point, (Infinity, NegativeInfinity)):
        return True
    return point.is_finite is not False and not point.has(Infinity, NegativeInfinity, ComplexInfinity, NaN, Limit)


def _variable_of_replacement(old: Symbol, new: Expr, p0: Expr) -> Optional[tuple[Symbol, Expr]]:
    """The symbol of ``new`` (which has several, and not ``old``) that alone
    moves ``old`` to ``p0``, with its point: the one symbol ``s`` for which
    ``old = new`` solved for ``s`` has a definite limit as ``old`` goes to
    ``p0`` (``y`` for ``p*y`` with a positive ``p`` at ``oo``, ``y`` going
    to ``oo``; ``p`` goes to ``oo*sign(y)``, which is not definite);
    ``None`` when there is no such symbol or several."""
    from .symbol import Dummy
    from .sorting import default_sort_key
    found: list[tuple[Symbol, Expr]] = []
    for s in sorted(new.free_symbols, key=default_sort_key):
        if not isinstance(s, Symbol):
            continue
        d = Dummy()
        try:
            solution = _solve_for(add_neg(old, new.subs(s, d)), d)
            if solution is None:
                continue
            point = solution.limit(old, p0)
        except (NotImplementedError, PoleError, ValueError, TypeError):
            continue
        if _definite_point(point, s) and not point.has(old):
            found.append((s, point))
    return found[0] if len(found) == 1 else None


def _vanishes_at_zero(e: Expr) -> bool:
    """Whether ``e`` is ``0`` when all its symbols are."""
    value = e.subs({s: Integer(0) for s in e.free_symbols})
    return isinstance(value, Expr) and _is_zero_number(value)


def add_neg(a: Expr, b: Expr) -> Expr:
    """``a - b``."""
    from .add import add
    from .mul import mul
    return add(a, mul(Integer(-1), b))


def _solve_for(equation: Expr, d: Symbol) -> Optional[Expr]:
    """A solution of ``equation == 0`` for ``d`` (the first one of
    SymPy's ``solveset``): solved directly when ``equation`` is linear in
    ``d``, from the roots in radicals when it is rational in ``d``, by the
    native ``solveset`` otherwise (by the foreign one only for an
    equation with wrapped foreign nodes)."""
    from .mul import mul
    from .power import pow
    from .function import diff
    slope = diff(equation, d)
    if not slope.has(d) and slope.is_zero is False:
        rest = equation.subs(d, Integer(0))
        return mul(Integer(-1), rest, pow(slope, Integer(-1)))
    native = _solve_rational(equation, d)
    if native is not None:
        return native
    solved, first = _solveset_first(equation, d)
    if solved:
        return first
    from .basic import preorder_traversal
    if any(node._has_foreign_class() for node in preorder_traversal(equation)):
        # an equation with wrapped foreign nodes: the foreign solveset
        from .bridge import bridge
        return bridge().solve_first(equation, d)
    # several solutions: the first of the native finite set (ordered as
    # SymPy's FiniteSet, by the infimum); nothing for the other sets (a
    # ConditionSet, a union of images), as SymPy's Order finds none
    return _solveset_first_of_many(equation, d)


def _generic(solutions: Basic, d: Symbol) -> Basic:
    """The solutions for generic values of the parameters: a part under
    inequations ``Ne(c, 0)`` on the parameters alone is taken without
    them, a part under an equation ``Eq(c, 0)`` on them is dropped from a
    union (``exp(-d) = k`` is solved under ``Ne(k, 0)``, ``d*exp(d) = k``
    has the case ``Eq(k, 0)``: SymPy's ``solveset``, whose first solution
    ``Order`` takes, has neither). Other conditions (``-pi < im(k) <= pi``
    for ``log(d) = k``) are kept."""
    from sympy_extras.sets.conditionset import ConditionSet
    from sympy_extras.sets.sets import Union, union, Set
    from .logic import And
    from .relational import Eq, Ne
    if isinstance(solutions, Union):
        kept: list[Set] = []
        for part in solutions.args:
            if isinstance(part, ConditionSet) and d not in part.condition.free_symbols \
                    and isinstance(part.condition, Eq):
                continue
            generic = _generic(part, d)
            if not isinstance(generic, Set):
                return solutions
            kept.append(generic)
        return union(*kept) if kept else solutions
    if isinstance(solutions, ConditionSet) and d not in solutions.condition.free_symbols:
        condition = solutions.condition
        parts = condition.args if isinstance(condition, And) else (condition,)
        if all(isinstance(c, Ne) for c in parts):
            return _generic(solutions.base_set, d)
    from sympy_extras.sets.fancysets import ImageSet, image_set
    if isinstance(solutions, ImageSet):
        # an image over the integers at which inequations hold
        # (ConditionSet(_n, Ne(log(k) + 2*I*pi*_n, 0), Integers) for exp(1/d) = k): over the integers
        bases: list[Set] = []
        for base in solutions.base_sets:
            if isinstance(base, ConditionSet):
                condition = base.condition
                parts = condition.args if isinstance(condition, And) else (condition,)
                if all(isinstance(c, Ne) for c in parts):
                    base = base.base_set
            bases.append(base)
        image = solutions.image
        return image_set(Tuple(*solutions.variables), image, *bases)
    return solutions


# PORTED FROM SYMPY: sympy/series/order.py:Order.__new__ (the first solution of solveset)
def _solveset_first(equation: Expr, d: Symbol) -> tuple[bool, Optional[Expr]]:
    """``(True, s)`` with ``s`` the first solution of the native
    ``solveset(equation, d)`` over the complex numbers (``None`` when it
    has none), as SymPy's ``Order`` takes it: the element of a finite set
    (only when it is alone: the order of several is not SymPy's), the
    elements of a complement of finite sets, the value at ``n = 0`` of an
    image of the integers (SymPy's iteration starts there); ``(False,
    None)`` when the native solver does not give such a set."""
    from sympy_extras.sets.fancysets import ImageSet, IntegersClass
    from sympy_extras.sets.sets import Complement, EmptySetClass, FiniteSet
    from sympy_extras.sets import Complexes
    from sympy_extras.solvers.solveset import solveset
    from .relational import Eq
    try:
        solutions = _generic(solveset(Eq(equation, Integer(0)), d, Complexes), d)
    except (NotImplementedError, ValueError, TypeError):
        return False, None
    if isinstance(solutions, EmptySetClass):
        return True, None
    if isinstance(solutions, Complement):
        kept, removed = solutions.args
        if not (isinstance(kept, FiniteSet) and isinstance(removed, FiniteSet)):
            return False, None
        left = [a for a in kept.args if a not in removed.args]
        if len(left) > 1:
            return False, None
        first = left[0] if left else None
        return True, first if isinstance(first, Expr) or first is None else None
    if isinstance(solutions, FiniteSet):
        if len(solutions.args) > 1:
            return False, None
        only = solutions.args[0] if solutions.args else None
        return (True, only) if isinstance(only, Expr) or only is None else (False, None)
    if isinstance(solutions, ImageSet) and len(solutions.variables) == 1 \
            and len(solutions.base_sets) == 1 and isinstance(solutions.base_sets[0], IntegersClass):
        image = solutions.image
        if isinstance(image, Expr):
            return True, image.subs(solutions.variables[0], Integer(0))
    return False, None


# PORTED FROM SYMPY: sympy/series/order.py:Order.__new__ (the first solution of solveset)
def _solveset_first_of_many(equation: Expr, d: Symbol) -> Optional[Expr]:
    """The first element of the native ``solveset(equation, d)`` when it is
    a finite set (or a complement of finite sets) of several elements, in
    the order of SymPy's ``FiniteSet`` (:func:`~sympy_extras.sets.sets._infimum_key`);
    the only solution of the native ``solve`` for a ``ConditionSet``;
    ``None`` for any other set (a union of images: SymPy's Order takes
    none either)."""
    from sympy_extras.sets.sets import Complement, FiniteSet
    from sympy_extras.sets import Complexes
    from sympy_extras.solvers.solveset import solveset
    from .relational import Eq
    try:
        solutions = _generic(solveset(Eq(equation, Integer(0)), d, Complexes), d)
    except (NotImplementedError, ValueError, TypeError):
        return None
    from sympy_extras.sets.conditionset import ConditionSet
    elements: list[Basic] = []
    if isinstance(solutions, Complement):
        kept, removed = solutions.args
        if isinstance(kept, FiniteSet) and isinstance(removed, FiniteSet):
            elements = [a for a in kept.args if a not in removed.args]
    elif isinstance(solutions, FiniteSet):
        elements = list(solutions.args)
    elif isinstance(solutions, ConditionSet):
        # what the native solveset leaves unsolved (log(d) - k, which
        # SymPy's solveset inverts): the native solve's solutions
        from sympy_extras.solvers.solvers import solve_equation
        try:
            # (the principal value, as SymPy's solve gives it: a point for a limit, no case)
            found = solve_equation(equation, d, cases=False)
        except (NotImplementedError, ValueError, TypeError, ZeroDivisionError):
            found = None
        if found is not None and len(found) == 1:
            elements = list(found)
    first = elements[0] if elements else None
    return first if isinstance(first, Expr) else None


def _solve_rational(equation: Expr, d: Symbol) -> Optional[Expr]:
    """The first solution of SymPy's ``solveset`` (the points excluded by
    its ``Complement`` left out) for an equation rational in ``d``
    (:mod:`sympy_extras.polys.rationalsolve`); ``None`` for the other
    equations or without a solution."""
    from sympy_extras.polys.rationalsolve import solveset_rational
    result = solveset_rational(equation, d)
    if result is None or not result[0]:
        return None
    return result[0][0]



O = order
