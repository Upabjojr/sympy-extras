"""The unevaluated integral of the core: ``Integral(f, x)`` and
``Integral(f, (x, a, b))``.

:func:`sympy_extras.integrals.definite.definite_integral` returns the
definite one when no method gives a value, as SymPy's ``integrate``
returns its ``Integral``; the indefinite one is the integral which no
antiderivative checks. The node never evaluates (its ``doit`` runs the
integrator), the derivative of an indefinite integral in its variable is
its integrand, and :mod:`sympy_extras.interop` converts it to SymPy's
``Integral(f, x)`` or ``Integral(f, (x, a, b))``. Its series is ported
from SymPy's ``Integral._eval_nseries`` (``sympy/integrals/integrals.py``).

Examples
========

>>> from sympy_extras.core import symbols, Integer, oo
>>> from sympy_extras.functions import exp
>>> from sympy_extras.integrals.integral import Integral
>>> x, y = symbols('x y')
>>> F = Integral(exp(x**2)*y, x)
>>> F, F.diff(x), F.diff(y), F.free_symbols == {x, y}
(Integral(y*exp(x**2), x), y*exp(x**2), Integral(exp(x**2), x), True)
>>> G = Integral(exp(-y*x**2), x, Integer(0), oo)
>>> G, G.free_symbols == {y}, G.subs(y, 2)
(Integral(exp(-x**2*y), (x, 0, oo)), True, Integral(exp(-2*x**2), (x, 0, oo)))
>>> G.subs(y, 1).evalf(20)
0.88622692545275801365

A definite integral without free symbols is a number, evaluated by
mpmath's tanh-sinh quadrature (:mod:`sympy_extras.integrals._evalf`, a
port of SymPy's ``evalf_integral``).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/integrals/integrals.py (Integral._eval_nseries) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; one variable of integration.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from typing import Final, Iterable, Mapping, Optional

import mpmath

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.basic import Basic, NodePrinter
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import Subs
from sympy_extras.core.numbers import Integer
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['Integral', 'is_unevaluated']


class Integral(Expr):
    """``Integral(function, variable)``, an indefinite integral, or
    ``Integral(function, variable, lower, upper)``, the definite integral
    over ``(lower, upper)``, left unevaluated. The constructor only checks
    and stores its arguments. Its numerical value (``evalf``) is a
    quadrature, none for an integrand with a delta function of the
    variable, which the quadrature cannot see (``doit`` integrates it;
    see ``docs/conventions.md``)."""

    __slots__ = ('_function', '_variable', '_bounds')

    def __init__(self, function: ExprLike, variable: Symbol, lower: Optional[ExprLike] = None,
                 upper: Optional[ExprLike] = None) -> None:
        if not isinstance(function, (Expr, int, float, Fraction)):
            raise TypeError("an expression is expected, got %s" % (function,))
        if not isinstance(variable, Symbol):
            raise TypeError("a symbol is expected, got %s" % (variable,))
        if (lower is None) != (upper is None):
            raise TypeError("both bounds or neither are expected")
        # the Python numbers are converted: Integral(x, x, 0, 1) has the
        # bounds Integer(0) and Integer(1), as Sum, Product and Limit have
        self._function: Final[Expr] = to_expr(function)
        self._variable: Final[Symbol] = variable
        self._bounds: Final[Optional[tuple[Expr, Expr]]] = \
            None if lower is None or upper is None else (to_expr(lower), to_expr(upper))
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        if self._bounds is None:
            return (self._function, self._variable)
        return (self._function, self._variable, self._bounds[0], self._bounds[1])

    @property
    def function(self) -> Expr:
        return self._function

    @property
    def variable(self) -> Symbol:
        return self._variable

    @property
    def bounds(self) -> Optional[tuple[Expr, Expr]]:
        """``(lower, upper)`` for a definite integral, ``None`` otherwise."""
        return self._bounds

    @property
    def free_symbols(self) -> set[Symbol]:
        if self._bounds is None:
            # an indefinite integral depends on its variable (SymPy's)
            return self._function.free_symbols | {self._variable}
        lower, upper = self._bounds
        return (self._function.free_symbols - {self._variable}) | lower.free_symbols | upper.free_symbols

    @property
    def bound_symbols(self) -> tuple[Symbol, ...]:
        """The variable of a definite integral (an indefinite one is a
        function of its variable)."""
        return () if self._bounds is None else (self._variable,)

    def _rename_bound(self, rule: Mapping[Basic, Basic]) -> Basic:
        # (the bounds are outside of the scope of the variable)
        if self._bounds is None:
            return self
        f, v = self._function._xreplace_evaluated(rule), rule.get(self._variable, self._variable)
        return Integral._rebuild(self, (f, v, *self._bounds))

    def _scopes(self) -> Iterable[tuple[Basic, frozenset[Symbol]]]:
        inside, outside = frozenset(self.bound_symbols), frozenset[Symbol]()
        parts: list[tuple[Basic, frozenset[Symbol]]] = [(self._function, inside), (self._variable, inside)]
        return parts + [(bound, outside) for bound in self._bounds or ()]

    @staticmethod
    def _checked(args: tuple[Basic, ...]) -> tuple[Expr, Symbol, Optional[Expr], Optional[Expr]]:
        if len(args) == 2:
            f, v = args
            if isinstance(f, Expr) and isinstance(v, Symbol):
                return f, v, None, None
        elif len(args) == 4:
            f, v, a, b = args
            if isinstance(f, Expr) and isinstance(v, Symbol) and isinstance(a, Expr) and isinstance(b, Expr):
                return f, v, a, b
        raise TypeError("invalid arguments of an Integral: %s" % (args,))

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        f, v, a, b = self._checked(args)
        return Integral(f, v, a, b)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        return self._rebuild(args)

    @property
    def is_number(self) -> bool:
        # SymPy's Integral.is_number: a definite integral without free
        # symbols is a number (its variable is bound); not inside other
        # nodes, whose facts would run the quadrature (as for Sum)
        return self._bounds is not None and not self.free_symbols

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        # PORTED FROM SYMPY: sympy/core/evalf.py:evalf_integral (sympy_extras.integrals._evalf)
        if self._bounds is None or self.free_symbols:
            return None
        from ._evalf import evalf_integral
        return evalf_integral(self._function, self._variable, self._bounds[0], self._bounds[1], prec)

    def _eval_facts(self) -> dict[str, bool]:
        commutative = self._function.is_commutative
        return {} if commutative is None else {'commutative': commutative}

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # the variable is the one of the integration (SymPy's Integral(f,
        # x).subs(x, y) is Integral(f, (x, y)), which is not kept here)
        if self == old:
            return new
        safe = self._without_capture(old, new)
        if safe is not self:
            return safe._subs(old, new)
        if self._bounds is None and old == self._variable and isinstance(new, Expr):
            changed = self._change_of_variable(new)
            if changed is not None:
                return changed
        f: Basic = self._function if old == self._variable else self._function._subs(old, new)
        if self._bounds is None:
            if old == self._variable or f is self._function:
                return self
            if not isinstance(f, Expr):
                raise TypeError("the substitution made %s a non-expression" % (self,))
            if self._variable in new.free_symbols and self._variable not in old.free_symbols and isinstance(new, Expr):
                # what the integration holds constant becomes a function of its variable: the substitution
                # comes after the integration (Integral(cos(x + y), x) at y = x was Integral(cos(2*x), x))
                if isinstance(old, Symbol):
                    return Subs(self, old, new)
                constant = Dummy('c')
                g = self._function._subs(old, constant)
                if not isinstance(g, Expr):
                    raise TypeError("the substitution made %s a non-expression" % (self,))
                return Subs(Integral(g, self._variable), constant, new)
            return Integral(f, self._variable)
        a, b = self._bounds[0]._subs(old, new), self._bounds[1]._subs(old, new)
        if f is self._function and a is self._bounds[0] and b is self._bounds[1]:
            return self
        if not (isinstance(f, Expr) and isinstance(a, Expr) and isinstance(b, Expr)):
            raise TypeError("the substitution made %s a non-expression" % (self,))
        return Integral(f, self._variable, a, b)

    def _change_of_variable(self, new: Expr) -> Optional[Expr]:
        """The indefinite integral at ``x = g(u)``, ``g`` a function of one
        symbol ``u``: ``Integral(f(g(u))*g'(u), u)``, an antiderivative of
        ``f`` at ``g(u)`` up to a constant (the series driver renames the
        variable to a positive dummy and moves the point to 0, by which
        ``Integral(exp(x), x).series(x)`` stayed unevaluated,
        sympy/sympy#11394, and the series at 1, from the left and at ``oo``
        were wrong); ``None`` for a number or an expression in several
        symbols, or a ``u`` on which the integrand depends otherwise."""
        symbols = new.free_symbols
        if len(symbols) != 1:
            return None
        u = next(iter(symbols))
        if u != self._variable and u in self._function.free_symbols:
            return None
        moved = self._function._subs(self._variable, new)
        if not isinstance(moved, Expr):
            return None
        return Integral(moved if new == u else moved*new.diff(u), u)

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        if self._bounds is None:
            if s == self._variable:
                return self._function
            if s not in self._function.free_symbols:
                return Integer(0)
            # under the integral sign, as SymPy's Integral._eval_derivative
            return Integral(self._function.diff(s), self._variable)
        if s not in self.free_symbols:
            return Integer(0)
        # Leibniz's rule
        lower, upper = self._bounds
        result: Expr = Integer(0)
        if s in self._function.free_symbols and s != self._variable:
            result = Integral(self._function.diff(s), self._variable, lower, upper)
        if s in upper.free_symbols:
            result = result + self._function.subs(self._variable, upper) * upper.diff(s)
        if s in lower.free_symbols:
            result = result - self._function.subs(self._variable, lower) * lower.diff(s)
        return result

    @evaluating
    def doit(self) -> Expr:
        """The integral by
        :func:`~sympy_extras.integrals.indefinite.indefinite_integral` or
        :func:`~sympy_extras.integrals.definite.definite_integral` (itself
        again when it is not found), the integrals of its integrand
        evaluated first."""
        function = self._function
        if function.has(Integral):
            # the integrals of the integrand first, as SymPy's deep doit:
            # Integral(Integral(x*y, x), y).doit() stayed, the integrators
            # do not look into a node
            function = function.doit()
        if self._bounds is None:
            from .indefinite import indefinite_integral
            return indefinite_integral(function, self._variable)
        from .definite import definite_integral
        return definite_integral(function, (self._variable, self._bounds[0], self._bounds[1]))

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        return integral_nseries(self._function, self._variable, self._bounds, x, n, logx)

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        # (SymPy leaves the integral as it is: Integral(sin(t), (t, 0, x)) was its own leading term)
        from sympy_extras.core.order import Order
        for n in (1, 2, 4, 8):
            series = self._eval_nseries(x, n, logx, cdir)
            if is_unevaluated(series):
                return self
            known = series.removeO() if series.has(Order) else series
            if known != 0:
                return known.as_leading_term(x, logx=logx, cdir=cdir)
            if not series.has(Order):
                return known
        return self

    def _sympystr(self, printer: NodePrinter) -> str:
        if self._bounds is None:
            return 'Integral(%s, %s)' % (printer.doprint(self._function), printer.doprint(self._variable))
        return 'Integral(%s, (%s, %s, %s))' % (printer.doprint(self._function), printer.doprint(self._variable),
                                              printer.doprint(self._bounds[0]), printer.doprint(self._bounds[1]))


# PORTED FROM SYMPY: sympy/integrals/integrals.py:Integral._eval_nseries
def integral_nseries(function: Expr, variable: Symbol, bounds: Optional[tuple[Expr, Expr]], x: Symbol, n: int,
                     logx: Optional[Expr]) -> Expr:
    """The series of an integral: the series of the integrand (in the
    variable of integration when ``x`` is a bound) integrated term by term,
    its order term multiplied by ``x``.

    That series in the variable of integration holds near 0 alone: with
    ``x`` for a bound and ``c`` for the other one, ``Integral(f, (t, 0,
    c))`` is a constant of its own, the terms of ``f`` which are singular
    at 0 integrated to ``c`` apart (SymPy integrates the truncated series
    up to ``c``: ``Integral(exp(t), (t, x, 1))`` has the constant term
    ``5/3`` for ``E - 1``; sympy/sympy#31287).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.integral import Integral
    >>> t, x = symbols('t x')
    >>> Integral(exp(t), t, x, 1).series(x, 0, 3)
    E - 1 - x - x**2/2 + O(x**3)
    """
    if bounds is not None and any(x in bound.free_symbols for bound in bounds) \
            and not (x in bounds and (x == bounds[0] or bounds[0] == 0) and (x == bounds[1] or bounds[1] == 0)):
        return _series_in_a_bound(function, variable, bounds, x, n, logx)
    from sympy_extras.core.function import expand_mul
    symb = variable if bounds is not None and x in bounds else x
    terms, orders = _integrated_series(function, symb, x, n, logx)
    integral = Integral(terms, variable) if bounds is None else Integral(terms, variable, bounds[0], bounds[1])
    return expand_mul(integral.doit()) + orders * x


def _integrated_series(function: Expr, symb: Symbol, x: Symbol, n: int, logx: Optional[Expr]) -> tuple[Expr, Expr]:
    """The terms of the series of ``function`` in ``symb`` at 0 and its
    order terms, written in ``x``."""
    from sympy_extras.core.add import add
    from sympy_extras.core.expr import terms_of
    from sympy_extras.core.order import Order
    series = function.nseries(symb, n=n, logx=logx)
    terms = add(*[t for t in terms_of(series) if not t.has(Order)])
    orders: list[Expr] = []
    for o in terms_of(series):
        if o.has(Order):
            moved = o.subs(symb, x)
            assert isinstance(moved, Expr)
            orders.append(moved)
    return terms, add(*orders)


def _series_in_a_bound(function: Expr, variable: Symbol, bounds: tuple[Expr, Expr], x: Symbol, n: int,
                       logx: Optional[Expr]) -> Expr:
    """The series of ``Integral(function, (variable, a, b))`` with ``x`` in
    a bound and not both of them 0 or ``x``. One bound which is ``x``: the
    integral from ``x`` to ``c`` is that of the singular terms ``s`` of the
    series from ``x`` to ``c``, and that of ``function - s`` from 0 to
    ``c`` less the one from 0 to ``x``. Other bounds: the value at ``x =
    0`` and the integral of the series of the derivative by Leibniz's rule,
    when both are regular there. The integral itself when it depends on
    ``x`` otherwise too, or a constant is not found."""
    from sympy_extras.core.add import Add, add
    from sympy_extras.core.function import expand_mul
    from sympy_extras.core.numbers import nan, oo, zoo
    unexpanded = Integral(function, variable, bounds[0], bounds[1])
    if x in function.free_symbols:
        return unexpanded
    lower, upper = bounds
    if x in bounds and not (x in lower.free_symbols and x in upper.free_symbols):
        sign, other = (-1, upper) if lower == x else (1, lower)
        terms, orders = _integrated_series(function, variable, x, n, logx)
        singular = add(*[t for t in Add.make_args(terms)
                         if variable in t.free_symbols and t.subs(variable, 0).has(nan, oo, -oo, zoo)])
        constant = Integral(function - singular, variable, Integer(0), other).doit()
        near = expand_mul(Integral(terms - singular, variable, Integer(0), x).doit())
        # (the expansion is that for x > 0)
        positive = Dummy('x', positive=True)
        apart: Expr = Integer(0) if singular == 0 \
            else Integral(singular, variable, positive, other).doit().subs(positive, x)
        if constant.has(nan, oo, -oo, zoo) or is_unevaluated(near) or is_unevaluated(apart):
            return unexpanded
        # the integral from c to x: that of s, less the constant, plus the one from 0 to x
        return sign * (near - constant - apart) + orders * x
    derivative = unexpanded.diff(x)
    terms, orders = _integrated_series(derivative, x, x, n, logx)
    start = [bound.subs(x, 0) for bound in bounds]
    if any(e.has(nan, oo, -oo, zoo) for e in start) or terms.subs(x, 0).has(nan, oo, -oo, zoo):
        return unexpanded
    constant = Integral(function, variable, start[0], start[1]).doit()
    if constant.has(nan, oo, -oo, zoo):
        return unexpanded
    return constant + expand_mul(Integral(terms.subs(x, variable), variable, Integer(0), x).doit()) + orders * x


def is_unevaluated(e: Basic) -> bool:
    """Whether ``e`` has an unevaluated integral: an :class:`Integral`, a
    :class:`~sympy_extras.integrals.risch.risch.NonElementaryIntegral` or
    SymPy's ``Integral`` wrapped in a node of the core.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.integral import Integral, is_unevaluated
    >>> x = symbols('x')
    >>> is_unevaluated(x + Integral(x**x, x)), is_unevaluated(x**2/2)
    (True, False)
    """
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.integrals.risch.risch import NonElementaryIntegral
    for node in preorder_traversal(e):
        if isinstance(node, (Integral, NonElementaryIntegral)):
            return True
        if node._is_foreign_node() and node._compare_name() in ('Integral', 'NonElementaryIntegral'):
            return True
    return False
