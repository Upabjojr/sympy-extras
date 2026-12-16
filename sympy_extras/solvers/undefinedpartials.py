"""The partial derivatives of undefined functions at compound arguments
in one form.

The derivative of `f(x + y, x y)` by `x` is a sum of nodes
``Subs(Derivative(f(_xi_1, x*y), _xi_1), _xi_1, x + y)``. A second
derivative has nodes in which the variable is also the argument of the
other slot, ``Subs(Derivative(f(_xi_1, x*y), _xi_1, y), _xi_1, x + y)``:
it is `x f_{12}(x + y, x y)`, and the derivative in the other order is the
same `f_{12}` inside another node. Equal terms are then not collected, and
an invariance condition which is zero does not look so. Nor can a value be
substituted for a variable the node is differentiated by.

:class:`UndefinedPartials` writes the partial derivative `f^{(m)}` with
the multi-index `m` as an undefined function of its own, applied to the
arguments of `f`: the derivatives are computed by the chain rule,

.. math:: \\partial_v f^{(m)}(a_1, \\ldots, a_n)
          = \\sum_i f^{(m + e_i)}(a_1, \\ldots, a_n) \\, \\partial_v a_i ,

the order of the differentiations does not matter (the functions are
assumed to be smooth, as everywhere in the package) and a substitution
acts on the arguments. :meth:`UndefinedPartials.back` writes the result
with ``Derivative`` and ``Subs`` again, every partial derivative in one
form.
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, Subs, UndefinedFunction, diff
from sympy_extras.core.numbers import Integer
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['UndefinedPartials']

#: the orders of differentiation in the arguments of a function
MultiIndex = tuple[int, ...]


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, the nodes evaluated."""
    if not rule:
        return e
    result = e._xreplace_evaluated(rule)
    if not isinstance(result, Expr):
        raise TypeError("expected an expression, got %s" % (result,))
    return result


def _is_binding(e: Basic) -> bool:
    """Whether ``e`` is a derivative or has bound variables of its own (an
    integral, a sum, ...)."""
    return isinstance(e, Derivative) or bool(e.bound_symbols)


class UndefinedPartials:
    """The partial derivatives of undefined functions as functions.

    Examples
    ========

    >>> from sympy_extras.core import Function, diff, symbols
    >>> from sympy_extras.solvers.undefinedpartials import UndefinedPartials
    >>> x, y = symbols('x y')
    >>> f = Function('f')
    >>> e = diff(f(x + y, x*y), x, y) - diff(f(x + y, x*y), y, x)
    >>> e == 0
    False
    >>> partials = UndefinedPartials()
    >>> partials.forward(e).expand()
    0
    >>> partials.back(partials.forward(diff(f(x + y), x)))
    Subs(Derivative(f(_xi_1), _xi_1), _xi_1, x + y)
    """

    def __init__(self) -> None:
        self._functions: Final[dict[tuple[UndefinedFunction, MultiIndex], UndefinedFunction]] = {}
        self._partials: Final[dict[UndefinedFunction, tuple[UndefinedFunction, MultiIndex]]] = {}

    # ------------------------------------------------------------------
    # to the functions

    def forward(self, e: Expr) -> Expr:
        """``e`` with the derivatives of undefined functions written as
        functions. A derivative or a ``Subs`` around a node with bound
        variables (an integral) is left as it is."""
        rule: dict[Basic, Basic] = {}
        stack: list[Basic] = [e]
        while stack:
            node = stack.pop()
            if isinstance(node, (Derivative, Subs)):
                if node not in rule:
                    converted = self._converted(node)
                    if converted is not None:
                        rule[node] = converted
            elif not node.bound_symbols:
                stack.extend(node.args)
        return _replaced(e, rule)

    def _converted(self, node: Expr) -> Optional[Expr]:
        """A ``Derivative`` or a ``Subs`` carried out on the functions."""
        if isinstance(node, Derivative):
            inner = None if node.has_symbolic_order else self._plain(node.expr)
            if inner is None:
                return None
            for v, n in node.variable_count:
                for _ in range(n):
                    inner = self.derivative(inner, v)
            return inner
        if isinstance(node, Subs):
            inner = self._plain(node.expr)
            if inner is None:
                return None
            rule: dict[Basic, Basic] = {v: self.forward(p) for v, p in zip(node.variables, node.point)}
            return _replaced(inner, rule)
        return None

    def _plain(self, e: Expr) -> Optional[Expr]:
        """``e`` written with the functions, ``None`` when a derivative or
        a node with bound variables remains in it."""
        converted = self.forward(e)
        stack: list[Basic] = [converted]
        while stack:
            node = stack.pop()
            if _is_binding(node):
                return None
            stack.extend(node.args)
        return converted

    def derivative(self, e: Expr, v: Symbol) -> Expr:
        """The derivative by ``v`` of an expression written with the
        functions, by the chain rule."""
        if v not in e.free_symbols:
            return Integer(0)
        placeholders: dict[Basic, Basic] = {}
        applied: list[tuple[Dummy, AppliedUndef]] = []
        stack: list[Basic] = [e]
        while stack:
            node = stack.pop()
            if isinstance(node, AppliedUndef):
                if node not in placeholders:
                    d = Dummy('f%d' % len(applied))
                    placeholders[node] = d
                    applied.append((d, node))
            else:
                stack.extend(node.args)
        back: dict[Basic, Basic] = {d: node for d, node in applied}
        outer = _replaced(e, placeholders)
        terms: list[Expr] = [_replaced(diff(outer, v), back)]
        for d, node in applied:
            if v not in node.free_symbols:
                continue
            chain = [self._partial(node, i)*self.derivative(a, v) for i, a in enumerate(node.args)]
            terms.append(_replaced(diff(outer, d), back)*add(*chain))
        return add(*terms)

    def _partial(self, node: AppliedUndef, i: int) -> Expr:
        """The derivative of a function by its ``i``-th argument."""
        function, orders = self._partials.get(node.function, (node.function, (0,)*len(node.args)))
        orders = tuple(m + (1 if j == i else 0) for j, m in enumerate(orders))
        key = (function, orders)
        if key not in self._functions:
            name = '%s^(%s)#%d' % (function.name, ','.join(str(m) for m in orders), len(self._functions))
            new = Function(name)
            self._functions[key] = new
            self._partials[new] = key
        return self._functions[key](*node.args)

    # ------------------------------------------------------------------
    # back to the derivatives

    def back(self, e: Expr) -> Expr:
        """``e`` with the functions written as derivatives: ``Derivative``
        by the arguments which are symbols occurring in no other argument,
        inside a ``Subs`` for the other ones."""
        if not self._partials:
            return e
        rule: dict[Basic, Basic] = {}
        stack: list[Basic] = [e]
        while stack:
            node = stack.pop()
            if isinstance(node, AppliedUndef) and node.function in self._partials:
                if node not in rule:
                    rule[node] = self._derivative_of(node)
            else:
                stack.extend(node.args)
        return _replaced(e, rule)

    def _derivative_of(self, node: AppliedUndef) -> Expr:
        function, orders = self._partials[node.function]
        args = [self.back(a) for a in node.args]
        inner = list(args)
        counts: list[tuple[Symbol, int]] = []
        variables: list[Symbol] = []
        point: list[Expr] = []
        for i, (a, m) in enumerate(zip(args, orders)):
            if not m:
                continue
            if isinstance(a, Symbol) and not any(a in b.free_symbols for j, b in enumerate(args) if j != i):
                counts.append((a, m))
                continue
            xi = Dummy('xi_%d' % (i + 1))
            inner[i] = xi
            counts.append((xi, m))
            variables.append(xi)
            point.append(a)
        derivative = Derivative(function(*inner), *counts)
        return Subs(derivative, tuple(variables), tuple(point)) if variables else derivative
