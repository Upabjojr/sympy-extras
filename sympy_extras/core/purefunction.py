"""Functions of one variable written without the variable: ``f'``,
``(f + g)'``, ``f' + g``, ``f∘g``.

A :class:`PureFunction` is a function as a value, as Mathematica's
``Derivative[1][f]`` or ``f'`` is. Undefined functions (``Function('f')``),
the functions of the library (``sin``, ``exp``), :class:`Lambda` of one
variable and constants are pure functions; so are their sums, products,
quotients and powers (taken pointwise), their compositions (``f @ g``) and
their derivatives (:func:`D`).

The variable is hidden: a pure function keeps its value at a private dummy
symbol, so that its arithmetic, its derivatives (the product rule, the
chain rule, ``sin' = cos``) and its canonical form are those of the
expressions, and two pure functions are equal when their values at the
dummy are. It is never free in the result of :meth:`PureFunction.__call__`,
which puts the argument in its place (at a number, ``D(f)(2)`` is the
``Subs`` of SymPy, where a dummy is bound), nor in the printed form, which
is point-free (``f' + g'``, ``cos``, ``f'∘g*g'``).

Examples
========

>>> from sympy_extras.core import Function, Symbol, D, pure
>>> from sympy_extras.functions import sin
>>> f, g = Function('f'), Function('g')
>>> x = Symbol('x')
>>> D(f)
f'
>>> D(f + g), D(f) + D(g), D(f) + g
(f' + g', f' + g', f' + g)
>>> D(f + g) == D(f) + D(g)
True
>>> D(f + g, evaluate=False)
(f + g)'
>>> D(f, 2), D(f, 5)
(f'', f^(5))
>>> D(f)(x)
Derivative(f(x), x)
>>> (D(f) + g)(x)
g(x) + Derivative(f(x), x)
>>> D(pure(sin)), D(f*g), D(f @ g)
(cos, f*g' + f'*g, f'∘g*g')
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, Final, Optional, Union

from .add import Add, add
from .expr import Expr, ExprLike, to_expr
from .function import AppliedUndef, Application, Derivative, FunctionClass, Lambda, Subs, diff
from .mul import Mul, mul
from .numbers import Integer
from .power import Pow, pow
from .symbol import Dummy, Symbol

__all__ = ['PureFunction', 'FunctionLike', 'pure', 'D']

#: the variable of every pure function: private, so that it never meets a
#: variable of the user (the values are put in its place by ``subs``)
_SLOT: Final[Dummy] = Dummy('xi')
#: the slot of a function of several arguments in the printed form,
#: ``besselj(2, ·)``
_PLACEHOLDER: Final[Symbol] = Symbol('·')
#: the printed name of the identity function
_IDENTITY: Final[str] = 'id'

#: what :func:`pure` turns into a pure function: a pure function, an
#: undefined or library function, a ``Lambda`` of one variable, any
#: callable on expressions (``sin``, ``lambda t: t**2``), or a constant
FunctionLike = Union['PureFunction', FunctionClass, Lambda, Callable[[Expr], ExprLike], ExprLike]


class PureFunction:
    """A function of one variable as a value; see the module.

    The constructor takes the value at the private variable and does not
    evaluate; build pure functions with :func:`pure`, :func:`D`, the
    arithmetic operators and ``@`` (composition) instead.
    """

    __slots__ = ('_body',)

    def __init__(self, body: Expr) -> None:
        self._body: Final[Expr] = body

    @property
    def body(self) -> Expr:
        """The value at the private variable (see :meth:`at`)."""
        return self._body

    @classmethod
    def from_expr(cls, expr: ExprLike, x: Symbol) -> PureFunction:
        """The function ``x ↦ expr``.

        >>> from sympy_extras.core import Derivative, Function, Lambda, Symbol
        >>> from sympy_extras.core.purefunction import PureFunction
        >>> f, x = Function('f'), Symbol('x')
        >>> PureFunction.from_expr(Derivative(f(x), x), x)
        f'
        >>> PureFunction.from_lambda(Lambda(x, Derivative(f(x), x)))
        f'
        """
        return cls(to_expr(expr).subs(x, _SLOT))

    @classmethod
    def from_lambda(cls, function: Lambda) -> PureFunction:
        """The pure function of a ``Lambda`` of one variable."""
        if function.nargs != 1:
            raise TypeError('a pure function has one variable, %s has %d' % (function, function.nargs))
        return cls.from_expr(function.expr, function.variables[0])

    def at(self, x: Symbol) -> Expr:
        """The value at the variable ``x`` (``self(x)``)."""
        return self(x)

    def __call__(self, value: ExprLike) -> Expr:
        """The value at ``value``: ``D(f)(x)`` is ``Derivative(f(x), x)``,
        ``D(f)(2)`` is ``Subs(Derivative(f(_x), _x), _x, 2)``."""
        return self._body.subs(_SLOT, to_expr(value))

    def as_lambda(self, x: Optional[Symbol] = None) -> Lambda:
        """``self`` as ``Lambda(x, self(x))`` (``x`` a new dummy by default)."""
        variable = Dummy('x') if x is None else x
        return Lambda(variable, self(variable))

    @property
    def free_symbols(self) -> set[Symbol]:
        """The parameters (the variable is not one)."""
        return {s for s in self._body.free_symbols if s != _SLOT}

    # --- arithmetic, pointwise ---------------------------------------------

    def __add__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(add(self._body, pure(other)._body))

    def __radd__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(add(pure(other)._body, self._body))

    def __sub__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(add(self._body, mul(Integer(-1), pure(other)._body)))

    def __rsub__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(add(pure(other)._body, mul(Integer(-1), self._body)))

    def __neg__(self) -> PureFunction:
        return PureFunction(mul(Integer(-1), self._body))

    def __pos__(self) -> PureFunction:
        return self

    def __mul__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(mul(self._body, pure(other)._body))

    def __rmul__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(mul(pure(other)._body, self._body))

    def __truediv__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(mul(self._body, pow(pure(other)._body, Integer(-1))))

    def __rtruediv__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(mul(pure(other)._body, pow(self._body, Integer(-1))))

    def __pow__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(pow(self._body, pure(other)._body))

    def __rpow__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(pow(pure(other)._body, self._body))

    def __matmul__(self, other: FunctionLike) -> PureFunction:
        """The composition ``self∘other``: ``(f @ g)(x) = f(g(x))``."""
        return PureFunction(self._body.subs(_SLOT, pure(other)._body))

    def __rmatmul__(self, other: FunctionLike) -> PureFunction:
        return PureFunction(pure(other)._body.subs(_SLOT, self._body))

    # --- calculus ----------------------------------------------------------

    def diff(self, n: int = 1, evaluate: bool = True) -> PureFunction:
        """The ``n``-th derivative (see :func:`D`)."""
        if n < 0:
            raise ValueError('the order of a derivative is not negative: %d' % (n,))
        if n == 0:
            return self
        if evaluate:
            return PureFunction(diff(self._body, (_SLOT, n)))
        return PureFunction(Derivative(self._body, (_SLOT, Integer(n))))

    def doit(self) -> PureFunction:
        """The unevaluated derivatives evaluated: ``(f + g)'`` is
        ``f' + g'``."""
        return PureFunction(self._body.doit())

    # --- equality, printing ------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PureFunction):
            return NotImplemented
        return self._body == other._body

    def __ne__(self, other: object) -> bool:
        if not isinstance(other, PureFunction):
            return NotImplemented
        return self._body != other._body

    def __hash__(self) -> int:
        return hash(('PureFunction', self._body))

    def __str__(self) -> str:
        found = _point_free(self._body, _SLOT)
        if found is not None:
            return found
        names = {s.name for s in self.free_symbols}
        free = [n for n in ('x', 't', 'u', 's') if n not in names]
        variable = Symbol(free[0]) if free else Dummy('x')
        return str(Lambda(variable, self(variable)))

    def __repr__(self) -> str:
        return self.__str__()


def pure(f: FunctionLike) -> PureFunction:
    """``f`` as a pure function: an undefined function, a function of the
    library (``sin``), a ``Lambda`` of one variable, a callable on
    expressions, or a constant (the constant function).

    >>> from sympy_extras.core import Function, Lambda, Symbol, pure
    >>> from sympy_extras.functions import exp
    >>> x = Symbol('x')
    >>> pure(Function('f')), pure(exp), pure(Lambda(x, x**2)), pure(3)
    (f, exp, id**2, 3)
    """
    if isinstance(f, PureFunction):
        return f
    if isinstance(f, Lambda):
        return PureFunction.from_lambda(f)
    if isinstance(f, (Expr, int, float, Fraction)):
        return PureFunction(to_expr(f))
    if isinstance(f, FunctionClass):
        if f.nargs is not None and 1 not in f.nargs:
            raise TypeError('%s does not take one argument' % (f,))
        return PureFunction(f(_SLOT))
    return PureFunction(to_expr(f(_SLOT)))


def D(f: FunctionLike, n: int = 1, evaluate: bool = True) -> PureFunction:
    """The ``n``-th derivative of the function ``f``, without its variable:
    ``D(f)`` is ``f'``, ``D(f + g)`` is ``f' + g'``, ``D(sin)`` is ``cos``.
    With ``evaluate=False`` the derivative stays unevaluated, ``(f + g)'``,
    until :meth:`PureFunction.doit`.

    >>> from sympy_extras.core import Function, D
    >>> f, g = Function('f'), Function('g')
    >>> D(f*g), D(f, evaluate=False).doit() == D(f)
    (f*g' + f'*g, True)
    """
    return pure(f).diff(n, evaluate)


# --- the point-free printed form -------------------------------------------

def _wrapped(s: str) -> str:
    """``s`` in parentheses unless it is one operand: no space or sign
    outside parentheses (``f``, ``f'``, ``f'∘g``, ``(f + g)'``,
    ``besselj(2, ·)``)."""
    depth = 0
    for c in s:
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif depth == 0 and c in ' +-*/':
            return '(' + s + ')'
    return s


def _primes(name: str, n: Expr) -> str:
    """``name`` with ``n`` primes: ``f'``, ``f''``, ``f'''``, ``f^(4)``."""
    if isinstance(n, Integer) and 1 <= n.p <= 3:
        return name + "'" * n.p
    return '%s^(%s)' % (name, n)


def _point_free(e: Expr, slot: Symbol) -> Optional[str]:
    """The point-free form of ``slot ↦ e``, ``None`` when a part of it has
    none."""
    shown = _display(e, slot)
    return None if shown is None else str(shown)


def _display(e: Expr, slot: Symbol) -> Optional[Expr]:
    """``e`` with each function applied to the variable replaced by a
    symbol named after the function, so that the printer writes the sums,
    products and powers: ``f(xi) + Derivative(g(xi), xi)`` is shown as
    ``f + g'``."""
    if e == slot:
        return Symbol(_IDENTITY)
    if not e.has(slot):
        return e
    if isinstance(e, (Add, Mul, Pow)):
        parts: list[Expr] = []
        for a in e.args:
            shown = _display(a, slot)
            if shown is None:
                return None
            parts.append(shown)
        if isinstance(e, Add):
            return add(*parts)
        if isinstance(e, Mul):
            return mul(*parts)
        return pow(parts[0], parts[1])
    name = _name(e, slot)
    return None if name is None else Symbol(name)


def _name(e: Expr, slot: Symbol) -> Optional[str]:
    """The point-free name of a function node of ``slot ↦ e``: ``f``,
    ``sin``, ``f'``, ``(f + g)'``, ``f'∘g``, ``besselj(2, ·)``."""
    if isinstance(e, Derivative):
        if e.has_symbolic_order and any(n.has(slot) for _, n in e.variable_orders):
            return None
        if any(v != slot for v, _ in e.variable_orders) or len(e.variable_orders) != 1:
            return None
        inner = _point_free(e.expr, slot)
        if inner is None:
            return None
        return _primes(_wrapped(inner), e.variable_orders[0][1])
    if isinstance(e, Subs):
        if len(e.variables) != 1:
            return None
        v, point = e.variables[0], e.point[0]
        if v != slot and e.expr.has(slot):
            return None
        outer = _point_free(e.expr, v)
        inner = _point_free(point, slot)
        if outer is None or inner is None:
            return None
        return outer if point == slot else _wrapped(outer) + '∘' + _wrapped(inner)
    if isinstance(e, (AppliedUndef, Application)):
        holding = [a for a in e.args if a.has(slot)]
        if len(holding) != 1:
            return None
        argument = holding[0]
        written = str(e.xreplace({argument: _PLACEHOLDER}))
        if len(e.args) == 1 and written.endswith('(·)'):
            written = written[:-3]
        if argument == slot:
            return written
        inner = _point_free(argument, slot)
        return None if inner is None else written + '∘' + _wrapped(inner)
    return None
