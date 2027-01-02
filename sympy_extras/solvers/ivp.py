"""Initial and boundary value problems of ordinary differential equations.

:func:`apply_conditions` keeps, of the general solutions of an ordinary
differential equation (those of :func:`~sympy_extras.solvers.ode.solve_ode`),
what satisfies conditions on the values of the function and of its
derivatives at given points, written as in SymPy's ``dsolve(..., ics=...)``:
``{y(0): 1, y(x).diff(x).subs(x, 0): 0}``. ``solve_ode(..., ics=...)`` calls
it. The constants of a solution are found

* by **linear algebra** when the solution is affine in its constants (the
  solutions of every linear equation): the conditions are linear equations
  in the constants, solved by Gauss-Jordan elimination over the expressions
  in the parameters. A pivot which vanishes for some values of the
  parameters splits the problem, as in the comprehensive solution of
  parametric linear systems [Sit]_: its zeros, found by
  :func:`~sympy_extras.solvers.solveset.solveset` over the complex numbers
  (points ``k = v`` and families ``k = v + p*n`` for the integers ``n``),
  are substituted and the system is solved again there, while the generic
  case divides by the pivot. This is what gives the eigenvalue problems
  of Sturm-Liouville type [Coddington]_ their cases: ``y'' + k**2*y = 0``
  with ``y(0) = y(pi) = 0`` has the only solution ``0`` but where ``k`` is
  a nonzero integer, where ``C1*sin(k*x)`` is a solution for every
  ``C1`` (the factors which are numbers of the coefficient of a free
  constant, ``2*I`` of ``exp(I*k*x) - exp(-I*k*x)``, are dropped). On a family the exponentials and the trigonometric
  functions of the parameter whose period divides the period of the family
  are constants (the family is split into residue classes until they are:
  ``exp(I*pi*k)`` is ``1`` on the even integers, ``-1`` on the odd ones),
  so that the entries of the system there are decided exactly. A case
  where the conditions cannot hold is ``nan``, as the roots which do not
  exist for some values of the parameters in
  :func:`~sympy_extras.solvers.solvers.solve_equation`;
* by the native :func:`~sympy_extras.solvers.solvers.solve_system`
  otherwise, which gives several solutions when there are several (``y =
  x*y' + y'**2`` with ``y(0) = 1`` has ``y = 1 + x`` and ``y = 1 - x``);
  each is checked against the conditions (the branch ``-sqrt(...)`` of a
  solution takes no positive value);
* for an implicit solution ``F(x, y, C) = G``, from the relation and its
  derivatives at the points of the conditions, with the values given
  substituted (the values not given are unknowns of the system too).

A member of a family which satisfies the conditions for some values of
the data only (a branch ``+-sqrt(...)`` through ``y(0) = c``) comes with
the condition on the data, found from its residual ``R(sqrt(A))``: the
root ``W`` of ``R(W) = 0`` with ``W**2 = A`` is the value the branch must
take, and ``sqrt(A) = W`` where ``re(W) > 0``, or ``re(W) = 0`` and
``im(W) >= 0`` (``W >= 0`` for real data); two branches which cover the
data share one ``Piecewise``, and the values of the data at a branch point
(``c = 0`` for ``sqrt(c**2 + x**2)``) or where a member is undefined get
cases of their own, solved again there. A radical whose radicand vanishes
at the point of a condition to an order its index divides is replaced by
its analytic branches there (``+-sqrt(x**2)`` at ``0`` by ``x`` and
``-x``). Where the initial value problem is not analytic at its data
(``y' = 3*y**(2/3)`` at ``y = 0``), the constant solutions and the limits
of the families are added; where it is, a solution exists (Cauchy), and
none found raises ``NotImplementedError`` rather than giving ``[]``.

A condition at a point where the general solution is not defined (a
singular point of the equation: ``x*y' + y = cos(x)`` with ``y(0) = 1``),
and a condition at ``oo`` or ``-oo``, is a condition on the **limit** of
the solution there (at a finite point from the right, or from the left when
all the other points of the conditions are left of it). The parts ``u_i``
of a solution ``u_0 + C1*u_1 + ... + Cm*u_m`` are compared by the limits of
their ratios: a divergent part is reduced by another of the same order of
growth (``u_a - r*u_b`` with ``r`` the limit of ``u_a/u_b``) until the
divergent parts which are left have pairwise different orders of growth;
then a combination of them has a limit only when all their coefficients
vanish (the dominant one would diverge), and the limit of what is left
must be the value given. ``C1/x + C2*x`` with ``y(0) = 0``: ``C1 = 0``.
Parts which are powers ``(x - x0)**e*h`` with a symbolic exponent (at an
exponential ``exp(e*x)*h`` at infinity) split the parameters into the
cases ``e = 0``, decay (``re(e) > 0``) and the rest, where the part has no
limit: ``x*y' = k*y`` with ``y(0) = 0`` is ``C1*x**k`` for ``re(k) > 0``
and ``0`` otherwise.
A part which oscillates without a limit (``sin(x)`` at ``oo``) must have
the coefficient ``0`` when it is the only one; several such parts at
infinity must all have the coefficient ``0`` when they have a common
period and are linearly independent together with ``1`` (a combination
of them is periodic, and has a limit only when it is constant). Otherwise,
or when a limit is not found, the condition is not applied.

The solutions of a **linear** equation make up its general solution, so
that an empty list (or a ``nan`` case) proves that the conditions cannot
hold. A nonlinear equation may have solutions outside its general
solution: when no member of the families satisfies the conditions, the
limits of a family with one constant as the constant grows (``y' = y**2``
has ``y = 1/(-C1 - x)``, whose limit ``0`` solves ``y(0) = 0``), the
constant solutions and the members translated by a period of the equation
in ``y`` (``y' = cos(y)**2`` is the same for ``y + pi``: ``pi + atan(x)``
with ``y(0) = pi``, which the family ``atan(C1 + x)`` does not reach) are
tried; an empty list then means that none of these satisfies the
conditions. When the conditions cannot be applied to a solution (an
implicit solution undefined at their point) and the initial value problem
has one solution only, by the theorem of Picard and Lindelöf [Coddington]_
(the conditions give ``y, ..., y^(n-1)`` at one point, where the equation
solved for ``y^(n)`` is analytic), a solution found among these which
satisfies the conditions is the solution.

Every answer is checked: each condition by substitution (or by its limit),
exactly or at a sample point by
:func:`~sympy_extras._numeric.reliable_complex`, in every case of the
parameters at a value inside it; the equation was checked for the general
solution by :func:`~sympy_extras.solvers.ode.solve_ode`, and it is checked
for a limit of a family and a constant solution. A failed check raises
``NotImplementedError`` rather than giving a wrong answer, and so does a
condition which cannot be applied (as SymPy's ``dsolve`` does).

The module works on the objects of the core and imports no SymPy.

References
==========

.. [Sit] W. Y. Sit, An algorithm for solving parametric linear systems,
   J. Symbolic Comput. 13 (1992), 353-394.
.. [Coddington] E. A. Coddington, N. Levinson, Theory of Ordinary
   Differential Equations, McGraw-Hill 1955, chapters 7 and 11.
.. [Polyanin] A. D. Polyanin, V. F. Zaitsev, Handbook of Exact Solutions
   for Ordinary Differential Equations, 2nd edition, Chapman & Hall/CRC
   2003, section 0.2 (boundary value problems).

Examples
========

>>> from sympy_extras.core import Function, Symbol, pi, symbols
>>> from sympy_extras.functions import cos
>>> from sympy_extras.solvers.ode import solve_ode
>>> x = Symbol('x')
>>> y = Function('y')
>>> solve_ode(y(x).diff(x, 2) + y(x), y(x), ics={y(0): 0, y(x).diff(x).subs(x, 0): 1})
[Eq(y(x), sin(x))]
>>> solve_ode(x*y(x).diff(x) + y(x) - cos(x), y(x), ics={y(0): 1})
[Eq(y(x), sin(x)/x)]
>>> solve_ode(y(x).diff(x, 2) + y(x), y(x), ics={y(0): 0, y(pi): 1})
[]
>>> k = Symbol('k')
>>> solve_ode(y(x).diff(x, 2) + k**2*y(x), y(x), ics={y(0): 0, y(pi): 0})
[Eq(y(x), Piecewise((0, Eq(k, 0)), (C1*sin(k*x), Contains(k, Integers)), (0, True)))]
"""
from __future__ import annotations

import random
from fractions import Fraction
from math import lcm
from typing import Final, Mapping, Optional, Sequence

from sympy_extras._numeric import proved_zero, reliable_complex
from sympy_extras._special_values import replaced_at_point, undefined_at
from sympy_extras._timeout import attempt
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, Derivative, Subs, count_ops, diff
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, Or, and_, false, true
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq, Equality, Unequality, eq
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh, Tanh
from sympy_extras.functions.elementary.trigonometric import Cos, Sin, Tan, cos, sin
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import Complexes, ImageSet, IntegersClass
from sympy_extras.sets.sets import EmptySet, FiniteSet, Set, Union

from ._names import is_constant_name
from ._special_values import as_zero, ode_order, proved_identically_zero
from .lie import Equation

__all__ = ['Condition', 'initial_conditions', 'apply_conditions', 'system_conditions',
           'apply_system_conditions']

#: the conditions as SymPy's ``dsolve`` takes them: ``{y(0): 1,
#: y(x).diff(x).subs(x, 0): 0}``
ConditionsLike = Mapping[Basic, ExprLike]
#: the values of the constants which are solved for (the others are free)
Assignment = dict[Symbol, Expr]
#: a case of a parametric linear system: the values of its constants
#: (``None``: no solution) and the condition on the parameters
LinearCase = tuple[Optional[Assignment], Boolean]

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)
#: what the polynomial and solving routines raise on what they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError, ArithmeticError,
             RecursionError)
#: the seconds of a proof that an entry vanishes
_ZERO_SECONDS = 2.0
#: the seconds of the simplification of a part of a solution
_SIMPLIFY_SECONDS = 2.0
#: the most steps of the reduction of the divergent parts of a solution
_MOST_REDUCTIONS = 24
#: the deepest nesting of the cases of a parametric system
_DEEPEST = 6
#: the digits of the numerical checks, and their tolerance
_DIGITS = 30
_TOLERANCE = 1e-20


class Condition:
    """The condition ``y^(order)(point) = value`` on the solution of an
    ordinary differential equation (``point`` may be ``oo`` or ``-oo``: a
    condition on the limit there). Where the solution is not defined at
    ``point``, the condition is on its limit from the side ``side``
    (``'+'``, from the right, or ``'-'``).

    >>> from sympy_extras.solvers.ivp import Condition
    >>> Condition(0, 1, 2)
    Condition(point=0, order=1, value=2)
    """

    __slots__ = ('point', 'order', 'value', 'side')

    def __init__(self, point: ExprLike, order: int, value: ExprLike, side: str = '+') -> None:
        if side not in ('+', '-'):
            raise ValueError("the side of a condition is '+' or '-', not %r" % (side,))
        self.point: Final[Expr] = to_expr(point)
        self.order: Final[int] = order
        self.value: Final[Expr] = to_expr(value)
        self.side: Final[str] = side

    def __repr__(self) -> str:
        if self.side == '-':
            return "Condition(point=%s, order=%d, value=%s, side='-')" % (self.point, self.order, self.value)
        return 'Condition(point=%s, order=%d, value=%s)' % (self.point, self.order, self.value)

    def replaced(self, rule: dict[Basic, Basic]) -> Condition:
        """The condition with the symbols of ``rule`` replaced."""
        return Condition(_expr(self.point._xreplace_evaluated(rule)), self.order,
                         _expr(self.value._xreplace_evaluated(rule)), self.side)

    def on_side(self, side: str) -> Condition:
        """The same condition on the limit from ``side``."""
        return Condition(self.point, self.order, self.value, side)


def _with_sides(conditions: Sequence[Condition]) -> list[Condition]:
    """The conditions at finite real points which all the other points of
    the conditions are left of, on the limit from the left (the solution
    is sought on the interval of the points); the others unchanged."""
    real: list[Optional[float]] = []
    for c in conditions:
        v = reliable_complex(c.point, _DIGITS) if c.point.is_number and not c.point.has(oo, -oo, zoo) else None
        real.append(v.real if v is not None and abs(v.imag) < _TOLERANCE else None)
    found: list[Condition] = []
    for i, c in enumerate(conditions):
        here = real[i]
        others = [real[j] for j in range(len(conditions)) if conditions[j].point != c.point]
        if here is not None and others and all(o is not None and o < here for o in others):
            found.append(c.on_side('-'))
        else:
            found.append(c)
    return found


def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def _variable(y: AppliedUndef) -> Symbol:
    if len(y.args) != 1 or not isinstance(y.args[0], Symbol):
        raise ValueError("the unknown function must be a function of one variable, got %s" % (y,))
    return y.args[0]


def initial_conditions(ics: ConditionsLike, y: AppliedUndef) -> list[Condition]:
    """The conditions of ``ics``, written as SymPy's ``dsolve`` takes them:
    ``y(x0)`` for the value at ``x0``, ``y(x).diff(x, n).subs(x, x0)`` (a
    ``Subs`` of a derivative; at a symbol ``k`` the substitution gives
    ``Derivative(y(k), (k, n))``, taken too) for the ``n``-th derivative
    there. The points and the values must be free of the variable;
    ``ValueError`` otherwise.

    >>> from sympy_extras.core import Function, Symbol, oo
    >>> from sympy_extras.solvers.ivp import initial_conditions
    >>> x, k = Symbol('x'), Symbol('k')
    >>> y = Function('y')
    >>> initial_conditions({y(0): 1, y(x).diff(x, 2).subs(x, 0): 3, y(oo): 0}, y(x))
    [Condition(point=0, order=0, value=1), Condition(point=0, order=2, value=3), Condition(point=oo, order=0, value=0)]
    >>> initial_conditions({y(x).diff(x).subs(x, k): 1}, y(x))
    [Condition(point=k, order=1, value=1)]
    """
    x = _variable(y)
    found: list[Condition] = []
    for key, given in ics.items():
        value = to_expr(given)
        if isinstance(key, AppliedUndef) and key.func == y.func and len(key.args) == 1:
            point, order = _expr(key.args[0]), 0
        elif isinstance(key, Subs) and len(key.variables) == 1 and isinstance(key.expr, Derivative):
            derivative = key.expr
            v = key.variables[0]
            counts = derivative.variable_count
            if not (isinstance(derivative.expr, AppliedUndef) and derivative.expr.func == y.func
                    and derivative.expr.args == (v,) and len(counts) == 1 and counts[0][0] == v):
                raise ValueError("%s is not a derivative of %s at a point" % (key, y))
            point, order = key.point[0], int(counts[0][1])
        elif isinstance(key, Derivative) and isinstance(key.expr, AppliedUndef) and key.expr.func == y.func \
                and len(key.expr.args) == 1 and isinstance(key.expr.args[0], Symbol) and key.expr.args[0] != x \
                and len(key.variable_count) == 1 and key.variable_count[0][0] == key.expr.args[0]:
            # (y(x).diff(x).subs(x, k) at a symbol k is Derivative(y(k), k), as in SymPy: the bug, a ValueError
            # for the condition y'(k) = 1)
            point, order = key.expr.args[0], int(key.variable_count[0][1])
        else:
            raise ValueError("%s is not a condition on %s: give y(x0) or y(x).diff(x, n).subs(x, x0)" % (key, y))
        if point.has(x) or value.has(x) or _has_function(value, y):
            raise ValueError("the condition %s = %s depends on the variable %s" % (key, value, x))
        found.append(Condition(point, order, value))
    return found


# ---------------------------------------------------------------------------
# small helpers

def _normal(e: Expr) -> Expr:
    """``e`` in lowest terms (``e`` when ``cancel`` cannot take it)."""
    try:
        return cancel(e)
    except _FAILURES:
        return e


def _is_zero(e: Expr) -> bool:
    """Whether ``e`` is proved to vanish identically."""
    if e == 0:
        return True
    if e.has(nan, zoo, oo, -oo):
        return False
    return proved_identically_zero(e, _ZERO_SECONDS)


def _has_function(e: Basic, y: AppliedUndef) -> bool:
    """Whether ``e`` has the unknown function, at any argument."""
    return any(isinstance(a, AppliedUndef) and a.func == y.func for a in e.atoms(AppliedUndef))


def _size(e: Expr) -> int:
    n = count_ops(e)
    return int(n) if isinstance(n, Integer) else 1 << 30


def _infinite(e: Expr) -> bool:
    return e.has(oo, -oo, zoo) or isinstance(e, AccumBounds) and e.has(oo, -oo)


def _undefined(e: Expr) -> bool:
    return e.has(nan, zoo, oo, -oo) or e.has(Limit, AccumBounds, Subs, Derivative)


def _hidden_singularity(e: Expr) -> bool:
    """Whether ``e`` has a logarithm, or a negative power, of a number which
    is zero but not written ``0`` (``log(GoldenRatio - 1/2 - sqrt(5)/2)``)."""
    for node in preorder_traversal(e):
        base: Optional[Expr] = None
        if isinstance(node, Log):
            base = _expr(node.args[0])
        elif isinstance(node, Pow) and node.exp.is_negative is True:
            base = node.base
        if base is not None and not base.free_symbols and base.is_number and proved_zero(base):
            return True
    return False


def _constants(solution: Basic, given: set[Symbol]) -> list[Symbol]:
    """The constants ``C1, C2, ...`` of a solution (not the symbols of the
    equation and of the conditions), in the order of their indices."""
    found = [s for s in solution.free_symbols if isinstance(s, Symbol) and not isinstance(s, Dummy)
             and is_constant_name(s.name) and s not in given]
    return sorted(found, key=lambda s: int(s.name[1:]))


def _derivative(e: Expr, x: Symbol, n: int) -> Expr:
    return diff(e, x, n) if n else e


def _at(e: Expr, x: Symbol, point: Expr) -> Optional[Expr]:
    """``e`` at ``x = point`` when it is defined there (``None`` at a point
    at infinity or where it is undefined)."""
    if point.has(oo, -oo, zoo):
        return None
    if undefined_at(e, {x: point}):
        return None
    value = _integrals_at(replaced_at_point(e, {x: point}))
    # (0**k is 0, 1 or undefined, by the sign of re(k): no value)
    if any(isinstance(n, Pow) and n.base == 0 and not n.exp.is_number for n in preorder_traversal(value)):
        return None
    return None if _undefined(value) else value


def _integrals_at(e: Expr) -> Expr:
    """``e`` with its definite integrals over a point ``0`` (the others
    stay: their numerical values are quadratures)."""
    from sympy_extras.integrals.integral import Integral
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if isinstance(node, Integral) and node.bounds is not None and _is_zero(node.bounds[1] - node.bounds[0]):
            rule[node] = _ZERO
    return _expr(e._xreplace_evaluated(rule)) if rule else e


def _limit(e: Expr, x: Symbol, point: Expr, side: str = '+') -> Optional[Expr]:
    """The limit of ``e`` at ``point`` (from ``side`` at a finite point),
    ``None`` when it is not found."""
    direction = '+' if point.has(oo, -oo) else side
    found = attempt(lambda: limit(e, x, point, direction), None, native=True)
    if not isinstance(found, Expr) or found.has(Limit, nan):
        return None
    return found


def _linear_equation(ode: Expr, y: AppliedUndef) -> bool:
    """Whether the equation is linear (affine) in the function and its
    derivatives."""
    x = _variable(y)
    order = ode_order(ode, y)
    names = [Dummy('Y%d' % j) for j in range(order + 1)]
    rule: dict[Basic, Basic] = {}
    for j in range(order, 0, -1):
        rule[y.diff(x, j)] = names[j]
    replaced = _expr(ode._xreplace_evaluated(rule))
    replaced = _expr(replaced._xreplace_evaluated({y: names[0]}))
    if _has_function(replaced, y):
        return False
    for v in names:
        coefficient = diff(replaced, v)
        if any(coefficient.has(w) for w in names):
            return False
    return True


# ---------------------------------------------------------------------------
# the values of the parameters of a case

class _Restriction:
    """The values of a parameter in a case: the point ``parameter =
    value``, or, with a ``period``, the family ``parameter = value +
    period*n`` of the integers ``n``; ``guard`` is a condition on the
    other parameters under which the values are the zeros found."""

    __slots__ = ('parameter', 'value', 'period', 'guard')

    def __init__(self, parameter: Symbol, value: Expr, period: Optional[Expr] = None, guard: Boolean = true) -> None:
        self.parameter: Final[Symbol] = parameter
        self.value: Final[Expr] = value
        self.period: Final[Optional[Expr]] = period
        self.guard: Final[Boolean] = guard

    def __repr__(self) -> str:
        return 'Restriction(%s)' % (self.condition,)

    @property
    def condition(self) -> Boolean:
        from sympy_extras.assumptions.facts import element
        from sympy_extras.sets.fancysets import Integers
        if self.period is None:
            return and_(self.guard, eq(self.parameter, self.value))
        member = _normal((self.parameter - self.value)/self.period)
        if member.could_extract_minus_sign():
            # (-n runs over the integers as n does)
            member = _normal(-member)
        return and_(self.guard, element(member, Integers))

    def same(self, other: _Restriction) -> bool:
        if self.parameter != other.parameter or (self.period is None) != (other.period is None):
            return False
        if self.period is None or other.period is None:
            return _is_zero(self.value - other.value)
        if not _is_zero(self.period - other.period):
            return False
        shift = _normal((self.value - other.value)/self.period)
        return isinstance(shift, Integer)

    def holds_at(self, point: _Restriction) -> Optional[bool]:
        """Whether the point ``point`` is one of these values."""
        if point.parameter != self.parameter or point.period is not None:
            return False
        if self.period is None:
            return _is_zero(self.value - point.value)
        n = _normal((point.value - self.value)/self.period)
        if isinstance(n, Rational):
            return isinstance(n, Integer)
        return None

    def _periodic_parts(self, e: Expr) -> list[tuple[Expr, Expr, Optional[Rational]]]:
        """The exponentials, sines and cosines of the parameter in ``e``
        whose argument is affine in it, each with its argument and the
        number of periods of the node in a period of the family (``None``
        when it is not rational)."""
        if self.period is None:
            return []
        k = self.parameter
        found: list[tuple[Expr, Expr, Optional[Rational]]] = []
        for node in preorder_traversal(e):
            if not isinstance(node, Expr) or not node.has(k):
                continue
            if isinstance(node, Exp):
                argument, turn = node.args[0], 2*pi*I
            elif isinstance(node, (Sin, Cos)):
                argument, turn = node.args[0], 2*pi
            elif isinstance(node, Pow) and node.base == -1:
                argument, turn = I*pi*node.exp, 2*pi*I
            else:
                continue
            if not isinstance(argument, Expr):
                continue
            slope = diff(argument, k)
            if slope.has(k) or slope == 0:
                continue
            ratio = _normal(slope*self.period/turn)
            found.append((node, argument, ratio if isinstance(ratio, Rational) else None))
        return found

    def split_factor(self, entries: Sequence[Expr]) -> int:
        """The number of residue classes into which the family is split
        so that each of its periodic parts is constant on each class."""
        factor = 1
        for e in entries:
            for _, _, ratio in self._periodic_parts(e):
                if ratio is not None:
                    factor = lcm(factor, int(ratio.q))
        return factor

    def classes(self, factor: int) -> list[_Restriction]:
        """The family split into ``factor`` residue classes."""
        if self.period is None or factor == 1:
            return [self]
        return [_Restriction(self.parameter, _normal(self.value + j*self.period), _normal(factor*self.period),
                             self.guard) for j in range(factor)]

    def apply(self, e: Expr) -> Expr:
        """``e`` at the point, or on the family with its periodic parts
        whose period divides that of the family replaced by their
        constant values."""
        if self.period is None:
            return replaced_at_point(e, {self.parameter: self.value})
        rule: dict[Basic, Basic] = {}
        for node, argument, ratio in self._periodic_parts(e):
            if ratio is None or not isinstance(ratio, Integer):
                continue
            at = _expr(argument._xreplace_evaluated({self.parameter: self.value}))
            if isinstance(node, Exp):
                rule[node] = exp(at)
            elif isinstance(node, Sin):
                rule[node] = sin(at)
            elif isinstance(node, Cos):
                rule[node] = cos(at)
            else:
                rule[node] = exp(at)
        if not rule:
            return e
        return _expr(e._xreplace_evaluated(rule))


def _merged(families: list[_Restriction]) -> list[_Restriction]:
    """Families of one period whose offsets are all the residues modulo a
    fraction of it joined into one: ``2*n`` and ``2*n + 1`` are the
    integers."""
    out: list[_Restriction] = []
    groups: list[list[_Restriction]] = []
    for f in families:
        for group in groups:
            g = group[0]
            if g.parameter == f.parameter and g.period is not None and f.period is not None \
                    and _is_zero(g.period - f.period) and g.guard == f.guard:
                group.append(f)
                break
        else:
            groups.append([f])
    for group in groups:
        first = group[0]
        period = first.period
        if period is None or len(group) == 1:
            out.extend(group)
            continue
        shifts: set[Fraction] = set()
        r = len(group)
        for f in group:
            s = _normal((f.value - first.value)/period)
            if not isinstance(s, Rational):
                shifts = set()
                break
            shifts.add(Fraction(int(s.p) % int(s.q), int(s.q)))
        if shifts == {Fraction(j, r) for j in range(r)}:
            out.append(_Restriction(first.parameter, first.value, _normal(period/r), first.guard))
        else:
            out.extend(group)
    return [_normalized(f) for f in out]


def _normalized(f: _Restriction) -> _Restriction:
    """A family with its period of positive sign (``-n`` runs over the
    integers as ``n`` does) and its offset reduced modulo it."""
    if f.period is None:
        return f
    if f.period.could_extract_minus_sign():
        f = _Restriction(f.parameter, f.value, _normal(-f.period), f.guard)
    period = f.period
    if period is None:
        return f
    s = _normal(f.value/period)
    if isinstance(s, Rational):
        reduced = s - (s.p // s.q)
        return _Restriction(f.parameter, _normal(reduced*period), period, f.guard)
    return f


def _restrictions_of(found: Set, k: Symbol) -> Optional[list[_Restriction]]:
    """The points and the families of the solution set of an equation in
    ``k``; ``None`` for a set of another form."""
    if found is EmptySet or isinstance(found, type(EmptySet)):
        return []
    if isinstance(found, FiniteSet):
        return [_Restriction(k, v) for v in found.elements]
    if isinstance(found, Union):
        out: list[_Restriction] = []
        for part in found.args:
            if not isinstance(part, Set):
                return None
            sub = _restrictions_of(part, k)
            if sub is None:
                return None
            out.extend(sub)
        points = [r for r in out if r.period is None]
        return points + _merged([r for r in out if r.period is not None])
    if isinstance(found, IntegersClass):
        return [_Restriction(k, _ZERO, _ONE)]
    if isinstance(found, ImageSet):
        if len(found.variables) != 1 or len(found.base_sets) != 1 \
                or not isinstance(found.base_sets[0], IntegersClass) or not isinstance(found.image, Expr):
            return None
        n = found.variables[0]
        image = found.image
        period = diff(image, n)
        if period.has(n) or period == 0:
            return None
        return [_normalized(_Restriction(k, _normal(_expr(image._xreplace_evaluated({n: _ZERO}))), _normal(period)))]
    if isinstance(found, ConditionSet):
        condition = found.condition
        base = found.base_set
        if isinstance(condition, Equality) and isinstance(base, type(Complexes)):
            # every value of k where another parameter takes a value
            lhs, rhs = condition.lhs, condition.rhs
            if isinstance(lhs, Symbol) and lhs != k and not rhs.has(k):
                return [_Restriction(lhs, rhs)]
            return None
        if not isinstance(base, Set):
            return None
        inner = _restrictions_of(base, k)
        if inner is None:
            return None
        return [_Restriction(r.parameter, r.value, r.period, and_(r.guard, condition)) for r in inner]
    return None


def _factors(e: Expr, seconds: Optional[float]) -> list[Expr]:
    """The factors of the numerator of ``e`` (by the native ``factor``,
    the exponentials as generators), each once."""
    from sympy_extras.polys.polytools import factor
    from sympy_extras.simplify.radsimp import fraction
    numerator, _ = fraction(_normal(e))
    factored = attempt(lambda: factor(numerator), seconds, native=True)
    whole = factored if isinstance(factored, Expr) else numerator
    out: list[Expr] = []
    for f in (whole.args if isinstance(whole, Mul) else (whole,)):
        if not isinstance(f, Expr):
            continue
        if isinstance(f, Pow) and isinstance(f.exp, Integer) and f.exp > 0:
            f = f.base
        if f not in out:
            out.append(f)
    return out


def _zeros(e: Expr, parameters: Sequence[Symbol], seconds: Optional[float]) -> Optional[list[_Restriction]]:
    """The values of the parameters at which ``e`` vanishes, as points and
    families of one parameter (the first one solved for, factor by
    factor); ``None`` when they are not found."""
    from sympy_extras.solvers.solveset import solveset
    from sympy_extras.core.assumptions import check_assumptions
    factors = _factors(e, seconds)
    for k in parameters:
        if not e.has(k):
            continue
        restrictions: Optional[list[_Restriction]] = []
        for f in factors:
            if not f.has(k) or restrictions is None:
                if any(f.has(q) for q in parameters if q != k):
                    # (a factor in the other parameters only: its zeros are those of another parameter)
                    restrictions = None
                continue
            found = attempt(lambda: solveset(Eq(f, 0), k, Complexes), seconds, native=True)
            if not isinstance(found, Set):
                restrictions = None
                continue
            these = _restrictions_of(found, k)
            if these is None:
                restrictions = None
                continue
            restrictions.extend(these)
        if restrictions is None:
            continue
        points: list[_Restriction] = []
        for r in restrictions:
            if r.period is not None or check_assumptions(r.value, r.parameter) is False:
                continue
            if any(r.same(q) for q in points):
                continue
            points.append(r)
        families = _merged([r for r in restrictions if r.period is not None])
        return points + families
    return None


# ---------------------------------------------------------------------------
# parametric linear systems

Matrix = list[list[Expr]]


class _Eliminator:
    """Gauss-Jordan elimination of ``A c = b`` (the rows ``[A | b]``) with
    the cases of the parameters at which a pivot vanishes."""

    def __init__(self, unknowns: Sequence[Symbol], parameters: Sequence[Symbol], cases: bool,
                 seconds: Optional[float]) -> None:
        self.unknowns: Final[list[Symbol]] = list(unknowns)
        self.parameters: Final[list[Symbol]] = list(parameters)
        self.cases: Final[bool] = cases
        self.seconds: Final[Optional[float]] = seconds

    def solve(self, rows: Matrix) -> list[LinearCase]:
        return self._from(_copy(rows), 0, 0, [], [], 0)

    def _parametric(self, e: Expr) -> bool:
        return any(e.has(p) for p in self.parameters)

    def _split(self, e: Expr, rows: Matrix, row: int, col: int, pivots: list[int],
               context: list[_Restriction], depth: int) -> Optional[list[LinearCase]]:
        """The cases at the zeros of ``e`` (a pivot, or the right-hand side
        of an equation ``0 = e``): the system solved again there; ``None``
        when the zeros are not found."""
        if not self.cases or depth >= _DEEPEST or not self._parametric(e):
            return None
        zeros = _zeros(e, self.parameters, self.seconds)
        if zeros is None:
            return None
        out: list[LinearCase] = []
        for r in zeros:
            families = [c for c in context if c.parameter == r.parameter and c.period is not None]
            if r.period is None and any(c.holds_at(r) is False for c in families):
                # a point outside the family of the case
                continue
            if r.period is not None and families:
                # (the family of the case itself, or another one inside it: not split further)
                continue
            out.extend(self._restricted(r, rows, row, col, pivots, context, depth))
        return out

    def _restricted(self, r: _Restriction, rows: Matrix, row: int, col: int, pivots: list[int],
                    context: list[_Restriction], depth: int) -> list[LinearCase]:
        """The cases of the system with the values of ``r`` substituted."""
        entries = [e for line in rows for e in line]
        factor = r.split_factor(entries) if r.period is not None else 1
        if factor > 1:
            per_class: list[list[LinearCase]] = []
            classes = r.classes(factor)
            for c in classes:
                per_class.append(self._restricted(c, rows, row, col, pivots, context, depth))
            if all(_same_cases(found, per_class[0]) for found in per_class[1:]):
                # the same answer on every class: the family
                return [(v, and_(r.condition, _without(cond, [c.condition for c in classes])))
                        for v, cond in per_class[0]]
            return [case for found in per_class for case in found]
        substituted: Matrix = []
        for line in rows:
            new_line: list[Expr] = []
            for e in line:
                value = r.apply(e)
                if r.period is None and _undefined(value) and not _undefined(e):
                    # the system is not defined there: no case
                    return []
                new_line.append(value)
            substituted.append(new_line)
        inner = self._from(substituted, row, col, list(pivots), context + [r], depth + 1)
        return [(v, and_(r.condition, cond)) for v, cond in inner]

    def _from(self, rows: Matrix, row: int, col: int, pivots: list[int], context: list[_Restriction],
              depth: int) -> list[LinearCase]:
        m = len(self.unknowns)
        while col < m:
            best: Optional[tuple[tuple[int, int], int, Expr]] = None
            for i in range(row, len(rows)):
                entry = _normal(rows[i][col])
                rows[i][col] = entry
                if _is_zero(entry):
                    rows[i][col] = _ZERO
                    continue
                score = (1 if self._parametric(entry) else 0, _size(entry))
                if best is None or score < best[0]:
                    best = (score, i, entry)
            if best is None:
                col += 1
                continue
            _, i, p = best
            rows[row], rows[i] = rows[i], rows[row]
            special = self._split(p, rows, row, col, pivots, context, depth) if self._parametric(p) else None
            rest = _copy(rows)
            _pivot_step(rest, row, col, p)
            generic = self._from(rest, row + 1, col + 1, pivots + [col], context, depth)
            if special:
                return special + generic
            return generic
        # the equations 0 = b left
        for i in range(row, len(rows)):
            b = _normal(rows[i][m])
            if _is_zero(b):
                continue
            special = self._split(b, rows, row, m, pivots, context, depth)
            return (special or []) + [(None, true)]
        assignment: Assignment = {}
        free = [j for j in range(m) if j not in pivots]
        for r_index, c in enumerate(pivots):
            value = rows[r_index][m]
            for j in free:
                value = value - rows[r_index][j]*self.unknowns[j]
            assignment[self.unknowns[c]] = _normal(value)
        return [(assignment, true)]


def _copy(rows: Matrix) -> Matrix:
    return [list(line) for line in rows]


def _pivot_step(rows: Matrix, row: int, col: int, p: Expr) -> None:
    """The row ``row`` divided by its pivot ``p`` in the column ``col``,
    and the column cleared in the other rows."""
    width = len(rows[row])
    rows[row] = [_normal(e/p) for e in rows[row]]
    rows[row][col] = _ONE
    for i in range(len(rows)):
        if i == row:
            continue
        factor = rows[i][col]
        if factor == 0:
            continue
        rows[i] = [_normal(rows[i][j] - factor*rows[row][j]) for j in range(width)]
        rows[i][col] = _ZERO


def _same_cases(a: list[LinearCase], b: list[LinearCase]) -> bool:
    if len(a) != len(b):
        return False
    for (va, _), (vb, _) in zip(a, b):
        if (va is None) != (vb is None):
            return False
        if va is not None and vb is not None:
            if set(va) != set(vb) or any(not _is_zero(va[s] - vb[s]) for s in va):
                return False
    return True


def _without(condition: Boolean, parts: Sequence[Boolean]) -> Boolean:
    """``condition`` with the conjuncts ``parts`` dropped."""
    from sympy_extras.core.logic import And
    if isinstance(condition, And):
        kept = [a for a in condition.args if isinstance(a, Boolean) and a not in parts]
        return and_(*kept)
    if condition in parts:
        return true
    return condition


# ---------------------------------------------------------------------------
# the conditions as equations in the constants

#: an equation of the constants ``sum a_i C_i = b``, as ``[a_1, ..., a_m, b]``
Row = list[Expr]


def _affine_parts(u: Expr, constants: Sequence[Symbol]) -> Optional[list[Expr]]:
    """``[u_0, u_1, ..., u_m]`` with ``u = u_0 + C1*u_1 + ... + Cm*u_m``;
    ``None`` when ``u`` is not affine in the constants."""
    parts: list[Expr] = []
    for c in constants:
        coefficient = diff(u, c)
        if any(coefficient.has(d) for d in constants):
            return None
        parts.append(coefficient)
    rule: dict[Basic, Basic] = {c: _ZERO for c in constants}
    base = _expr(u._xreplace_evaluated(rule))
    return [base] + parts


def _condition_rows(parts: Sequence[Expr], condition: Condition, x: Symbol) -> Optional[list[Row]]:
    """The equations in the constants of one condition, for the solution
    ``parts[0] + C1*parts[1] + ...``: the values at the point, or the
    conditions of the limit there (:func:`_limit_rows`)."""
    derivatives = [_derivative(p, x, condition.order) for p in parts]
    values: list[Expr] = []
    for g in derivatives:
        v = _at(g, x, condition.point)
        if v is None:
            return _limit_rows(derivatives, condition, x)
        values.append(v)
    return [values[1:] + [condition.value - values[0]]]


def _classify(value: Optional[Expr]) -> str:
    if value is None:
        return 'unknown'
    if isinstance(value, AccumBounds):
        return 'unbounded' if value.has(oo, -oo) else 'oscillating'
    if value.has(oo, -oo, zoo):
        return 'infinite'
    if value.has(nan, Limit, AccumBounds):
        return 'unknown'
    return 'finite'


def _limit_rows(functions: Sequence[Expr], condition: Condition, x: Symbol) -> Optional[list[Row]]:
    """The equations in the constants under which ``functions[0] + C1*
    functions[1] + ...`` tends to ``condition.value`` at the point: the
    divergent parts reduced by one another until they have pairwise
    different orders of growth, their coefficients zero, and the limit of
    the rest the value. ``None`` when a limit is not found."""
    m = len(functions) - 1
    point = condition.point
    # each part, its coefficient in the solution as a row [a_1, ..., a_m, a_0] of a_0 + sum a_i C_i
    work: list[Expr] = list(functions)
    coefficients: list[Row] = []
    for j in range(m + 1):
        row = [_ZERO]*(m + 1)
        if j == 0:
            row[m] = _ONE
        else:
            row[j - 1] = _ONE
        coefficients.append(row)
    side = condition.side
    limits: list[Optional[Expr]] = [_limit(w, x, point, side) for w in work]
    kinds = [_classify(v) for v in limits]
    steps = 0
    while True:
        if any(kind in ('unknown', 'unbounded') for kind in kinds):
            return None
        divergent = [j for j in range(m + 1) if kinds[j] == 'infinite']
        reduced = False
        for a in divergent:
            for b in divergent:
                if a == b:
                    continue
                ratio = _limit(_normal(work[a]/work[b]), x, point, side)
                kind = _classify(ratio)
                if kind == 'unknown' or kind == 'oscillating' or kind == 'unbounded' or ratio is None:
                    return None
                if kind == 'infinite' or ratio == 0:
                    continue
                # the same order of growth: u_a - r*u_b, and the coefficient of u_b takes r times that of u_a
                work[a] = _normal(work[a] - ratio*work[b])
                coefficients[b] = [_normal(cb + ratio*ca) for cb, ca in zip(coefficients[b], coefficients[a])]
                limits[a] = _limit(work[a], x, point, side)
                kinds[a] = _classify(limits[a])
                reduced = True
                break
            if reduced:
                break
        if not reduced:
            break
        steps += 1
        if steps > _MOST_REDUCTIONS:
            return None
    oscillating = [j for j in range(m + 1) if kinds[j] == 'oscillating']
    if len(oscillating) > 1 and not _periodic_and_independent([work[j] for j in oscillating], x, point):
        return None
    rows: list[Row] = []
    for j in range(m + 1):
        if kinds[j] in ('infinite', 'oscillating'):
            c = coefficients[j]
            rows.append(c[:m] + [-c[m]])
    total: Row = [_ZERO]*(m + 1)
    for j in range(m + 1):
        v = limits[j]
        if kinds[j] != 'finite' or v is None:
            continue
        total = [_normal(t + v*c) for t, c in zip(total, coefficients[j])]
    rows.append(total[:m] + [_normal(condition.value - total[m])])
    return rows


def _periodic_and_independent(functions: Sequence[Expr], x: Symbol, point: Expr) -> bool:
    """Whether ``functions`` have a common period and are linearly
    independent together with ``1`` (at a point at infinity): then a
    combination of them is periodic, and has a limit only when it is
    constant, which only the combination ``0`` is."""
    from sympy_extras.calculus.util import periodicity
    from ._special_values import determinant
    if not point.has(oo, -oo):
        return False
    rng = random.Random(7)
    weighted: Expr = _ZERO
    for w in functions:
        weighted = weighted + Rational(rng.randint(2, 50), rng.randint(51, 97))*w
    period = attempt(lambda: periodicity(weighted, x, check=True), _ZERO_SECONDS, native=True)
    if not isinstance(period, Expr) or period == 0 or period.free_symbols:
        return False
    if not all(_is_zero(_expr(w._xreplace_evaluated({x: x + period})) - w) for w in functions):
        return False
    samples = [Rational(rng.randint(1, 400), 97) for _ in range(len(functions) + 1)]
    rows = [[_ONE] + [_expr(w._xreplace_evaluated({x: t})) for w in functions] for t in samples]
    value = attempt(lambda: reliable_complex(determinant(rows), _DIGITS), _ZERO_SECONDS, native=True)
    return isinstance(value, complex) and abs(value) > 1e-10


# ---------------------------------------------------------------------------
# the solutions

def _parameter_branches(u: Expr, x: Symbol, constants: Sequence[Symbol]) -> list[tuple[Expr, Boolean]]:
    """The cases of the parameters of a solution (a ``Piecewise`` whose
    conditions are free of the variable and of the constants), or the
    solution alone."""
    if isinstance(u, Piecewise) and all(not p.cond.has(x) and not any(p.cond.has(k) for k in constants)
                                        for p in u.args):
        return [(p.expr, p.cond) for p in u.args]
    return [(u, true)]


def _sample(symbols: Sequence[Symbol], seed: int) -> dict[Symbol, Expr]:
    """Values of the symbols for a numerical check: rationals in the
    ranges of their assumptions."""
    rng = random.Random(seed)
    values: dict[Symbol, Expr] = {}
    for s in symbols:
        v: Expr = Rational(rng.randint(5, 40), rng.randint(3, 11))
        if s.is_integer is True:
            v = Integer(rng.randint(2, 6))
        if s.is_negative is True:
            v = -v
        values[s] = v
    return values


def _condition_residual(u: Expr, condition: Condition, x: Symbol) -> Optional[Expr]:
    """``u^(n)`` at the point of the condition (its limit there) less the
    value; ``None`` when it is not found."""
    g = _derivative(u, x, condition.order)
    at = _at(g, x, condition.point)
    if at is None:
        at = _limit(g, x, condition.point, condition.side)
        if at is None or _classify(at) != 'finite':
            return None
    return at - condition.value


def _holds(u: Expr, condition: Condition, x: Symbol, values: Mapping[Symbol, Expr]) -> Optional[bool]:
    """Whether the solution ``u`` satisfies the condition at the values of
    the parameters and constants ``values``: exactly, or at
    :data:`_DIGITS` digits. ``None`` when it is not decided."""
    rule: dict[Basic, Basic] = {k: v for k, v in values.items()}
    ux = _expr(u._xreplace_evaluated(rule))
    c = condition.replaced(rule)
    if _undefined(ux):
        return None
    residual = _condition_residual(ux, c, x)
    if residual is None:
        return None
    if _is_zero(residual):
        return True
    if residual.free_symbols:
        return None
    z = attempt(lambda: reliable_complex(residual, _DIGITS), 10.0, native=True)
    if not isinstance(z, complex):
        return None
    return abs(z) < _TOLERANCE


def _point_of_case(condition: Boolean, parameters: Sequence[Symbol]) -> Optional[dict[Symbol, Expr]]:
    """Values of the parameters inside a case: the points of its
    equations, a member of a family; random values for the others
    (``None`` when the condition is not of these forms)."""
    from sympy_extras.core.logic import And
    from sympy_extras.sets.sets import Contains
    values: dict[Symbol, Expr] = {}
    parts = condition.args if isinstance(condition, And) else (condition,)
    for part in parts:
        if isinstance(part, BooleanTrue):
            continue
        if isinstance(part, Equality) and isinstance(part.lhs, Symbol):
            values[part.lhs] = part.rhs
            continue
        if isinstance(part, Or):
            first = part.args[0]
            if isinstance(first, Equality) and isinstance(first.lhs, Symbol):
                values[first.lhs] = first.rhs
                continue
            return None
        if isinstance(part, Contains):
            member = part.args[0]
            if not isinstance(member, Expr):
                return None
            rule: dict[Basic, Basic] = {k: v for k, v in values.items()}
            member = _expr(member._xreplace_evaluated(rule))
            unknown = sorted([s for s in member.free_symbols if isinstance(s, Symbol)], key=lambda s: s.name)
            if not unknown:
                return None
            # random values of all the parameters but one, and the member 3 (or -3) of the integers solved
            # for it
            for s, v in _sample(unknown[:-1], 11).items():
                values[s] = v
            member = _expr(member._xreplace_evaluated({s: v for s, v in values.items()}))
            k = unknown[-1]
            from .solvers import solve_equation
            chosen: Optional[Expr] = None
            for n in (3, -3):
                found = attempt(lambda: solve_equation(member - n, k, cases=False), 5.0, native=True)
                if isinstance(found, list) and len(found) == 1:
                    chosen = found[0]
                    break
            if chosen is None:
                return None
            values[k] = chosen
            continue
        if not isinstance(part, Unequality):
            return None
        # (a guard Ne(L, 0): random values satisfy it)
    return values


def _check_cases(result: Expr, conditions: Sequence[Condition], x: Symbol, parameters: Sequence[Symbol],
                 constants: Sequence[Symbol]) -> bool:
    """Whether every case of ``result`` satisfies the conditions at a
    value of the parameters inside it; ``False`` only when one is shown
    not to."""
    branches = _parameter_branches(result, x, constants) if isinstance(result, Piecewise) else [(result, true)]
    for seed, (value, condition) in enumerate(branches):
        if value == nan:
            continue
        point = _point_of_case(condition, parameters)
        if point is None:
            continue
        others = [s for s in list(parameters) + list(constants) if s not in point]
        values = dict(_sample(others, 17 + seed))
        values.update(point)
        value_at = value
        for c in conditions:
            if _holds(value_at, c, x, values) is False:
                return False
    return True


def _nonlinear_solutions(u: Expr, constants: Sequence[Symbol], conditions: Sequence[Condition], x: Symbol,
                         seconds: Optional[float]) -> Optional[list[Expr]]:
    """The members of the family ``u`` (not affine in its constants)
    which satisfy the conditions, by the native ``solve_system``;
    ``None`` when the equations are not solved."""
    equations: list[Expr] = []
    for c in conditions:
        g = _derivative(u, x, c.order)
        at = _at(g, x, c.point)
        if at is None:
            return None
        equations.append(at - c.value)
    if not constants:
        return [u] if all(_is_zero(e) for e in equations) else []
    found = _solved_constants(equations, list(constants), seconds)
    if found is None:
        return None
    out: list[Expr] = []
    for solution in found:
        rule: dict[Basic, Basic] = {c: v for c, v in solution.items()}
        if any(_undefined(v) or v.has(Piecewise) for v in solution.values()):
            continue
        value = _reciprocals_tidied(_expr(u._xreplace_evaluated(rule)))
        if _undefined(value):
            continue
        # (each solution checked: a branch -sqrt(...) takes no positive value, and solve_system may give it one;
        # with data in symbols, the branch satisfies the conditions for some values of the data only: the bug,
        # y' = x/y with y(0) = c gave sqrt(c**2 + x**2), checked at a positive value of c, for every c)
        parameters = sorted((value.free_symbols - {x}) | set().union(*[c.point.free_symbols | c.value.free_symbols
                                                                         for c in conditions]),
                            key=lambda s: s.name)
        where = _where_conditions_hold(value, conditions, x, [s for s in parameters if isinstance(s, Symbol)])
        if where is None:
            return None
        if isinstance(where, BooleanFalse):
            continue
        member = value if isinstance(where, BooleanTrue) else Piecewise((value, where), (nan, true))
        if member not in out:
            out.append(member)
    return out


def _where_conditions_hold(value: Expr, conditions: Sequence[Condition], x: Symbol, parameters: Sequence[Symbol]
                           ) -> Optional[Boolean]:
    """The condition on the parameters (the data of the conditions) under
    which the member ``value`` of a family satisfies the conditions:
    ``true`` when every residual vanishes identically (or cannot be
    computed: the member is kept, as it was), ``false`` when one is a
    nonzero number or vanishes at none of a set of sample values, the
    condition of :func:`_vanishing_condition` for a residual with a
    radical of the data; ``None`` when the residual vanishes at some
    sample values and not at others and its condition is not found."""
    parts: list[Boolean] = []
    for c in conditions:
        residual = _condition_residual(value, c, x)
        if residual is None or _is_zero(residual):
            continue
        if not residual.free_symbols:
            if _holds(value, c, x, {}) is False:
                return false
            continue
        found = _vanishing_condition(residual)
        if found is not None:
            parts.append(found)
            continue
        verdicts = [_holds(value, c, x, values) for values in _signed_samples(parameters)]
        if all(v is False for v in verdicts):
            return false
        if any(v is False for v in verdicts):
            return None
    return and_(*parts)


def _signed_samples(symbols: Sequence[Symbol]) -> list[dict[Symbol, Expr]]:
    """Values of the symbols for a numerical check: those of
    :func:`_sample`, and the same with the sign of each changed which
    its assumptions allow."""
    out: list[dict[Symbol, Expr]] = []
    for seed in (5, 6, 7):
        values = _sample(symbols, seed)
        out.append(values)
        flipped = {s: (-v if s.is_positive is not True and s.is_nonnegative is not True else v)
                   for s, v in values.items()}
        out.append(flipped)
    return out


def _vanishing_condition(residual: Expr) -> Optional[Boolean]:
    """The condition on the parameters under which ``residual`` vanishes,
    for a residual whose parameters are under one radical ``A**(1/q)``
    (in its powers ``A**(p/q)``): ``residual`` is a function ``R(s)`` of
    ``s = A**(1/q)``, the solutions ``W`` of ``R(W) = 0`` with ``W**q = A``
    are the values the branch must take, and ``A**(1/q) = W`` holds where
    ``W`` is the principal root of ``W**q``
    (:func:`_principal_root_condition`); ``None`` when the residual is not
    of this form. ``sqrt(c**2) - c`` vanishes for ``re(c) > 0`` (and on the
    imaginary axis for ``im(c) >= 0``)."""
    from .solvers import solve_equation
    from sympy_extras.functions.elementary.complexes import Abs
    radicals = [n for n in preorder_traversal(residual) if isinstance(n, Pow) and isinstance(n.exp, Rational)
                and not isinstance(n.exp, Integer) and n.base.free_symbols]
    absolute = [n for n in preorder_traversal(residual) if isinstance(n, Abs) and n.free_symbols]
    if absolute and not radicals:
        # (a real datum: sqrt(c**2) is Abs(c), and Abs(c) - c vanishes for c >= 0)
        arguments = {n.args[0] for n in absolute}
        if len(arguments) != 1:
            return None
        inner = _expr(next(iter(arguments)))
        t = Dummy('t')
        in_t = _expr(residual._xreplace_evaluated({n: t for n in absolute}))
        if in_t.has(Abs):
            return None
        found = attempt(lambda: solve_equation(in_t, t, cases=False), _ZERO_SECONDS*5, native=True)
        if not isinstance(found, list):
            return None
        from sympy_extras.core.logic import or_
        from sympy_extras.core.relational import ge, le
        options: list[Boolean] = []
        for w in found:
            if not isinstance(w, Expr):
                return None
            if _is_zero(w - inner):
                options.append(ge(inner, 0))
            elif _is_zero(w + inner):
                options.append(le(inner, 0))
        return or_(*options) if options else None
    if not radicals:
        return None
    bases = {n.base for n in radicals}
    denominators = {int(n.exp.q) for n in radicals if isinstance(n.exp, Rational)}
    if len(bases) != 1 or len(denominators) != 1:
        return None
    base = next(iter(bases))
    q = next(iter(denominators))
    s = Dummy('s')
    rule: dict[Basic, Basic] = {}
    for n in radicals:
        if isinstance(n.exp, Rational):
            rule[n] = s**int(n.exp.p)
    in_s = _expr(residual._xreplace_evaluated(rule))
    if any(isinstance(n, Pow) and n.base == base and not isinstance(n.exp, Integer)
           for n in preorder_traversal(in_s)):
        return None
    candidates = attempt(lambda: solve_equation(in_s, s, cases=False), _ZERO_SECONDS*5, native=True)
    if not isinstance(candidates, list):
        return None
    roots = [w for w in candidates if isinstance(w, Expr) and not w.has(s) and not _undefined(w)
             and _is_zero(_normal(w**q - base))]
    if not roots:
        return None
    from sympy_extras.core.logic import or_
    return or_(*[_principal_root_condition(w, q) for w in roots])


def _principal_root_condition(w: Expr, q: int) -> Boolean:
    """The condition under which ``w`` is the principal ``q``-th root of
    ``w**q``: ``-pi/q < arg(w) <= pi/q`` or ``w = 0``; for ``q = 2``,
    ``re(w) > 0``, or ``re(w) = 0`` and ``im(w) >= 0`` (with ``w = N/D``
    written ``N*conjugate(D)``, which has the argument of ``w``). For real
    parameters (symbols declared real) this is ``w >= 0``."""
    from sympy_extras.core.logic import or_
    from sympy_extras.core.relational import ge, gt, le, lt
    from sympy_extras.functions.elementary.complexes import arg, conjugate, im, re
    from sympy_extras.simplify.radsimp import fraction
    numerator, denominator = fraction(_normal(w))
    z = _normal(numerator*conjugate(denominator)) if denominator != 1 else numerator
    if q == 2:
        real, imaginary = re(z), im(z)
        return or_(gt(real, 0), and_(eq(real, 0), ge(imaginary, 0)))
    angle = arg(z)
    return or_(eq(z, 0), and_(lt(-pi/q, angle), le(angle, pi/q)))


def _solved_constants(equations: Sequence[Expr], unknowns: list[Symbol], seconds: Optional[float]
                      ) -> Optional[list[Assignment]]:
    """The solutions of the equations for the unknowns: by the native
    ``solve_system``, else one equation solved for one unknown by
    ``solve_equation`` (its candidates, the radicals of the solutions
    of a nonlinear equation) and the value substituted in the others;
    ``None`` when they are not solved."""
    found = _solved_constants_as_given(equations, unknowns, seconds)
    if found:
        return found
    # (the bug: y' = y**2 - 1 with y(0) = 0, whose family is 1/tanh(C1 - x), had no solution: the solvers
    # return [] for 1/tanh(C1) = 0, which cosh(C1)/sinh(C1) = 0 solves at C1 = I*pi/2)
    rewritten = [_in_sines_and_cosines(e) for e in equations]
    if rewritten == list(equations):
        return found
    again = _solved_constants_as_given(rewritten, unknowns, seconds)
    return again if again or found is None else found


def _solved_constants_as_given(equations: Sequence[Expr], unknowns: list[Symbol], seconds: Optional[float]
                               ) -> Optional[list[Assignment]]:
    from .solvers import solve_equation, solve_system
    found = attempt(lambda: solve_system(list(equations), unknowns), seconds, native=True)
    if isinstance(found, list):
        return found
    left = [e for e in equations if any(e.has(u) for u in unknowns)]
    if any(not any(e.has(u) for u in unknowns) and not _is_zero(e) for e in equations):
        return []
    if not left:
        return [{}]
    # (a route whose other equations are not solved is incomplete, not a proof that there is no solution: y'' + y'**2
    # = 0 with y(0) = 0, y(1) = log(2) gave [], C1 = -exp(-C2) leaving an equation in C2 unsolved, where C2 =
    # -log(-C1) leaves log(1 - C1) - log(-C1) = log(2), C1 = -1; the first complete route, else the first members)
    partial: Optional[list[Assignment]] = None
    for e in left:
        for u in unknowns:
            if not e.has(u):
                continue
            values = attempt(lambda: solve_equation(e, u, cases=False), seconds, native=True)
            if isinstance(values, list) and not values:
                # (the generic solution of -sqrt(2*C1) = c is none, the root taking the values of a half-plane:
                # the candidates of the cases, whose members are checked against the conditions with the
                # condition on the data where they hold, by _where_conditions_hold)
                cased = attempt(lambda: solve_equation(e, u, cases=True), seconds, native=True)
                if isinstance(cased, list):
                    values = _case_candidates(cased)
            if not isinstance(values, list):
                continue
            out: list[Assignment] = []
            complete = True
            others = [w for w in unknowns if w != u]
            for v in values:
                if _undefined(v):
                    continue
                rest = [_normal(_expr(g._xreplace_evaluated({u: v}))) for g in left if g is not e]
                inner = _solved_constants(rest, others, seconds) if rest else [{}]
                if inner is None:
                    complete = False
                    continue
                for solution in inner:
                    rule: dict[Basic, Basic] = {w: value for w, value in solution.items()}
                    assignment: Assignment = dict(solution)
                    assignment[u] = _expr(v._xreplace_evaluated(rule))
                    out.append(assignment)
            if complete:
                return out
            if out and partial is None:
                partial = out
    return partial


def _case_candidates(values: Sequence[Basic]) -> list[Expr]:
    """The values of the cases of the solutions of an equation (the
    expressions of the branches of their ``Piecewise``, not ``nan``)."""
    out: list[Expr] = []
    for v in values:
        branches = [p.expr for p in v.args] if isinstance(v, Piecewise) else [v]
        for b in branches:
            if isinstance(b, Expr) and b != nan and not b.has(nan) and b not in out:
                out.append(b)
    return out


def _in_sines_and_cosines(e: Expr) -> Expr:
    """``e`` with ``tan``, ``cot``, ``tanh`` and ``coth`` written as
    quotients of sines and cosines, in lowest terms: the zeros of
    ``1/tan(u)`` are the poles of ``tan``, which the solvers do not see,
    and those of ``cos(u)/sin(u)`` they find."""
    from sympy_extras.functions.elementary.hyperbolic import Coth, cosh, sinh
    from sympy_extras.functions.elementary.trigonometric import Cot
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if not isinstance(node, (Tan, Cot, Tanh, Coth)):
            continue
        argument = _expr(node.args[0])
        if isinstance(node, Tan):
            rule[node] = sin(argument)/cos(argument)
        elif isinstance(node, Cot):
            rule[node] = cos(argument)/sin(argument)
        elif isinstance(node, Tanh):
            rule[node] = sinh(argument)/cosh(argument)
        else:
            rule[node] = cosh(argument)/sinh(argument)
    return _normal(_expr(e._xreplace_evaluated(rule))) if rule else e


def _reciprocals_tidied(e: Expr) -> Expr:
    """``e`` with the negative powers of ``tan``, ``cot``, ``tanh`` and
    ``coth`` written as positive powers of their reciprocals (``1/cot(x)``
    is ``tan(x)``)."""
    from sympy_extras.functions.elementary.hyperbolic import Coth, coth, tanh
    from sympy_extras.functions.elementary.trigonometric import Cot, cot, tan
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if not isinstance(node, Pow) or not isinstance(node.exp, Integer) or not node.exp < 0:
            continue
        base = node.base
        if not isinstance(base, (Tan, Cot, Tanh, Coth)):
            continue
        argument = _expr(base.args[0])
        if isinstance(base, Tan):
            inverse = cot(argument)
        elif isinstance(base, Cot):
            inverse = tan(argument)
        elif isinstance(base, Tanh):
            inverse = coth(argument)
        else:
            inverse = tanh(argument)
        rule[node] = inverse**(-node.exp)
    return _expr(e._xreplace_evaluated(rule)) if rule else e


def _implicit_solutions(relation: Expr, y: AppliedUndef, constants: Sequence[Symbol],
                        conditions: Sequence[Condition], seconds: Optional[float]) -> Optional[list[Expr]]:
    """The relations ``F = 0`` of the implicit solution ``relation = 0``
    whose constants satisfy the conditions: the relation and its
    derivatives at each point, the values given substituted, the others
    unknowns; ``None`` when this is not solved."""
    x = _variable(y)
    if not constants:
        return None
    highest = max(c.order for c in conditions)
    derivatives = [relation]
    for _ in range(highest):
        derivatives.append(diff(derivatives[-1], x))
    equations: list[Expr] = []
    unknowns: list[Symbol] = list(constants)
    points: list[Expr] = []
    for c in conditions:
        if c.point.has(oo, -oo, zoo):
            return None
        if c.point not in points:
            points.append(c.point)
    for index, point in enumerate(points):
        given = {c.order: c.value for c in conditions if c.point == point}
        top = max(given)
        values: list[Expr] = []
        for j in range(top + 1):
            if j in given:
                values.append(given[j])
            else:
                v = Dummy('Y%d_%d' % (index, j))
                unknowns.append(v)
                values.append(v)
        for j in range(top + 1):
            e = derivatives[j]
            rule: dict[Basic, Basic] = {}
            for order in range(top, 0, -1):
                rule[y.diff(x, order)] = values[order]
            e = _expr(e._xreplace_evaluated(rule))
            e = _expr(e._xreplace_evaluated({y: values[0]}))
            at = _at(e, x, point)
            # (sympy/sympy#32046 DD18: the relation of y' = y**2 - y - 1 at y(0) = GoldenRatio has
            # log(GoldenRatio - 1/2 - sqrt(5)/2), a logarithm of 0 which was not seen, and the relation with
            # its constant fixed by it was returned)
            if at is None or _has_function(at, y) or _hidden_singularity(at):
                return None
            equations.append(at)
    found = _solved_constants(equations, unknowns, seconds)
    if found is None:
        return None
    out: list[Expr] = []
    for solution in found:
        rule2: dict[Basic, Basic] = {c: v for c, v in solution.items() if c in constants}
        if any(_undefined(v) or v.has(Piecewise) for v in solution.values()):
            continue
        value = _expr(relation._xreplace_evaluated(rule2))
        if _undefined(value) or value in out:
            continue
        out.append(value)
    return out


def _rescued(ode: Expr, y: AppliedUndef, families: Sequence[Expr], conditions: Sequence[Condition],
             constant_sets: Sequence[Sequence[Symbol]], seconds: Optional[float]) -> list[Expr]:
    """Solutions of a nonlinear equation outside its families which
    satisfy the conditions: the limits of a family of one constant as the
    constant grows, and the constant solutions; each checked against the
    equation and the conditions."""
    from .ode import check_ode_solution
    x = _variable(y)
    candidates: list[Expr] = []
    for u, constants in zip(families, constant_sets):
        if len(constants) != 1:
            continue
        for direction in (oo, -oo):
            c = constants[0]
            w = attempt(lambda: limit(u, c, direction), seconds, native=True)
            if isinstance(w, Expr) and not _undefined(w) and not w.has(c) and w not in candidates:
                candidates.append(w)
    values = {c.value for c in conditions if c.order == 0}
    if len(values) == 1 and all(c.value == 0 for c in conditions if c.order > 0):
        v = next(iter(values))
        if v not in candidates:
            candidates.append(v)
    for w in _translates(ode, y, families, conditions, constant_sets, seconds):
        if w not in candidates:
            candidates.append(w)
    found: list[Expr] = []
    for w in candidates:
        if any(_holds(w, c, x, {}) is not True for c in conditions):
            continue
        if check_ode_solution(ode, Eq(y, w), y, seconds) is not True:
            continue
        found.append(w)
    return found


def _jets(ode: Expr, y: AppliedUndef) -> Optional[tuple[Expr, list[Symbol]]]:
    """The equation with ``y, y', ..., y^(n)`` replaced by symbols, and the
    symbols; ``None`` when ``y`` is left (at another argument)."""
    x = _variable(y)
    n = ode_order(ode, y)
    symbols: list[Symbol] = [Dummy('Y%d' % k) for k in range(n + 1)]
    rule: dict[Basic, Basic] = {}
    for d in ode.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == y and all(v == x for v, _ in d.variable_count):
            rule[d] = symbols[sum(int(c) for _, c in d.variable_count)]
    e = _expr(ode._xreplace_evaluated(rule))
    e = _expr(e._xreplace_evaluated({y: symbols[0]}))
    if _has_function(e, y) or e.has(Derivative):
        return None
    return e, symbols


def _translates(ode: Expr, y: AppliedUndef, families: Sequence[Expr], conditions: Sequence[Condition],
                constant_sets: Sequence[Sequence[Symbol]], seconds: Optional[float]) -> list[Expr]:
    """The members of the families translated by a period ``P`` of the
    equation in ``y`` (``y' = cos(y)**2`` is the same for ``y + pi``): the
    member ``u`` with ``u(x0) = v - k*P``, plus ``k*P``, for the integers
    ``k`` near ``v/P``. (The bug, sympy/sympy#32046 DD17: ``y' = cos(y)**2``
    with ``y(0) = pi`` had no solution, its family ``atan(C1 + x)`` taking
    the values of ``(-pi/2, pi/2)`` only, and ``pi + atan(x)`` was lost.)"""
    from sympy_extras.calculus.util import periodicity
    x = _variable(y)
    given = [c for c in conditions if c.order == 0]
    if len(given) != 1 or not families:
        return []
    jets = _jets(ode, y)
    if jets is None:
        return []
    e, symbols = jets
    period = attempt(lambda: periodicity(e, symbols[0]), seconds, native=True)
    if not isinstance(period, Expr) or period == 0 or period.free_symbols or _undefined(period):
        return []
    v = given[0].value
    ratio = reliable_complex(v/period, _DIGITS) if v.is_number and not v.free_symbols else None
    if ratio is None or abs(ratio.imag) > _TOLERANCE:
        return []
    k0 = round(ratio.real)
    found: list[Expr] = []
    for k in (k0, k0 - 1, k0 + 1):
        if k == 0:
            continue
        shift = mul(Integer(k), period)
        shifted = [Condition(c.point, c.order, _normal(c.value - shift), c.side) if c.order == 0 else c
                   for c in conditions]
        for u, constants in zip(families, constant_sets):
            if not constants:
                continue
            members = _nonlinear_solutions(u, constants, shifted, x, seconds)
            for m in members or []:
                w = m + shift
                if w not in found:
                    found.append(w)
    return found


#: the classes of the nodes analytic wherever they are finite (the branch
#: cuts of the logarithms and roots are looked at apart)
_ANALYTIC: Final[tuple[type[Basic], ...]] = (Add, Mul, Pow, Exp, Log, Sin, Cos, Tan, Sinh, Cosh, Tanh)


def _unique_solution(ode: Expr, y: AppliedUndef, conditions: Sequence[Condition]) -> bool:
    """Whether the initial value problem has one solution at most, by the
    theorem of Picard and Lindelöf: the conditions give ``y, ..., y^(n-1)``
    at one point ``x0``, the equation is ``a*y^(n) = b`` with ``a`` not zero
    there and ``R = b/a`` analytic at the point (made of the elementary
    functions analytic where they are finite, finite with its derivatives
    in ``y, ..., y^(n-1)``, no logarithm or root on its cut)."""
    x = _variable(y)
    n = ode_order(ode, y)
    points = {c.point for c in conditions}
    if n < 1 or len(points) != 1 or sorted(c.order for c in conditions) != list(range(n)):
        return False
    x0 = next(iter(points))
    if not x0.is_number or x0.free_symbols or x0.has(oo, -oo, zoo):
        return False
    jets = _jets(ode, y)
    if jets is None:
        return False
    e, symbols = jets
    top = symbols[n]
    a = diff(e, top)
    if a.has(top):
        return False
    rhs = _normal(-_expr(e._xreplace_evaluated({top: _ZERO}))/a)
    at: dict[Symbol, Expr] = {x: x0}
    for c in conditions:
        if not c.value.is_number or c.value.free_symbols:
            return False
        at[symbols[c.order]] = c.value
    for node in preorder_traversal(rhs):
        if not node.args:
            continue
        if not isinstance(node, _ANALYTIC):
            return False
        if isinstance(node, Log) or isinstance(node, Pow) and not node.exp.is_integer:
            argument = _expr(node.args[0])
            z = reliable_complex(argument, _DIGITS, at)
            if z is None or abs(z.imag) <= _TOLERANCE and z.real <= _TOLERANCE:
                return False
    for g in [a, rhs] + [diff(rhs, s) for s in symbols[:n]]:
        z = attempt(lambda: reliable_complex(g, _DIGITS, at), _ZERO_SECONDS, native=True)
        if not isinstance(z, complex):
            return False
    z = reliable_complex(a, _DIGITS, at)
    return z is not None and abs(z) > _TOLERANCE


def _renumbered(solutions: list[Eq], taken: set[str]) -> list[Eq]:
    """The constants of the solutions named ``C1, C2, ...`` in the order of
    their indices, skipping the names of the problem; in each case of the
    parameters on its own (the constants of two cases are unrelated)."""
    out: list[Eq] = []
    for s in solutions:
        rhs = s.rhs
        if not isinstance(s.lhs, AppliedUndef) or not isinstance(rhs, Piecewise) or any(_constants_in(p.cond, taken)
                                                                       for p in rhs.args):
            out.append(_equation(s._xreplace_evaluated(_renaming(s, taken))))
            continue
        pairs = [(_expr(p.expr._xreplace_evaluated(_renaming(p.expr, taken))), p.cond) for p in rhs.args]
        out.append(Eq(s.lhs, Piecewise(*pairs)))
    return out


def _constants_in(e: Basic, taken: set[str]) -> list[Symbol]:
    return sorted([c for c in e.free_symbols if isinstance(c, Symbol) and not isinstance(c, Dummy)
                   and is_constant_name(c.name) and c.name not in taken], key=lambda c: int(c.name[1:]))


def _renaming(e: Basic, taken: set[str]) -> dict[Basic, Basic]:
    rule: dict[Basic, Basic] = {}
    index = 1
    for c in _constants_in(e, taken):
        while 'C%d' % index in taken:
            index += 1
        rule[c] = Symbol('C%d' % index)
        index += 1
    return rule


def _combined(pairs: list[tuple[Expr, Boolean]]) -> Optional[Expr]:
    """The cases as one expression (``None`` when none has a solution)."""
    kept: list[tuple[Expr, Boolean]] = []
    for value, condition in pairs:
        if isinstance(condition, BooleanFalse):
            continue
        kept.append((value, condition))
        if isinstance(condition, BooleanTrue):
            break
    if not kept or all(v == nan for v, _ in kept):
        return None
    if len(kept) == 1 and isinstance(kept[0][1], BooleanTrue):
        return kept[0][0]
    # equal neighbouring values joined
    joined: list[tuple[Expr, Boolean]] = []
    for value, condition in kept:
        if joined and not isinstance(condition, BooleanTrue) and joined[-1][0] == value:
            joined[-1] = (value, _or(joined[-1][1], condition))
            continue
        joined.append((value, condition))
    return piecewise(*joined)


def _or(a: Boolean, b: Boolean) -> Boolean:
    from sympy_extras.core.logic import or_
    return or_(a, b)


def _shadowed(condition: Boolean, earlier: Sequence[Boolean]) -> bool:
    """Whether a case with a condition ``Eq(k, v)`` is a case of an
    earlier branch."""
    from sympy_extras.core.logic import And
    equations = [c for c in (condition.args if isinstance(condition, And) else (condition,))
                 if isinstance(c, Equality)]
    for c in earlier:
        parts = c.args if isinstance(c, Or) else (c,)
        if any(p == q for p in parts for q in equations):
            return True
    return False


def _explicit_cases(u: Expr, constants: Sequence[Symbol], conditions: Sequence[Condition], x: Symbol,
                    parameters: Sequence[Symbol], cases: bool, seconds: Optional[float]
                    ) -> Optional[list[Expr]]:
    """The solutions of the family ``u`` (a ``Piecewise`` of cases of the
    parameters or not) which satisfy the conditions: one expression with
    the cases of the parameters when ``u`` is affine in its constants,
    several otherwise; ``None`` when the conditions are not applied."""
    branches = _parameter_branches(u, x, constants)
    pairs: list[tuple[Expr, Boolean]] = []
    earlier: list[Boolean] = []
    for expr, branch_condition in branches:
        parts = _affine_parts(expr, constants)
        if parts is None:
            if len(branches) > 1:
                return None
            return _nonlinear_solutions(expr, constants, conditions, x, seconds)
        alternatives = _condition_alternatives([(parts, c) for c in conditions], x, cases)
        if alternatives is None:
            return None
        for index, (exponent_case, rows) in enumerate(alternatives):
            # (the cases of the exponents partition the parameters: the last is what the others leave)
            last = index == len(alternatives) - 1
            for assignment, condition in _linear_cases(rows, constants, parameters, cases, seconds):
                if _shadowed(condition, earlier):
                    continue
                where = and_(branch_condition, condition) if last else and_(branch_condition, exponent_case, condition)
                if isinstance(where, BooleanFalse) or _impossible(where):
                    continue
                if assignment is None:
                    pairs.append((nan, where))
                    continue
                rule: dict[Basic, Basic] = {c: v for c, v in assignment.items()}
                value = _normal_solution(_expr(expr._xreplace_evaluated(rule)), constants)
                if not last:
                    # (the value at the points of the case: x**k/k is x where k = 1)
                    value = _at_points_of(value, exponent_case)
                pairs.append((value, where))
        earlier.append(branch_condition)
    combined = _combined([_imaginary_root_case(value, condition, constants) for value, condition in pairs])
    return [] if combined is None else [combined]


def _condition_alternatives(applied: Sequence[tuple[Sequence[Expr], Condition]], x: Symbol, cases: bool
                            ) -> Optional[list[tuple[Boolean, list[Row]]]]:
    """The rows of the conditions, each on the affine parts of a solution
    (or of a component), for each case of the symbolic exponents of the
    parts (:func:`_exponent_split`, with ``cases``), the last case being
    what the others leave; ``None`` when a condition is not applied."""
    # (the conditions at a point where a part is a power (x - x0)**e with a symbolic exponent split on the sign of
    # re(e): the bug, x*y' = k*y with y(0) = 0 gave 0, its part x**k taken for the number 0**k)
    alternatives: list[tuple[Boolean, list[Row]]] = [(true, [])]
    for parts, c in applied:
        split = _exponent_split(parts, c, x) if cases else None
        if split is None:
            found = _condition_rows(parts, c, x)
            if found is None:
                return None
            alternatives = [(k, rows + found) for k, rows in alternatives]
            continue
        joined: list[tuple[Boolean, list[Row]]] = []
        for k, rows in alternatives:
            for k2, rows2 in split:
                both = and_(k, k2)
                if not isinstance(both, BooleanFalse) and not _impossible(both):
                    joined.append((both, rows + rows2))
        alternatives = joined
    return alternatives


def _imaginary_root_case(value: Expr, condition: Boolean, constants: Sequence[Symbol]) -> tuple[Expr, Boolean]:
    """A case ``Contains(r*I*sqrt(B) + c, Integers)`` (``r`` and ``c`` real
    numbers, ``r`` not zero), in which ``sqrt(B)`` is imaginary and ``B``
    real and negative, written with ``sqrt(-B)``: ``sqrt(B) = I*sqrt(-B)``
    there, so that the eigenfunctions of ``y'' + lam*y = 0`` with ``y(0) =
    y(pi) = 0``, ``C1*sinh(x*sqrt(-lam))`` where ``I*sqrt(-lam)`` is an
    integer, are ``C1*sin(sqrt(lam)*x)`` where ``sqrt(lam)`` is one (the
    numeric factor of a free constant dropped)."""
    from sympy_extras.core.logic import And
    from sympy_extras.sets.sets import Contains
    parts = condition.args if isinstance(condition, And) else (condition,)
    rule: dict[Basic, Basic] = {}
    for part in parts:
        if not isinstance(part, Contains) or not isinstance(part.args[1], IntegersClass):
            continue
        member = part.args[0]
        if not isinstance(member, Expr):
            continue
        roots = [n for n in preorder_traversal(member) if isinstance(n, Pow) and n.exp == Rational(1, 2)
                 and n.base.free_symbols]
        if len(roots) != 1:
            continue
        root = roots[0]
        u = Dummy('u')
        in_u = _expr(member._xreplace_evaluated({root: u}))
        r = diff(in_u, u)
        c = _expr(in_u._xreplace_evaluated({u: _ZERO}))
        if r.free_symbols or c.free_symbols or r == 0:
            continue
        slope = r/I
        if slope.is_real is not True or c.is_real is not True:
            continue
        rule[root] = I*sqrt(_normal(-root.base))
    if not rule:
        return value, condition
    new_parts: list[Boolean] = []
    for part in parts:
        changed = part._xreplace_evaluated(rule)
        if not isinstance(changed, Boolean):
            return value, condition
        if isinstance(changed, Contains) and isinstance(changed.args[0], Expr) \
                and isinstance(changed.args[1], IntegersClass) and changed.args[0].could_extract_minus_sign():
            # (the integers are symmetric)
            changed = Contains(_normal(-changed.args[0]), changed.args[1])
        new_parts.append(changed)
    new_value = _normal_solution(_expr(value._xreplace_evaluated(rule)), constants) if value != nan else value
    return new_value, and_(*new_parts)


def _solved_equation(lhs: Expr, rhs: Expr) -> Optional[tuple[Symbol, Expr]]:
    """``(p, v)`` for an equation ``lhs = rhs`` which is ``a*p + b = 0``
    with numbers ``a`` (not zero) and ``b``; ``None`` otherwise."""
    difference = _normal(lhs - rhs)
    symbols = [s for s in difference.free_symbols if isinstance(s, Symbol)]
    if len(symbols) != 1:
        return None
    p = symbols[0]
    slope = diff(difference, p)
    if slope.free_symbols or slope == 0 or not slope.is_number:
        return None
    offset = _expr(difference._xreplace_evaluated({p: _ZERO}))
    if offset.free_symbols or not offset.is_number:
        return None
    return p, _normal(-offset/slope)


def _equation_condition(lhs: Expr, rhs: Expr) -> Boolean:
    """``Eq(lhs, rhs)``, written ``Eq(p, v)`` when it is linear in one
    symbol ``p`` (``Eq(k - 1, 0)`` is ``Eq(k, 1)``)."""
    solved = _solved_equation(lhs, rhs)
    return eq(solved[0], solved[1]) if solved is not None else eq(lhs, rhs)


def _equations_of(condition: Boolean) -> dict[Symbol, Expr]:
    """The values ``Eq(p, v)`` (``v`` a number) of a conjunction."""
    from sympy_extras.core.logic import And
    values: dict[Symbol, Expr] = {}
    for part in (condition.args if isinstance(condition, And) else (condition,)):
        if isinstance(part, Equality) and isinstance(part.lhs, Expr) and isinstance(part.rhs, Expr):
            solved = _solved_equation(part.lhs, part.rhs)
            if solved is not None:
                values[solved[0]] = solved[1]
    return values


def _at_points_of(value: Expr, condition: Boolean) -> Expr:
    """``value`` at the values ``Eq(p, v)`` of the condition."""
    values = _equations_of(condition)
    if not values:
        return value
    at = replaced_at_point(value, values)
    return value if _undefined(at) else at


def _impossible_equation(e: Equality) -> bool:
    """Whether an equation between numbers is false."""
    lhs, rhs = e.lhs, e.rhs
    if not isinstance(lhs, Expr) or not isinstance(rhs, Expr) or lhs.free_symbols or rhs.free_symbols:
        return False
    return not _is_zero(_normal(lhs - rhs)) and isinstance(eq(lhs, rhs), BooleanFalse)


def _impossible(condition: Boolean) -> bool:
    """Whether a conjunction is shown impossible: a part false at the
    values ``Eq(p, v)`` of the others, or two relations of one expression
    with ``0`` which exclude each other (``re(k) > 0`` and ``re(k) < 0``)."""
    from sympy_extras.core.logic import And
    from sympy_extras.core.relational import Relational
    parts = condition.args if isinstance(condition, And) else (condition,)
    values = _equations_of(condition)
    rule: dict[Basic, Basic] = {k: v for k, v in values.items()}
    signs: list[tuple[Expr, str]] = []
    for part in parts:
        if not isinstance(part, Boolean):
            continue
        if rule:
            at = part._xreplace_evaluated(rule)
            if isinstance(at, BooleanFalse) or isinstance(at, Equality) and _impossible_equation(at):
                return True
        if isinstance(part, Relational) and isinstance(part.lhs, Expr) and isinstance(part.rhs, Expr):
            difference = _normal(part.lhs - part.rhs)
            op = type(part).__name__
            if op in ('Lt', 'StrictLessThan'):
                difference, op = -difference, 'Gt'
            elif op in ('Le', 'LessThan'):
                difference, op = -difference, 'Ge'
            elif op == 'StrictGreaterThan':
                op = 'Gt'
            elif op == 'GreaterThan':
                op = 'Ge'
            signs.append((difference, op))
    for i, (a, op_a) in enumerate(signs):
        for b, op_b in signs[i + 1:]:
            opposite = _is_zero(_normal(a + b))
            same = _is_zero(_normal(a - b))
            if not (opposite or same):
                continue
            if same and {op_a, op_b} in ({'Gt', 'Eq'},):
                return True
            if opposite and {op_a, op_b} in ({'Gt'}, {'Gt', 'Ge'}, {'Gt', 'Eq'}):
                return True
    return False


def _power_form(g: Expr, x: Symbol, x0: Expr) -> Optional[tuple[Expr, Expr]]:
    """``(e, h)`` with ``g = (x - x0)**e*h``, the powers of ``x - x0`` in
    ``g`` (a product) collected in ``e`` and ``h`` free of them; ``None``
    when ``g`` is not a product of this form."""
    shift = x - x0
    exponent: Expr = _ZERO
    rest: list[Expr] = []
    for factor in Mul.make_args(g):
        if not isinstance(factor, Expr):
            return None
        if isinstance(factor, Pow) and _is_zero(_normal(factor.base - shift)):
            exponent = exponent + factor.exp
        elif _is_zero(_normal(factor - shift)):
            exponent = exponent + _ONE
        else:
            rest.append(factor)
    return exponent, mul(*rest) if rest else _ONE


def _is_polynomial_in(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is a polynomial in ``x`` of positive degree."""
    from sympy_extras.polys.polytools import Poly
    try:
        return Poly(e, x).degree() > 0
    except _FAILURES:
        return False


def _exponential_form(g: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(e, h)`` with ``g = exp(e*x)*h``, the exponentials of ``g`` (a
    product) whose arguments are linear in ``x`` collected in ``e`` (their
    parts free of ``x`` going to ``h``); ``None`` when ``g`` is not a
    product of this form."""
    rate: Expr = _ZERO
    rest: list[Expr] = []
    for factor in Mul.make_args(g):
        if not isinstance(factor, Expr):
            return None
        base, power = factor, _ONE
        if isinstance(factor, Pow) and isinstance(factor.exp, Integer):
            base, power = factor.base, factor.exp
        if isinstance(base, Exp):
            argument = _expr(base.args[0])
            slope = diff(argument, x)
            if not slope.has(x):
                rate = rate + power*slope
                rest.append(exp(power*_expr(argument._xreplace_evaluated({x: _ZERO}))))
                continue
            return None
        rest.append(factor)
    return rate, mul(*rest) if rest else _ONE


def _symbolic_exponent(g: Expr, x: Symbol, infinite: bool) -> bool:
    """Whether ``g`` has a power of an expression in ``x`` whose exponent
    has a parameter (an exponential ``exp(e*x)`` whose rate has one, when
    ``infinite``)."""
    for n in preorder_traversal(g):
        if infinite and isinstance(n, Exp) and n.has(x) and n.free_symbols - {x}:
            return True
        if not infinite and isinstance(n, Pow) and n.base.has(x) and n.exp.free_symbols - {x}:
            return True
    return False


def _exponent_split(parts: Sequence[Expr], condition: Condition, x: Symbol
                    ) -> Optional[list[tuple[Boolean, list[Row]]]]:
    """The equations of a condition at a point ``x0`` for the solution
    ``parts[0] + C1*parts[1] + ...`` whose parts (their derivatives of the
    order of the condition) are powers ``(x - x0)**e*h`` with symbolic
    exponents ``e`` at a finite point (the solutions of Euler's equation,
    ``x*y' = k*y``), or exponentials ``exp(e*x)*h`` at ``oo`` or ``-oo``
    (``y'' = k**2*y``), with ``h`` tending to a finite number ``L``, one set
    for each case of the exponents. The part tends to ``L`` where ``e =
    0``, to ``0`` where it decays (``re(e) > 0`` for a power, ``re(e) < 0``
    at ``oo`` and ``re(e) > 0`` at ``-oo`` for an exponential, which takes
    a factor ``h`` growing as a polynomial too) and has no limit otherwise
    (it diverges, or oscillates on the imaginary axis), where its
    coefficient must vanish. The parts with different exponents have
    different orders of growth (the parameters where two exponents meet
    are cases of the general solution). The cases, for each exponent
    ``e = 0``, decay and the rest, partition the values of the
    parameters; ``None`` when no part has a symbolic exponent or a part is
    of another form."""
    from sympy_extras.core.relational import gt
    from sympy_extras.functions.elementary.complexes import re
    point = condition.point
    infinite = point in (oo, -oo)
    if not infinite and (point.has(oo, -oo, zoo) or point.free_symbols):
        return None
    if not any(_symbolic_exponent(p, x, infinite) for p in parts):
        # (the forms below cost a zero test for each factor)
        return None
    m = len(parts) - 1
    derivatives = [_derivative(p, x, condition.order) for p in parts]
    forms: list[Optional[tuple[Expr, Expr]]] = []
    symbolic = False
    for g in derivatives:
        if g == 0:
            forms.append(None)
            continue
        form = _exponential_form(g, x) if infinite else _power_form(g, x, point)
        if form is None:
            return None
        e, h = form
        if e.free_symbols - {x}:
            if h.has(x) and any(isinstance(n, (Pow, Exp)) and n.has(x) and n.free_symbols - {x}
                                for n in preorder_traversal(h)):
                return None
            symbolic = True
        forms.append(form)
    if not symbolic:
        return None
    # the constant parts: their values (a part without a symbolic exponent must have a finite value)
    fixed: list[Optional[Expr]] = []
    for g, form in zip(derivatives, forms):
        if form is None:
            fixed.append(_ZERO)
            continue
        e, h = form
        if e.free_symbols - {x}:
            fixed.append(None)
            continue
        v = None if infinite else _at(g, x, point)
        if v is None:
            v = _limit(g, x, point, condition.side)
            if v is None or _classify(v) != 'finite':
                return None
        fixed.append(v)
    states: list[list[tuple[Boolean, str, Expr]]] = []
    for g, form, v in zip(derivatives, forms, fixed):
        if v is not None or form is None:
            states.append([(true, 'value', v if v is not None else _ZERO)])
            continue
        e, h = form
        lim = None if infinite else _at(h, x, point)
        polynomial = False
        if lim is None:
            lim = _limit(h, x, point, condition.side)
            if lim is None or _classify(lim) != 'finite':
                # (a polynomial factor of an exponential at infinity: x*exp(-k*x))
                if not infinite or not _is_polynomial_in(h, x):
                    return None
                polynomial = True
                lim = _ZERO
        decay = e if not infinite else (-e if point == oo else e)
        options: list[tuple[Boolean, str, Expr]] = []
        if lim.free_symbols:
            # (k*x**(k - 1), the derivative of x**k, is 0 at k = 0)
            options.append((_equation_condition(lim, _ZERO), 'value', _ZERO))
        options.extend([(_equation_condition(e, _ZERO), 'diverges' if polynomial else 'value', lim),
                        (gt(re(decay), 0), 'value', _ZERO), (true, 'diverges', _ZERO)])
        states.append([o for o in options if not isinstance(o[0], BooleanFalse)])
    out: list[tuple[Boolean, list[Row]]] = []

    def walk(j: int, condition_so_far: Boolean, chosen: list[tuple[str, Expr]]) -> None:
        if isinstance(condition_so_far, BooleanFalse) or _impossible(condition_so_far):
            return
        if j == len(states):
            rows: list[Row] = []
            total: Row = [_ZERO]*(m + 1)
            for i, (kind, value) in enumerate(chosen):
                coefficient = [_ZERO]*(m + 1)
                if i == 0:
                    coefficient[m] = _ONE
                else:
                    coefficient[i - 1] = _ONE
                if kind == 'diverges':
                    rows.append(coefficient[:m] + [-coefficient[m]])
                else:
                    total = [_normal(t + value*c) for t, c in zip(total, coefficient)]
            rows.append(total[:m] + [_normal(condition.value - total[m])])
            out.append((condition_so_far, rows))
            return
        for k, kind, value in states[j]:
            walk(j + 1, and_(condition_so_far, k), chosen + [(kind, value)])

    walk(0, true, [])
    return out


def _linear_cases(rows: list[Row], constants: Sequence[Symbol], parameters: Sequence[Symbol], cases: bool,
                  seconds: Optional[float]) -> list[LinearCase]:
    """The solutions of the linear equations ``rows`` in the constants,
    with the cases of the parameters."""
    kernel = _radical_kernel(rows, parameters)
    if kernel is None:
        return _Eliminator(constants, parameters, cases, seconds).solve(rows)
    # the system in the square root s = sqrt(a*p + b) of a parameter p: its exponentials are
    # periodic in s (the eigenvalues of y'' + lam*y = 0 are those of s = sqrt(-lam))
    forward, back, renamed = kernel
    in_kernel = [[_expr(e._xreplace_evaluated(forward)) for e in line] for line in rows]
    solved = _Eliminator(constants, renamed, cases, seconds).solve(in_kernel)
    return [(None if a is None else {c: _expr(v._xreplace_evaluated(back)) for c, v in a.items()},
             _kernel_condition(cond, forward, back)) for a, cond in solved]


def _boolean(b: Basic) -> Boolean:
    if not isinstance(b, Boolean):
        raise TypeError("a condition is expected, got %s" % (b,))
    return b


#: the substitution of a radical kernel, its inverse and the parameters
#: with the parameter replaced by the kernel
Kernel = tuple[dict[Basic, Basic], dict[Basic, Basic], list[Symbol]]


def _radical_kernel(rows: Sequence[Row], parameters: Sequence[Symbol]) -> Optional[Kernel]:
    """A parameter ``p`` which the system has only in powers of one
    square root ``sqrt(a*p + b)`` (and polynomially): the substitution
    of ``s`` for the root and ``(s**2 - b)/a`` for ``p``, its inverse
    and the parameters with ``s`` for ``p``; ``None`` when there is
    none."""
    entries = [e for line in rows for e in line]
    for p in parameters:
        bases: list[Expr] = []
        powers: list[Pow] = []
        for e in entries:
            for node in preorder_traversal(e):
                if isinstance(node, Pow) and node.base.has(p) and isinstance(node.exp, Rational) \
                        and node.exp.q == 2:
                    powers.append(node)
                    if node.base not in bases:
                        bases.append(node.base)
        if len(bases) != 1:
            continue
        base = bases[0]
        slope = diff(base, p)
        if slope == 0 or slope.has(p):
            continue
        offset = _expr(base._xreplace_evaluated({p: _ZERO}))
        s = Dummy('s')
        forward: dict[Basic, Basic] = {}
        for node in powers:
            exponent = node.exp
            if isinstance(exponent, Rational):
                forward[node] = s**(2*exponent)
        substituted = [_expr(e._xreplace_evaluated(forward)) for e in entries]
        value = _normal((s**2 - offset)/slope)
        substituted = [_expr(e._xreplace_evaluated({p: value})) for e in substituted]
        if any(e.has(p) for e in substituted):
            continue
        # (the powers of the root are replaced whole, before p inside them)
        full: dict[Basic, Basic] = dict(forward)
        full[p] = value
        back: dict[Basic, Basic] = {s: sqrt(base)}
        renamed = [s if q == p else q for q in parameters]
        return full, back, renamed
    return None


def _kernel_condition(condition: Boolean, forward: dict[Basic, Basic], back: dict[Basic, Basic]) -> Boolean:
    """A condition on the root ``s = sqrt(a*p + b)`` written for ``p``:
    ``Eq(s, v)`` is ``Eq(p, (v**2 - b)/a)`` when ``v`` is the principal
    root of ``v**2`` (and no case otherwise: there the root is ``-v``),
    the other conditions with ``sqrt(a*p + b)`` for ``s``."""
    from sympy_extras.core.logic import And
    (s, root), = back.items()
    parameter_values = [(k, v) for k, v in forward.items() if isinstance(k, Symbol)]
    parts = condition.args if isinstance(condition, And) else (condition,)
    out: list[Boolean] = []
    for part in parts:
        if not isinstance(part, Boolean):
            raise TypeError("a condition is expected, got %s" % (part,))
        if isinstance(part, Equality) and part.lhs == s and not part.rhs.has(s):
            v = part.rhs
            if not _is_zero(sqrt(v**2) - v):
                return false
            p, value = parameter_values[0]
            out.append(eq(p, _normal(_expr(value._xreplace_evaluated({s: v})))))
            continue
        out.append(_boolean(part._xreplace_evaluated(back)))
    return and_(*out)


def _normal_solution(u: Expr, constants: Sequence[Symbol]) -> Expr:
    """The solution with the coefficient of each constant in lowest terms."""
    parts = _affine_parts(u, constants)
    if parts is None:
        return u
    from sympy_extras.integrals.integral import Integral
    from sympy_extras.simplify.simplify import simplify
    terms: list[Expr] = []
    for j, p in enumerate(parts):
        if p == 0:
            continue
        shorter = None if p.has(Integral) else attempt(lambda: simplify(p), _SIMPLIFY_SECONDS, native=True)
        q = shorter if isinstance(shorter, Expr) and _size(shorter) <= _size(p) else _normal(p)
        if j > 0 and isinstance(q, Mul):
            # the factors which are numbers (2*I) are absorbed in the free constant
            kept = [f for f in q.args if isinstance(f, Expr) and f.free_symbols]
            if kept and len(kept) < len(q.args):
                q = mul(*kept)
        terms.append(q if j == 0 else constants[j - 1]*q)
    total: Expr = _ZERO
    for t in terms:
        total = total + t
    return total


def apply_conditions(solutions: Sequence[Eq], ode: Equation, y: AppliedUndef, ics: ConditionsLike,
                     timeout: Optional[float] = None, cases: bool = True) -> list[Eq]:
    """The solutions of the ordinary differential equation ``ode`` which
    satisfy the conditions ``ics`` (SymPy's format: ``{y(0): 1,
    y(x).diff(x).subs(x, 0): 0}``), from its general ``solutions`` (those
    of :func:`~sympy_extras.solvers.ode.solve_ode`); see the module.

    A solution affine in its constants gives one solution, with the cases
    of the parameters in a ``Piecewise`` (``nan`` where the conditions
    cannot hold; the constants which the conditions leave free are kept,
    renamed ``C1, C2, ...``); another gives each of the members of its
    family which satisfy the conditions. An implicit solution gives the
    relation with its constants. With ``cases=False`` the parameters are
    generic. ``[]`` when no solution satisfies the conditions (for a
    nonlinear equation: no member of its families, no limit of a family of
    one constant, no constant solution, no member translated by a period of
    the equation in ``y``); ``NotImplementedError`` when the conditions
    cannot be applied (as SymPy's ``dsolve``) or a solution fails the final
    check, unless the solution of the initial value problem is unique and
    one of these was found (see the module).

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers.ivp import apply_conditions
    >>> x, C1, C2 = symbols('x C1 C2')
    >>> y = Function('y')
    >>> apply_conditions([Eq(y(x), C1*exp(x) + C2*exp(-x))], y(x).diff(x, 2) - y(x), y(x), {y(0): 1, y(oo): 0})
    [Eq(y(x), exp(-x))]
    >>> apply_conditions([Eq(y(x), C1*(C1 - 2*x)/4)], y(x) - x*y(x).diff(x) - y(x).diff(x)**2, y(x), {y(0): 1})
    [Eq(y(x), 1 - x), Eq(y(x), x + 1)]
    """
    return _apply(solutions, ode, y, initial_conditions(ics, y), timeout, cases)


def _apply(solutions: Sequence[Eq], ode: Equation, y: AppliedUndef, conditions: list[Condition],
           timeout: Optional[float], cases: bool) -> list[Eq]:
    x = _variable(y)
    equation = as_zero(ode)
    if not conditions:
        return list(solutions)
    conditions = _with_sides(conditions)
    if not solutions:
        raise NotImplementedError("no solution of %s was found to apply the conditions to" % (ode,))
    in_equation: set[Symbol] = {s for s in equation.free_symbols if isinstance(s, Symbol)} - {x}
    in_conditions: set[Symbol] = set()
    for c in conditions:
        in_conditions |= {s for s in c.point.free_symbols | c.value.free_symbols if isinstance(s, Symbol)}
    # (a symbol of the conditions named as a constant of the solutions, C1, is kept apart while the
    # constants are solved for, and put back)
    aside: dict[Basic, Basic] = {}
    for s in sorted(in_conditions - in_equation, key=lambda s: s.name):
        if not isinstance(s, Dummy) and is_constant_name(s.name):
            aside[s] = Dummy(s.name)
    if aside:
        back: dict[Basic, Basic] = {v: k for k, v in aside.items()}
        kept = _apply(solutions, ode, y, [c.replaced(aside) for c in conditions], timeout, cases)
        return [_equation(s._xreplace_evaluated(back)) for s in kept]
    given = in_equation | in_conditions
    taken = {s.name for s in given} | {x.name}
    linear = _linear_equation(equation, y)
    seconds = timeout
    found: list[Eq] = []
    families: list[Expr] = []
    constant_sets: list[list[Symbol]] = []
    failed = False
    for solution in solutions:
        constants = _constants(solution, given)
        parameters = sorted(given, key=lambda s: s.name)
        if solution.lhs == y and not _has_function(solution.rhs, y):
            u = _definite_integrals(solution.rhs, x, conditions)
            if u is None:
                failed = True
                continue
            values = _explicit_cases(u, constants, conditions, x, parameters, cases, seconds)
            if values is None:
                failed = True
                continue
            if not _all_checked(values, conditions, x, parameters, constants):
                raise NotImplementedError("a solution of the conditions failed the check: %s" % (values,))
            families.append(u)
            constant_sets.append(constants)
            for v in values:
                candidate = Eq(y, v)
                if candidate not in found:
                    found.append(candidate)
            continue
        relation = solution.lhs - solution.rhs
        relations = _implicit_solutions(relation, y, constants, conditions, seconds)
        if relations is None:
            failed = True
            continue
        for r in relations:
            candidate = _relation_equation(r, solution)
            if candidate not in found:
                found.append(candidate)
    if failed:
        # (sympy/sympy#32046 DD18: y' = y**2 - y - 1 with y(0) = (1 + sqrt(5))/2, where the implicit general
        # solution is not defined, raised; its solution is the constant one) a solution which satisfies the
        # conditions of an initial value problem whose solution is unique is the solution
        if not linear and _unique_solution(equation, y, conditions):
            explicit = [s for s in found if s.lhs == y and not _has_function(s.rhs, y)]
            if not explicit:
                explicit = [Eq(y, w) for w in _rescued(equation, y, families, conditions, constant_sets, seconds)]
            if explicit:
                return _renumbered(explicit[:1], taken)
        # (a part of the solutions not looked into: what was found need not be all)
        raise NotImplementedError("the conditions %s could not be applied to %s" % (conditions, list(solutions)))
    if not linear:
        found = _analytic_branches(found, equation, y, conditions, seconds)
        found = _data_cases(found, solutions, ode, equation, y, conditions, timeout, cases)
    if not linear and (not found or _initial_value_problem(equation, y, conditions)
                       and not _unique_solution(equation, y, conditions)):
        # (where the solution of an initial value problem is not unique, y' = 3*y**(2/3) with y(0) = 0, the
        # constant solutions and the limits of the families are solutions besides the members found: the bug,
        # x**3 only, 0 lost)
        for w in _rescued(equation, y, families, conditions, constant_sets, seconds):
            candidate = Eq(y, w)
            if not any(_same_solution(candidate, s) for s in found):
                found.append(candidate)
        # (the bug: y'' = 2*y*y' with y(0) = 0, y'(0) = 1 gave [], the equations of the constants of its family
        # -C1/tan(C1*(C2 + x)) not being solved; the theorem of Cauchy (Picard and Lindelöf) gives the
        # problem a solution, so that no solution found is no proof of none)
        if not found and _unique_solution(equation, y, conditions):
            raise NotImplementedError("the initial value problem %s, %s has a solution (its equation is analytic at "
                                      "the point), which was not found in %s" % (ode, conditions, list(solutions)))
    return sorted(_renumbered(found, taken), key=default_sort_key)


def _same_solution(a: Eq, b: Eq) -> bool:
    """Whether two explicit solutions are the same function (proved)."""
    if a == b:
        return True
    if not isinstance(a.rhs, Expr) or not isinstance(b.rhs, Expr) or a.lhs != b.lhs:
        return False
    return _is_zero(a.rhs - b.rhs)


def _initial_value_problem(ode: Expr, y: AppliedUndef, conditions: Sequence[Condition]) -> bool:
    """Whether the conditions give ``y, ..., y^(n-1)`` at one finite point."""
    n = ode_order(ode, y)
    points = {c.point for c in conditions}
    return (n >= 1 and len(points) == 1 and sorted(c.order for c in conditions) == list(range(n))
            and not next(iter(points)).has(oo, -oo, zoo))


def _radicals(e: Expr, x: Symbol) -> list[Pow]:
    """The powers of ``e`` with a fractional exponent of a base in ``x``."""
    return [n for n in preorder_traversal(e) if isinstance(n, Pow) and isinstance(n.exp, Rational)
            and not isinstance(n.exp, Integer) and n.base.has(x)]


def _analytic_branches(found: list[Eq], ode: Expr, y: AppliedUndef, conditions: Sequence[Condition],
                       seconds: Optional[float]) -> list[Eq]:
    """The solutions with a radical ``B**(p/q)`` whose radicand vanishes at
    the point ``x0`` of a condition to an order ``m`` which ``q`` divides
    replaced by the analytic branches there: ``B = (x - x0)**m*B1`` with
    ``B1(x0)`` not zero, ``B**(p/q)`` is ``w*(x - x0)**(p*m/q)*B1**(p/q)``
    with ``w**q = 1`` near ``x0``, each checked against the equation and
    the conditions (the bug: ``y*y' = x`` with ``y(0) = 0`` gave
    ``+-sqrt(x**2)``, which is ``+-Abs(x)`` and not differentiable at
    ``0``; the solutions are ``x`` and ``-x``). Rational radicands only."""
    from .ode import check_ode_solution
    x = _variable(y)
    points = [c.point for c in conditions if not c.point.has(oo, -oo, zoo) and not c.point.free_symbols]
    if not points:
        return found
    out: list[Eq] = []
    for s in found:
        rhs = s.rhs
        if s.lhs != y or not isinstance(rhs, Expr) or isinstance(rhs, Piecewise) or rhs.free_symbols - {x}:
            out.append(s)
            continue
        replaced = _branches_at(rhs, x, points)
        if replaced is None:
            out.append(s)
            continue
        checked = False
        for w in replaced:
            candidate = Eq(y, w)
            if any(_holds(w, c, x, {}) is not True for c in conditions):
                continue
            if check_ode_solution(ode, candidate, y, seconds) is not True:
                continue
            checked = True
            if not any(_same_solution(candidate, k) for k in out):
                out.append(candidate)
        if not checked and not any(_same_solution(s, k) for k in out):
            out.append(s)
    return out


def _branches_at(u: Expr, x: Symbol, points: Sequence[Expr]) -> Optional[list[Expr]]:
    """The analytic branches of :func:`_analytic_branches` of ``u`` (one
    radical vanishing at a point), ``None`` when there is no such radical."""
    for node in _radicals(u, x):
        exponent = node.exp
        if not isinstance(exponent, Rational):
            continue
        p, q = int(exponent.p), int(exponent.q)
        base = _normal(node.base)
        for x0 in points:
            at = _at(base, x, x0)
            if at is None or not _is_zero(at):
                continue
            from sympy_extras.simplify.radsimp import fraction
            numerator, denominator = fraction(base)
            if _at(denominator, x, x0) is None or _is_zero(_expr(denominator._xreplace_evaluated({x: x0}))):
                return None
            order = 0
            while order < 24:
                value = _at(numerator, x, x0)
                if value is None or not _is_zero(value):
                    break
                numerator = _normal(numerator/(x - x0))
                order += 1
            if order == 0 or order % q:
                return None
            rest = _normal(numerator/denominator)
            out: list[Expr] = []
            for j in range(q):
                unit = exp(2*pi*I*j*p/q) if j else _ONE
                branch = unit*(x - x0)**(p*order//q)*rest**exponent
                w = _expr(u._xreplace_evaluated({node: branch}))
                if w not in out:
                    out.append(w)
            return out
    return None


def _data_cases(found: list[Eq], solutions: Sequence[Eq], ode: Equation, equation: Expr, y: AppliedUndef,
                conditions: list[Condition], timeout: Optional[float], cases: bool) -> list[Eq]:
    """The members which satisfy the conditions for some values of the
    data only (``Piecewise((u, K), (nan, True))`` of
    :func:`_where_conditions_hold`) put together: two members whose
    residuals have a product which vanishes identically (``sqrt(c**2) -
    c`` and ``-sqrt(c**2) - c``) share one ``Piecewise``, the second
    where the first fails; the isolated values of the data (symbols of
    the conditions which are not in the equation) where a radicand of a
    member vanishes at the point of a condition (the branch point: ``c =
    0`` for ``sqrt(c**2 + x**2)``) or where a member is undefined get cases
    of their own, first, with the problem solved again there."""
    from sympy_extras._special_values import complex_point, point_condition, special_points
    x = _variable(y)
    groups: list[list[tuple[Expr, Boolean]]] = []
    plain: list[Eq] = []
    residuals: list[Optional[Expr]] = []
    for s in found:
        rhs = s.rhs
        if s.lhs == y and isinstance(rhs, Piecewise) and len(rhs.args) == 2 and rhs.args[1].expr == nan \
                and isinstance(rhs.args[1].cond, BooleanTrue) and not rhs.args[0].cond.has(x) \
                and isinstance(rhs.args[0].expr, Expr):
            member = rhs.args[0].expr
            residual = _condition_residual(member, conditions[0], x) if len(conditions) == 1 else None
            for index, group in enumerate(groups):
                other = residuals[index]
                if len(group) == 2 and isinstance(group[1][1], BooleanFalse) and other is not None \
                        and residual is not None and _is_zero(_normal(other*residual)):
                    group[1] = (member, true)
                    break
            else:
                groups.append([(member, _boolean(rhs.args[0].cond)), (nan, false)])
                residuals.append(residual)
            continue
        plain.append(s)
    data = sorted({s for c in conditions for s in c.value.free_symbols | c.point.free_symbols
                   if isinstance(s, Symbol)} - equation.free_symbols, key=lambda s: s.name)
    # (a member for every value of the data gets the cases where it is undefined: y' = y**2 with y(0) = c is
    # 1/(1/c - x), and 0 at c = 0)
    for s in list(plain):
        rhs = s.rhs
        if s.lhs == y and isinstance(rhs, Expr) and not isinstance(rhs, Piecewise) and any(rhs.has(d) for d in data):
            plain.remove(s)
            groups.append([(rhs, true)])
            residuals.append(None)
    if not groups:
        return found
    points: list[dict[Symbol, Expr]] = []
    # (the complex points of settings.complex_special_values, which get no case where the problem is not solved)
    complex_points: list[dict[Symbol, Expr]] = []
    members = [e for group in groups for e, _ in group if e != nan]
    for member in members:
        for node in _radicals(member, x):
            for c in conditions:
                if c.point.has(oo, -oo, zoo):
                    continue
                at = _at(node.base, x, c.point)
                if at is None:
                    raise NotImplementedError("the radicand of %s at %s is not found" % (member, c.point))
                inside = [s for s in data if at.has(s)]
                if not inside:
                    continue
                if len(inside) > 1 or at.free_symbols - set(data):
                    raise NotImplementedError("the branch points of %s in the data %s are not found" % (member, data))
                from .solvers import solve_equation
                zeros = attempt(lambda: solve_equation(at, inside[0], cases=False), _ZERO_SECONDS*5, native=True)
                if not isinstance(zeros, list):
                    raise NotImplementedError("the branch points of %s in the data %s are not found" % (member, data))
                for v in zeros:
                    point = {inside[0]: v}
                    if isinstance(v, Expr) and not v.has(x) and point not in points:
                        points.append(point)
        for point in special_points(member, data, seconds=_ZERO_SECONDS*5):
            if any(isinstance(v, Basic) and v.has(x) for v in point.values()) or point in points:
                continue
            if undefined_at(member, dict(point)):
                points.append(dict(point))
                if complex_point(point):
                    complex_points.append(dict(point))
    front: list[list[tuple[Expr, Boolean]]] = [[] for _ in groups]
    extra: list[list[tuple[Expr, Boolean]]] = []
    for point in points:
        rule: dict[Basic, Basic] = {k: v for k, v in point.items()}
        try:
            at_point = _apply(solutions, ode, y, [c.replaced(rule) for c in conditions], timeout, cases)
            values = [_expr(s.rhs) for s in at_point if s.lhs == y and isinstance(s.rhs, Expr)]
            if len(values) != len(at_point):
                raise NotImplementedError("the conditions at %s give implicit solutions %s" % (point, at_point))
        except NotImplementedError:
            if point in complex_points:
                continue
            raise
        where = point_condition(point)
        for j in range(max(len(values), len(groups))):
            value = values[j] if j < len(values) else nan
            if j < len(groups):
                front[j].append((value, where))
            else:
                extra.append([(value, where), (nan, true)])
    out = list(plain)
    for j, group in enumerate(groups):
        pairs = front[j] + [(e, cond) for e, cond in group if not isinstance(cond, BooleanFalse)]
        if not isinstance(pairs[-1][1], BooleanTrue):
            pairs.append((nan, true))
        out.append(Eq(y, piecewise(*pairs)))
    for pairs in extra:
        out.append(Eq(y, piecewise(*pairs)))
    return out


def _definite_integrals(u: Expr, x: Symbol, conditions: Sequence[Condition]) -> Optional[Expr]:
    """``u`` with its indefinite integrals ``Integral(f(x), x)`` (left by
    the solver) written ``Integral(f(t), (t, x0, x))`` from the first
    point ``x0`` of the conditions where ``f`` is defined: the two differ
    by a constant, which the constants of the solution take up, and the
    definite integral is the same function wherever it is evaluated
    (the indefinite one is a function up to a constant only). The
    integral is evaluated when it has a closed form; ``None`` when no
    point fits."""
    rule = _definite_rule(u, x, conditions)
    if rule is None:
        return None
    return _expr(u._xreplace_evaluated(rule)) if rule else u


def _definite_rule(u: Expr, x: Symbol, conditions: Sequence[Condition]) -> Optional[dict[Basic, Basic]]:
    """The indefinite integrals of ``u`` with their definite integrals of
    :func:`_definite_integrals` (the same for the same integral in every
    component of the solution of a system); ``None`` when no point fits."""
    from sympy_extras.integrals.integral import Integral
    nodes = [n for n in preorder_traversal(u) if isinstance(n, Integral) and n.bounds is None and n.variable == x]
    rule: dict[Basic, Basic] = {}
    for node in nodes:
        base: Optional[Expr] = None
        for c in conditions:
            if c.point.has(oo, -oo, zoo) or undefined_at(node.function, {x: c.point}):
                continue
            base = c.point
            break
        if base is None:
            return None
        t = Dummy('t')
        definite = Integral(_expr(node.function._xreplace_evaluated({x: t})), t, base, x)
        done = attempt(definite.doit, _ZERO_SECONDS, native=True)
        rule[node] = done if isinstance(done, Expr) and not done.has(Integral) and not _undefined(done) \
            else definite
    return rule


def _equation(b: Basic) -> Eq:
    if not isinstance(b, Eq):
        raise TypeError("an equation is expected, got %s" % (b,))
    return b


def _relation_equation(relation: Expr, solution: Eq) -> Eq:
    """The relation ``relation = 0`` written as the solution it comes from
    (``Eq(F, G)`` with the constants substituted)."""
    lhs = solution.lhs
    rhs = _normal(lhs - relation)
    return Eq(lhs, rhs)


def _all_checked(values: Sequence[Expr], conditions: Sequence[Condition], x: Symbol,
                 parameters: Sequence[Symbol], constants: Sequence[Symbol]) -> bool:
    return all(_check_cases(v, conditions, x, parameters, constants) for v in values)


# ---------------------------------------------------------------------------
# systems

def system_conditions(ics: ConditionsLike, functions: Sequence[AppliedUndef]) -> list[tuple[int, Condition]]:
    """The conditions of ``ics`` on the functions of a system, written as
    SymPy's ``dsolve`` takes them (``{x(0): 1, y(t).diff(t).subs(t, 0): 0}``),
    with the index of their function; ``ValueError`` for a condition on
    none of them.

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.ivp import system_conditions
    >>> t = Symbol('t')
    >>> x, y = Function('x'), Function('y')
    >>> system_conditions({x(0): 1, y(t).diff(t).subs(t, 0): 2}, [x(t), y(t)])
    [(0, Condition(point=0, order=0, value=1)), (1, Condition(point=0, order=1, value=2))]
    """
    found: list[tuple[int, Condition]] = []
    for key, value in ics.items():
        for i, f in enumerate(functions):
            if not any(isinstance(a, AppliedUndef) and a.func == f.func for a in preorder_traversal(key)):
                continue
            found.append((i, initial_conditions({key: value}, f)[0]))
            break
        else:
            raise ValueError("%s is not a condition on %s" % (key, list(functions)))
    return found


def apply_system_conditions(families: Sequence[Sequence[Eq]], equations: Sequence[Expr],
                            functions: Sequence[AppliedUndef], ics: ConditionsLike,
                            timeout: Optional[float] = None, cases: bool = True) -> list[list[Eq]]:
    """The solutions of a system of ordinary differential equations which
    satisfy the conditions ``ics`` (SymPy's format, :func:`system_conditions`),
    from its families of solutions (those of
    :func:`~sympy_extras.solvers.ode_systems.solve_ode_system`, an
    ``Eq(f(x), ...)`` for each function): the constants of the families
    are solved for as in :func:`apply_conditions`, by linear algebra with
    the cases of the parameters for a family affine in its constants (the
    solutions of a linear system), by the native ``solve_system``
    otherwise. The indefinite integrals become definite integrals from the
    point of the first condition where they are defined, the same in every
    component. The constants which the conditions leave free are kept,
    renamed ``C1, C2, ...``.

    ``[]`` when no family satisfies the conditions (for a linear system a
    proof); ``NotImplementedError`` when they cannot be applied (a family
    given by relations, a limit not found) or a result fails the check of
    the conditions.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol, symbols
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.solvers.ivp import apply_system_conditions
    >>> t, C1, C2 = symbols('t C1 C2')
    >>> x, y = Function('x')(t), Function('y')(t)
    >>> family = [Eq(x, C1*cos(t) - C2*sin(t)), Eq(y, C1*sin(t) + C2*cos(t))]
    >>> apply_system_conditions([family], [x.diff(t) + y, y.diff(t) - x], [x, y], {x.func(0): 1})
    [[Eq(x(t), -C1*sin(t) + cos(t)), Eq(y(t), C1*cos(t) + sin(t))]]
    """
    x = _variable(functions[0])
    indexed = system_conditions(ics, functions)
    if not indexed:
        return [list(f) for f in families]
    sided = _with_sides([c for _, c in indexed])
    indexed = [(i, c) for (i, _), c in zip(indexed, sided)]
    if not families:
        raise NotImplementedError("no solution of the system was found to apply the conditions to")
    in_equations: set[Symbol] = set()
    for e in equations:
        in_equations |= {s for s in e.free_symbols if isinstance(s, Symbol)}
    in_equations -= {x}
    in_conditions: set[Symbol] = set()
    for _, c in indexed:
        in_conditions |= {s for s in c.point.free_symbols | c.value.free_symbols if isinstance(s, Symbol)}
    # (a symbol of the conditions named as a constant, C1, is kept apart while the constants are solved for)
    aside: dict[Basic, Basic] = {}
    for s in sorted(in_conditions - in_equations, key=lambda s: s.name):
        if not isinstance(s, Dummy) and is_constant_name(s.name):
            aside[s] = Dummy(s.name)
    if aside:
        back: dict[Basic, Basic] = {v: k for k, v in aside.items()}
        renamed_ics: dict[Basic, ExprLike] = {}
        for key, value in ics.items():
            renamed_ics[key._xreplace_evaluated(aside)] = _expr(to_expr(value)._xreplace_evaluated(aside))
        kept = apply_system_conditions(families, equations, functions, renamed_ics, timeout, cases)
        return [[_equation(s._xreplace_evaluated(back)) for s in family] for family in kept]
    given = in_equations | in_conditions
    taken = {s.name for s in given} | {x.name}
    parameters = sorted(given, key=lambda s: s.name)
    conditions = [c for _, c in indexed]
    found: list[list[Eq]] = []
    for family in families:
        if len(family) != len(functions) or any(
                s.lhs != f or any(_has_function(s.rhs, g) for g in functions) for s, f in zip(family, functions)):
            raise NotImplementedError("the conditions cannot be applied to the relations %s" % (list(family),))
        components = [_expr(s.rhs) for s in family]
        constants: list[Symbol] = []
        for u in components:
            constants += [c for c in _constants(u, given) if c not in constants]
        constants.sort(key=lambda c: int(c.name[1:]))
        rule: dict[Basic, Basic] = {}
        for u in components:
            more = _definite_rule(u, x, conditions)
            if more is None:
                raise NotImplementedError("the conditions %s could not be applied to %s" % (conditions, list(family)))
            rule.update(more)
        components = [_expr(u._xreplace_evaluated(rule)) for u in components]
        for values in _system_cases(components, constants, indexed, x, parameters, cases, timeout):
            members = [Eq(f, v) for f, v in zip(functions, values)]
            for (i, c) in indexed:
                if not _check_cases(values[i], [c], x, parameters, constants):
                    raise NotImplementedError("a solution of the conditions failed the check: %s" % (members,))
            if members not in found:
                found.append(members)
    return [_renumbered_family(family, taken) for family in found]


def _system_cases(components: list[Expr], constants: list[Symbol], indexed: list[tuple[int, Condition]],
                  x: Symbol, parameters: list[Symbol], cases: bool, seconds: Optional[float]) -> list[list[Expr]]:
    """The members of the family ``components`` which satisfy the
    conditions: one family with the cases of the parameters (the same in
    every component) when it is affine in the constants, several
    otherwise; ``NotImplementedError`` when the conditions are not
    applied."""
    # (the linear systems write the cases of the parameters in the factors of the fundamental matrix)
    branch_lists = [_parameter_branches(_folded(u), x, constants) for u in components]
    # (the cases of the parameters are those of the components which have them, the same in each)
    signatures = {tuple(c for _, c in branches) for branches in branch_lists if len(branches) > 1}
    if len(signatures) > 1:
        raise NotImplementedError("the components of the family have different cases of the parameters")
    signature: tuple[Boolean, ...] = signatures.pop() if signatures else (true,)
    branches: list[tuple[list[Expr], Boolean]] = [
        ([b[k][0] if len(b) > 1 else b[0][0] for b in branch_lists], condition)
        for k, condition in enumerate(signature)]
    pairs: list[list[tuple[Expr, Boolean]]] = [[] for _ in components]
    earlier: list[Boolean] = []
    for values, branch_condition in branches:
        parts = [_affine_parts(v, constants) for v in values]
        if any(p is None for p in parts):
            if len(branches) > 1:
                raise NotImplementedError("a family with cases which is not affine in its constants")
            return _system_members(values, constants, indexed, x, seconds)
        applied: list[tuple[Sequence[Expr], Condition]] = []
        for i, c in indexed:
            part = parts[i]
            assert part is not None
            applied.append((part, c))
        # (with the cases of symbolic exponents and rates: X' = -a*X with X(oo) = 0 raised)
        alternatives = _condition_alternatives(applied, x, cases)
        if alternatives is None:
            for (component_parts, c), (i, _) in zip(applied, indexed):
                if _condition_rows(component_parts, c, x) is None:
                    raise NotImplementedError("the condition %s could not be applied to %s" % (c, values[i]))
            raise NotImplementedError("the conditions %s could not be applied to %s" % ([c for _, c in indexed], values))
        for index, (exponent_case, rows) in enumerate(alternatives):
            last = index == len(alternatives) - 1
            for assignment, condition in _linear_cases(rows, constants, parameters, cases, seconds):
                if _shadowed(condition, earlier):
                    continue
                where = and_(branch_condition, condition) if last else and_(branch_condition, exponent_case, condition)
                if isinstance(where, BooleanFalse) or _impossible(where):
                    continue
                for i, v in enumerate(values):
                    if assignment is None:
                        pairs[i].append((nan, where))
                        continue
                    substituted: dict[Basic, Basic] = {c: w for c, w in assignment.items()}
                    value = _normal_component(_expr(v._xreplace_evaluated(substituted)), constants)
                    if not last:
                        value = _at_points_of(value, exponent_case)
                    pairs[i].append((value, where))
        earlier.append(branch_condition)
    combined = [_combined(p) for p in pairs]
    if any(c is None for c in combined):
        return []
    return [[c for c in combined if c is not None]]


def _folded(u: Expr) -> Expr:
    """``u`` with its ``Piecewise`` factors made one ``Piecewise``."""
    from sympy_extras.functions.elementary.piecewise import piecewise_fold
    if not u.has(Piecewise):
        return u
    folded = attempt(lambda: piecewise_fold(u), _SIMPLIFY_SECONDS, native=True)
    return folded if isinstance(folded, Expr) else u


def _system_members(values: list[Expr], constants: list[Symbol], indexed: list[tuple[int, Condition]], x: Symbol,
                    seconds: Optional[float]) -> list[list[Expr]]:
    """The members of a family not affine in its constants which satisfy
    the conditions, by the native ``solve_system``."""
    equations: list[Expr] = []
    for i, c in indexed:
        at = _at(_derivative(values[i], x, c.order), x, c.point)
        if at is None:
            raise NotImplementedError("the condition %s could not be applied to %s" % (c, values[i]))
        equations.append(at - c.value)
    if not constants:
        return [values] if all(_is_zero(e) for e in equations) else []
    solved = _solved_constants(equations, constants, seconds)
    if solved is None:
        raise NotImplementedError("the conditions could not be solved for the constants of %s" % (values,))
    out: list[list[Expr]] = []
    for assignment in solved:
        if any(_undefined(v) or v.has(Piecewise) for v in assignment.values()):
            continue
        rule: dict[Basic, Basic] = {c: v for c, v in assignment.items()}
        member = [_expr(v._xreplace_evaluated(rule)) for v in values]
        if any(_undefined(m) for m in member):
            continue
        symbols = sorted({s for m in member for s in m.free_symbols if isinstance(s, Symbol) and s != x},
                         key=lambda s: s.name)
        sample = _sample(symbols, 5)
        if any(_holds(member[i], c, x, sample) is False for i, c in indexed):
            continue
        if member not in out:
            out.append(member)
    return out


def _normal_component(u: Expr, constants: Sequence[Symbol]) -> Expr:
    """A component of the solution of a system with the coefficient of each
    constant in lowest terms (no factor dropped: the constants are shared
    by the components)."""
    parts = _affine_parts(u, constants)
    if parts is None:
        return u
    total: Expr = _ZERO
    for j, p in enumerate(parts):
        if p == 0:
            continue
        q = _normal(p)
        total = total + (q if j == 0 else constants[j - 1]*q)
    return total


def _renumbered_family(family: list[Eq], taken: set[str]) -> list[Eq]:
    """The constants of a family named ``C1, C2, ...`` in the order of their
    indices, skipping the names of the problem, the same in every
    component."""
    constants: list[Symbol] = []
    for s in family:
        constants += [c for c in _constants_in(s, taken) if c not in constants]
    constants.sort(key=lambda c: int(c.name[1:]))
    rule: dict[Basic, Basic] = {}
    index = 1
    for c in constants:
        while 'C%d' % index in taken:
            index += 1
        rule[c] = Symbol('C%d' % index)
        index += 1
    return [_equation(s._xreplace_evaluated(rule)) for s in family]
