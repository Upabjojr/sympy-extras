r"""Recurrence equations: SymPy's ``rsolve`` and beyond.

:func:`rsolve` takes a recurrence in ``y(n + i)`` as SymPy's ``rsolve``
does and solves it by the first method which applies:

* a **linear** recurrence with rational (or ``c**n``) coefficients:
  :func:`~sympy_extras.solvers.recurr.rsolve_linear` (polynomial,
  hypergeometric and d'Alembertian solutions, cases for the parameters);
* the **nonlinear** methods of
  :mod:`~sympy_extras.solvers.nonlinear_recurrences`
  (:func:`~sympy_extras.solvers.nonlinear_recurrences.rsolve_nonlinear`):
  periodic autonomous recurrences (a ``Piecewise`` in ``Mod(n, p)``),
  **multiplicative** ones ``y(n + m) = c(n)*y(n)**e_0*...*y(n + m -
  1)**e_(m-1)`` (:func:`rsolve_multiplicative`, the exponents by linear
  recurrences, no logarithm taken), **Riccati** ones ``y(n + 1) =
  (a*y(n) + b)/(c*y(n) + d)``, the coefficients functions of ``n``
  (:func:`rsolve_riccati`, by a linear recurrence of the first or the
  second order), and autonomous maps ``y(n + 1) = f(y(n))`` conjugate to
  powers or Chebyshev polynomials
  (:func:`~sympy_extras.solvers.nonlinear_recurrences.rsolve_map`).

:func:`rsolve_system` solves the systems of linear recurrences with
coefficients rational in ``n`` (the right-hand sides sums of hypergeometric
terms) by :mod:`sympy_extras.solvers.recurrence_systems`: a singular
leading matrix is made regular by the shuffle algorithm, each component
satisfies a scalar recurrence found with a cyclic vector, solved by
``rsolve_linear`` from initial values computed by running the system from
``X(0)``, so that the constants of the components agree.

Behaviour decisions (also in ``docs/conventions.md``):

* without initial values the free values are the constants ``C0, C1,
  ...``: the values ``y(0), ..., y(m - 1)`` of a nonlinear recurrence
  (those of :mod:`~sympy_extras.solvers.nonlinear_recurrences`), the components of ``X(0)`` (the values
  ``y_j(0), ..., y_j(m_j - 1)`` in the order of the functions) which no
  constraint of a system determines; ``init`` takes a dictionary ``{y(0): ...}`` or ``{0: ...}``, or a
  list of the first values;
* the nonlinear recurrences hold for ``n >= 0`` with their least shift
  ``y(n)`` (a negative least shift moves the index up, as for the linear
  ones); a least shift above ``y(n)`` gives ``None``;
* ``None`` when no method applies or the linear recurrence met is not
  solved (as SymPy's ``rsolve``), never a partial answer.

Examples
========

>>> from sympy_extras.core import Function, Symbol, Eq
>>> from sympy_extras.solvers.rsolve import rsolve, rsolve_system
>>> n = Symbol('n')
>>> y, z = Function('y'), Function('z')
>>> rsolve(y(n + 2) - y(n + 1) - y(n), y(n), {y(0): 0, y(1): 1})
-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5
>>> rsolve(Eq(y(n + 1), 3*y(n)**2), y(n), {y(0): 2})
2**(2**n)*3**(2**n - 1)
>>> rsolve(Eq(y(n + 1), y(n)/(y(n) + 1)), y(n), {y(0): 1})
1/(n + 1)
>>> rsolve_system([Eq(y(n + 1), y(n) + z(n)), Eq(z(n + 1), z(n))], [y(n), z(n)], {y(0): 0, z(0): 1})
{y(n): n, z(n): 1}
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Optional, Sequence, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.function import AppliedUndef, diff, expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.rationaltools import together
from sympy_extras.simplify.radsimp import denom, numer
from sympy_extras.solvers.recurr import rsolve_linear
from sympy_extras.solvers.nonlinear_recurrences import rsolve_multiplicative, rsolve_nonlinear, rsolve_riccati
from sympy_extras.solvers.recurrence_systems import rsolve_bivariate, rsolve_linear_system

__all__ = ['rsolve', 'rsolve_multiplicative', 'rsolve_riccati', 'rsolve_system']

#: the initial values as given: ``{y(0): ...}``, ``{0: ...}`` or a list
InitLike = Union[Mapping[AppliedUndef, Union[Expr, int]], Mapping[int, Union[Expr, int]], Sequence[Union[Expr, int]]]
Equation = Union[Expr, Eq]


def _difference(equation: Equation) -> Expr:
    return add(equation.lhs, mul(Integer(-1), equation.rhs)) if isinstance(equation, Eq) else equation


def _index(y: AppliedUndef) -> Symbol:
    argument = y.args[0] if len(y.args) == 1 else None
    if not isinstance(argument, Symbol):
        raise ValueError("%s is not a function of one symbol" % (y,))
    return argument


def _shifts(expr: Expr, y: AppliedUndef, n: Symbol) -> list[int]:
    """The shifts ``i`` of the applications ``y(n + i)`` in ``expr``."""
    shifts: list[int] = []
    for t in expr.atoms(AppliedUndef):
        if isinstance(t, AppliedUndef) and t.func == y.func:
            point = t.args[0] if len(t.args) == 1 else None
            offset = expand(point - n) if isinstance(point, Expr) else None
            if not isinstance(offset, Integer):
                raise ValueError("%s is not a shift of %s by an integer" % (t, y))
            shifts.append(offset.p)
    if not shifts:
        raise ValueError("no %s in the equation" % (y,))
    return sorted(set(shifts))


def _init_values(init: Optional[InitLike], y: AppliedUndef) -> dict[int, Expr]:
    """The initial values by index."""
    values: dict[int, Expr] = {}
    if init is None:
        return values
    if isinstance(init, Mapping):
        for key, value in init.items():
            if isinstance(key, int):
                values[key] = to_expr(value)
                continue
            point = key.args[0] if isinstance(key, AppliedUndef) and len(key.args) == 1 else None
            if not isinstance(key, AppliedUndef) or key.func != y.func or not isinstance(point, Integer):
                raise ValueError("%s is not a value of %s at an integer" % (key, y))
            values[point.p] = to_expr(value)
        return values
    for i, value in enumerate(init):
        values[i] = to_expr(value)
    return values


def _at(y: AppliedUndef, point: Expr) -> AppliedUndef:
    """The application of the function of ``y`` at ``point``."""
    value = y.func(point)
    if not isinstance(value, AppliedUndef):
        raise TypeError('%s is not an undefined function' % (y.func,))
    return value


@evaluating
def rsolve(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of a recurrence in ``y(n + i)`` (SymPy's ``rsolve``):
    linear (:func:`~sympy_extras.solvers.recurr.rsolve_linear`) or
    nonlinear
    (:func:`~sympy_extras.solvers.nonlinear_recurrences.rsolve_nonlinear`:
    periodic, multiplicative, Riccati, conjugate maps); ``None`` when none
    of them solves it. A function of two indices ``a(n, k)`` with constant
    coefficients goes to
    :func:`~sympy_extras.solvers.recurrence_systems.rsolve_bivariate`,
    ``init`` giving its boundary values.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.rsolve import rsolve
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve(y(n + 1) - 2*y(n) - 1, y(n), [0])
    2**n - 1
    >>> rsolve(y(n + 2) - y(n + 1)*y(n), y(n), {0: 1, 1: 2})
    2**(-sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5)
    """
    if len(y.args) == 2:
        # task RC: recurrences in two indices, init the boundary values
        boundary = {key: value for key, value in (init.items() if isinstance(init, Mapping) else [])
                    if isinstance(key, AppliedUndef)}
        if init is not None and len(boundary) != len(init):
            raise ValueError('the boundary values of %s are given as {%s(0, k): ...}' % (y, y.func))
        return rsolve_bivariate(equation, y, boundary)
    values = _init_values(init, y)
    expr = _difference(equation)
    if _is_linear(expr, y):
        start: dict[AppliedUndef, Union[Expr, int]] = {_at(y, Integer(k)): v for k, v in values.items()}
        return rsolve_linear(expr, y, start or None)
    # task RB: the nonlinear methods (periodic, multiplicative, Riccati, conjugate maps)
    return rsolve_nonlinear(expr, y, values)


def _unknowns(expr: Expr, y: AppliedUndef, n: Symbol, shifts: Sequence[int]) -> tuple[Expr, list[Dummy]]:
    """``expr`` with ``y(n + s)`` replaced by dummies, one for each shift."""
    unknowns = [Dummy('u%d' % i) for i in range(len(shifts))]
    replaced = to_expr(expr.subs({y.func(add(n, Integer(s))): u for s, u in zip(shifts, unknowns)}))
    return replaced, unknowns


def _is_linear(expr: Expr, y: AppliedUndef) -> bool:
    """Whether ``expr`` is linear in the applications of ``y`` (after its
    denominators free of them are cleared)."""
    n = _index(y)
    shifts = _shifts(expr, y, n)
    replaced, unknowns = _unknowns(expr, y, n, shifts)
    if any(denom(together(replaced)).has(u) for u in unknowns):
        return False
    # linear: no unknown left in the first derivatives; no Poly over the
    # coefficients (the bug, sympy/sympy#32025 RH1: Poly of Gaussian
    # coefficients raised CoercionFailed, ZZ_I not ported, so that
    # y(n + 2) - 2*(1 + I)*y(n + 1) + 2*I*y(n) was taken for nonlinear: None)
    numerator = numer(together(replaced))
    if not numerator.is_polynomial(*unknowns):
        return False
    return all(not diff(numerator, u).has(*unknowns) for u in unknowns)




def rsolve_system(equations: Sequence[Equation], functions: Sequence[AppliedUndef],
                  init: Optional[Mapping[AppliedUndef, Union[Expr, int]]] = None) -> Optional[dict[AppliedUndef, Expr]]:
    """The solution of a system of linear recurrences in the functions
    ``y_j(n)`` (as many equations as functions), with coefficients
    rational in ``n`` and right-hand sides sums of hypergeometric terms:
    a dictionary ``{y_j(n): solution}``, the free values ``C0, C1, ...``
    (see the module docstring), cases for the values of the parameters at
    which the structure of the system changes; ``None`` when the system
    is not of this form or a component is not solved. It is
    :func:`~sympy_extras.solvers.recurrence_systems.rsolve_linear_system`
    (task RC: the shuffle of a singular leading matrix, uncoupling by
    cyclic vectors).

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.rsolve import rsolve_system
    >>> n = Symbol('n')
    >>> x, y = Function('x'), Function('y')
    >>> s = rsolve_system([Eq(x(n + 1), x(n) + 2*y(n)), Eq(y(n + 1), 2*x(n) + y(n))], [x(n), y(n)],
    ...                   {x(0): 1, y(0): 0})
    >>> s[x(n)], s[y(n)]
    ((-1)**n/2 + 3**n/2, -(-1)**n/2 + 3**n/2)
    >>> s = rsolve_system([Eq(x(n + 1), (n + 1)*x(n) + y(n)), Eq(y(n + 1), (n + 1)*y(n))], [x(n), y(n)],
    ...                   {x(0): 0, y(0): 1})
    >>> s[x(n)], s[y(n)]
    (factorial(n)*harmonic(n), factorial(n))
    """
    return rsolve_linear_system(equations, functions, init)
