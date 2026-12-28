"""The SymPy face of the systems of ordinary differential equations
(:mod:`sympy_extras.solvers.ode_systems`): :func:`solve_ode_system`,
:func:`check_ode_system` and :func:`polynomial_first_integrals` take and
return SymPy objects, converted by :mod:`sympy_extras.interop` around the
native functions.

Examples
========

>>> from sympy import Eq, Function, symbols
>>> from sympy_extras.solvers.ode_systems_sympy import solve_ode_system
>>> t = symbols('t')
>>> x, y = Function('x')(t), Function('y')(t)
>>> solve_ode_system([Eq(x.diff(t), y), Eq(y.diff(t), x)], [x, y])
[[Eq(x(t), C1*exp(-t) + C2*exp(t)), Eq(y(t), -C1*exp(-t) + C2*exp(t))]]
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from sympy.core.basic import Basic
from sympy.core.expr import Expr
from sympy.core.function import AppliedUndef
from sympy.core.relational import Eq
from sympy.core.symbol import Symbol

from sympy_extras._typing_sympy import ExprLike, as_expr
from sympy_extras.core.relational import Eq as CoreEq
from sympy_extras.interop import to_sympy

from . import ode_systems as native
from .lie_sympy import Equation, _core_equation, _core_expr, _core_function, _core_symbol, _sympy_expr
from .ode_sympy import _core_basic

__all__ = ['solve_ode_system', 'check_ode_system', 'polynomial_first_integrals']

#: the default ``timeout`` argument: the value of
#: :data:`sympy_extras.settings.settings.timeout` at call time
DEFAULT_TIMEOUT = native.DEFAULT_TIMEOUT


def _sympy_eq(e: CoreEq) -> Eq:
    converted = to_sympy(e)
    if not isinstance(converted, Eq):
        raise TypeError("expected an equation, got %s" % (converted,))
    return converted


def _core_family(family: Sequence[Eq]) -> list[CoreEq]:
    found: list[CoreEq] = []
    for s in family:
        converted = _core_equation(s)
        if not isinstance(converted, CoreEq):
            raise TypeError("an equation is expected, got %s" % (s,))
        found.append(converted)
    return found


def solve_ode_system(equations: Sequence[Equation], functions: Optional[Sequence[AppliedUndef]] = None,
                     timeout: Optional[float] = DEFAULT_TIMEOUT, special_values: bool = True,
                     ics: Optional[Mapping[Basic, ExprLike]] = None) -> list[list[Eq]]:
    """The families of solutions of a system of ordinary differential
    equations (:func:`sympy_extras.solvers.ode_systems.solve_ode_system` on
    SymPy objects).

    Examples
    ========

    >>> from sympy import Eq, Function, sin, symbols
    >>> from sympy_extras.solvers.ode_systems_sympy import solve_ode_system
    >>> t = symbols('t')
    >>> x, y = Function('x')(t), Function('y')(t)
    >>> solve_ode_system([Eq(x.diff(t), y), Eq(x, sin(t))], [x, y])
    [[Eq(x(t), sin(t)), Eq(y(t), cos(t))]]
    >>> solve_ode_system([Eq(x.diff(t), y), Eq(y.diff(t), -x)], [x, y], ics={x.subs(t, 0): 1, y.subs(t, 0): 0})
    [[Eq(x(t), cos(t)), Eq(y(t), -sin(t))]]
    """
    core_functions = None if functions is None else [_core_function(f) for f in functions]
    conditions = None if ics is None else {_core_basic(key): _core_expr(as_expr(value)) for key, value in ics.items()}
    found = native.solve_ode_system([_core_equation(e) for e in equations], core_functions, timeout,
                                    special_values, conditions)
    return [[_sympy_eq(s) for s in family] for family in found]


def check_ode_system(equations: Sequence[Equation], family: Sequence[Eq],
                     functions: Optional[Sequence[AppliedUndef]] = None) -> Optional[bool]:
    """Whether the explicit ``family`` solves the system
    (:func:`sympy_extras.solvers.ode_systems.check_ode_system` on SymPy
    objects).

    Examples
    ========

    >>> from sympy import Eq, Function, exp, symbols
    >>> from sympy_extras.solvers.ode_systems_sympy import check_ode_system
    >>> t, C1 = symbols('t C1')
    >>> x = Function('x')(t)
    >>> check_ode_system([Eq(x.diff(t), x)], [Eq(x, C1*exp(t))])
    True
    """
    core_functions = None if functions is None else [_core_function(f) for f in functions]
    return native.check_ode_system([_core_equation(e) for e in equations], _core_family(family), core_functions)


def polynomial_first_integrals(field: Sequence[Expr], variables: Sequence[Symbol], degree: int) -> list[Expr]:
    """A basis of the polynomial first integrals of the autonomous system
    ``variables' = field`` (:func:`sympy_extras.solvers.ode_systems.polynomial_first_integrals`
    on SymPy objects).

    Examples
    ========

    >>> from sympy import symbols
    >>> from sympy_extras.solvers.ode_systems_sympy import polynomial_first_integrals
    >>> x, y = symbols('x y')
    >>> polynomial_first_integrals([y, -x], [x, y], 2)
    [x**2 + y**2]
    """
    found = native.polynomial_first_integrals([_core_expr(e) for e in field], [_core_symbol(v) for v in variables],
                                              degree)
    return [_sympy_expr(e) for e in found]
