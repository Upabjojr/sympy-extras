"""The SymPy face of the Cauchy principal values
(:mod:`sympy_extras.integrals.principalvalues`).

The functions convert their arguments by :mod:`sympy_extras.interop`, run
the native code and convert the results back (the values of
:mod:`.conditions_sympy`). Nothing of the module stays on SymPy.

Examples
========

>>> from sympy import symbols, cos, oo
>>> from sympy_extras.integrals.principalvalues_sympy import cauchy_principal_value
>>> x = symbols('x')
>>> a, b = symbols('a b', positive=True)
>>> cauchy_principal_value(1/x, x, -1, 2)
ConditionalValue(log(2))
>>> cauchy_principal_value(cos(a*x)/(b**2 - x**2), x, -oo, oo)
ConditionalValue(pi*sin(a*b)/b)
"""
from __future__ import annotations

from typing import Optional

from sympy.core.basic import Basic
from sympy.core.symbol import Symbol

from sympy_extras._numeric_sympy import core_expr
from sympy_extras._typing_sympy import ExprLike, as_expr
from sympy_extras.assumptions.ask_sympy import Assumptions, core_assumptions
from sympy_extras.core.symbol import Symbol as CoreSymbol
from sympy_extras.interop import from_sympy

from . import principalvalues as native
from .conditions import ConditionalValue as CoreConditionalValue
from .conditions_sympy import ConditionalValue

__all__ = ['cauchy_principal_value', 'rational_principal_value', 'fourier_principal_value',
           'symmetric_principal_value', 'keyhole_principal_value']


def _core_symbol(s: Basic) -> CoreSymbol:
    converted = from_sympy(s)
    if not isinstance(converted, CoreSymbol):
        raise TypeError("%s is not a symbol" % (s,))
    return converted


def _conditional(v: Optional[CoreConditionalValue]) -> Optional[ConditionalValue]:
    return None if v is None else ConditionalValue.from_core(v)


def cauchy_principal_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                           assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """:func:`sympy_extras.integrals.principalvalues.cauchy_principal_value`
    on SymPy objects: Cauchy's principal value of ``Integral(f, (x, a,
    b))``, the symmetric limit at the poles inside the range and at
    infinity.

    >>> from sympy import symbols, sin, oo
    >>> from sympy_extras.integrals.principalvalues_sympy import cauchy_principal_value
    >>> x = symbols('x')
    >>> cauchy_principal_value(sin(x)**2/x, x, -oo, oo)
    ConditionalValue(0)
    """
    return _conditional(native.cauchy_principal_value(core_expr(as_expr(f)), _core_symbol(x), core_expr(as_expr(a)),
                                                      core_expr(as_expr(b)), core_assumptions(assumptions)))


def rational_principal_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                             assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """:func:`sympy_extras.integrals.principalvalues.rational_principal_value`
    on SymPy objects: the principal value of the integral of a rational
    function.

    >>> from sympy import symbols, oo
    >>> from sympy_extras.integrals.principalvalues_sympy import rational_principal_value
    >>> x, a = symbols('x a')
    >>> rational_principal_value(1/(x - a), x, a - 1, a + 1)
    ConditionalValue(0)
    """
    return _conditional(native.rational_principal_value(core_expr(as_expr(f)), _core_symbol(x),
                                                        core_expr(as_expr(a)), core_expr(as_expr(b)),
                                                        core_assumptions(assumptions)))


def fourier_principal_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                            assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """:func:`sympy_extras.integrals.principalvalues.fourier_principal_value`
    on SymPy objects: the principal value of the integral of a sum of
    rational functions times exponentials ``exp(I*k*x)`` over the real
    line, or of an even one over ``(0, oo)``.

    >>> from sympy import symbols, exp, sin, oo, I
    >>> from sympy_extras.integrals.principalvalues_sympy import fourier_principal_value
    >>> x = symbols('x')
    >>> fourier_principal_value(exp(I*x)*sin(x)/x, x, -oo, oo)
    ConditionalValue(pi/2)
    """
    return _conditional(native.fourier_principal_value(core_expr(as_expr(f)), _core_symbol(x),
                                                       core_expr(as_expr(a)), core_expr(as_expr(b)),
                                                       core_assumptions(assumptions)))


def symmetric_principal_value(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """:func:`sympy_extras.integrals.principalvalues.symmetric_principal_value`
    on SymPy objects: the principal value over the real line from an
    antiderivative.

    >>> from sympy import symbols, tanh
    >>> from sympy_extras.integrals.principalvalues_sympy import symmetric_principal_value
    >>> x = symbols('x')
    >>> symmetric_principal_value(tanh(x), x)
    ConditionalValue(0)
    """
    return _conditional(native.symmetric_principal_value(core_expr(as_expr(f)), _core_symbol(x),
                                                         core_assumptions(assumptions)))


def keyhole_principal_value(f: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """:func:`sympy_extras.integrals.principalvalues.keyhole_principal_value`
    on SymPy objects: the principal value of the integral of ``x**s*R(x)``
    over ``(0, oo)`` with simple poles on the positive axis.

    >>> from sympy import symbols
    >>> from sympy_extras.integrals.principalvalues_sympy import keyhole_principal_value
    >>> x, s = symbols('x s')
    >>> keyhole_principal_value(x**s/(1 - x), x)
    ConditionalValue(pi/tan(pi*s), (re(s) > -1) & (re(s) < 0))
    """
    return _conditional(native.keyhole_principal_value(core_expr(as_expr(f)), _core_symbol(x),
                                                       core_assumptions(assumptions)))
