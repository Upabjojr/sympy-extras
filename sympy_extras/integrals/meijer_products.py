"""Antiderivatives of sums and products of G-functions.

:func:`~sympy_extras.integrals.meijerint.meijerint_indefinite` integrates
one term ``C*x**s*G(a*x**b)`` (a G-function times a power) by the
indefinite integral of a G-function [R]_ (section 5). Two kinds of
integrands are not of that form:

* a polynomial times G-functions, ``(x**2 + 1)*besselj(0, x)``, and a sum:
  multiplied out (:func:`expanded_terms`), the terms are each of that form
  (products of sines and cosines first written as sums, as
  ``sin(2*x)/(2*x)`` for ``sin(x)*cos(x)/x``);
* a product of two G-functions, ``x*exp(-x**2)*erf(x)``: its antiderivative
  is the integral of ``G_1(t)*G_2(t)`` times the G-function
  ``H(1 - t/x)`` of ``t/x`` over ``(0, oo)``, a product of three
  G-functions, which has no closed form in general (it is a G-function of
  two variables). :func:`integrate_by_parts` takes the products with a
  factor ``h`` whose derivative is a G-function times a power, a function
  defined as the integral of one (``erf``, ``erfc``, ``erfi``, ``Si``,
  ``Ci``, ``Shi``, ``Chi``, ``Ei``, ``li``, ``expint(1, u)``, the
  incomplete gamma functions, the Fresnel integrals, ``log``, the inverse
  trigonometric and hyperbolic functions) or a power of one:

  .. math::

      \\int g h \\, dx = G h - \\int G h' \\, dx, \\qquad G = \\int g \\, dx,

  where ``G*h'`` is again a product, often one G-function
  (``exp(-x**2)*exp(-x**2) = exp(-2*x**2)``), or the integrand ``f`` times
  a constant ``lambda`` plus such terms: then ``(1 + lambda)*int(f) = G*h
  - int(rest)`` (``exp(-x**2)*erf(x)`` gives ``sqrt(pi)*erf(x)**2/4``,
  ``lambda = 1``). The method is applied again to ``G*h'``, a bounded
  number of times (``erf(x)**2`` needs two).

Each antiderivative found this way is an identity of differentials once
``G`` and the integral of ``G*h'`` are antiderivatives, which the caller
checks; its condition is the conjunction of theirs.

The module works on the objects of the core and imports no SymPy.

References
==========

.. [R] K. B. Roach, *Meijer G function representations*, in ISSAC '97,
   pp. 205-211, ACM, 1997.
"""
from __future__ import annotations

from typing import Callable, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer
from sympy_extras.core.power import Pow
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Asinh, Atanh
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Asin, Atan, Cos, Sin
from sympy_extras.functions.special.error_functions import (ChiNode, CiNode, EiNode, Erf, Erfc, Erfi, Expint,
                                                            FresnelC, FresnelS, LiNode, ShiNode, SiNode)
from sympy_extras.functions.special.gamma_functions import LowerGamma, UpperGamma
from sympy_extras.simplify.fu import sincos_to_sum
from sympy_extras.simplify.powsimp import powsimp

from .meijer_branches import tidy

__all__ = ['ConditionalExpr', 'expanded_terms', 'power_antiderivative', 'integrate_by_parts']

#: a value and the condition under which it holds
ConditionalExpr = tuple[Expr, Boolean]
#: the integrator of the remaining parts
Integrator = Callable[[Expr], Optional[ConditionalExpr]]

ONE = Integer(1)

#: the functions whose derivative is a G-function times a power (of the derivative of their argument)
_INTEGRALS: tuple[type[Basic], ...] = (Erf, Erfc, Erfi, FresnelS, FresnelC, SiNode, CiNode, ShiNode, ChiNode, EiNode,
                                       LiNode, Expint, LowerGamma, UpperGamma, Log, Atan, Acot, Asin, Acos, Asinh,
                                       Acosh, Atanh, Acoth)


def _as_expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def expanded_terms(f: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The terms of ``f`` multiplied out (the products and the positive
    integer powers of sums, the products of sines and cosines written as
    sums), when there are two or more; ``None`` otherwise.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import besselj, sin, cos
    >>> from sympy_extras.integrals.meijer_products import expanded_terms
    >>> x = symbols('x')
    >>> expanded_terms((x**2 + 1)*besselj(0, x), x)
    [besselj(0, x), x**2*besselj(0, x)]
    >>> expanded_terms(sin(x)*cos(x)/x, x)
    [sin(2*x)/(2*x)]
    """
    e = f
    if sum(1 for factor in Mul.make_args(e) if isinstance(factor, (Sin, Cos))
           or (isinstance(factor, Pow) and isinstance(factor.base, (Sin, Cos)))) > 1:
        e = sincos_to_sum(e)
    terms: list[Expr] = []
    for term in Add.make_args(e):
        factors: list[Expr] = []
        for factor in Mul.make_args(term):
            if isinstance(factor, Pow) and isinstance(factor.base, Add) and isinstance(factor.exp, Integer) \
                    and factor.exp > 0:
                factor = expand(factor, deep=False, power_base=False, power_exp=False, log=False)
            factors.append(factor)
        product = expand(mul(*factors), deep=False, power_base=False, power_exp=False, log=False)
        terms.extend(t for t in Add.make_args(product) if t != 0)
    e = add(*terms)
    if len(terms) < 2 and e == f:
        return None
    return sorted(terms, key=default_sort_key, reverse=True)


def power_antiderivative(g: Expr, x: Symbol) -> Optional[Expr]:
    """The antiderivative ``c*x**(a + 1)/(a + 1)`` of a monomial ``g =
    c*x**a`` (``c*log(x)`` for ``a = -1``), with ``a`` free of ``x``; for a
    symbolic ``a`` the generic form, undefined at ``a = -1`` (the callers
    give that value its case); ``None`` when ``g`` is not a monomial.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.meijer_products import power_antiderivative
    >>> x, a = symbols('x a')
    >>> power_antiderivative(3*x**a, x), power_antiderivative(2/x, x)
    (3*x**(a + 1)/(a + 1), 2*log(x))
    """
    c, rest = g.as_independent(x, as_Add=False)
    if rest == 1:
        return c * x
    if rest == x:
        a: Expr = ONE
    elif isinstance(rest, Pow) and rest.base == x and not rest.exp.has(x):
        a = rest.exp
    else:
        return None
    if a == -1:
        return c * log(x)
    return c * x**(a + 1) / (a + 1)


def _parts(f: Expr, x: Symbol) -> list[Expr]:
    """The factors ``h`` of ``f`` to be differentiated: a function of
    :data:`_INTEGRALS` of an argument with ``x`` (its other arguments
    free of ``x``, the order of ``expint`` an integer), or a positive
    integer power of one."""
    found: list[Expr] = []
    for factor in Mul.make_args(f):
        base, exponent = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, ONE)
        if not (isinstance(exponent, Integer) and exponent > 0 and isinstance(base, _INTEGRALS)):
            continue
        arguments = [_as_expr(a) for a in base.args]
        if not arguments[-1].has(x) or any(a.has(x) for a in arguments[:-1]):
            continue
        if isinstance(base, Expint) and not isinstance(arguments[0], Integer):
            continue
        if factor not in found:
            found.append(factor)
    return sorted(found, key=default_sort_key)


def integrate_by_parts(f: Expr, x: Symbol, integrate: Integrator) -> Optional[ConditionalExpr]:
    """An antiderivative of the product ``f`` by parts, ``G*h - int(G*h')``
    for a factor ``h`` of :data:`_INTEGRALS` (see the module documentation),
    ``G`` the antiderivative of the rest of ``f`` and the integral of
    ``G*h'`` by ``integrate``, with the conjunction of their conditions;
    ``None`` when no factor gives one.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import erf, exp
    >>> from sympy_extras.integrals.meijerint import meijerint_indefinite
    >>> from sympy_extras.integrals.meijer_products import integrate_by_parts
    >>> x = symbols('x')
    >>> integrate_by_parts(exp(-x**2)*erf(x), x, lambda g: meijerint_indefinite(g, x))
    (sqrt(pi)*erf(x)**2/4, True)
    """
    for h in _parts(f, x):
        g = powsimp(f / h)
        G_value = power_antiderivative(g, x)
        found_g: Optional[ConditionalExpr] = (G_value, true) if G_value is not None else integrate(g)
        if found_g is None or found_g[0].has(Piecewise):
            continue
        G, condition = found_g
        remainder = expand(powsimp(G * h.diff(x)), deep=False, power_base=False, power_exp=False, log=False)
        # the terms which are the integrand times a constant
        proportional: Expr = Integer(0)
        rest: list[Expr] = []
        for term in Add.make_args(remainder):
            ratio = powsimp(term / f)
            if ratio.has(x):
                rest.append(term)
            else:
                proportional = proportional + ratio
        if proportional == -1:
            continue
        integral: Expr = Integer(0)
        if rest:
            found_rest = integrate(add(*rest))
            if found_rest is None or found_rest[0].has(Piecewise):
                continue
            integral, more = found_rest
            condition = and_(condition, more)
        value = (G * h - integral) / (1 + proportional)
        return tidy(expand(value, deep=False, power_base=False, power_exp=False, log=False), x), condition
    return None
