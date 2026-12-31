r"""Antiderivatives of logarithms and inverse trigonometric or hyperbolic
functions times algebraic functions whose nonelementary part is an
algebraic function: the elementary part of the Risch algorithm plus the
remainder integrated in hypergeometric or elliptic functions.

The Risch algorithm on a curve
(:mod:`~sympy_extras.integrals.risch.algebraic_primitive`) writes the
integral of ``sqrt(x)*asin(x)`` as ``2*x**(3/2)*asin(x)/3 +
4*sqrt(x)*sqrt(1 - x**2)/9`` plus the integral of ``-2/(9*sqrt(x)*sqrt(1 -
x**2))``, which it proves nonelementary (an elliptic integral of the first
kind on ``w**2 == 1 - u**4``, ``x == u**2``; Trager's criterion). The
polynomial reduction in the functions (Bronstein, *Symbolic Integration I*,
section 5.8) is an integration by parts: the coefficients of the positive
powers of the functions are integrated in the field of the curve, and only
the last coefficient, an algebraic function, is left. That remainder is a
binomial differential or an elliptic integral the methods ``'binomial'``
(Gauss's hypergeometric function, Chebyshev's theorem) and ``'elliptic'``
(Legendre's normal forms) of :mod:`sympy_extras.integrals.indefinite`
integrate; their sum with the elementary part is the antiderivative, in
the form of Mathematica's
(``2*sqrt(x)*(3*x*asin(x) + 2*sqrt(1 - x**2) - 2*hyper((1/4, 1/2), (5/4,),
x**2))/9`` where the hypergeometric function is on its principal sheet,
with a case for ``x < -1``). The elementary part is exact (the Risch
algorithm), the antiderivative of the remainder that of the method,
unchecked here like the answers of the methods themselves: the caller,
:func:`~sympy_extras.integrals.indefinite.verified_antiderivative`, checks
the sum (the check of a ``Piecewise`` of hypergeometric functions takes
most of the time, and is done once).

Not done: remainders with the functions in them (``log(x)/sqrt(x**3 +
1)``, whose integral needs a generalized hypergeometric function of
``-x**3`` after a second integration by parts: the Meijer G route answers
it).
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Integer
from sympy_extras.core.symbol import Symbol
from sympy_extras.integrals.risch.algebraic_primitive import PRIMITIVES
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate_separate

__all__ = ['primitive_by_parts']


def primitive_by_parts(f: Expr, x: Symbol, assumptions: Assumptions = None) -> Optional[Expr]:
    r"""An antiderivative of ``f``, a function with logarithms or inverse
    trigonometric or hyperbolic functions, as the elementary part of the
    Risch algorithm plus an antiderivative of the remainder, proved
    nonelementary and algebraic, by
    :func:`~sympy_extras.integrals.algebraic.binomial_hypergeometric_antiderivative`
    or :func:`~sympy_extras.integrals.elliptic_indefinite.elliptic_antiderivative`
    (the methods ``'binomial'`` and ``'elliptic'``, whose answers
    :func:`~sympy_extras.integrals.indefinite.verified_antiderivative`
    checks); ``None`` when the Risch algorithm does not decide ``f``, finds
    an elementary integral, leaves a remainder with the functions in it, or
    the remainder is not integrated.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import asin
    >>> from sympy_extras.integrals.primitive_parts import primitive_by_parts
    >>> x = symbols('x')
    >>> primitive_by_parts(asin(x**2), x)
    -2*x**3*hyper((1/2, 3/4), (7/4,), x**4)/3 + x*asin(x**2)
    """
    from sympy_extras.integrals.algebraic import binomial_hypergeometric_antiderivative
    from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative
    if f.is_algebraic_expr(x) or not any(a.has(x) for a in f.atoms(*PRIMITIVES)):
        return None
    try:
        ans, rest = risch_integrate_separate(f, x)
    except NotImplementedError:
        return None
    if not isinstance(rest, NonElementaryIntegral) or ans == Integer(0):
        return None
    h = rest.function
    if h.is_algebraic_expr(x) is not True:
        return None
    found = binomial_hypergeometric_antiderivative(h, x)
    if found is None:
        found = elliptic_antiderivative(h, x, assumptions)
    if found is None:
        return None
    return add(ans, found)
