r"""Antiderivatives of the Bessel function of the second kind and of the
modified Bessel function of the second kind of integer order, in Struve
functions.

The antiderivative of a cylinder function of order zero, `\mathscr{C}_0 =
Y_0` (and `J_0`, `H^{(1)}_0`, `H^{(2)}_0`), and of `K_0` is [DLMF]_ 10.22.2
and 10.43.2 at `\nu = 0`,

.. math::

    \int \mathscr{C}_0(z)\, dz = \frac{\pi z}{2} \left(\mathscr{C}_0(z)\,
    \mathbf{H}_{-1}(z) + \mathscr{C}_1(z)\, \mathbf{H}_0(z)\right), \qquad
    \int K_0(z)\, dz = \frac{\pi z}{2} \left(K_0(z)\, \mathbf{L}_{-1}(z)
    + K_1(z)\, \mathbf{L}_0(z)\right),

with the Struve functions `\mathbf{H}_\nu` and `\mathbf{L}_\nu`
(:mod:`sympy_extras.functions.special.struve`), which are entire for
an integer order. The derivative of the right-hand side is the integrand
by the recurrences of the Bessel functions ([DLMF]_ 10.6.2, 10.29.2) and
of the Struve functions ([DLMF]_ 11.4.23, 11.4.25, 11.4.27): the identity
holds wherever the Bessel functions are analytic, on the plane cut along
the negative real axis, and on the cut itself with the principal values
of the functions (the limits from above), so that the antiderivative is
right for a negative `z` too, where the G-function antiderivatives of the
Meijer route, `z G(z^2/4)`, hold for `\operatorname{Re} z > 0` only.

The other integer orders follow from the recurrences
`\mathscr{C}_{n-1} - \mathscr{C}_{n+1} = 2 \mathscr{C}_n'` and
`K_{n-1} + K_{n+1} = -2 K_n'` ([DLMF]_ 10.6.1, 10.29.1):

.. math::

    \int \mathscr{C}_{n+1} = \int \mathscr{C}_{n-1} - 2 \mathscr{C}_n, \qquad
    \int K_{n+1} = -\int K_{n-1} - 2 K_n,

with `\int \mathscr{C}_1 = -\mathscr{C}_0`, `\int K_1 = -K_0`, and the
negative orders `\mathscr{C}_{-n} = (-1)^n \mathscr{C}_n`, `K_{-n} = K_n`.
An argument `\alpha x + \beta` linear in the variable is the substitution
`u = \alpha x + \beta`. The functions of the first kind `J_n` and `I_n`
are left to the Meijer route, whose hypergeometric antiderivatives
(``x*hyper((1/2,), (1, 3/2), -x**2/4)`` for ``besselj(0, x)``) are entire.
The Hankel functions are not taken: their values on the real line are
complex, where :func:`~.indefinite.is_antiderivative` tests its points, and
the check could not confirm the antiderivatives.

The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import bessely, besselk
>>> from sympy_extras.integrals.cylinderfunctions import cylinder_antiderivative
>>> x = symbols('x')
>>> cylinder_antiderivative(bessely(0, x), x)
pi*x*(bessely(0, x)*struveh(-1, x) + bessely(1, x)*struveh(0, x))/2
>>> cylinder_antiderivative(besselk(0, 2*x), x)
pi*x*(besselk(0, 2*x)*struvel(-1, 2*x) + besselk(1, 2*x)*struvel(0, 2*x))/2
>>> cylinder_antiderivative(bessely(2, x), x)
pi*x*(bessely(0, x)*struveh(-1, x) + bessely(1, x)*struveh(0, x))/2 - 2*bessely(1, x)

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 10.6, 10.22.2,
   10.29, 10.43.2 and 11.4, https://dlmf.nist.gov/
"""
from __future__ import annotations

from typing import Callable, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, pi
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.special.bessel import BesselBase, BesselK, BesselY, besselk, bessely
from sympy_extras.functions.special.struve import struveh, struvel

__all__ = ['cylinder_antiderivative']

#: the functions whose antiderivatives are given, with their evaluating constructors
_Constructor = Callable[[Expr, Expr], Expr]
_KINDS: dict[type[BesselBase], _Constructor] = {BesselY: bessely, BesselK: besselk}

#: the order beyond which the recurrence is not unrolled
_MAX_ORDER = 40


def _linear(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(alpha, beta)`` with ``u == alpha*x + beta``, ``alpha`` not zero
    and both free of ``x``; ``None`` otherwise."""
    alpha = u.diff(x)
    if alpha.has(x) or alpha.is_zero is True:
        return None
    beta = (u - alpha * x).expand()
    if beta.has(x):
        return None
    return alpha, beta


def _order_zero(kind: type[BesselBase], u: Expr) -> Expr:
    """An antiderivative in ``u`` of the function of order 0 (DLMF 10.22.2,
    10.43.2 at ``nu = 0``)."""
    f = _KINDS[kind]
    if kind is BesselK:
        return mul(pi, u, add(mul(f(Integer(0), u), struvel(Integer(-1), u)),
                              mul(f(Integer(1), u), struvel(Integer(0), u)))) / 2
    return mul(pi, u, add(mul(f(Integer(0), u), struveh(Integer(-1), u)),
                          mul(f(Integer(1), u), struveh(Integer(0), u)))) / 2


def _of_order(kind: type[BesselBase], n: int, u: Expr) -> Expr:
    """An antiderivative in ``u`` of the function of the integer order
    ``n >= 0``, by the recurrences of the module documentation."""
    f = _KINDS[kind]
    modified = kind is BesselK
    # the antiderivatives of the orders n - 1 and n, from 0 and 1 upwards
    lower, upper = _order_zero(kind, u), -f(Integer(0), u)
    if n == 0:
        return lower
    for k in range(1, n):
        # the integral of the order k + 1 from those of k - 1 and k
        following = (-lower if modified else lower) - 2 * f(Integer(k), u)
        lower, upper = upper, following
    return upper


def _term(term: Expr, x: Symbol) -> Optional[Expr]:
    """The antiderivative of ``c*Z(n, alpha*x + beta)``, ``None`` when the
    term is not of that form."""
    constant, rest = term.as_independent(x, as_Add=False)
    if not isinstance(rest, BesselBase) or type(rest) not in _KINDS:
        return None
    kind = type(rest)
    order, argument = rest.args[0], rest.args[1]
    if not isinstance(order, Integer) or abs(order.p) > _MAX_ORDER:
        return None
    linear = _linear(argument, x)
    if linear is None:
        return None
    alpha, _ = linear
    n = order.p
    sign = 1
    if n < 0:
        n = -n
        # (C_{-n} = (-1)**n C_n, K_{-n} = K_n)
        if kind is not BesselK and n % 2:
            sign = -1
    return sign * constant * _of_order(kind, n, argument) / alpha


def cylinder_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """An antiderivative of ``f``, a sum of terms ``c*Z(n, alpha*x +
    beta)`` with ``Z`` one of ``bessely`` and ``besselk``, ``n`` an integer and ``c``, ``alpha != 0``, ``beta``
    free of ``x``, in Struve functions (see the module documentation);
    ``None`` when ``f`` is not of this form. The antiderivative holds on
    the whole plane cut along the half-line where ``alpha*x + beta`` is
    negative, and for real ``x`` on both sides of it.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import besselk, bessely
    >>> from sympy_extras.integrals.cylinderfunctions import cylinder_antiderivative
    >>> x, a = symbols('x a')
    >>> cylinder_antiderivative(besselk(1, a*x), x)
    -besselk(0, a*x)/a
    >>> cylinder_antiderivative(3*bessely(0, x + 1), x)
    3*pi*(x + 1)*(bessely(0, x + 1)*struveh(-1, x + 1) + bessely(1, x + 1)*struveh(0, x + 1))/2
    """
    found: list[Expr] = []
    for term in Add.make_args(f):
        integrated = _term(term, x)
        if integrated is None:
            return None
        found.append(integrated)
    return add(*found)
