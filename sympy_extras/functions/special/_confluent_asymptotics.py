"""Asymptotic expansions at infinity of the Whittaker and parabolic cylinder
functions along a ray ``z ~ c*x**(-rho)`` (``x -> 0+``), with the Stokes
phenomenon (the rays are those of :mod:`._bessel_asymptotics`).

* ``whitw(k, m, z) ~ exp(-z/2)*z**k*sum((1/2 + m - k)_j*(1/2 - m - k)_j*
  (-z)**(-j)/j!)`` for ``|theta| < 3*pi/2`` ([DLMF]_ 13.19.3), every ray
  with the principal powers;
* ``whitm(k, m, z) ~ gamma(1 + 2*m)/gamma(1/2 + m - k)*exp(z/2)*z**(-k)*
  sum((1/2 + m + k)_j*(1/2 - m + k)_j*z**(-j)/j!) + gamma(1 + 2*m)*
  exp(s*(1/2 + m - k)*pi*I)/gamma(1/2 + m + k)*W`` with ``W`` the form
  above and ``s = sign(theta)`` ([DLMF]_ 13.14.33, 13.19.2): the first part
  alone for ``|theta| < pi/2``, the second for ``|theta| > pi/2``, both on
  the imaginary axis, and both where the leading coefficient is not known
  to be nonzero (``1/gamma(1/2 + m - k)`` vanishes at the nonpositive
  integers); on the negative axis (the cut of ``z**(1/2 + m)``) only where
  the side of ``z`` is known;
* ``pcfd(nu, z) ~ exp(-z**2/4)*z**nu*sum((-1)**j*(-nu)_(2j)/(j!*(2*z**2)**j))``
  for ``|theta| < 3*pi/4`` ([DLMF]_ 12.9.1 with ``U(a, z) = D_(-a - 1/2)(z)``)
  and, for ``pi/4 < s*theta < 5*pi/4``, ``- sqrt(2*pi)/gamma(-nu)*
  exp(s*I*pi*nu)*exp(z**2/4)*z**(-nu - 1)*sum((nu + 1)_(2j)/(j!*(2*z**2)**j))``
  added ([DLMF]_ 12.9.3), which leads for ``|theta| > 3*pi/4``; ``pcfd`` is
  entire, the sign ``s`` on the negative axis is that of the side of ``z``
  (``1`` on the axis);
* ``pcfv(a, z) ~ sqrt(2/pi)*exp(z**2/4)*z**(a - 1/2)*sum((1/2 - a)_(2j)/
  (j!*(2*z**2)**j))`` for ``|theta| < pi/4`` ([DLMF]_ 12.9.2).

Every formula was checked against mpmath at large arguments on both sides
of each line where it changes.

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 12.9, 13.14, 13.19.
"""

from __future__ import annotations

from typing import Final, Optional

import mpmath

from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import I, Integer, Rational, pi
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol

from ._bessel_asymptotics import ray

__all__ = ['whittaker_at_infinity', 'parabolic_at_infinity']

ONE: Final[Integer] = Integer(1)
MINUS_ONE: Final[Integer] = Integer(-1)
HALF: Final[Rational] = Rational(1, 2)


def _order(term: Expr, x: Symbol) -> Expr:
    from sympy_extras.core.order import order
    return order(term, x)


def _hypergeometric_sum(first: Expr, second: Expr, w: Expr, count: int, x: Symbol, sign: int) -> Expr:
    """``sum((first)_j*(second)_j*(sign/w)**j/j!, j < count)`` with its order
    term, or the finite sum when a Pochhammer symbol vanishes first."""
    from math import factorial
    from sympy_extras.functions.combinatorial.factorials import rf
    terms: list[Expr] = []
    for j in range(count):
        coefficient = mul(rf(first, Integer(j)), rf(second, Integer(j)))
        if coefficient.is_zero is True:
            return add(*terms)
        terms.append(mul(coefficient, Rational(sign**j, factorial(j)), pow(w, Integer(-j))))
    return add(*terms, _order(pow(w, Integer(-count)), x))


def _w_form(k: Expr, m: Expr, z: Expr, count: int, x: Symbol) -> Expr:
    from sympy_extras.functions.elementary.exponential import exp
    return mul(exp(mul(Rational(-1, 2), z)), pow(z, k),
               _hypergeometric_sum(add(HALF, m, mul(MINUS_ONE, k)), sub(sub(HALF, m), k), z, count, x, -1))


def whittaker_at_infinity(name: str, k: Expr, m: Expr, z: Expr, x: Symbol, n: int,
                          logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``whitm`` (``name`` ``'M'``) or ``whitw`` (``'W'``) at
    an argument going to infinity along a ray, to the relative order
    ``x**n``; ``None`` where it is not known."""
    from sympy_extras.functions.elementary.exponential import exp
    from .gamma_functions import gamma
    if k.has(x) or m.has(x):
        return None
    way = ray(z, x, logx)
    if way is None:
        return None
    half_pi = mpmath.pi / 2
    if way.doubtful(mpmath.mpf(0), half_pi, -half_pi, +mpmath.pi):
        return None
    count = way.terms(n)
    if name == 'W':
        return _w_form(k, m, z, count, x)
    side: Optional[int]
    if way.on(+mpmath.pi):
        side = way.side
    else:
        side = 1 if way.theta > 0 else -1
    if side is None:
        return None
    twice = gamma(add(ONE, mul(Integer(2), m)))
    lead = div(twice, gamma(sub(add(HALF, m), k)))
    growing = mul(lead, exp(mul(HALF, z)), pow(z, mul(MINUS_ONE, k)),
                  _hypergeometric_sum(add(HALF, m, k), add(sub(HALF, m), k), z, count, x, 1))
    other = div(mul(twice, exp(mul(Integer(side), sub(add(HALF, m), k), pi, I))), gamma(add(HALF, m, k)))
    decaying = mul(other, _w_form(k, m, z, count, x))
    if way.on(half_pi) or way.on(-half_pi):
        return add(growing, decaying)
    if way.inside(-half_pi, half_pi):
        return growing if lead.is_zero is False else add(growing, decaying)
    if other.is_zero is False:
        return decaying
    return add(growing, decaying)


def _d_parts(nu: Expr, z: Expr, count: int, x: Symbol, side: int) -> tuple[Expr, Expr, Expr]:
    """``(first, coefficient, second)``: ``pcfd ~ first + second`` in the
    sector of the side, ``coefficient`` the factor of the second part."""
    from sympy_extras.functions.elementary.exponential import exp
    from .gamma_functions import gamma
    w = mul(Integer(2), pow(z, Integer(2)))
    quarter = div(pow(z, Integer(2)), Integer(4))
    first = mul(exp(mul(MINUS_ONE, quarter)), pow(z, nu),
                _pochhammer_pairs(mul(MINUS_ONE, nu), w, count, x, -1))
    coefficient = mul(MINUS_ONE, sqrt(mul(Integer(2), pi)), div(ONE, gamma(mul(MINUS_ONE, nu))),
                      exp(mul(Integer(side), I, pi, nu)))
    second = mul(coefficient, exp(quarter), pow(z, sub(mul(MINUS_ONE, nu), ONE)),
                 _pochhammer_pairs(add(nu, ONE), w, count, x, 1))
    return first, coefficient, second


def _pochhammer_pairs(a: Expr, w: Expr, count: int, x: Symbol, sign: int) -> Expr:
    """``sum(sign**j*(a)_(2j)/(j!*w**j), j < count)`` with its order term,
    the finite sum when ``(a)_(2j)`` vanishes."""
    from math import factorial
    from sympy_extras.functions.combinatorial.factorials import rf
    terms: list[Expr] = []
    for j in range(count):
        coefficient = rf(a, Integer(2 * j))
        if coefficient.is_zero is True:
            return add(*terms)
        terms.append(mul(coefficient, Rational(sign**j, factorial(j)), pow(w, Integer(-j))))
    return add(*terms, _order(pow(w, Integer(-count)), x))


def parabolic_at_infinity(name: str, nu: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``pcfd`` (``name`` ``'D'``, order ``nu``) or ``pcfv``
    (``'V'``, parameter ``nu = a``) at an argument going to infinity along
    a ray, to the relative order ``x**n``; ``None`` where it is not
    known."""
    from sympy_extras.functions.elementary.exponential import exp
    if nu.has(x):
        return None
    way = ray(z, x, logx)
    if way is None:
        return None
    quarter, three = mpmath.pi / 4, 3 * mpmath.pi / 4
    if way.doubtful(quarter, -quarter, three, -three, +mpmath.pi, mpmath.mpf(0)):
        return None
    count = way.terms(n, Integer(2))
    if name == 'V':
        if not way.inside(-quarter, quarter):
            return None
        w = mul(Integer(2), pow(z, Integer(2)))
        return mul(sqrt(div(Integer(2), pi)), exp(div(pow(z, Integer(2)), Integer(4))), pow(z, sub(nu, HALF)),
                   _pochhammer_pairs(sub(HALF, nu), w, count, x, 1))
    side: Optional[int]
    if way.on(+mpmath.pi):
        side = way.side
    else:
        side = 1 if way.theta > 0 else -1
    if side is None:
        return None
    first, coefficient, second = _d_parts(nu, z, count, x, side)
    if way.inside(-three, three):
        return first
    if way.on(three) or way.on(-three) or coefficient.is_zero is not False:
        return add(first, second)
    return second
