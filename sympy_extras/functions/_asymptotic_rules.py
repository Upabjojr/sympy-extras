"""Asymptotic expansions at infinity of the gamma, error,
exponential-integral and zeta families, in the sectors where they hold.

Each function takes the arguments of a function, the point ``c*oo`` to
which the variable argument tends as ``x`` goes to 0 (the caller's
``args0``), the number of terms ``n`` and ``x``, and gives the expansion
with its order term, or ``None`` where the direction ``c`` is outside the
sector of the expansion or is not decided (the caller then refuses, as
before). The expansions are written ``prefactor*(sum + O(...))``, so that
the order term keeps the scale of the prefactor.

The constants which are exponentially small next to the other terms in a
sector, and so arbitrary to Poincaré's definition, are those of the
exponentially improved expansions (Berry's smoothing of the Stokes
phenomenon, which gives half the jump on a Stokes line itself): they are
exact on the axes where a function is real or imaginary. ``erfi(x)`` has
no constant term for a real ``x`` (SymPy's ``-I`` is the one of the
sector above the real axis), ``erfc(I*x)`` has 1, its real part.

The formulas, from the *NIST Digital Library of Mathematical Functions*:

- Stirling's series ``gamma(z) = sqrt(2*pi)*z**(z - 1/2)*exp(-z)*
  sum(g_k/z**k)`` for ``|arg(z)| < pi`` (DLMF 5.11.3, the coefficients of
  5.11.4 as those of the exponential of the series 5.11.1), on the
  negative axis through the reflection formula 5.5.3 and the series of
  ``1/gamma``, whose coefficients are ``(-1)**k*g_k``;
- ``polygamma(m, z)`` on the negative axis by the reflection formula
  5.15.6, ``(-1)**m*polygamma(m, 1 - z) - pi*d**m/dz**m cot(pi*z)``;
- ``uppergamma(a, z) = z**(a - 1)*exp(-z)*sum(u_k/z**k)``, ``u_k = (a -
  1)*(a - 2)*...*(a - k)``, for ``|arg(z)| < 3*pi/2`` (8.11.2), and
  ``lowergamma(a, z) = gamma(a) - uppergamma(a, z)`` (8.2.3);
- ``erfc(z) = exp(-z**2)/(sqrt(pi)*z)*sum((-1)**k*(2k - 1)!!/(2*z**2)**k)``
  for ``|arg(z)| < 3*pi/4`` (7.12.1), with ``erfc(z) = 2 - erfc(-z)``
  (7.4.2) beyond, ``erf = 1 - erfc``, ``erfi(z) = -I*erf(I*z)``;
- ``expint(nu, z) = exp(-z)/z*sum((-1)**k*rf(nu, k)/z**k)`` for
  ``|arg(z)| < 3*pi/2`` (8.20.2); ``Ei(z) = -E1(-z) + I*pi*sign(im(z))``
  off the real axis (6.2.6 with the principal logarithms of the series
  6.6.1), ``Ei(x)`` real on the real axis (6.12.2);
- ``Shi(z) = (Ei(z) + E1(z))/2``, ``Chi(z) = (Ei(z) - E1(z))/2`` for
  ``z > 0`` (DLMF section 6.2 with the power series of section 6.6),
  ``Ci(I*y) = Chi(y) + I*pi/2`` for ``y > 0`` (the same power series:
  ``log(I*y) = log(y) + I*pi/2``);
- ``li(z) = Ei(log(z))`` (6.2.8): ``z/log(z)*sum(k!/log(z)**k)``;
- the Hurwitz zeta ``zeta(s, a) = a**(1 - s)*(1/(s - 1) + 1/(2*a) +
  sum(B_2k*rf(s, 2k - 1)/((2k)!*a**(2k))))`` for ``|arg(a)| < pi`` and
  ``s != 1`` (25.11.43);
- ``polylog(m, z)`` for a positive integer ``m`` by the inversion formula
  ``polylog(m, z) + (-1)**m*polylog(m, 1/z) = -(2*pi*I)**m/m!*
  bernoulli(m, 1/2 + log(-z)/(2*pi*I))`` for ``z`` off ``[0, 1]`` (Lewin,
  *Polylogarithms and Associated Functions*, 1981, (7.20); 25.12.4 for
  ``m = 2``), with the principal logarithm, which gives the value from
  below on the cut ``z > 1``, the one of ``polylog`` there;
- ``lerchphi(z, s, a) = a**(-s)*sum(rf(s, m)/m!*(-1)**m*T_m(z)/a**m)``,
  ``T_m(z) = sum(k**m*z**k, k >= 0) = (z*d/dz)**m 1/(1 - z)``, as ``a``
  goes to ``oo`` with ``|z| <= 1``, ``z != 1`` fixed (the binomial series
  of ``(1 + k/a)**(-s)`` summed termwise; Ferreira and López, Asymptotic
  expansions of the Hurwitz-Lerch zeta function, J. Math. Anal. Appl. 298
  (2004), 210-224).

References
==========

.. [1] F. W. J. Olver et al. (eds.), *NIST Digital Library of
       Mathematical Functions*, https://dlmf.nist.gov, chapters 5-8, 25.
.. [2] M. V. Berry, Uniform asymptotic smoothing of Stokes's
       discontinuities, Proc. R. Soc. Lond. A 422 (1989), 7-21.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial as integer_factorial
from typing import Optional, Sequence

import mpmath

from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import (I, Infinity, Integer, NegativeInfinity, Rational, number_from_fraction, oo,
                                       pi)
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['Ray', 'ray', 'stirling_coefficients', 'gamma_at_infinity', 'loggamma_on_negative_axis',
           'polygamma_on_negative_axis', 'uppergamma_at_infinity', 'lowergamma_at_infinity', 'erfc_at_infinity',
           'expint_at_infinity', 'expint_large_order', 'ei_at_infinity', 'hyperbolic_integral_at_infinity',
           'ci_on_imaginary_axis', 'li_at_infinity', 'hurwitz_at_infinity', 'riemann_at_infinity',
           'polylog_at_infinity', 'lerch_at_infinity', 'incomplete_gamma_leading', 'beta_at_infinity']

ZERO = Integer(0)
ONE = Integer(1)
HALF = Rational(1, 2)
MINUS_ONE = Integer(-1)


class Ray:
    """The direction ``c`` of a point ``c*oo`` and its angle ``arg(c)/pi``
    in ``(-1, 1]``: exact (``turn``) when ``arg(c)/pi`` is a rational
    number, else numerical only (``value``)."""

    c: Expr
    turn: Optional[Rational]
    value: mpmath.mpf

    def __init__(self, c: Expr, turn: Optional[Rational], value: mpmath.mpf) -> None:
        self.c = c
        self.turn = turn
        self.value = value

    def compare(self, bound: Rational) -> Optional[int]:
        """The sign of ``|arg(c)|/pi - bound``; ``None`` when a numerical
        angle is too close to the bound to decide."""
        if self.turn is not None:
            difference = abs(self.turn) - bound
            return 0 if difference == 0 else (1 if difference > 0 else -1)
        numeric = abs(self.value) - mpmath.mpf(bound.p) / bound.q
        if abs(numeric) < mpmath.mpf(10)**-12:
            return None
        return 1 if numeric > 0 else -1

    def upper(self) -> Optional[int]:
        """The sign of ``arg(c)``: 1 above the real axis, -1 below, 0 on it."""
        if self.turn is not None:
            return 0 if self.turn == 0 or self.turn == ONE else (1 if self.turn > 0 else -1)
        if abs(self.value) < mpmath.mpf(10)**-12 or abs(abs(self.value) - 1) < mpmath.mpf(10)**-12:
            return None
        return 1 if self.value > 0 else -1


def ray(point: Expr) -> Optional[Ray]:
    """The :class:`Ray` of a point ``c*oo``; ``None`` for another point or
    a direction whose angle is not found."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.elementary.complexes import arg
    from sympy_extras.functions.special.gamma_functions import infinite_direction
    if isinstance(point, Infinity):
        return Ray(ONE, ZERO, mpmath.mpf(0))
    if isinstance(point, NegativeInfinity):
        return Ray(MINUS_ONE, ONE, mpmath.mpf(1))
    c = infinite_direction(point)
    if c is None:
        return None
    turn = div(arg(c), pi)
    value = numeric_value(c, 80)
    if value is None or value == 0:
        return None
    angle = mpmath.arg(value) / mpmath.pi
    if isinstance(turn, Rational):
        return Ray(c, turn, angle)
    return Ray(c, None, angle)


def _infinite(point: Expr) -> bool:
    return isinstance(point, (Infinity, NegativeInfinity)) or ray(point) is not None


def _real_for_real_x(z: Expr, x: Symbol) -> bool:
    """Whether ``z`` is real for a positive ``x`` (the variable of the
    expansion goes to 0 from the right)."""
    t = Dummy('t', positive=True)
    moved = z.subs(x, t)
    return isinstance(moved, Expr) and moved.is_extended_real is True


@lru_cache(maxsize=None)
def stirling_coefficients(count: int) -> tuple[Fraction, ...]:
    """The coefficients ``g_0, ..., g_(count - 1)`` of Stirling's series
    (DLMF 5.11.4: 1, 1/12, 1/288, -139/51840, ...): those of
    ``exp(S(t))``, ``S(t) = sum(B_2j/(2j(2j - 1))*t**(2j - 1))`` (5.11.1),
    by ``E' = S'*E``.

    >>> from sympy_extras.functions._asymptotic_rules import stirling_coefficients
    >>> [str(g) for g in stirling_coefficients(5)]
    ['1', '1/12', '1/288', '-139/51840', '-571/2488320']
    """
    from sympy_extras.functions.special.zeta_functions import bernoulli_number
    s = [Fraction(0)] * (count + 1)
    for j in range(1, count // 2 + 2):
        if 2*j - 1 <= count:
            s[2*j - 1] = bernoulli_number(2*j) / (2*j*(2*j - 1))
    e = [Fraction(1)] + [Fraction(0)] * count
    for m in range(1, count):
        e[m] = sum((k * s[k] * e[m - k] for k in range(1, m + 1)), Fraction(0)) / m
    return tuple(e[:count])


def _series_in(terms: Sequence[Expr], z: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Expr:
    """``sum(terms) + O(1/z**n)``, the sum expanded in ``x`` up to the
    order term when ``z`` goes to infinity like a power ``x**e`` (as far
    as ``x**(-n*e)``), kept whole otherwise."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary.integers import ceiling
    body = add(*terms)
    if body.has(x):
        try:
            _, e = z.leadterm(x, logx=logx)
        except (ValueError, NotImplementedError, PoleError):
            e = ZERO
        if isinstance(e, Rational) and e < 0:
            m = ceiling(mul(Integer(-n), e))
            if isinstance(m, Integer):
                body = body._eval_nseries(x, m.p, logx, ZERO).removeO()
    return add(body, order(pow(z, Integer(-n)), x))


def gamma_at_infinity(z: Expr, point: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``gamma(z)`` as ``z`` goes to ``point``: Stirling's series for
    ``|arg(c)| < pi``; on the negative axis ``gamma(z) = -pi/(z*sin(pi*z)*
    gamma(-z))`` with the series of ``1/gamma(-z)``, the poles in the
    exact factor ``1/sin(pi*z)``.

    >>> from sympy_extras.core import Symbol, oo, I
    >>> from sympy_extras.functions._asymptotic_rules import gamma_at_infinity
    >>> x = Symbol('x')
    >>> gamma_at_infinity(I/x, oo*I, 3, x, None)
    sqrt(2)*sqrt(pi)*(I/x)**(-1/2 + I/x)*(1 - I*x/12 - x**2/288 + O(x**3))*exp(-I/x)
    """
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.trigonometric import sin
    r = ray(point)
    if r is None:
        return None
    count = max(n, 1)
    g = stirling_coefficients(count)
    position = r.compare(ONE)
    if position is not None and position < 0:
        terms = [mul(number_from_fraction(g[k]), pow(z, Integer(-k))) for k in range(count)]
        return mul(sqrt(mul(Integer(2), pi)), pow(z, sub(z, HALF)), exp(mul(MINUS_ONE, z)),
                   _series_in(terms, z, count, x, logx))
    if position == 0 and r.turn == ONE:
        w = mul(MINUS_ONE, z)
        terms = [mul(number_from_fraction(g[k] * (-1)**k), pow(w, Integer(-k))) for k in range(count)]
        factor = div(mul(MINUS_ONE, pi), mul(z, sin(mul(pi, z)), sqrt(mul(Integer(2), pi))))
        return mul(factor, pow(w, add(z, HALF)), exp(mul(MINUS_ONE, z)), _series_in(terms, w, count, x, logx))
    return None


def polygamma_on_negative_axis(m: Integer, z: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Expr:
    """``polygamma(m, z)`` as ``z`` goes to ``-oo``: ``(-1)**m*polygamma(m,
    1 - z) - pi*d**m/dz**m cot(pi*z)`` (DLMF 5.15.6), the first by its
    asymptotic series at ``oo``, the second exact (it has the poles)."""
    from sympy_extras.core.function import diff
    from sympy_extras.functions.elementary.trigonometric import cot
    from sympy_extras.functions.special.gamma_functions import PolyGamma
    w = sub(ONE, z)
    series = PolyGamma(m, w)._eval_aseries(n, [m, oo], x, logx)
    u = Dummy('u')
    derivative = diff(cot(mul(pi, u)), (u, m)) if m.p > 0 else cot(mul(pi, u))
    reflected = derivative.subs(u, z)
    assert isinstance(reflected, Expr)
    return sub(mul(Integer((-1)**m.p), series), mul(pi, reflected))


def loggamma_on_negative_axis(z: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``loggamma(z)`` as ``z`` goes to ``-oo`` from above (below) the
    axis: Stirling's series and ``-log(1 - exp(2*pi*I*z))`` (``-log(1 -
    exp(-2*pi*I*z))``), a bounded oscillating term, which with the series
    of ``loggamma(1 - z)`` is the reflection formula (DLMF 5.5.3, 5.11.1);
    the branch is the principal one, continuous above (below) the cut.
    ``None`` on the axis, where the poles leave no expansion."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary._series import approach_side
    from sympy_extras.functions.elementary.complexes import im
    from sympy_extras.functions.elementary.exponential import exp, log
    from sympy_extras.functions.special.zeta_functions import bernoulli_number
    side = approach_side(z, x, ONE, im)
    if side not in (1, -1):
        return None
    count = max(n, 1)
    terms: list[Expr] = [sub(mul(sub(z, HALF), log(z)), z), div(log(mul(Integer(2), pi)), Integer(2))]
    for k in range(1, count):
        terms.append(div(number_from_fraction(bernoulli_number(2*k)),
                         mul(Integer(2*k*(2*k - 1)), pow(z, Integer(2*k - 1)))))
    stirling = add(*terms)._eval_nseries(x, count, logx, ZERO).removeO()
    oscillating = log(sub(ONE, exp(mul(Integer(2*side), pi, I, z))))
    return add(stirling, mul(MINUS_ONE, oscillating), order(pow(z, Integer(-count)), x))


def uppergamma_at_infinity(a: Expr, z: Expr, point: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``uppergamma(a, z)`` as ``z`` goes to ``point`` with ``a`` fixed:
    ``z**(a - 1)*exp(-z)*sum(u_k/z**k)`` (DLMF 8.11.2, every direction of
    the principal sheet)."""
    from sympy_extras.functions.elementary.exponential import exp
    if x in a.free_symbols or not _infinite(point):
        return None
    count = max(n, 1)
    terms: list[Expr] = []
    u: Expr = ONE
    for k in range(count):
        terms.append(mul(u, pow(z, Integer(-k))))
        u = mul(u, sub(a, Integer(k + 1)))
        if u.is_zero is True:
            break
    return mul(pow(z, sub(a, ONE)), exp(mul(MINUS_ONE, z)), _series_in(terms, z, count, x, logx))


def lowergamma_at_infinity(a: Expr, z: Expr, point: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``lowergamma(a, z) = gamma(a) - uppergamma(a, z)`` as ``z`` goes to
    ``point`` (DLMF 8.2.3); ``None`` at a pole ``a = 0, -1, ...``."""
    from sympy_extras.functions.special.gamma_functions import gamma
    if a.is_integer is True and a.is_nonpositive is True:
        return None
    upper = uppergamma_at_infinity(a, z, point, n, x, logx)
    if upper is None:
        return None
    return sub(gamma(a), upper)


def erfc_constant(point: Expr) -> Optional[Expr]:
    """The constant of ``erfc`` at ``c*oo``: 0 for ``|arg(c)| < pi/2``, 1
    on the Stokes lines ``|arg(c)| = pi/2`` (half the jump: ``erfc(I*y) =
    1 - I*erfi(y)``), 2 beyond (DLMF 7.4.2)."""
    r = ray(point)
    if r is None:
        return None
    position = r.compare(HALF)
    if position is None:
        return None
    return Integer(position + 1)


def erfc_at_infinity(z: Expr, point: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """``erfc(z)`` as ``z`` goes to ``point``: the constant of
    :func:`erfc_constant` plus ``exp(-z**2)/(sqrt(pi)*z)*sum(...)`` (DLMF
    7.12.1); ``None`` when the leading power of ``z`` is not found."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import factorial2
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.integers import ceiling
    constant = erfc_constant(point)
    if constant is None:
        return None
    try:
        _, ex = z.leadterm(x)
    except (ValueError, NotImplementedError):
        return None
    ex = mul(MINUS_ONE, ex)
    if ex.is_positive is not True:
        return None
    count = ceiling(div(Integer(n), ex))
    if not isinstance(count, Integer):
        return None
    terms = [div(mul(Integer((-1)**k), factorial2(Integer(2*k - 1))), mul(pow(z, Integer(2*k + 1)), Integer(2**k)))
             for k in range(max(count.p, 1))]
    body = mul(div(exp(mul(MINUS_ONE, pow(z, Integer(2)))), sqrt(pi)),
               add(*terms, order(pow(z, Integer(-max(count.p, 1))), x)))
    return add(constant, body)


def expint_at_infinity(nu: Expr, z: Expr, point: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """``expint(nu, z)`` as ``z`` goes to ``point`` with ``nu`` fixed:
    ``exp(-z)/z*sum((-1)**k*rf(nu, k)/z**k)`` (DLMF 8.20.2, every
    direction of the principal sheet)."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.elementary.exponential import exp
    if x in nu.free_symbols or not _infinite(point):
        return None
    terms = [div(mul(Integer((-1)**k), rf(nu, Integer(k))), pow(z, Integer(k))) for k in range(max(n, 1))]
    return mul(div(exp(mul(MINUS_ONE, z)), z), add(*terms, order(pow(z, Integer(-max(n, 1))), x)))


def expint_large_order(nu: Expr, z: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``expint(nu, z)`` as the order ``nu`` goes to ``+oo`` with ``z``
    fixed, ``re(z) > 0``: ``exp(-z)*sum(T_k(-z)/(nu - 1)**(k + 1))``, with
    the Touchard polynomials ``T_k`` (``exp(y*(exp(u) - 1)) =
    sum(T_k(y)*u**k/k!)``). Watson's lemma on ``expint(nu, z) =
    integral(exp(-z*exp(u) - (nu - 1)*u), (u, 0, oo))`` (DLMF 8.19.3 with
    ``t = exp(u)``); ``None`` for another ``z``.

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.functions._asymptotic_rules import expint_large_order
    >>> x = Symbol('x')
    >>> expint_large_order(1/x, Integer(3), 3, x, None)
    (x - 2*x**2 + x**3 + O(x**4))*exp(-3)
    """
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.combinatorial.factorials import binomial
    if x in z.free_symbols or not z.is_number:
        return None
    value = numeric_value(z, 60)
    if value is None or not value.real > 0:
        return None
    count = max(n, 1)
    touchard: list[Expr] = [ONE]
    for k in range(count - 1):
        step = add(*[mul(binomial(Integer(k), Integer(j)), touchard[j]) for j in range(k + 1)])
        touchard.append(mul(MINUS_ONE, z, step).expand())
    q = sub(nu, ONE)
    terms = [div(c, pow(q, Integer(k + 1))) for k, c in enumerate(touchard)]
    return mul(exp(mul(MINUS_ONE, z)), _series_in(terms, q, count + 1, x, logx))


def ei_at_infinity(z: Expr, point: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """``Ei(z)`` as ``z`` goes to ``point``: ``exp(z)/z*sum(k!/z**k)`` plus
    ``I*pi*sign(im(z))`` (DLMF 6.12.2, and ``Ei(z) = -E1(-z) +-
    I*pi`` off the real axis, from the principal logarithms of the series
    6.6.1 and 6.6.2): the constant leads in the left half-plane, ``Ei(I*y)``
    tends to ``I*pi``. On the negative axis the side of the cut is that of
    ``z`` (``Ei(-y + I)`` tends to ``I*pi``, ``Ei(-y) = -E1(y)`` is real);
    on the positive one the constant, smaller than every term, is 0."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary._series import approach_side
    from sympy_extras.functions.elementary.complexes import im
    from sympy_extras.functions.elementary.exponential import exp
    r = ray(point)
    if r is None:
        return None
    side = r.upper()
    if side == 0 and r.turn == ONE:
        side = approach_side(z, x, ONE, im)
    if side is None:
        return None
    terms = [div(Integer(integer_factorial(k)), pow(z, Integer(k))) for k in range(max(n, 1))]
    body = mul(div(exp(z), z), add(*terms, order(pow(z, Integer(-max(n, 1))), x)))
    return add(mul(Integer(side), I, pi), body)


def hyperbolic_integral_at_infinity(sine: bool, z: Expr, point: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """``Shi(z)`` (``sine``) or ``Chi(z)`` as ``z`` goes to ``oo`` or
    ``-oo`` along the real axis: ``(Ei(z) + E1(z))/2``, ``(Ei(z) -
    E1(z))/2`` (DLMF 6.2.15, 6.2.16 and 6.6.1), both exponentials kept;
    ``Shi`` is odd, ``Chi(-y) = Chi(y) + I*pi``. ``None`` elsewhere."""
    if not isinstance(point, (Infinity, NegativeInfinity)) or not _real_for_real_x(z, x):
        return None
    w = z if isinstance(point, Infinity) else mul(MINUS_ONE, z)
    ei = ei_at_infinity(w, oo, n, x)
    e1 = expint_at_infinity(ONE, w, oo, n, x)
    if ei is None or e1 is None:
        return None
    value = mul(HALF, add(ei, e1) if sine else sub(ei, e1))
    if isinstance(point, Infinity):
        return value
    return mul(MINUS_ONE, value) if sine else add(value, mul(I, pi))


def ci_on_imaginary_axis(z: Expr, point: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """``Ci(z)`` as ``z`` goes to ``+-I*oo``: ``Chi(-+I*z) +- I*pi/2``,
    from the series of ``Ci`` and ``Chi`` (DLMF section 6.6); ``None``
    elsewhere."""
    r = ray(point)
    if r is None or r.turn is None or abs(r.turn) != HALF:
        return None
    sign = 1 if r.turn > 0 else -1
    w = mul(Integer(-sign), I, z)
    if not _real_for_real_x(w, x):
        return None
    chi = hyperbolic_integral_at_infinity(False, w, oo, n, x)
    if chi is None:
        return None
    return add(chi, mul(Integer(sign), I, pi, HALF))


def li_at_infinity(z: Expr, point: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """``li(z) = Ei(log(z))`` as ``z`` goes to ``point``:
    ``z/log(z)*sum(k!/log(z)**k)`` with the order term on the scale of
    ``log(z)`` (DLMF 6.2.8, 6.12.2; the constant of ``Ei`` is smaller than
    ``z/log(z)**k`` for every ``k``)."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary.exponential import log
    if not _infinite(point):
        return None
    lz = log(z)
    terms = [div(Integer(integer_factorial(k)), pow(lz, Integer(k))) for k in range(max(n, 1))]
    return mul(div(z, lz), add(*terms, order(pow(lz, Integer(-max(n, 1))), x)))


def hurwitz_at_infinity(s: Expr, a: Expr, point: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``zeta(s, a)`` as ``a`` goes to ``point`` with ``s`` fixed, for
    ``|arg(c)| < pi``: ``a**(1 - s)*(1/(s - 1) + 1/(2*a) +
    sum(B_2k*rf(s, 2k - 1)/((2k)!*a**(2k))))`` (DLMF 25.11.43); ``None`` at
    ``s = 1``, where the function is infinite, and on the negative axis."""
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.special.zeta_functions import bernoulli_number
    r = ray(point)
    if r is None or x in s.free_symbols or sub(s, ONE).is_zero is True:
        return None
    position = r.compare(ONE)
    if position is None or position >= 0:
        return None
    count = max(n, 2)
    terms: list[Expr] = [div(ONE, sub(s, ONE)), div(HALF, a)]
    for k in range(1, count // 2 + 1):
        coefficient = div(mul(number_from_fraction(bernoulli_number(2*k)), rf(s, Integer(2*k - 1))),
                          Integer(integer_factorial(2*k)))
        terms.append(mul(coefficient, pow(a, Integer(-2*k))))
    return mul(pow(a, sub(ONE, s)), _series_in(terms, a, 2*(count//2) + 1, x, logx))


def riemann_at_infinity(s: Expr, point: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """``zeta(s)`` as ``s`` goes to ``+oo`` (real): the Dirichlet series
    ``1 + 2**(-s) + ... + n**(-s)``, whose terms after the first are
    exponentially small, and ``O(s**(-n))`` (DLMF 25.2.1); ``None`` in
    another direction, where the series does not converge."""
    from sympy_extras.core.numbers import Infinity
    from sympy_extras.core.order import order
    if not isinstance(point, Infinity):
        return None
    terms: list[Expr] = [pow(Integer(k), mul(MINUS_ONE, s)) for k in range(1, max(n, 1) + 1)]
    return add(*terms, order(pow(s, Integer(-max(n, 1))), x))


def polylog_at_infinity(s: Expr, z: Expr, point: Expr, n: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``polylog(m, z)`` as ``z`` goes to ``point`` for a positive integer
    order ``m``: the polynomial in ``log(-z)`` of the inversion formula
    and ``-(-1)**m*sum(z**(-k)/k**m)``; the principal ``log(-z)``, which
    gives the value from below on the cut ``z > 1`` (that of the function
    there). ``None`` for another order."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.special.zeta_functions import bernoulli_polynomial
    if not isinstance(s, Integer) or s.p < 1 or not _infinite(point):
        return None
    m = s.p
    u = Dummy('u')
    shifted = bernoulli_polynomial(m, u)
    inner = add(HALF, div(log(mul(MINUS_ONE, z)), mul(Integer(2), pi, I)))
    polynomial = mul(div(mul(MINUS_ONE, pow(mul(Integer(2), pi, I), s)), Integer(integer_factorial(m))),
                     shifted.subs(u, inner))
    assert isinstance(polynomial, Expr)
    polynomial = polynomial.expand()
    count = max(n, 1)
    terms = [div(Integer(-(-1)**m), mul(pow(z, Integer(k)), Integer(k**m))) for k in range(1, count)]
    return add(polynomial, *terms, order(pow(z, Integer(-count)), x))


def _lerch_numerators(z: Expr, count: int) -> list[Expr]:
    """``T_m(z) = (z*d/dz)**m 1/(1 - z)`` for ``m < count``."""
    from sympy_extras.core.function import diff
    from sympy_extras.polys.polytools import cancel
    w = Dummy('w')
    t: Expr = div(ONE, sub(ONE, w))
    found: list[Expr] = []
    for _ in range(count):
        value = t.subs(w, z)
        assert isinstance(value, Expr)
        found.append(cancel(value))
        t = cancel(mul(w, diff(t, w)))
    return found


def lerch_at_infinity(z: Expr, s: Expr, a: Expr, point: Expr, n: int, x: Symbol,
                      logx: Optional[Expr]) -> Optional[Expr]:
    """``lerchphi(z, s, a)`` as ``a`` goes to ``oo`` with a number ``z``,
    ``|z| <= 1``, ``z != 1``, and ``s`` fixed: ``a**(-s)*sum((-1)**m*
    rf(s, m)/m!*T_m(z)/a**m)``. ``None`` otherwise."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.combinatorial.factorials import rf
    if not isinstance(point, Infinity) or x in z.free_symbols or x in s.free_symbols or not z.is_number:
        return None
    value = numeric_value(z, 80)
    if value is None or not (abs(value) < 1 - mpmath.mpf(10)**-20 or z == MINUS_ONE):
        return None
    count = max(n, 1)
    numerators = _lerch_numerators(z, count)
    terms = [div(mul(Integer((-1)**m), rf(s, Integer(m)), numerators[m]), mul(Integer(integer_factorial(m)),
                                                                              pow(a, Integer(m))))
             for m in range(count)]
    return mul(pow(a, mul(MINUS_ONE, s)), _series_in(terms, a, count, x, logx))


def incomplete_gamma_leading(lower: bool, a: Expr, z: Expr, point: Expr, x: Symbol) -> Optional[Expr]:
    """The leading term of ``lowergamma(a, z)`` (``lower``) or
    ``uppergamma(a, z)`` where ``z`` goes to ``point`` with ``a`` fixed:
    ``z**(a - 1)*exp(-z)`` for ``uppergamma`` (DLMF 8.11.2); for
    ``lowergamma`` ``gamma(a)`` where the exponential decays (``|arg(c)| <
    pi/2``), ``-z**(a - 1)*exp(-z)`` where it grows; ``None`` elsewhere."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.gamma_functions import gamma
    r = ray(point)
    if r is None or x in a.free_symbols:
        return None
    upper = mul(pow(z, sub(a, ONE)), exp(mul(MINUS_ONE, z)))
    if not lower:
        return upper
    if a.is_integer is True and a.is_nonpositive is True:
        return None
    position = r.compare(HALF)
    if position is None or position == 0:
        return None
    return gamma(a) if position < 0 else mul(MINUS_ONE, upper)


def beta_at_infinity(a: Expr, b: Expr, point_a: Expr, point_b: Expr, n: int, x: Symbol,
                     logx: Optional[Expr]) -> Optional[Expr]:
    """``beta(a, b)`` as one argument goes to an infinity off the negative
    axis with the other fixed: ``gamma(b)*exp(loggamma(a) - loggamma(a +
    b))`` expanded (Stirling's series of both, DLMF 5.11.1; ``exp`` of
    any branch of ``loggamma`` is ``gamma``); ``None`` otherwise."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.gamma_functions import gamma, loggamma
    if x in b.free_symbols and x not in a.free_symbols:
        a, b, point_a = b, a, point_b
    if x in b.free_symbols or x not in a.free_symbols:
        return None
    r = ray(point_a)
    if r is None:
        return None
    position = r.compare(ONE)
    if position is None or position >= 0:
        return None
    return mul(gamma(b), exp(sub(loggamma(a), loggamma(add(a, b)))))._eval_nseries(x, n, logx, ZERO)
