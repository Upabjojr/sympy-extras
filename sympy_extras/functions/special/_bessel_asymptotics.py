"""Asymptotic expansions at infinity of the Bessel family: the series of
``besselj``, ``bessely``, ``hankel1``, ``hankel2``, ``besseli``,
``besselk``, the spherical Bessel functions, the Kelvin functions, the
Struve, Anger–Weber and Lommel functions and the derivatives of the Airy
functions where their argument ``z`` goes to infinity along a ray ``z ~
c*x**(-rho)`` (``x -> 0+``, ``rho > 0``), with the argument ``theta`` of
``c`` deciding the formula (the Stokes phenomenon).

With ``omega = z - nu*pi/2 - pi/4`` and Hankel's coefficients ``a_k(nu) =
(4*nu**2 - 1)*(4*nu**2 - 9)*...*(4*nu**2 - (2*k - 1)**2)/(k!*8**k)``
([DLMF]_ 10.17.1):

* ``hankel1(nu, z) ~ sqrt(2/pi)*z**(-1/2)*exp(I*omega)*sum(I**k*a_k/z**k)``
  for ``-pi < theta < 2*pi``, ``hankel2`` with ``-I`` for ``-2*pi < theta <
  pi`` ([DLMF]_ 10.17.5, 10.17.6);
* ``besselj``, ``bessely`` their half sum and difference: on the positive
  axis the waves ``cos(omega)*P - sin(omega)*Q`` and ``sin(omega)*P +
  cos(omega)*Q`` ([DLMF]_ 10.17.3, 10.17.4), off the real axis (``0 <
  |theta| < pi``) the growing wave alone, ``hankel2/2`` above the axis and
  ``hankel1/2`` below it for ``besselj`` (the other is smaller than every
  power of ``z`` there); on the negative axis, the cut of the functions of
  a noninteger order, the principal values ``besselj(nu, -w) =
  exp(I*pi*nu)*besselj(nu, w)``, ``bessely(nu, -w) =
  exp(-I*pi*nu)*bessely(nu, w) + 2*I*cos(pi*nu)*besselj(nu, w)``,
  ``hankel2(nu, -w) = 2*cos(pi*nu)*hankel2(nu, w) +
  exp(I*pi*nu)*hankel1(nu, w)`` ([DLMF]_ 10.11.2, 10.11.5), only where the
  argument is real (the side of the cut is otherwise not known);
* ``besselk(nu, z) ~ sqrt(pi/2)*z**(-1/2)*exp(-z)*sum(a_k/z**k)`` for
  ``|theta| < 3*pi/2`` ([DLMF]_ 10.40.2), ``besseli(nu, z) ~
  exp(z)/sqrt(2*pi)*z**(-1/2)*sum((-1)**k*a_k/z**k) + s*I*exp(s*I*pi*nu)*
  exp(-z)/sqrt(2*pi)*z**(-1/2)*sum(a_k/z**k)`` with ``s = sign(theta)``
  ([DLMF]_ 10.40.5), the first part alone for ``|theta| < pi/2``, the
  second for ``|theta| > pi/2``, both on the imaginary axis;
* the spherical functions of an integer order are their closed forms in
  sines and cosines (the series terminate), the others
  ``sqrt(pi/2)*z**(-1/2)`` times the function of the order ``nu + 1/2``;
* the Kelvin functions of a real argument going to ``+oo`` ([DLMF]_ 10.61.1,
  10.61.2, by the expansions above at ``z*exp(+-3*pi*I/4)`` and
  ``z*exp(+-pi*I/4)``): ``ber + I*bei ~ exp(z/sqrt(2))/sqrt(2*pi*z)*
  sum(a_k/z**k*exp(I*psi_k))``, ``psi_k = z/sqrt(2) + nu*pi/2 - pi/8 +
  3*k*pi/4``, and ``ker - I*kei ~ sqrt(pi/(2*z))*exp(-z/sqrt(2))*
  sum(a_k/z**k*exp(I*chi_k))``, ``chi_k = z/sqrt(2) + nu*pi/2 + pi/8 +
  k*pi/4`` (the exponentially smaller parts of ``ber`` and ``bei`` left);
* ``struveh = bessely + (1/pi)*sum(gamma(k + 1/2)*(z/2)**(nu - 2*k -
  1)/gamma(nu + 1/2 - k))`` for ``|theta| < pi`` and ``struvel = besseli -
  (1/pi)*sum((-1)**k*...)`` for ``|theta| < pi/2`` ([DLMF]_ 11.2.5, 11.2.6,
  11.6.1, 11.6.2);
* ``angerj = besselj + sin(pi*nu)*A_nu``, ``webere = -bessely -
  cos(pi*nu)*A_nu - A_(-nu)`` ([DLMF]_ 11.10.15, 11.10.16) with ``A_nu(z) =
  1/pi*int_0^oo exp(-nu*t - z*sinh(t)) dt ~ 1/pi*sum(c_k*k!/z**(k + 1))``
  by Watson's lemma, ``c_k`` the Taylor coefficients of
  ``exp(-nu*asinh(u))/sqrt(1 + u**2)``: ``c_(2j) = prod((nu**2 - (2i -
  1)**2), i <= j)/(2j)!``, ``c_(2j+1) = -nu*prod((nu**2 - 4i**2), i <=
  j)/(2j + 1)!`` (from the equation ``(1 + u**2)*f'' + u*f' = nu**2*f`` of
  ``f = exp(-nu*asinh(u))``), on rays with ``|theta| < pi/2``;
* ``lommels2(mu, nu, z) ~ z**(mu - 1)*sum((-1)**k*prod((mu - 2*j + 1)**2 -
  nu**2, j <= k)*z**(-2*k))`` for ``|theta| < pi`` ([DLMF]_ 11.9.9) and
  ``lommels1 = lommels2 - 2**(mu - 1)*gamma((mu - nu + 1)/2)*gamma((mu + nu +
  1)/2)*(sin((mu - nu)*pi/2)*besselj(nu, z) - cos((mu - nu)*pi/2)*
  bessely(nu, z))`` ([DLMF]_ 11.9.5);
* ``airyai``, ``airyaiprime`` for ``|theta| < pi``, ``airybi``,
  ``airybiprime`` with their two parts (``airybi = +-I*airyai +
  2*exp(-+pi*I/6)*airyai(z*exp(-+2*pi*I/3))``, [DLMF]_ 9.2.11): the growing
  ``exp(zeta)`` for ``|theta| < pi/3``, ``+-I`` times the ``airyai`` form
  for ``pi/3 < |theta| < pi``, both on ``|theta| = pi/3`` ([DLMF]_ 9.7.5 -
  9.7.8, ``zeta = 2/3*z**(3/2)``, ``u_k``, ``v_k`` of 9.7.2); the
  derivatives on the negative axis ([DLMF]_ 9.7.10, 9.7.12).

The expansions are made to the relative order ``x**n``: the number of
terms in ``1/z`` is ``ceil(n/rho)``. A ray within ``1e-9`` of a line
where the formula changes, but not on it, gives no expansion, nor does a
ray whose direction is not a number. Every formula was checked against
mpmath at large arguments in several directions, the two sides of each
line included.

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 9.2, 9.7, 10.11,
   10.17, 10.40, 10.61, 11.2, 11.6, 11.9, 11.10.
.. [Olver] F. W. J. Olver, *Asymptotics and Special Functions*, Academic
   Press, 1974, chapter 7 (Hankel's expansions and their regions).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, Final, Optional

import mpmath

from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import I, Integer, Rational, pi
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol

__all__ = ['Ray', 'ray', 'hankel_coefficient', 'bessel_at_infinity', 'spherical_at_infinity', 'kelvin_at_infinity',
           'struve_at_infinity', 'anger_weber_at_infinity', 'lommel_at_infinity', 'airy_at_infinity']

ONE: Final[Integer] = Integer(1)
ZERO: Final[Integer] = Integer(0)
MINUS_ONE: Final[Integer] = Integer(-1)
HALF: Final[Rational] = Rational(1, 2)

#: the most terms of an expansion
_MOST_TERMS: Final[int] = 40
#: a direction this close to a line (in radians) is on it
_ON_LINE: Final[mpmath.mpf] = mpmath.mpf(10)**-40
#: a direction this close to a line but not on it gives no expansion
_NEAR_LINE: Final[mpmath.mpf] = mpmath.mpf(10)**-9


class Ray:
    """The ray along which the argument ``z`` goes to infinity as ``x ->
    0+``: ``z ~ c*x**(-rho)``, ``theta = arg(c)`` in ``(-pi, pi]`` (``turn
    = theta/pi`` at 200 bits), and on the negative axis the side of the cut
    ``z`` is on for small positive ``x``: ``1`` above it or on it (where the
    principal value is the limit from above), ``-1`` below it, ``None``
    when not known.

    The lines are given as angles at the working precision of mpmath;
    each is a rational multiple of ``pi`` (denominator at most 64), which
    the comparisons take exactly: at 53 bits ``pi/2 - 10**-40`` is
    ``pi/2``."""

    def __init__(self, rho: Rational, turn: mpmath.mpf, side: Optional[int]) -> None:
        self.rho: Final[Rational] = rho
        self.turn: Final[mpmath.mpf] = turn
        self.theta: Final[mpmath.mpf] = turn * mpmath.pi
        self.side: Final[Optional[int]] = side

    def _offset(self, angle: mpmath.mpf) -> mpmath.mpf:
        """``theta - angle`` at 200 bits."""
        fraction = Fraction(float(angle / mpmath.pi)).limit_denominator(64)
        with working_precision(200):
            return (self.turn - mpmath.mpf(fraction.numerator) / fraction.denominator) * mpmath.pi

    def on(self, angle: mpmath.mpf) -> bool:
        """Whether the ray is the line of the argument ``angle``."""
        return bool(abs(self._offset(angle)) < _ON_LINE)

    def doubtful(self, *angles: mpmath.mpf) -> bool:
        """Whether the ray is near one of the lines ``angles`` but not on
        it (its formula is then not decided)."""
        return any(_ON_LINE <= abs(self._offset(a)) < _NEAR_LINE for a in angles)

    def inside(self, low: mpmath.mpf, high: mpmath.mpf) -> bool:
        """Whether ``low < theta < high`` (off both ends)."""
        return bool(self._offset(low) >= _ON_LINE and self._offset(high) <= -_ON_LINE)

    def terms(self, n: int, scale: Rational = ONE) -> int:
        """The number of terms in ``1/w`` for a relative order ``x**n``,
        ``w = z**scale``."""
        step = Rational(self.rho.p * scale.p, self.rho.q * scale.q)
        count = -((-n * step.q) // step.p)
        return max(1, min(_MOST_TERMS, count))


def _side(z: Expr, x: Symbol) -> Optional[int]:
    """The side of the negative axis ``z`` is on for small positive ``x``
    (see :class:`Ray`)."""
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions.elementary.complexes import im
    positive = Dummy('x', positive=True)
    at = z.subs(x, positive)
    if not isinstance(at, Expr):
        return None
    if at.is_extended_real is True:
        # (negative for small x: its leading term is)
        return 1
    part = im(at)
    if part.is_extended_positive is True:
        return 1
    if part.is_extended_negative is True:
        return -1
    return None


def ray(z: Expr, x: Symbol, logx: Optional[Expr]) -> Optional[Ray]:
    """The :class:`Ray` of ``z`` as ``x -> 0+``; ``None`` when ``z`` does not
    go to infinity as a power of ``x`` along a ray of known direction."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.elementary.exponential import ExpPolar
    try:
        c, e = z.leadterm(x, logx=logx, cdir=ONE)
    except (ValueError, NotImplementedError, ZeroDivisionError, TypeError):
        return None
    if not isinstance(e, Rational) or e >= 0 or x in c.free_symbols or c.has(ExpPolar):
        return None
    rho = Rational(-e.p, e.q)
    turn: Optional[mpmath.mpf] = None
    if c.free_symbols:
        if c.is_extended_positive is True:
            turn = mpmath.mpf(0)
        elif c.is_extended_negative is True:
            turn = mpmath.mpf(1)
    else:
        value = numeric_value(c, 200)
        if value is not None and value != 0:
            with working_precision(200):
                turn = mpmath.arg(value) / mpmath.pi
    if turn is None:
        return None
    return Ray(rho, turn, _side(z, x) if abs(1 - turn) < _NEAR_LINE else None)


def hankel_coefficient(nu: Expr, k: int) -> Expr:
    """Hankel's ``a_k(nu) = prod(4*nu**2 - (2*j - 1)**2, j <= k)/(k!*8**k)``
    ([DLMF]_ 10.17.1)."""
    from math import factorial
    four_nu2 = mul(Integer(4), pow(nu, Integer(2)))
    factors = [sub(four_nu2, Integer((2 * j - 1)**2)) for j in range(1, k + 1)]
    return div(mul(*factors), Integer(factorial(k) * 8**k))


def _terminates(nu: Expr) -> Optional[int]:
    """``N`` when ``a_k(nu) = 0`` for every ``k > N`` (``nu`` a half
    integer, ``N = |nu| - 1/2``); ``None`` otherwise."""
    twice = mul(Integer(2), nu)
    if isinstance(twice, Integer) and twice.p % 2 != 0:
        return (abs(twice.p) - 1) // 2
    return None


def _order(term: Expr, x: Symbol) -> Expr:
    from sympy_extras.core.order import order
    return order(term, x)


def _hankel_sum(nu: Expr, z: Expr, count: int, x: Symbol, unit: Expr) -> Expr:
    """``sum(unit**k*a_k(nu)/z**k, k < count) + O(z**(-count))``, without the
    order term when the series terminates before ``count``."""
    end = _terminates(nu)
    last = count if end is None else min(count, end + 1)
    terms = [mul(pow(unit, Integer(k)), hankel_coefficient(nu, k), pow(z, Integer(-k))) for k in range(last)]
    if end is not None and end < count:
        return add(*terms)
    return add(*terms, _order(pow(z, Integer(-count)), x))


def _omega(nu: Expr, z: Expr) -> Expr:
    return sub(z, add(mul(nu, pi, HALF), div(pi, Integer(4))))


def _hankel(kind: int, nu: Expr, z: Expr, count: int, x: Symbol) -> Expr:
    """The expansion of ``hankel1`` (``kind = 1``) or ``hankel2`` (``kind =
    2``) with the principal powers of ``z`` ([DLMF]_ 10.17.5, 10.17.6)."""
    from sympy_extras.functions.elementary.exponential import exp
    unit: Expr = I if kind == 1 else mul(MINUS_ONE, I)
    wave = exp(mul(unit, _omega(nu, z)))
    return mul(sqrt(div(Integer(2), pi)), pow(z, -HALF), wave, _hankel_sum(nu, z, count, x, unit))


def _waves(kind: str, nu: Expr, z: Expr, count: int, x: Symbol) -> Expr:
    """The expansions of ``besselj`` (``kind = 'J'``) and ``bessely``
    (``'Y'``) on the positive real axis ([DLMF]_ 10.17.3, 10.17.4)."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    end = _terminates(nu)
    last = count if end is None else min(count, end + 1)
    even = add(*[mul(Integer((-1)**(k // 2)), hankel_coefficient(nu, k), pow(z, Integer(-k)))
                 for k in range(0, last, 2)])
    odd = add(*[mul(Integer((-1)**(k // 2)), hankel_coefficient(nu, k), pow(z, Integer(-k)))
                for k in range(1, last, 2)])
    omega = _omega(nu, z)
    if kind == 'J':
        body = sub(mul(cos(omega), even), mul(sin(omega), odd))
    else:
        body = add(mul(sin(omega), even), mul(cos(omega), odd))
    if end is None or end >= count:
        body = add(body, _order(pow(z, Integer(-count)), x))
    return mul(sqrt(div(Integer(2), pi)), pow(z, -HALF), body)


def _cos_pi(nu: Expr) -> Expr:
    from sympy_extras.functions.elementary.trigonometric import cos
    return cos(mul(pi, nu))


def _exp_i_pi(nu: Expr, sign: int = 1) -> Expr:
    from sympy_extras.functions.elementary.exponential import exp
    return exp(mul(Integer(sign), I, pi, nu))


def _modified(kind: str, nu: Expr, z: Expr, count: int, x: Symbol, sign: int) -> Expr:
    """``exp(z)``-part (``kind = 'I+'``), the ``exp(-z)``-part of
    ``besseli`` with ``s = sign`` (``'I-'``) or ``besselk`` (``'K'``)
    ([DLMF]_ 10.40.2, 10.40.5)."""
    from sympy_extras.functions.elementary.exponential import exp
    if kind == 'K':
        return mul(sqrt(div(pi, Integer(2))), pow(z, -HALF), exp(mul(MINUS_ONE, z)), _hankel_sum(nu, z, count, x, ONE))
    root = div(ONE, sqrt(mul(Integer(2), pi)))
    if kind == 'I+':
        return mul(root, pow(z, -HALF), exp(z), _hankel_sum(nu, z, count, x, MINUS_ONE))
    return mul(Integer(sign), I, _exp_i_pi(nu, sign), root, pow(z, -HALF), exp(mul(MINUS_ONE, z)),
               _hankel_sum(nu, z, count, x, ONE))


def _integer(nu: Expr) -> bool:
    return nu.is_integer is True


def bessel_at_infinity(kind: str, nu: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``besselj`` (``kind`` ``'J'``), ``bessely`` (``'Y'``),
    ``hankel1`` (``'H1'``), ``hankel2`` (``'H2'``), ``besseli`` (``'I'``) or
    ``besselk`` (``'K'``) of the order ``nu`` (free of ``x``) at an argument
    ``z`` going to infinity as ``x -> 0+``, to the relative order ``x**n``;
    ``None`` where it is not known (see the module)."""
    if nu.has(x):
        return None
    way = ray(z, x, logx)
    if way is None:
        return None
    count = way.terms(n)
    half_pi = mpmath.pi / 2
    if way.doubtful(mpmath.mpf(0), half_pi, -half_pi, +mpmath.pi):
        return None
    if way.on(+mpmath.pi):
        # on the cut: by the functions of -z (DLMF 10.11.2, 10.11.5), on the side of the cut z is on
        minus_z = mul(MINUS_ONE, z)
        if kind == 'J' and _integer(nu):
            return mul(pow(MINUS_ONE, nu), _waves('J', nu, minus_z, count, x))
        if kind == 'K':
            # (DLMF 10.40.2 holds for |theta| < 3*pi/2: the principal powers on either side)
            return _modified('K', nu, z, count, x, 1)
        side = way.side
        if side is None:
            return None
        if kind == 'J':
            return mul(_exp_i_pi(nu, side), _waves('J', nu, minus_z, count, x))
        if kind == 'Y':
            return add(mul(_exp_i_pi(nu, -side), _waves('Y', nu, minus_z, count, x)),
                       mul(Integer(2 * side), I, _cos_pi(nu), _waves('J', nu, minus_z, count, x)))
        if kind in ('H1', 'H2'):
            own = 1 if kind == 'H1' else 2
            if (own == 1) == (side == 1):
                return _hankel(own, nu, z, count, x)
            return add(mul(Integer(2), _cos_pi(nu), _hankel(own, nu, minus_z, count, x)),
                       mul(_exp_i_pi(nu, side), _hankel(3 - own, nu, minus_z, count, x)))
        if kind == 'I':
            return _modified('I-', nu, z, count, x, side)
        return None
    if kind in ('J', 'Y'):
        if way.on(mpmath.mpf(0)):
            return _waves(kind, nu, z, count, x)
        if way.theta > 0:
            # above the axis hankel2 grows: besselj ~ hankel2/2, bessely ~ I*hankel2/2
            return mul(HALF if kind == 'J' else mul(HALF, I), _hankel(2, nu, z, count, x))
        return mul(HALF if kind == 'J' else mul(Rational(-1, 2), I), _hankel(1, nu, z, count, x))
    if kind == 'H1':
        return _hankel(1, nu, z, count, x)
    if kind == 'H2':
        return _hankel(2, nu, z, count, x)
    if kind == 'K':
        return _modified('K', nu, z, count, x, 1)
    if kind == 'I':
        sign = 1 if way.theta > 0 else -1
        if way.inside(-half_pi, half_pi):
            return _modified('I+', nu, z, count, x, sign)
        if way.on(half_pi) or way.on(-half_pi):
            return add(_modified('I+', nu, z, count, x, sign), _modified('I-', nu, z, count, x, sign))
        return _modified('I-', nu, z, count, x, sign)
    return None


def spherical_at_infinity(kind: str, nu: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``jn`` (``kind`` ``'j'``), ``yn`` (``'y'``), ``hn1``
    (``'h1'``) or ``hn2`` (``'h2'``) at an argument going to infinity:
    the closed form for an integer order, else ``sqrt(pi/2)*z**(-1/2)``
    times the expansion of the order ``nu + 1/2``."""
    from .bessel import _spherical_by_waves
    if nu.has(x):
        return None
    parts: dict[str, tuple[Expr, Expr]] = {'j': (ONE, ZERO), 'y': (ZERO, ONE), 'h1': (ONE, I),
                                           'h2': (ONE, mul(MINUS_ONE, I))}
    if isinstance(nu, Integer) and abs(nu.p) <= 64:
        if ray(z, x, logx) is None:
            return None
        return _spherical_by_waves(nu.p, z, parts[kind])
    cylinder = {'j': 'J', 'y': 'Y', 'h1': 'H1', 'h2': 'H2'}[kind]
    found = bessel_at_infinity(cylinder, add(nu, HALF), z, x, n, logx)
    if found is None:
        return None
    return mul(sqrt(div(pi, Integer(2))), pow(z, -HALF), found)


def kelvin_at_infinity(name: str, nu: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``ber``, ``bei``, ``ker`` or ``kei`` (``name``) at a
    real argument going to ``+oo`` (see the module); ``None`` elsewhere."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    if nu.has(x):
        return None
    way = ray(z, x, logx)
    if way is None or not way.on(mpmath.mpf(0)):
        return None
    count = way.terms(n)
    s2 = sqrt(Integer(2))
    first = name in ('ber', 'bei')
    shift = div(pi, Integer(8))
    phase0 = add(div(z, s2), mul(nu, pi, HALF), mul(MINUS_ONE, shift) if first else shift)
    step = div(mul(Integer(3) if first else ONE, pi), Integer(4))
    trig = cos if name in ('ber', 'ker') else sin
    end = _terminates(nu)
    last = count if end is None else min(count, end + 1)
    terms = [mul(hankel_coefficient(nu, k), pow(z, Integer(-k)), trig(add(phase0, mul(Integer(k), step))))
             for k in range(last)]
    body = add(*terms)
    if end is None or end >= count:
        body = add(body, _order(pow(z, Integer(-count)), x))
    if first:
        return mul(exp(div(z, s2)), div(ONE, sqrt(mul(Integer(2), pi))), pow(z, -HALF), body)
    sign = ONE if name == 'ker' else MINUS_ONE
    return mul(sign, sqrt(div(pi, Integer(2))), pow(z, -HALF), exp(mul(MINUS_ONE, div(z, s2))), body)


def _struve_tail(nu: Expr, z: Expr, count: int, x: Symbol, modified: bool) -> Expr:
    """``struveh - bessely`` (or ``struvel - besseli``) to ``count`` terms
    ([DLMF]_ 11.6.1, 11.6.2)."""
    from .gamma_functions import gamma
    # (a symbolic order: the power (z/2)**(nu - 1) a factor, the order term relative to it)
    symbolic = bool(nu.free_symbols)
    terms: list[Expr] = []
    for k in range(count):
        upper = add(nu, HALF, Integer(-k))
        if upper.is_integer is True and upper.is_nonpositive is True:
            continue  # 1/gamma at a pole
        sign = Integer((-1)**(k + 1)) if modified else ONE
        power = pow(mul(z, HALF), Integer(-2 * k)) if symbolic else pow(mul(z, HALF), add(nu, Integer(-2 * k - 1)))
        terms.append(mul(sign, gamma(add(Integer(k), HALF)), power, div(ONE, mul(pi, gamma(upper)))))
    if symbolic:
        return mul(pow(mul(z, HALF), sub(nu, ONE)), add(*terms, _order(pow(z, Integer(-2 * count)), x)))
    return add(*terms, _order(pow(z, add(nu, Integer(-2 * count - 1))), x))


def struve_at_infinity(modified: bool, nu: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``struveh`` (``struvel`` when ``modified``) at an
    argument going to infinity: ``bessely`` and its tail for ``|theta| <
    pi``, ``besseli`` and its tail for ``|theta| < pi/2``."""
    if nu.has(x):
        return None
    way = ray(z, x, logx)
    if way is None:
        return None
    limit_angle = mpmath.pi / 2 if modified else +mpmath.pi
    if not way.inside(-limit_angle, limit_angle):
        return None
    bessel = bessel_at_infinity('I' if modified else 'Y', nu, z, x, n, logx)
    if bessel is None:
        return None
    return add(bessel, _struve_tail(nu, z, way.terms(n, Integer(2)), x, modified))


def _anger_a(nu: Expr, z: Expr, count: int, x: Symbol) -> Expr:
    """``A_nu(z) ~ 1/pi*sum(c_k*k!/z**(k + 1))`` (see the module)."""
    terms: list[Expr] = []
    nu2 = pow(nu, Integer(2))
    even: Expr = ONE
    odd: Expr = mul(MINUS_ONE, nu)
    for k in range(count):
        if k % 2 == 0:
            j = k // 2
            if j > 0:
                even = mul(even, sub(nu2, Integer((2 * j - 1)**2)))
            coefficient = even
        else:
            j = (k - 1) // 2
            if j > 0:
                odd = mul(odd, sub(nu2, Integer(4 * j * j)))
            coefficient = odd
        terms.append(mul(coefficient, pow(z, Integer(-k - 1))))
    return mul(div(ONE, pi), add(*terms, _order(pow(z, Integer(-count - 1)), x)))


def anger_weber_at_infinity(name: str, nu: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``angerj`` (``name`` ``'J'``) or ``webere`` (``'E'``)
    at an argument going to infinity with ``|theta| < pi/2``."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    if nu.has(x):
        return None
    way = ray(z, x, logx)
    if way is None or not way.inside(-mpmath.pi / 2, mpmath.pi / 2):
        return None
    count = way.terms(n)
    if name == 'J':
        bessel = bessel_at_infinity('J', nu, z, x, n, logx)
        if bessel is None:
            return None
        return add(bessel, mul(sin(mul(pi, nu)), _anger_a(nu, z, count, x)))
    bessel = bessel_at_infinity('Y', nu, z, x, n, logx)
    if bessel is None:
        return None
    return add(mul(MINUS_ONE, bessel), mul(MINUS_ONE, cos(mul(pi, nu)), _anger_a(nu, z, count, x)),
               mul(MINUS_ONE, _anger_a(mul(MINUS_ONE, nu), z, count, x)))


def lommel_at_infinity(first: bool, mu: Expr, nu: Expr, z: Expr, x: Symbol, n: int,
                       logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``lommels1`` (``first``) or ``lommels2`` at an
    argument going to infinity with ``|theta| < pi``."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from .gamma_functions import gamma
    if mu.has(x) or nu.has(x):
        return None
    way = ray(z, x, logx)
    if way is None or not way.inside(-mpmath.pi, +mpmath.pi):
        return None
    count = way.terms(n, Integer(2))
    terms: list[Expr] = []
    coefficient: Expr = ONE
    nu2 = pow(nu, Integer(2))
    ended = False
    for k in range(count):
        if k > 0:
            coefficient = mul(coefficient, sub(pow(sub(mu, Integer(2 * k - 1)), Integer(2)), nu2))
        if coefficient.is_zero is True:
            ended = True
            break
        terms.append(mul(Integer((-1)**k), coefficient, pow(z, sub(mu, Integer(2 * k + 1)))))
    algebraic = add(*terms) if ended else add(*terms, _order(pow(z, sub(mu, Integer(2 * count + 1))), x))
    if not first:
        return algebraic
    low, high = div(add(sub(mu, nu), ONE), Integer(2)), div(add(mu, nu, ONE), Integer(2))
    for g in (low, high):
        if g.is_integer is not False and g.is_positive is not True:
            return None  # (a pole of the factor, or perhaps one)
    j = bessel_at_infinity('J', nu, z, x, n, logx)
    y = bessel_at_infinity('Y', nu, z, x, n, logx)
    if j is None or y is None:
        return None
    angle = mul(sub(mu, nu), pi, HALF)
    factor = mul(pow(Integer(2), sub(mu, ONE)), gamma(low), gamma(high))
    return sub(algebraic, mul(factor, sub(mul(sin(angle), j), mul(cos(angle), y))))


def _airy_u(k: int) -> Expr:
    """``u_k = gamma(3k + 1/2)/(54**k*k!*gamma(k + 1/2))`` ([DLMF]_ 9.7.2)."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from .gamma_functions import gamma
    return div(gamma(Rational(6 * k + 1, 2)), mul(pow(Integer(54), Integer(k)), factorial(Integer(k)),
                                                    gamma(Rational(2 * k + 1, 2))))


def _airy_v(k: int) -> Expr:
    """``v_k = -(6k + 1)/(6k - 1)*u_k`` ([DLMF]_ 9.7.2)."""
    return mul(Rational(-(6 * k + 1), 6 * k - 1), _airy_u(k))


def _airy_sum(z: Expr, count: int, x: Symbol, derivative: bool, sign: int) -> Expr:
    """``sum(sign**k*c_k/zeta**k) + O(zeta**(-count))``, ``c = v`` for the
    derivatives, ``u`` otherwise."""
    zeta = mul(Rational(2, 3), pow(z, Rational(3, 2)))
    coefficients: Callable[[int], Expr] = _airy_v if derivative else _airy_u
    terms = [mul(Integer(sign**k), coefficients(k), pow(zeta, Integer(-k))) for k in range(count)]
    return add(*terms, _order(pow(zeta, Integer(-count)), x))


def _airy_parts(name: str, z: Expr, count: int, x: Symbol) -> tuple[Expr, Expr]:
    """``(decaying, growing)``: the ``exp(-zeta)`` form of ``airyai``
    (``airyaiprime``) and the ``exp(zeta)`` form of ``airybi``
    (``airybiprime``) ([DLMF]_ 9.7.5 - 9.7.8)."""
    from sympy_extras.functions.elementary.exponential import exp
    derivative = name.endswith('prime')
    zeta = mul(Rational(2, 3), pow(z, Rational(3, 2)))
    power = pow(z, Rational(1, 4) if derivative else Rational(-1, 4))
    root = sqrt(pi)
    decaying = mul(Integer(-1 if derivative else 1), div(power, mul(Integer(2), root)), exp(mul(MINUS_ONE, zeta)),
                   _airy_sum(z, count, x, derivative, -1))
    growing = mul(div(power, root), exp(zeta), _airy_sum(z, count, x, derivative, 1))
    return decaying, growing


def _airy_negative_axis(name: str, z: Expr, count: int, x: Symbol) -> Expr:
    """``airyaiprime`` and ``airybiprime`` at ``z = -w``, ``w -> +oo``
    ([DLMF]_ 9.7.10, 9.7.12)."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    w = mul(MINUS_ONE, z)
    zeta = mul(Rational(2, 3), pow(w, Rational(3, 2)))
    even = add(*[mul(Integer((-1)**(k // 2)), _airy_v(k), pow(zeta, Integer(-k))) for k in range(0, count, 2)])
    odd = add(*[mul(Integer((-1)**(k // 2)), _airy_v(k), pow(zeta, Integer(-k))) for k in range(1, count, 2)])
    phase = sub(zeta, div(pi, Integer(4)))
    if name == 'airyaiprime':
        body = sub(mul(sin(phase), even), mul(cos(phase), odd))
    else:
        body = add(mul(cos(phase), even), mul(sin(phase), odd))
    return mul(div(pow(w, Rational(1, 4)), sqrt(pi)), add(body, _order(pow(zeta, Integer(-count)), x)))


def airy_at_infinity(name: str, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``airyai``, ``airybi``, ``airyaiprime`` or
    ``airybiprime`` (``name``) at an argument going to infinity off the
    negative axis (the derivatives on it too); ``None`` elsewhere."""
    way = ray(z, x, logx)
    if way is None:
        return None
    third = mpmath.pi / 3
    if way.doubtful(+mpmath.pi, third, -third, mpmath.mpf(0)):
        return None
    count = way.terms(n, Rational(3, 2))
    if way.on(+mpmath.pi):
        if name in ('airyaiprime', 'airybiprime'):
            return _airy_negative_axis(name, z, count, x)
        return None
    decaying, growing = _airy_parts(name, z, count, x)
    if name in ('airyai', 'airyaiprime'):
        return decaying
    sign = ONE if way.theta > 0 else MINUS_ONE
    if way.inside(-third, third):
        return growing
    if way.on(third) or way.on(-third):
        return add(growing, mul(sign, I, decaying))
    return mul(sign, I, decaying)
