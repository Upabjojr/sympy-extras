r"""The Struve functions ``struveh(nu, z)`` = :math:`\mathbf{H}_\nu(z)`,
``struvel(nu, z)`` = :math:`\mathbf{L}_\nu(z)` and the Anger and Weber
functions ``angerj(nu, z)`` = :math:`\mathbf{J}_\nu(z)`, ``webere(nu, z)``
= :math:`\mathbf{E}_\nu(z)` on the typed core (``StruveH``, ``StruveL``,
``AngerJ``, ``WeberE`` are the unevaluated nodes).

Definitions (DLMF 11.2.1, 11.2.2, 11.10.1, 11.10.2)::

    struveh(nu, z) = (z/2)**(nu + 1)*Sum((-1)**k*(z/2)**(2*k)/(gamma(k + 3/2)*gamma(k + nu + 3/2)), (k, 0, oo))
    struvel(nu, z) = (z/2)**(nu + 1)*Sum((z/2)**(2*k)/(gamma(k + 3/2)*gamma(k + nu + 3/2)), (k, 0, oo))
    angerj(nu, z) = Integral(cos(nu*t - z*sin(t)), (t, 0, pi))/pi
    webere(nu, z) = Integral(sin(nu*t - z*sin(t)), (t, 0, pi))/pi

with the principal branch of ``(z/2)**(nu + 1)`` (a cut on the negative
real axis unless ``nu`` is an integer); the Anger and Weber functions are
entire in ``nu`` and ``z``.

The evaluation rules: the values at ``z = 0``, a minus sign taken out of
the argument (DLMF 11.4.16, 11.4.17 for Struve, 11.10.12 for Anger and Weber),
``struveh(-n - 1/2, z) = (-1)**n*besselj(n + 1/2, z)`` and
``struvel(-n - 1/2, z) = besseli(n + 1/2, z)`` (DLMF 11.4.3, 11.4.4),
the positive half-integer orders with elementary functions (DLMF 11.4.5,
11.4.7 and the recurrences 11.4.23, 11.4.25, as Mathematica does; not
SymPy's convention for ``besselj``, which waits for ``expand_func``: the
formulas of ``hyperexpand`` would otherwise leave ``struvel(1/2, ...)``
where they gave ``cosh`` before), ``struveh(n, I*z) = I**(n +
1)*struvel(n, z)`` and ``struvel(n, I*z) = I**(n + 1)*struveh(n, z)`` for
an integer ``n`` (from the series DLMF 11.2.1, 11.2.2),
``angerj(n, z) = besselj(n, z)`` for an integer ``n``, ``webere(0, z) =
-struveh(0, z)``, ``webere(1, z) = 2/pi - struveh(1, z)`` (DLMF 11.10.29,
11.10.26). The derivatives are DLMF 11.4.27 and 11.10.34, 11.10.35 (written
``struveh(nu - 1, z) - nu/z*struveh(nu, z)``, and ``(angerj(nu - 1, z) -
angerj(nu + 1, z))/2``); the numerical values are mpmath's ``struveh``,
``struvel``, ``angerj``, ``webere``. The rewrites to ``hyper`` and
``meijerg`` (DLMF 11.2.1, 11.2.2, 11.10.8–11.10.11; the G-function forms
derived from them as in Prudnikov–Brychkov–Marichev vol. 3, section 8.4,
and checked numerically) are in :mod:`._rewrites_mb`.

Examples
========

>>> from sympy_extras.core import Symbol, Rational
>>> from sympy_extras.functions import struveh, struvel, angerj, webere
>>> from sympy_extras.functions import Hyper, MeijerG
>>> nu, z = Symbol('nu'), Symbol('z')
>>> struveh(nu, 0), angerj(2, z), webere(0, z), struveh(Rational(-1, 2), z)
(struveh(nu, 0), besselj(2, z), -struveh(0, z), besselj(1/2, z))
>>> struveh(nu, z).diff(z)
-nu*struveh(nu, z)/z + struveh(nu - 1, z)
>>> struveh(1, z).rewrite(Hyper)
2*z**2*hyper((1,), (3/2, 5/2), -z**2/4)/(3*pi)
>>> struveh(nu, z).rewrite(MeijerG)
(z/2)**(nu + 1)*meijerg(((0,), ()), ((0,), (-1/2, -nu - 1/2)), z**2/4)
>>> struveh(2, Rational(1, 2)).evalf(15)
0.00524235778020645
>>> struvel(Rational(1, 2), z)
sqrt(2)*cosh(z)/(sqrt(pi)*sqrt(z)) - sqrt(2)/(sqrt(pi)*sqrt(z))

References
==========

.. [1] NIST Digital Library of Mathematical Functions, chapter 11,
   https://dlmf.nist.gov/11
.. [2] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, Integrals and
   Series, vol. 3: More Special Functions, Gordon and Breach (1990),
   section 8.4.
"""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import I, Integer, Rational, pi
from sympy_extras.core.symbol import Symbol

from ._mb_common import OrderArgumentFunction, mp_value, series_at_zero

__all__ = ['StruveH', 'StruveL', 'AngerJ', 'WeberE', 'struveh', 'struvel', 'angerj', 'webere',
           'struve_hyper_form', 'anger_weber_hyper_form', 'struve_half_integer']

ONE = Integer(1)
HALF = Rational(1, 2)
THREE_HALVES = Rational(3, 2)


def _at_zero(nu: Expr) -> Optional[Expr]:
    """``struveh(nu, 0)`` = ``struvel(nu, 0)``: 0 for ``re(nu) > -1``,
    ``2/pi`` at ``nu = -1``."""
    from sympy_extras.functions.elementary.complexes import re
    if (re(nu) + 1).is_positive is True:
        return Integer(0)
    if nu == Integer(-1):
        return 2 / pi
    return None


def _negative_half_integer(nu: Expr) -> Optional[int]:
    """``n`` for ``nu = -n - 1/2`` with an integer ``n >= 0``."""
    if isinstance(nu, Rational) and nu.q == 2 and nu.p < 0:
        return (-nu.p - 1) // 2
    return None


def struve_hyper_form(nu: Expr, z: Expr, modified: bool) -> Expr:
    """``(z/2)**(nu + 1)/(gamma(3/2)*gamma(nu + 3/2))*hyper([1], [3/2, nu +
    3/2], -z**2/4)`` (``+z**2/4`` for ``struvel``), DLMF 11.2.1, 11.2.2;
    not defined when ``nu + 3/2`` is an integer ``<= 0``."""
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import hyper
    w = z**2 / 4
    return (z / 2)**(nu + 1) / (gamma(THREE_HALVES) * gamma(nu + THREE_HALVES)) \
        * hyper([ONE], [THREE_HALVES, nu + THREE_HALVES], w if modified else -w)


def anger_weber_hyper_form(nu: Expr, z: Expr, weber: bool) -> tuple[Expr, Expr]:
    """The two parts ``(c1*S1, c2*S2)`` of DLMF 11.10.8–11.10.11, whose sum
    is ``angerj(nu, z)`` (``webere(nu, z)``)::

        S1 = hyper([1], [1 + nu/2, 1 - nu/2], -z**2/4)/(gamma(1 + nu/2)*gamma(1 - nu/2))
        S2 = z/2*hyper([1], [3/2 + nu/2, 3/2 - nu/2], -z**2/4)/(gamma(3/2 + nu/2)*gamma(3/2 - nu/2))

    with ``c1, c2 = cos(nu*pi/2), sin(nu*pi/2)`` (Anger) or ``sin(nu*pi/2),
    -cos(nu*pi/2)`` (Weber); ``S1`` is not defined at the even integers
    ``nu != 0``, ``S2`` at the odd integers ``|nu| >= 3``, where their
    coefficients vanish."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import hyper
    w = -z**2 / 4
    half = nu / 2
    s1 = hyper([ONE], [1 + half, 1 - half], w) / (gamma(1 + half) * gamma(1 - half))
    s2 = z / 2 * hyper([ONE], [THREE_HALVES + half, THREE_HALVES - half], w) \
        / (gamma(THREE_HALVES + half) * gamma(THREE_HALVES - half))
    c, s = cos(pi * half), sin(pi * half)
    if weber:
        return s * s1, -c * s2
    return c * s1, s * s2


def struve_half_integer(nu: Rational, z: Expr, modified: bool) -> Expr:
    """``struveh(nu, z)`` (``struvel``) of a half-integer order ``nu >=
    -1/2`` with elementary functions: DLMF 11.4.5–11.4.8 and the
    recurrences 11.4.23, 11.4.25."""
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.hyperbolic import cosh, sinh
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.gamma_functions import gamma
    factor = sqrt(2 / pi) / sqrt(z)
    if modified:
        low, high = factor * sinh(z), factor * (cosh(z) - 1)
    else:
        low, high = factor * sin(z), factor * (1 - cos(z))
    if nu.p < 0:
        return low.expand()
    for step in range((nu.p - 1) // 2):
        order = Rational(2 * step + 1, 2)  # the order of ``high``
        term = (z / 2)**order / (sqrt(pi) * gamma(order + THREE_HALVES))
        if modified:
            low, high = high, low - 2 * order / z * high - term
        else:
            low, high = high, 2 * order / z * high - low + term
    return high.expand()


class _StruveBase(OrderArgumentFunction):
    """The common rules of ``struveh`` and ``struvel``."""

    nargs = frozenset({2})
    call_nargs = frozenset({2})
    modified: bool = False

    @classmethod
    def entire_in_argument(cls, parameters: Sequence[Expr]) -> bool:
        return parameters[0].is_integer is True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        nu, z = args
        if z.is_zero:
            return _at_zero(nu)
        n = _negative_half_integer(nu)
        if n is not None:
            from sympy_extras.functions.special.bessel import besseli, besselj
            if cls.modified:
                return besseli(-nu, z)
            return Integer(-1)**n * besselj(-nu, z)
        if isinstance(nu, Rational) and nu.q == 2:
            return struve_half_integer(nu, z, cls.modified)
        if z.could_extract_minus_sign():
            minus_z = -z
            return z**(nu + 1) * minus_z**(-nu - 1) * cls.apply(nu, minus_z)
        if nu.is_integer is True:
            # struveh(n, I*z) = I**(n + 1)*struvel(n, z) and the other way round (DLMF 11.2.2)
            rotated = z.extract_multiplicatively(I)
            if rotated is not None and rotated.is_zero is not True:
                other = struveh if cls.modified else struvel
                return I**(nu + 1) * other(nu, rotated)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return OrderArgumentFunction.fdiff(self, argindex)
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        return type(self).apply(nu - 1, z) - nu / z * self

    def _eval_facts(self) -> dict[str, bool]:
        from sympy_extras.core.assumptions import facts_of
        facts = OrderArgumentFunction._eval_facts(self)
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        if facts_of(nu).get('integer') and facts_of(z).get('extended_real') and facts_of(z).get('finite'):
            facts['extended_real'] = True
        return facts

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        return series_at_zero(self, lambda: struve_hyper_form(nu, z, self.modified), x, n, logx, cdir)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity (DLMF 11.6.1,
        11.6.2; :mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import struve_at_infinity
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        found = struve_at_infinity(self.modified, nu, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found


class StruveH(_StruveBase):
    """The Struve function ``struveh(nu, z)``, unevaluated (``struveh``
    evaluates)."""

    function_name = 'struveh'

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.struveh(values[0], values[1]))


class StruveL(_StruveBase):
    """The modified Struve function ``struvel(nu, z)``, unevaluated
    (``struvel`` evaluates)."""

    function_name = 'struvel'
    modified = True

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.struvel(values[0], values[1]))


class AngerJ(OrderArgumentFunction):
    """The Anger function ``angerj(nu, z)``, unevaluated (``angerj``
    evaluates)."""

    function_name = 'angerj'
    nargs = frozenset({2})
    call_nargs = frozenset({2})
    entire = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        from sympy_extras.functions.elementary.trigonometric import sin
        nu, z = args
        if nu.is_integer is True:
            from sympy_extras.functions.special.bessel import besselj
            return besselj(nu, z)
        if z.is_zero and nu.is_zero is False:
            return sin(pi * nu) / (pi * nu)
        if z.could_extract_minus_sign():
            return angerj(-nu, -z)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return OrderArgumentFunction.fdiff(self, argindex)
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        return (angerj(nu - 1, z) - angerj(nu + 1, z)) / 2

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.angerj(values[0], values[1]))

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)

        def form() -> Expr:
            first, second = anger_weber_hyper_form(nu, z, False)
            return first + second
        return series_at_zero(self, form, x, n, logx, cdir)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity (DLMF 11.10.15,
        11.10.16; :mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import anger_weber_at_infinity
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        found = anger_weber_at_infinity('J', nu, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found


class WeberE(OrderArgumentFunction):
    """The Weber function ``webere(nu, z)``, unevaluated (``webere``
    evaluates)."""

    function_name = 'webere'
    nargs = frozenset({2})
    call_nargs = frozenset({2})
    entire = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        from sympy_extras.functions.elementary.trigonometric import cos
        nu, z = args
        if nu.is_zero:
            return -struveh(nu, z)
        if nu == ONE:
            return 2 / pi - struveh(nu, z)
        if z.is_zero and nu.is_zero is False:
            return (1 - cos(pi * nu)) / (pi * nu)
        if z.could_extract_minus_sign():
            return -webere(-nu, -z)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return OrderArgumentFunction.fdiff(self, argindex)
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        return (webere(nu - 1, z) - webere(nu + 1, z)) / 2

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.webere(values[0], values[1]))

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)

        def form() -> Expr:
            first, second = anger_weber_hyper_form(nu, z, True)
            return first + second
        return series_at_zero(self, form, x, n, logx, cdir)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity (DLMF 11.10.15,
        11.10.16; :mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import anger_weber_at_infinity
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        found = anger_weber_at_infinity('E', nu, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found


def struveh(nu: ExprLike, z: ExprLike) -> Expr:
    """``struveh(nu, z)``, the Struve function, evaluated."""
    return StruveH.apply(to_expr(nu), to_expr(z))


def struvel(nu: ExprLike, z: ExprLike) -> Expr:
    """``struvel(nu, z)``, the modified Struve function, evaluated."""
    return StruveL.apply(to_expr(nu), to_expr(z))


def angerj(nu: ExprLike, z: ExprLike) -> Expr:
    """``angerj(nu, z)``, the Anger function, evaluated."""
    return AngerJ.apply(to_expr(nu), to_expr(z))


def webere(nu: ExprLike, z: ExprLike) -> Expr:
    """``webere(nu, z)``, the Weber function, evaluated."""
    return WeberE.apply(to_expr(nu), to_expr(z))
