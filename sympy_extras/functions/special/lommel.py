r"""The Lommel functions ``lommels1(mu, nu, z)`` = :math:`s_{\mu,\nu}(z)`
and ``lommels2(mu, nu, z)`` = :math:`S_{\mu,\nu}(z)` on the typed core
(``LommelS1``, ``LommelS2`` are the unevaluated nodes).

Definitions (DLMF 11.9.3, 11.9.5)::

    lommels1(mu, nu, z) = z**(mu + 1)/((mu + 1)**2 - nu**2)*hyper([1], [(mu - nu + 3)/2, (mu + nu + 3)/2], -z**2/4)
    lommels2(mu, nu, z) = lommels1(mu, nu, z) + 2**(mu - 1)*gamma((mu - nu + 1)/2)*gamma((mu + nu + 1)/2)
                          *(sin((mu - nu)*pi/2)*besselj(nu, z) - cos((mu - nu)*pi/2)*bessely(nu, z))

``lommels1`` is not defined when ``mu + nu`` or ``mu - nu`` is an odd
negative integer (the problem is not defined there: no case is made);
both are even in ``nu`` (DLMF 11.9.6), which the evaluation makes nonnegative in form
(``lommels1(mu, -nu, z) = lommels1(mu, nu, z)``). ``lommels1(mu, nu, 0) =
0`` for ``re(mu) > -1``; a minus sign is taken out of the argument of
``lommels1`` (``z**(mu + 1)`` times an even function). The derivative is
Watson, section 10.7 (``s' = (mu + nu - 1)*s(mu - 1, nu - 1) - nu/z*s``, the
other recurrence ``s' = (mu - nu - 1)*s(mu - 1, nu + 1) + nu/z*s`` where
the first coefficient vanishes); the numerical values are mpmath's
``lommels1``, ``lommels2``. The G-function forms (derived from the
series as in Prudnikov–Brychkov–Marichev vol. 3, section 8.4; checked
numerically) are in :mod:`._rewrites_mb`::

    lommels1(mu, nu, z) = z**(mu + 1)*gamma((mu - nu + 1)/2)*gamma((mu + nu + 1)/2)/4
                          *meijerg([0], [], [0], [(nu - mu - 1)/2, -(nu + mu + 1)/2], z**2/4)
    lommels2(mu, nu, z) = 2**(mu - 1)/(gamma((1 - mu + nu)/2)*gamma((1 - mu - nu)/2))
                          *meijerg([(mu + 1)/2], [], [(mu + 1)/2, nu/2, -nu/2], [], polar_lift(z)**2/4)

the second not defined where ``mu - nu`` or ``mu + nu`` is an odd positive
integer (cases there, with the definition above).

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import lommels1, lommels2, Hyper
>>> mu, nu, z = Symbol('mu'), Symbol('nu'), Symbol('z')
>>> lommels1(mu, -nu, z), lommels1(2, 1, 0)
(lommels1(mu, nu, z), 0)
>>> lommels1(mu, nu, z).diff(z)
-nu*lommels1(mu, nu, z)/z + (mu + nu - 1)*lommels1(mu - 1, nu - 1, z)
>>> lommels1(2, 1, z).rewrite(Hyper)
z**3*hyper((1,), (2, 3), -z**2/4)/8
>>> lommels1(2, 1, 1).evalf(15), lommels2(2, 1, 1).evalf(15)
(0.119898828510133, 1.00000000000000)

References
==========

.. [1] NIST Digital Library of Mathematical Functions, 11.9,
   https://dlmf.nist.gov/11.9
.. [2] G. N. Watson, A Treatise on the Theory of Bessel Functions, 2nd
   ed., Cambridge (1944), section 10.7.
.. [3] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, Integrals and
   Series, vol. 3: More Special Functions, Gordon and Breach (1990),
   section 8.4.
"""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.symbol import Symbol

from ._mb_common import OrderArgumentFunction, mp_value, series_at_zero

__all__ = ['LommelS1', 'LommelS2', 'lommels1', 'lommels2', 'lommel_hyper_form', 'lommel_bessel_part']

ONE = Integer(1)
HALF = Rational(1, 2)


def lommel_hyper_form(mu: Expr, nu: Expr, z: Expr) -> Expr:
    """``lommels1(mu, nu, z)`` as a ``hyper`` (DLMF 11.9.3)."""
    from sympy_extras.functions.special.hyper import hyper
    return z**(mu + 1) / ((mu + 1)**2 - nu**2) * hyper([ONE], [(mu - nu + 3) / 2, (mu + nu + 3) / 2], -z**2 / 4)


def lommel_bessel_part(mu: Expr, nu: Expr, z: Expr) -> Expr:
    """``lommels2(mu, nu, z) - lommels1(mu, nu, z)`` (DLMF 11.9.5)."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.bessel import besselj, bessely
    from sympy_extras.functions.special.gamma_functions import gamma
    angle = (mu - nu) * pi / 2
    return 2**(mu - 1) * gamma((mu - nu + 1) / 2) * gamma((mu + nu + 1) / 2) \
        * (sin(angle) * besselj(nu, z) - cos(angle) * bessely(nu, z))


class _LommelBase(OrderArgumentFunction):
    """The common rules of the Lommel functions ``f(mu, nu, z)``."""

    nargs = frozenset({3})
    call_nargs = frozenset({3})

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 3:
            return OrderArgumentFunction.fdiff(self, argindex)
        mu, nu, z = self.args
        assert isinstance(mu, Expr) and isinstance(nu, Expr) and isinstance(z, Expr)
        cls = type(self)
        if (mu + nu - 1).is_zero is True:
            # (the coefficient of the first recurrence vanishes, its
            # function is not defined)
            return (mu - nu - 1) * cls.apply(mu - 1, nu + 1, z) + nu / z * self
        return (mu + nu - 1) * cls.apply(mu - 1, nu - 1, z) - nu / z * self

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity (DLMF 11.9.5,
        11.9.9; :mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import lommel_at_infinity
        mu, nu, z = self.args
        assert isinstance(mu, Expr) and isinstance(nu, Expr) and isinstance(z, Expr)
        found = lommel_at_infinity(self.function_name == 'lommels1', mu, nu, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found


class LommelS1(_LommelBase):
    """The Lommel function ``lommels1(mu, nu, z)``, unevaluated
    (``lommels1`` evaluates)."""

    function_name = 'lommels1'

    @classmethod
    def entire_in_argument(cls, parameters: Sequence[Expr]) -> bool:
        return parameters[0].is_integer is True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        from sympy_extras.functions.elementary.complexes import re
        mu, nu, z = args
        if nu.could_extract_minus_sign():
            return lommels1(mu, -nu, z)
        if z.is_zero and (re(mu) + 1).is_positive is True:
            return Integer(0)
        if z.could_extract_minus_sign():
            minus_z = -z
            return z**(mu + 1) * minus_z**(-mu - 1) * lommels1(mu, nu, minus_z)
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.lommels1(values[0], values[1], values[2]))

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        mu, nu, z = self.args
        assert isinstance(mu, Expr) and isinstance(nu, Expr) and isinstance(z, Expr)
        return series_at_zero(self, lambda: lommel_hyper_form(mu, nu, z), x, n, logx, cdir)


class LommelS2(_LommelBase):
    """The Lommel function ``lommels2(mu, nu, z)``, unevaluated
    (``lommels2`` evaluates)."""

    function_name = 'lommels2'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        mu, nu, z = args
        if nu.could_extract_minus_sign():
            return lommels2(mu, -nu, z)
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.lommels2(values[0], values[1], values[2]))

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        mu, nu, z = self.args
        assert isinstance(mu, Expr) and isinstance(nu, Expr) and isinstance(z, Expr)

        def form() -> Optional[Expr]:
            from sympy_extras.functions.elementary.trigonometric import cos, sin
            from sympy_extras.functions.special.bessel import besselj, bessely
            from sympy_extras.functions.special.gamma_functions import gamma
            if nu.is_integer is False:
                # bessely by besselj, whose series are known for any order
                y = (besselj(nu, z) * cos(nu * pi) - besselj(-nu, z)) / sin(nu * pi)
            elif nu.is_integer is True:
                y = bessely(nu, z)
            else:
                return None
            angle = (mu - nu) * pi / 2
            factor = 2**(mu - 1) * gamma((mu - nu + 1) / 2) * gamma((mu + nu + 1) / 2)
            if factor.is_finite is not True:
                return None
            return lommel_hyper_form(mu, nu, z) + factor * (sin(angle) * besselj(nu, z) - cos(angle) * y)
        return series_at_zero(self, form, x, n, logx, cdir)


def lommels1(mu: ExprLike, nu: ExprLike, z: ExprLike) -> Expr:
    """``lommels1(mu, nu, z)``, the Lommel function ``s``, evaluated."""
    return LommelS1.apply(to_expr(mu), to_expr(nu), to_expr(z))


def lommels2(mu: ExprLike, nu: ExprLike, z: ExprLike) -> Expr:
    """``lommels2(mu, nu, z)``, the Lommel function ``S``, evaluated."""
    return LommelS2.apply(to_expr(mu), to_expr(nu), to_expr(z))
