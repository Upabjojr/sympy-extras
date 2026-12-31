r"""The Kelvin functions ``ber(nu, x)``, ``bei(nu, x)``, ``ker(nu, x)``,
``kei(nu, x)`` on the typed core (``KelvinBer``, ``KelvinBei``,
``KelvinKer``, ``KelvinKei`` are the unevaluated nodes).

Definitions (DLMF 10.61.1, 10.61.2), for ``x > 0``::

    ber(nu, x) + I*bei(nu, x) = besselj(nu, x*exp(3*pi*I/4))
    ker(nu, x) + I*kei(nu, x) = exp(-nu*pi*I/2)*besselk(nu, x*exp(pi*I/4))

continued analytically (as mpmath does): ``ber`` and ``bei`` are
``(x/2)**nu`` times entire functions (DLMF 10.65.1, the principal branch
of the power), ``ker`` and ``kei`` have a cut on the negative real axis.

The evaluation rules: the values at ``x = 0`` (``ber(0, 0) = 1``,
``bei(0, 0) = 0``, ``kei(0, 0) = -pi/4``, ``ker(0, 0) = oo``, ``ber`` and
``bei`` vanish there for ``re(nu) > 0``), an integer order made
nonnegative (``f(-n, x) = (-1)**n*f(n, x)``, DLMF 10.61.8), a minus sign
taken out of the argument of ``ber`` and ``bei``. The derivatives are
DLMF 10.63.2 (``sqrt(2)*ber'(nu, x) = sqrt(2)*nu/x*ber(nu, x) + ber(nu +
1, x) + bei(nu + 1, x)``, ...); the numerical values are mpmath's ``ber``,
``bei``, ``ker``, ``kei``. The series at 0 are DLMF 10.65.1 (``ber``,
``bei``), 10.65.3, 10.65.4 (``ker``, ``kei`` of an integer order) and,
derived from DLMF 10.27.4 (``besselk`` by ``besseli`` of the orders ``nu``
and ``-nu``), by ``ber``, ``bei`` of the orders ``nu`` and ``-nu``::

    ker(nu, x) = pi/(2*sin(nu*pi))*(ber(-nu, x) - cos(nu*pi)*ber(nu, x) - sin(nu*pi)*bei(nu, x))
    kei(nu, x) = pi/(2*sin(nu*pi))*(bei(-nu, x) - cos(nu*pi)*bei(nu, x) + sin(nu*pi)*ber(nu, x))

for a noninteger order. The G-function forms (in :mod:`._rewrites_mb`;
derived from the Mellin transforms of ``besselj``, ``besselk`` and
checked numerically, as in Prudnikov–Brychkov–Marichev vol. 3, section
8.4) are,
with ``w = x**4/256``::

    ber(nu, x) = pi*(x/4)**nu*(cos(3*nu*pi/4)*meijerg([], [], [0], [1/2, (1 - nu)/2, -nu/2], w)
                 - sin(3*nu*pi/4)*(x/4)**2*meijerg([], [], [0], [-1/2, -nu/2, -(nu + 1)/2], w))
    ker(nu, x) = meijerg([], [(nu + 1)/2], [nu/4, (nu + 2)/4, -nu/4, (2 - nu)/4], [(nu + 1)/2],
                         polar_lift(x)**4/256)/4

Examples
========

>>> from sympy_extras.core import Symbol, Rational
>>> from sympy_extras.functions import ber, bei, ker, kei
>>> nu, x = Symbol('nu'), Symbol('x')
>>> ber(0, 0), bei(0, 0), kei(0, 0), ber(-2, x)
(1, 0, -pi/4, ber(2, x))
>>> ber(nu, x).diff(x)
nu*ber(nu, x)/x + sqrt(2)*(bei(nu + 1, x) + ber(nu + 1, x))/2
>>> ber(0, 1).evalf(15), kei(1, Rational(1, 2)).evalf(15)
(0.984381781213087, -1.05118208541252)
>>> ber(0, x).series(x, 0, 9)
1 - x**4/64 + x**8/147456 + O(x**9)

References
==========

.. [1] NIST Digital Library of Mathematical Functions, 10.61–10.65,
   https://dlmf.nist.gov/10.61
.. [2] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, Integrals and
   Series, vol. 3: More Special Functions, Gordon and Breach (1990),
   section 8.4.
"""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import Integer, Rational, oo, pi
from sympy_extras.core.symbol import Symbol

from ._mb_common import OrderArgumentFunction, mp_value, series_at_zero

__all__ = ['KelvinBer', 'KelvinBei', 'KelvinKer', 'KelvinKei', 'ber', 'bei', 'ker', 'kei', 'kelvin_hyper_form',
           'kelvin_k_form']

ONE = Integer(1)
HALF = Rational(1, 2)


def kelvin_hyper_form(nu: Expr, x: Expr, imaginary: bool) -> Expr:
    """``ber(nu, x)`` (``bei`` when ``imaginary``) by two ``0F3`` (DLMF
    10.65.1, the terms of even and odd index summed apart); not defined at
    the negative integers ``nu``::

        ber(nu, x) = (x/2)**nu*(cos(3*nu*pi/4)/gamma(nu + 1)*F1 - sin(3*nu*pi/4)*x**2/(4*gamma(nu + 2))*F2)
        bei(nu, x) = (x/2)**nu*(sin(3*nu*pi/4)/gamma(nu + 1)*F1 + cos(3*nu*pi/4)*x**2/(4*gamma(nu + 2))*F2)

    with ``F1 = hyper([], [1/2, (nu + 1)/2, nu/2 + 1], -x**4/256)`` and
    ``F2 = hyper([], [3/2, nu/2 + 1, (nu + 3)/2], -x**4/256)``."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import hyper
    w = -x**4 / 256
    f1 = hyper([], [HALF, (nu + 1) / 2, nu / 2 + 1], w) / gamma(nu + 1)
    f2 = x**2 / 4 * hyper([], [Rational(3, 2), nu / 2 + 1, (nu + 3) / 2], w) / gamma(nu + 2)
    c, s = cos(3 * nu * pi / 4), sin(3 * nu * pi / 4)
    if imaginary:
        return (x / 2)**nu * (s * f1 + c * f2)
    return (x / 2)**nu * (c * f1 - s * f2)


def kelvin_k_form(nu: Expr, x: Expr, imaginary: bool, terms: int) -> Optional[Expr]:
    """``ker(nu, x)`` (``kei``) near ``x = 0``: for a noninteger order by
    ``ber``, ``bei`` of the orders ``nu``, ``-nu``; for an integer ``n >=
    0`` DLMF 10.65.3, 10.65.4, its sum of digamma functions to ``terms`` terms (the
    rest is ``O(x**(n + 2*terms))``); ``None`` for an order not known to
    be one or the other."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.functions.special.gamma_functions import digamma
    if nu.is_integer is False:
        b, i = kelvin_hyper_form(nu, x, False), kelvin_hyper_form(nu, x, True)
        if imaginary:
            other = kelvin_hyper_form(-nu, x, True)
            return pi / (2 * sin(nu * pi)) * (other - cos(nu * pi) * i + sin(nu * pi) * b)
        other = kelvin_hyper_form(-nu, x, False)
        return pi / (2 * sin(nu * pi)) * (other - cos(nu * pi) * b - sin(nu * pi) * i)
    if not (isinstance(nu, Integer) and nu.p >= 0):
        return None
    n = nu.p
    trig = sin if imaginary else cos
    t = x**2 / 4
    finite: Expr = Integer(0)
    for k in range(n):
        finite = finite + factorial(Integer(n - k - 1)) / factorial(Integer(k)) \
            * trig((Rational(3 * n, 4) + Rational(k, 2)) * pi) * t**k
    tail: Expr = Integer(0)
    for k in range(terms):
        tail = tail + (digamma(Integer(k + 1)) + digamma(Integer(n + k + 1))) \
            / (factorial(Integer(k)) * factorial(Integer(n + k))) * trig((Rational(3 * n, 4) + Rational(k, 2)) * pi) * t**k
    b, i = kelvin_hyper_form(nu, x, False), kelvin_hyper_form(nu, x, True)
    if imaginary:
        return -(x / 2)**(-n) * finite / 2 - log(x / 2) * i - pi / 4 * b + (x / 2)**n * tail / 2
    return (x / 2)**(-n) * finite / 2 - log(x / 2) * b + pi / 4 * i + (x / 2)**n * tail / 2


class _KelvinBase(OrderArgumentFunction):
    """The common rules of the Kelvin functions ``f(nu, x)``."""

    nargs = frozenset({2})
    call_nargs = frozenset({2})
    #: the imaginary part of the pair (``bei``, ``kei``)
    imaginary: bool = False

    @classmethod
    def _partner(cls) -> type[_KelvinBase]:
        """The other function of the pair (``bei`` for ``ber``, ...)."""
        return cls

    @classmethod
    def _negative_integer_order(cls, nu: Expr, x: Expr) -> Optional[Expr]:
        if nu.is_integer is True and nu.could_extract_minus_sign():
            return Integer(-1)**nu * cls.apply(-nu, x)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return OrderArgumentFunction.fdiff(self, argindex)
        from sympy_extras.core.power import sqrt
        nu, x = self.args
        assert isinstance(nu, Expr) and isinstance(x, Expr)
        own, partner = type(self).apply(nu + 1, x), self._partner().apply(nu + 1, x)
        if self.imaginary:
            return nu / x * self + (own - partner) / sqrt(Integer(2))
        return nu / x * self + (own + partner) / sqrt(Integer(2))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at a real argument going to ``+oo`` (DLMF 10.61.1,
        10.61.2 and Hankel's expansions; :mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import kelvin_at_infinity
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        found = kelvin_at_infinity(self.function_name, nu, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found


class _KelvinFirst(_KelvinBase):
    """``ber``, ``bei``: ``(x/2)**nu`` times an entire function."""

    @classmethod
    def entire_in_argument(cls, parameters: Sequence[Expr]) -> bool:
        return parameters[0].is_integer is True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        from sympy_extras.functions.elementary.complexes import re
        nu, x = args
        reflected = cls._negative_integer_order(nu, x)
        if reflected is not None:
            return reflected
        if x.is_zero:
            if nu.is_zero:
                return Integer(0) if cls.imaginary else ONE
            if re(nu).is_positive is True:
                return Integer(0)
            return None
        if x.could_extract_minus_sign():
            minus_x = -x
            return x**nu * minus_x**(-nu) * cls.apply(nu, minus_x)
        return None

    def _eval_facts(self) -> dict[str, bool]:
        from sympy_extras.core.assumptions import facts_of
        facts = OrderArgumentFunction._eval_facts(self)
        nu, x = self.args
        assert isinstance(nu, Expr) and isinstance(x, Expr)
        if facts_of(nu).get('integer') and facts_of(x).get('extended_real') and facts_of(x).get('finite'):
            facts['extended_real'] = True
        return facts

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        return series_at_zero(self, lambda: kelvin_hyper_form(nu, z, self.imaginary), x, n, logx, cdir)


class _KelvinSecond(_KelvinBase):
    """``ker``, ``kei``: a cut on the negative real axis."""

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        nu, x = args
        reflected = cls._negative_integer_order(nu, x)
        if reflected is not None:
            return reflected
        if x.is_zero and nu.is_zero:
            return -pi / 4 if cls.imaginary else oo
        return None

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)

        def form() -> Optional[Expr]:
            lead = z.as_leading_term(x)
            exponent = lead.as_coeff_exponent(x)[1]
            if not (isinstance(exponent, Rational) and exponent.is_positive):
                return None
            terms = int(Integer(n) / exponent) // 2 + 2
            return kelvin_k_form(nu, z, self.imaginary, terms)
        return series_at_zero(self, form, x, n, logx, cdir)


class KelvinBer(_KelvinFirst):
    """The Kelvin function ``ber(nu, x)``, unevaluated (``ber``
    evaluates)."""

    function_name = 'ber'

    @classmethod
    def _partner(cls) -> type[_KelvinBase]:
        return KelvinBei

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.ber(values[0], values[1]))


class KelvinBei(_KelvinFirst):
    """The Kelvin function ``bei(nu, x)``, unevaluated (``bei``
    evaluates)."""

    function_name = 'bei'
    imaginary = True

    @classmethod
    def _partner(cls) -> type[_KelvinBase]:
        return KelvinBer

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.bei(values[0], values[1]))


class KelvinKer(_KelvinSecond):
    """The Kelvin function ``ker(nu, x)``, unevaluated (``ker``
    evaluates)."""

    function_name = 'ker'

    @classmethod
    def _partner(cls) -> type[_KelvinBase]:
        return KelvinKei

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.ker(values[0], values[1]))


class KelvinKei(_KelvinSecond):
    """The Kelvin function ``kei(nu, x)``, unevaluated (``kei``
    evaluates)."""

    function_name = 'kei'
    imaginary = True

    @classmethod
    def _partner(cls) -> type[_KelvinBase]:
        return KelvinKer

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.kei(values[0], values[1]))


def ber(nu: ExprLike, x: ExprLike) -> Expr:
    """``ber(nu, x)``, the Kelvin function, evaluated."""
    return KelvinBer.apply(to_expr(nu), to_expr(x))


def bei(nu: ExprLike, x: ExprLike) -> Expr:
    """``bei(nu, x)``, the Kelvin function, evaluated."""
    return KelvinBei.apply(to_expr(nu), to_expr(x))


def ker(nu: ExprLike, x: ExprLike) -> Expr:
    """``ker(nu, x)``, the Kelvin function, evaluated."""
    return KelvinKer.apply(to_expr(nu), to_expr(x))


def kei(nu: ExprLike, x: ExprLike) -> Expr:
    """``kei(nu, x)``, the Kelvin function, evaluated."""
    return KelvinKei.apply(to_expr(nu), to_expr(x))
