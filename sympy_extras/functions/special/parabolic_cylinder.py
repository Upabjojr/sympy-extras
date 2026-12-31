r"""The parabolic cylinder functions ``pcfd(nu, z)`` = :math:`D_\nu(z)`,
``pcfu(a, z)`` = :math:`U(a, z)` and ``pcfv(a, z)`` = :math:`V(a, z)` on
the typed core (``ParabolicCylinderD``, ``ParabolicCylinderV`` are the
unevaluated nodes; ``pcfu(a, z)`` is ``pcfd(-a - 1/2, z)``, DLMF 12.2.5,
so that one node stands for both notations).

Definitions (DLMF 12.4.1–12.4.4 with 12.2.6, 12.2.7, and 12.2.15)::

    pcfd(nu, z) = 2**(nu/2)*exp(-z**2/4)*(sqrt(pi)/gamma((1 - nu)/2)*hyper([-nu/2], [1/2], z**2/2)
                  - sqrt(2*pi)*z/gamma(-nu/2)*hyper([(1 - nu)/2], [3/2], z**2/2))
    pcfv(a, z) = gamma(a + 1/2)/pi*(sin(pi*a)*pcfu(a, z) + pcfu(a, -z))

``pcfd`` and ``pcfv`` are entire in both arguments (the second formula
is taken as a limit at the poles of ``gamma(a + 1/2)``).

The evaluation rules: the values at ``z = 0`` (DLMF 12.2.6, 12.2.8) and
``pcfd(n, z) = exp(-z**2/4)*hermite_prob(n, z)`` for an integer ``n >=
0`` (DLMF 12.7.2); ``expand_func`` writes ``pcfd(-1, z)`` with ``erfc``
(DLMF 12.7.5). The derivatives are DLMF 12.8.3 and 12.8.6 (``pcfd'(nu,
z) = z/2*pcfd(nu, z) - pcfd(nu + 1, z)``, ``pcfv'(a, z) = z/2*pcfv(a, z) +
(a - 1/2)*pcfv(a - 1, z)``); the numerical values are mpmath's ``pcfd``,
``pcfv``. The G-function form (in :mod:`._rewrites_mb`; from DLMF 12.7.14
and the G-form of ``whitw``, checked numerically)::

    pcfd(nu, z) = 2**(nu/2)*exp(z**2/4)*meijerg([], [1/2 - nu/2], [0, 1/2], [], polar_lift(z)**2/2)

holds for every ``z`` (the polar argument continues it across the
imaginary axis, where ``z**2/2`` would leave the principal sheet).

Examples
========

>>> from sympy_extras.core import Symbol, Rational
>>> from sympy_extras.functions import pcfd, pcfu, pcfv
>>> nu, z = Symbol('nu'), Symbol('z')
>>> pcfd(0, z), pcfd(2, z), pcfu(Rational(-5, 2), z)
(exp(-z**2/4), (z**2 - 1)*exp(-z**2/4), (z**2 - 1)*exp(-z**2/4))
>>> pcfd(nu, 0)
2**(nu/2)*sqrt(pi)/gamma(1/2 - nu/2)
>>> pcfd(nu, z).diff(z)
z*pcfd(nu, z)/2 - pcfd(nu + 1, z)
>>> pcfd(Rational(1, 3), 2).evalf(15), pcfv(Rational(1, 3), 2).evalf(15)
(0.474092755602535, 1.99732658135245)

References
==========

.. [1] NIST Digital Library of Mathematical Functions, chapter 12,
   https://dlmf.nist.gov/12
"""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.symbol import Symbol

from ._mb_common import OrderArgumentFunction, mp_value, series_at_zero

__all__ = ['ParabolicCylinderD', 'ParabolicCylinderV', 'pcfd', 'pcfu', 'pcfv', 'pcfd_hyper_parts',
           'pcfv_hyper_form']

HALF = Rational(1, 2)


def pcfd_hyper_parts(nu: Expr, z: Expr) -> tuple[Expr, Expr]:
    """The even and the odd part in ``z`` of ``pcfd(nu, z)``, each a
    ``1F1`` times ``exp(-z**2/4)`` (DLMF 12.4.1–12.4.4 with 12.2.6, 12.2.7)."""
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import hyper
    w = z**2 / 2
    factor = 2**(nu / 2) * exp(-z**2 / 4)
    even = factor * sqrt(pi) / gamma((1 - nu) / 2) * hyper([-nu / 2], [HALF], w)
    odd = -factor * sqrt(2 * pi) * z / gamma(-nu / 2) * hyper([(1 - nu) / 2], [Rational(3, 2)], w)
    return even, odd


def pcfv_hyper_form(a: Expr, z: Expr) -> Expr:
    """``pcfv(a, z)`` by the even and odd parts of ``pcfu(a, z)`` (DLMF
    12.2.15): ``gamma(a + 1/2)/pi*((1 + sin(pi*a))*even + (sin(pi*a) -
    1)*odd``; not defined where ``a + 1/2`` is an integer ``<= 0``."""
    from sympy_extras.functions.elementary.trigonometric import sin
    from sympy_extras.functions.special.gamma_functions import gamma
    even, odd = pcfd_hyper_parts(-a - HALF, z)
    s = sin(pi * a)
    return gamma(a + HALF) / pi * ((1 + s) * even + (s - 1) * odd)


class ParabolicCylinderD(OrderArgumentFunction):
    """The parabolic cylinder function ``pcfd(nu, z)``, unevaluated
    (``pcfd`` evaluates)."""

    function_name = 'pcfd'
    nargs = frozenset({2})
    call_nargs = frozenset({2})
    entire = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        from sympy_extras.core.power import sqrt
        from sympy_extras.functions.elementary.exponential import exp
        from sympy_extras.functions.special.gamma_functions import gamma
        from sympy_extras.functions.special.polynomials import hermite_prob
        nu, z = args
        if isinstance(nu, Integer) and nu.p >= 0:
            return exp(-z**2 / 4) * hermite_prob(nu, z)
        if z.is_zero:
            return 2**(nu / 2) * sqrt(pi) / gamma((1 - nu) / 2)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return OrderArgumentFunction.fdiff(self, argindex)
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        return z / 2 * self - pcfd(nu + 1, z)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.pcfd(values[0], values[1]))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (DLMF 12.9; :mod:`._confluent_asymptotics`)."""
        from ._confluent_asymptotics import parabolic_at_infinity
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        found = parabolic_at_infinity('D', nu, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)

        def form() -> Expr:
            even, odd = pcfd_hyper_parts(nu, z)
            return even + odd
        return series_at_zero(self, form, x, n, logx, cdir)


class ParabolicCylinderV(OrderArgumentFunction):
    """The parabolic cylinder function ``pcfv(a, z)``, unevaluated
    (``pcfv`` evaluates)."""

    function_name = 'pcfv'
    nargs = frozenset({2})
    call_nargs = frozenset({2})
    entire = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        from sympy_extras.functions.elementary.trigonometric import sin
        from sympy_extras.functions.special.gamma_functions import gamma
        a, z = args
        if z.is_zero:
            angle = Rational(3, 4) - a / 2
            return 2**(a / 2 + Rational(1, 4)) * sin(pi * angle) / gamma(angle)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return OrderArgumentFunction.fdiff(self, argindex)
        a, z = self.args
        assert isinstance(a, Expr) and isinstance(z, Expr)
        return z / 2 * self + (a - HALF) * pcfv(a - 1, z)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.pcfv(values[0], values[1]))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (DLMF 12.9; :mod:`._confluent_asymptotics`)."""
        from ._confluent_asymptotics import parabolic_at_infinity
        nu, z = self.args
        assert isinstance(nu, Expr) and isinstance(z, Expr)
        found = parabolic_at_infinity('V', nu, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found


def pcfd(nu: ExprLike, z: ExprLike) -> Expr:
    """``pcfd(nu, z)``, Whittaker's parabolic cylinder function ``D``,
    evaluated."""
    return ParabolicCylinderD.apply(to_expr(nu), to_expr(z))


def pcfu(a: ExprLike, z: ExprLike) -> Expr:
    """``pcfu(a, z)`` = ``pcfd(-a - 1/2, z)``, the parabolic cylinder
    function ``U`` of DLMF 12.2."""
    return pcfd(-to_expr(a) - HALF, z)


def pcfv(a: ExprLike, z: ExprLike) -> Expr:
    """``pcfv(a, z)``, the parabolic cylinder function ``V``, evaluated."""
    return ParabolicCylinderV.apply(to_expr(a), to_expr(z))
