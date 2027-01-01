r"""The Whittaker functions ``whitm(k, m, z)`` = :math:`M_{\kappa,\mu}(z)`
and ``whitw(k, m, z)`` = :math:`W_{\kappa,\mu}(z)` on the typed core
(``WhittakerM``, ``WhittakerW`` are the unevaluated nodes).

Definitions (DLMF 13.14.2, 13.14.3)::

    whitm(k, m, z) = exp(-z/2)*z**(m + 1/2)*hyper([m - k + 1/2], [2*m + 1], z)
    whitw(k, m, z) = exp(-z/2)*z**(m + 1/2)*U(m - k + 1/2, 2*m + 1, z)

with ``U`` Kummer's (Tricomi's) function and the principal branches (a cut
on the negative real axis); ``whitm`` is not defined when ``2*m`` is a
negative integer (no case is made there), ``whitw`` is even in ``m``,
which the evaluation makes nonnegative in form (DLMF 13.14.31).

The evaluation rules: ``whitm(k, m, 0) = 0`` for ``re(m) > -1/2``,
``whitw(k, -m, z) = whitw(k, m, z)``. The derivatives are DLMF 13.15.20
and 13.15.26 with ``n = 1`` (``z*M' = (z/2 - k)*M + (m + k + 1/2)*M(k + 1, m)``, ``z*W' =
(z/2 - k)*W - W(k + 1, m)``); the numerical values are mpmath's ``whitm``,
``whitw``. The G-function forms (in :mod:`._rewrites_mb`; from the Mellin
transforms of DLMF section 13.23 and Kummer's transformation ``M(a, b,
z) = exp(z)*M(b - a, b, -z)`` (DLMF section 13.2), as in Prudnikov–
Brychkov–Marichev vol. 3, section 8.4; checked numerically)::

    whitw(k, m, z) = exp(z/2)*meijerg([], [1 - k], [m + 1/2, 1/2 - m], [], z)
    whitm(k, m, z) = gamma(2*m + 1)/gamma(m + k + 1/2)*exp(z/2)*meijerg([1 - k], [], [m + 1/2], [1/2 - m], z)

both on the principal branch; the second is not defined where ``m + k +
1/2`` is an integer ``<= 0`` (a case there, with the Kummer transform of
the definition). The series of ``whitw`` at 0 is DLMF 13.14.33 (by
``whitm`` of the orders ``m``, ``-m``), for ``2*m`` not an integer.

Examples
========

>>> from sympy_extras.core import Symbol, Rational
>>> from sympy_extras.functions import whitm, whitw, Hyper
>>> k, m, z = Symbol('k'), Symbol('m'), Symbol('z')
>>> whitw(k, -m, z), whitm(k, Rational(1, 2), 0)
(whitw(k, m, z), 0)
>>> whitw(k, m, z).diff(z)
(-k/z + 1/2)*whitw(k, m, z) - whitw(k + 1, m, z)/z
>>> whitm(k, m, z).rewrite(Hyper)
z**(m + 1/2)*exp(-z/2)*hyper((-k + m + 1/2,), (2*m + 1,), z)
>>> whitm(1, Rational(1, 2), 2).evalf(15), whitw(1, Rational(1, 2), 2).evalf(15)
(0.735758882342885, 0.735758882342885)

References
==========

.. [1] NIST Digital Library of Mathematical Functions, 13.14–13.23,
   https://dlmf.nist.gov/13.14
.. [2] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, Integrals and
   Series, vol. 3: More Special Functions, Gordon and Breach (1990),
   section 8.4.
"""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.symbol import Symbol

from ._mb_common import OrderArgumentFunction, mp_value, series_at_zero

__all__ = ['WhittakerM', 'WhittakerW', 'whitm', 'whitw', 'whittaker_m_hyper_form', 'whittaker_w_by_m']

HALF = Rational(1, 2)


def whittaker_m_hyper_form(k: Expr, m: Expr, z: Expr) -> Expr:
    """``whitm(k, m, z)`` by a ``1F1`` (DLMF 13.14.2)."""
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.hyper import hyper
    return exp(-z / 2) * z**(m + HALF) * hyper([m - k + HALF], [2 * m + 1], z)


def whittaker_w_by_m(k: Expr, m: Expr, z: Expr, hyperform: bool) -> Expr:
    """``whitw(k, m, z)`` by ``whitm`` of the orders ``m`` and ``-m``
    (DLMF 13.14.33; not defined when ``2*m`` is an integer), each a
    ``1F1`` when ``hyperform``."""
    from sympy_extras.functions.special.gamma_functions import gamma

    def m_function(order: Expr) -> Expr:
        return whittaker_m_hyper_form(k, order, z) if hyperform else whitm(k, order, z)
    return gamma(-2 * m) / gamma(HALF - m - k) * m_function(m) + gamma(2 * m) / gamma(HALF + m - k) * m_function(-m)


class WhittakerM(OrderArgumentFunction):
    """The Whittaker function ``whitm(k, m, z)``, unevaluated (``whitm``
    evaluates)."""

    function_name = 'whitm'
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def entire_in_argument(cls, parameters: Sequence[Expr]) -> bool:
        return (parameters[1] + HALF).is_integer is True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        from sympy_extras.functions.elementary.complexes import re
        k, m, z = args
        if z.is_zero and (re(m) + HALF).is_positive is True:
            return Integer(0)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 3:
            return OrderArgumentFunction.fdiff(self, argindex)
        k, m, z = self.args
        assert isinstance(k, Expr) and isinstance(m, Expr) and isinstance(z, Expr)
        return (HALF - k / z) * self + (HALF + m + k) / z * whitm(k + 1, m, z)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.whitm(values[0], values[1], values[2]))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (DLMF 13.19, 13.14.33; :mod:`._confluent_asymptotics`)."""
        from ._confluent_asymptotics import whittaker_at_infinity
        k, m, z = self.args
        assert isinstance(k, Expr) and isinstance(m, Expr) and isinstance(z, Expr)
        found = whittaker_at_infinity('M', k, m, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        k, m, z = self.args
        assert isinstance(k, Expr) and isinstance(m, Expr) and isinstance(z, Expr)
        return series_at_zero(self, lambda: whittaker_m_hyper_form(k, m, z), x, n, logx, cdir)


class WhittakerW(OrderArgumentFunction):
    """The Whittaker function ``whitw(k, m, z)``, unevaluated (``whitw``
    evaluates)."""

    function_name = 'whitw'
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        unpolar = cls.unpolarified(args)
        if unpolar is not None:
            return unpolar
        k, m, z = args
        if m.could_extract_minus_sign():
            return whitw(k, -m, z)
        return None

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 3:
            return OrderArgumentFunction.fdiff(self, argindex)
        k, m, z = self.args
        assert isinstance(k, Expr) and isinstance(m, Expr) and isinstance(z, Expr)
        return (HALF - k / z) * self - whitw(k + 1, m, z) / z

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mp_value(lambda: mpmath.whitw(values[0], values[1], values[2]))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (DLMF 13.19, 13.14.33; :mod:`._confluent_asymptotics`)."""
        from ._confluent_asymptotics import whittaker_at_infinity
        k, m, z = self.args
        assert isinstance(k, Expr) and isinstance(m, Expr) and isinstance(z, Expr)
        found = whittaker_at_infinity('W', k, m, z, x, n, logx)
        if found is None:
            return OrderArgumentFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        k, m, z = self.args
        assert isinstance(k, Expr) and isinstance(m, Expr) and isinstance(z, Expr)

        def form() -> Optional[Expr]:
            if (2 * m).is_integer is not False:
                return None
            return whittaker_w_by_m(k, m, z, True)
        return series_at_zero(self, form, x, n, logx, cdir)


def whitm(k: ExprLike, m: ExprLike, z: ExprLike) -> Expr:
    """``whitm(k, m, z)``, the Whittaker function ``M``, evaluated."""
    return WhittakerM.apply(to_expr(k), to_expr(m), to_expr(z))


def whitw(k: ExprLike, m: ExprLike, z: ExprLike) -> Expr:
    """``whitw(k, m, z)``, the Whittaker function ``W``, evaluated."""
    return WhittakerW.apply(to_expr(k), to_expr(m), to_expr(z))
