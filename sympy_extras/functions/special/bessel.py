"""The Bessel functions on the typed core: ``BesselJ``, ``BesselY``,
``BesselI``, ``BesselK`` (unevaluated nodes) and ``besselj``,
``bessely``, ``besseli``, ``besselk`` (evaluating).

Ported from SymPy's ``sympy.functions.special.bessel``: the values at
``z = 0`` (by the order), at the infinities (and the imaginary ones for
``bessely``, ``besseli``, ``besselk``), a minus sign taken out of the
argument (``besselj(nu, -z) = z**nu*(-z)**(-nu)*besselj(nu, z)``, for an
integer order ``(-1)**nu*besselj(nu, z)``, for another only where ``z`` is
not zero) or of an integer order (``besselj(-n, z) = (-1)**n*besselj(n, z)``), ``I``
taken out of the argument for an integer order (``besselj(n, I*z) =
I**n*besseli(n, z)``); the derivative in the argument by the recurrence,
the conjugate off the negative axis, the extended-real facts and mpmath
values. Also the Hankel functions ``hankel1``, ``hankel2`` (no values of
their own, as in SymPy; their conjugates are each other), the spherical
Bessel functions ``jn``, ``yn`` (values at ``0`` and the infinities, the
derivative ``f(n - 1, z) - f(n, z)*(n + 1)/z``) and the Airy functions
``airyai``, ``airybi``, ``airyaiprime``, ``airybiprime`` (values at ``0``
and the infinities, the derivatives, SymPy's complex parts). Not ported:
the branch factors of polar arguments, the rewrites, expansions and
series.

Examples
========

>>> from sympy_extras.core import Symbol, I, oo
>>> from sympy_extras.functions.special.bessel import besselj, bessely, besseli, besselk, BesselJ
>>> x, n = Symbol('x'), Symbol('n', integer=True)
>>> besselj(0, 0), besselj(2, 0), bessely(0, 0), besseli(0, 0), besselk(0, 0), besselj(1, oo)
(1, 0, -oo, 1, oo, 0)
>>> besselj(-2, x), besselj(n, I*x), besseli(-n, x), besselj(n, x).diff(x), BesselJ(0, 0)
(besselj(2, x), I**n*besseli(n, x), besseli(n, x), besselj(n - 1, x)/2 - besselj(n + 1, x)/2, besselj(0, 0))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/functions/special/bessel.py (BesselBase, besselj, bessely,
# besseli, besselk, hankel1, hankel2, jn, yn, the Airy functions, _besseli, _besselk) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: unevaluating classes with evaluating functions, strict typing;
# the helpers _besseli, _besselk of the Gruntz algorithm as the nodes
# BesselIs, BesselKs; the asymptotic series of besseli, besselk.
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras.core.add import add, sub
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction, ExpandHints
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import (I, Infinity, Integer, NaN, NegativeInfinity, Rational, nan, oo, pi, zoo)
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions._confirmed import confirmed
from sympy_extras.functions._numeric_zeros import value_or_zero
from sympy_extras.functions.elementary.exponential import exp

__all__ = ['BesselBase', 'BesselJ', 'BesselY', 'BesselI', 'BesselK', 'Hankel1', 'Hankel2', 'SphericalJ', 'SphericalY',
           'AiryAi', 'AiryBi', 'AiryAiPrime', 'AiryBiPrime', 'besselj', 'bessely', 'besseli', 'besselk', 'hankel1',
           'hankel2', 'jn', 'yn', 'airyai', 'airybi', 'airyaiprime', 'airybiprime', 'SphericalHankel1', 'SphericalHankel2',
           'MarcumQ', 'hn1', 'hn2', 'marcumq', 'jn_zeros', 'BesselIs', 'BesselKs', 'besselis', 'besselks', 'AiryAis', 'AiryBis', 'airyais', 'airybis']

ONE = Integer(1)
MINUS_ONE = Integer(-1)
HALF = Rational(1, 2)


def _at_zero_regular(nu: Expr, one: Expr) -> Optional[Expr]:
    """SymPy's values of ``besselj`` and ``besseli`` at ``z = 0``."""
    from sympy_extras.functions.elementary.complexes import re
    if nu.is_zero:
        return one
    if (nu.is_integer and nu.is_zero is False) or re(nu).is_positive:
        return Integer(0)
    if re(nu).is_negative and nu.is_integer is not True:
        return zoo
    if nu.is_imaginary:
        return nan
    return None


def _at_zero_singular(nu: Expr, at_zero_order: Expr) -> Optional[Expr]:
    """SymPy's values of ``bessely`` and ``besselk`` at ``z = 0``."""
    from sympy_extras.functions.elementary.complexes import re
    if nu.is_zero:
        return at_zero_order
    if re(nu).is_zero is False:
        return zoo
    if re(nu).is_zero:
        return nan
    return None


def _negative_half_integer(nu: Expr) -> bool:
    return nu.is_negative is True and nu.is_integer is False and mul(Integer(2), nu).is_integer is True


def _spherical_by_waves(n: int, z: Expr, parts: tuple[ExprLike, ExprLike]) -> Expr:
    """``p*jn(n, z) + q*yn(n, z)`` for ``parts = (p, q)`` by sines and
    cosines (DLMF 10.49, the recurrence 10.51.1)."""
    from sympy_extras.functions.elementary.trigonometric import cos, sin

    def combined(j: Expr, y: Expr) -> Expr:
        return add(mul(to_expr(parts[0]), j), mul(to_expr(parts[1]), y))
    low = combined(div(cos(z), z), div(sin(z), z))  # (of the order -1)
    high = combined(div(sin(z), z), mul(MINUS_ONE, div(cos(z), z)))
    for k in range(n):
        low, high = high, sub(div(mul(Integer(2*k + 1), high), z), low)
    for k in range(-1, n, -1):
        low, high = sub(div(mul(Integer(2*k + 1), low), z), high), low
    return (high if n >= 0 else low).expand()


def _spherical_factor(z: Expr) -> Expr:
    """``jn(n, z)/besselj(n + 1/2, z)``. Not SymPy's ``sqrt(pi/(2*z))``,
    which has the other sign on the negative axis."""
    return div(sqrt(div(pi, Integer(2))), sqrt(z))


def _vanishes(z: Expr, x: Symbol) -> bool:
    return z.has(x) and z.subs(x, Integer(0)).is_zero is True


def _negated(nu: Expr, z: Expr, f: Callable[[Expr, Expr], Expr]) -> Optional[Expr]:
    """``f(nu, z)`` (``besselj`` or ``besseli``) with the minus sign taken
    out of ``z``: ``(-1)**nu*f(nu, -z)`` for an integer order, SymPy's
    ``z**nu*(-z)**(-nu)*f(nu, -z)`` for another order only where ``z`` is
    not zero; ``None`` where no sign is taken out.

    SymPy writes the branch factor for every order, which is ``0/0`` where
    the argument vanishes: ``besselj(1, 1 - x)`` became ``(1 - x)*besselj(1,
    x - 1)/(x - 1)``, ``nan`` at ``x = 1`` where the value is 0 (found while
    fixing sympy/sympy#32168, group A side finding)."""
    if not z.could_extract_minus_sign():
        return None
    if isinstance(nu, NaN):
        return nan
    minus_z = mul(MINUS_ONE, z)
    if nu.is_integer:
        return mul(pow(MINUS_ONE, nu), f(nu, minus_z))
    if z.is_zero is False:
        return mul(pow(z, nu), pow(minus_z, mul(MINUS_ONE, nu)), f(nu, minus_z))
    return None


def _real_values(values: Sequence[mpmath.mpc]) -> list[mpmath.mpc]:
    """The values with the real ones as mpmath reals: mpmath's Bessel
    functions of a complex argument lose digits next to their zeros
    (``besselj(0, 2.40482555769577)`` had 12 right digits of 15; found
    while fixing sympy/sympy#32168, group A side finding)."""
    return [mpmath.mpf(v.real) if v.imag == 0 else v for v in values]


def _rotated(z: Expr) -> Optional[Expr]:
    """``z/I`` when ``I`` can be taken out of ``z`` and the rest is not
    zero (SymPy's ``if newz:``)."""
    rotated = z.extract_multiplicatively(I)
    if rotated is None or rotated.is_zero:
        return None
    return rotated


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:BesselBase
class BesselBase(DefinedFunction):
    """The common methods of the Bessel functions ``f(nu, z)``: the
    derivative ``b/2*f(nu - 1, z) - a/2*f(nu + 1, z)`` and the conjugate."""

    nargs = frozenset({2})
    call_nargs = frozenset({2})
    #: the coefficients of the recurrence of the derivative (SymPy's _a, _b)
    a_coefficient: int = 1
    b_coefficient: int = 1

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The value at a polar argument ``w*exp_polar(2*pi*I*n)`` beyond
        the principal sheet (DLMF 10.11.1, 10.34.1, 10.11.2, 10.34.2):
        ``besselj(1/3, -exp_polar(I*pi/2))`` was the value at ``-I``, of
        argument ``-pi/2`` and not ``3*pi/2``."""
        from sympy_extras.core.evalf import numeric_value
        from sympy_extras.functions.elementary.complexes import polar_sheet
        sheet = polar_sheet(self.args[1], prec)
        nu = numeric_value(self.args[0], prec) if sheet is not None else None
        if sheet is None or nu is None:
            return None
        w, n = sheet
        if n == 0:
            return self.numeric([nu, w])
        return self._on_sheet(nu, w, n)

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        """The value at ``w*exp_polar(2*pi*I*n)``, ``None`` without a rule."""
        return None

    @property
    def order(self) -> Expr:
        return self.args[0]

    @property
    def argument(self) -> Expr:
        return self.args[1]

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return DefinedFunction.fdiff(self, argindex)
        nu, z = self.args
        cls = type(self)
        return sub(mul(Rational(self.b_coefficient, 2), cls.apply(sub(nu, ONE), z)),
                   mul(Rational(self.a_coefficient, 2), cls.apply(add(nu, ONE), z)))

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        nu, z = self.args
        if z.is_extended_negative is False:
            return type(self).apply(conjugate(nu), conjugate(z))
        return None

    #: whether the value is real for an integer order and a real argument
    #: (besselj, besseli) rather than a positive one (bessely, besselk)
    real_on_real_axis: bool = True

    def _dispatched_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The rules of :mod:`._bessel_at_zero` first (an order which is not
        a real number, an argument going to 0; gaps round, task LS)."""
        from ._bessel_at_zero import leading_term_at_zero
        found = leading_term_at_zero(self, x)
        if found is not None:
            return found
        return DefinedFunction._dispatched_leading_term(self, x, logx, cdir)

    def _dispatched_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The rules of :mod:`._bessel_at_zero` first (an order which is not
        a real number, an argument going to 0; gaps round, task LS)."""
        from ._bessel_at_zero import nseries_at_zero
        found = nseries_at_zero(self, x, n, logx, cdir)
        if found is not None:
            return found
        return DefinedFunction._dispatched_nseries(self, x, n, logx, cdir)

    def _eval_facts(self) -> dict[str, bool]:
        nu, z = self.args
        facts: dict[str, bool] = {'commutative': True}
        argument = facts_of(z)
        if facts_of(nu).get('integer') and argument.get('extended_real' if self.real_on_real_axis else 'positive'):
            facts['extended_real'] = True
        return facts


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselj
# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselj.eval (branch handling)
def _branch(nu: Expr, z: Expr, f: Callable[[Expr, Expr], Expr]) -> Optional[Expr]:
    """The branch handling of besselj and besseli: an integer order loses
    the polar factors of the argument, another one takes out
    ``exp(2*n*pi*nu*I)`` for the branch factor ``exp_polar(2*pi*I*n)``;
    the order is unpolarified."""
    from sympy_extras.functions.elementary.complexes import unpolarify
    from sympy_extras.functions.elementary.exponential import exp
    if nu.is_integer is True:
        newz = unpolarify(z)
        if newz != z:
            return f(nu, newz)
    else:
        newz, n = z.extract_branch_factor()
        if n != 0:
            return mul(exp(mul(Integer(2), n, pi, nu, I)), f(nu, newz))
    nnu = unpolarify(nu)
    if nu != nnu:
        return f(nnu, z)
    return None


class BesselJ(BesselBase):
    """The Bessel function of the first kind ``besselj(nu, z)``,
    unevaluated (``besselj`` evaluates)."""

    function_name = 'besselj'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        nu, z = args
        if z.is_zero:
            value = _at_zero_regular(nu, ONE)
            if value is not None:
                return value
        if isinstance(z, (Infinity, NegativeInfinity)):
            return Integer(0)
        negated = _negated(nu, z, besselj)
        if negated is not None:
            return negated
        if nu.is_integer:
            if nu.could_extract_minus_sign():
                minus_nu = mul(MINUS_ONE, nu)
                return mul(pow(MINUS_ONE, minus_nu), besselj(minus_nu, z))
            rotated = _rotated(z)
            if rotated is not None:
                return mul(pow(I, nu), besseli(nu, rotated))
        return _branch(nu, z, besselj)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (:mod:`._bessel_asymptotics`, DLMF 10.17, 10.40)."""
        from ._bessel_asymptotics import bessel_at_infinity
        found = bessel_at_infinity('J', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        value = self.numeric([nu, w])
        return None if value is None else mpmath.mpc(value * mpmath.exp(2j * mpmath.pi * n * nu))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        nu, z = _real_values(values)
        return value_or_zero(lambda options: mpmath.besselj(nu, z, **options))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:bessely
class BesselY(BesselBase):
    """The Bessel function of the second kind ``bessely(nu, z)``,
    unevaluated (``bessely`` evaluates)."""

    function_name = 'bessely'
    real_on_real_axis = False

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.exponential import exp
        nu, z = args
        if z.is_zero and _negative_half_integer(nu):
            return Integer(0)  # (it is besselj(-nu, z) up to the sign; SymPy: zoo)
        if z.is_zero:
            value = _at_zero_singular(nu, NegativeInfinity())
            if value is not None:
                return value
        if isinstance(z, (Infinity, NegativeInfinity)):
            return Integer(0)
        if z == mul(I, oo):
            return mul(exp(mul(I, pi, add(nu, ONE), HALF)), oo)
        if z == mul(I, NegativeInfinity()):
            return mul(exp(mul(MINUS_ONE, I, pi, add(nu, ONE), HALF)), oo)
        if nu.is_integer and nu.could_extract_minus_sign():
            minus_nu = mul(MINUS_ONE, nu)
            return mul(pow(MINUS_ONE, minus_nu), bessely(minus_nu, z))
        return None

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (:mod:`._bessel_asymptotics`, DLMF 10.17, 10.40)."""
        from ._bessel_asymptotics import bessel_at_infinity
        found = bessel_at_infinity('Y', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        # sin(2*pi*n*nu)/sin(pi*nu), and its limit at an integer order
        ratio = (2 * n * (-1)**int(mpmath.re(nu)) if mpmath.isint(nu)
                 else mpmath.sinpi(2 * n * nu) / mpmath.sinpi(nu))
        return mpmath.mpc(mpmath.exp(-2j * mpmath.pi * n * nu) * mpmath.bessely(nu, w)
                          + 2j * mpmath.cospi(nu) * ratio * mpmath.besselj(nu, w))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        if values[1] == 0:
            return None
        nu, z = _real_values(values)
        value = value_or_zero(lambda options: mpmath.bessely(nu, z, **options))
        if value != 0 and abs(value) < mpmath.ldexp(1, -8):
            # (mpmath's limit at an integer order loses the digits of the difference next to a zero:
            # bessely(0, 0.893576966279167) had 12 right digits of 15, found while fixing sympy/sympy#32168)
            return confirmed(lambda: value_or_zero(lambda options: mpmath.bessely(nu, z, **options)))
        return value


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besseli
class BesselI(BesselBase):
    """The modified Bessel function of the first kind ``besseli(nu, z)``,
    unevaluated (``besseli`` evaluates)."""

    function_name = 'besseli'
    a_coefficient = -1

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import im, re
        nu, z = args
        if z.is_zero:
            value = _at_zero_regular(nu, ONE)
            if value is not None:
                return value
        if isinstance(im(z), (Infinity, NegativeInfinity)) and re(z).is_finite is True:
            # (next to the imaginary axis only: SymPy has 0 for besseli(0, oo + oo*I) too, unbounded)
            return Integer(0)
        if isinstance(z, Infinity):
            return oo
        if isinstance(z, NegativeInfinity):
            return mul(pow(MINUS_ONE, nu), oo)
        negated = _negated(nu, z, besseli)
        if negated is not None:
            return negated
        if nu.is_integer:
            if nu.could_extract_minus_sign():
                return besseli(mul(MINUS_ONE, nu), z)
            rotated = _rotated(z)
            if rotated is not None:
                return mul(pow(I, mul(MINUS_ONE, nu)), besselj(nu, mul(MINUS_ONE, rotated)))
        return _branch(nu, z, besseli)

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:besseli._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        # (at +oo as before; along the other rays DLMF 10.40.5 with the exponentially small part where it
        # leads: series round, task AS2)
        if isinstance(args0[1], Infinity):
            nu, z = self._args
            terms, o = _bessel_asymptotic_terms(nu, z, n, x, Integer(2))
            return mul(div(exp(z), sqrt(2 * pi)), add(*terms, o))
        from ._bessel_asymptotics import bessel_at_infinity
        found = bessel_at_infinity('I', self._args[0], self._args[1], x, n, logx)
        if found is not None:
            return found
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        value = self.numeric([nu, w])
        return None if value is None else mpmath.mpc(value * mpmath.exp(2j * mpmath.pi * n * nu))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        nu, z = _real_values(values)
        return value_or_zero(lambda options: mpmath.besseli(nu, z, **options))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselk
class BesselK(BesselBase):
    """The modified Bessel function of the second kind ``besselk(nu, z)``,
    unevaluated (``besselk`` evaluates)."""

    function_name = 'besselk'
    b_coefficient = -1
    real_on_real_axis = False

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        nu, z = args
        if z.is_zero:
            value = _at_zero_singular(nu, oo)
            if value is not None:
                return value
        if isinstance(z, Infinity) or z == mul(I, oo) or z == mul(I, NegativeInfinity()):
            return Integer(0)
        if nu.is_integer and nu.could_extract_minus_sign():
            return besselk(mul(MINUS_ONE, nu), z)
        return None

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:besselk._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        # (at +oo as before; along the other rays: series round, task AS2)
        if isinstance(args0[1], Infinity):
            nu, z = self._args
            terms, o = _bessel_asymptotic_terms(nu, z, n, x, Integer(-2))
            return mul(exp(-z), sqrt(pi / 2), add(*terms, o))
        from ._bessel_asymptotics import bessel_at_infinity
        found = bessel_at_infinity('K', self._args[0], self._args[1], x, n, logx)
        if found is not None:
            return found
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        # sin(2*pi*n*nu)/sin(pi*nu), and its limit at an integer order
        ratio = (2 * n * (-1)**int(mpmath.re(nu)) if mpmath.isint(nu)
                 else mpmath.sinpi(2 * n * nu) / mpmath.sinpi(nu))
        return mpmath.mpc(mpmath.exp(-2j * mpmath.pi * n * nu) * mpmath.besselk(nu, w)
                          + -1j * mpmath.pi * ratio * mpmath.besseli(nu, w))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        if values[1] == 0:
            return None
        nu, z = _real_values(values)
        return value_or_zero(lambda options: mpmath.besselk(nu, z, **options))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:besseli._eval_aseries (the sum)
def _bessel_asymptotic_terms(nu: Expr, z: Expr, n: int, x: Symbol, base: Integer) -> tuple[list[Expr], Expr]:
    """``sum((1 - 2nu)/2)_k ((1 + 2nu)/2)_k/(base**k z**((2k + 1)/2) k!) +
    O(1/z**((2n + 1)/2))``, its terms and its order: the common factor of the asymptotic series of
    ``besseli`` (``base = 2``), ``besselk`` (``base = -2``) and their
    helpers of the Gruntz algorithm (DLMF 10.40.1 and 10.40.2, where
    ``a_k(nu) = (1/2 - nu)_k (1/2 + nu)_k/((-2)**k k!)``). SymPy has
    ``(nu - 1/2)_k`` for the first symbol: every odd coefficient has the
    wrong sign there and the others are wrong from ``k = 2`` on."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import factorial, rf
    # (SymPy takes Rational(2*nu - 1, 2), a TypeError for a symbolic order)
    lower, upper = HALF - nu, HALF + nu
    s = [div(rf(lower, Integer(k)) * rf(upper, Integer(k)),
             pow(base, Integer(k)) * pow(z, Rational(2 * k + 1, 2)) * factorial(Integer(k))) for k in range(n)]
    return s, order(div(ONE, pow(z, Rational(2 * n + 1, 2))), x)


def _stays_finite(z: Expr, x: Symbol, logx: Optional[Expr]) -> bool:
    """Whether the argument ``z`` stays finite as ``x`` goes to 0: its limit
    is not infinite, and free of the symbol of ``logx`` (in Gruntz's
    algorithm ``logx`` is ``-X``, and ``X - w`` goes to ``X``, which stands
    for ``-log(w)``: written out, ``exp(X - w)*besselk(0, X - w)`` had the
    leading term ``besselk(0, X)/w``, a coefficient of the order of ``w``,
    and the limit of ``exp(2*x)*(besselk(0, x - exp(-x)) -
    besselk(0, x))*sqrt(2*x/pi)`` at ``oo`` was refused; series round, task
    GR)."""
    at = z.limit(x, Integer(0))
    if at.is_infinite is True:
        return False
    return logx is None or not at.free_symbols & logx.free_symbols


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:_besseli
class BesselIs(DefinedFunction):
    """SymPy's helper ``_besseli(nu, z) = exp(-z)*besseli(nu, z)``, which
    makes ``besseli`` tractable for the Gruntz algorithm, unevaluated
    (``besselis`` evaluates). As SymPy's, it has no numerical value."""

    function_name = '_besseli'
    nargs = frozenset({2})

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:_besseli._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        if isinstance(args0[1], (Infinity, NegativeInfinity)):
            nu, z = self._args
            terms, o = _bessel_asymptotic_terms(nu, z, n, x, Integer(2))
            # exp(-z)*besseli(nu, z) = (1 + ...)/sqrt(2*pi*z) (DLMF 10.40.1). SymPy 1.14 has the factor
            # sqrt(pi/2) of besselk here: its limit of sqrt(x)*exp(-x)*besseli(1, x) at oo is sqrt(pi/2)
            return add(mul(div(ONE, sqrt(2 * pi)), add(*terms)), o)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """SymPy's ``_eval_rewrite_as_intractable``: ``exp(-z)*besseli(nu, z)``."""
        nu, z = args
        return mul(exp(-z), besseli(nu, z))

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:_besseli._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        # unless the argument is infinite, where the helper has its expansion (SymPy 1.14 asks whether the
        # order, its first argument, tends to 0: the function of order 0 was then written
        # exp(-z)*besseli(0, z) at an infinite z, which has no series, and SymPy's limit of
        # sqrt(x)*exp(-x)*besseli(0, x) at oo does not end; an order which tends to 0 at a finite argument
        # is still written so, the series in the order being that of besseli)
        from sympy_extras.core.function import Application
        if self._args[1].limit(x, Integer(0)).is_infinite is not True:
            return self.rewrite_intractable(self._args)._eval_nseries(x, n, logx, Integer(0))
        return Application._eval_nseries(self, x, n, logx, Integer(0))

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        # (not SymPy's, which has none: the limit of x**nu*besselk(nu, x) at 0 for a positive symbol nu
        # stopped on it) the leading term of the function written out where the argument tends to 0, or may:
        # there the helper is singular. At a finite point which is not 0 the helper is regular and stays (the
        # generic rule): written out, the leading term of _besselk(0, x - exp(-x)) in w = exp(-x) was
        # exp(x)*besselk(0, x), whose exp(x) went into the power of w, and gruntz met besselk(0, x), of no
        # known growth, in the leading coefficient of exp(2*x)*(besselk(0, x - exp(-x)) - besselk(0, x))
        # (and, series round GR, only where the limit is free of the symbol of logx: see _stays_finite)
        limit = self._args[1].limit(x, Integer(0))
        if limit.is_infinite is not True and limit.is_zero is not False and _stays_finite(self._args[1], x, logx):
            return self.rewrite_intractable(self._args).as_leading_term(x, logx=logx, cdir=cdir)
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def besselis(nu: ExprLike, z: ExprLike) -> Expr:
    """``_besseli(nu, z)``, evaluated (nothing to evaluate: the node)."""
    return BesselIs.apply(to_expr(nu), to_expr(z))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:_besselk
class BesselKs(DefinedFunction):
    """SymPy's helper ``_besselk(nu, z) = exp(z)*besselk(nu, z)``, which
    makes ``besselk`` tractable for the Gruntz algorithm, unevaluated
    (``besselks`` evaluates). As SymPy's, it has no numerical value."""

    function_name = '_besselk'
    nargs = frozenset({2})

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:_besselk._eval_aseries
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        if isinstance(args0[1], (Infinity, NegativeInfinity)):
            nu, z = self._args
            terms, o = _bessel_asymptotic_terms(nu, z, n, x, Integer(-2))
            return add(mul(sqrt(pi / 2), add(*terms)), o)
        return DefinedFunction._eval_aseries(self, n, args0, x, logx)

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """SymPy's ``_eval_rewrite_as_intractable``: ``exp(z)*besselk(nu, z)``."""
        nu, z = args
        return mul(exp(z), besselk(nu, z))

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:_besselk._eval_nseries
    def _eval_nseries(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        from sympy_extras.core.function import Application
        if self._args[1].limit(x, Integer(0)).is_infinite is not True:
            return self.rewrite_intractable(self._args)._eval_nseries(x, n, logx, Integer(0))
        return Application._eval_nseries(self, x, n, logx, Integer(0))

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        # (not SymPy's, which has none: the limit of x**nu*besselk(nu, x) at 0 for a positive symbol nu
        # stopped on it) the leading term of the function written out where the argument tends to 0, or may:
        # there the helper is singular. At a finite point which is not 0 the helper is regular and stays (the
        # generic rule): written out, the leading term of _besselk(0, x - exp(-x)) in w = exp(-x) was
        # exp(x)*besselk(0, x), whose exp(x) went into the power of w, and gruntz met besselk(0, x), of no
        # known growth, in the leading coefficient of exp(2*x)*(besselk(0, x - exp(-x)) - besselk(0, x))
        # (and, series round GR, only where the limit is free of the symbol of logx: see _stays_finite)
        limit = self._args[1].limit(x, Integer(0))
        if limit.is_infinite is not True and limit.is_zero is not False and _stays_finite(self._args[1], x, logx):
            return self.rewrite_intractable(self._args).as_leading_term(x, logx=logx, cdir=cdir)
        return DefinedFunction._eval_as_leading_term(self, x, logx, cdir)

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def besselks(nu: ExprLike, z: ExprLike) -> Expr:
    """``_besselk(nu, z)``, evaluated (nothing to evaluate: the node)."""
    return BesselKs.apply(to_expr(nu), to_expr(z))


def besselj(nu: ExprLike, z: ExprLike) -> Expr:
    """``besselj(nu, z)``, evaluated."""
    return BesselJ.apply(to_expr(nu), to_expr(z))


def bessely(nu: ExprLike, z: ExprLike) -> Expr:
    """``bessely(nu, z)``, evaluated."""
    return BesselY.apply(to_expr(nu), to_expr(z))


def besseli(nu: ExprLike, z: ExprLike) -> Expr:
    """``besseli(nu, z)``, evaluated."""
    return BesselI.apply(to_expr(nu), to_expr(z))


def besselk(nu: ExprLike, z: ExprLike) -> Expr:
    """``besselk(nu, z)``, evaluated."""
    return BesselK.apply(to_expr(nu), to_expr(z))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:hankel1
class Hankel1(BesselBase):
    """The Hankel function of the first kind ``hankel1(nu, z)``,
    unevaluated (``hankel1`` evaluates; SymPy gives it no values)."""

    function_name = 'hankel1'
    generic_nseries = True
    real_on_real_axis = False

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        # (not SymPy's: no value)
        return zoo if args[1].is_zero and args[0].is_real else None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        nu, z = self.args
        return add(besselj(nu, z), mul(I, bessely(nu, z))) if _vanishes(z, x) else None

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        nu, z = self.args
        return hankel2(conjugate(nu), conjugate(z)) if z.is_extended_negative is False else None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if values[1] == 0 else value_or_zero(lambda options: mpmath.hankel1(values[0], values[1], **options))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (:mod:`._bessel_asymptotics`, DLMF 10.17, 10.40)."""
        from ._bessel_asymptotics import bessel_at_infinity
        found = bessel_at_infinity('H1', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:hankel2
class Hankel2(BesselBase):
    """The Hankel function of the second kind ``hankel2(nu, z)``,
    unevaluated (``hankel2`` evaluates; SymPy gives it no values)."""

    function_name = 'hankel2'
    generic_nseries = True
    real_on_real_axis = False

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        # (not SymPy's: no value)
        return zoo if args[1].is_zero and args[0].is_real else None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        nu, z = self.args
        return add(besselj(nu, z), mul(MINUS_ONE, I, bessely(nu, z))) if _vanishes(z, x) else None

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        nu, z = self.args
        return hankel1(conjugate(nu), conjugate(z)) if z.is_extended_negative is False else None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return None if values[1] == 0 else value_or_zero(lambda options: mpmath.hankel2(values[0], values[1], **options))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity along a ray
        (:mod:`._bessel_asymptotics`, DLMF 10.17, 10.40)."""
        from ._bessel_asymptotics import bessel_at_infinity
        found = bessel_at_infinity('H2', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:SphericalBesselBase
class SphericalBesselBase(BesselBase):
    """The derivative of the spherical Bessel functions,
    ``f(n - 1, z) - f(n, z)*(n + 1)/z``."""

    def fdiff(self, argindex: int) -> Expr:
        if argindex != 2:
            return DefinedFunction.fdiff(self, argindex)
        nu, z = self.args
        from sympy_extras.core.mul import div
        return sub(type(self).apply(sub(nu, ONE), z), div(mul(self, add(nu, ONE)), z))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def _spherical(kind: str, n: mpmath.mpc, z: mpmath.mpc) -> Optional[mpmath.mpc]:
    if z == 0:
        return None
    # not sqrt(pi/(2*z)), as in SymPy: on the negative axis that has the other
    # sign, and jn and yn of an integer order are single-valued
    root = mpmath.sqrt(mpmath.pi/2)/mpmath.sqrt(z)
    if kind == 'j':
        return mpmath.mpc(root*value_or_zero(lambda options: mpmath.besselj(n + 0.5, z, **options)))
    return mpmath.mpc(root*value_or_zero(lambda options: mpmath.bessely(n + 0.5, z, **options)))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:jn
class SphericalJ(SphericalBesselBase):
    """The spherical Bessel function of the first kind ``jn(nu, z)``,
    unevaluated (``jn`` evaluates)."""

    function_name = 'jn'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        nu, z = args
        if z.is_zero:
            if nu.is_zero:
                return ONE
            if nu.is_integer:
                return Integer(0) if nu.is_positive else zoo
            if isinstance(nu, Rational):
                # not SymPy's (no value): z**nu, but for an integer nu + 1/2 < 0
                return Integer(0) if nu.is_positive or (nu.q == 2 and nu.p < -1) else zoo
        if isinstance(z, (Infinity, NegativeInfinity)):
            return Integer(0)
        return None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        nu, z = self.args
        if not _vanishes(z, x):
            return None
        if isinstance(nu, Integer) and abs(nu.p) <= 64:
            return _spherical_by_waves(nu.p, z, (1, 0))
        return mul(_spherical_factor(z), besselj(add(nu, HALF), z))

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        value = self.numeric([nu, w])
        return None if value is None else mpmath.mpc(value * mpmath.exp(2j * mpmath.pi * n * nu))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The closed form for an integer order, else the expansion of the
        cylinder function (:mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import spherical_at_infinity
        found = spherical_at_infinity('j', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return _spherical('j', values[0], values[1])


def _spherical_y_on_sheet(nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
    """``yn(nu, w*exp_polar(2*pi*I*n))``: ``bessely`` of the order ``nu +
    1/2`` there times ``sqrt(pi/2)/sqrt(z)``, whose root changes its sign
    with every turn."""
    order = nu + mpmath.mpf(1)/2
    y = BesselY(ONE, ONE)._on_sheet(order, w, n)
    return None if y is None else mpmath.mpc((-1)**n * mpmath.sqrt(mpmath.pi/2) / mpmath.sqrt(w) * y)


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:yn
class SphericalY(SphericalBesselBase):
    """The spherical Bessel function of the second kind ``yn(nu, z)``,
    unevaluated (``yn`` evaluates; SymPy gives it no values)."""

    function_name = 'yn'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        # not SymPy's: the node yn(1, 0) counted as a finite number, and x*yn(1, sqrt(x)) tended to 0 at 0, not to -1
        nu, z = args
        if z.is_zero:
            if nu.is_integer and nu.is_negative:
                return ONE if nu == MINUS_ONE else Integer(0) if add(nu, ONE).is_negative else None
            if nu.is_nonnegative or (nu.is_real and nu.is_integer is False):
                return zoo
        return None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        nu, z = self.args
        if not _vanishes(z, x):
            return None
        if isinstance(nu, Integer) and abs(nu.p) <= 64:
            return _spherical_by_waves(nu.p, z, (0, 1))
        return mul(_spherical_factor(z), bessely(add(nu, HALF), z))

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        return _spherical_y_on_sheet(nu, w, n)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The closed form for an integer order, else the expansion of the
        cylinder function (:mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import spherical_at_infinity
        found = spherical_at_infinity('y', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return _spherical('y', values[0], values[1])


def _airy_asymptotic(z: Expr, n: int, x: Symbol, point: Expr, kind: str, scaled: bool = False) -> Optional[Expr]:
    """The asymptotic series of ``airyai`` (``kind`` ``'ai'``) or
    ``airybi`` (``'bi'``) at an argument ``z`` going to ``oo`` or ``-oo``
    (DLMF 9.7.5, 9.7.7, 9.7.9, 9.7.11): with ``zeta = 2/3*w**(3/2)``, ``w
    = |z|`` and ``u_k = gamma(3k + 1/2)/(54**k k! gamma(k + 1/2))``,
    ``airyai(z) ~ exp(-zeta)/(2 sqrt(pi) z**(1/4)) sum (-1)**k
    u_k/zeta**k`` and ``airybi(z) ~ exp(zeta)/(sqrt(pi) z**(1/4)) sum
    u_k/zeta**k`` at ``oo``; at ``-oo`` the oscillating forms
    ``(cos(zeta - pi/4) P - sin(zeta - pi/4) Q)``-like sums of the even
    and odd terms. ``None`` at another point. With ``scaled`` the
    series of ``airyai(z)*exp(zeta)`` or ``airybi(z)*exp(-zeta)`` at
    ``oo`` (the helpers :class:`AiryAis`, :class:`AiryBis`), ``None`` at
    ``-oo``."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from .gamma_functions import gamma
    if isinstance(point, Infinity):
        w = z
    elif isinstance(point, NegativeInfinity):
        w = mul(MINUS_ONE, z)
    else:
        return None
    zeta = mul(Rational(2, 3), pow(w, Rational(3, 2)))
    count = max(n, 1)
    u = [div(gamma(Rational(6 * k + 1, 2)), mul(pow(Integer(54), Integer(k)), factorial(Integer(k)),
                                                gamma(Rational(2 * k + 1, 2)))) for k in range(count)]
    o = order(pow(zeta, Integer(-count)), x)
    root = mul(sqrt(pi), pow(w, Rational(1, 4)))
    if isinstance(point, Infinity):
        if kind == 'ai':
            terms = [mul(Integer((-1)**k), u[k], pow(zeta, Integer(-k))) for k in range(count)]
            growth = ONE if scaled else exp(mul(MINUS_ONE, zeta))
            return mul(div(growth, mul(Integer(2), root)), add(*terms, o))
        terms = [mul(u[k], pow(zeta, Integer(-k))) for k in range(count)]
        return mul(div(ONE if scaled else exp(zeta), root), add(*terms, o))
    if scaled:
        return None
    even = add(*[mul(Integer((-1)**(k // 2)), u[k], pow(zeta, Integer(-k))) for k in range(0, count, 2)])
    odd = add(*[mul(Integer((-1)**(k // 2)), u[k], pow(zeta, Integer(-k))) for k in range(1, count, 2)])
    phase = sub(zeta, div(pi, Integer(4)))
    if kind == 'ai':
        body = add(mul(cos(phase), even), mul(sin(phase), odd))
    else:
        body = add(mul(MINUS_ONE, sin(phase), even), mul(cos(phase), odd))
    return mul(div(ONE, root), add(body, o))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:AiryBase
class AiryBase(DefinedFunction):
    """The common methods of the Airy functions: conjugate, complex parts
    ``((f(z) + f(conj(z)))/2, I*(f(conj(z)) - f(z))/2)``, the real fact."""

    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        return type(self).apply(conjugate(self.args[0]))

    def _eval_as_real_imag(self, deep: bool, ignore: Optional[Expr], hints: Optional[ExpandHints] = None) -> Optional[tuple[Expr, Expr]]:
        from sympy_extras.core.mul import div
        from sympy_extras.functions.elementary.complexes import conjugate
        z = self.args[0]
        cls = type(self)
        f_z, f_conjugate = cls.apply(z), cls.apply(conjugate(z))
        return (div(add(f_z, f_conjugate), Integer(2)), div(mul(I, sub(f_conjugate, f_z)), Integer(2)))

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        # (SymPy also has False for an argument which is not real: airyai(3.2515...*I) is -3.3722...)
        if facts_of(self.args[0]).get('extended_real'):
            facts['extended_real'] = True
        return facts


def _airy_at_zero(power: Rational, gamma_argument: Rational, numerator: Expr) -> Expr:
    """``numerator/(3**power*gamma(gamma_argument))`` (SymPy's values at 0)."""
    from sympy_extras.core.mul import div
    from .gamma_functions import gamma
    return div(numerator, mul(pow(Integer(3), power), gamma(gamma_argument)))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:airyai
class AiryAi(AiryBase):
    """The Airy function ``airyai(z)``, unevaluated (``airyai``
    evaluates)."""

    unbranched = True

    function_name = 'airyai'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        from sympy_extras.core.numbers import NaN
        if isinstance(z, NaN):
            return nan
        if isinstance(z, (Infinity, NegativeInfinity)):
            return Integer(0)
        if z.is_zero:
            return _airy_at_zero(Rational(2, 3), Rational(2, 3), ONE)
        return None

    def fdiff(self, argindex: int) -> Expr:
        return airyaiprime(self.args[0])

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:airyai.taylor_term
    def taylor_term(self, n: int, x: Expr, previous: Optional[Expr] = None) -> Expr:
        """The closed form of the term (SymPy's recurrence on the
        previous terms needs two of them, never given by the generic
        expansion)."""
        from sympy_extras.functions.combinatorial.factorials import factorial
        from sympy_extras.functions.elementary.trigonometric import sin
        from sympy_extras.functions.special.gamma_functions import gamma
        if n < 0:
            return Integer(0)
        k = Integer(n)
        return (ONE / (Integer(3)**Rational(2, 3) * pi) * gamma((k + 1) / 3) * sin(Rational(2, 3) * pi * (k + 1))
                / factorial(k) * (Integer(3)**Rational(1, 3) * x)**k)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.airyai(_real_values(values)[0]))

    # own code: SymPy has no asymptotic series of the Airy functions (PoleError)
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series along the real axis (DLMF 9.7)."""
        found = _airy_asymptotic(self._args[0], n, x, args0[0], 'ai')
        if found is None:
            # along the other rays (DLMF 9.7.5, 9.7.7, 9.2.11)
            from ._bessel_asymptotics import airy_at_infinity
            found = airy_at_infinity('airyai', self._args[0], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:airybi
class AiryBi(AiryBase):
    """The Airy function ``airybi(z)``, unevaluated (``airybi``
    evaluates)."""

    unbranched = True

    function_name = 'airybi'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        from sympy_extras.core.numbers import NaN
        if isinstance(z, NaN):
            return nan
        if isinstance(z, Infinity):
            return oo
        if isinstance(z, NegativeInfinity):
            return Integer(0)
        if z.is_zero:
            return _airy_at_zero(Rational(1, 6), Rational(2, 3), ONE)
        return None

    def fdiff(self, argindex: int) -> Expr:
        return airybiprime(self.args[0])

    # PORTED FROM SYMPY: sympy/functions/special/bessel.py:airybi.taylor_term
    def taylor_term(self, n: int, x: Expr, previous: Optional[Expr] = None) -> Expr:
        """The closed form of the term (as for ``airyai``)."""
        from sympy_extras.functions.combinatorial.factorials import factorial
        from sympy_extras.functions.elementary.complexes import abs_
        from sympy_extras.functions.elementary.trigonometric import sin
        from sympy_extras.functions.special.gamma_functions import gamma
        if n < 0:
            return Integer(0)
        k = Integer(n)
        return (ONE / (Integer(3)**Rational(1, 6) * pi) * gamma((k + 1) / 3) * abs_(sin(Rational(2, 3) * pi * (k + 1)))
                / factorial(k) * (Integer(3)**Rational(1, 3) * x)**k)

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.airybi(_real_values(values)[0]))

    # own code: SymPy has no asymptotic series of the Airy functions (PoleError)
    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The asymptotic series along the real axis (DLMF 9.7)."""
        found = _airy_asymptotic(self._args[0], n, x, args0[0], 'bi')
        if found is None:
            # along the other rays (DLMF 9.7.5, 9.7.7, 9.2.11)
            from ._bessel_asymptotics import airy_at_infinity
            found = airy_at_infinity('airybi', self._args[0], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found


class _AiryScaled(DefinedFunction):
    """The common methods of the helpers :class:`AiryAis` and
    :class:`AiryBis`: the asymptotic series at ``oo``, the rewriting back."""

    generic_nseries = True
    #: ``'ai'`` or ``'bi'``
    airy_kind = 'ai'

    def _zeta(self) -> Expr:
        return mul(Rational(2, 3), pow(self._args[0], Rational(3, 2)))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        found = _airy_asymptotic(self._args[0], n, x, args0[0], self.airy_kind, scaled=True)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def rewrite_intractable(self, args: tuple[Expr, ...]) -> Expr:
        """The helper written with the Airy function."""
        z = args[0]
        zeta = mul(Rational(2, 3), pow(z, Rational(3, 2)))
        if self.airy_kind == 'ai':
            return mul(airyai(z), exp(zeta))
        return mul(airybi(z), exp(mul(MINUS_ONE, zeta)))

    def fdiff(self, argindex: int) -> Expr:
        z = self._args[0]
        if self.airy_kind == 'ai':
            return add(mul(airyaiprime(z), exp(self._zeta())), mul(sqrt(z), self))
        return sub(mul(airybiprime(z), exp(mul(MINUS_ONE, self._zeta()))), mul(sqrt(z), self))

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        z = values[0]
        zeta = mpmath.mpf(2)/3 * z**mpmath.mpf(1.5)
        if self.airy_kind == 'ai':
            return mpmath.mpc(mpmath.airyai(z) * mpmath.exp(zeta))
        return mpmath.mpc(mpmath.airybi(z) * mpmath.exp(-zeta))

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


# own code: SymPy has no tractable form of the Airy functions, and its Gruntz algorithm takes airybi(x) for a
# function of the comparability class of x (sympy/sympy#10804: the limit of airybi(x)*x**(1/4)*exp(-2*x**(3/2)/3)
# at oo was 0, not 1/sqrt(pi))
class AiryAis(_AiryScaled):
    """The helper ``airyai(z)*exp(2/3*z**(3/2))``, which makes ``airyai``
    tractable for the Gruntz algorithm at an argument going to ``oo`` (as
    ``_erfs`` does ``erf``): it varies as a power of ``z`` there,
    ``1/(2*sqrt(pi)*z**(1/4))`` first (DLMF 9.7.5). Unevaluated, not
    SymPy's."""

    function_name = '_airyais'
    airy_kind = 'ai'


class AiryBis(_AiryScaled):
    """The helper ``airybi(z)*exp(-2/3*z**(3/2))``, which makes ``airybi``
    tractable for the Gruntz algorithm at an argument going to ``oo``:
    ``1/(sqrt(pi)*z**(1/4))`` first (DLMF 9.7.7). Unevaluated, not
    SymPy's."""

    function_name = '_airybis'
    airy_kind = 'bi'


def airyais(z: ExprLike) -> Expr:
    """``_airyais(z)``, evaluated (nothing to evaluate: the node)."""
    return AiryAis.apply(to_expr(z))


def airybis(z: ExprLike) -> Expr:
    """``_airybis(z)``, evaluated (nothing to evaluate: the node)."""
    return AiryBis.apply(to_expr(z))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:airyaiprime
class AiryAiPrime(AiryBase):
    """The derivative ``airyaiprime(z)`` of ``airyai``, unevaluated
    (``airyaiprime`` evaluates)."""

    unbranched = True

    function_name = 'airyaiprime'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        from sympy_extras.core.numbers import NaN
        if isinstance(z, NaN):
            return nan
        if isinstance(z, Infinity):
            return Integer(0)
        if z.is_zero:
            return _airy_at_zero(Rational(1, 3), Rational(1, 3), MINUS_ONE)
        return None

    def fdiff(self, argindex: int) -> Expr:
        return mul(self.args[0], airyai(self.args[0]))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity (DLMF 9.7.6,
        9.7.8, 9.7.10, 9.7.12; :mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import airy_at_infinity
        found = airy_at_infinity('airyaiprime', self._args[0], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.airyai(values[0], derivative=1))


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:airybiprime
class AiryBiPrime(AiryBase):
    """The derivative ``airybiprime(z)`` of ``airybi``, unevaluated
    (``airybiprime`` evaluates)."""

    unbranched = True

    function_name = 'airybiprime'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [z] = args
        from sympy_extras.core.mul import div
        from sympy_extras.core.numbers import NaN
        from .gamma_functions import gamma
        if isinstance(z, NaN):
            return nan
        if isinstance(z, Infinity):
            return oo
        # no value at -oo: Bi'(-x) oscillates with the growing amplitude
        # x**(1/4)/sqrt(pi) (DLMF 9.7.12); SymPy returns 0
        if z.is_zero:
            return div(pow(Integer(3), Rational(1, 6)), gamma(Rational(1, 3)))
        return None

    def fdiff(self, argindex: int) -> Expr:
        return mul(self.args[0], airybi(self.args[0]))

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The expansion at an argument going to infinity (DLMF 9.7.6,
        9.7.8, 9.7.10, 9.7.12; :mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import airy_at_infinity
        found = airy_at_infinity('airybiprime', self._args[0], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return mpmath.mpc(mpmath.airybi(values[0], derivative=1))


def hankel1(nu: ExprLike, z: ExprLike) -> Expr:
    """``hankel1(nu, z)``, evaluated."""
    return Hankel1.apply(to_expr(nu), to_expr(z))


def hankel2(nu: ExprLike, z: ExprLike) -> Expr:
    """``hankel2(nu, z)``, evaluated."""
    return Hankel2.apply(to_expr(nu), to_expr(z))


def jn(nu: ExprLike, z: ExprLike) -> Expr:
    """The spherical Bessel function ``jn(nu, z)``, evaluated."""
    return SphericalJ.apply(to_expr(nu), to_expr(z))


def yn(nu: ExprLike, z: ExprLike) -> Expr:
    """The spherical Bessel function ``yn(nu, z)``, evaluated."""
    return SphericalY.apply(to_expr(nu), to_expr(z))


def airyai(z: ExprLike) -> Expr:
    """``airyai(z)``, evaluated."""
    return AiryAi.apply(to_expr(z))


def airybi(z: ExprLike) -> Expr:
    """``airybi(z)``, evaluated."""
    return AiryBi.apply(to_expr(z))


def airyaiprime(z: ExprLike) -> Expr:
    """``airyaiprime(z)``, evaluated."""
    return AiryAiPrime.apply(to_expr(z))


def airybiprime(z: ExprLike) -> Expr:
    """``airybiprime(z)``, evaluated."""
    return AiryBiPrime.apply(to_expr(z))



def _spherical_hankel(n: mpmath.mpc, z: mpmath.mpc, sign: int) -> Optional[mpmath.mpc]:
    """``jn(n, z) + sign*I*yn(n, z)``, the bits which the sum loses
    recorded for :func:`~sympy_extras.core.evalf.evalf` to raise the
    working precision: off the real axis the two terms grow like
    ``exp(|im(z)|)`` and the sum, ``hn1(0, 20*I) = -exp(-20)/20``, cancels
    (it was 0.0 at ``1 + 30*I``, wrong from the 6th digit at ``20*I``:
    sympy/sympy#32168 EC4)."""
    from sympy_extras.core.evalf import record_cancellation
    j, y = _spherical('j', n, z), _spherical('y', n, z)
    if j is None or y is None:
        return None
    parts = [mpmath.mpc(j), mpmath.mpc(sign * 1j * y)]
    total = mpmath.mpc(parts[0] + parts[1])
    record_cancellation(parts, total, int(mpmath.mp.prec))
    return total


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:hn1
class SphericalHankel1(SphericalBesselBase):
    """The spherical Hankel function of the first kind ``hn1(nu, z) =
    jn(nu, z) + I*yn(nu, z)`` (no values of its own, as in SymPy)."""

    function_name = 'hn1'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        # (not SymPy's: no value)
        return zoo if args[1].is_zero and args[0].is_real else None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        nu, z = self.args
        if not _vanishes(z, x):
            return None
        if isinstance(nu, Integer) and abs(nu.p) <= 64:
            return _spherical_by_waves(nu.p, z, (1, I))
        order = add(nu, HALF)
        return mul(_spherical_factor(z), add(besselj(order, z), mul(I, bessely(order, z))))

    # (not SymPy's, which conjugates to the function itself: jn and yn are real on the positive axis)
    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        nu, z = self.args
        return hn2(conjugate(nu), conjugate(z)) if z.is_extended_negative is False else None

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        j, y = SphericalJ(ONE, ONE)._on_sheet(nu, w, n), _spherical_y_on_sheet(nu, w, n)
        return None if j is None or y is None else mpmath.mpc(j + 1j * y)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The closed form for an integer order, else the expansion of the
        cylinder function (:mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import spherical_at_infinity
        found = spherical_at_infinity('h1', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return _spherical_hankel(values[0], values[1], 1)


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:hn2
class SphericalHankel2(SphericalBesselBase):
    """The spherical Hankel function of the second kind ``hn2(nu, z) =
    jn(nu, z) - I*yn(nu, z)`` (no values of its own, as in SymPy)."""

    function_name = 'hn2'
    generic_nseries = True

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        # (not SymPy's: no value)
        return zoo if args[1].is_zero and args[0].is_real else None

    def _regular_form(self, x: Symbol) -> Optional[Expr]:
        nu, z = self.args
        if not _vanishes(z, x):
            return None
        if isinstance(nu, Integer) and abs(nu.p) <= 64:
            return _spherical_by_waves(nu.p, z, (1, mul(MINUS_ONE, I)))
        order = add(nu, HALF)
        return mul(_spherical_factor(z), add(besselj(order, z), mul(MINUS_ONE, I, bessely(order, z))))

    # (not SymPy's, which conjugates to the function itself: jn and yn are real on the positive axis)
    def _eval_conjugate(self) -> Optional[Expr]:
        from sympy_extras.functions.elementary.complexes import conjugate
        nu, z = self.args
        return hn1(conjugate(nu), conjugate(z)) if z.is_extended_negative is False else None

    def _on_sheet(self, nu: mpmath.mpc, w: mpmath.mpc, n: int) -> Optional[mpmath.mpc]:
        j, y = SphericalJ(ONE, ONE)._on_sheet(nu, w, n), _spherical_y_on_sheet(nu, w, n)
        return None if j is None or y is None else mpmath.mpc(j + -1j * y)

    def _eval_aseries(self, n: int, args0: Sequence[Expr], x: Symbol, logx: Optional[Expr]) -> Expr:
        """The closed form for an integer order, else the expansion of the
        cylinder function (:mod:`._bessel_asymptotics`)."""
        from ._bessel_asymptotics import spherical_at_infinity
        found = spherical_at_infinity('h2', self._args[0], self._args[1], x, n, logx)
        if found is None:
            return DefinedFunction._eval_aseries(self, n, args0, x, logx)
        return found

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        return _spherical_hankel(values[0], values[1], -1)


# PORTED FROM SYMPY: sympy/functions/special/bessel.py:marcumq
class MarcumQ(DefinedFunction):
    """The Marcum Q-function ``marcumq(m, a, b)``, unevaluated
    (``marcumq`` evaluates)."""

    function_name = 'marcumq'
    generic_nseries = True
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        from sympy_extras.core.mul import div
        from sympy_extras.functions.elementary.exponential import exp
        from .gamma_functions import gamma, uppergamma
        m, a, b = args
        zero = Integer(0)
        if a.is_zero:
            if m.is_zero and b.is_zero:
                return zero
            return div(uppergamma(m, mul(pow(b, Integer(2)), HALF)), gamma(m))
        if m.is_zero and b.is_zero:
            return sub(ONE, div(ONE, exp(mul(pow(a, Integer(2)), HALF))))
        if a == b:
            decay = exp(mul(MINUS_ONE, pow(a, Integer(2))))
            if m == ONE:
                return mul(add(ONE, mul(decay, besseli(Integer(0), pow(a, Integer(2))))), HALF)
            if m == Integer(2):
                return add(HALF, mul(HALF, decay, besseli(Integer(0), pow(a, Integer(2)))),
                           mul(decay, besseli(ONE, pow(a, Integer(2)))))
        return None

    def fdiff(self, argindex: int) -> Expr:
        from sympy_extras.core.mul import div
        from sympy_extras.functions.elementary.exponential import exp
        m, a, b = self.args
        if argindex == 2:
            return mul(a, add(mul(MINUS_ONE, marcumq(m, a, b)), marcumq(add(ONE, m), a, b)))
        if argindex == 3:
            return mul(div(mul(MINUS_ONE, pow(b, m)), pow(a, sub(m, ONE))),
                       exp(div(mul(MINUS_ONE, add(pow(a, Integer(2)), pow(b, Integer(2)))), Integer(2))),
                       besseli(sub(m, ONE), mul(a, b)))
        return DefinedFunction.fdiff(self, argindex)

    def _eval_facts(self) -> dict[str, bool]:
        facts: dict[str, bool] = {'commutative': True}
        m, a, b = self.args
        if a.is_zero and m.is_zero and b.is_zero:
            facts['zero'] = True
        return facts


def hn1(nu: ExprLike, z: ExprLike) -> Expr:
    """``hn1(nu, z)``."""
    return SphericalHankel1.apply(to_expr(nu), to_expr(z))


def hn2(nu: ExprLike, z: ExprLike) -> Expr:
    """``hn2(nu, z)``."""
    return SphericalHankel2.apply(to_expr(nu), to_expr(z))


def marcumq(m: ExprLike, a: ExprLike, b: ExprLike) -> Expr:
    """``marcumq(m, a, b)``, evaluated."""
    return MarcumQ.apply(to_expr(m), to_expr(a), to_expr(b))



# PORTED FROM SYMPY: sympy/functions/special/bessel.py:jn_zeros (method "sympy")
def jn_zeros(n: int, k: int, dps: int = 15) -> list[Expr]:
    """The first ``k`` zeros of the spherical Bessel function ``jn(n, x)``,
    floats at ``dps`` digits (mpmath's ``besseljzero`` of order ``n + 1/2``)."""
    from sympy_extras.core.numbers import Float, dps_to_prec
    prec = dps_to_prec(dps)
    zeros: list[Expr] = []
    with working_precision(prec):
        # int(): the integers of the core too (issue #78: parse('jn_zeros(1, 2)'))
        for index in range(1, int(k) + 1):
            zeros.append(Float(str(mpmath.besseljzero(mpmath.mpf(int(n)) + mpmath.mpf(0.5), index)), dps=dps))
    return zeros
