"""Closed forms of the trigonometric series ``sum(sin(alpha*k + beta)/k**s,
k >= 1)`` and ``sum(cos(alpha*k + beta)/k**s, k >= 1)`` for a real
frequency ``alpha`` (a number or a real symbol) and a positive integer
``s``: the Fourier series of the Bernoulli polynomials [DLMF]_ (24.8.1,
24.8.2), with ``t = alpha/(2*pi) - floor(alpha/(2*pi))`` in ``[0, 1)``,

``sum(cos(alpha*k)/k**s) = (-1)**(s/2 + 1)*(2*pi)**s*B_s(t)/(2*s!)`` (``s`` even),

``sum(sin(alpha*k)/k**s) = (-1)**((s + 1)/2)*(2*pi)**s*B_s(t)/(2*s!)`` (``s`` odd;
for ``s = 1`` where ``alpha`` is no multiple of ``2*pi``: every term is 0
at the multiples),

and ``sum(cos(alpha*k)/k) = -log(2*abs(sin(alpha/2)))`` where ``alpha``
is no multiple of ``2*pi`` (the real part of ``-log(1 - exp(I*alpha))``,
the series of the logarithm on the unit circle). The series of the other parity are Clausen
functions and are not written. A factor ``(-1)**k`` adds ``pi`` to the
frequency, and products of sines and cosines are written as sums.

Examples
========

>>> from sympy_extras.core import Symbol, pi
>>> from sympy_extras.functions import cos, sin
>>> from sympy_extras.concrete.fouriersums import fourier_series_sum
>>> k = Symbol('k', integer=True)
>>> fourier_series_sum(sin(k)/k, k, 1), fourier_series_sum(cos(2*k)/k**2, k, 1)
(-1/2 + pi/2, -pi + 1 + pi**2/6)
>>> fourier_series_sum((-1)**k*sin(k)/k, k, 1)
-1/2

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 24.8(i).
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Infinity, Integer, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import eq
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.combinatorial.numbers import bernoulli
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions.elementary.integers import floor
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Sin, cos, sin
from sympy_extras.functions.special.zeta_functions import zeta

__all__ = ['fourier_series_sum', 'Wave', 'alternating_sign', 'linear_wave', 'waves_of_product']

#: the largest lower limit whose first terms are subtracted
_MAX_LOWER = 64


class Wave:
    """``sin(alpha*k + beta)`` (``sine``) or ``cos(alpha*k + beta)``."""

    def __init__(self, sine: bool, alpha: Expr, beta: Expr) -> None:
        self.sine: Final[bool] = sine
        self.alpha: Final[Expr] = alpha
        self.beta: Final[Expr] = beta


def alternating_sign(node: Basic, k: Symbol) -> Optional[tuple[Integer, Expr]]:
    """``(m, c)`` when ``node`` is ``(-1)**(m*k + c)`` with integers ``m``
    (a number, not zero) and ``c`` (without ``k``), ``None`` otherwise."""
    if not isinstance(node, Pow) or node.base != -1 or k not in node.exp.free_symbols:
        return None
    slope = node.exp.diff(k)
    rest = as_expr(node.exp.subs(k, 0))
    if not isinstance(slope, Integer) or rest.is_integer is not True or (node.exp - slope*k - rest).expand() != 0:
        return None
    return slope, rest


def linear_wave(node: Basic, k: Symbol) -> Optional[Wave]:
    """The wave of a sine or cosine of ``alpha*k + beta`` with real
    ``alpha`` and ``beta`` without ``k``, ``None`` for another node."""
    if not isinstance(node, (Sin, Cos)):
        return None
    argument = as_expr(node.args[0])
    alpha = argument.diff(k)
    beta = as_expr(argument.subs(k, 0))
    if k in alpha.free_symbols or alpha.is_real is not True or beta.is_real is not True:
        return None
    if (argument - alpha*k - beta).expand() != 0:
        return None
    return Wave(isinstance(node, Sin), alpha, beta)


def waves_of_product(factors: Sequence[Expr], k: Symbol) -> Optional[list[tuple[Expr, Optional[Wave]]]]:
    """The product of the factors, positive integer powers of sines and
    cosines of ``alpha*k + beta`` and powers ``(-1)**(m*k + c)``, as a sum
    of weights times waves (no wave: a constant) at the integers ``k``:
    the products of sines and cosines are written as sums (``TR8``), and
    ``(-1)**k*cos(alpha*k + beta) = cos((alpha + pi)*k + beta)``. ``None``
    when a factor is of another kind."""
    from sympy_extras.simplify.fu import TR8
    trigonometric: list[Expr] = []
    shift = 0
    sign: Expr = Integer(1)
    for factor in factors:
        alternating = alternating_sign(factor, k)
        if alternating is not None:
            shift += alternating[0].p
            sign = sign*Integer(-1)**alternating[1]
            continue
        base, exponent = factor.as_base_exp()
        if linear_wave(base, k) is None or not isinstance(exponent, Integer) or exponent.p <= 0:
            return None
        trigonometric.append(factor)
    turn = pi*(shift % 2)
    found: list[tuple[Expr, Optional[Wave]]] = []
    for part in Add.make_args(TR8(mul(*trigonometric)).expand()):
        weight, node = part.as_independent(k, as_Add=False)
        if node == 1:
            found.append((sign*weight, Wave(False, turn, Integer(0)) if shift % 2 else None))
            continue
        wave = linear_wave(node, k)
        if wave is None:
            return None
        found.append((sign*weight, Wave(wave.sine, wave.alpha + turn, wave.beta)))
    return found


def _bernoulli_value(s: int, alpha: Expr) -> Expr:
    """``(2*pi)**s*B_s(t)/(2*s!)`` at ``t = alpha/(2*pi) - floor(alpha/(2*pi))``."""
    turns = alpha/(2*pi)
    t = turns - floor(turns)
    return ((2*pi)**s*bernoulli(Integer(s), t)/(2*factorial(Integer(s)))).expand()


def _sine_series(alpha: Expr, s: int) -> Optional[Expr]:
    multiple = sin(alpha/2).is_zero
    if multiple is True:
        return Integer(0)
    if s % 2 == 0:
        return None
    value = Integer(-1)**((s + 1)//2)*_bernoulli_value(s, alpha)
    if s == 1 and multiple is None:
        # B_1(0) = -1/2 is not the value at a multiple of 2*pi, where every term is 0
        return piecewise((Integer(0), eq(sin(alpha/2), 0)), (value, True))
    return value


def _cosine_series(alpha: Expr, s: int, alone: bool) -> Optional[Expr]:
    multiple = sin(alpha/2).is_zero
    if s % 2 == 0:
        return Integer(-1)**(s//2 + 1)*_bernoulli_value(s, alpha)
    if s == 1:
        if multiple is True:
            return None
        value = -log(2*abs_(sin(alpha/2)))
        if multiple is False:
            return value
        # the harmonic series at a multiple of 2*pi: with other terms beside it the sum is not written
        return piecewise((Infinity(), eq(sin(alpha/2), 0)), (value, True)) if alone else None
    return zeta(Integer(s)) if multiple is True else None


def fourier_series_sum(f: Expr, k: Symbol, lower: ExprLike) -> Optional[Expr]:
    """The sum of ``f`` over ``k`` from ``lower`` (a positive integer) to
    infinity when ``f`` is a combination of ``sin(alpha*k + beta)/k**s``
    and ``cos(alpha*k + beta)/k**s`` (real ``alpha``, positive integers
    ``s``) with a closed form (see the module docstring); ``None``
    otherwise. With a real symbol in ``alpha`` the value has ``floor``,
    and the multiples of ``2*pi`` are cases where the formula does not
    hold there.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.concrete.fouriersums import fourier_series_sum
    >>> k, a = Symbol('k', integer=True), Symbol('a', real=True)
    >>> fourier_series_sum(sin(a*k)/k, k, 1)
    Piecewise((0, Eq(sin(a/2), 0)), (-a/2 + pi*floor(a/(2*pi)) + pi/2, True))
    """
    lower = to_expr(lower)
    if not isinstance(lower, Integer) or lower.p < 1 or lower.p > _MAX_LOWER:
        return None
    # the terms weight*wave/k**s
    pieces: list[tuple[Expr, Wave, int]] = []
    for term in Add.make_args(f.expand()):
        coefficient, rest = term.as_independent(k, as_Add=False)
        waves: list[Expr] = []
        s = 0
        for factor in Mul.make_args(rest):
            base, exponent = factor.as_base_exp()
            if base == k and isinstance(exponent, Integer) and exponent.p < 0:
                s -= exponent.p
            else:
                waves.append(factor)
        if not waves or s == 0:
            return None
        product = waves_of_product(waves, k)
        if product is None:
            return None
        for weight, wave in product:
            if wave is None:
                return None
            pieces.append((coefficient*weight, wave, s))
    total: list[Expr] = []
    for coefficient, wave, s in pieces:
        alpha, beta = wave.alpha, wave.beta
        # sin(alpha*k + beta) = sin(alpha*k)*cos(beta) + cos(alpha*k)*sin(beta), and the cosine likewise
        if wave.sine:
            parts = [(cos(beta), True), (sin(beta), False)]
        else:
            parts = [(-sin(beta), True), (cos(beta), False)]
        parts = [(weight, sine) for weight, sine in parts if weight != 0]
        alone = len(pieces) == 1 and len(parts) == 1
        for weight, sine in parts:
            value = _sine_series(alpha, s) if sine else _cosine_series(alpha, s, alone)
            if value is None:
                return None
            total.append(coefficient*weight*value)
    first = [as_expr(f.subs(k, Integer(j))) for j in range(1, lower.p)]
    return add(*total) - add(*first)
