"""Antiderivatives of the G-function method off the positive axis.

:func:`~sympy_extras.integrals.meijerint.meijerint_indefinite` computes an
antiderivative ``F`` of ``f`` for a positive ``x``: the G-function of ``t =
a*x**b`` is expanded on the Riemann surface of the logarithm, and the
functions of ``F`` come at arguments ``u = c*x**k`` (``c`` possibly a polar
number, ``x*exp_polar(I*pi)/2``) with the values of the positive axis. Off
that axis the same formula, read with the principal branches, may be
another function: after the term ``x*erf(x**3)``, the antiderivative of
``erf(x**3)`` has ``-lowergamma(2/3, x**6)/sqrt(pi)``, right for ``|arg(x)|
< pi/6`` only, where the principal argument of ``x**6`` is ``6*arg(x)``.

A function of ``F`` with a branch point at ``u = 0`` is a branched factor,
a power ``u**s`` or a logarithm ``log(u)``, times or plus a function of
``u`` which is single valued:

* ``lowergamma(s, u) = u**s*Gamma(s)*gamma*(s, u)``, ``gamma*`` entire
  ([DLMF]_ 8.2.6, 8.2.7), ``uppergamma(s, u) = Gamma(s) - lowergamma(s,
  u)`` (8.2.3), ``uppergamma(-n, u)`` with the logarithm of ``E_1(u)``
  (8.4.15);
* ``expint(nu, u) = Gamma(1 - nu)*u**(nu - 1) - u**(nu - 1)*lowergamma(1 -
  nu, u)`` (8.19.1, 8.2.3), and ``-(-u)**(n - 1)*log(u)/(n - 1)!`` plus a
  single valued function for a positive integer ``n`` (8.19.8);
* ``Ei(u)``, ``Ci(u)``, ``Chi(u)``: ``log(u)`` plus an entire function
  (6.6.1, 6.6.6, 6.6.8; the principal ``Ei`` takes the mean of the two
  sides on its cut, ``(log(u) - log(1/u))/2``);
* ``besselj(nu, u)``, ``besseli(nu, u)``: ``u**nu`` times an entire
  function (10.2.2, 10.25.2); ``bessely`` and ``besselk`` the combinations
  10.2.3, 10.27.4 of those, or ``(2/pi)*besselj(n, u)*log(u)``,
  ``(-1)**(n + 1)*besseli(n, u)*log(u)`` plus a single valued function for
  an integer order (10.8.1, 10.31.1);
* a G-function, by Slater's theorem (16.17.2, 16.19.1), a sum of powers
  ``u**b_h`` times entire hypergeometric series when no two of its ``b_1,
  ..., b_m`` differ by an integer and ``p != q``.

Two rewritings keep the values on the positive axis and change the others:

* :func:`continued`: the branched factor of the positive axis, ``c**s*
  x**(k*s)`` or ``log(c) + k*log(x)`` with the principal power and
  logarithm of ``x``, replaces the principal one: the formula is then the
  analytic continuation of its values on the positive axis to the plane cut
  along the negative axis, the antiderivative there when the integrand is
  that continuation of itself (``erf(x**3)``, ``x**(1/4)*log(x)``):
  ``-lowergamma(2/3, x**6)/sqrt(pi)`` becomes ``-x**4*(x**6)**(-2/3)*
  lowergamma(2/3, x**6)/sqrt(pi)``, an entire function;
* :func:`constants`: the ratio or the difference between the branched
  factor of the positive axis and the principal one, which is constant on
  the positive axis, is kept as that constant: the functions are then the
  principal ones, those of an integrand such as ``Ei(-x)``, whose
  antiderivative ``x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x)`` becomes
  ``x*Ei(-x) + exp(-x)``. ``E_1`` and ``Ei`` are exchanged first when the
  integrand has the other one (:func:`exponential_integrals_as`):
  ``expint(1, u) = I*pi - Ei(u*exp_polar(I*pi))`` on the Riemann surface
  (6.2.2, 6.2.5).

Which one gives the antiderivative depends on the integrand, and the
caller checks the candidates (:func:`candidates`) at points off the
positive axis; a formula which is a ``Piecewise`` adds its pieces alone,
with ``acosh(u)`` written ``log(u + sqrt(u**2 - 1))``, whose derivative is
``1/sqrt(u**2 - 1)`` wherever the radical is analytic (the pieces of
``acosh(x - I)`` and ``-I*asin(x - I)`` of ``1/sqrt((x - I)**2 - 1)``
hold on the parts of a line where ``|x - I|`` is above or below 1 only).

The module works on the objects of the core and imports no SymPy.

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, chapters 6, 8,
   10 and 16, https://dlmf.nist.gov.
"""
from __future__ import annotations

import math
from typing import Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import DefinedFunction, expand_mul
from sympy_extras.core.expr import Expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.complexes import PolarLift, arg, unpolarify
from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, Log, exp, exp_polar, log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Cosh, Sinh, cosh, sinh
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Sin, cos, sin
from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselK, BesselY, besseli, besselj
from sympy_extras.functions.special.error_functions import (Chi, ChiNode, Ci, CiNode, Ei, EiNode, Erf, Erfc, Erfi,
                                                            Expint, FresnelC, FresnelS, ShiNode, SiNode, expint)
from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, UpperGamma, gamma, lowergamma, uppergamma
from sympy_extras.functions.special.hyper import Hyper, MeijerG, hyper
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify.gammasimp import gammasimp
from sympy_extras.simplify.powsimp import powsimp

__all__ = ['Monomial', 'monomial', 'continued', 'constants', 'exponential_integrals_as', 'in_integrand_terms',
           'candidates', 'unchanged_by_continuation', 'tidy']

#: an argument ``exp_polar(I*theta)*c*x**k`` as ``(theta, c, k)``: ``theta``
#: real, ``c`` free of ``x`` and of polar numbers, ``k`` real and not zero
Monomial = tuple[Expr, Expr, Expr]

ZERO = Integer(0)
ONE = Integer(1)
HALF = Rational(1, 2)

#: the functions which are entire in their last argument (and single valued in the others)
_ENTIRE: tuple[type[Basic], ...] = (Erf, Erfc, Erfi, FresnelS, FresnelC, SiNode, ShiNode, Exp, Sin, Cos, Sinh,
                                    Cosh)


def _as_expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def _polar_angle(factor: Expr) -> Optional[tuple[Expr, Expr]]:
    """A factor free of ``x`` as ``(theta, c)``, ``exp_polar(I*theta)*c``
    with ``c`` free of polar numbers; ``None`` when it has them deeper."""
    if isinstance(factor, ExpPolar):
        theta = _as_expr(factor.args[0]) * (-I)
        if theta.is_extended_real is not True:
            return None
        return theta, ONE
    if isinstance(factor, PolarLift):
        inner = _as_expr(factor.args[0])
        if inner.has(ExpPolar, PolarLift):
            return None
        return ZERO, inner
    if factor.has(ExpPolar, PolarLift):
        return None
    return ZERO, factor


def monomial(u: Expr, x: Symbol) -> Optional[Monomial]:
    """``u`` as ``exp_polar(I*theta)*c*x**k`` (:data:`Monomial`), or
    ``None``.

    >>> from sympy_extras.core import I, Rational, pi, symbols
    >>> from sympy_extras.functions.elementary.exponential import exp_polar
    >>> from sympy_extras.integrals.meijer_branches import monomial
    >>> x = symbols('x')
    >>> monomial(7*x**6*exp_polar(I*pi)/5, x)
    (pi, 7/5, 6)
    >>> monomial(x + 1, x) is None
    True
    """
    theta: Expr = ZERO
    c: Expr = ONE
    k: Expr = ZERO
    for factor in Mul.make_args(u):
        if not factor.has(x):
            split = _polar_angle(factor)
            if split is None:
                return None
            theta, c = theta + split[0], c * split[1]
        elif factor == x or (isinstance(factor, PolarLift) and factor.args[0] == x):
            k = k + 1
        elif isinstance(factor, Pow) and factor.base == x and not factor.exp.has(x):
            k = k + factor.exp
        else:
            return None
    if k.is_zero is not False or k.is_extended_real is not True:
        return None
    return theta, c, k


def _known_angle(c: Expr) -> Optional[Expr]:
    """The principal argument of ``c`` when it is a number times ``pi``."""
    if c.is_positive:
        return ZERO
    if c.is_negative:
        return pi
    angle = arg(c)
    if angle.free_symbols or not (angle / pi).is_rational:
        return None
    return angle


def _principal_angle(angle: Expr) -> Optional[Expr]:
    """``angle`` (a rational multiple of ``pi``) reduced to ``(-pi, pi]``."""
    t = angle / pi
    if not isinstance(t, Rational):
        return None
    # the k with -1 < t - 2*k <= 1
    k = math.ceil((t.as_fraction() - 1) / 2)
    return (t - 2 * k) * pi


def _trivial(m: Monomial) -> bool:
    """Whether the principal values of the functions at ``u`` are those of
    the Riemann surface for every ``x`` off the negative axis: ``u = c*x``
    with a positive ``c``."""
    theta, c, k = m
    return theta.is_zero is True and k == 1 and c.is_positive is True


def _value(m: Monomial, x: Symbol) -> Expr:
    """The principal argument ``u0``: the polar number unpolarified."""
    theta, c, k = m
    return exp(I * theta) * c * x**k


def _power_on_axis(m: Monomial, s: Expr, x: Symbol) -> Expr:
    """``u**s`` on the Riemann surface, continued from the positive axis:
    ``exp(I*theta*s)*c**s*x**(k*s)``."""
    theta, c, k = m
    return exp(I * theta * s) * c**s * x**(k * s)


def _power_ratio(m: Monomial, s: Expr) -> Expr:
    """``u**s`` on the Riemann surface over the principal ``u0**s``, a
    constant on the positive axis: ``exp(I*theta*s)*c**s/(exp(I*theta)*c)**s``,
    ``exp(I*s*(theta + arg(c) - phi))`` when the arguments are known, ``phi``
    the principal argument of ``exp(I*theta)*c``."""
    theta, c, _ = m
    alpha = _known_angle(c)
    if alpha is not None:
        phi = _principal_angle(theta + alpha)
        if phi is not None:
            return exp(I * s * (theta + alpha - phi))
    return exp(I * theta * s) * c**s / (exp(I * theta) * c)**s


def _log_difference(m: Monomial, mean: bool) -> Expr:
    """``log(u)`` on the Riemann surface minus the principal logarithm of
    ``u0`` (``mean``: the one of ``Ei``, the mean of the two sides on the
    negative axis), a constant on the positive axis."""
    theta, c, _ = m
    alpha = _known_angle(c)
    if alpha is not None:
        if mean and alpha == pi:
            # (a negative c, not polar, is read as Ei reads it: Ei(-x) is
            # the mean of the two sides for x > 0)
            alpha = ZERO
        phi = _principal_angle(theta + alpha)
        if phi is not None:
            if mean and phi == pi:
                phi = ZERO
            return I * (theta + alpha - phi)
    c0 = exp(I * theta) * c
    principal = (log(c0) - log(1 / c0)) / 2 if mean else log(c0)
    return I * theta + _log_of(c, mean) - principal


def _log_of(c: Expr, mean: bool) -> Expr:
    """The logarithm of the constant ``c`` (not polar) as the principal
    function reads it: ``Ei`` (``mean``) takes the mean of the two sides on
    the negative axis."""
    return (log(c) - log(1 / c)) / 2 if mean else log(c)


def _log_on_axis(m: Monomial, x: Symbol, mean: bool) -> Expr:
    """``log(u)`` on the Riemann surface minus the principal logarithm of
    ``u0``, as a function of ``x`` continued from the positive axis."""
    theta, c, k = m
    u0 = _value(m, x)
    principal = (log(u0) - log(1 / u0)) / 2 if mean else log(u0)
    return I * theta + _log_of(c, mean) + k * log(x) - principal


def _power_node(m: Monomial, s: Expr, x: Symbol, is_continued: bool) -> Expr:
    """The factor which makes the principal ``u0**s`` the value of the
    branch of the positive axis."""
    if is_continued:
        return _power_on_axis(m, s, x) * _value(m, x)**(-s)
    return _power_ratio(m, s)


def _log_node(m: Monomial, x: Symbol, is_continued: bool, mean: bool = False) -> Expr:
    """What makes the principal ``log(u0)`` the value of the branch of the
    positive axis, added."""
    return _log_on_axis(m, x, mean) if is_continued else _log_difference(m, mean)


def _integer(e: Expr) -> Optional[int]:
    if isinstance(e, Integer):
        return int(e)
    return None


def _branched(e: Expr, x: Symbol, is_continued: bool) -> Optional[Expr]:
    """The node ``e`` of a function with a branch point at 0 of its
    argument, rewritten; ``None`` when it is not one or its argument is not
    a monomial."""
    if isinstance(e, Pow):
        s = e.exp
        if s.has(x):
            return None
        m = monomial(e.base, x)
        if m is None:
            return None
        if _integer(s) is not None or _trivial(m):
            return _value(m, x)**s
        if is_continued:
            return _power_on_axis(m, s, x)
        return _power_ratio(m, s) * _value(m, x)**s
    if isinstance(e, Log):
        m = monomial(_as_expr(e.args[0]), x)
        if m is None:
            return None
        u0 = _value(m, x)
        if _trivial(m):
            return log(u0)
        if is_continued:
            theta, c, k = m
            return I * theta + log(c) + k * log(x)
        return log(u0) + _log_difference(m, False)
    if not isinstance(e, (LowerGamma, UpperGamma, Expint, EiNode, CiNode, ChiNode, BesselJ, BesselI, BesselY,
                          BesselK)):
        return None
    arguments = [_as_expr(a) for a in e.args]
    u = arguments[-1]
    parameters = arguments[:-1]
    if any(p.has(x) for p in parameters):
        return None
    m = monomial(u, x)
    if m is None:
        return None
    u0 = _value(m, x)
    if isinstance(e, (EiNode, CiNode, ChiNode)):
        rebuilt = Ei(u0) if isinstance(e, EiNode) else Ci(u0) if isinstance(e, CiNode) else Chi(u0)
        if _trivial(m):
            return rebuilt
        return rebuilt + _log_node(m, x, is_continued, isinstance(e, EiNode))
    s = parameters[0]
    n = _integer(s)
    if isinstance(e, LowerGamma):
        if n is not None:
            # entire for a positive integer, infinite for the others
            return lowergamma(s, u0) if n > 0 else None
        if _trivial(m):
            return lowergamma(s, u0)
        return _power_node(m, s, x, is_continued) * lowergamma(s, u0)
    if isinstance(e, UpperGamma):
        if n is not None and n > 0:
            return uppergamma(s, u0)
        if _trivial(m):
            return uppergamma(s, u0)
        if n is not None:
            # uppergamma(-n, u) = (-1)**n/n!*(E_1(u) - ...), E_1(u) = -log(u) + ...
            return uppergamma(s, u0) - Integer(-1)**(-n) / factorial(Integer(-n)) * _log_node(m, x, is_continued)
        return gamma(s) - _power_node(m, s, x, is_continued) * (gamma(s) - uppergamma(s, u0))
    if isinstance(e, Expint):
        if n is not None and n <= 0:
            return expint(s, u0)
        if _trivial(m):
            return expint(s, u0)
        if n is not None:
            return expint(s, u0) - (-u0)**(n - 1) / factorial(Integer(n - 1)) * _log_node(m, x, is_continued)
        return expint(s, u0) + gamma(1 - s) * u0**(s - 1) * (_power_node(m, s - 1, x, is_continued) - 1)
    if isinstance(e, (BesselJ, BesselI)):
        function = besselj if isinstance(e, BesselJ) else besseli
        if n is not None or _trivial(m):
            return function(s, u0)
        if s == HALF or s == -HALF:
            # J(1/2, u) = sqrt(2/pi)*u**(-1/2)*sin(u), I(1/2, u) with sinh, the
            # order -1/2 with cos and cosh ([DLMF]_ 10.16.1, 10.39.1)
            if isinstance(e, BesselJ):
                elementary = sin(u0) if s == HALF else cos(u0)
            else:
                elementary = sinh(u0) if s == HALF else cosh(u0)
            if is_continued:
                return sqrt(2 / pi) * _power_on_axis(m, -HALF, x) * elementary
            return sqrt(2 / pi) * _power_ratio(m, -HALF) * u0**(-HALF) * elementary
        return _power_node(m, s, x, is_continued) * function(s, u0)
    # bessely, besselk
    if _trivial(m):
        return type(e).apply(s, u0)
    if n is not None:
        if isinstance(e, BesselY):
            return type(e).apply(s, u0) + 2 / pi * besselj(s, u0) * _log_node(m, x, is_continued)
        return type(e).apply(s, u0) + Integer(-1)**(n + 1) * besseli(s, u0) * _log_node(m, x, is_continued)
    if s.is_integer is not False:
        return None
    plus = _power_node(m, s, x, is_continued)
    minus = _power_node(m, -s, x, is_continued)
    if isinstance(e, BesselY):
        return (cos(pi * s) * plus * besselj(s, u0) - minus * besselj(-s, u0)) / sin(pi * s)
    return pi / 2 * (minus * besseli(-s, u0) - plus * besseli(s, u0)) / sin(pi * s)


#: the parameters ``an, aother, bm, bother`` of a G-function
Parameters = tuple[list[Expr], list[Expr], list[Expr], list[Expr]]


def _normalized(parameters: Parameters) -> tuple[Parameters, Expr]:
    """The parameters of the same G-function without the pairs which
    cancel (an ``a`` of ``an`` equal to a ``b`` of ``bother``, a ``b`` of
    ``bm`` equal to an ``a`` of ``aother``: their gamma functions cancel in
    the integrand of [DLMF]_ 16.17.1) and with
    ``b_h`` of ``bm`` exchanged with ``b_k`` of ``bother`` when ``b_k -
    b_h`` is a positive integer, a factor ``(-1)**(b_k - b_h)`` (the
    integrand of the Mellin-Barnes integral is the same:
    ``Gamma(b_h - s)/Gamma(1 - b_k + s) = (-1)**(b_k - b_h)*Gamma(b_k -
    s)/Gamma(1 - b_h + s)`` by the reflection formula): the factor, which
    is returned."""
    an, aother, bm, bother = (list(p) for p in parameters)
    for a in list(an):
        if a in bother:
            an.remove(a)
            bother.remove(a)
    for b in list(bm):
        if b in aother:
            bm.remove(b)
            aother.remove(b)
    factor: Expr = ONE
    for _ in range(len(bm) * len(bother) + 1):
        swapped = False
        for i, bh in enumerate(bm):
            for j, bk in enumerate(bother):
                difference = bk - bh
                if isinstance(difference, Integer) and difference > 0:
                    bm[i], bother[j] = bk, bh
                    factor = factor * Integer(-1)**difference
                    swapped = True
                    break
            if swapped:
                break
        if not swapped:
            break
    return (an, aother, bm, bother), factor


def _slater(g: MeijerG, x: Symbol) -> Optional[Expr]:
    """The G-function continued from the positive axis by Slater's theorem
    ([DLMF]_ 16.17.2, after 16.19.1 for ``p > q``), the parameters first
    :func:`_normalized`: ``None`` for ``p = q``, an argument which is not a
    monomial, or two of ``b_1, ..., b_m`` differing by an integer (a
    logarithmic case)."""
    m_ = monomial(g.argument, x)
    if m_ is None:
        return None
    theta, c, k = m_
    given: Parameters = (list(g.an), list(g.aother), list(g.bm), list(g.bother))
    if len(g.ap) > len(g.bq):
        given = ([1 - b for b in g.bm], [1 - b for b in g.bother], [1 - a for a in g.an],
                 [1 - a for a in g.aother])
        theta, c, k = -theta, 1 / c, -k
    elif len(g.ap) == len(g.bq):
        return None
    (an, aother, bm, bother), factor = _normalized(given)
    for i in range(len(bm)):
        for j in range(i + 1, len(bm)):
            if (bm[i] - bm[j]).is_integer is not False:
                return None
    p = len(an) + len(aother)
    sign = Integer(-1)**(p - len(bm) - len(an))
    argument = sign * exp(I * theta) * c * x**k
    total: Expr = ZERO
    for h, bh in enumerate(bm):
        coefficient: Expr = factor
        for j, b in enumerate(bm):
            if j != h:
                coefficient = coefficient * gamma(b - bh)
        for a in an:
            coefficient = coefficient * gamma(1 + bh - a)
        for b in bother:
            coefficient = coefficient / gamma(1 + bh - b)
        for a in aother:
            coefficient = coefficient / gamma(a - bh)
        if coefficient.has(nan, zoo, oo, -oo):
            return None
        upper = [1 + bh - a for a in an + aother]
        lower = [1 + bh - b for j, b in enumerate(bm + bother) if j != h]
        if any(isinstance(b, Integer) and b <= 0 for b in lower):
            return None
        total = total + coefficient * _power_on_axis((theta, c, k), bh, x) * hyper(upper, lower, argument)
    return total


def _expanded_series(series: Expr, x: Symbol) -> Expr:
    """The hypergeometric series of :func:`_slater` expanded by
    ``hyperexpand`` (whose formulas hold for a positive ``x``) and
    continued again; the series themselves when a G-function is left."""
    from sympy_extras.simplify.hyperexpand import hyperexpand
    expanded = hyperexpand(series)
    if expanded.has(MeijerG) or expanded.has(nan, zoo):
        return series
    return _rewritten(expanded, x, True)


def _rewritten(e: Expr, x: Symbol, is_continued: bool) -> Expr:
    """``e`` with its branched functions of monomial arguments rewritten
    (:func:`continued` or :func:`constants`)."""
    if not e.has(x):
        return unpolarify(e)
    if isinstance(e, Piecewise):
        return piecewise(*[(_rewritten(pair.expr, x, is_continued), pair.cond) for pair in e.args])
    if isinstance(e, Add):
        return add(*[_rewritten(_as_expr(a), x, is_continued) for a in e.args])
    if isinstance(e, Mul):
        return mul(*[_rewritten(_as_expr(a), x, is_continued) for a in e.args])
    node = _branched(e, x, is_continued)
    if node is not None:
        return node
    if isinstance(e, Pow):
        return _rewritten(e.base, x, is_continued)**_rewritten(e.exp, x, is_continued)
    if isinstance(e, Hyper):
        if len(e.ap) <= len(e.bq):
            return hyper(list(e.ap), list(e.bq), _rewritten(e.argument, x, is_continued))
        return e
    if isinstance(e, MeijerG):
        if is_continued:
            series = _slater(e, x)
            if series is not None:
                return _expanded_series(series, x)
        return e
    if isinstance(e, _ENTIRE) or (isinstance(e, DefinedFunction) and e.unbranched):
        rebuilt = e._evaluated(tuple(_rewritten(a, x, is_continued) if isinstance(a, Expr) else a
                                     for a in e.args))
        return _as_expr(rebuilt)
    return e


def continued(F: Expr, x: Symbol) -> Expr:
    """``F``, a formula right for a positive ``x``, as the analytic
    continuation of its values there to the plane cut along the negative
    axis, with the principal powers and logarithm of ``x`` (see the module
    documentation).

    >>> from sympy_extras.core import Rational, symbols
    >>> from sympy_extras.functions import lowergamma, log
    >>> from sympy_extras.integrals.meijer_branches import continued
    >>> x = symbols('x')
    >>> continued(lowergamma(Rational(2, 3), x**6), x)
    x**4*lowergamma(2/3, x**6)/(x**6)**(2/3)
    >>> continued(log(x**2)/2, x)
    log(x)
    """
    return _rewritten(F, x, True)


def constants(F: Expr, x: Symbol) -> Expr:
    """``F``, a formula right for a positive ``x``, with the principal
    branches of its functions and, as constants, what makes them the
    values of the positive axis (see the module documentation).

    >>> from sympy_extras.core import I, pi, symbols
    >>> from sympy_extras.functions import Ei, exp
    >>> from sympy_extras.functions.elementary.exponential import exp_polar
    >>> from sympy_extras.integrals.meijer_branches import constants, tidy
    >>> x = symbols('x')
    >>> constants(x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x), x)
    x*(Ei(-x) + I*pi) - I*pi*x + exp(-x)
    >>> tidy(_, x)
    x*Ei(-x) + exp(-x)
    """
    return _rewritten(F, x, False)


def exponential_integrals_as(F: Expr, cls: type[Basic]) -> Expr:
    """``F`` with ``E_1`` written by ``Ei`` (``cls`` :class:`EiNode`):
    ``expint(1, u) = I*pi - Ei(u*exp_polar(I*pi))`` ([DLMF]_ 6.2.2, 6.2.5 on
    the Riemann surface), ``uppergamma(0, u) = expint(1, u)``; or ``Ei`` by
    ``E_1`` (``cls`` :class:`Expint`), ``Ei(u) = I*pi -
    expint(1, u*exp_polar(-I*pi))``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import Ei, expint
    >>> from sympy_extras.functions.special.error_functions import EiNode, Expint
    >>> from sympy_extras.integrals.meijer_branches import exponential_integrals_as
    >>> x = symbols('x')
    >>> exponential_integrals_as(expint(1, x/2), EiNode)
    -Ei(x*exp_polar(I*pi)/2) + I*pi
    >>> exponential_integrals_as(Ei(x), Expint)
    -expint(1, x*exp_polar(I*pi)) - I*pi

    (``expint(1, x*exp_polar(-I*pi))`` is ``expint(1, x*exp_polar(I*pi)) +
    2*I*pi``, [DLMF]_ 6.11.1.)
    """
    rule: dict[Basic, Basic] = {}
    if cls is EiNode:
        for node in F.atoms(Expint, UpperGamma):
            if not isinstance(node, (Expint, UpperGamma)):
                continue
            order, u = _as_expr(node.args[0]), _as_expr(node.args[1])
            if (isinstance(node, Expint) and order == 1) or (isinstance(node, UpperGamma) and order == 0):
                rule[node] = I * pi - Ei(u * exp_polar(I * pi))
    elif cls is Expint:
        for node in F.atoms(EiNode):
            if isinstance(node, EiNode):
                rule[node] = I * pi - expint(1, _as_expr(node.args[0]) * exp_polar(-I * pi))
    if not rule:
        return F
    return _as_expr(F.xreplace(rule))


def _logarithmic_forms(F: Expr) -> Expr:
    """``acosh(u)`` written ``log(u + sqrt(u**2 - 1))``: the same for ``u >=
    1``, and its derivative ``1/sqrt(u**2 - 1)`` wherever the radical is
    analytic."""
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Acosh):
        if isinstance(node, Acosh):
            u = _as_expr(node.args[0])
            rule[node] = log(u + sqrt(u**2 - 1))
    if not rule:
        return F
    return _as_expr(F.xreplace(rule))


def unchanged_by_continuation(f: Expr, x: Symbol) -> bool:
    """Whether :func:`continued` leaves the integrand ``f`` as it is: ``f``
    is then the continuation of its values on the positive axis, and so is
    its antiderivative.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import Ei, erf
    >>> from sympy_extras.integrals.meijer_branches import unchanged_by_continuation
    >>> x = symbols('x')
    >>> unchanged_by_continuation(erf(x**3), x), unchanged_by_continuation(Ei(-x), x)
    (True, False)
    """
    return continued(f, x) == unpolarify(f)


#: a power ``(x**K)**s`` of an integrand as ``(K, s)``
Base = tuple[Expr, Expr]


def _branch_bases(f: Expr, x: Symbol) -> tuple[set[Expr], list[Base]]:
    """The exponents ``K`` of the monomial arguments ``c*x**K`` of the
    branched functions and of the powers with an exponent which is not an
    integer in ``f``, and the pairs ``(K, s)`` of the branched factors
    ``(x**K)**s`` among them."""
    exponents: set[Expr] = set()
    powers: list[Base] = []
    for node in f.atoms(Pow, Log, EiNode, CiNode, ChiNode, Expint, LowerGamma, UpperGamma, BesselJ, BesselI):
        if isinstance(node, Pow):
            if node.exp.has(x) or _integer(node.exp) is not None:
                continue
            m = monomial(node.base, x)
            if m is not None:
                exponents.add(m[2])
                powers.append((m[2], node.exp))
            continue
        if not isinstance(node, Expr):
            continue
        arguments = [_as_expr(a) for a in node.args]
        m = monomial(arguments[-1], x)
        if m is None or any(a.has(x) for a in arguments[:-1]):
            continue
        exponents.add(m[2])
        if isinstance(node, (LowerGamma, UpperGamma, BesselJ, BesselI)) and _integer(arguments[0]) is None:
            powers.append((m[2], arguments[0]))
        elif isinstance(node, Expint) and _integer(arguments[0]) is None:
            powers.append((m[2], arguments[0] - 1))
    return exponents, powers


def in_integrand_terms(F: Expr, f: Expr, x: Symbol) -> Expr:
    """``F`` with its logarithms and powers of ``x`` written by the
    monomial ``x**K`` of the branched functions of the integrand, when it
    has one other than ``x``: ``log(c*x**k)`` as ``log(c) + k*log(x**K)/K``
    and ``x**e`` as ``x**(e - K*s)*(x**K)**s`` for a factor ``(x**K)**s`` of
    the integrand with ``e - K*s`` an integer, the same on the positive
    axis (``x*log(x**4)/2`` in the antiderivative of ``Ci(x**2)`` becomes
    ``x*log(x**2)``, the logarithm of the integrand, ``x**(8/3)`` in that
    of ``x*besselj(1/3, x**2)`` becomes ``x**2*(x**2)**(1/3)``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import Ci, log
    >>> from sympy_extras.integrals.meijer_branches import in_integrand_terms
    >>> x = symbols('x')
    >>> in_integrand_terms(x*log(x**4)/2, Ci(x**2), x)
    x*log(x**2)
    """
    exponents, powers = _branch_bases(f, x)
    others = {k for k in exponents if k != 1}
    if len(others) != 1:
        return F
    [K] = others
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Log, Pow):
        if isinstance(node, Log):
            m = monomial(_as_expr(node.args[0]), x)
            if m is None or m[2] == K:
                continue
            theta, c, k = m
            rule[node] = log(exp(I * theta) * c) + k / K * log(x**K)
        elif isinstance(node, Pow) and node.base == x and _integer(node.exp) is None and not node.exp.has(x):
            for base, s in powers:
                shift = node.exp - K * s
                if base == K and isinstance(shift, Integer):
                    rule[node] = x**shift * (x**K)**s
                    break
    if not rule:
        return F
    return _as_expr(F.subs(list(rule.items())))


def _gamma_constants(e: Expr, x: Symbol) -> Expr:
    """``e`` with the terms of the same function of ``x`` collected, and
    their factors free of ``x`` simplified by ``gammasimp`` and
    ``cancel`` when that makes them smaller (``a*gamma(a + 1)/gamma(a + 2)
    + gamma(a + 1)/gamma(a + 2)`` is 1)."""
    groups: dict[Expr, Expr] = {}
    order: list[Expr] = []
    for term in Add.make_args(e):
        constant, rest = term.as_independent(x, as_Add=False)
        if rest in groups:
            groups[rest] = groups[rest] + constant
        else:
            groups[rest] = constant
            order.append(rest)
    terms: list[Expr] = []
    for rest in order:
        constant = groups[rest]
        if constant.has(Gamma) or isinstance(constant, Add):
            simpler = factor_terms(cancel(gammasimp(constant) if constant.has(Gamma) else constant))
            if _size(simpler) < _size(constant):
                constant = simpler
        if isinstance(constant, Add):
            # (a sum of constants stays a sum of terms: EulerGamma*x - 2*x)
            terms.extend(c * rest for c in Add.make_args(constant))
        else:
            terms.append(constant * rest)
    return add(*terms)


def tidy(e: Expr, x: Symbol) -> Expr:
    """``e`` with its products multiplied out and its powers collected
    when that makes it smaller (``x*(Ei(-x) + I*pi) - I*pi*x``), and the
    constant factors of its terms collected and simplified.

    >>> from sympy_extras.core import I, pi, symbols
    >>> from sympy_extras.functions import Ei, exp, gamma, lowergamma
    >>> from sympy_extras.integrals.meijer_branches import tidy
    >>> x, a = symbols('x a')
    >>> tidy(x*(Ei(-x) + I*pi) - I*pi*x + exp(-x), x)
    x*Ei(-x) + exp(-x)
    >>> tidy(a*gamma(a + 1)*lowergamma(a + 1, x)/gamma(a + 2) + gamma(a + 1)*lowergamma(a + 1, x)/gamma(a + 2), x)
    lowergamma(a + 1, x)
    """
    if isinstance(e, Piecewise):
        return piecewise(*[(tidy(pair.expr, x), pair.cond) for pair in e.args])
    best = e
    expanded = expand_mul(e)
    # (the terms over a common denominator with x, as the expansions give
    # them, reduced each: x**(a + 2)*erf(x)/(2*a*x + 2*x))
    for form in (expanded, powsimp(expanded), add(*[powsimp(factor_terms(t)) for t in Add.make_args(expanded)])):
        if _size(form) < _size(best):
            best = form
    collected = _gamma_constants(best, x)
    return collected if _size(collected) <= _size(best) else best


def candidates(F: Expr, f: Expr, x: Symbol) -> list[Expr]:
    """The rewritings of the antiderivative ``F`` of ``f``, right for a
    positive ``x``, to be checked off the positive axis, without
    repetitions: for a ``Piecewise``, its pieces without G-functions alone
    (and with ``acosh`` written by its logarithm), the smallest first; ``F``
    itself (after :func:`continued` when the integrand is unchanged by
    :func:`continued` and ``x`` is not known real); :func:`constants` (also
    after :func:`exponential_integrals_as` when the integrand has ``Ei`` or
    ``E_1`` and ``F`` not); :func:`in_integrand_terms`; :func:`continued`;
    the other pieces of a ``Piecewise``.

    >>> from sympy_extras.core import I, pi, symbols
    >>> from sympy_extras.functions import Ei, exp
    >>> from sympy_extras.functions.elementary.exponential import exp_polar
    >>> from sympy_extras.integrals.meijer_branches import candidates
    >>> x = symbols('x')
    >>> for F in candidates(x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x), Ei(-x), x):
    ...     print(F)
    x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x)
    x*Ei(-x) + exp(-x)
    x*log(-1/x)/2 - x*log(-x)/2 + x*log(x) + x*Ei(-x) + exp(-x)
    """
    found: list[Expr] = []

    def push(e: Expr) -> None:
        tidied = tidy(e, x)
        if all(tidied != other and str(tidied) != str(other) for other in found):
            found.append(tidied)
    pieces: list[Expr] = []
    if isinstance(F, Piecewise):
        pieces = sorted((pair.expr for pair in F.args), key=lambda e: (_size(e), default_sort_key(e)))
    # (a piece without G-functions first: x*Ei(x) - exp(x) is right
    # everywhere, the Piecewise of Ei(x) costs minutes of numerical checks)
    for piece in pieces:
        if not piece.has(MeijerG):
            push(_logarithmic_forms(piece))
            push(piece)
    prefer_continued = x.is_extended_real is not True and unchanged_by_continuation(f, x)
    if prefer_continued:
        push(continued(F, x))
    push(F)
    fixed = constants(F, x)
    push(fixed)
    for cls in (EiNode, Expint):
        if f.has(cls) and not F.has(cls):
            push(constants(exponential_integrals_as(F, cls), x))
    push(in_integrand_terms(fixed, f, x))
    if not prefer_continued:
        push(continued(F, x))
    for piece in pieces:
        push(_logarithmic_forms(piece))
        push(piece)
    return found


def _size(e: Basic) -> int:
    return 1 + sum(_size(a) for a in e.args)

