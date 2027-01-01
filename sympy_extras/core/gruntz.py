"""Limits by Gruntz's algorithm: ``gruntz``, ``limitinf``, ``mrv``.

The limit of ``e`` at infinity is found from its most rapidly varying
subexpressions (the ``mrv`` set, exponentials compared by the limits of
the quotients of their logarithms): they are rewritten as powers of a
single one ``w`` going to zero, and the leading term ``c0*w**e0`` of the
series in ``w`` decides (``e0 > 0``: the limit is 0, ``e0 < 0``: infinite
with the sign of ``c0``, ``e0 = 0``: the limit of ``c0``, recursively).
The functions are first rewritten in their tractable form (exponentials
and logarithms).

References
==========

.. [1] D. Gruntz, *On Computing Limits in a Symbolic Manipulation
       System*, PhD thesis, ETH Zurich, 1996.
.. [2] SymPy Development Team, *SymPy documentation: Gruntz algorithm*,
       https://docs.sympy.org/latest/modules/series/series.html
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/gruntz.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; SubsSet is a class with an ordered mapping rather than
# a dict subclass; sign returns an expression.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from functools import reduce
from typing import Optional

import mpmath

from .add import Add
from .basic import Basic
from .cache import cacheit
from .coreerrors import NoLeadingTerm, PoleError, UnknownSignError
from .expr import Expr, as_expr, factors_of
from .function import AppliedUndef, Application, Derivative
from .intfunc import ilcm
from .mul import Mul, mul
from .numbers import I, Integer, Rational, nan, oo, pi, zoo
from .power import Pow
from .symbol import Dummy, Symbol, Wild

__all__ = ['gruntz', 'limitinf', 'mrv', 'mrv_leadterm', 'sign', 'compare', 'SubsSet']


def _exp(e: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import exp
    return exp(e)


def _log(e: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import log
    return log(e)


def _is_exp(e: Basic) -> bool:
    from sympy_extras.functions.elementary.exponential import Exp
    from .numbers import Exp1
    return isinstance(e, Exp) or (isinstance(e, Pow) and isinstance(e.base, Exp1))


def _exponent(e: Expr) -> Expr:
    """The exponent of ``exp(a)`` (or of ``E**a``)."""
    from sympy_extras.functions.elementary.exponential import Exp
    if isinstance(e, Exp):
        return e.args[0]
    if isinstance(e, Pow):
        return e.exp
    raise TypeError("an exponential is expected, got %s" % (e,))


def _is_number(e: Expr, value: int) -> bool:
    return e.is_Number and e == value


# PORTED FROM SYMPY: sympy/series/gruntz.py:compare
def compare(a: Expr, b: Expr, x: Symbol) -> str:
    """``'<'``, ``'='`` or ``'>'``: the growth of ``a`` against ``b`` (by
    the limit of ``log(a)/log(b)``)."""
    la = _exponent(a) if _is_exp(a) else _log(a)
    lb = _exponent(b) if _is_exp(b) else _log(b)
    c = limitinf(la / lb, x)
    if _is_number(c, 0):
        return "<"
    if c.is_infinite is True:
        return ">"
    return "="


# PORTED FROM SYMPY: sympy/series/gruntz.py:SubsSet
class SubsSet:
    """The mrv set: the most rapidly varying subexpressions, each with the
    dummy replacing it (in insertion order), and the rewrites of the
    dummies of exponentials (``rewrites``)."""

    __slots__ = ('_items', 'rewrites')

    def __init__(self) -> None:
        self._items: dict[Expr, Dummy] = {}
        self.rewrites: dict[Dummy, Expr] = {}

    def __repr__(self) -> str:
        return repr(self._items) + ', ' + repr(self.rewrites)

    def get(self, key: Expr) -> Dummy:
        """The dummy of ``key``, created when missing (SymPy's
        ``__getitem__``)."""
        if key not in self._items:
            self._items[key] = Dummy()
        return self._items[key]

    def set(self, key: Expr, var: Dummy) -> None:
        self._items[key] = var

    def items(self) -> list[tuple[Expr, Dummy]]:
        return list(self._items.items())

    def keys(self) -> list[Expr]:
        return list(self._items)

    def __contains__(self, key: Expr) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def is_empty(self) -> bool:
        return not self._items

    def do_subs(self, e: Expr) -> Expr:
        """``e`` with the dummies replaced by their expressions."""
        for expr, var in self._items.items():
            rule: dict[Basic, Basic] = {var: expr}
            e = e.xreplace(rule)
        return e

    def meets(self, s2: SubsSet) -> bool:
        """Whether the two sets have a common expression."""
        return bool(set(self._items).intersection(s2._items))

    def union(self, s2: SubsSet, exps: Optional[Expr] = None) -> tuple[SubsSet, Optional[Expr]]:
        """The union, with the dummies of ``s2`` for the common expressions
        replaced in ``exps`` and in the rewrites."""
        res = self.copy()
        tr: dict[Basic, Basic] = {}
        for expr, var in s2._items.items():
            if expr in self._items:
                if exps is not None:
                    rule: dict[Basic, Basic] = {var: res.get(expr)}
                    exps = exps.xreplace(rule)
                tr[var] = res.get(expr)
            else:
                res._items[expr] = var
        for var, rewr in s2.rewrites.items():
            res.rewrites[var] = rewr.xreplace(tr)
        return res, exps

    def copy(self) -> SubsSet:
        r = SubsSet()
        r.rewrites = dict(self.rewrites)
        for expr, var in self._items.items():
            r._items[expr] = var
        return r


def _grows_beyond_its_argument(e: Application, x: Symbol) -> bool:
    """Whether ``e`` is a function without a tractable form which, at a
    first argument going to an infinity, varies faster than any power of
    it: ``mrv`` puts a function in the comparability class of its
    argument, which is wrong for these (not SymPy's: SymPy's limit of
    ``bernoulli(2*k)/factorial(2*k)`` at ``oo`` is 0, sympy/sympy#6909;
    ``bell(k)*exp(-k)`` and ``subfactorial(k)/factorial(k)`` were 0 too,
    not ``oo`` and ``exp(-1)``). The Airy functions at an argument going
    to ``oo`` are rewritten with their helpers first; one left here has a
    complex argument. ``mrv`` raises ``PoleError`` for them, as for a
    function without an asymptotic series."""
    from sympy_extras.functions.combinatorial.factorials import Subfactorial
    from sympy_extras.functions.combinatorial.numbers import (Andre, Bell, Bernoulli, Euler, Genocchi, Lucas, Motzkin,
                                                              Partition, Tribonacci)
    from sympy_extras.functions.special.bessel import AiryAi, AiryAiPrime, AiryBi, AiryBiPrime
    fast = (Andre, Bell, Bernoulli, Euler, Genocchi, Lucas, Motzkin, Partition, Tribonacci, Subfactorial,
            AiryAi, AiryAiPrime, AiryBi, AiryBiPrime)
    if not isinstance(e, fast) or not e.args:
        return False
    first = e.args[0]
    if not isinstance(first, Expr) or not first.has(x):
        return False
    limit_of_first = limitinf(first, x)
    if isinstance(e, (AiryAi, AiryAiPrime, AiryBi, AiryBiPrime)):
        # at -oo they oscillate with a decaying amplitude, as sin and cos, which Gruntz's algorithm leaves alone
        from .numbers import Infinity
        return isinstance(limit_of_first, Infinity)
    return limit_of_first.is_infinite is True


def _off_its_asymptotics(e: Application, x: Symbol) -> bool:
    """Whether ``e`` is a function which, at an argument going to an
    infinity there, is not of the comparability class of the argument
    (``mrv`` puts a function without a tractable form in it): not SymPy's,
    which gave wrong limits for them (``x*exp(-x/sqrt(2))*ber(0, x)``,
    ``exp(-x)*sqrt(x)*struvel(0, x)``: 0).

    * The functions which grow or decay exponentially at a real infinite
      argument (Kelvin, modified Struve, Whittaker, parabolic cylinder,
      Mittag-Leffler, Wright, Marcum, multivariate gamma, Stieltjes
      constants, Riemann xi, double factorial; the modified Bessel
      functions, the hyperbolic integrals and the generalised exponential
      integrals which have no tractable form there), whatever argument
      goes to an infinity.
    * The functions whose expansions at infinity hold along the real axis
      only (the Bessel, Hankel, spherical Bessel, Anger, Weber, Struve
      functions, the sine, cosine and Fresnel integrals, the Airy
      functions): at an argument going to a non-real infinity
      (``besselj(0, (1 + I)*x)`` grows as ``exp(x)``), or at an order
      going to an infinity (``besselj(x, 1)`` decays as ``1/gamma(x)``).

    ``mrv`` raises ``PoleError`` for them, and the limit stays unevaluated
    (docs/conventions.md, "Limits of functions of unknown growth")."""
    from sympy_extras.functions.combinatorial.factorials import Factorial2
    from sympy_extras.functions.special.bessel import (AiryAi, AiryAiPrime, AiryBi, AiryBiPrime, BesselI, BesselJ,
                                                       BesselK, BesselY, Hankel1, Hankel2, MarcumQ, SphericalHankel1,
                                                       SphericalHankel2, SphericalJ, SphericalY)
    from sympy_extras.functions.special.error_functions import (ChiNode, CiNode, Expint, FresnelC, FresnelS, ShiNode,
                                                                SiNode)
    from sympy_extras.functions.special.foxh import MittagLeffler, WrightPhi
    from sympy_extras.functions.special.gamma_functions import MultiGamma
    from sympy_extras.functions.special.kelvin import KelvinBei, KelvinBer, KelvinKei, KelvinKer
    from sympy_extras.functions.special.parabolic_cylinder import ParabolicCylinderD, ParabolicCylinderV
    from sympy_extras.functions.special.struve import AngerJ, StruveH, StruveL, WeberE
    from sympy_extras.functions.special.whittaker import WhittakerM, WhittakerW
    from sympy_extras.functions.special.zeta_functions import RiemannXi, Stieltjes
    from .numbers import Infinity, NegativeInfinity
    exponential = (KelvinBer, KelvinBei, KelvinKer, KelvinKei, StruveL, WhittakerM, WhittakerW, ParabolicCylinderD,
                   ParabolicCylinderV, MittagLeffler, WrightPhi, MarcumQ, MultiGamma, Stieltjes, RiemannXi, ShiNode,
                   ChiNode, Expint, Factorial2, BesselI, BesselK)
    real_axis = (BesselJ, BesselY, Hankel1, Hankel2, SphericalJ, SphericalY, SphericalHankel1,
                 SphericalHankel2, AngerJ, WeberE, StruveH, SiNode, CiNode, FresnelS, FresnelC, AiryAi, AiryAiPrime,
                 AiryBi, AiryBiPrime)
    if not isinstance(e, exponential + real_axis):
        return False
    last = len(e.args) - 1
    for index, argument in enumerate(e.args):
        found = _limit_of_argument(argument, x)
        if found is None or found.is_infinite is not True:
            continue
        if isinstance(e, exponential) or index != last or not isinstance(found, (Infinity, NegativeInfinity)):
            return True
    return False


def _limit_of_argument(argument: Basic, x: Symbol) -> Optional[Expr]:
    """The limit of an argument with ``x`` at ``oo``; ``None`` for an
    argument without ``x`` or whose limit is not found."""
    if not isinstance(argument, Expr) or not argument.has(x):
        return None
    try:
        return limitinf(argument, x)
    except (NotImplementedError, PoleError, ValueError):
        return None


#: the kinds of the limit of an argument (``_limit_kind``)
_FINITE = 'finite'
_PLUS = '+oo'
_MINUS = '-oo'
_COMPLEX = 'complex'
_BOUNDED = 'bounded'
_UNKNOWN = 'unknown'

#: the growth of a function at its arguments (``_growth``): a power of an
#: argument going to an infinity, or bounded by one without being a power
#: (with zeros, or no limit), or neither known
_POWER = 'power'
_OSCILLATING = 'oscillating'
_REFUSED = 'refused'

#: the ranges which make a block of oscillating functions safe when they do
#: not dominate it (``_oscillation_off_polynomials``)
_AWAY = 'away from 0'
_NONE = 'none'


def _limit_kind(found: Optional[Expr]) -> tuple[str, Optional[Expr]]:
    """The kind of the limit ``found`` of an argument (``None``: not
    found), and for a non-real infinity its direction (``I`` for
    ``I*oo``; ``None`` for ``zoo``)."""
    from .accumbounds import AccumBounds
    from .numbers import Infinity, NegativeInfinity
    if found is None:
        return _UNKNOWN, None
    if isinstance(found, AccumBounds):
        bounded = found.min.is_finite is True and found.max.is_finite is True
        return (_BOUNDED if bounded else _UNKNOWN), None
    if isinstance(found, Infinity):
        return _PLUS, None
    if isinstance(found, NegativeInfinity):
        return _MINUS, None
    if found.is_infinite is True:
        direction: Optional[Expr] = None
        if isinstance(found, Mul):
            rest = [f for f in found.args if not isinstance(f, (Infinity, NegativeInfinity))]
            if len(rest) == len(found.args) - 1:
                sign_of_infinity = -1 if any(isinstance(f, NegativeInfinity) for f in found.args) else 1
                direction = mul(Integer(sign_of_infinity), *rest)
        return _COMPLEX, direction
    if found.is_finite is True:
        return _FINITE, None
    return _UNKNOWN, None


def _varies_as_a_power(e: Application, index: int, kind: str, direction: Optional[Expr], x: Symbol) -> bool:
    """Whether the function ``e`` varies as a power of (or of the
    logarithm of) its argument number ``index``, which goes to an infinity
    of the given kind, the other arguments fixed: an asymptotic expansion
    in powers and logarithms of it holds there (Gruntz's thesis, chapter
    5, the functions "tractable" at that point; DLMF for each expansion).
    ``mrv`` puts such a function in the comparability class of its
    argument."""
    from sympy_extras.functions.elementary.complexes import Abs, Arg, Atan2, Conjugate, Im, Re, Sign
    from sympy_extras.functions.elementary.exponential import LambertW
    from sympy_extras.functions.special._tractable import TractableHelper
    from sympy_extras.functions.special.bessel import BesselIs, BesselKs, _AiryScaled
    from sympy_extras.functions.special.delta_functions import DiracDelta, Heaviside
    from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
    from sympy_extras.functions.special.error_functions import Eis, Erfs
    from sympy_extras.functions.special.gamma_functions import DiGamma, LogGamma, PolyGamma, TriGamma
    from sympy_extras.functions.special.lommel import LommelS1, LommelS2
    from sympy_extras.functions.special.polynomials import (AssocLaguerre, AssocLegendre, ChebyshevT, ChebyshevU,
                                                            Gegenbauer, Hermite, HermiteProb, Jacobi, Laguerre,
                                                            Legendre)
    from sympy_extras.functions.special.singularity_functions import SingularityFunctionNode
    from sympy_extras.functions.special.zeta_functions import PolyLog, Zeta
    last = len(e.args) - 1
    others_fixed = all(not a.has(x) for i, a in enumerate(e.args) if i != index)
    if not others_fixed:
        return False
    if isinstance(e, (Abs, Sign, Arg, Conjugate, Re, Im)):
        # |z|, z/|z|, ...: of a power of z along any ray
        return True
    if isinstance(e, (TractableHelper, Erfs, Eis, BesselIs, BesselKs, _AiryScaled)):
        # the helpers of the tractable forms, written for this (their own asymptotic series)
        return True
    if isinstance(e, LambertW):
        # W_k(z) = log(z) + 2*pi*I*k - log(log(z) + 2*pi*I*k) + ... as |z| goes to oo on every branch (Corless et
        # al., "On the Lambert W function", 1996, (4.20))
        return index == 0
    if kind == _UNKNOWN or kind == _BOUNDED:
        return False
    if isinstance(e, (LogGamma, DiGamma, TriGamma, PolyGamma)):
        # Stirling's series, |arg z| < pi (DLMF 5.11.1, 5.11.2, 5.15.8)
        if index != last:
            return False
        return kind == _PLUS or (kind == _COMPLEX and direction is not None
                                 and direction.is_extended_negative is not True and direction.is_zero is False)
    if isinstance(e, (EllipticK, EllipticE)) and len(e.args) == 1:
        # K(m) ~ log(16*(-m))/(2*sqrt(-m)), E(m) ~ sqrt(-m) as m goes to -oo (DLMF 19.12.1, 19.12.2 after the
        # imaginary modulus transformation 19.7.5)
        return kind == _MINUS
    if isinstance(e, (LommelS1, LommelS2)):
        # s_(mu, nu)(z) ~ z**(mu - 1) (DLMF 11.9.9)
        return index == last and kind == _PLUS
    if isinstance(e, Zeta) and len(e.args) == 2:
        # zeta(s, a) ~ a**(1 - s)/(s - 1) as a goes to oo (DLMF 25.11.43)
        return index == 1 and kind == _PLUS
    if isinstance(e, PolyLog):
        # Li_s(-z) ~ -log(z)**s/gamma(s + 1) as z goes to oo (DLMF 25.12.12, Wood's inversion formula)
        return index == 1 and kind == _MINUS
    if isinstance(e, (Legendre, ChebyshevT, ChebyshevU, Gegenbauer, Jacobi, Hermite, HermiteProb, AssocLegendre,
                      Laguerre, AssocLaguerre)):
        # a polynomial in its last argument for an integer degree; for another degree c*(2*z)**n + ... as z goes
        # to +oo (DLMF 14.8.12, 18.5.7, 12.9.1), but the Laguerre functions grow as exp(z) (DLMF 13.7.2)
        if index != last:
            return False
        integral = e.args[0].is_integer is True and e.args[0].is_nonnegative is True
        if kind == _MINUS:
            return integral
        if kind != _PLUS:
            return False
        return integral or not isinstance(e, (Laguerre, AssocLaguerre))
    if isinstance(e, (Heaviside, DiracDelta, SingularityFunctionNode, Atan2)):
        # constant (or a power) for an argument large enough
        return kind in (_PLUS, _MINUS)
    return False


def _oscillates_within_powers(e: Application, index: int, kind: str, x: Symbol) -> bool:
    """Whether the function ``e`` stays within powers of its argument number
    ``index`` without varying as one: it has zeros or no limit there, as
    ``sin(x)``, ``frac(x)``, ``besselj(0, x)``, ``totient(x)`` or
    ``lowergamma(x, -1)`` (and
    ``floor(x)``, a power, of which ``x - floor(x)`` is not). Gruntz's
    algorithm is not made for them (they are in no Hardy field); ``mrv``
    takes them in the class of their argument, which is right where they
    are multiplied and added only: in a polynomial in them with
    coefficients of the Hardy field the leading term of the expansion in
    ``w`` bounds the rest (``limitinf`` refuses them elsewhere,
    ``_oscillation_off_polynomials``)."""
    from sympy_extras.functions.combinatorial.numbers import (DivisorSigma, JacobiSymbol, KroneckerSymbol,
                                                              LegendreSymbol, Mobius, PrimeNu, PrimeOmega, PrimePi,
                                                              ReducedTotient, Totient, UDivisorSigma)
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin, Sinc
    from sympy_extras.functions.special.bessel import (AiryAi, AiryAiPrime, AiryBi, AiryBiPrime, BesselJ, BesselY,
                                                       Hankel1, Hankel2, SphericalHankel1, SphericalHankel2,
                                                       SphericalJ, SphericalY)
    from sympy_extras.functions.special.error_functions import CiNode, FresnelC, FresnelS, SiNode
    from sympy_extras.functions.special.struve import AngerJ, StruveH, WeberE
    from sympy_extras.functions.special.tensor_functions import KroneckerDeltaNode
    from .mod import Mod
    if any(a.has(x) for i, a in enumerate(e.args) if i != index):
        return False
    real = kind in (_PLUS, _MINUS) or (kind in (_BOUNDED, _UNKNOWN) and e.args[index].is_extended_real is True)
    if not real:
        return False
    if isinstance(e, (Sin, Cos, Sinc, Frac, Floor, Ceiling, Mod)):
        return True
    if isinstance(e, (SiNode, CiNode, FresnelS, FresnelC)):
        return kind in (_PLUS, _MINUS)
    if isinstance(e, (BesselJ, BesselY, Hankel1, Hankel2, SphericalJ, SphericalY, SphericalHankel1, SphericalHankel2,
                      StruveH, AngerJ, WeberE)):
        # c*z**(-1/2)*cos(z - phi) + ... along the real axis (DLMF 10.17.3, 10.17.4, 10.17.5, 10.49, 11.6.1, 11.11)
        return index == len(e.args) - 1 and kind in (_PLUS, _MINUS)
    if isinstance(e, (AiryAi, AiryBi, AiryAiPrime, AiryBiPrime)):
        # oscillating with the amplitude z**(-1/4) (or z**(1/4)) at -oo (DLMF 9.7.9 - 9.7.12)
        return kind == _MINUS
    if isinstance(e, (Mobius, LegendreSymbol, JacobiSymbol, KroneckerSymbol, KroneckerDeltaNode, PrimePi, Totient,
                      DivisorSigma, UDivisorSigma, PrimeNu, PrimeOmega, ReducedTotient)):
        # integers between 0 (or -1) and a power of the argument
        return kind == _PLUS
    from sympy_extras.functions.special.gamma_functions import LowerGamma
    if isinstance(e, LowerGamma):
        # lowergamma(a, z) = z**a*exp(-z)*sum(z**k/rf(a, k + 1), (k, 0, oo)) (DLMF 8.7.1), about z**a*exp(-z)/a
        # as a goes to oo: for a fixed z in [-1, 0) its modulus is within powers of a, and z**a turns (the sign
        # (-1)**a at the integers; subfactorial(n)/factorial(n), written with lowergamma(n + 1, -1), has the
        # limit exp(-1))
        z = e.args[1]
        return index == 0 and kind == _PLUS and isinstance(z, Rational) and Fraction(-1) <= Fraction(z.p, z.q) < 0
    return False


def _growth(e: Application, x: Symbol) -> Optional[str]:
    """The growth of the function ``e`` at ``x = oo`` (``_POWER``,
    ``_OSCILLATING`` or ``_REFUSED``) when an argument does not tend to a
    finite limit; ``None`` when they all do.

    Not SymPy's, which puts every function without a tractable form in the
    comparability class of its argument: wrong for one which grows or
    decays faster than any power of it, or oscillates. SymPy's limit of
    ``bernoulli(2*k)/factorial(2*k)`` at ``oo`` is 0 (sympy/sympy#6909),
    of ``bell(k)*exp(-k)`` 0 (``oo``), of ``x*exp(-x/sqrt(2))*ber(0, x)``
    and ``exp(-x)*sqrt(x)*struvel(0, x)`` 0; here ``factorial(x)*exp(-x)``,
    ``catalan(x)*x**(3/2)/4**x``, ``chebyshevt(x, 2)*exp(-x)``,
    ``legendre(x, 2)*exp(-x)``, ``exp_polar(2*x)*exp(-x)`` and
    ``mathieuc(1, 1, x)*exp(-x/4)`` were 0 too (``oo``, ``1/sqrt(pi)``,
    ``oo``, ``oo``, ``oo``, none). Now a function is in the class of an
    argument going to an infinity only where an asymptotic expansion of
    power type is known for it (``_varies_as_a_power``), or as an
    oscillating function bounded by powers (``_oscillates_within_powers``);
    ``mrv`` raises ``PoleError`` for the others, and the limit stays
    unevaluated (docs/conventions.md, "Limits of functions of unknown
    growth"). The functions with a tractable form (gamma, erf, Ei, besseli,
    the Airy functions at ``oo``, the zeta functions of an order going to
    ``oo``, ...) have been rewritten in it before."""
    moving = [a for a in e.args if isinstance(a, Expr) and a.has(x)]
    if len(moving) > 1:
        # (several arguments with x: mrv writes the function in functions of one argument, or refuses,
        # _mrv_of_several_arguments)
        return None
    kinds: list[tuple[int, str, Optional[Expr]]] = []
    for index, argument in enumerate(e.args):
        if not isinstance(argument, Expr) or not argument.has(x):
            continue
        kind, direction = _limit_kind(_limit_of_argument(argument, x))
        if kind == _UNKNOWN and _bounded_by_its_form(argument, x) and _of_a_hardy_field(argument, x):
            # (an argument of a Hardy field has a limit, finite when it is bounded, which the series did not
            # find: atan2(0, x**2 - 1)/2 at x = -1 from the right, in the modulus of sqrt(x**2 - 1); the limit of
            # x/Abs(sqrt(x**2 - 1)) there, -oo, was refused)
            kind = _FINITE
        if kind != _FINITE:
            kinds.append((index, kind, direction))
    if not kinds:
        return None
    if len(kinds) == 1:
        index, kind, direction = kinds[0]
        if kind != _BOUNDED and _varies_as_a_power(e, index, kind, direction, x):
            return _POWER
        if _oscillates_within_powers(e, index, kind, x):
            return _OSCILLATING
    if all(kind == _BOUNDED for _, kind, _ in kinds) and _continuous_on_the_line(e):
        # (arguments which oscillate in a bounded set: an oscillating function inside, which limitinf accepts in
        # them when they are bounded away from 0 or dominated by the rest, _oscillation_off_polynomials; the
        # function, continuous on the real line, is bounded there. Not tan(2 + sin(x)), which has poles)
        return _OSCILLATING
    return _REFUSED


def _bounded_by_its_form(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is bounded by its form: finite constants, sums,
    products and nonnegative integer powers of bounded expressions, and
    ``atan``, ``atan2``, ``tanh``, ``sin``, ``cos``, ``erf``, ``sign`` and
    ``frac`` of real arguments."""
    from sympy_extras.functions.elementary.complexes import Atan2, Sign
    from sympy_extras.functions.elementary.hyperbolic import Tanh
    from sympy_extras.functions.elementary.integers import Frac
    from sympy_extras.functions.elementary.trigonometric import Atan, Cos, Sin
    from sympy_extras.functions.special.error_functions import Erf
    if not e.has(x):
        return e.is_finite is True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(a, Expr) and _bounded_by_its_form(a, x) for a in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Integer) and e.exp.p >= 0 and _bounded_by_its_form(e.base, x)
    if isinstance(e, (Atan, Atan2, Tanh, Sin, Cos, Erf, Sign, Frac)):
        return all(isinstance(a, Expr) and a.is_extended_real is True for a in e.args)
    return False


def _continuous_on_the_line(e: Application) -> bool:
    """Whether ``e`` is a function continuous (or with jumps only, and
    bounded) on bounded sets of the real line, all its arguments real:
    ``sin``, ``cos``, ``atan``, ``tanh``, ``erf``, ``Si``, the Fresnel
    integrals, ``frac``, ``floor``, ``ceiling``, ``Abs``, ``sign``."""
    from sympy_extras.functions.elementary.complexes import Abs, Sign
    from sympy_extras.functions.elementary.hyperbolic import Tanh
    from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
    from sympy_extras.functions.elementary.trigonometric import Atan, Cos, Sin, Sinc
    from sympy_extras.functions.special.error_functions import Erf, FresnelC, FresnelS, SiNode
    if not isinstance(e, (Sin, Cos, Sinc, Atan, Tanh, Erf, SiNode, FresnelS, FresnelC, Frac, Floor, Ceiling, Abs,
                          Sign)):
        return False
    return all(isinstance(a, Expr) and a.is_extended_real is True for a in e.args)


def _oscillation_off_polynomials(e: Expr, x: Symbol) -> Optional[Expr]:
    """A function of ``e`` which oscillates at ``x = oo`` (``_growth``)
    where its zeros or its growth may change the limit, or which has no
    known growth; ``None`` when there is none. ``mrv`` takes an oscillating
    function as a function of the class of its argument, right in a
    polynomial in it only: ``exp(-x)/sin(x)``, ``exp(-x)/besselj(0, x)``,
    ``exp(-x)/(x - floor(x))`` and ``exp(-x)/(Si(x) - pi/2)`` had the limit
    0 (they have none), and ``x**sin(x)`` took minutes.

    An oscillating function is accepted where only sums, products and
    powers with nonnegative integer exponents are above it (a polynomial
    position), and in an argument ``A`` of another function or power
    (``log(A)``, ``A**(1/x)``) when it is bounded and ``A`` is a polynomial
    in such functions whose part free of them, ``A0``, dominates every
    other term: ``t*B/A0`` tends to 0 for each term (``_dominated``).
    Then ``A = A0*(1 + o(1))`` uniformly, and the expansion of the outer
    function in ``A`` is that of a function of the Hardy field:
    ``fibonacci(n)**(1/n)``, with ``fibonacci(n)`` written
    ``(GoldenRatio**n - cos(pi*n)/GoldenRatio**n)/sqrt(5)``, has the limit
    ``GoldenRatio``."""
    from .traversal import preorder_traversal
    from sympy_extras.functions.elementary.exponential import Exp, Log
    candidates = [node for node in preorder_traversal(e)
                  if isinstance(node, Application) and not isinstance(node, (Exp, Log)) and node.has(x)]
    if not candidates:
        return None

    def scan(node: Basic, oscillating: list[Expr], depth: int) -> Optional[Expr]:
        # node at a polynomial position of the current block, inside depth
        # blocks; the oscillating functions met there are collected
        if not node.has(x):
            return None
        if isinstance(node, (Add, Mul)):
            for a in node.args:
                found = scan(a, oscillating, depth)
                if found is not None:
                    return found
            return None
        if isinstance(node, Pow):
            exponent = node.exp
            whole = exponent.is_integer is True and exponent.is_nonnegative is True and not exponent.has(x)
            found = scan(node.base, oscillating, depth) if whole else \
                block(node.base, depth, _AWAY if not exponent.has(x) else _NONE)
            return found if found is not None else block(exponent, depth, _NONE)
        if isinstance(node, Application) and not isinstance(node, (Exp, Log)):
            growth = _growth(node, x)
            if growth == _REFUSED:
                return node
            if growth == _OSCILLATING and isinstance(node, Expr):
                oscillating.append(node)
        for argument in node.args:
            found = block(argument, depth, _BOUNDED if isinstance(node, Exp) else
                          (_AWAY if isinstance(node, Application) else _NONE))
            if found is not None:
                return found
        return None

    def block(a: Basic, depth: int, ranged: str) -> Optional[Expr]:
        # a at a position which is not polynomial, inside depth blocks;
        # ranged: the range which will do when a is not dominated (_AWAY
        # from 0 for the argument of a function or the base of a constant
        # power, _BOUNDED for an exponent of exp, _NONE)
        if not a.has(x):
            return None
        oscillating: list[Expr] = []
        found = scan(a, oscillating, depth + 1)
        if found is not None:
            return found
        if not oscillating or not isinstance(a, Expr):
            return None
        if depth > 0:
            # (in a block in a block: log(1 + sin(x)/x) is dominated by 1 and
            # is sin(x)/x, which vanishes, in a denominator)
            return oscillating[0]
        for node in oscillating:
            if not _bounded_oscillation(node, x):
                return node
        if _dominated(a, oscillating, x):
            return None
        if ranged != _NONE and _away_from_zero(a, oscillating, x, ranged == _AWAY):
            return None
        return oscillating[0]

    top: list[Expr] = []
    return scan(e, top, 0)


def _over_a_sine(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is ``g/sin(h)**k`` (or with ``cos``), ``k`` a positive
    odd integer, ``h`` real and going to an infinity, ``g`` free of
    oscillating functions but positive powers of ``cos(h)`` (of ``sin(h)``),
    and not zero: near every zero of ``sin(h)``,
    where it changes sign, ``e`` goes to ``oo`` on one side and to ``-oo``
    on the other (``g`` has a sign there, being of a Hardy field), and the
    limit is ``AccumBounds(-oo, oo)`` (``exp(-x)/sin(x)``, ``x/sin(x)``,
    ``exp(x)/sin(exp(x))``, all of them ``AccumBounds(-oo, oo)`` in
    SymPy's ``limit``)."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    sines: list[Expr] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(e):
        if isinstance(factor, Pow) and isinstance(factor.base, (Sin, Cos)) and isinstance(factor.exp, Integer) \
                and factor.exp.p < 0 and factor.exp.p % 2 == 1:
            sines.append(factor.base)
        else:
            rest.append(factor)
    if len(sines) != 1:
        return False
    argument = sines[0].args[0]
    if not isinstance(argument, Expr) or argument.is_extended_real is not True \
            or _limit_kind(_limit_of_argument(argument, x))[0] not in (_PLUS, _MINUS):
        return False
    # (a positive power of the other function of the same argument is 1 or
    # -1 at the zeros of the sine: sin(pi*x)*gamma(x + 1)/(cos(pi*x)*gamma(x
    # + 1/2)), the reflection of gamma(1/2 - x)/gamma(-x))
    other = Cos if isinstance(sines[0], Sin) else Sin
    rest = [factor for factor in rest
            if not (isinstance(factor, other) and factor.args[0] == argument)
            and not (isinstance(factor, Pow) and isinstance(factor.base, other) and factor.base.args[0] == argument
                     and isinstance(factor.exp, Integer) and factor.exp.p > 0)]
    g = mul(*rest)
    # (not hyper((1,), (1/2, 3/2), -x), whose waves could cancel the zeros
    # of the sine)
    return _of_a_hardy_field(g, x) and _vanishes(g, x) is False


def _of_a_hardy_field(g: Expr, x: Symbol) -> bool:
    """Whether ``g`` is built of sums, products, powers, exponentials,
    logarithms and functions which vary as powers of their arguments
    (``_growth``) or whose arguments have finite limits: a function of a
    Hardy field, which has a sign for ``x`` large enough when it is not
    zero."""
    from .traversal import preorder_traversal
    from sympy_extras.functions.elementary.exponential import Exp, Log
    for node in preorder_traversal(g):
        if not node.has(x) or isinstance(node, (Add, Mul, Pow, Symbol, Exp, Log)):
            continue
        if not isinstance(node, Application) or _growth(node, x) not in (None, _POWER):
            return False
    return True


def _bounded_oscillation(e: Expr, x: Symbol) -> bool:
    """Whether the oscillating function ``e`` (``_growth``) is bounded
    at ``x = oo``: ``sin``, ``cos``, ``frac``, ``Mod`` with a modulus free
    of ``x``, ``Si``, the Fresnel integrals of a real argument; ``Ci``,
    the Bessel and Hankel functions of an argument going to an infinity
    of the real line (DLMF 6.12, 10.17.3 - 10.17.6), the Airy functions
    at ``-oo`` (DLMF 9.7.9, 9.7.11), the symbols of Legendre, Jacobi and
    Kronecker and ``mobius`` (values in ``{-1, 0, 1}``). Not ``floor``,
    ``besselj`` of a bounded argument which may be a pole, or ``totient``."""
    from sympy_extras.functions.combinatorial.numbers import JacobiSymbol, KroneckerSymbol, LegendreSymbol, Mobius
    from sympy_extras.functions.elementary.integers import Frac
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin, Sinc
    from sympy_extras.functions.special.bessel import (AiryAi, AiryBi, BesselJ, BesselY, Hankel1, Hankel2,
                                                       SphericalHankel1, SphericalHankel2, SphericalJ, SphericalY)
    from sympy_extras.functions.special.error_functions import CiNode, FresnelC, FresnelS, SiNode
    from sympy_extras.functions.special.tensor_functions import KroneckerDeltaNode
    from .mod import Mod
    if not e.args:
        return False
    last = e.args[-1]
    if isinstance(e, (Sin, Cos, Sinc, Frac, SiNode, FresnelS, FresnelC)):
        return e.args[0].is_extended_real is True
    if isinstance(e, Mod):
        return len(e.args) == 2 and not e.args[1].has(x) and e.args[1].is_zero is False \
            and e.args[0].is_extended_real is True and e.args[1].is_extended_real is True
    if isinstance(e, (Mobius, LegendreSymbol, JacobiSymbol, KroneckerSymbol, KroneckerDeltaNode)):
        return True
    kind = _limit_kind(_limit_of_argument(last, x))[0] if isinstance(last, Expr) else _UNKNOWN
    if isinstance(e, (CiNode, BesselJ, BesselY, Hankel1, Hankel2, SphericalJ, SphericalY, SphericalHankel1,
                      SphericalHankel2)):
        return kind in (_PLUS, _MINUS) and all(not a.has(x) for a in e.args[:-1])
    if isinstance(e, (AiryAi, AiryBi)):
        return kind == _MINUS
    return False


def _polynomial_in(a: Expr, oscillating: list[Expr], x: Symbol) \
        -> Optional[tuple[dict[Basic, Basic], Expr, list[tuple[Expr, Expr]]]]:
    """``a`` as a polynomial in the functions ``oscillating``: the dummies
    standing for them, the part free of them, ``a0``, and the other terms
    as pairs (coefficient free of them, monomial in the dummies); ``None``
    when ``a0`` is not of a Hardy field or there are more than 64 terms."""
    from .add import add
    stand_ins: dict[Basic, Basic] = {}
    for node in oscillating:
        if node not in stand_ins:
            stand_ins[node] = Dummy('t')
    replaced = a.xreplace(stand_ins)
    zeros: dict[Basic, Basic] = {t: Integer(0) for t in stand_ins.values()}
    a0 = replaced.xreplace(zeros)
    if not isinstance(replaced, Expr) or not isinstance(a0, Expr) or a0.has(*stand_ins.values()) \
            or not _of_a_hardy_field(a0, x):
        return None
    terms = Add.make_args(add(replaced, -a0).expand())
    if len(terms) > 64:
        return None
    pairs: list[tuple[Expr, Expr]] = []
    for term in terms:
        coefficient, monomial = term.as_independent(*stand_ins.values())
        if coefficient.has(*stand_ins.values()):
            return None
        pairs.append((coefficient, monomial))
    return stand_ins, a0, pairs


def _away_from_zero(a: Expr, oscillating: list[Expr], x: Symbol, away: bool) -> bool:
    """Whether ``a``, a polynomial in the functions ``oscillating``, all of
    them ``sin``, ``cos`` or ``frac`` (of known ranges), is bounded and
    (``away``) bounded away from 0 at ``x = oo``: its part free of them and
    their coefficients have finite limits, and the polynomial of those
    limits on the ranges, in interval arithmetic, does not contain 0
    (``2 + sin(x)``; ``exp(-x)/(2 + sin(x))`` has the limit 0; ``exp(sin(x))``
    is bounded and positive)."""
    from .accumbounds import AccumBounds
    from .add import add
    from sympy_extras.functions.elementary.integers import Frac
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    split = _polynomial_in(a, oscillating, x)
    if split is None:
        return False
    stand_ins, a0, pairs = split
    ranges: dict[Basic, Basic] = {}
    for node, t in stand_ins.items():
        if isinstance(node, (Sin, Cos)):
            ranges[t] = AccumBounds(Integer(-1), Integer(1))
        elif isinstance(node, Frac):
            ranges[t] = AccumBounds(Integer(0), Integer(1))
        else:
            return False
    try:
        total = limitinf(a0, x)
        if total.is_finite is not True:
            return False
        for coefficient, monomial in pairs:
            c = limitinf(coefficient, x)
            if c.is_finite is not True:
                return False
            total = add(total, c * monomial.xreplace(ranges))
    except (NotImplementedError, PoleError, ValueError):
        return False
    if total.has(*stand_ins.values()):
        return False
    if isinstance(total, AccumBounds):
        if not away:
            return total.min.is_finite is True and total.max.is_finite is True
        return total.min.is_extended_positive is True or total.max.is_extended_negative is True
    return total.is_finite is True and (not away or total.is_zero is False)


def _dominated(a: Expr, oscillating: list[Expr], x: Symbol) -> bool:
    """Whether ``a``, a polynomial in the bounded functions
    ``oscillating``, is ``a0*(1 + o(1))`` at ``x = oo``, ``a0`` its part
    free of them: every term ``B*t1**k1*...`` of the rest has
    ``limitinf(B/a0) = 0`` (the functions are bounded, so the terms are
    uniformly ``o(a0)``). ``False`` when ``a0`` is 0, a limit is not 0 or
    is not found, or the rest has more than 64 terms."""
    split = _polynomial_in(a, oscillating, x)
    if split is None:
        return False
    _, a0, pairs = split
    if _vanishes(a0, x) is not False:
        return False
    for coefficient, _ in pairs:
        try:
            found = limitinf((coefficient / a0).cancel(), x)
        except (NotImplementedError, PoleError, ValueError):
            return False
        if found != 0:
            return False
    return True


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv
def mrv(e: Expr, x: Symbol) -> tuple[SubsSet, Expr]:
    """The mrv set of ``e`` and ``e`` with its elements replaced by their
    dummies."""
    from sympy_extras.functions.elementary.exponential import Log, exp
    from sympy_extras.simplify.powsimp import powsimp
    e = powsimp(e, deep=True, combine='exp')
    if not e.has(x):
        return SubsSet(), e
    if e == x:
        s = SubsSet()
        return s, s.get(x)
    if isinstance(e, (Mul, Add)):
        i, d = e.as_independent(x)  # the terms free of x thrown away
        if type(d) is not type(e):
            s, expr = mrv(d, x)
            return s, _rebuild_assoc(e, [i, expr])
        a, b = d.as_two_terms()
        s1, e1 = mrv(a, x)
        s2, e2 = mrv(b, x)
        return mrv_max1(s1, s2, _rebuild_assoc(e, [i, e1, e2]), x)
    if isinstance(e, Pow) and not _is_exp(e):
        ep: Expr = Integer(1)
        b1: Expr = e
        while isinstance(e, Pow):
            b1 = e.base
            ep = ep * e.exp
            e = b1
        if _is_number(b1, 1):
            return SubsSet(), b1
        if ep.has(x):
            return mrv(exp(ep * _log(b1)), x)
        s, expr = mrv(b1, x)
        return s, expr**ep
    if isinstance(e, Log):
        s, expr = mrv(e.args[0], x)
        return s, _log(expr)
    if _is_exp(e):
        exponent = _exponent(e)
        if isinstance(exponent, Log):
            return mrv(exponent.args[0], x)
        li = limitinf(exponent, x)
        if any(f.is_infinite is True for f in factors_of(li)):
            s1 = SubsSet()
            e1v = s1.get(e)
            s2, e2 = mrv(exponent, x)
            su = s1.union(s2)[0]
            su.rewrites[e1v] = exp(e2)
            return mrv_max3(s1, e1v, s2, exp(e2), su, e1v, x)
        s, expr = mrv(exponent, x)
        return s, exp(expr)
    if isinstance(e, AppliedUndef):
        raise ValueError("MRV set computation for UndefinedFunction is not allowed")
    if isinstance(e, Application):
        from sympy_extras.functions.special._tractable import unbounded_order
        if _grows_beyond_its_argument(e, x) or unbounded_order(e, x) or _off_its_asymptotics(e, x):
            # (limitinf refuses every function which is not known to vary as a
            # power of its argument, _oscillation_off_polynomials, before
            # mrv; aseries, which calls mrv directly, these only)
            raise PoleError("%s varies faster than its argument" % (e,))
        found = [mrv(a, x) for a in e.args]
        nonempty = [s for (s, _) in found if not s.is_empty()]
        if len(nonempty) > 1:
            return _mrv_of_several_arguments(e, x)
        if len(nonempty) != 1:
            raise NotImplementedError("MRV set computation for functions in several variables not implemented.")
        s, ss = nonempty[0], SubsSet()
        args = [ss.do_subs(r) for _, r in found]
        return s, e._rebuilt(args)
    if e.is_Function:
        # a function of SymPy which is not an Application of the core (hyper,
        # meijerg, Piecewise): its arguments which are not expressions
        # (the parameter tuples) are free of x and kept
        found_args: list[tuple[SubsSet, Basic]] = []
        for argument in e.args:
            if isinstance(argument, Expr):
                if argument.has(x) and _is_hypergeometric(e) and limitinf(argument, x).is_finite is not True:
                    # not SymPy's: a hypergeometric function of an unbounded argument is no function of the
                    # comparability class of its argument (hyper((1,), (2,), x) grows as exp(x)/x: SymPy's
                    # limit of x*exp(-x)*hyper((1,), (2,), x) at oo is 0, and the product is 1 - exp(-x))
                    raise NotImplementedError("Don't know how to calculate the mrv of '%s'" % (e,))
                found_args.append(mrv(argument, x))
            elif argument.has(x):
                raise NotImplementedError("Don't know how to calculate the mrv of '%s'" % (e,))
            else:
                found_args.append((SubsSet(), argument))
        nonempty = [s for (s, _) in found_args if not s.is_empty()]
        if len(nonempty) != 1:
            raise NotImplementedError("MRV set computation for functions in several variables not implemented.")
        s, ss = nonempty[0], SubsSet()
        return s, as_expr(e._evaluated(tuple(ss.do_subs(r) if isinstance(r, Expr) else r for _, r in found_args)))
    if isinstance(e, Derivative):
        raise NotImplementedError("MRV set computation for derivatives not implemented yet.")
    raise NotImplementedError("Don't know how to calculate the mrv of '%s'" % (e,))


def _mrv_of_several_arguments(e: Application, x: Symbol) -> tuple[SubsSet, Expr]:
    """The mrv set of a function with several arguments which depend on
    ``x``, through its form in functions of one argument
    (sympy/sympy#30641: ``exp(x)*erf2(exp(-x), 2*exp(-x))`` is
    ``exp(x)*(erf(2*exp(-x)) - erf(exp(-x)))``). Not the maximum of the
    sets of the arguments in general: the series of a function in several
    moving arguments is not always right (that of ``lowergamma(x, x)`` gave
    the limit 0 to ``lowergamma(x, x)/gamma(x)``, which is 1/2)."""
    from sympy_extras.functions.special.beta_functions import Beta
    from sympy_extras.functions.special.error_functions import Erf2, erf
    from sympy_extras.functions.special.gamma_functions import gamma
    from .rewriting import rewrite_tractable
    a, b = (as_expr(t) for t in e.args[:2]) if len(e.args) == 2 else (Integer(0), Integer(0))
    form: Optional[Expr] = None
    if isinstance(e, Erf2):
        form = erf(b) - erf(a)
    elif isinstance(e, Beta) and len(e.args) == 2:
        form = gamma(a)*gamma(b)/gamma(a + b)
    if form is None:
        raise NotImplementedError("MRV set computation for functions in several variables not implemented.")
    # (the form in its tractable functions, as limitinf writes the expression: gamma(x)**2/gamma(2*x), whose
    # gamma functions were of the class of x, made the limit of beta(x, x)*4**x*sqrt(x) at oo oo, not 2*sqrt(pi))
    return mrv(as_expr(rewrite_tractable(form, x)), x)


def _logarithms_of_w_apart(f: Expr, w: Dummy, logw: Expr) -> Expr:
    """``f`` with each ``log(w**k*r)``, ``k`` a number, written ``k*logw +
    log(r)``: ``w**k`` is positive, so that the rule of the logarithm of a
    product holds whatever ``r`` is, and ``logw`` is ``log(w)`` in the
    variable of the limit. The series takes ``logx`` for ``log(w)`` only
    where ``log(w)`` stands by itself; in ``log((w + 1)/w)`` the
    logarithm of ``w`` stayed, and the limit in ``w`` of an exponent which
    had it took the variable for a constant, ``x + log(w)/w`` for
    ``-oo``, where ``log(w) = -x`` makes it 0: the limit of ``-x + (x +
    1)**(x + 1)*exp(-1)/x**x`` at ``oo`` was ``oo``, and it is 1/2."""
    from sympy_extras.functions.elementary.exponential import Log, log

    def apart(e: Expr) -> tuple[Expr, list[Expr]]:
        k: Expr = Integer(0)
        rest: list[Expr] = []
        for factor in Mul.make_args(e):
            base, exponent = factor.as_base_exp()
            if base == w and exponent.is_Number and exponent.is_extended_real is True:
                k = k + exponent
            else:
                rest.append(factor)
        return k, rest

    def split(t: Basic) -> Basic:
        if not (isinstance(t, Log) and t.args[0].has(w)):
            return t
        numerator, denominator = as_expr(t.args[0]).as_numer_denom()
        kn, rn = apart(numerator)
        kd, rd = apart(denominator)
        k = kn - kd
        if k == 0:
            return t
        return k*logw + log(mul(*rn)/mul(*rd))

    found = f.replace(lambda t: isinstance(t, Log) and t.args[0].has(w), split)
    return found if isinstance(found, Expr) else f


def _exponentials_of_logw_apart(f: Expr, w: Dummy, logw: Expr) -> Expr:
    """``f`` with each ``exp(a*s + r)``, ``logw = c*s`` for a symbol ``s``
    and ``r`` free of ``s``, written ``w**(a/c)*exp(r)``: the power of
    ``w`` which the exponential hides. The series takes ``s`` for a
    constant, so that ``exp(s + 1 - log(w + 1)/w)`` with ``logw = -s``,
    which is of the order of ``1/w``, counted as of the order of 1 in
    ``-w*exp(s + 1 - log(w + 1)/w) + w + 1``, and the terms which cancel
    were not seen (the limit of ``-x + (x + 1)**(x + 1)*exp(-1)/x**x`` at
    ``oo`` was ``oo``; it is 1/2)."""
    from sympy_extras.functions.elementary.exponential import Exp, exp
    c, s = logw.as_coeff_Mul()
    if not isinstance(s, Symbol) or c.is_zero is not False or not c.is_Rational:
        return f

    def split(t: Basic) -> Basic:
        if not isinstance(t, Exp):
            return t
        q = as_expr(t.args[0]).expand()
        if not q.has(s):
            return t
        a, r = q.as_independent(s, as_Add=True)[::-1]
        a = (a/s).cancel()
        if a.free_symbols or not a.is_Rational or r.has(s) or not _plain_at_zero(r, w):
            return t
        return w**(a/c)*exp(r)

    found = f.replace(lambda t: isinstance(t, Exp) and t.has(s) and t.has(w), split)
    return found if isinstance(found, Expr) else f


def _plain_at_zero(r: Expr, w: Dummy) -> bool:
    """Whether every function of ``w`` in ``r`` has an argument finite at
    ``w = 0`` (``log(w + 1)``, not ``digamma(1/w)``): ``r`` has then no
    power of ``w`` hidden in a function of ``log(w)``. With ``exp(-x +
    exp(digamma(digamma(1/w))))``, ``log(w) = -x``, written
    ``w*exp(exp(digamma(digamma(1/w))))``, the exponential, of the order
    of ``1/w``, was a coefficient of ``w`` in the series, and the limit of
    ``(2*x*sqrt(E) - 2*E*exp(exp(digamma(digamma(x)))) - E)/x`` at ``oo``
    was ``2*sqrt(E)``, not 0."""
    from .traversal import preorder_traversal
    for node in preorder_traversal(r):
        if isinstance(node, Application) and node.has(w):
            for argument in node.args:
                if isinstance(argument, Expr) and argument.has(w):
                    at = argument.subs(w, Integer(0))
                    if not isinstance(at, Expr) or at.is_finite is not True:
                        return False
    return True


def _powers_of_w_apart(f: Expr, w: Dummy) -> Expr:
    """``f`` with each power ``(w**k*r)**e`` with a symbolic exponent
    written ``w**(k*e)*r**e`` when ``r`` is finite and not zero at ``w =
    0`` (generically, for the parameters in it): ``w > 0`` and a real ``k``
    make ``w**k`` positive, and the product rule of the powers holds with a
    positive factor whatever ``r`` is. Without it ``w**(q + 1)*(1/(w*(3 -
    2*w)))**(q + 1)`` had no leading term (sympy/sympy#5172, the case ``c >
    1``); with ``r`` required positive at 0 the case of a parameter of
    unknown sign, ``r = 2/(s + 1)``, had none either."""
    from .power import pow

    def apart(e: Expr) -> tuple[Expr, list[Expr]]:
        k: Expr = Integer(0)
        rest: list[Expr] = []
        for factor in Mul.make_args(e):
            base, exponent = factor.as_base_exp()
            if base == w and exponent.is_Number:
                k = k + exponent
            else:
                rest.append(factor)
        return k, rest

    def split(t: Basic) -> Basic:
        if not (isinstance(t, Pow) and t.base.has(w) and t.exp.free_symbols and not t.exp.has(w)):
            return t
        numerator, denominator = t.base.as_numer_denom()
        kn, rn = apart(numerator)
        kd, rd = apart(denominator)
        k = kn - kd
        if k == 0:
            return t
        rest = mul(*rn) / mul(*rd)
        at = rest.subs(w, 0)
        if not (isinstance(at, Expr) and at.is_finite is not False and at.is_zero is not True
                and not at.has(nan, zoo)):
            return t
        return mul(pow(w, k*t.exp), pow(rest, t.exp))
    found = f.replace(lambda t: isinstance(t, Pow) and t.base.has(w) and bool(t.exp.free_symbols), split)
    if not isinstance(found, Expr) or found == f:
        return f
    # the powers of w multiplied out (w**(q + 1)*(w**(-q - 1)*a + w**(-q - 1)*b) is a + b)
    from .function import expand_mul
    from sympy_extras.simplify.powsimp import powsimp
    return powsimp(expand_mul(found), combine='exp')


def _is_hypergeometric(e: Expr) -> bool:
    from sympy_extras.functions.special.hyper import Hyper, MeijerG
    return isinstance(e, (Hyper, MeijerG))


def _rebuild_assoc(e: Expr, args: list[Expr]) -> Expr:
    """``e.func(*args)`` (evaluated) for a sum or a product."""
    from .add import add
    from .mul import mul
    return add(*args) if isinstance(e, Add) else mul(*args)


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv_max3
def mrv_max3(f: SubsSet, expsf: Expr, g: SubsSet, expsg: Expr, union: SubsSet, expsboth: Expr,
             x: Symbol) -> tuple[SubsSet, Expr]:
    """The maximum of the mrv sets ``f`` and ``g`` (their union when they
    are comparable) with the corresponding expression."""
    if f.is_empty():
        return g, expsg
    if g.is_empty():
        return f, expsf
    if f.meets(g):
        return union, expsboth
    c = compare(f.keys()[0], g.keys()[0], x)
    if c == ">":
        return f, expsf
    if c == "<":
        return g, expsg
    if c != "=":
        raise ValueError("c should be =")
    return union, expsboth


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv_max1
def mrv_max1(f: SubsSet, g: SubsSet, exps: Expr, x: Symbol) -> tuple[SubsSet, Expr]:
    u, b = f.union(g, exps)
    if b is None:
        raise ValueError("the union lost the expression")
    return mrv_max3(f, g.do_subs(exps), g, f.do_subs(exps), u, b, x)


def _sign_of_constant(e: Expr, found: Expr) -> Expr:
    """``found``, the sign of the constant ``e``, as a number where it did
    not evaluate: ``sign(I*(log(1 - 2*I) - log(1 + 2*I)))``, that of
    ``atan(2)`` in logarithms, by which ``limit(exp(-x*atan(2)), x, oo)``
    raised NotImplementedError (in SymPy too). The imaginary part must be 0
    or cancel to 400 bits."""
    from .evalf import numeric_value
    from .limits import hidden_zero
    from sympy_extras.functions.elementary.complexes import Im, Re, Sign
    if not found.has(Sign) or e.free_symbols or not e.is_number:
        return found
    real, imaginary = e.as_real_imag()
    if real.has(Re, Im) or imaginary.has(Re, Im) or not (imaginary.is_zero is True or hidden_zero(imaginary)) \
            or real.is_zero is True or hidden_zero(real):
        return found
    value = numeric_value(real, 120)
    if value is None or abs(value) < 1e-25:
        return found
    return Integer(1 if value.real > 0 else -1)


def _turns(exponent: Expr, x: Symbol) -> bool:
    """Whether ``exp(exponent)`` is known not to be a positive number for
    ``x`` large enough: the exponent has an imaginary part which depends on
    ``x``."""
    from sympy_extras.functions.elementary.complexes import Arg, Im, Re
    if exponent.is_extended_real is True:
        return False
    p: Symbol = x if x.is_positive is True else Dummy('p', positive=True)
    _, imaginary = as_expr(exponent.subs(x, p)).as_real_imag()
    rules: dict[Basic, Basic] = {}
    for node in imaginary.atoms(Arg):
        # (the logarithm of a real function: its sign near infinity)
        w = as_expr(node.args[0])
        if w.has(p) and w.is_extended_real is True:
            try:
                side = sign(w, p)
            except (NotImplementedError, PoleError):
                return False
            if not (_is_number(side, 1) or _is_number(side, -1)):
                return False
            rules[node] = Integer(0) if _is_number(side, 1) else pi
    if rules:
        imaginary = as_expr(imaginary._xreplace_evaluated(rules))
    if imaginary.has(Re, Im) or imaginary.is_zero is True:
        return False
    if not imaginary.has(p):
        # (exp(x + I) has the argument 1)
        return imaginary.is_number and imaginary.is_zero is False
    # (exp(exp(x) + I/x) comes to the positive axis)
    try:
        return limitinf(imaginary, p).is_zero is not True
    except (NotImplementedError, PoleError):
        return False


# PORTED FROM SYMPY: sympy/series/gruntz.py:sign
@cacheit
def sign(e: Expr, x: Symbol) -> Expr:
    """The sign of ``e`` for ``x`` large enough (``1``, ``-1``, ``0``, or
    the sign of a constant)."""
    from sympy_extras.functions.elementary.complexes import Sign, sign as _sign
    from sympy_extras.functions.elementary.exponential import Log
    if e.is_positive is True:
        return Integer(1)
    if e.is_negative is True:
        return Integer(-1)
    if e.is_zero is True:
        return Integer(0)
    if not e.has(x):
        from sympy_extras.simplify.simplify import logcombine
        return _sign_of_constant(e, _sign(logcombine(e)))
    if e == x:
        return Integer(1)
    if isinstance(e, Mul):
        constant, moving = e.as_independent(x, as_Add=False)
        # (the factors without x in one: the sign of I*(log(1 - 2*I) - log(1 + 2*I)) is known, of the factors not)
        a, b = e.as_two_terms() if constant == 1 or moving == 1 else (constant, moving)
        sa = sign(a, x)
        if _is_number(sa, 0):
            return Integer(0)
        found = sa * sign(b, x)
        if found.has(Sign) and e.has(I) and e != e.expand():
            # (the leading coefficients of the factors are imaginary constants, that of the product is real)
            c0 = mrv_leadterm(e.expand(), x)[0].factor()
            if c0 != e:
                return sign(c0, x)
        return found
    if _is_exp(e):
        if _turns(_exponent(e), x):
            # not SymPy's, for which every exponential is positive: the limit of exp(x**2 + I*x) at oo was oo
            raise NotImplementedError("%s has no sign" % (e,))
        return Integer(1)
    if isinstance(e, Pow):
        s = sign(e.base, x)
        if _is_number(s, 1):
            return Integer(1)
        if isinstance(e.exp, Integer):
            return s**e.exp
    elif isinstance(e, Log) and e.args[0].is_positive is True:
        return sign(e.args[0] - 1, x)
    c0, _ = mrv_leadterm(e, x)
    return sign(c0, x)


# PORTED FROM SYMPY: sympy/series/gruntz.py:limitinf
@cacheit
def limitinf(e: Expr, x: Symbol) -> Expr:
    """The limit of ``e`` as ``x`` goes to ``oo``."""
    from .order import Order
    from .rewriting import rewrite_tractable
    from sympy_extras.simplify.powsimp import powdenest
    old = e
    if not e.has(x):
        return e  # a constant
    e = _bound_apart(e, x)
    if e.has(Order):
        e = e.expand().removeO()
    if x.is_positive is not True or x.is_integer is True:
        # a positive variable makes the algorithm simpler
        p = Dummy('p', positive=True)
        e = e.subs(x, p)
        x = p
    e = _without_max_min(_gamma_forms(e, x), x)
    _atan_direction(e, x)
    rewritten = rewrite_tractable(e, x)
    if not isinstance(rewritten, Expr):
        raise TypeError("an expression is expected, got %s" % (rewritten,))
    e = powdenest(rewritten)
    off = _oscillation_off_polynomials(e, x)
    if off is not None:
        if _over_a_sine(e, x):
            from .accumbounds import AccumBounds
            return AccumBounds(-oo, oo)
        raise PoleError("%s oscillates or varies faster than any power of its argument" % (off,))
    from .accumbounds import AccumBounds
    if isinstance(e, AccumBounds):
        if mrv_leadterm(e.min, x) != mrv_leadterm(e.max, x):
            raise NotImplementedError
        c0, e0 = mrv_leadterm(e.min, x)
    else:
        c0, e0 = mrv_leadterm(e, x)
    off = _oscillation_off_polynomials(c0, x)
    if off is not None:
        # (the expansion made a coefficient with an oscillating function in
        # a denominator: exp(-x)*tan(pi/2 + sin(x)/x) has the coefficient
        # -x/sin(x) at w = exp(-x), unbounded; the limit is not 0)
        raise PoleError("%s oscillates in the leading coefficient %s" % (off, c0))
    sig = sign(e0, x)
    if _is_number(sig, 1):
        return Integer(0)  # e0 > 0: the limit is 0
    if _is_number(sig, -1):
        # e0 < 0: the limit is infinite, with the sign of c0
        from .limits import hidden_zero
        if hidden_zero(c0):
            raise ValueError("The coefficient %s of the leading term is 0" % (c0,))
        if any(_is_exp(key) and _turns(_exponent(key), x) for key in mrv(e, x)[0].keys()):
            # not SymPy's: the modulus tends to infinity and the argument turns (exp(x**2 + I*x), for which the
            # answer was oo; (-x)**x, whose limit is zoo)
            raise NotImplementedError("the argument of %s has no limit" % (e,))
        a = Wild("a", exclude=[I])
        if c0.match(I * a) is not None:
            if c0.has(x):
                # not SymPy's, which returned c0*oo with c0 in x: the limit of I*exp(x)*(1 - x) at oo was
                # oo*I*(1 - _p) (sympy/sympy#32055 LG8); the sign of the real factor next to oo
                s = sign((c0 / I).expand(), x)
                if not (_is_number(s, 1) or _is_number(s, -1)):
                    raise NotImplementedError("the sign of %s is not known" % (c0,))
                return I * s * oo
            return c0 * oo
        s = sign(c0, x)
        if _is_number(s, 0):
            raise ValueError("Leading term should not be 0")
        return s * oo
    if _is_number(sig, 0):
        if c0 == old:
            c0 = c0.cancel()
        return limitinf(c0, x)  # e0 = 0: the limit of c0
    raise ValueError("{} could not be evaluated".format(sig))


def _atan_direction(e: Expr, x: Symbol) -> None:
    """``UnknownSignError`` when the argument of an ``atan`` in ``e``
    tends to ``oo*sign(s)``, ``s`` a real expression of the parameters of
    a sign which their assumptions do not decide: the leading term of
    ``atan(a*x)``, ``I*log(-I*a)/2 - I*log(I*a)/2``, is ``pi/2`` or
    ``-pi/2`` by the sign of ``a`` and was not recognised as either, so
    that the limit of ``x*(atan(a*x) - pi/2)`` was ``oo*sign(I*log(-I*a) -
    I*log(I*a) - pi)``, wrong for ``a > 0``."""
    from sympy_extras.functions.elementary.trigonometric import Atan
    from .limits import signed_infinity_of
    for node in e.atoms(Atan):
        u = node.args[0]
        if not isinstance(node, Atan) or not isinstance(u, Expr) or x not in u.free_symbols:
            continue
        parameters = u.free_symbols - {x}
        if not parameters or not all(p.is_extended_real is True for p in parameters):
            continue
        try:
            found = limitinf(u, x)
        except (NotImplementedError, ValueError, PoleError):
            continue
        s = signed_infinity_of(found)
        if s is not None:
            raise UnknownSignError("Result depends on the sign of %s" % (s,))


def _gamma_forms(e: Expr, x: Symbol) -> Expr:
    """``e`` with the factorials, Catalan numbers and beta functions of an
    argument with ``x`` written with the gamma function, which has a
    tractable form: ``factorial(z) = gamma(z + 1)``, ``catalan(z) =
    gamma(2*z + 1)/(gamma(z + 1)*gamma(z + 2))`` (DLMF 26.5.1 and the
    duplication formula 5.5.5, which give SymPy's ``4**z*gamma(z +
    1/2)/(sqrt(pi)*gamma(z + 2))`` off the integers), ``beta(a, b) =
    gamma(a)*gamma(b)/gamma(a + b)`` (DLMF 5.12.1); identities of
    meromorphic functions. (Not SymPy's: the limit of
    ``factorial(x)/(sqrt(2*pi*x)*(x/E)**x)`` at ``oo`` was 0, and is 1.)"""
    from sympy_extras.functions.combinatorial.factorials import Factorial
    from sympy_extras.functions.combinatorial.numbers import Catalan
    from sympy_extras.functions.special.beta_functions import Beta
    from sympy_extras.functions.special.gamma_functions import gamma
    kinds = (Factorial, Catalan, Beta)
    if not any(node.has(x) for node in e.atoms(*kinds)):
        return e

    def form(node: Basic) -> Basic:
        if not isinstance(node, kinds) or not node.has(x):
            return node
        args = [as_expr(a) for a in node.args]
        if isinstance(node, Factorial):
            return gamma(args[0] + 1)
        if isinstance(node, Catalan):
            z = args[0]
            return gamma(2*z + 1) / (gamma(z + 1) * gamma(z + 2))
        if len(args) == 2:
            return gamma(args[0]) * gamma(args[1]) / gamma(args[0] + args[1])
        return node
    found = e.replace(lambda node: isinstance(node, kinds), form)
    if not isinstance(found, Expr):
        raise TypeError("an expression is expected, got %s" % (found,))
    return found


def _without_max_min(e: Expr, x: Symbol) -> Expr:
    """``e`` with each ``Max`` or ``Min`` of arguments with ``x`` replaced
    by the argument which is the largest (smallest) for ``x`` large
    enough, by the signs of their differences at ``oo`` (Gruntz's thesis
    treats ``max`` and ``min`` so, chapter 8: ``max(x,
    exp(x))/log(min(exp(-x), exp(-exp(x))))`` tends to -1).
    ``NotImplementedError`` when a sign is not known (parameters of unknown
    sign, oscillating differences)."""
    from sympy_extras.functions.elementary.miscellaneous import Max, Min
    nodes = [node for node in e.atoms(Max, Min) if isinstance(node, (Max, Min)) and node.has(x)]
    if not nodes:
        return e

    def chosen(node: Basic) -> Basic:
        if not isinstance(node, (Max, Min)) or not node.has(x):
            return node
        args = [_without_max_min(as_expr(a), x) for a in node.args]
        best = args[0]
        for a in args[1:]:
            s = sign(a - best, x)
            if not (_is_number(s, 1) or _is_number(s, -1) or _is_number(s, 0)):
                raise NotImplementedError("the order of %s and %s at oo is not known" % (a, best))
            if (_is_number(s, 1) and isinstance(node, Max)) or (_is_number(s, -1) and isinstance(node, Min)):
                best = a
        return best
    found = e.replace(lambda node: isinstance(node, (Max, Min)), chosen)
    if not isinstance(found, Expr):
        raise TypeError("an expression is expected, got %s" % (found,))
    return found


# PORTED FROM SYMPY: sympy/series/gruntz.py:moveup2
def _bound_apart(e: Expr, x: Symbol) -> Expr:
    """``e`` with another variable in the nodes which bind ``x``: no
    exponential is a variable of a derivative (the limit of
    ``x*Subs(Derivative(f(x), x), x, 0)`` at 0 raised ``TypeError``)."""
    from .traversal import preorder_traversal
    rules: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if x in node.bound_symbols and x not in node.free_symbols:
            rules[node] = node._rename_bound({x: Dummy(x.name, **x.given_assumptions)})
    return e.xreplace(rules) if rules else e


def _moved_up(e: Expr, x: Symbol) -> Expr:
    """``e`` with ``x`` replaced by ``exp(x)``, not where ``x`` is bound."""
    return _bound_apart(e, x).xreplace({x: _exp(x)})


def moveup2(s: SubsSet, x: Symbol) -> SubsSet:
    r = SubsSet()
    for expr, var in s.items():
        r.set(_moved_up(expr, x), var)
    for var, expr in s.rewrites.items():
        r.rewrites[var] = _moved_up(expr, x)
    return r


def _has_symbolic_power(f: Expr, w: Symbol) -> bool:
    """Whether ``f`` has a power of ``w`` whose exponent is not a number
    (the quotient of the exponents of two exponentials of the same
    comparability class, ``a/b`` for ``exp(a*x)`` and ``exp(b*x)``)."""
    from .traversal import preorder_traversal
    return any(isinstance(t, Pow) and t.base == w and bool(t.exp.free_symbols) for t in preorder_traversal(f))


def _has_function_of_symbolic_power(f: Expr, w: Symbol) -> bool:
    """Whether a function in ``f``, singular at ``w = 0``, is a sum with
    such a power there (``dirichlet_eta(s, w)`` is ``w**(-s) + ...``)."""
    from .function import DefinedFunction
    from .traversal import preorder_traversal
    for t in preorder_traversal(f):
        regular = t._regular_form(w) if isinstance(t, DefinedFunction) and t.has(w) else None
        if regular is not None and _has_symbolic_power(regular, w):
            return True
    return False


def _with_hidden_powers(c0: Expr, e0: Expr, logw: Expr, x: Symbol, f: Expr, w: Dummy) -> tuple[Expr, Expr]:
    """The leading term ``c0*w**e0`` with the factors ``exp(k*log(w))`` of
    ``c0``, ``k`` a number or an expression in the parameters, in the
    exponent: they vary as rapidly as ``w``. ``NotImplementedError`` when
    ``c0`` has other such exponentials, or ``f``, the function of ``w``, a
    sum with a power ``w**k``, ``k`` not rational: the terms are not in
    their order (``5*w**p + (w + 1)**p - 1`` begins with ``5*w**p`` or with
    ``p*w``).
    (With ``e0 = 0`` the algorithm goes on with ``c0``, and orders them.)

    (the bug: ``x**p`` is ``exp(p*x)`` once ``x`` is written ``exp(x)``,
    a coefficient of the powers of ``w = exp(-x)``, and
    ``exp(loggamma(x + p) - loggamma(x)) - x**p`` had the leading term
    ``p*(p - 1)/2*exp(p*x)*w`` and the limit 0 for every ``p > 0``)

    A factor ``exp(a)`` whose exponent is ``k*log(w) + r`` with ``r`` of a
    lower order (the limit ``k`` of ``a/log(w)`` finite and not zero) is
    ``w**k*exp(r)``: ``exp(1 - x)``, ``E*w`` with ``log(w) = -x``, which
    the series of ``loggamma(1 + 1/w)`` leaves in the coefficient (the
    limit of ``(x**x/gamma(x + 1))**(1/x)`` at ``oo`` was ``oo``, the
    leading term ``exp(1 - x)/w``, and is ``E``; SymPy 1.14 too)."""
    from .exprtools import factor_terms
    from sympy_extras.functions.elementary.exponential import Exp

    def power(node: Basic) -> Optional[Expr]:
        if not isinstance(node, Exp) or not node.has(x):
            return None
        ratio = (_exponent(node) / logw).cancel()
        if not ratio.has(x):
            return ratio
        try:
            k = limitinf(ratio, x)
        except (NotImplementedError, PoleError, ValueError):
            return None
        if k.has(x) or k.is_finite is not True or k.is_zero is not False:
            return None
        return k

    prefix = [part for part in Mul.make_args(f) if isinstance(part, Pow) and part.base == w]
    hidden = any(power(node) is not None for node in c0.atoms(Exp))
    if not _is_number(e0, 0) and hidden or not hidden and any(part.exp.free_symbols for part in prefix):
        if any(not isinstance(node.exp, Rational) for part in Mul.make_args(f) if part not in prefix
               for node in part.atoms(Pow) if isinstance(node, Pow) and node.base == w):
            raise NotImplementedError('the terms of %s are not ordered' % (f,))
    if _is_number(e0, 0) or not hidden:
        return c0, e0
    factors: list[Expr] = []
    for factor in Mul.make_args(factor_terms(c0)):
        k = power(factor)
        if k is None:
            factors.append(factor)
        else:
            e0 = e0 + k
            factors.append(_exp((_exponent(factor) - k * logw).expand()))
    rest = mul(*factors)
    if any(power(node) is not None for node in rest.atoms(Exp)):
        raise NotImplementedError('the terms of %s are not ordered' % (c0,))
    return rest, e0


# PORTED FROM SYMPY: sympy/series/gruntz.py:mrv_leadterm
@cacheit
def mrv_leadterm(e: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(c0, e0)``: the leading term ``c0*w**e0`` of ``e`` in the most
    rapidly varying ``w`` going to zero."""
    from .order import order
    if not e.has(x):
        return (e, Integer(0))
    omega, exps = mrv(e, x)
    if omega.is_empty():
        return exps, Integer(0)
    if x in omega:
        # move the whole omega up (exponentiate each term)
        omega = moveup2(omega, x)
        exps = _moved_up(exps, x)
    w = Dummy("w", positive=True)
    f, logw = rewrite(exps, omega, x, w)
    replaced = f.replace(lambda t: isinstance(t, Pow) and t.has(x),
                         lambda t: _exp(_log(_pow_base(t)) * _pow_exp(t)))
    if not isinstance(replaced, Expr):
        raise TypeError("an expression is expected")
    f = _exponentials_of_logw_apart(_logarithms_of_w_apart(_powers_of_w_apart(replaced, w), w, logw), w, logw)
    lt: tuple[Expr, Expr]
    try:
        lt = f.leadterm(w, logx=logw)
    except (NotImplementedError, PoleError, ValueError) as error:
        if isinstance(error, NotImplementedError) and _has_symbolic_power(f, w):
            # not SymPy's: the series below writes a power w**c with a
            # symbolic c as exp(c*log(w)), a coefficient which varies as
            # rapidly as w, and orders the terms by the other powers of w:
            # w + w**(a/b) had the leading term exp(-a*x) whatever a/b, and
            # the limit of log(n**a + n**b)/log(n) came out as b, which is
            # max(a, b) (sympy/sympy#31017, W7)
            raise
        n0 = 1
        _series: Expr = order(Integer(1))
        incr = 1
        while _series.is_Order:
            if n0 + incr > 128:
                # SymPy's loop has no end: the expansion of a function which
                # is exponentially small in w (expint(2, 1/w)) is O(w**n)
                # for every n
                raise PoleError("the expansion of %s in %s vanishes to every order" % (f, w))
            _series = f._eval_nseries(w, n0 + incr, logw, Integer(0))
            incr *= 2
        series = _series.expand().removeO()
        if isinstance(error, NotImplementedError) and _has_function_of_symbolic_power(f, w):
            # the same with the power in the expansion of a function: w*dirichlet_eta(s, w) had the
            # limit 0 for every s, its term w**(1 - s) aside
            raise
        try:
            lt = series.leadterm(w, logx=logw)
        except (NotImplementedError, PoleError, ValueError):
            lt = f.as_coeff_exponent(w)
            if lt[0].has(w):
                base = f.as_base_exp()[0].as_coeff_exponent(w)
                ex = f.as_base_exp()[1]
                lt = (base[0]**ex, base[1] * ex)
    c0 = lt[0].subs(_log(w), logw)
    if c0.has(w):
        # (-w**(-pi/4) as a coefficient: the limit had the dummy w in it)
        raise NoLeadingTerm('%s has no leading term in %s' % (f, w))
    e0 = lt[1]
    c0 = _tractable_again(c0, x)
    if _vanishes(c0, x) is True:
        # not SymPy's: the leading coefficient is an exact zero which the
        # series did not see (log(6) - log(2) - log(3), log(2*x) - log(x) -
        # log(2)): the first coefficient which is not, from a longer series
        if _vanishes(e, x) is True:
            return Integer(0), Integer(0)
        c0, e0 = _first_term_not_zero(f, w, logw, x, e0)
    return _with_hidden_powers(c0, e0, logw, x, f, w)


def _tractable_again(c0: Expr, x: Symbol) -> Expr:
    """The coefficient ``c0`` with the functions of ``x`` which the series
    wrote back in their intractable form (the derivatives of the helpers,
    ``exp(x)*besselk(0, x)`` for that of ``_besselk(0, x)``) in the tractable
    one again, the exponentials combined: ``exp(x)*besselk(0, x)``, a
    product of two functions of the class of ``w`` whose powers cancel, is
    ``_besselk(0, x)``. (The limit of ``exp(2*x)*(besselk(0, x - exp(-x)) -
    besselk(0, x))*sqrt(2*x/pi)`` at ``oo`` was refused, the terms "not
    ordered"; it is 1.)"""
    from .rewriting import rewrite_tractable
    from sympy_extras.functions.elementary.exponential import Exp
    from sympy_extras.simplify.powsimp import powsimp
    if not c0.has(x) or not c0.has(Exp):
        return c0
    again = rewrite_tractable(c0, x)
    if not isinstance(again, Expr) or again == c0:
        return c0
    combined = powsimp(again, combine='exp')
    return combined if isinstance(combined, Expr) else c0


def _is_zero(c: Expr) -> Optional[bool]:
    """``c.is_zero``, ``None`` when the query fails: the numeric value of
    a helper of ``rewrite_tractable`` (``_uppergammas(-1, 2)``) raised
    ``TypeError`` (``Float`` of an mpmath number, in
    ``TractableHelper.numeric``)."""
    try:
        return c.is_zero
    except TypeError:
        return None


def _numeric(c: Expr) -> Optional[mpmath.mpc]:
    """The value of the number ``c`` to 120 bits; ``None`` when it is not
    found, or when its evaluation fails (``TypeError`` from the numerical
    value of a helper of ``rewrite_tractable``, ``_is_zero``)."""
    from .evalf import numeric_value
    from sympy_extras.functions.special._tractable import TractableHelper
    from sympy_extras.functions.special.bessel import BesselIs, BesselKs, _AiryScaled
    from sympy_extras.functions.special.error_functions import Eis, Erfs
    try:
        found = numeric_value(c, 120)
    except TypeError:
        found = None
    if found is not None:
        return found
    # (the helpers in the functions they stand for: _besselk(1, 7/3), which
    # has no numerical value of its own, is exp(7/3)*besselk(1, 7/3))
    helpers: dict[Basic, Basic] = {}
    for node in c.atoms(Application):
        if isinstance(node, (TractableHelper, BesselIs, BesselKs, _AiryScaled, Eis, Erfs)):
            helpers[node] = node.rewrite_intractable(tuple(as_expr(a) for a in node.args))
    if not helpers:
        return None
    try:
        return numeric_value(as_expr(c.xreplace(helpers)), 120)
    except TypeError:
        return None


def _vanishes(c: Expr, x: Symbol) -> Optional[bool]:
    """Whether ``c``, a number or a function of ``x > 0``, is zero: ``True``
    when proved (by the structure theorem,
    :func:`sympy_extras.simplify.structure.is_zero`), ``False`` when it is
    not (its value at two points is found and clearly not 0, or it is
    proved not zero), ``None`` when its values cancel to 400 bits, or are
    not found, and nothing proves it zero (an exact zero coefficient taken
    as nonzero gives a wrong limit, so the callers refuse then).

    The other symbols (parameters) are given values too, the same at both
    points: a coefficient which is zero for some values of them only
    (``a - 1``) is not zero, limits being generic (docs/conventions.md,
    "Limits are generic")."""
    from .limits import hidden_zero
    from .numbers import Rational
    from .relational import Gt
    known = _is_zero(c)
    if known is not None:
        return known
    values: dict[Basic, Basic] = {}
    for i, symbol in enumerate(sorted(c.free_symbols - {x}, key=str)):
        if not isinstance(symbol, Symbol):
            continue
        value: Expr = Integer(3 + i) if symbol.is_integer is True else Rational(13, 5) + i
        values[symbol] = -value if symbol.is_nonpositive is True else value
    for point in ((Rational(7, 3), Rational(31, 7)) if c.has(x) else (None,)):
        try:
            at = c.xreplace(values)
        except TypeError:
            # (a parameter which is the variable of a derivative, as in the coefficient
            # Derivative(lerchphi(1, p, 3), p) of a helper written out in a series: no number replaces
            # it there, and the TypeError ended the limit; known bugs, batch 39)
            at = c.subs(values)
        if point is not None:
            at = at.subs(x, point)
        if not isinstance(at, Expr) or _is_zero(at) is True:
            continue
        # (not zero when its value is found and does not cancel; a value
        # not found decides nothing)
        if at.is_number and _numeric(at) is not None and not hidden_zero(at):
            return False
    from sympy_extras.simplify.structure import is_zero
    found = is_zero(c, [Gt(x, Integer(0))]) if c.has(x) else is_zero(c)
    return True if found is True else (False if found is False else None)


def _first_term_not_zero(f: Expr, w: Dummy, logw: Expr, x: Symbol, e0: Optional[Expr]) -> tuple[Expr, Expr]:
    """The first term ``c*w**k``, ``k > e0`` (any ``k`` for ``e0 = None``), of the series of ``f`` in
    ``w`` (``log(w)`` written ``logw``) whose coefficient is not zero
    (``_vanishes``), the series taken to higher and higher orders.
    ``NotImplementedError`` when a coefficient may be zero without a proof,
    the exponents are not ordered, or the coefficients have powers of ``w``
    in them (exponentials of ``logw``, whose order is not that of the
    series), or no term is found to order 64."""
    from .add import add
    from .order import Order
    n = 4
    while n <= 64:
        try:
            series = f._eval_nseries(w, n, logw, Integer(0))
        except (PoleError, ValueError) as error:
            raise NotImplementedError("no series of %s in %s: %s" % (f, w, error))
        o = series.getO()
        cut: Optional[Expr] = o.expr.as_coeff_exponent(w)[1] if isinstance(o, Order) else None
        groups: dict[Rational, list[Expr]] = {}
        # (exponentials kept whole: exp(-x)*exp(exp(digamma(x))) is not two
        # hidden powers of w, exp(-x + exp(digamma(x))) none)
        for term in Add.make_args(series.removeO().expand(power_exp=False)):
            coefficient, exponent = term.as_coeff_exponent(w)
            coefficient = _tractable_again(coefficient.subs(_log(w), logw), x)
            if coefficient.has(w) or not isinstance(exponent, Rational):
                raise NotImplementedError('the terms of %s are not ordered' % (f,))
            groups.setdefault(exponent, []).append(coefficient)
        if any(_has_hidden_power(c, logw, x) for terms in groups.values() for c in terms):
            raise NotImplementedError('the terms of %s are not ordered' % (f,))
        for exponent in sorted(groups, key=lambda k: Fraction(k.p, k.q)):
            if cut is not None and (cut - exponent).is_positive is not True:
                break
            coefficient = add(*groups[exponent])
            zero = _vanishes(coefficient, x)
            if zero is True:
                continue
            if zero is None or (e0 is not None and (exponent - e0).is_positive is not True):
                # (a term before the leading one which does not cancel: the leading term was not the first)
                raise NotImplementedError('the coefficient %s of %s may be zero' % (coefficient, f))
            return coefficient, exponent
        n *= 2
    raise NotImplementedError('the series of %s in %s vanishes to order 64' % (f, w))


def _has_hidden_power(c: Expr, logw: Expr, x: Symbol) -> bool:
    """Whether ``c`` has an exponential whose exponent is of the order of
    ``logw`` (a power of ``w`` in a coefficient)."""
    from sympy_extras.functions.elementary.exponential import Exp
    from sympy_extras.simplify.powsimp import powsimp
    for node in powsimp(c, deep=True, combine='exp').atoms(Exp):
        if not isinstance(node, Exp) or not node.has(x):
            continue
        ratio = (_exponent(node) / logw).cancel()
        if not ratio.has(x):
            return True
        try:
            k = limitinf(ratio, x)
        except (NotImplementedError, PoleError, ValueError):
            return True
        if k.is_zero is not True:
            return True
    return False


def _pow_base(t: Basic) -> Expr:
    if not isinstance(t, Pow):
        raise TypeError("a power is expected")
    return t.base


def _pow_exp(t: Basic) -> Expr:
    if not isinstance(t, Pow):
        raise TypeError("a power is expected")
    return t.exp


# PORTED FROM SYMPY: sympy/series/gruntz.py:build_expression_tree
def _heights(omega: list[tuple[Expr, Dummy]], rewrites: dict[Dummy, Expr]) -> dict[Dummy, int]:
    """The height of each element in the tree of the rewrites (an element
    whose rewrite contains another comes before it)."""
    before: dict[Dummy, list[Dummy]] = {v: [] for _, v in omega}
    for _, v in omega:
        if v in rewrites:
            r = rewrites[v]
            for _, v2 in omega:
                if r.has(v2):
                    before[v].append(v2)

    def ht(v: Dummy) -> int:
        return reduce(lambda a, b: a + b, [ht(u) for u in before[v]], 1)
    return {v: ht(v) for _, v in omega}


# PORTED FROM SYMPY: sympy/series/gruntz.py:rewrite
def rewrite(e: Expr, Omega: SubsSet, x: Symbol, wsym: Expr) -> tuple[Expr, Expr]:
    """``e`` rewritten in terms of the most rapidly varying ``wsym``, with
    the value of ``log(wsym)``."""
    from sympy_extras.functions.elementary.exponential import Log
    from sympy_extras.simplify.powsimp import powsimp
    from .accumbounds import AccumBounds
    from .traversal import bottom_up
    if len(Omega) == 0:
        raise ValueError("Length cannot be 0")
    for t in Omega.keys():
        if not _is_exp(t):
            raise ValueError("Value should be exp")
    rewrites = Omega.rewrites
    omega = Omega.items()
    heights = _heights(omega, rewrites)
    omega.sort(key=lambda item: heights[item[1]], reverse=True)
    # all the elements of omega must be exponentials with a known sign
    sig: Expr = Integer(0)
    g: Expr = omega[0][0]
    for g, _ in omega:
        sig = sign(_exponent(g), x)
        if not _is_number(sig, 1) and not _is_number(sig, -1) and not sig.has(AccumBounds):
            raise NotImplementedError('Result depends on the sign of %s' % sig)
    if _is_number(sig, 1):
        wsym = 1 / wsym  # g goes to oo: 1/w substituted
    g_exp = _exponent(g)
    O2: list[tuple[Dummy, Expr]] = []
    denominators: list[int] = []
    exponents: dict[Basic, Expr] = {var: _exponent(f) for f, var in omega}
    for f, var in omega:
        c = limitinf(_exponent(f) / g_exp, x)
        if isinstance(c, Rational):
            denominators.append(c.q)
        arg = _exponent(f)
        if var in rewrites:
            if not _is_exp(rewrites[var]):
                raise ValueError("Value should be exp")
            rewritten_arg = rewrites[var].args[0]
            if not isinstance(rewritten_arg, Expr):
                raise TypeError("an expression is expected")
            arg = rewritten_arg
            # not SymPy's: the logarithm of another element of omega is its exponent, a function of x, so that
            # the part c*g_exp cancels in the exponent below; left as log(v) it became log(1/w) next to the x
            # of c*g_exp, and the series took exp(x - log(1/w)), which is 1, for exp(x) times w (sympy/sympy#32055
            # LG4: the limit of x**(1 + 1/x) - x - log(x) at oo was oo, and is 0)
            logs: dict[Basic, Basic] = {node: exponents[node.args[0]] for node in arg.atoms(Log)
                                        if node.args[0] in exponents}
            if logs:
                arg = (arg.xreplace(logs) - c * g_exp).expand()
                O2.append((var, _exp(arg) * wsym**c))
                continue
        O2.append((var, _exp(arg - c * g_exp) * wsym**c))
    # the elements of omega replaced by their expressions in w (whose
    # rewrites contain other elements of omega come first: sorted above)
    f = powsimp(e, deep=True, combine='exp')
    for a, b in O2:
        rule_w: dict[Basic, Basic] = {a: b}
        f = f.xreplace(rule_w)
    for _, var in omega:
        if f.has(var):
            raise ValueError("the rewrite left %s" % (var,))
    logw = g_exp
    if _is_number(sig, 1):
        logw = -logw  # log(w) -> log(1/w) = -log(w)
    # the powers of w with rational exponents made integral
    exponent = reduce(ilcm, denominators, 1)
    f = f.subs({wsym: wsym**exponent})
    logw = logw / exponent
    normalised = bottom_up(f, lambda t: t.normal() if isinstance(t, Expr) else t)
    if not isinstance(normalised, Expr):
        raise TypeError("an expression is expected")
    return normalised, logw


def _check_orders(e: Expr, z: Symbol, z0: Expr, dir: str) -> None:
    """Raise ``NotImplementedError`` unless every Order term of ``e`` which
    depends on ``z`` is an Order in ``z`` alone at ``z0`` whose expression
    tends to 0 there: ``limitinf`` drops the Order terms, which is only
    right for those (not SymPy's: SymPy's ``gruntz(O(1/x, (x, oo)), x,
    0)`` and ``gruntz(O(1, x), x, 0)`` are 0, sympy/sympy#2865; an Order
    at another point says nothing about the function near ``z0``, and
    ``O(1)`` is any bounded function)."""
    from .order import Order
    if not e.has(Order):
        return
    for o in e.atoms(Order):
        if not isinstance(o, Order) or not o.has(z):
            continue
        if o.variables != (z,) or o.point[0] != z0:
            raise NotImplementedError("%s is not an Order at %s = %s" % (o, z, z0))
        if o.expr.has(Order) or gruntz(o.expr, z, z0, dir) != 0:
            raise NotImplementedError("%s does not tend to 0 at %s = %s" % (o, z, z0))


def _reflected_gamma_pairs(e: Expr) -> Expr:
    """``e`` with the factors ``gamma(u)**c*gamma(v)**c`` of a product,
    ``u`` and ``v`` constants which are not real and add up to an integer
    (conjugates ``1 + I*b``, ``1 - I*b``), reduced by the reflection
    formula ``gamma(z)*gamma(1 - z) = pi/sin(pi*z)`` (DLMF 5.5.3, by
    ``gammasimp``): the limit of the product of ``1 + 1/k**2`` was
    ``1/(gamma(1 - I)*gamma(1 + I))``, which is ``sinh(pi)/pi``. The
    other factors, and the gamma functions of real arguments, are left
    as they are."""
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.simplify.gammasimp import gammasimp
    if not isinstance(e, Mul) or not e.has(Gamma):
        return e
    factors = list(Mul.make_args(e))
    done = False
    for i, first in enumerate(factors):
        base, exponent = first.as_base_exp()
        if not isinstance(base, Gamma) or not isinstance(exponent, Integer) or base.args[0].free_symbols \
                or base.args[0].is_extended_real is not False:
            continue
        u = as_expr(base.args[0])
        for j in range(i + 1, len(factors)):
            other, other_exponent = factors[j].as_base_exp()
            if not isinstance(other, Gamma) or other_exponent != exponent \
                    or not isinstance((u + as_expr(other.args[0])).expand(), Integer):
                continue
            reduced = gammasimp(base * other)
            if reduced.has(Gamma):
                continue
            factors[i] = reduced.expand()**exponent
            factors[j] = Integer(1)
            done = True
            break
    return mul(*factors) if done else e


def _without_vanishing_terms(e: Expr, x: Symbol) -> Optional[Expr]:
    """The limit at ``x = oo`` of ``e``, which the algorithm did not find,
    without its terms (in the tractable form) whose modulus tends to 0:
    0 when that of ``e`` does; ``None`` when there is no such term or the
    rest has no limit either. (``erf((1 + I)*x)`` is ``1 -
    _erfs(z)*exp(-z**2)``, whose second term turns without end and tends
    to 0.)"""
    from .add import add
    from .rewriting import rewrite_tractable
    if _vanishing_modulus(e, x):
        return Integer(0)
    rewritten = rewrite_tractable(e, x)
    if not isinstance(rewritten, Expr):
        return None
    terms = Add.make_args(rewritten.expand())
    if len(terms) < 2:
        return None
    kept = [t for t in terms if not _vanishing_modulus(t, x)]
    if len(kept) == len(terms):
        return None
    try:
        return limitinf(add(*kept), x)
    except (NotImplementedError, PoleError, ValueError):
        return None


def _vanishing_modulus(e: Expr, x: Symbol) -> bool:
    """Whether the modulus of ``e``, not known to be real, tends to 0 at
    ``x = oo``: then ``e`` does (``gamma(I*x)``, whose exponential of a
    complex exponent has no sign for the algorithm, and whose modulus is
    ``exp((loggamma(I*x) + loggamma(-I*x))/2)``)."""
    from sympy_extras.functions.elementary.complexes import Abs
    if e.is_extended_real is True:
        return False
    try:
        return _is_number(limitinf(Abs(e), x), 0)
    except (NotImplementedError, PoleError, ValueError):
        return False


# PORTED FROM SYMPY: sympy/series/gruntz.py:gruntz
def gruntz(e: Expr, z: Symbol, z0: Expr, dir: str = "+") -> Expr:
    """The limit of ``e`` as ``z`` goes to ``z0`` from ``dir`` by Gruntz's
    algorithm (``limit`` calls it when the simpler methods fail).

    Not SymPy's: an Order term in ``z`` which is not taken at ``z0``, or
    which does not tend to 0 there, raises ``NotImplementedError``
    (SymPy drops it: ``gruntz(O(1/x, (x, oo)), x, 0)`` is 0 there); a
    function which grows faster than any power of its argument and has no
    tractable form (``bernoulli``, ``bell``, ``subfactorial``, ...) raises
    ``PoleError`` at an argument going to an infinity, so that ``limit``
    leaves the limit unevaluated (docs/conventions.md, "Limits of
    functions of unknown growth"). So does a function which grows
    exponentially in its argument (Kelvin, Struve L, Whittaker, ...) or
    is taken off the rays of its asymptotic series, unless it has a
    tractable form there (incomplete gamma, Shi/Chi, Struve, the zeta
    functions of an order going to ``oo``, ``polylog`` at ``-oo``); when
    the sign of a complex exponent is unknown but the modulus goes to 0
    the limit is 0; in the result, the gamma functions of a pair of
    complex constants adding up to an integer are replaced by the
    reflection formula (docs/conventions.md, "Limits of special
    functions").

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.core.gruntz import gruntz
    >>> from sympy_extras.functions import exp, log, sin
    >>> x = Symbol('x')
    >>> gruntz(sin(x)/x, x, 0), gruntz(exp(x)/x**100, x, oo), gruntz(log(x)/x, x, oo)
    (1, oo, 0)
    """
    from .numbers import NegativeInfinity, Infinity
    from .rewriting import rewrite_tractable
    if not isinstance(z, Symbol):
        raise NotImplementedError("Second argument must be a Symbol")
    _check_orders(e, z, z0, dir)
    e0: Expr
    ahead: Symbol = z
    if any(v is not None for v in (z.is_positive, z.is_negative, z.is_nonnegative, z.is_nonpositive)) \
            and z.is_positive is not True:
        # not SymPy's: the variable of limitinf goes to +oo, and kept the assumption of a negative z
        ahead = Dummy('z', positive=True)
    if isinstance(z0, Infinity) or z0 == I * oo:
        e0 = e.subs(z, ahead)
    elif isinstance(z0, NegativeInfinity) or z0 == -I * oo:
        e0 = e.subs(z, -ahead)
    elif dir == "-":
        e0 = e.subs(z, z0 - 1 / ahead)
    elif dir == "+":
        e0 = e.subs(z, z0 + 1 / ahead)
    else:
        raise NotImplementedError("dir must be '+' or '-'")
    try:
        r = limitinf(e0, ahead)
    except NotImplementedError:
        without = _without_vanishing_terms(e0, ahead)
        if without is None:
            raise
        r = without
    back = rewrite_tractable(r, None, intractable=True)
    if not isinstance(back, Expr):
        raise TypeError("an expression is expected")
    return _reflected_gamma_pairs(back)
