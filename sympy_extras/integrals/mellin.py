"""Mellin transforms written as quotients of gamma functions, the
representation behind the Marichev–Adamchik method of definite
integration.

The Mellin transform of a function `f` on `(0, \\infty)`,

.. math::

    F(s) = \\int_0^\\infty x^{s-1} f(x)\\, dx,

converges in a vertical strip `\\alpha < \\operatorname{Re} s < \\beta`, and for
the functions of mathematical physics it is a **gamma quotient**: a
constant times powers `\\rho^{-s}` times a quotient of products of
`\\Gamma(a + b s)` with rational `b`. For instance

.. math::

    \\int_0^\\infty x^{s-1} e^{-x}\\, dx = \\Gamma(s), \\qquad
    \\int_0^\\infty \\frac{x^{s-1}}{1 + x}\\, dx = \\Gamma(s)\\Gamma(1 - s), \\qquad
    \\int_0^\\infty x^{s-1} \\sin x\\, dx = \\Gamma(s) \\sin\\frac{\\pi s}{2}.

Such a quotient is exactly the integrand of the Mellin–Barnes integral
defining a Meijer G-function: this is Marichev's observation [Marichev]_,
turned into an algorithm by Adamchik and Marichev [Adamchik]_. The
transforms are closed under the operations an integrand undergoes --
multiplication by a power of `x` (a shift of `s`), scaling and powering of
the argument (an affine change of `s`), products of two functions (the
Mellin convolution, which turns the product of two quotients into a
G-function evaluated at the ratio of the scales) -- so that a definite
integral of a product of such functions is a G-function, which Slater's
theorem then writes as hypergeometric series (:mod:`.slater`).

This module holds the representation, :class:`GammaQuotient`, the
operations on it, and the table of transforms of the elementary and
special functions (:func:`mellin_kernel`), each with its strip of
convergence and the conditions on its parameters. The entries are the
classical ones of [Erdelyi]_, chapter VI, and of [PBM]_, chapter 8.4, in
the gamma-quotient form; :func:`mellin_transform` looks up a product of
them. The transforms are checked in the tests against numerical
integration and against :func:`sympy.mellin_transform`.

The module works on the objects of the core (:mod:`sympy_extras.core`, the
functions of :mod:`sympy_extras.functions`) with the native ``ask`` and
imports no SymPy: :mod:`sympy_extras.integrals.mellin_sympy` is its face on
SymPy objects, used by the integrators which are still written on SymPy
(:mod:`.brackets`, :mod:`.definite`, ...); the native :mod:`.slater` and
:mod:`.marichev` use it directly.

Examples
========

>>> from sympy_extras.core import Integer, symbols
>>> from sympy_extras.functions import exp, sin, besselj
>>> from sympy_extras.integrals.mellin import mellin_transform
>>> x, s = symbols('x s')
>>> mellin_transform(exp(-2*x), x, s)
MellinTransform(gamma(s)/2**s, (0, oo))
>>> mellin_transform(sin(x)/x, x, s)
MellinTransform(2**s*sqrt(pi)*gamma(s/2)/(4*gamma(3/2 - s/2)), (0, 2))
>>> mellin_transform(besselj(Integer(0), 3*x)/(x**2 + 4), x, s) is None
True

References
==========

.. [Marichev] O. I. Marichev, *Handbook of integral transforms of higher
   transcendental functions: theory and algorithmic tables*, Ellis
   Horwood, 1983.
.. [Adamchik] V. S. Adamchik, O. I. Marichev, *The algorithm for
   calculating integrals of hypergeometric type functions and its
   realization in REDUCE system*, ISSAC 1990, pp. 212-224.
.. [Erdelyi] A. Erdélyi, W. Magnus, F. Oberhettinger, F. G. Tricomi,
   *Tables of integral transforms*, vol. I, McGraw-Hill, 1954, chapter VI.
.. [PBM] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, *Integrals and
   series*, vol. 3: More special functions, Gordon and Breach, 1990,
   chapter 8.4.
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras.core.parameters import evaluating
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import DefinedFunction, expand
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanLike, BooleanTrue, and_, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational, oo, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import abs_ as Abs, arg as arg_, re
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Asinh, Cosh, Sinh
from sympy_extras.functions.elementary.miscellaneous import max_ as Max, min_ as Min
from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Atan, Cos, Sin
from sympy_extras.functions.special.bessel import AiryAi, AiryAiPrime, BesselI, BesselJ, BesselK, BesselY, SphericalJ
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.functions.special.error_functions import (CiNode, EiNode, Erf, Erfc, Expint, FresnelC, FresnelS,
                                                            SiNode)
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
from sympy_extras.functions.special.gamma_functions import LowerGamma, UpperGamma, gamma, polygamma
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.functions.special.zeta_functions import PolyLog, dirichlet_eta, lerchphi, zeta
from sympy_extras.sets.sets import Reals
from sympy_extras.simplify.signsimp import signsimp

__all__ = ['GammaFactor', 'GammaQuotient', 'MellinTransform', 'Kernel', 'mellin_kernel',
           'mellin_transform', 'monomial', 'KERNELS', 'Match', 'Product', 'decompose_integrand', 'poles_separated']

#: `\\Gamma(\\text{shift} + \\text{scale} \\cdot s)`
GammaFactor = tuple[Expr, Rational]

#: the variable of the ``extra`` factor of a quotient
_S = Dummy('s')


def _gamma_product(factors: Sequence[GammaFactor], s: Expr) -> Expr:
    result: Expr = S.One
    for shift, scale in factors:
        result = result * gamma(shift + scale * s)
    return result


def _replaced(e: Expr, old: Symbol, new: Expr) -> Expr:
    """``e`` with ``old`` replaced by ``new``, evaluated (SymPy's ``xreplace``)."""
    return as_expr(e._xreplace_evaluated({old: new}))


def _replaced_boolean(b: Boolean, old: Symbol, new: Expr) -> Boolean:
    return to_boolean(b._xreplace_evaluated({old: new}))


class GammaQuotient:
    """A function of ``s`` of the form

    .. math::

        C \\prod_k \\rho_k^{c_k s}\\, E(s)
        \\frac{\\prod_i \\Gamma(a_i + b_i s)}{\\prod_j \\Gamma(c_j + d_j s)},

    holding in the strip ``lower < Re s < upper`` under ``condition``.

    ``E(s)`` (``extra``) is a factor which is not a gamma quotient (a zeta
    function, a power of ``s``) allowed for the transforms which are used
    alone; a quotient with such a factor cannot be turned into a
    G-function.

    Examples
    ========

    >>> from sympy_extras.core import S, symbols
    >>> from sympy_extras.integrals.mellin import GammaQuotient
    >>> s = symbols('s')
    >>> q = GammaQuotient(1, [(2, -1)], [(0, S.One)], [], 0)
    >>> q.as_expr(s)
    gamma(s)/2**s
    >>> q.compose(1, -2).as_expr(s)
    2**(2*s)*gamma(1 - 2*s)/2
    >>> q.compose(1, -2).strip
    (-oo, 1/2)
    """

    __slots__ = ('constant', 'bases', 'numerator', 'denominator', 'lower', 'upper', 'condition', 'extra')

    def __init__(self, constant: ExprLike, bases: Sequence[tuple[ExprLike, ExprLike]],
                 numerator: Sequence[tuple[ExprLike, ExprLike]],
                 denominator: Sequence[tuple[ExprLike, ExprLike]],
                 lower: ExprLike = -oo, upper: ExprLike = oo, condition: BooleanLike = True,
                 extra: ExprLike = 1) -> None:
        self.constant: Final[Expr] = to_expr(constant)
        self.bases: Final[tuple[tuple[Expr, Expr], ...]] = tuple(
            (to_expr(b), to_expr(c)) for b, c in bases if to_expr(c) != 0)
        self.numerator: Final[tuple[GammaFactor, ...]] = tuple(_factor(a, b) for a, b in numerator)
        self.denominator: Final[tuple[GammaFactor, ...]] = tuple(_factor(a, b) for a, b in denominator)
        self.lower: Final[Expr] = to_expr(lower)
        self.upper: Final[Expr] = to_expr(upper)
        self.condition: Final[Boolean] = to_boolean(condition)
        self.extra: Final[Expr] = to_expr(extra)

    @property
    def strip(self) -> tuple[Expr, Expr]:
        """The strip of convergence ``(lower, upper)``."""
        return (self.lower, self.upper)

    def __repr__(self) -> str:
        return "GammaQuotient(%s, %s)" % (self.as_expr(Symbol('s')), self.strip)

    def as_expr(self, s: ExprLike) -> Expr:
        """The value at ``s`` as an expression."""
        s_ = to_expr(s)
        result = self.constant * _replaced(self.extra, _S, s_)
        for base, coefficient in self.bases:
            result = result * base**(coefficient * s_)
        return result * _gamma_product(self.numerator, s_) / _gamma_product(self.denominator, s_)

    def scaled(self, factor: ExprLike) -> GammaQuotient:
        """The quotient multiplied by a constant."""
        return GammaQuotient(self.constant * to_expr(factor), self.bases, self.numerator,
                             self.denominator, self.lower, self.upper, self.condition, self.extra)

    def times(self, other: GammaQuotient) -> GammaQuotient:
        """The product of two quotients on the intersection of their strips."""
        return GammaQuotient(self.constant * other.constant, self.bases + other.bases,
                             self.numerator + other.numerator,
                             self.denominator + other.denominator,
                             _max(self.lower, other.lower), _min(self.upper, other.upper),
                             and_(self.condition, other.condition), self.extra * other.extra)

    def compose(self, p: ExprLike, q: ExprLike) -> GammaQuotient:
        """The quotient at ``p + q*s`` (``q`` a nonzero rational number)."""
        p_, q_ = to_expr(p), to_expr(q)
        if not isinstance(q_, Rational) or q_ == 0:
            raise ValueError("the scale must be a nonzero rational number, got %s" % (q_,))
        constant = self.constant
        bases: list[tuple[Expr, Expr]] = []
        for base, coefficient in self.bases:
            constant = constant * base**(coefficient * p_)
            bases.append((base, coefficient * q_))
        numerator = [(a + b * p_, b * q_) for a, b in self.numerator]
        denominator = [(a + b * p_, b * q_) for a, b in self.denominator]
        # the strip is one of Re s: it moves by the real part of p, and an
        # infinite end stays infinite (the bug: x**b*exp(-x) with a complex
        # b had the strip (-b, -b + oo), sympy/sympy#32173 MH10)
        shift = re(p_)

        def moved(end: Expr) -> Expr:
            if end == oo or end == -oo:
                return end if q_.p > 0 else -end
            return (end - shift) / q_
        if q_.p > 0:
            lower, upper = moved(self.lower), moved(self.upper)
        else:
            lower, upper = moved(self.upper), moved(self.lower)
        return GammaQuotient(constant, bases, numerator, denominator, lower, upper,
                             self.condition, _replaced(self.extra, _S, p_ + q_ * _S))

    def cancelled(self) -> GammaQuotient:
        """The quotient with the gamma factors common to the numerator and
        the denominator removed."""
        numerator = list(self.numerator)
        denominator: list[GammaFactor] = []
        for factor in self.denominator:
            if factor in numerator:
                numerator.remove(factor)
            else:
                denominator.append(factor)
        return GammaQuotient(self.constant, self.bases, numerator, denominator, self.lower,
                             self.upper, self.condition, self.extra)

    def strip_condition(self, s: ExprLike) -> Boolean:
        """The condition for ``s`` (a real number) to lie in the strip."""
        s_ = to_expr(s)
        parts: list[Boolean] = []
        if self.lower != -oo:
            parts.append(s_ > self.lower)
        if self.upper != oo:
            parts.append(s_ < self.upper)
        return and_(*parts)

    def is_gamma_quotient(self) -> bool:
        """Whether there is no ``extra`` factor."""
        return self.extra == 1


def poles_separated(quotient: GammaQuotient) -> Optional[bool]:
    """Whether the poles of every ``Gamma(a + b s)`` with ``b > 0`` lie
    to the left of the strip and those with ``b < 0`` to the right, as
    the Mellin–Barnes representation of a G-function requires: ``True``,
    ``False``, or ``None`` when a comparison with symbolic parameters is
    undecided. A transform of the table must satisfy it: a factor
    ``1/s`` is ``Gamma(s)/Gamma(1 + s)`` when the strip lies right of 0
    and ``-Gamma(-s)/Gamma(1 - s)`` when it lies left of it.

    >>> from sympy_extras.integrals.mellin import GammaQuotient, poles_separated
    >>> poles_separated(GammaQuotient(1, [], [(0, 1)], [(1, 1)], 0, 1))
    True
    >>> poles_separated(GammaQuotient(1, [], [(0, 1)], [(1, 1)], -1, 0))
    False
    """
    verdict: Optional[bool] = True
    for shift, scale in quotient.numerator:
        if scale == 0:
            continue
        # the rightmost pole of Gamma(shift + scale s) is at s = -shift/scale
        pole = -shift / scale
        if scale.p > 0:
            ok = _compare(pole, quotient.lower)
        else:
            ok = _compare(quotient.upper, pole)
        if ok is False:
            return False
        if ok is None:
            verdict = None
    return verdict


def _compare(a: Expr, b: Expr) -> Optional[bool]:
    """``a <= b``, ``None`` if undecided."""
    if b == oo or a == -oo:
        return True
    if b == -oo or a == oo:
        return False
    d = b - a
    if d.is_nonnegative:
        return True
    if d.is_negative:
        return False
    return None


def _factor(shift: ExprLike, scale: ExprLike) -> GammaFactor:
    scale_ = to_expr(scale)
    if not isinstance(scale_, Rational):
        raise ValueError("the coefficient of s in a gamma factor must be rational, got %s" % (scale_,))
    return (to_expr(shift), scale_)


def _max(a: Expr, b: Expr) -> Expr:
    if a == -oo:
        return b
    if b == -oo:
        return a
    return Max(a, b)


def _min(a: Expr, b: Expr) -> Expr:
    if a == oo:
        return b
    if b == oo:
        return a
    return Min(a, b)


class MellinTransform:
    """A Mellin transform: the transform as an expression in ``s``, its
    strip of convergence and the conditions on the parameters."""

    __slots__ = ('transform', 'strip', 'condition')

    def __init__(self, transform: Expr, strip: tuple[Expr, Expr], condition: Boolean = true) -> None:
        self.transform: Final[Expr] = transform
        self.strip: Final[tuple[Expr, Expr]] = strip
        self.condition: Final[Boolean] = condition

    def __repr__(self) -> str:
        if isinstance(self.condition, BooleanTrue):
            return "MellinTransform(%s, (%s, %s))" % (self.transform, self.strip[0], self.strip[1])
        return "MellinTransform(%s, (%s, %s), %s)" % (self.transform, self.strip[0], self.strip[1],
                                                       self.condition)


# ---------------------------------------------------------------------------
# The table

class Kernel:
    """One entry of the table: a function ``f(x)`` with its Mellin transform.

    Attributes
    ==========

    name : str
    quotient : GammaQuotient
        The transform of ``f(x)`` itself, in ``s``.
    parameters : tuple of Expr
        The parameters of the kernel (the order of a Bessel function).
    scale_condition : Boolean
        The condition on the scale ``beta`` (``|arg beta| < pi/2`` for
        ``exp(-beta*x)``) under which the transform of ``f(beta*x)`` is
        ``beta**(-s)`` times the transform of ``f(x)``; written with the
        symbol :data:`BETA`.
    parity : int
        ``1`` for an even function, ``-1`` for an odd one, ``0`` otherwise:
        ``f(beta x) = f(|beta| x)`` or ``sign(beta) f(|beta| x)`` for a real
        ``beta``, so that a real scale of unknown sign is allowed.
    """

    __slots__ = ('name', 'quotient', 'parameters', 'scale_condition', 'parity')

    def __init__(self, name: str, quotient: GammaQuotient, parameters: Sequence[Expr] = (),
                 scale_condition: BooleanLike = True, parity: int = 0) -> None:
        self.name: Final[str] = name
        self.quotient: Final[GammaQuotient] = quotient
        self.parameters: Final[tuple[Expr, ...]] = tuple(parameters)
        self.scale_condition: Final[Boolean] = to_boolean(scale_condition)
        self.parity: Final[int] = parity

    def __repr__(self) -> str:
        return "Kernel(%s)" % self.name


#: the scale of the argument in the scale conditions of the kernels
BETA = Dummy('beta')

_HALF = S.Half
_ONE = S.One


def _positive_real(b: Expr) -> Boolean:
    return b > 0


def _right_half_plane(b: Expr) -> Boolean:
    """``Re b > 0`` written as the argument condition (the condition an
    inequality on a real parameter reduces to)."""
    return Abs(arg_(b)) < pi / 2


def _cut_plane(b: Expr) -> Boolean:
    """``b`` off the negative real axis."""
    return Abs(arg_(b)) < pi


def _exp_kernel() -> Kernel:
    # e^{-x}: Gamma(s), Re s > 0
    return Kernel('exp', GammaQuotient(1, [], [(0, 1)], [], 0, oo), (), _right_half_plane(BETA))


def _exp_minus_one_kernel() -> Kernel:
    # e^{-x} - 1: Gamma(s) = -Gamma(1 + s) Gamma(-s) / Gamma(1 - s), -1 < Re s < 0
    # (the analytic continuation; the pole at 0 lies to the right of the strip)
    return Kernel('exp - 1', GammaQuotient(-1, [], [(1, 1), (0, -1)], [(1, -1)], -1, 0), (), _right_half_plane(BETA))


def _power_kernel(a: Expr) -> Kernel:
    # (1 + x)^{-a}: Gamma(s) Gamma(a - s) / Gamma(a), 0 < Re s < Re a
    return Kernel('(1 + x)**(-a)', GammaQuotient(1, [], [(0, 1), (a, -1)], [(a, 0)], 0, a), (a,),
                  _cut_plane(BETA))


#: the name of the Beta kernel on (0, 1)
BETA_LOWER = '(1 - x)**(b - 1) theta(1 - x)'


def _beta_kernel(b: Expr) -> Kernel:
    # (1 - x)^{b-1} on (0, 1): Gamma(s) Gamma(b) / Gamma(s + b), Re s > 0, Re b > 0
    return Kernel(BETA_LOWER,
                  GammaQuotient(1, [], [(0, 1), (b, 0)], [(b, 1)], 0, oo, b > 0), (b,),
                  _positive_real(BETA))


def _beta_upper_kernel(b: Expr) -> Kernel:
    # (x - 1)^{b-1} on (1, oo): Gamma(b) Gamma(1 - b - s) / Gamma(1 - s), Re s < 1 - Re b
    return Kernel('(x - 1)**(b - 1) theta(x - 1)',
                  GammaQuotient(1, [], [(b, 0), (1 - b, -1)], [(1, -1)], -oo, 1 - b, b > 0), (b,),
                  _positive_real(BETA))


def _log1p_kernel() -> Kernel:
    # log(1 + x): pi / (s sin(pi s)) = Gamma(1 + s) Gamma(-s)^2 / Gamma(1 - s), -1 < Re s < 0
    # (the poles at 0, 1, 2, ... to the right, at -1, -2, ... to the left)
    return Kernel('log(1 + x)', GammaQuotient(1, [], [(1, 1), (0, -1), (0, -1)], [(1, -1)], -1, 0), (),
                  _cut_plane(BETA))


def _sin_kernel() -> Kernel:
    # sin x: Gamma(s) sin(pi s / 2) = sqrt(pi) 2^{s-1} Gamma((1 + s)/2) / Gamma(1 - s/2), -1 < Re s < 1
    return Kernel('sin', GammaQuotient(sqrt(pi) / 2, [(2, 1)], [(_HALF, _HALF)], [(1, -_HALF)], -1, 1),
                  (), _positive_real(BETA), -1)


def _sin_minus_x_kernel() -> Kernel:
    # sin x - x: Gamma(s) sin(pi s/2) in -3 < Re s < -1, with the pole at -1 to the right:
    # -sqrt(pi) 2^(s-1) Gamma(3/2 + s/2) Gamma(-1/2 - s/2) / (Gamma(1 - s/2) Gamma(1/2 - s/2))
    return Kernel('sin - x', GammaQuotient(-sqrt(pi) / 2, [(2, 1)], [(Rational(3, 2), _HALF), (-_HALF, -_HALF)],
                                            [(1, -_HALF), (_HALF, -_HALF)], -3, -1),
                  (), _positive_real(BETA), -1)


def _cos_kernel() -> Kernel:
    # cos x: Gamma(s) cos(pi s / 2) = sqrt(pi) 2^{s-1} Gamma(s/2) / Gamma(1/2 - s/2), 0 < Re s < 1
    return Kernel('cos', GammaQuotient(sqrt(pi) / 2, [(2, 1)], [(0, _HALF)], [(_HALF, -_HALF)], 0, 1),
                  (), _positive_real(BETA), 1)


def _cos_minus_one_kernel() -> Kernel:
    # cos x - 1: Gamma(s) cos(pi s/2) in -2 < Re s < 0, with the pole at 0 to the right:
    # -sqrt(pi) 2^(s-1) Gamma(1 + s/2) Gamma(-s/2) / (Gamma(1 - s/2) Gamma(1/2 - s/2))
    return Kernel('cos - 1', GammaQuotient(-sqrt(pi) / 2, [(2, 1)], [(1, _HALF), (0, -_HALF)],
                                            [(1, -_HALF), (_HALF, -_HALF)], -2, 0),
                  (), _positive_real(BETA), 1)


def _atan_kernel() -> Kernel:
    # atan x: -pi / (2 s cos(pi s/2)) = Gamma(-s) Gamma(1/2 + s/2) Gamma(1/2 - s/2) / (2 Gamma(1 - s)),
    # -1 < Re s < 0 (the pole at 0 to the right of the strip)
    return Kernel('atan', GammaQuotient(_HALF, [], [(0, -1), (_HALF, _HALF), (_HALF, -_HALF)], [(1, -1)], -1, 0),
                  (), _positive_real(BETA), -1)


def _atan_minus_kernel() -> Kernel:
    # atan x - pi/2: the same quotient in 0 < Re s < 1
    return Kernel('atan - pi/2', GammaQuotient(-_HALF, [], [(0, 1), (_HALF, _HALF), (_HALF, -_HALF)], [(1, 1)], 0, 1),
                  (), _positive_real(BETA))


def _erfc_kernel() -> Kernel:
    # erfc x: Gamma((1 + s)/2) / (sqrt(pi) s), Re s > 0
    return Kernel('erfc', GammaQuotient(1 / sqrt(pi), [], [(_HALF, _HALF), (0, 1)], [(1, 1)], 0, oo), (),
                  _positive_real(BETA))


def _erf_kernel() -> Kernel:
    # erf x: -Gamma((1 + s)/2) / (sqrt(pi) s) = Gamma((1 + s)/2) Gamma(-s) / (sqrt(pi) Gamma(1 - s)),
    # -1 < Re s < 0
    return Kernel('erf', GammaQuotient(1 / sqrt(pi), [], [(_HALF, _HALF), (0, -1)], [(1, -1)], -1, 0), (),
                  _positive_real(BETA), -1)


def _e1_kernel() -> Kernel:
    # E_1(x) = -Ei(-x): Gamma(s) / s, Re s > 0
    return Kernel('E1', GammaQuotient(1, [], [(0, 1), (0, 1)], [(1, 1)], 0, oo), (), _right_half_plane(BETA))


def _expint_kernel(n: Expr) -> Kernel:
    # E_n(x): Gamma(s) / (s + n - 1), Re s > 0 (n not a nonpositive integer... Re s > max(0, 1 - Re n))
    return Kernel('expint', GammaQuotient(1, [], [(0, 1), (n - 1, 1)], [(n, 1)], Max(0, 1 - n), oo), (n,),
                  _right_half_plane(BETA))


def _hyper1f1_kernel(a: Expr, b: Expr) -> Kernel:
    # 1F1(a; b; -x): Gamma(b) Gamma(s) Gamma(a - s) / (Gamma(a) Gamma(b - s)), 0 < Re s < Re a
    # ([Marichev]_ table, the transform of Kummer's function of a negative
    # argument; the decay (beta x)**(-a) at infinity needs Re beta > 0)
    return Kernel('hyper1f1', GammaQuotient(gamma(b) / gamma(a), [], [(0, 1), (a, -1)], [(b, -1)], 0, a), (a, b),
                  _right_half_plane(BETA))


def _besselj_kernel(nu: Expr) -> Kernel:
    # J_nu(x): 2^{s-1} Gamma((nu + s)/2) / Gamma(1 + (nu - s)/2), -Re nu < Re s < 3/2
    return Kernel('besselj', GammaQuotient(_HALF, [(2, 1)], [(nu / 2, _HALF)], [(1 + nu / 2, -_HALF)], -nu, Rational(3, 2)),
                  (nu,), _positive_real(BETA))


def _bessely_kernel(nu: Expr) -> Kernel:
    # Y_nu(x): -2^{s-1} Gamma((s + nu)/2) Gamma((s - nu)/2) cos(pi (s - nu)/2) / pi, |Re nu| < Re s < 3/2
    # cos(pi (s - nu)/2) = pi / (Gamma(1/2 + (s - nu)/2) Gamma(1/2 - (s - nu)/2))
    return Kernel('bessely', GammaQuotient(-_HALF, [(2, 1)], [(nu / 2, _HALF), (-nu / 2, _HALF)],
                                            [(_HALF - nu / 2, _HALF), (_HALF + nu / 2, -_HALF)], Abs(nu), Rational(3, 2)),
                  (nu,), _positive_real(BETA))


def _besselk_kernel(nu: Expr) -> Kernel:
    # K_nu(x): 2^{s-2} Gamma((s - nu)/2) Gamma((s + nu)/2), Re s > |Re nu|
    return Kernel('besselk', GammaQuotient(Rational(1, 4), [(2, 1)], [(-nu / 2, _HALF), (nu / 2, _HALF)], [], Abs(nu), oo),
                  (nu,), _right_half_plane(BETA))


def _exp_besseli_kernel(nu: Expr) -> Kernel:
    # e^{-x} I_nu(x): Gamma(s + nu) Gamma(1/2 - s) / (2^s sqrt(pi) Gamma(1 + nu - s)), -Re nu < Re s < 1/2
    return Kernel('exp(-x)*besseli', GammaQuotient(1 / sqrt(pi), [(_HALF, 1)], [(nu, 1), (_HALF, -1)], [(1 + nu, -1)], -nu, _HALF),
                  (nu,), _positive_real(BETA))


def _airyai_kernel() -> Kernel:
    # Ai(x): 3^{(2s - 7)/6} Gamma(s/3) Gamma((s + 1)/3) / (2 pi), Re s > 0 (Mathematica; DLMF 9.10.17
    # after the multiplication formula)
    return Kernel('airyai', GammaQuotient(Integer(3)**Rational(-7, 6) / (2 * pi), [(3, Rational(2, 3))],
                                          [(0, Rational(1, 3)), (Rational(1, 3), Rational(1, 3))], [], 0, oo),
                  (), _positive_real(BETA))


def _polylog_kernel(n: Integer) -> Kernel:
    # Li_n(-x): (-1)^n pi / (s^n sin(pi s)) = -Gamma(1 + s) Gamma(-s)^(n + 1) / Gamma(1 - s)^n, -1 < Re s < 0
    # (n = 1 is -log(1 + x); the poles at 0, 1, ... to the right, at -1, -2, ... to the left; the transform
    # is negative on the strip for every n, checked against quadrature for n = 1, 2, 3)
    count = n.p
    numerator: list[tuple[ExprLike, ExprLike]] = [(1, 1)]
    numerator.extend([(0, -1)] * (count + 1))
    denominator: list[tuple[ExprLike, ExprLike]] = [(1, -1)] * count
    return Kernel('polylog(n, -x)', GammaQuotient(S.NegativeOne, [], numerator, denominator, -1, 0),
                  (n,), _cut_plane(BETA))


def _fresnels_kernel() -> Kernel:
    # S(x): -(pi/2)^{-(1 + s)/2} Gamma((3 + s)/2) sin(pi (1 + s)/4) / (s (1 + s)) (Mathematica), taken in
    # -1 < Re s < 0: sin(pi (1 + s)/4) = pi / (Gamma((1 + s)/4) Gamma((3 - s)/4)) and
    # 1/(s (1 + s)) = -Gamma(-s) Gamma(1 + s) / (Gamma(1 - s) Gamma(2 + s))
    return Kernel('fresnels', GammaQuotient(sqrt(2 * pi), [(pi / 2, -_HALF)],
                                            [(Rational(3, 2), _HALF), (0, -1), (1, 1)],
                                            [(Rational(1, 4), Rational(1, 4)), (Rational(3, 4), -Rational(1, 4)),
                                             (1, -1), (2, 1)], -1, 0),
                  (), _positive_real(BETA), -1)


def _fresnelc_kernel() -> Kernel:
    # C(x): -(pi/2)^{-(1 + s)/2} Gamma((3 + s)/2) cos(pi (1 + s)/4) / (s (1 + s)), -1 < Re s < 0
    # (Mathematica); cos(pi (1 + s)/4) = pi / (Gamma((3 + s)/4) Gamma((1 - s)/4))
    return Kernel('fresnelc', GammaQuotient(sqrt(2 * pi), [(pi / 2, -_HALF)],
                                            [(Rational(3, 2), _HALF), (0, -1), (1, 1)],
                                            [(Rational(3, 4), Rational(1, 4)), (Rational(1, 4), -Rational(1, 4)),
                                             (1, -1), (2, 1)], -1, 0),
                  (), _positive_real(BETA), -1)


def _bessel_product_kernel(kind: str, mu: Expr, nu: Expr) -> Kernel:
    """The kernel of a product of two Bessel functions of the same
    argument (Mathematica's ``MellinTransform``, checked against
    quadrature): ``'JJ'`` for ``J_mu J_nu``, ``'KK'`` for ``K_mu K_nu``,
    ``'IK'`` for ``I_mu K_nu``, ``'JY'`` for ``J_nu Y_nu`` and ``'JK'`` for
    ``J_nu K_nu`` (the last two with equal orders)."""
    if kind == 'JJ':
        # 2^{s-1} Gamma(1 - s) Gamma((mu + nu + s)/2)
        #   / (Gamma(1 + (mu - nu - s)/2) Gamma(1 + (nu - mu - s)/2) Gamma(1 + (mu + nu - s)/2)),
        # -Re(mu + nu) < Re s < 1
        return Kernel('besselj*besselj', GammaQuotient(
            _HALF, [(2, 1)], [(1, -1), ((mu + nu) / 2, _HALF)],
            [(1 + (mu - nu) / 2, -_HALF), (1 + (nu - mu) / 2, -_HALF), (1 + (mu + nu) / 2, -_HALF)],
            -(mu + nu), 1), (mu, nu), _positive_real(BETA))
    if kind == 'KK':
        # 2^{s-3} Gamma((s - mu - nu)/2) Gamma((s + mu - nu)/2) Gamma((s - mu + nu)/2) Gamma((s + mu + nu)/2)
        #   / Gamma(s), Re s > |Re(mu - nu)|, |Re(mu + nu)|
        return Kernel('besselk*besselk', GammaQuotient(
            Rational(1, 8), [(2, 1)],
            [(-(mu + nu) / 2, _HALF), ((mu - nu) / 2, _HALF), ((nu - mu) / 2, _HALF), ((mu + nu) / 2, _HALF)],
            [(0, 1)], _max(Abs(mu - nu), Abs(mu + nu)), oo), (mu, nu), _right_half_plane(BETA))
    if kind == 'IK':
        # 2^{s-2} Gamma(1 - s) Gamma((mu - nu + s)/2) Gamma((mu + nu + s)/2)
        #   / (Gamma(1 + (mu - nu - s)/2) Gamma(1 + (mu + nu - s)/2)), -Re(mu -+ nu) < Re s < 1
        return Kernel('besseli*besselk', GammaQuotient(
            Rational(1, 4), [(2, 1)], [(1, -1), ((mu - nu) / 2, _HALF), ((mu + nu) / 2, _HALF)],
            [(1 + (mu - nu) / 2, -_HALF), (1 + (mu + nu) / 2, -_HALF)],
            _max(nu - mu, -(mu + nu)), 1), (mu, nu), _positive_real(BETA))
    if kind == 'JY':
        # -Gamma(nu + s/2) Gamma(s/2) / (2 sqrt(pi) Gamma(1 + nu - s/2) Gamma(1/2 + s/2)), -2 min(0, Re nu) < Re s < 2
        return Kernel('besselj*bessely', GammaQuotient(
            -1 / (2 * sqrt(pi)), [], [(nu, _HALF), (0, _HALF)], [(1 + nu, -_HALF), (_HALF, _HALF)],
            _max(S.Zero, -2 * nu), 2), (nu,), _positive_real(BETA))
    # 'JK': 2^{s-3} Gamma(nu/2 + s/4) Gamma(s/2) / Gamma(1 + nu/2 - s/4), Re s > 0, -2 Re nu
    return Kernel('besselj*besselk', GammaQuotient(
        Rational(1, 8), [(2, 1)], [(nu / 2, Rational(1, 4)), (0, _HALF)], [(1 + nu / 2, -Rational(1, 4))],
        _max(S.Zero, -2 * nu), oo), (nu,), _positive_real(BETA))


def _erfc_exp_kernel() -> Kernel:
    # erfc(x) e^{x^2}: Gamma(s) Gamma((1 - s)/2) / (2^s sqrt(pi)), 0 < Re s < 1 (Mathematica)
    return Kernel('erfc(x)*exp(x**2)', GammaQuotient(1 / sqrt(pi), [(_HALF, 1)], [(0, 1), (_HALF, -_HALF)], [], 0, 1),
                  (), _positive_real(BETA))


def _si_kernel() -> Kernel:
    # Si(x): -Gamma(s) sin(pi s/2) / s, -1 < Re s < 0, with the double pole at 0 to the right:
    # -pi Gamma(1 + s) Gamma(-s)^2 / (Gamma(s/2) Gamma(1 - s/2) Gamma(1 - s)^2)
    return Kernel('Si', GammaQuotient(-pi, [], [(1, 1), (0, -1), (0, -1)],
                                       [(0, _HALF), (1, -_HALF), (1, -1), (1, -1)], -1, 0),
                  (), _positive_real(BETA), -1)


def _si_minus_kernel() -> Kernel:
    # Si(x) - pi/2: the same quotient in 0 < Re s < 1
    return Kernel('Si - pi/2', GammaQuotient(-sqrt(pi) / 2, [(2, 1)], [(_HALF, _HALF), (0, 1)], [(1, -_HALF), (1, 1)], 0, 1),
                  (), _positive_real(BETA))


def _ci_kernel() -> Kernel:
    # Ci(x): -Gamma(s) cos(pi s/2) / s, 0 < Re s < 1
    return Kernel('Ci', GammaQuotient(-sqrt(pi) / 2, [(2, 1)], [(0, _HALF), (0, 1)], [(_HALF, -_HALF), (1, 1)], 0, 1),
                  (), _positive_real(BETA))


def _theta_lower_kernel() -> Kernel:
    # theta(1 - x): 1/s = Gamma(s) / Gamma(1 + s), Re s > 0
    return Kernel('theta(1 - x)', GammaQuotient(1, [], [(0, 1)], [(1, 1)], 0, oo), (), _positive_real(BETA))


def _theta_upper_kernel() -> Kernel:
    # theta(x - 1): -1/s = Gamma(-s) / Gamma(1 - s), Re s < 0
    return Kernel('theta(x - 1)', GammaQuotient(1, [], [(0, -1)], [(1, -1)], -oo, 0), (), _positive_real(BETA))


def _log_power_lower_kernel(k: Expr) -> Kernel:
    # (-log x)^k theta(1 - x): Gamma(k + 1) s^{-k-1}, Re s > 0, Re k > -1
    return Kernel('(-log(x))**k theta(1 - x)',
                  GammaQuotient(1, [], [(k + 1, 0)], [], 0, oo, k > -1, _S**(-k - 1)), (k,), _positive_real(BETA))


def _log_one_minus_kernel() -> Kernel:
    # log(1 - x) on (0, 1): -(psi(1 + s) + EulerGamma)/s, Re s > 0 (Erdelyi 6.6 (7))
    return Kernel('log(1 - x) theta(1 - x)',
                  GammaQuotient(-1, [], [], [], 0, oo, True, (polygamma(0, _S + 1) + S.EulerGamma) / _S), (),
                  _positive_real(BETA))


def _bose_kernel() -> Kernel:
    # 1/(e^x - 1): Gamma(s) zeta(s), Re s > 1
    return Kernel('1/(exp(x) - 1)', GammaQuotient(1, [], [(0, 1)], [], 1, oo, True, zeta(_S)), (), _positive_real(BETA))


def _fermi_kernel() -> Kernel:
    # 1/(e^x + 1): (1 - 2^{1-s}) Gamma(s) zeta(s) = Gamma(s) eta(s) (Dirichlet's eta, entire), Re s > 0
    return Kernel('1/(exp(x) + 1)', GammaQuotient(1, [], [(0, 1)], [], 0, oo, True, dirichlet_eta(_S)), (),
                  _positive_real(BETA))


def _csch_kernel() -> Kernel:
    # 1/sinh x: 2 (1 - 2^{-s}) Gamma(s) zeta(s), Re s > 1
    return Kernel('1/sinh(x)', GammaQuotient(2, [], [(0, 1)], [], 1, oo, True, (1 - Integer(2)**(-_S)) * zeta(_S)), (),
                  _positive_real(BETA), -1)


def _sech_kernel() -> Kernel:
    # 1/cosh x: 2 Gamma(s) beta(s) with Dirichlet's beta(s) = 2^{-s} Phi(-1, s, 1/2) (Lerch's transcendent,
    # entire in s), Re s > 0
    return Kernel('1/cosh(x)', GammaQuotient(2, [], [(0, 1)], [], 0, oo, True,
                                             Integer(2)**(-_S) * lerchphi(-1, _S, S.Half)), (),
                  _positive_real(BETA), 1)


def _csch_squared_kernel() -> Kernel:
    # 1/sinh(x)**2 = 4 sum_k k e^{-2 k x}: 4 Gamma(s) sum_k k (2 k)^{-s} = 2^{2-s} Gamma(s) zeta(s - 1), Re s > 2
    return Kernel('1/sinh(x)**2', GammaQuotient(4, [(2, -1)], [(0, 1)], [], 2, oo, True, zeta(_S - 1)), (),
                  _positive_real(BETA), 1)


def _sech_squared_kernel() -> Kernel:
    # 1/cosh(x)**2 = 4 sum_k (-1)**(k + 1) k e^{-2 k x}: 2^{2-s} Gamma(s) eta(s - 1) (Dirichlet's eta, entire),
    # Re s > 0 (sympy/sympy#6875: x**2/cosh(x)**2 over (0, oo) is pi**2/12)
    return Kernel('1/cosh(x)**2', GammaQuotient(4, [(2, -1)], [(0, 1)], [], 0, oo, True, dirichlet_eta(_S - 1)), (),
                  _positive_real(BETA), 1)


def _shifted_root_kernel(a: Expr, sign: int) -> Kernel:
    # (sqrt(1 + x) + 1)**a/sqrt(1 + x):
    #     2**(a + 2 s) Gamma(s) Gamma(1 - a - 2 s) / Gamma(1 - a - s), 0 < Re s < (1 - Re a)/2
    # (sqrt(1 + x) - 1)**a/sqrt(1 + x):
    #     2**(a + 2 s) Gamma(a + s) Gamma(1 - a - 2 s) / Gamma(1 - s), -Re a < Re s < (1 - Re a)/2
    # by x = sinh(2 v)**2, sqrt(1 + x) -+ 1 = 2 sinh(v)**2 or 2 cosh(v)**2: the
    # integrals 2**(a + 2 s + 1) Integral(sinh(v)**(2 s + 2 a - 1) cosh(v)**(2 s - 1), (v, 0, oo))
    # and the same with sinh and cosh exchanged in the power 2 a, which are
    # Beta functions (Gradshteyn-Ryzhik 3.512.2). Both are positive for
    # real a and s: SymPy's expected transform of the second carried a
    # factor (-1)**(a + 1) (sympy/sympy#31275 V137)
    if sign > 0:
        return Kernel('(sqrt(1 + x) + 1)**a/sqrt(1 + x)',
                      GammaQuotient(Integer(2)**a, [(2, 2)], [(0, 1), (1 - a, -2)], [(1 - a, -1)], 0, (1 - a) / 2),
                      (a,), _positive_real(BETA))
    return Kernel('(sqrt(1 + x) - 1)**a/sqrt(1 + x)',
                  GammaQuotient(Integer(2)**a, [(2, 2)], [(a, 1), (1 - a, -2)], [(1, -1)], -a, (1 - a) / 2),
                  (a,), _positive_real(BETA))


def _acot_kernel() -> Kernel:
    # acot x = pi/2 - atan x for x > 0: pi / (2 s cos(pi s/2)), 0 < Re s < 1 (the negative of 'atan - pi/2')
    return Kernel('acot', GammaQuotient(_HALF, [], [(0, 1), (_HALF, _HALF), (_HALF, -_HALF)], [(1, 1)], 0, 1),
                  (), _right_half_plane(BETA), -1)


def _asinh_kernel() -> Kernel:
    # asinh x = (1/(2 sqrt(pi))) G^{1,2}_{2,2}(x**2 | 1, 1; 1/2, 0):
    # Gamma((1 + s)/2) Gamma(-s/2)**2 / (4 sqrt(pi) Gamma(1 - s/2)) = -Gamma((1 + s)/2) Gamma(-s/2) / (2 sqrt(pi) s),
    # -1 < Re s < 0 (the double pole at 0 to the right)
    return Kernel('asinh', GammaQuotient(1 / (4 * sqrt(pi)), [], [(_HALF, _HALF), (0, -_HALF), (0, -_HALF)],
                                         [(1, -_HALF)], -1, 0),
                  (), _right_half_plane(BETA), -1)


def _acosh_upper_kernel() -> Kernel:
    # acosh(x) theta(x - 1) = (sqrt(pi)/2) G^{0,2}_{2,2}(x**2 | 1, 1; ; 0, 1/2):
    # sqrt(pi) Gamma(-s/2)**2 / (4 Gamma(1 - s/2) Gamma((1 - s)/2)), Re s < 0
    return Kernel('acosh theta(x - 1)', GammaQuotient(sqrt(pi) / 4, [], [(0, -_HALF), (0, -_HALF)],
                                                      [(1, -_HALF), (_HALF, -_HALF)], -oo, 0),
                  (), _positive_real(BETA))


def _acos_lower_kernel() -> Kernel:
    # acos(x) theta(1 - x) = (sqrt(pi)/2) G^{2,0}_{2,2}(x**2 | 1, 1; 0, 1/2):
    # sqrt(pi) Gamma(s/2) Gamma((1 + s)/2) / (4 Gamma(1 + s/2)**2), Re s > 0
    return Kernel('acos theta(1 - x)', GammaQuotient(sqrt(pi) / 4, [], [(0, _HALF), (_HALF, _HALF)],
                                                     [(1, _HALF), (1, _HALF)], 0, oo),
                  (), _positive_real(BETA))


def _airyai_prime_kernel() -> Kernel:
    # Ai'(x) = -3**(1/6) G^{2,0}_{0,2}(x**3/9 | 0, 2/3) / (2 pi): -3^{(2s - 5)/6} Gamma(s/3) Gamma((s + 2)/3) / (2 pi),
    # Re s > 0 (DLMF 9.10.17 differentiated: -(s - 1) times the transform of Ai at s - 1)
    return Kernel('airyaiprime', GammaQuotient(-Integer(3)**Rational(-5, 6) / (2 * pi), [(3, Rational(2, 3))],
                                               [(0, Rational(1, 3)), (Rational(2, 3), Rational(1, 3))], [], 0, oo),
                  (), _positive_real(BETA))


def _uppergamma_kernel(a: Expr) -> Kernel:
    # Gamma(a, x): Gamma(s + a) / s = Gamma(a + s) Gamma(s) / Gamma(1 + s), Re s > max(0, -Re a) (DLMF 8.14.4)
    return Kernel('uppergamma', GammaQuotient(1, [], [(a, 1), (0, 1)], [(1, 1)], _max(S.Zero, -a), oo), (a,),
                  _right_half_plane(BETA))


def _lowergamma_kernel(a: Expr) -> Kernel:
    # gamma(a, x): -Gamma(s + a) / s = Gamma(a + s) Gamma(-s) / Gamma(1 - s), -Re a < Re s < 0 (DLMF 8.14.1)
    return Kernel('lowergamma', GammaQuotient(1, [], [(a, 1), (0, -1)], [(1, -1)], -a, 0, a > 0), (a,),
                  _right_half_plane(BETA))


def _spherical_j_kernel(nu: Expr) -> Kernel:
    # j_nu(x) = sqrt(pi/(2 x)) J_{nu+1/2}(x): sqrt(pi) 2^{s-2} Gamma((nu + s)/2) / Gamma((nu + 3 - s)/2),
    # -Re nu < Re s < 2 (the transform of J_{nu+1/2} at s - 1/2)
    return Kernel('jn', GammaQuotient(sqrt(pi) / 4, [(2, 1)], [(nu / 2, _HALF)], [((nu + 3) / 2, -_HALF)], -nu, 2),
                  (nu,), _positive_real(BETA))


def _elliptic_k_negative_kernel() -> Kernel:
    # K(-x) = G^{1,2}_{2,2}(x | 1/2, 1/2; 0, 0)/2: Gamma(s) Gamma(1/2 - s)**2 / (2 Gamma(1 - s)), 0 < Re s < 1/2
    return Kernel('elliptic_k(-x)', GammaQuotient(_HALF, [], [(0, 1), (_HALF, -1), (_HALF, -1)], [(1, -1)], 0, _HALF),
                  (), _positive_real(BETA))


def _elliptic_k_lower_kernel() -> Kernel:
    # K(1 - x) theta(1 - x): pi Gamma(s)**2 / (2 Gamma(s + 1/2)**2), Re s > 0 (Gauss's sum of the integrated series)
    return Kernel('elliptic_k(1 - x) theta(1 - x)', GammaQuotient(pi / 2, [], [(0, 1), (0, 1)], [(_HALF, 1), (_HALF, 1)],
                                                                  0, oo),
                  (), _positive_real(BETA))


def _elliptic_e_lower_kernel() -> Kernel:
    # E(1 - x) theta(1 - x): pi Gamma(s) Gamma(s + 1) / (2 Gamma(s + 1/2) Gamma(s + 3/2)), Re s > 0
    return Kernel('elliptic_e(1 - x) theta(1 - x)', GammaQuotient(pi / 2, [], [(0, 1), (1, 1)],
                                                                  [(_HALF, 1), (Rational(3, 2), 1)], 0, oo),
                  (), _positive_real(BETA))


def _si_ci_cosine_kernel() -> Kernel:
    # Si(x) cos(x) - Ci(x) sin(x) = (pi/2) cos(x) - f(x), f the auxiliary function of the sine and cosine
    # integrals (AS 5.2.6, 5.2.12: f(x) = Integral(exp(-x t)/(1 + t**2), (t, 0, oo)), whose transform is
    # pi Gamma(s)/(2 cos(pi s/2))): (pi/2) Gamma(s) (cos(pi s/2) - 1/cos(pi s/2))
    # = -pi**(3/2) 2**s Gamma(1/2 + s/2)**2 Gamma(1/2 - s/2) / (4 Gamma(s/2) Gamma(1 - s/2)**2), -1 < Re s < 1
    # (x log(x) at 0, (pi/2) cos(x) at infinity; integration round 32, task MG1)
    return Kernel('Si*cos - Ci*sin', GammaQuotient(-pi**Rational(3, 2) / 4, [(2, 1)],
                                                    [(_HALF, _HALF), (_HALF, _HALF), (_HALF, -_HALF)],
                                                    [(0, _HALF), (1, -_HALF), (1, -_HALF)], -1, 1),
                  (), _positive_real(BETA))


def _si_ci_sine_kernel() -> Kernel:
    # Si(x) sin(x) + Ci(x) cos(x) = (pi/2) sin(x) - g(x) (AS 5.2.7, 5.2.13: g(x) = Integral(t exp(-x t)/(1 + t**2),
    # (t, 0, oo)), of transform pi Gamma(s)/(2 sin(pi s/2))): (pi/2) Gamma(s) (sin(pi s/2) - 1/sin(pi s/2))
    # = -pi**(3/2) 2**s Gamma(s/2)**2 Gamma(1 - s/2) / (4 Gamma(1/2 + s/2) Gamma(1/2 - s/2)**2), 0 < Re s < 1
    # (log(x) at 0, (pi/2) sin(x) at infinity)
    return Kernel('Si*sin + Ci*cos', GammaQuotient(-pi**Rational(3, 2) / 4, [(2, 1)],
                                                    [(0, _HALF), (0, _HALF), (1, -_HALF)],
                                                    [(_HALF, _HALF), (_HALF, -_HALF), (_HALF, -_HALF)], 0, 1),
                  (), _positive_real(BETA))


#: the kernels without parameters, by the head of the expression they match
KERNELS: dict[str, Kernel] = {k.name: k for k in [
    _exp_kernel(), _exp_minus_one_kernel(), _log1p_kernel(), _sin_kernel(), _sin_minus_x_kernel(),
    _cos_kernel(), _cos_minus_one_kernel(), _atan_kernel(), _atan_minus_kernel(), _erfc_kernel(),
    _erf_kernel(), _e1_kernel(), _si_kernel(), _si_minus_kernel(), _ci_kernel(), _theta_lower_kernel(),
    _theta_upper_kernel(), _bose_kernel(), _fermi_kernel(), _csch_kernel(), _sech_kernel(),
    _csch_squared_kernel(), _sech_squared_kernel(), _airyai_kernel(), _fresnels_kernel(), _fresnelc_kernel(), _erfc_exp_kernel(),
    _acot_kernel(), _asinh_kernel(), _acosh_upper_kernel(), _acos_lower_kernel(), _airyai_prime_kernel(),
    _elliptic_k_negative_kernel(), _elliptic_k_lower_kernel(), _elliptic_e_lower_kernel(),
    _si_ci_cosine_kernel(), _si_ci_sine_kernel()]}


# ---------------------------------------------------------------------------
# Matching

class Match:
    """A factor of an integrand recognised as ``constant * f(beta * x**gamma)``
    for a kernel ``f``.

    Attributes
    ==========

    kernel : Kernel
    beta, gamma, constant : Expr
    cutoff : bool
        Whether the kernel includes the cutoff at 1 of a finite range.
    """

    __slots__ = ('kernel', 'beta', 'gamma', 'constant', 'cutoff')

    def __init__(self, kernel: Kernel, beta: Expr, gamma_: Expr, constant: Expr = S.One,
                 cutoff: bool = False) -> None:
        self.kernel: Final[Kernel] = kernel
        self.beta: Final[Expr] = beta
        self.gamma: Final[Expr] = gamma_
        self.constant: Final[Expr] = constant
        self.cutoff: Final[bool] = cutoff

    def __repr__(self) -> str:
        return "Match(%s, beta=%s, gamma=%s, constant=%s)" % (self.kernel.name, self.beta, self.gamma, self.constant)

    def quotient(self, assumptions: Assumptions = None) -> GammaQuotient:
        """The Mellin transform of the factor: for ``gamma > 0``,
        ``M[f(beta x^gamma)](s) = beta^{-s/gamma} F(s/gamma) / gamma``, and
        for ``gamma < 0`` the same with ``1/|gamma|`` and the strip
        reflected. A real scale of unknown sign is written ``|beta|`` for
        an even or odd kernel (with the factor ``beta/|beta|`` for an odd
        one); otherwise the scale condition of the kernel is part of the
        condition."""
        g = self.gamma
        if not isinstance(g, Rational) or g == 0:
            raise ValueError("the power of x must be a nonzero rational number, got %s" % (g,))
        beta, constant = self.beta, self.constant
        condition = _replaced_boolean(self.kernel.scale_condition, BETA, beta)
        base: tuple[Expr, Expr] = (beta, -1 / g)
        if self.kernel.parity != 0 and ask(beta > 0, assumptions) is not True \
                and (beta.is_extended_real or ask(element(beta, Reals), assumptions) is True):
            if self.kernel.parity < 0:
                # sign(beta) as beta/sqrt(beta**2), which cancels with the base below
                constant = constant * beta / sqrt(beta**2)
            # |beta|**(-s/g) as (beta**2)**(-s/(2 g)): the expansions of the
            # G-function on both sides of its unit circle are then the same
            # expression, where Abs(b)**2 and Abs(b**2) stayed apart (the bug:
            # the Laplace transform of cos(a*t) - cos(b*t) for real a, b of
            # unknown sign was a Piecewise on |b| < s, census
            # maxima/specint:29; integration round 32, task MG1)
            base = (beta**2, -1 / (2 * g))
            condition = true
        q = self.kernel.quotient.compose(0, 1 / g)
        q = GammaQuotient(q.constant * constant / Abs(g), q.bases + (base,),
                          q.numerator, q.denominator, q.lower, q.upper,
                          and_(q.condition, condition), q.extra)
        return q


def monomial(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(beta, gamma)`` when ``e == beta * x**gamma`` with ``beta`` free of
    ``x`` and ``gamma`` a nonzero rational number, ``None`` otherwise.

    >>> from sympy_extras.core import sqrt, symbols
    >>> from sympy_extras.integrals.mellin import monomial
    >>> x, a = symbols('x a')
    >>> monomial(3*a*sqrt(x), x)
    (3*a, 1/2)
    >>> monomial(x + 1, x) is None
    True
    """
    if isinstance(e, Add):
        # -a*x - I*b*x is x*(-a - I*b)
        e = factor_terms(e)
        if isinstance(e, Add):
            return None
    coefficient, rest = e.as_independent(x, as_Add=False)
    if rest == x:
        return (coefficient, S.One)
    if isinstance(rest, Pow) and rest.base == x:
        exponent = rest.exp
        if isinstance(exponent, Rational) and exponent != 0:
            return (coefficient, exponent)
    return None


def _positive_monomial(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``monomial`` restricted to a coefficient which may be positive (not
    a negative number)."""
    found = monomial(e, x)
    if found is None:
        return None
    beta, g = found
    if beta.is_negative or beta == 0:
        return None
    return (beta, g)


def _negated_monomial(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(beta, gamma)`` when ``e == -beta * x**gamma``."""
    found = monomial(-e, x)
    if found is None:
        return None
    beta, g = found
    if beta.is_negative or beta == 0:
        return None
    return (beta, g)


#: the kernels of one argument, by the class of the function
_ONE_ARGUMENT: dict[type[DefinedFunction], str] = {
    Sin: 'sin', Cos: 'cos', Atan: 'atan', Erf: 'erf', Erfc: 'erfc', SiNode: 'Si', CiNode: 'Ci',
    AiryAi: 'airyai', FresnelS: 'fresnels', FresnelC: 'fresnelc', Acot: 'acot', Asinh: 'asinh',
    AiryAiPrime: 'airyaiprime'}

#: the kernels of one argument cut at 1, by the class of the function and the side of the range
_CUT_ONE_ARGUMENT: dict[tuple[type[DefinedFunction], str], str] = {
    (Acos, 'lower'): 'acos theta(1 - x)', (Acosh, 'upper'): 'acosh theta(x - 1)'}


def _unit_monomial(e: Expr, x: Symbol) -> Optional[Expr]:
    """``gamma`` when ``e == x**gamma`` with ``gamma > 0`` (the argument of
    a kernel cut at ``x = 1``, where the argument is 1)."""
    found = monomial(e, x)
    if found is None or found[0] != 1 or not found[1].is_positive:
        return None
    return found[1]


def _match_function(f: Expr, x: Symbol, cutoff: Optional[str] = None) -> Optional[Match]:
    """A function application recognised as a kernel."""
    if isinstance(f, Hyper):
        if len(f.ap) == 1 and len(f.bq) == 1:
            # Kummer's function of a negative argument, 1F1(a; b; -beta x**gamma):
            # the Laguerre polynomials of symbolic degree come as
            # exp(t)*1F1(n + 1; 1; -t) (Kummer's transformation)
            found = _negated_monomial(f.argument, x)
            a, b = f.ap[0], f.bq[0]
            if found is not None and not a.has(x) and not b.has(x):
                return Match(_hyper1f1_kernel(a, b), found[0], found[1])
        return None
    if not isinstance(f, DefinedFunction):
        return None
    args = [as_expr(a) for a in f.args]
    if isinstance(f, Exp) and len(args) == 1:
        found = _negated_monomial(args[0], x)
        if found is not None:
            return Match(KERNELS['exp'], found[0], found[1])
        return None
    for cls, name in _ONE_ARGUMENT.items():
        if isinstance(f, cls) and len(args) == 1:
            found = _positive_monomial(args[0], x)
            if found is not None:
                return Match(KERNELS[name], found[0], found[1])
            return None
    if isinstance(f, Log) and len(args) == 1:
        # log(1 + beta x^gamma), possibly written log(c + d x^gamma) = log c + log(1 + (d/c) x^gamma)
        inner = args[0]
        if isinstance(inner, Add):
            constant, rest = inner.as_independent(x, as_Add=True)
            if constant == 1:
                found = _positive_monomial(rest, x)
                if found is not None:
                    return Match(KERNELS['log(1 + x)'], found[0], found[1])
                found = _negated_monomial(rest, x)
                if found is not None and cutoff == 'lower' and found[0] == 1 and found[1].is_positive:
                    # log(1 - x^gamma) on (0, 1)
                    return Match(_log_one_minus_kernel(), S.One, found[1], S.One, True)
        return None
    if isinstance(f, EiNode) and len(args) == 1:
        found = _negated_monomial(args[0], x)
        if found is not None:
            return Match(KERNELS['E1'], found[0], found[1], S.NegativeOne)
        return None
    if isinstance(f, Expint) and len(args) == 2:
        found = _positive_monomial(args[1], x)
        if found is not None and not args[0].has(x):
            return Match(_expint_kernel(args[0]), found[0], found[1])
        return None
    if isinstance(f, PolyLog) and len(args) == 2:
        n = args[0]
        found = _negated_monomial(args[1], x)
        if found is not None and isinstance(n, Integer) and n.p > 0:
            return Match(_polylog_kernel(n), found[0], found[1])
        return None
    if isinstance(f, (BesselJ, BesselY, BesselK)) and len(args) == 2 and not args[0].has(x):
        found = _positive_monomial(args[1], x)
        if found is None:
            return None
        nu = args[0]
        if isinstance(f, BesselJ):
            return Match(_besselj_kernel(nu), found[0], found[1])
        if isinstance(f, BesselY):
            return Match(_bessely_kernel(nu), found[0], found[1])
        return Match(_besselk_kernel(nu), found[0], found[1])
    if cutoff is not None and len(args) == 1:
        # the kernels on (0, 1) or (1, oo) only: acos(x**g) theta(1 - x), acosh(x**g) theta(x - 1),
        # K(1 - x**g) theta(1 - x), E(1 - x**g) theta(1 - x)
        for (cls, side), name in _CUT_ONE_ARGUMENT.items():
            if isinstance(f, cls) and cutoff == side:
                g = _unit_monomial(args[0], x)
                if g is not None:
                    return Match(KERNELS[name], S.One, g, S.One, True)
        if cutoff == 'lower' and isinstance(f, (EllipticK, EllipticE)):
            g = _unit_monomial(1 - args[0], x)
            if g is not None:
                name = 'elliptic_k(1 - x) theta(1 - x)' if isinstance(f, EllipticK) else 'elliptic_e(1 - x) theta(1 - x)'
                return Match(KERNELS[name], S.One, g, S.One, True)
    if isinstance(f, EllipticK) and len(args) == 1:
        found = _negated_monomial(args[0], x)
        if found is not None:
            return Match(KERNELS['elliptic_k(-x)'], found[0], found[1])
        return None
    if isinstance(f, (UpperGamma, LowerGamma)) and len(args) == 2 and not args[0].has(x):
        found = _positive_monomial(args[1], x)
        if found is None:
            return None
        kernel = _uppergamma_kernel(args[0]) if isinstance(f, UpperGamma) else _lowergamma_kernel(args[0])
        return Match(kernel, found[0], found[1])
    if isinstance(f, SphericalJ) and len(args) == 2 and not args[0].has(x):
        found = _positive_monomial(args[1], x)
        if found is not None:
            return Match(_spherical_j_kernel(args[0]), found[0], found[1])
        return None
    if isinstance(f, Heaviside) and len(args) >= 1:
        inner = args[0]
        # theta(c - beta x^gamma) = theta(1 - (beta/c) x^gamma) for c > 0
        if isinstance(inner, Add):
            constant, rest = inner.as_independent(x, as_Add=True)
            if constant.is_positive:
                found = _negated_monomial(rest, x)
                if found is not None:
                    return Match(KERNELS['theta(1 - x)'], found[0] / constant, found[1])
                found = _positive_monomial(rest, x)
                if found is not None and constant.is_negative:
                    return Match(KERNELS['theta(x - 1)'], found[0] / (-constant), found[1])
            if constant.is_negative:
                found = _positive_monomial(rest, x)
                if found is not None:
                    return Match(KERNELS['theta(x - 1)'], found[0] / (-constant), found[1])
        return None
    return None


def _match_power(f: Pow, x: Symbol, cutoff: Optional[str]) -> Optional[Match]:
    """``(c + d x^gamma)**e`` as ``c**e (1 + (d/c) x^gamma)**e``; on
    ``(0, 1)`` (``cutoff='lower'``) also ``(1 - x^gamma)**e`` and
    ``(-log(x))**e``, and on ``(1, oo)`` (``cutoff='upper'``)
    ``(x^gamma - 1)**e``; the reciprocals ``1/(exp(x) - 1)``,
    ``1/(exp(x) + 1)``, ``1/sinh(x)`` and ``1/cosh(x)``, and the squares
    ``1/sinh(x)**2`` and ``1/cosh(x)**2``."""
    base, exponent = f.base, f.exp
    if exponent.has(x):
        return None
    if isinstance(base, Exp) and len(base.args) == 1:
        found = _negated_monomial(as_expr(base.args[0]) * exponent, x)
        if found is not None:
            return Match(KERNELS['exp'], found[0], found[1])
        return None
    if exponent == -1:
        if isinstance(base, Add) and len(base.args) == 2:
            terms = [as_expr(t) for t in base.args]
            for constant_term, other in ((terms[0], terms[1]), (terms[1], terms[0])):
                if not constant_term.has(x) and isinstance(other, Exp):
                    found = _positive_monomial(as_expr(other.args[0]), x)
                    if found is not None:
                        if constant_term == -1:
                            return Match(KERNELS['1/(exp(x) - 1)'], found[0], found[1])
                        if constant_term == 1:
                            return Match(KERNELS['1/(exp(x) + 1)'], found[0], found[1])
        if isinstance(base, Sinh):
            found = _positive_monomial(as_expr(base.args[0]), x)
            if found is not None:
                return Match(KERNELS['1/sinh(x)'], found[0], found[1])
        if isinstance(base, Cosh):
            found = _positive_monomial(as_expr(base.args[0]), x)
            if found is not None:
                return Match(KERNELS['1/cosh(x)'], found[0], found[1])
    if exponent == -2 and isinstance(base, (Sinh, Cosh)):
        found = _positive_monomial(as_expr(base.args[0]), x)
        if found is not None:
            return Match(KERNELS['1/sinh(x)**2' if isinstance(base, Sinh) else '1/cosh(x)**2'], found[0], found[1])
    if cutoff == 'lower' and base == -log(x):
        return Match(_log_power_lower_kernel(exponent), S.One, S.One, S.One, True)
    if isinstance(base, Add):
        constant, rest = base.as_independent(x, as_Add=True)
        if constant == 0:
            return None
        found = monomial(rest, x)
        if found is None:
            return None
        beta, g = found[0] / constant, found[1]
        if beta == 0:
            return None
        if beta.is_negative:
            if beta != -1 or not (g.is_positive):
                return None
            if cutoff == 'lower' and constant.is_positive:
                # c^e (1 - x^gamma)^e on (0, 1)
                return Match(_beta_kernel(exponent + 1), S.One, g, constant**exponent, True)
            if cutoff == 'upper' and constant.is_negative:
                # (-c)^e (x^gamma - 1)^e on (1, oo)
                return Match(_beta_upper_kernel(exponent + 1), S.One, g, (-constant)**exponent, True)
            return None
        return Match(_power_kernel(-exponent), beta, g, constant**exponent)
    return None


#: the kernels which are differences, by the kernel of their function:
#: the kernel of the difference and the constant subtracted
_SHIFTED: dict[str, tuple[str, Expr]] = {
    'exp': ('exp - 1', S.NegativeOne), 'cos': ('cos - 1', S.NegativeOne),
    'atan': ('atan - pi/2', -pi / 2), 'Si': ('Si - pi/2', -pi / 2)}


def _si_ci_product(term: Expr, x: Symbol) -> Optional[tuple[Expr, type[DefinedFunction], type[DefinedFunction], Expr]]:
    """``(c, S, T, u)`` for ``term == c*S(u)*T(u)`` with ``S`` the sine or
    cosine integral and ``T`` the sine or cosine."""
    c, dependent = term.as_independent(x, as_Add=False)
    if not isinstance(dependent, Mul) or len(dependent.args) != 2:
        return None
    first, second = (as_expr(a) for a in dependent.args)
    if isinstance(second, (SiNode, CiNode)):
        first, second = second, first
    if not isinstance(first, (SiNode, CiNode)) or not isinstance(second, (Sin, Cos)) \
            or len(first.args) != 1 or first.args != second.args:
        return None
    return c, type(first), type(second), as_expr(first.args[0])


def _match_si_ci(f: Add, x: Symbol) -> Optional[Match]:
    """``c*(Si(u)*cos(u) - Ci(u)*sin(u))`` and ``c*(Si(u)*sin(u) +
    Ci(u)*cos(u))``, ``u = b x^g``: the kernels of the auxiliary functions
    of the sine and cosine integrals (the bug: the Laplace transforms of
    these combinations, ``log(s)/(s**2 + 1)`` and ``s*log(s)/(s**2 + 1)``,
    census ``maxima/specint:119``, ``:120``, were unevaluated or a sum of
    logarithms at ``s +- I``)."""
    first, second = (_si_ci_product(as_expr(t), x) for t in f.args)
    if first is None or second is None or first[3] != second[3]:
        return None
    if first[1] is CiNode:
        first, second = second, first
    c1, special1, trig1, u = first
    c2, special2, trig2, _ = second
    if special1 is not SiNode or special2 is not CiNode:
        return None
    found = _positive_monomial(u, x)
    if found is None:
        return None
    if trig1 is Cos and trig2 is Sin and expand(c1 + c2) == 0:
        return Match(KERNELS['Si*cos - Ci*sin'], found[0], found[1], c1)
    if trig1 is Sin and trig2 is Cos and expand(c1 - c2) == 0:
        return Match(KERNELS['Si*sin + Ci*cos'], found[0], found[1], c1)
    return None


def _match_add(f: Add, x: Symbol) -> Optional[Match]:
    """The kernels which are differences: ``exp(-b x^g) - 1``,
    ``cos(b x^g) - 1``, ``sin(b x^g) - b x^g``, ``atan(b x^g) - pi/2`` and
    ``Si(b x^g) - pi/2``, each also with the opposite sign; and the
    combinations of the sine and cosine integrals with the sine and cosine
    of :func:`_match_si_ci`."""
    if len(f.args) != 2:
        return None
    combination = _match_si_ci(f, x)
    if combination is not None:
        return combination
    for sign_ in (S.One, S.NegativeOne):
        terms = [sign_ * as_expr(t) for t in f.args]
        for constant, function in ((terms[0], terms[1]), (terms[1], terms[0])):
            if function.has(x) and not constant.has(x):
                found = _match_function(function, x)
                if found is None:
                    continue
                name = found.kernel.name
                if name in _SHIFTED and found.constant == 1 and constant == _SHIFTED[name][1]:
                    return Match(KERNELS[_SHIFTED[name][0]], found.beta, found.gamma, sign_)
            elif function.has(x) and constant.has(x):
                # sin(b x^g) - b x^g
                found = _match_function(function, x)
                if found is not None and found.kernel.name == 'sin' and found.constant == 1 \
                        and constant == -found.beta * x**found.gamma:
                    return Match(KERNELS['sin - x'], found.beta, found.gamma, sign_)
    return None


def mellin_kernel(f: Expr, x: Symbol, cutoff: Optional[str] = None) -> Optional[Match]:
    """``f`` recognised as ``constant * k(beta * x**gamma)`` for a kernel
    ``k`` of the table, or ``None``. With ``cutoff='lower'`` the factor is
    read on ``(0, 1)``, so that ``(1 - x)**e`` is a kernel (the Beta
    integrand); with ``cutoff='upper'`` on ``(1, oo)``, where
    ``(x - 1)**e`` is one.

    Examples
    ========

    >>> from sympy_extras.core import Integer, sqrt, symbols
    >>> from sympy_extras.functions import exp, besselj
    >>> from sympy_extras.integrals.mellin import mellin_kernel
    >>> x, a = symbols('x a')
    >>> mellin_kernel(exp(-3*x**2), x)
    Match(exp, beta=3, gamma=2, constant=1)
    >>> mellin_kernel(1/(x + 2)**a, x)
    Match((1 + x)**(-a), beta=1/2, gamma=1, constant=2**(-a))
    >>> mellin_kernel(besselj(Integer(0), sqrt(x)), x)
    Match(besselj, beta=1, gamma=1/2, constant=1)
    >>> mellin_kernel(exp(x), x) is None
    True
    """
    if isinstance(f, Pow):
        return _match_power(f, x, cutoff)
    if isinstance(f, Add):
        return _match_add(f, x)
    return _match_function(f, x, cutoff)


@evaluating
def mellin_transform(f: ExprLike, x: Symbol, s: Symbol) -> Optional[MellinTransform]:
    """The Mellin transform of ``f`` looked up in the table, with its strip
    of convergence: ``f`` must be a constant times a power of ``x`` times
    at most two kernels of the table (with the argument ``beta * x**gamma``).
    ``None`` when ``f`` is not of this form.

    Examples
    ========

    >>> from sympy_extras.core import sqrt, symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.mellin import mellin_transform
    >>> x, s, a = symbols('x s a')
    >>> mellin_transform(exp(-x**2)/sqrt(x), x, s)
    MellinTransform(gamma(s/2 - 1/4)/2, (1/2, oo))
    >>> mellin_transform(1/(1 + x)**a, x, s)
    MellinTransform(gamma(s)*gamma(a - s)/gamma(a), (0, a))
    >>> mellin_transform(exp(-x)*log(x), x, s)
    MellinTransform(gamma(s)*polygamma(0, s), (0, oo))
    """
    f_ = to_expr(f)
    # a step at 1 beside a kernel cut there: (1 - x)**(b - 1)*Heaviside(1 - x)
    constant, dependent = f_.as_independent(x, as_Add=False)
    factors = [as_expr(factor) for factor in Mul.make_args(dependent)]
    for side, cutoff in ((1 - x, 'lower'), (x - 1, 'upper')):
        steps = [factor for factor in factors if isinstance(factor, Heaviside) and factor.args[0] == side]
        if len(steps) == 1 and len(factors) == 2:
            [kernel] = [factor for factor in factors if factor != steps[0]]
            match = mellin_kernel(kernel, x, cutoff=cutoff)
            # only a kernel which carries the cut itself: exp(-c*x) beside
            # Heaviside(x - 1) was given the transform of exp(-c*x) alone,
            # gamma(s)/c**s for c**(-s)*uppergamma(s, c) (sympy/sympy#32173 MH8)
            if match is not None and match.cutoff:
                cut = match.quotient()
                return MellinTransform(constant*cut.as_expr(s), cut.strip, cut.condition)
    product = decompose_integrand(f_, x)
    if product is None and isinstance(f_, Add):
        # (a function given by pieces, with steps: the sum of the transforms on the common strip, sympy/sympy#31275
        # V138)
        parts = [mellin_transform(as_expr(term), x, s) for term in f_.args]
        found = [part for part in parts if part is not None]
        if len(found) < len(parts):
            return None
        strip = Max(*[part.strip[0] for part in found]), Min(*[part.strip[1] for part in found])
        if isinstance(to_boolean(strip[0] < strip[1]), BooleanFalse):
            return None
        return MellinTransform(add(*[part.transform for part in found]), strip,
                               and_(*[part.condition for part in found]))
    if product is None or product.one_minus_power:
        return None
    quotient = product.quotient()
    if quotient is None:
        return None
    transform = quotient.as_expr(s)
    if product.log_power:
        # log(x)**n * g(x): the n-th derivative of the transform of g
        transform = transform.diff((s, product.log_power))
        if product.log_power > 1:
            # SymPy's Derivative writes a derivative of order 2 or more as
            # factor_terms(signsimp(...)); the core's does not
            transform = factor_terms(signsimp(transform))
    return MellinTransform(transform, quotient.strip, quotient.condition)


class Product:
    """An integrand ``constant * x**alpha * log(x)**n * k_1(...) * k_2(...)``,
    on ``(0, 1)`` with a factor ``log(1 - x)**m`` as well (``one_minus_power``),
    the m-th derivative of the Beta kernel ``(1 - x)**(b - 1)`` in ``b``."""

    __slots__ = ('constant', 'alpha', 'log_power', 'matches', 'one_minus_power')

    def __init__(self, constant: Expr, alpha: Expr, log_power: int, matches: Sequence[Match],
                 one_minus_power: int = 0) -> None:
        self.constant: Final[Expr] = constant
        self.alpha: Final[Expr] = alpha
        self.log_power: Final[int] = log_power
        self.matches: Final[tuple[Match, ...]] = tuple(matches)
        self.one_minus_power: Final[int] = one_minus_power

    def __repr__(self) -> str:
        return "Product(%s, x**%s, log**%s, %s)" % (self.constant, self.alpha, self.log_power,
                                                  list(self.matches))

    def quotient(self, assumptions: Assumptions = None) -> Optional[GammaQuotient]:
        """The Mellin transform of the integrand without the logarithm, as
        a gamma quotient: ``None`` with two kernels (the product is a
        G-function, not a quotient) or with an ``extra`` factor in a
        product."""
        if len(self.matches) == 0:
            return None
        if len(self.matches) == 1:
            return self.matches[0].quotient(assumptions).compose(self.alpha, 1).scaled(self.constant)
        return None


def _exp_besseli(factors: list[Expr], x: Symbol) -> tuple[list[Expr], Optional[Match]]:
    """``exp(-a x^g) besseli(nu, b x^g)`` rewritten as
    ``exp(-(a - b) x^g) * [exp(-b x^g) besseli(nu, b x^g)]``, the bracket
    being the kernel of the table: the factors left and the match of the
    bracket (``None`` when there is none)."""
    for i, factor in enumerate(factors):
        if isinstance(factor, BesselI) and len(factor.args) == 2 and not factor.args[0].has(x):
            inner = _positive_monomial(as_expr(factor.args[1]), x)
            if inner is None:
                continue
            for j, other in enumerate(factors):
                if isinstance(other, Exp) and len(other.args) == 1:
                    outer = _negated_monomial(as_expr(other.args[0]), x)
                    if outer is None or outer[1] != inner[1]:
                        continue
                    difference = outer[0] - inner[0]
                    rest = [f for k, f in enumerate(factors) if k not in (i, j)]
                    if difference != 0:
                        rest.append(exp(-difference * x**inner[1]))
                    return rest, Match(_exp_besseli_kernel(as_expr(factor.args[0])), inner[0], inner[1])
    return factors, None


_BESSEL_PAIRS: dict[tuple[type[DefinedFunction], type[DefinedFunction]], str] = {
    (BesselJ, BesselJ): 'JJ', (BesselK, BesselK): 'KK', (BesselI, BesselK): 'IK',
    (BesselJ, BesselY): 'JY', (BesselJ, BesselK): 'JK'}

_BESSEL = (BesselJ, BesselY, BesselI, BesselK)


def _bessel_products(factors: list[Expr], x: Symbol) -> tuple[list[Expr], Optional[Match]]:
    """Two Bessel functions of the same argument ``b x^g`` (``J_mu J_nu``,
    ``K_mu K_nu``, ``I_mu K_nu``, ``J_nu Y_nu``, ``J_nu K_nu``) taken out of
    the factors: the factors left and the match of their product, a
    kernel of the table (``None`` when there is none)."""
    for i, first in enumerate(factors):
        if not isinstance(first, _BESSEL) or len(first.args) != 2:
            continue
        inner = _positive_monomial(as_expr(first.args[1]), x)
        if inner is None or first.args[0].has(x):
            continue
        for j, second in enumerate(factors):
            if j == i or not isinstance(second, _BESSEL) or len(second.args) != 2:
                continue
            if second.args[0].has(x) or second.args[1] != first.args[1]:
                continue
            kind = _BESSEL_PAIRS.get((type(first), type(second)))
            if kind is None:
                continue
            mu, nu = as_expr(first.args[0]), as_expr(second.args[0])
            if kind in ('JY', 'JK') and mu != nu:
                continue
            rest = [f for k, f in enumerate(factors) if k not in (i, j)]
            return rest, Match(_bessel_product_kernel(kind, mu, nu), inner[0], inner[1])
    return factors, None


def _erfc_exp(factors: list[Expr], x: Symbol) -> tuple[list[Expr], Optional[Match]]:
    """``erfc(b x^g) exp(c x^(2g))`` with ``c = b**2`` taken out of the
    factors as the kernel ``erfc(u) exp(u**2)`` of the table at
    ``u = b x^g``; with ``c != b**2`` the exponential
    ``exp((c - b**2) x^(2g))`` stays as a factor. The factors left and the
    match (``None`` when there is none)."""
    for i, factor in enumerate(factors):
        if isinstance(factor, Erfc) and len(factor.args) == 1:
            inner = _positive_monomial(as_expr(factor.args[0]), x)
            if inner is None:
                continue
            for j, other in enumerate(factors):
                if isinstance(other, Exp) and len(other.args) == 1:
                    outer = _positive_monomial(as_expr(other.args[0]), x)
                    if outer is None or outer[1] != 2 * inner[1]:
                        continue
                    difference = outer[0] - inner[0]**2
                    rest = [f for k, f in enumerate(factors) if k not in (i, j)]
                    if difference != 0:
                        rest.append(exp(difference * x**outer[1]))
                    return rest, Match(KERNELS['erfc(x)*exp(x**2)'], inner[0], inner[1])
    return factors, None


def _shifted_roots(factors: list[Expr], x: Symbol) -> tuple[list[Expr], Optional[Match]]:
    """``(sqrt(n + m x^g) + c)**a / sqrt(n + m x^g)`` with ``c**2 = n``,
    ``n > 0`` and ``c`` of a known sign taken out of the factors: with
    ``k = Abs(c)`` it is ``k**(a - 1)`` times the kernel ``(sqrt(1 + u) +-
    1)**a/sqrt(1 + u)`` of the table at ``u = (m/n) x^g``. The factors
    left and the match (``None`` when there is none)."""
    for i, factor in enumerate(factors):
        if not isinstance(factor, Pow) or not isinstance(factor.base, Add) or len(factor.base.args) != 2 \
                or factor.exp.has(x):
            continue
        terms = [as_expr(t) for t in factor.base.args]
        for shift, root in ((terms[0], terms[1]), (terms[1], terms[0])):
            if shift.has(x) or not isinstance(root, Pow) or root.exp != _HALF or not isinstance(root.base, Add):
                continue
            radicand = root.base
            constant, rest = radicand.as_independent(x, as_Add=True)
            inner = _positive_monomial(rest, x)
            sign = 1 if shift.is_positive else -1 if shift.is_negative else 0
            if inner is None or sign == 0 or constant.is_positive is not True or expand(shift**2 - constant) != 0:
                continue
            for j, other in enumerate(factors):
                if j != i and isinstance(other, Pow) and other.base == radicand and other.exp == -_HALF:
                    left = [f for k, f in enumerate(factors) if k not in (i, j)]
                    return left, Match(_shifted_root_kernel(factor.exp, sign), inner[0] / constant, inner[1],
                                       (sign * shift)**(factor.exp - 1))
    return factors, None


def _split_powers_of_sums(f: Expr, x: Symbol) -> list[Expr]:
    """The factors of ``f``, an integer power of a sum with a common
    factor of its terms (``factor_terms``) written as the powers of the
    factors: ``1/(b**2*exp(s*x) - a**2*exp(s*x))`` is ``exp(-s*x)`` times
    the constant ``1/(b**2 - a**2)`` (the bug: the distribution of a
    product over a sum, ``expand_mul``, puts ``exp(-s*t)`` into the
    denominator so, and the Laplace transform of ``(cos(a*t) -
    cos(b*t))/(b**2 - a**2)`` was left unevaluated, census
    ``maxima/specint:29``; integration round 32, task MG1)."""
    factors: list[Expr] = []
    for factor in (f.args if isinstance(f, Mul) else (f,)):
        e = as_expr(factor)
        if isinstance(e, Pow) and isinstance(e.base, Add) and isinstance(e.exp, Integer) and e.has(x):
            common = factor_terms(e.base)
            if isinstance(common, Mul):
                factors.extend(as_expr(part)**e.exp for part in common.args)
                continue
        factors.append(e)
    return factors


#: the name of the kernel of a sum of exponentials whose coefficients add up to 0
EXPONENTIAL_SUM = 'sum(c_k*exp(-p_k*x)), sum(c_k) = 0'


def _exponential_sum_kernel(terms: Sequence[tuple[Expr, Expr]], constant: Expr) -> Kernel:
    """The kernel ``sum(c_k*exp(-p_k*x)) + c_0`` for the pairs ``(c_k, p_k)``
    and ``c_0 = constant``, the coefficients adding up to 0: the transform
    ``Gamma(s)*sum(c_k*p_k**(-s))`` (the transforms of the terms, continued
    analytically, [Erdelyi]_ 6.1 (1)), in ``-1 < Re s`` (the sum vanishes
    at 0, and the pole of ``Gamma(s)`` at 0 is cancelled by ``sum(c_k) =
    0``), up to ``Re s < 0`` with a constant term, which does not decay,
    and on ``Re p_k > 0``. The sum of the transforms is the transform of
    the sum on the common strip of the terms where it exists, and on the
    whole strip of the sum by the analytic continuation of both sides (the
    pieces over ``(0, 1)`` and ``(1, oo)`` of each term continue apart: the
    first has the poles ``c_k*(-p_k)**j/(j!*(s + j))``, which add up to 0
    at ``j = 0``)."""
    extra = add(*[c * p**(-_S) for c, p in terms])
    condition = and_(*[_right_half_plane(p) for _, p in terms])
    return Kernel(EXPONENTIAL_SUM, GammaQuotient(1, [], [(0, 1)], [], -1, oo if constant == 0 else 0, condition, extra))


def _exponential_sums(factors: list[Expr], x: Symbol) -> tuple[list[Expr], Optional[Match]]:
    """A sum of exponentials ``c_k*exp(-p_k*x**g)`` (and a constant)
    whose coefficients add up to 0, with the exponential factors
    ``exp(-q*x**g)`` multiplied in, taken out of the factors as the kernel
    of :func:`_exponential_sum_kernel` in ``x**g``: the factors left and
    the match (``None`` when there is none). The terms of such a sum
    diverge apart where the sum converges (the bug: ``(exp(-b*t) -
    exp(-a*t))*exp(-s*t)/t**(3/2)`` over ``(0, oo)``, census
    ``maxima/specint:45``, had no value; integration round 32, task MG1)."""
    for i, factor in enumerate(factors):
        if not isinstance(factor, Add) or not factor.has(x):
            continue
        g: Optional[Expr] = None
        pairs: list[tuple[Expr, Expr]] = []
        constant: Expr = S.Zero
        for term in factor.args:
            c, dependent = as_expr(term).as_independent(x, as_Add=False)
            if dependent == 1:
                constant = constant + c
                continue
            found = monomial(-as_expr(dependent.args[0]), x) if isinstance(dependent, Exp) else None
            if found is None or (g is not None and found[1] != g):
                break
            g = found[1]
            pairs.append((c, found[0]))
        else:
            if g is None or not g.is_positive or not pairs:
                continue
            rest: list[Expr] = []
            shift: Expr = S.Zero
            for j, other in enumerate(factors):
                if j == i:
                    continue
                found = monomial(-as_expr(other.args[0]), x) if isinstance(other, Exp) else None
                if found is not None and found[1] == g:
                    shift = shift + found[0]
                else:
                    rest.append(other)
            if shift != 0:
                pairs = [(c, p + shift) for c, p in pairs]
                if constant != 0:
                    pairs.append((constant, shift))
                    constant = S.Zero
            if expand(add(*[c for c, _ in pairs]) + constant) != 0:
                continue
            return rest, Match(_exponential_sum_kernel(pairs, constant), S.One, g)
    return factors, None


def decompose_integrand(f: Expr, x: Symbol, cutoff: Optional[str] = None) -> Optional[Product]:
    """``f`` split into a constant, a power of ``x``, a power of ``log(x)``
    and kernel factors; ``None`` when a factor is not recognised or there
    are more than two kernels. With ``cutoff='lower'`` the integrand lives
    on ``(0, 1)``: the step function ``theta(1 - x)`` is added as a kernel
    unless a factor ``(1 - x**gamma)**e`` already carries the cutoff;
    ``cutoff='upper'`` likewise for ``(1, oo)``.

    The products of two functions which are one kernel of the table (two
    Bessel functions, ``exp(-x) besseli(nu, x)``, ``erfc(x) exp(x**2)``)
    come after the other kernels.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.mellin import decompose_integrand
    >>> x = symbols('x')
    >>> decompose_integrand(3*x**2*log(x)*exp(-x), x)
    Product(3, x**2, log**1, [Match(exp, beta=1, gamma=1, constant=1)])
    """
    constant: Expr = S.One
    alpha: Expr = S.Zero
    log_power = 0
    one_minus_power = 0
    matches: list[Match] = []
    factors: list[Expr] = []
    for factor in _split_powers_of_sums(f, x):
        e = as_expr(factor)
        # an integer power of a function is that many factors
        if isinstance(e, Pow) and isinstance(e.exp, Integer) and e.exp.p > 1 and e.base.is_Function \
                and e.has(x):
            factors.extend([e.base] * e.exp.p)
        else:
            factors.append(e)
    combined: list[Match] = []
    if sum(isinstance(e, _BESSEL) for e in factors) >= 2:
        factors, found_pair = _bessel_products(factors, x)
        if found_pair is not None:
            combined.append(found_pair)
    if any(isinstance(e, BesselI) for e in factors):
        factors, found_besseli = _exp_besseli(factors, x)
        if found_besseli is not None:
            combined.append(found_besseli)
    if any(isinstance(e, Erfc) for e in factors):
        factors, found_erfc = _erfc_exp(factors, x)
        if found_erfc is not None:
            combined.append(found_erfc)
    if cutoff is None and sum(isinstance(e, Pow) and e.has(x) for e in factors) >= 2:
        factors, found_root = _shifted_roots(factors, x)
        if found_root is not None:
            combined.append(found_root)
    for e in factors:
        if not e.has(x):
            constant = constant * e
            continue
        if cutoff is None and isinstance(e, Add) and not combined and mellin_kernel(e, x) is None:
            # a sum of exponentials which diverge apart, the exponentials
            # among the factors multiplied in (a kernel of the table read
            # first, exp(-x) - 1 among them)
            others = [other for other in factors if other is not e]
            left, found_sum = _exponential_sums([e] + others, x)
            if found_sum is None:
                return None
            rest_product = decompose_integrand(mul(*left), x, cutoff)
            if rest_product is None or rest_product.matches:
                return None
            return Product(rest_product.constant, rest_product.alpha, rest_product.log_power, [found_sum])
        if e == x:
            alpha = alpha + 1
            continue
        if isinstance(e, Pow) and e.base == x and not e.exp.has(x):
            alpha = alpha + e.exp
            continue
        if isinstance(e, Log) and e.args[0] == x:
            log_power += 1
            continue
        if isinstance(e, Pow) and isinstance(e.base, Log) and e.base.args[0] == x \
                and isinstance(e.exp, Integer) and e.exp.p > 0:
            log_power += e.exp.p
            continue
        if cutoff == 'lower' and isinstance(e, Log) and e.args[0] == 1 - x:
            one_minus_power += 1
            continue
        if cutoff == 'lower' and isinstance(e, Pow) and isinstance(e.base, Log) and e.base.args[0] == 1 - x \
                and isinstance(e.exp, Integer) and e.exp.p > 0:
            one_minus_power += e.exp.p
            continue
        found = mellin_kernel(e, x, cutoff)
        if found is None:
            return None
        matches.append(found)
    matches.extend(combined)
    if one_minus_power and cutoff == 'lower' and not any(m.cutoff for m in matches):
        # log(1 - x)**m alone: the step function theta(1 - x) is the Beta
        # kernel (1 - x)**(b - 1) at b = 1, which the derivatives in b need
        matches.append(Match(_beta_kernel(S.One), S.One, S.One, S.One, True))
    if one_minus_power and not any(m.kernel.name == BETA_LOWER and m.gamma == 1 for m in matches):
        return None
    if cutoff is not None and not any(m.cutoff for m in matches):
        name = 'theta(1 - x)' if cutoff == 'lower' else 'theta(x - 1)'
        matches.append(Match(KERNELS[name], S.One, S.One, S.One, True))
    if len(matches) > 2:
        return None
    return Product(constant, alpha, log_power, matches, one_minus_power)
