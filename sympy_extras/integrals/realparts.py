r"""Definite integrals of integrands which are not analytic in the variable,
or whose principal branches change along the range: real and imaginary
parts, absolute values, conjugates, signs and arguments of complex
functions of a real variable, principal powers and logarithms of negative
and complex bases, inverse trigonometric functions of trigonometric ones,
and the straight segment between complex ends.

The method
==========

*Real ranges.* On a real range the variable `x` is real: `\operatorname{re}
x = x`, `\operatorname{im} x = 0`, `\bar x = x`. The range is cut at the
real zeros and poles of the real functions `F` whose signs decide a
branch (the real factors of the bases of the powers with a non-integer
exponent, of the arguments of the logarithms and of the arguments of
`\operatorname{re}`, `\operatorname{im}`, `|\cdot|`, ...): those of a
rational function of `\sin w`, `\cos w` (`w` linear) exactly, as the real
roots of polynomials in `s = \tan(w/2)` (and `w = \pi`) mapped back by
`w = 2\arctan s + 2k\pi`, the others by the native solver
(:func:`sympy_extras.assumptions.solve.solve`) and
:func:`.antiderivative.singularities`: on each piece every such `F` is
continuous and has a constant sign, read at a sample point.
`\operatorname{artanh} B` and `\operatorname{arcoth} B` of a real `B` are
first written as their definitions, `\frac12(\operatorname{Log}(1 + B) -
\operatorname{Log}(1 - B))` and `\frac12(\operatorname{Log}(1 + 1/B) -
\operatorname{Log}(1 - 1/B))` (DLMF 4.37.24, 4.37.26 with the principal
logarithm, which hold on the cuts too).

*Polar forms.* On such a piece a product `B = c \prod_i F_i^{k_i}` (`c`
constant, `k_i` real) is `|c| \prod_i |F_i|^{k_i} e^{i\theta}` with the
constant argument `\theta = \arg c + \pi \sum_{F_i < 0} k_i`, and by the
definition of the principal branches (DLMF 4.2.3, 4.2.26: `\operatorname{Log}
z = \ln|z| + i \operatorname{Arg} z`, `z^w = e^{w \operatorname{Log} z}`,
`\operatorname{Arg} z \in (-\pi, \pi]`)

.. math::

    B^s = |c|^s \prod_i |F_i|^{k_i s}\, e^{i s \theta'}, \qquad
    \operatorname{Log} B = \ln|c| + \sum_i k_i \ln|F_i| + i\theta', \qquad
    \theta' = \theta - 2\pi \left\lceil \frac{\theta - \pi}{2\pi} \right\rceil,

for every complex `s` (`|F|^{w} = e^{w \ln|F|}` for `|F| > 0`), `\theta'`
being the representative of `\theta` in `(-\pi, \pi]`. The rule applies
recursively: a power `B^s` with a real `s` has the constant argument `s
\theta'`, so that `(\cos(x)^a)^{1/a}` is `\cos x` where `\cos x > 0` and
`\cos(x) e^{-2\pi i \lceil (a - 1)/2 \rceil / a}` where `\cos x < 0`, for
a real `a`. A symbol which must be real for the rule (an exponent `a` of
a power whose base is complex on the piece, or an argument `\pi a`) and
is not known real is taken real, and the value holds under
``element(a, Reals)``. Where a function is not a product of that form (a
sum with complex terms, `1 + (-x)^{-1/3}`) its real and imaginary parts
are taken by complex expansion (:func:`~sympy_extras.functions.elementary.complexes.as_real_imag`)
with the factors `|F_i|` as positive symbols: `|B| = \sqrt{(\operatorname{re}
B)^2 + (\operatorname{im} B)^2}` and `\ln|B| = \frac12 \ln((\operatorname{re}
B)^2 + (\operatorname{im} B)^2)`, which hold at every point (the zeros of
`B` are isolated points). Each piece is integrated by the methods of the
package (:func:`.definite.conditional_integral`, or the integrator of the
caller) and the values are added.

*Inverse trigonometric functions of trigonometric ones.* For `F \in
\{\arcsin, \arccos, \arctan, \operatorname{arccot}\}` and `G \in \{\sin,
\cos, \tan, \cot\}`, `F(G(u))` is continuous and linear with slope `\pm
1` between two consecutive points of `\frac{\pi}{2}\mathbb{Z}` in `u`
(its derivative `F'(G(u)) G'(u)` is `\pm 1` there: `\arcsin(\sin u)` has
`\cos u/|\cos u|`, `\arctan(\tan u)` has `1`), and its values there are
`\pm u + m\pi/2` with an integer `m` (DLMF 4.23.(ii)): the slope is the
sign of `F' G'` at a sample point, and `m` the integer nearest to `(F(G(u))
\mp u)/(\pi/2)` there (an integer read from a value at least a quarter
period away from the next one: no rounding can choose it wrongly). For a
linear `u = \alpha x + \beta` the range is cut at the `x` where `u \in
\frac{\pi}{2}\mathbb{Z}`. A rational function of `\sin w` and `\cos w`
which is `\pm\tan`, `\pm\cot` of `w/2` or `w` (or `\pm\sin`, `\pm\cos` of
`w`) is recognised through the substitution `s = \tan(w/2)`:
`\arctan(\sin x/(\cos x + 1)) = \arctan(\tan(x/2))`. Over `(a, \infty)` an
integrand with `f(x + T) = q f(x)`, `T` the common period of the
compositions and `|q| < 1` (an exponential `e^{-x}` times periodic
factors), is the sum of the geometric series of its periods:
`\int_a^\infty f = \frac{1}{1 - q}\int_a^{a+T} f`.

*Constant bases.* `c^{g(x)}` with a constant `c` which is not positive is
`e^{g(x) \operatorname{Log} c}` (the definition of the principal power):
`(-1)^x = e^{i\pi x}`.

*Segments.* An integral between two complex ends is taken along the
straight segment from `a` to `b` (the convention of
:func:`.definite.definite_integral`): `x = a + (b - a)t` with `t \in (0,
1)`, which gives an integral over a real range of an integrand with
`\operatorname{re}`, `\operatorname{im}`, ... of `a + (b - a)t`. For an
integrand which is not analytic (`\operatorname{im} z`) the value
depends on the path and the segment is the definition; for an analytic one
it is the value along the segment, which the principal branches cut where
the segment crosses their cuts.

Every rewritten integrand is compared with the integrand at points of its
piece (:func:`sympy_extras._numeric.reliable_complex`, when the
numerical checks are on), and the value with a quadrature split at the
ends of the pieces (:func:`.definite.verify_numerically`): a disagreement
refuses the value.
``None`` is returned whenever a zero or a pole cannot be found exactly,
a sign cannot be read, a polar form does not exist (a power of a complex
sum, `(1 + i x)^{1/3}`, whose argument is not constant) or a piece has no
value.

The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import Symbol, I, Rational, pi, oo
>>> from sympy_extras.functions import exp, cos, sin, atan, log, acos
>>> from sympy_extras.functions.elementary.complexes import abs_, im, re
>>> from sympy_extras.integrals.realparts import real_parts_integral
>>> z = Symbol('z')
>>> real_parts_integral(z**Rational(1, 6)*im(z), z, -I, I)
ConditionalValue(-3*sqrt(6)/13 + 3*sqrt(2)/13)
>>> real_parts_integral(log(abs_(1 + (-z)**Rational(-1, 3))), z, 0, 1)
ConditionalValue(3/4)
>>> real_parts_integral(cos(z)*acos(sin(2*z)), z, 0, 4*pi/3)
ConditionalValue(-2*sqrt(2) - sqrt(3)*pi/12 + 1)

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, sections 4.2
   (the principal branches of the logarithm and of powers) and 4.23 (the
   inverse trigonometric functions on the real line), https://dlmf.nist.gov.
.. [Ahlfors] L. V. Ahlfors, *Complex Analysis*, 3rd ed., McGraw-Hill,
   1979, chapter 2, section 3 (the logarithm and its branches).
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Callable, Final, Optional, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.solve import solve
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import count_ops, diff, expand
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import (Abs, Arg, Atan2, Conjugate, Im, Re, Sign, abs_, arg,
                                                         as_real_imag, sign)
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Acoth, Asinh, Atanh, Cosh, Coth, Csch, Sech, Sinh, Tanh
from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac, ceiling
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import (Acos, Acot, Asin, Atan, Cos, Cot, Csc, Sec, Sin, Tan,
                                                             atan, cos, sin)
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.polys.complexrootof import real_roots
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.sets import Reals
from sympy_extras.settings import settings
from sympy_extras.simplify.powsimp import powsimp

from .antiderivative import real_candidates, singularities
from .conditions import ConditionalValue

__all__ = ['IntegrateCallback', 'RealPiece', 'RealForm', 'needs_real_parts', 'segment_integrand',
           'bound_variable_renamed', 'real_form', 'real_parts_integral']

#: integrates ``g`` in ``t`` over ``(lower, upper)``: a value with its condition, or ``None``
IntegrateCallback = Callable[[Expr, Symbol, Expr, Expr], Optional[ConditionalValue]]

#: the functions which map real arguments to real values (where they are defined)
_REAL_FUNCTIONS: Final[tuple[type[Expr], ...]] = (Sin, Cos, Tan, Cot, Sec, Csc, Sinh, Cosh, Tanh, Coth, Sech, Csch,
                                                   Atan, Acot, Asinh, Exp, Floor, Ceiling, Frac, Heaviside, Sign,
                                                   Conjugate, Atan2)
#: the functions whose values are real for every argument
_ALWAYS_REAL: Final[tuple[type[Expr], ...]] = (Abs, Re, Im, Arg)
#: the functions which are not analytic: rewritten from the real and imaginary parts of their arguments
_PARTS: Final[tuple[type[Expr], ...]] = (Re, Im, Conjugate, Abs, Sign, Arg)
#: the outer functions of the compositions
_INVERSES: Final[tuple[type[Expr], ...]] = (Asin, Acos, Atan, Acot)
#: the most pieces a range is cut into
_MOST_PIECES: Final = 64
#: the sample points of a check of a rewritten integrand on a piece
_CHECKS: Final = (Rational(1, 3), Rational(5, 7))

_COUNTER: Final = itertools.count()


class _Refused(Exception):
    """A step of the rewriting has no exact form: the method gives up."""


def _fresh(name: str, **assumptions: bool) -> Dummy:
    """A dummy with a name of its own (the polynomials map their symbols by
    name)."""
    return Dummy('%s_rp%d' % (name, next(_COUNTER)), **assumptions)


def _xr(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the subtrees replaced, the rebuilt nodes evaluated."""
    return as_expr(e._xreplace_evaluated(rule))


def _argument(node: Basic) -> Expr:
    return as_expr(node.args[0])


def _operations(e: Expr) -> int:
    return int(as_expr(count_ops(e)))


# ---------------------------------------------------------------------------
# real values

def _real_valued(e: Expr, t: Symbol) -> bool:
    """Whether ``e`` is real wherever it is defined for real values of
    ``t`` (and of the symbols known real): structurally, through the
    functions which map real numbers to real numbers."""
    if not e.has(t):
        return e.is_extended_real is True
    if e == t:
        return True
    if isinstance(e, _ALWAYS_REAL):
        return True
    if isinstance(e, (Add, Mul)):
        return all(_real_valued(as_expr(term), t) for term in e.args)
    if isinstance(e, Pow):
        base, exponent = e.base, e.exp
        if exponent.has(t):
            return not base.has(t) and base.is_extended_positive is True and _real_valued(exponent, t)
        if exponent.is_integer is True:
            return _real_valued(base, t)
        return exponent.is_extended_real is True and _real_valued(base, t) and base.is_extended_nonnegative is True
    if isinstance(e, Log):
        argument = _argument(e)
        return _real_valued(argument, t) and argument.is_extended_positive is True
    if isinstance(e, _REAL_FUNCTIONS):
        return all(_real_valued(as_expr(term), t) for term in e.args if isinstance(term, Expr))
    return e.is_extended_real is True


def _real_number(e: Expr) -> Optional[mpmath.mpf]:
    """The value of a real number to about 35 digits, ``None`` when it is
    not a real number."""
    if not e.is_number or e.has(nan, zoo):
        return None
    z = numeric_value(e, 120)
    if z is None or not mpmath.isfinite(z):
        return None
    if abs(z.imag) > mpmath.mpf(10)**-30 * max(1, abs(z.real)):
        return None
    return mpmath.mpf(z.real)


def _end_value(e: Expr) -> Optional[mpmath.mpf]:
    if e == oo:
        return mpmath.inf
    if e == -oo:
        return -mpmath.inf
    return _real_number(e)


def _equal(p: Expr, q: Expr) -> bool:
    """Whether two numbers are equal, proved (``None``-free)."""
    difference = as_expr(p - q)
    if difference.is_zero is True:
        return True
    try:
        return cancel(expand(difference)).is_zero is True
    except (ValueError, TypeError, ArithmeticError):
        return False


def _ordered_inside(points: Sequence[Expr], a: Expr, b: Expr) -> Optional[list[Expr]]:
    """The real numbers of ``points`` strictly inside ``(a, b)``, sorted and
    without repetitions; ``None`` when one cannot be placed (a point too
    close to an end or to another one to be told apart from it, and not
    provably equal to it)."""
    lower, upper = _end_value(a), _end_value(b)
    if lower is None or upper is None:
        return None
    tolerance = mpmath.mpf(10)**-25
    keyed: list[tuple[mpmath.mpf, Expr]] = []
    for p in points:
        if p.is_extended_real is False:
            continue
        if p in (oo, -oo, zoo):
            continue
        z = numeric_value(p, 120) if p.is_number else None
        if z is None:
            return None
        if abs(z.imag) > tolerance * max(1, abs(z.real)):
            # (a point which is not real)
            if p.is_extended_real is True:
                return None
            continue
        v = mpmath.mpf(z.real)
        for end, value in ((a, lower), (b, upper)):
            if mpmath.isfinite(value) and abs(v - value) <= tolerance * max(1, abs(value)):
                if not _equal(p, end):
                    return None
                v = value
        if v <= lower or v >= upper:
            continue
        keyed.append((v, p))
    keyed.sort(key=lambda pair: pair[0])
    result: list[Expr] = []
    last: Optional[mpmath.mpf] = None
    for v, p in keyed:
        if last is not None and abs(v - last) <= tolerance * max(1, abs(v)):
            if not _equal(p, result[-1]):
                return None
            continue
        result.append(p)
        last = v
    return result


def _samples(left: Expr, right: Expr, fractions: Sequence[Rational]) -> list[Expr]:
    """Points strictly inside ``(left, right)`` at the given fractions of a
    finite piece, or at distances from the finite end of an infinite one."""
    if left == -oo and right == oo:
        return [2 * q - 1 for q in fractions]
    if right == oo:
        return [left + 1 + 3 * q for q in fractions]
    if left == -oo:
        return [right - 1 - 3 * q for q in fractions]
    return [left + (right - left) * q for q in fractions]


# ---------------------------------------------------------------------------
# the compositions F(G(u))

class _Composition:
    """An inverse trigonometric function of a trigonometric one of a linear
    argument, ``F(G(u))`` with ``u = slope*x + offset``."""

    __slots__ = ('node', 'outer', 'inner', 'argument', 'slope', 'offset')

    def __init__(self, node: Expr, outer: type[Expr], inner: str, argument: Expr, slope: Expr,
                 offset: Expr) -> None:
        self.node: Final[Expr] = node
        self.outer: Final[type[Expr]] = outer
        self.inner: Final[str] = inner
        self.argument: Final[Expr] = argument
        self.slope: Final[Expr] = slope
        self.offset: Final[Expr] = offset

    def period(self) -> Expr:
        """The period of ``F(G(u))`` in ``u``."""
        if self.outer in (Atan, Acot) and self.inner in ('tan', 'cot'):
            return pi
        return 2 * pi

    def breakpoints(self, a: Expr, b: Expr) -> Optional[list[Expr]]:
        """The ``x`` of ``(a, b)`` where ``u`` is a multiple of ``pi/2``."""
        lower, upper = _end_value(a), _end_value(b)
        if lower is None or upper is None or not (mpmath.isfinite(lower) and mpmath.isfinite(upper)):
            return None
        alpha, beta = _real_number(self.slope), _real_number(self.offset)
        if alpha is None or beta is None:
            return None
        ends = sorted([(alpha * lower + beta) / (mpmath.pi / 2), (alpha * upper + beta) / (mpmath.pi / 2)])
        if ends[1] - ends[0] > _MOST_PIECES:
            return None
        points = [(k * pi / 2 - self.offset) / self.slope
                  for k in range(int(mpmath.floor(ends[0])) - 1, int(mpmath.ceil(ends[1])) + 2)]
        return _ordered_inside(points, a, b)

    def linear_form(self, x: Symbol, sample: Expr) -> Optional[Expr]:
        """``F(G(u))`` as ``sigma*u + m*pi/2`` on the piece of ``sample``,
        between two consecutive multiples of ``pi/2`` of ``u``."""
        value = _real_number(_xr(self.node, {x: sample}))
        u = _real_number(_xr(self.argument, {x: sample}))
        if value is None or u is None:
            return None
        outer_sign = 1 if self.outer in (Asin, Atan) else -1
        if self.inner == 'sin':
            inner_slope = mpmath.cos(u)
        elif self.inner == 'cos':
            inner_slope = -mpmath.sin(u)
        else:
            inner_slope = mpmath.mpf(1) if self.inner == 'tan' else mpmath.mpf(-1)
        if abs(inner_slope) < mpmath.mpf(10)**-20:
            return None
        sigma = outer_sign * (1 if inner_slope > 0 else -1)
        turns = (value - sigma * u) / (mpmath.pi / 2)
        m = int(mpmath.nint(turns))
        if abs(turns - m) > mpmath.mpf(10)**-20:
            return None
        return as_expr(sigma * self.argument + m * pi / 2)


def _weierstrass(inner: Expr, x: Symbol) -> Optional[tuple[Expr, Symbol, Expr]]:
    """``(R, s, w)``: ``inner`` as a rational function ``R`` of ``s =
    tan(w/2)`` for the one argument ``w`` of its trigonometric functions;
    ``None`` when it is not one."""
    nodes = [node for node in inner.atoms(Sin, Cos, Tan, Cot) if node.has(x)]
    if not nodes:
        return None
    arguments = {_argument(node) for node in nodes}
    if len(arguments) != 1:
        return None
    w = arguments.pop()
    s = _fresh('s')
    rule: dict[Basic, Basic] = {}
    for node in nodes:
        if isinstance(node, Sin):
            rule[node] = 2 * s / (1 + s**2)
        elif isinstance(node, Cos):
            rule[node] = (1 - s**2) / (1 + s**2)
        elif isinstance(node, Tan):
            rule[node] = 2 * s / (1 - s**2)
        else:
            rule[node] = (1 - s**2) / (2 * s)
    replaced = _xr(inner, rule)
    if replaced.has(x):
        return None
    try:
        return cancel(replaced), s, w
    except (ValueError, TypeError, ArithmeticError):
        return None


def _recognised(outer: type[Expr], inner: Expr, x: Symbol) -> Optional[tuple[str, Expr]]:
    """``(G, u)`` with ``inner = G(u)`` for a trigonometric ``G`` (by name):
    ``inner`` itself, or a rational function of ``sin(w)`` and ``cos(w)``
    equal to ``tan``, ``cot`` (for ``atan``, ``acot``) or ``sin``, ``cos``
    (for ``asin``, ``acos``) of ``w/2`` or ``w``, up to the sign."""
    for cls, name in ((Sin, 'sin'), (Cos, 'cos'), (Tan, 'tan'), (Cot, 'cot')):
        if isinstance(inner, cls):
            return name, _argument(inner)
    found = _weierstrass(inner, x)
    if found is None:
        return None
    R, s, w = found
    candidates: list[tuple[Expr, str, Expr]]
    if outer in (Atan, Acot):
        candidates = [(s, 'tan', w / 2), (-s, 'tan', -w / 2), (1 / s, 'cot', w / 2), (-1 / s, 'cot', -w / 2),
                      (2 * s / (1 - s**2), 'tan', w), (-2 * s / (1 - s**2), 'tan', -w),
                      ((1 - s**2) / (2 * s), 'cot', w), (-(1 - s**2) / (2 * s), 'cot', -w)]
    else:
        candidates = [(2 * s / (1 + s**2), 'sin', w), (-2 * s / (1 + s**2), 'sin', -w),
                      ((1 - s**2) / (1 + s**2), 'cos', w), (-(1 - s**2) / (1 + s**2), 'cos', pi - w)]
    for candidate, name, u in candidates:
        try:
            if cancel(as_expr(R - candidate)) == 0:
                return name, as_expr(u)
        except (ValueError, TypeError, ArithmeticError):
            return None
    return None


def _compositions(f: Expr, x: Symbol) -> Optional[list[_Composition]]:
    """The compositions of ``f`` with a linear argument; ``None`` when ``f``
    has one with an argument which is not linear (not handled)."""
    found: list[_Composition] = []
    for node in preorder_traversal(f):
        if not isinstance(node, _INVERSES) or not node.has(x):
            continue
        recognised = _recognised(type(node), _argument(node), x)
        if recognised is None:
            continue
        name, u = recognised
        slope = diff(u, x)
        if slope.has(x) or not slope.is_number or slope.is_zero is not False or _real_number(slope) is None:
            return None
        offset = expand(u - slope * x)
        if offset.has(x) or not offset.is_number or _real_number(offset) is None:
            return None
        node_ = as_expr(node)
        if all(c.node != node_ for c in found):
            found.append(_Composition(node_, type(node), name, u, slope, offset))
    return found


# ---------------------------------------------------------------------------
# triggers

def _non_analytic(f: Expr, x: Symbol, real: bool = True) -> bool:
    """Whether ``f`` has ``re``, ``im``, ``conjugate`` or ``arg`` of a
    function of ``x``, or ``Abs`` or ``sign`` of one which is not real for
    real ``x`` (of any for a complex ``x``, ``real`` false)."""
    r = _fresh('r', real=True)
    for node in preorder_traversal(f):
        if isinstance(node, (Re, Im, Conjugate, Arg)) and node.has(x):
            return True
        if isinstance(node, (Abs, Sign)) and node.has(x):
            if not real or not _real_valued(_xr(_argument(node), {x: r}), r):
                return True
    return False


def _complex_powers(f: Expr, x: Symbol, t: Symbol) -> bool:
    """Whether ``f`` (in the real ``t``) has a power with a real or symbolic
    non-integer exponent, or a logarithm, of a function which is not real,
    or a power of a constant which is not positive to a function of
    ``t``."""
    for node in preorder_traversal(f):
        if isinstance(node, Pow) and node.has(t):
            base, exponent = node.base, node.exp
            if exponent.has(t):
                if not base.has(t) and base.is_number and base.is_extended_positive is not True:
                    return True
                continue
            if exponent.is_integer is True or exponent.is_extended_real is False:
                continue
            if not _real_valued(base, t):
                return True
        elif isinstance(node, Log) and node.has(t) and not _real_valued(_argument(node), t) \
                and not isinstance(_argument(node), Exp):
            return True
    return False


def _negative_bases(f: Expr, t: Symbol, a: Expr, b: Expr) -> bool:
    """Whether a real base of a power with a non-integer exponent is
    negative at a sample point of the range (only a trigger: the signs
    are found exactly afterwards)."""
    samples = _samples(a, b, [Rational(k, 7) for k in range(1, 7)])
    for node in preorder_traversal(f):
        if not isinstance(node, Pow) or not node.base.has(t) or node.exp.has(t) or node.exp.is_integer is True \
                or node.exp.is_extended_real is not True:
            continue
        base = node.base
        if not _real_valued(base, t) or base.free_symbols != {t} or base.is_extended_nonnegative is True:
            continue
        for sample in samples:
            value = _real_number(_xr(base, {t: sample}))
            if value is not None and value < 0:
                return True
    return False


def _real_ends(a: Expr, b: Expr) -> bool:
    return all(end in (oo, -oo) or end.is_extended_real is True for end in (a, b))


def _variable(x: Symbol, a: Expr, b: Expr) -> Symbol:
    """A real dummy for ``x`` on ``(a, b)``, positive or negative when the
    range is."""
    if a not in (oo, -oo) and a.is_extended_nonnegative is True:
        return _fresh(x.name, positive=True)
    if b not in (oo, -oo) and b.is_extended_nonpositive is True:
        return _fresh(x.name, negative=True)
    return _fresh(x.name, real=True)


def needs_real_parts(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike, negative_bases: bool = False) -> bool:
    """Whether :func:`real_parts_integral` applies to ``Integral(f, (x, a,
    b))``: numerical ends and an integrand with ``re``, ``im``,
    ``conjugate``, ``arg`` of a function of ``x``, ``Abs`` or ``sign`` of a
    complex one, a power or logarithm of a complex function, a power of a
    negative or complex constant to a function of ``x``, an inverse
    trigonometric function of a trigonometric one of a linear argument; or
    complex ends. With ``negative_bases``, also a power with a non-integer
    exponent of a real base which is negative at a sample point of the
    range (which the definite integrator mostly takes itself). A cheap
    test for the hooks of the definite integrator.

    >>> from sympy_extras.core import Symbol, I, oo
    >>> from sympy_extras.functions import exp, sin, atan, tan
    >>> from sympy_extras.functions.elementary.complexes import re
    >>> from sympy_extras.integrals.realparts import needs_real_parts
    >>> z = Symbol('z')
    >>> needs_real_parts(re(z)*exp(-z), z, 0, oo), needs_real_parts(exp(-z), z, 0, oo)
    (True, False)
    >>> needs_real_parts(atan(tan(z)), z, 0, 1), needs_real_parts(z**2, z, -I, I)
    (True, True)
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if not f_.has(x) or a_.has(x) or b_.has(x):
        return False
    if not (a_.is_number or a_ in (oo, -oo)) or not (b_.is_number or b_ in (oo, -oo)):
        return False
    if not _real_ends(a_, b_):
        return a_.is_finite is True and b_.is_finite is True
    if _non_analytic(f_, x):
        return True
    t = _variable(x, a_, b_)
    g = _xr(f_, {x: t})
    if _complex_powers(g, x, t):
        return True
    compositions = _compositions(f_, x)
    if compositions:
        return True
    return negative_bases and _negative_bases(g, t, a_, b_)


# ---------------------------------------------------------------------------
# segments and bound variables

def segment_integrand(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike) -> Optional[tuple[Expr, Symbol]]:
    """``(g, t)`` with ``Integral(f, (x, a, b))`` along the straight segment
    from the complex number ``a`` to ``b`` equal to ``Integral(g, (t, 0,
    1))``: ``x = a + (b - a)*t``, ``g = (b - a)*f(a + (b - a)*t)``, ``t``
    a positive dummy; ``None`` unless both ends are finite numbers and one
    is not real.

    >>> from sympy_extras.core import Symbol, I
    >>> from sympy_extras.functions.elementary.complexes import im
    >>> from sympy_extras.integrals.realparts import segment_integrand
    >>> z = Symbol('z')
    >>> g, t = segment_integrand(im(z), z, -I, I)
    >>> g.subs(t, 1)
    2*I
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if not (a_.is_number and b_.is_number) or a_.is_finite is not True or b_.is_finite is not True \
            or a_.has(x) or b_.has(x) or _real_ends(a_, b_):
        return None
    t = _fresh('t', positive=True)
    point = add(a_, mul(add(b_, -a_), t))
    return as_expr(mul(add(b_, -a_), _xr(f_, {x: point}))), t


def bound_variable_renamed(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike) -> Optional[tuple[Expr, Symbol]]:
    """``(g, t)`` with ``t`` a new dummy and ``g = f(t)`` when an end of the
    range has the variable ``x`` itself (``Integral(1/z, (z, 1, z))``, the
    ``z`` of the end being free and the integrand's bound): the integral
    is ``Integral(g, (t, a, b))``; ``None`` when no end has ``x``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals.realparts import bound_variable_renamed
    >>> z = Symbol('z')
    >>> g, t = bound_variable_renamed(1/z, z, 1, z)
    >>> g == 1/t
    True
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if not (a_.has(x) or b_.has(x)):
        return None
    t = _fresh(x.name)
    return _xr(f_, {x: t}), t


# ---------------------------------------------------------------------------
# polar forms on a piece

def _unit(angle: Expr) -> Expr:
    """``exp(I*angle)``, as ``cos(angle) + I*sin(angle)`` when both are
    algebraic numbers in radicals (``angle`` a rational multiple of ``pi``
    whose cosine the core writes out)."""
    q = as_expr(angle / pi)
    if isinstance(q, Rational):
        c, s = cos(angle), sin(angle)
        if not c.has(Cos, Sin) and not s.has(Cos, Sin):
            return add(c, mul(I, s))
    return exp(mul(I, angle))


class _Polar:
    """``constant * prod(P**r) * exp(I*phase)`` with ``constant`` a positive
    constant, each ``P`` positive on the piece, each ``r`` and the
    ``phase`` real constants."""

    __slots__ = ('constant', 'factors', 'phase')

    def __init__(self, constant: Expr, factors: tuple[tuple[Expr, Expr], ...], phase: Expr) -> None:
        self.constant: Final[Expr] = constant
        self.factors: Final[tuple[tuple[Expr, Expr], ...]] = factors
        self.phase: Final[Expr] = phase

    def times(self, other: _Polar) -> _Polar:
        return _Polar(mul(self.constant, other.constant), self.factors + other.factors,
                      add(self.phase, other.phase))

    def modulus(self) -> Expr:
        return mul(self.constant, *[pow(P, r) for P, r in self.factors])


class _PieceForm:
    """The rewriting of an integrand on a piece of the range where the real
    functions ``signs`` has have the signs given."""

    def __init__(self, t: Symbol, sample: Expr, signs: dict[Expr, int]) -> None:
        self.t: Final[Symbol] = t
        self.sample: Final[Expr] = sample
        self.signs: Final[dict[Expr, int]] = signs
        #: the expressions known positive on the piece (the moduli of the polar forms)
        self.positive: Final[set[Expr]] = set()
        #: the expressions known nonnegative (absolute values, sums of squares)
        self.nonnegative: Final[set[Expr]] = set()

    # -- the parts of the constants and the phases ------------------------

    def _real(self, e: Expr) -> bool:
        if e.is_extended_real is True:
            return True
        return False

    def principal(self, theta: Expr) -> Expr:
        """The representative of the real constant ``theta`` in ``(-pi, pi]``."""
        if not self._real(theta):
            raise _Refused
        q = as_expr(cancel(theta / pi)) if theta.free_symbols else as_expr(theta / pi)
        if isinstance(q, Rational):
            fraction = Fraction(q.p, q.q)
            k = math.ceil((fraction - 1) / 2)
            return as_expr(q - 2 * k) * pi
        if theta.is_number:
            value = _real_number(as_expr((theta - pi) / (2 * pi)))
            if value is None or abs(value - mpmath.nint(value)) < mpmath.mpf(10)**-20:
                raise _Refused
            return as_expr(theta - 2 * pi * int(mpmath.ceil(value)))
        return as_expr(theta - 2 * pi * ceiling(cancel((theta - pi) / (2 * pi))))

    def _constant_polar(self, c: Expr) -> _Polar:
        if c.is_zero is not False:
            raise _Refused
        if c.is_extended_positive is True:
            return _Polar(c, (), S.Zero)
        if c.is_extended_negative is True:
            return _Polar(as_expr(-c), (), pi)
        modulus, phase = abs_(c), arg(c)
        if modulus.has(Abs, Arg, Re, Im) or phase.has(Abs, Arg, Re, Im, Atan2) or not self._real(phase) \
                or modulus.is_extended_positive is not True:
            raise _Refused
        return _Polar(modulus, (), phase)

    # -- polar forms -------------------------------------------------------

    def sign_of(self, e: Expr) -> Optional[int]:
        """The sign of the real function ``e`` on the piece: from the table
        of the signs read at the sample, or known to the core."""
        if e in self.signs:
            return self.signs[e]
        negated = as_expr(-e)
        if negated in self.signs:
            return -self.signs[negated]
        if e in self.positive:
            return 1
        if e.is_extended_positive is True:
            return 1
        if e.is_extended_negative is True:
            return -1
        return None

    def polar(self, e: Expr) -> Optional[_Polar]:
        """The polar form of ``e`` on the piece, ``None`` when it has none."""
        t = self.t
        if isinstance(e, Exp):
            parts = self.cartesian(_argument(e))
            if parts is None or parts[1].has(t):
                return None
            real, imaginary = parts
            if not self._real(imaginary):
                return None
            if real.has(t):
                return _Polar(S.One, ((exp(real), S.One),), imaginary)
            return _Polar(exp(real), (), imaginary)
        if e.has(t):
            if e in self.nonnegative or isinstance(e, Abs):
                return _Polar(S.One, ((e, S.One),), S.Zero)
            if _real_valued(e, t):
                sign_ = self.sign_of(e)
                if sign_ == 1:
                    return _Polar(S.One, ((e, S.One),), S.Zero)
                if sign_ == -1:
                    return _Polar(S.One, ((as_expr(-e), S.One),), pi)
        if isinstance(e, Mul):
            result = _Polar(S.One, (), S.Zero)
            for factor in e.args:
                part = self.polar(as_expr(factor))
                if part is None:
                    return None
                result = result.times(part)
            return result
        if not e.has(t):
            try:
                return self._constant_polar(e)
            except _Refused:
                return None
        if isinstance(e, Pow) and not e.exp.has(t):
            inner = self.polar(e.base)
            if inner is None:
                return None
            exponent = e.exp
            if exponent.is_integer is True:
                return _Polar(pow(inner.constant, exponent), tuple((P, mul(r, exponent)) for P, r in inner.factors),
                              mul(inner.phase, exponent))
            if not self._real(exponent):
                return None
            try:
                theta = self.principal(inner.phase)
            except _Refused:
                return None
            return _Polar(pow(inner.constant, exponent), tuple((P, mul(r, exponent)) for P, r in inner.factors),
                          mul(theta, exponent))
        if isinstance(e, Add):
            factored = factor_terms(e)
            if isinstance(factored, Mul):
                return self.polar(factored)
        return None

    def cartesian(self, e: Expr) -> Optional[tuple[Expr, Expr]]:
        """The real and imaginary parts of ``e`` on the piece, by complex
        expansion with the positive factors as positive symbols."""
        rule: dict[Basic, Basic] = {}
        back: dict[Basic, Basic] = {}
        for P in sorted(self.positive | self.nonnegative, key=lambda p: -len(str(p))):
            if P.has(self.t) and e.has(P):
                q = _fresh('q', positive=True) if P in self.positive else _fresh('q', nonnegative=True)
                rule[P] = q
                back[q] = P
        for P, s in self.signs.items():
            if P not in rule and e.has(P) and not (P == self.t and self.t.is_extended_real is True
                                                   and self.t.is_zero is False):
                q = _fresh('q', positive=True)
                rule[P] = q if s > 0 else -q
                back[q] = P if s > 0 else -P
        atomized = _xr(e, rule) if rule else e
        parts = as_real_imag(atomized)
        if parts is None:
            return None
        real, imaginary = parts
        for part in (real, imaginary):
            for node in part.atoms(Re, Im, Arg, Conjugate):
                if node.free_symbols & ({self.t} | set(back)):
                    return None
        if back:
            real, imaginary = _xr(real, back), _xr(imaginary, back)
        return real, imaginary

    # -- the rewriting -----------------------------------------------------

    def _positive_power(self, P: Expr, e: Expr) -> Expr:
        """``P**e`` for a ``P`` positive on the piece; a monomial ``c*tan(w/2)**k``
        in the half angle (``sin(w)/(1 - cos(w))`` is ``1/tan(w/2)``) as
        ``|c|**e*|sin(w/2)|**(k*e)*|cos(w/2)|**(-k*e)``, the signs of
        ``sin(w/2)`` and ``cos(w/2)`` read at the sample (their zeros are
        zeros or poles of ``P``, ends of the piece): a product of powers of
        sines and cosines, which the definite integrator has in Euler's
        beta function."""
        if e.is_integer is True or not P.has(Sin, Cos, Tan, Cot):
            return pow(P, e)
        found = _weierstrass(P, self.t)
        if found is None:
            return pow(P, e)
        R, s, w = found
        numerator, denominator = R.as_numer_denom()
        c_numerator, k_numerator = numerator.as_coeff_exponent(s)
        c_denominator, k_denominator = denominator.as_coeff_exponent(s)
        if c_numerator.has(s) or c_denominator.has(s) or not isinstance(k_numerator, Integer) \
                or not isinstance(k_denominator, Integer) \
                or not _equal(numerator, mul(c_numerator, pow(s, k_numerator))) \
                or not _equal(denominator, mul(c_denominator, pow(s, k_denominator))):
            return pow(P, e)
        k = int(k_numerator) - int(k_denominator)
        half_sine, half_cosine = sin(w / 2), cos(w / 2)
        sine_sign, cosine_sign = _sign_at(half_sine, self.t, self.sample), _sign_at(half_cosine, self.t, self.sample)
        if k == 0 or sine_sign is None or cosine_sign is None:
            return pow(P, e)
        c = as_expr(c_numerator / c_denominator * Integer((sine_sign * cosine_sign)**abs(k)))
        if c.is_extended_positive is not True:
            return pow(P, e)
        return mul(pow(c, e), pow(mul(Integer(sine_sign), half_sine), mul(Integer(k), e)),
                   pow(mul(Integer(cosine_sign), half_cosine), mul(Integer(-k), e)))

    def _power(self, polar: _Polar, exponent: Expr) -> Expr:
        theta = self.principal(polar.phase)
        factors: list[Expr] = []
        for P, r in polar.factors:
            self.positive.add(P)
            factors.append(self._positive_power(P, mul(r, exponent)))
        return mul(pow(polar.constant, exponent), *factors, _unit(mul(exponent, theta)))

    def _logarithm(self, polar: _Polar) -> Expr:
        theta = self.principal(polar.phase)
        terms: list[Expr] = [log(polar.constant), mul(I, theta)]
        for P, r in polar.factors:
            self.positive.add(P)
            terms.append(mul(r, log(P)))
        return add(*terms)

    def _part(self, kind: type[Expr], inner: Expr) -> Expr:
        t = self.t
        if _real_valued(inner, t):
            if kind in (Re, Conjugate):
                return inner
            if kind is Im:
                return S.Zero
            sign_ = self.sign_of(inner)
            if kind is Abs:
                found = abs_(inner) if sign_ is None else mul(Integer(sign_), inner)
                self.nonnegative.add(found)
                return found
            if kind is Sign:
                return sign(inner) if sign_ is None else Integer(sign_)
            if sign_ is not None:
                return S.Zero if sign_ > 0 else pi
            raise _Refused
        polar = self.polar(inner)
        if polar is not None:
            modulus = polar.modulus()
            for P, _ in polar.factors:
                self.positive.add(P)
            if kind is Abs:
                self.nonnegative.add(modulus)
                return modulus
            if kind is Re:
                return mul(modulus, cos(polar.phase))
            if kind is Im:
                return mul(modulus, sin(polar.phase))
            if kind is Conjugate:
                return mul(modulus, _unit(mul(-1, polar.phase)))
            if kind is Sign:
                return _unit(polar.phase)
            return self.principal(polar.phase)
        parts = self.cartesian(inner)
        if parts is None:
            raise _Refused
        real, imaginary = parts
        if kind is Re:
            return real
        if kind is Im:
            return imaginary
        if kind is Conjugate:
            return add(real, mul(-1, I, imaginary))
        if imaginary == 0:
            if kind is Abs:
                found = abs_(real)
                self.nonnegative.add(found)
                return found
            if kind is Sign:
                return sign(real)
            raise _Refused
        square = expand(add(pow(real, Integer(2)), pow(imaginary, Integer(2))))
        self.nonnegative.add(square)
        modulus = sqrt(square)
        self.nonnegative.add(modulus)
        if kind is Abs:
            return modulus
        if kind is Sign:
            return mul(inner, pow(modulus, Integer(-1)))
        raise _Refused

    def _real_form(self, e: Expr) -> Expr:
        """``e``, a function which is real on the piece although its form
        is not (``exp(I*t) + 2 + exp(-I*t)``), in a real form, its real part;
        raises :class:`_Refused` when it is not real (a base or an argument
        whose polar form has a phase which is not constant: its principal
        branch may jump on the piece)."""
        parts = self.cartesian(e)
        if parts is None or parts[1] != 0:
            raise _Refused
        return parts[0]

    def rewrite(self, e: Expr) -> Expr:
        """``e`` on the piece without the non-analytic functions and with
        the principal branches written out; raises :class:`_Refused`."""
        t = self.t
        if not e.has(t) or e == t:
            return e
        if isinstance(e, Pow):
            base, exponent = e.base, e.exp
            if exponent.has(t):
                if not base.has(t):
                    if base.is_extended_positive is True:
                        return pow(base, self.rewrite(exponent))
                    # the principal power c**g = exp(g*Log(c))
                    return exp(mul(self.rewrite(exponent), log(base)))
                return self.rewrite(exp(mul(exponent, log(base))))
            inner = self.rewrite(base)
            if exponent.is_integer is True:
                return pow(inner, exponent)
            if inner.is_extended_nonnegative is True or inner in self.positive or inner in self.nonnegative:
                return pow(inner, exponent)
            if _real_valued(inner, t) and self.sign_of(inner) != -1:
                # a real base positive on the piece, or whose sign is not
                # known there: as it is
                return pow(inner, exponent)
            polar = self.polar(inner)
            if polar is None:
                return pow(self._real_form(inner), exponent)
            return self._power(polar, exponent)
        if isinstance(e, Log):
            inner = self.rewrite(_argument(e))
            if inner.is_extended_positive is True or inner in self.positive:
                return log(inner)
            if _real_valued(inner, t) and self.sign_of(inner) != -1:
                return log(inner)
            polar = self.polar(inner)
            if polar is None:
                return log(self._real_form(inner))
            return self._logarithm(polar)
        if isinstance(e, _PARTS):
            return self._part(type(e), self.rewrite(_argument(e)))
        if isinstance(e, Exp):
            return exp(self.rewrite(_argument(e)))
        if isinstance(e, Piecewise):
            raise _Refused
        rewritten = tuple(self.rewrite(as_expr(term)) if isinstance(term, Expr) else term for term in e.args)
        if all(new is old for new, old in zip(rewritten, e.args)):
            return e
        return as_expr(e._evaluated(rewritten))


# ---------------------------------------------------------------------------
# the signs and the pieces

def _decomposed(B: Expr, t: Symbol, into: list[Expr]) -> None:
    """The real functions of ``t`` whose signs decide the polar form of
    ``B``, appended to ``into``."""
    if not B.has(t):
        return
    if _real_valued(B, t):
        if B.is_extended_positive is not True and B.is_extended_negative is not True and B not in into:
            into.append(B)
        return
    if isinstance(B, Mul):
        for factor in B.args:
            _decomposed(as_expr(factor), t, into)
    elif isinstance(B, Pow) and not B.exp.has(t):
        _decomposed(B.base, t, into)
    elif isinstance(B, Add):
        factored = factor_terms(B)
        if isinstance(factored, Mul):
            _decomposed(factored, t, into)


def _sign_functions(f: Expr, t: Symbol) -> tuple[list[Expr], list[Expr]]:
    """The real functions of ``t`` whose signs the rewriting needs: those of
    the complex bases of powers and arguments of logarithms (required) and
    the others (the real bases, the arguments of ``re``, ``Abs``, ...:
    optional, the rewriting goes on without them)."""
    required: list[Expr] = []
    optional: list[Expr] = []
    for node in preorder_traversal(f):
        if isinstance(node, Pow) and node.base.has(t) and node.exp.is_integer is not True:
            base = node.base
            into = optional if _real_valued(base, t) else required
            _decomposed(base, t, into)
        elif isinstance(node, Log) and node.has(t):
            argument = _argument(node)
            _decomposed(argument, t, optional if _real_valued(argument, t) else required)
        elif isinstance(node, _PARTS) and node.has(t):
            _decomposed(_argument(node), t, optional)
    return required, [F for F in optional if F not in required]


def _multiple_angle(n: int, s: Symbol) -> tuple[Expr, Expr]:
    """``(cos(n*w), sin(n*w))`` as rational functions of ``s = tan(w/2)``:
    the parts of ``((1 + I*s)**2/(1 + s**2))**n``."""
    real: list[Expr] = []
    imaginary: list[Expr] = []
    for k in range(2 * abs(n) + 1):
        term = mul(Integer(math.comb(2 * abs(n), k)), pow(s, Integer(k)))
        if k % 2 == 0:
            real.append(mul(Integer(1 if k % 4 == 0 else -1), term))
        else:
            imaginary.append(mul(Integer(1 if k % 4 == 1 else -1), term))
    denominator = pow(add(S.One, pow(s, Integer(2))), Integer(abs(n)))
    sine = mul(add(*imaginary), pow(denominator, Integer(-1)))
    return mul(add(*real), pow(denominator, Integer(-1))), sine if n > 0 else mul(-1, sine)


def _trigonometric_points(F: Expr, t: Symbol, left: Expr, right: Expr) -> Optional[list[Expr]]:
    """Points of ``(left, right)`` among which are all the real zeros and
    poles of ``F``, a rational function of the sines and cosines of the
    multiples ``n*w`` of one linear ``w = alpha*t + beta`` (a finite range
    with numerical ends): by ``s = tan(w/2)`` (``sin(n*w)``, ``cos(n*w)``
    are the parts of ``((1 + I*s)/(1 - I*s))**n``) ``F`` is a rational
    function ``R(s)``, whose zeros and poles are among the real roots of
    the numerator and the denominator of ``R``, and ``w = pi`` (``s =
    oo``); each gives ``w = 2*atan(s_j) + 2*k*pi``. ``None`` when ``F`` is
    not of that form."""
    if left in (oo, -oo) or right in (oo, -oo):
        return None
    nodes = [node for node in F.atoms(Sin, Cos, Tan, Cot, Sec, Csc) if node.has(t)]
    if not nodes:
        return None
    slopes: list[tuple[Basic, Expr, Expr]] = []
    for node in nodes:
        u = _argument(node)
        slope = diff(u, t)
        offset = expand(u - slope * t)
        if slope.has(t) or offset.has(t) or _real_number(slope) is None or _real_number(offset) is None \
                or slope.is_zero is not False:
            return None
        slopes.append((node, slope, offset))
    base_slope, base_offset = slopes[0][1], slopes[0][2]
    ratios: list[Fraction] = []
    for _, slope, _ in slopes:
        ratio = as_expr(slope / base_slope)
        if not isinstance(ratio, Rational):
            return None
        ratios.append(Fraction(ratio.p, ratio.q))
    common = Fraction(math.gcd(*[q.numerator for q in ratios]), math.lcm(*[q.denominator for q in ratios]))
    first = ratios[0] / common
    if first.denominator != 1:
        return None
    # every argument is n*w for an integer n, w = w_slope*t + w_offset
    w_slope = as_expr(base_slope * Rational(common.numerator, common.denominator))
    w_offset = as_expr(base_offset / Integer(first.numerator))
    s = _fresh('s')
    rule: dict[Basic, Basic] = {}
    for (node, _, _), ratio_ in zip(slopes, ratios):
        n = ratio_ / common
        if n.denominator != 1:
            return None
        multiple = int(n.numerator)
        if not _equal(as_expr(_argument(node) - Integer(multiple) * (w_slope * t + w_offset)), S.Zero):
            return None
        cosine, sine = _multiple_angle(multiple, s)
        if isinstance(node, Sin):
            rule[node] = sine
        elif isinstance(node, Cos):
            rule[node] = cosine
        elif isinstance(node, Tan):
            rule[node] = mul(sine, pow(cosine, Integer(-1)))
        elif isinstance(node, Cot):
            rule[node] = mul(cosine, pow(sine, Integer(-1)))
        elif isinstance(node, Sec):
            rule[node] = pow(cosine, Integer(-1))
        else:
            rule[node] = pow(sine, Integer(-1))
    replaced = _xr(F, rule)
    if replaced.has(t) or replaced.free_symbols - {s}:
        return None
    try:
        numerator, denominator = cancel(replaced).as_numer_denom()
        roots = real_roots(expand(numerator), s) + real_roots(expand(denominator), s)
    except (ValueError, TypeError, ArithmeticError, NotImplementedError, BasePolynomialError):
        return None
    angles: list[Expr] = [pi]
    for root in roots:
        angle = as_expr(2 * atan(root))
        if all(not _equal(angle, other) for other in angles):
            angles.append(angle)
    lower, upper = _real_number(left), _real_number(right)
    alpha, beta = _real_number(w_slope), _real_number(w_offset)
    if lower is None or upper is None or alpha is None or beta is None:
        return None
    turns = sorted([(alpha * lower + beta) / (2 * mpmath.pi), (alpha * upper + beta) / (2 * mpmath.pi)])
    if turns[1] - turns[0] > _MOST_PIECES:
        return None
    points: list[Expr] = []
    for angle in angles:
        for k in range(int(mpmath.floor(turns[0])) - 1, int(mpmath.ceil(turns[1])) + 2):
            points.append(as_expr((angle + 2 * k * pi - w_offset) / w_slope))
    return _ordered_inside(points, left, right)


def _zeros_and_poles(F: Expr, t: Symbol, left: Expr, right: Expr,
                     assumptions: Assumptions) -> Optional[list[Expr]]:
    """The real zeros and poles of ``F`` strictly inside ``(left, right)``,
    sorted (with other points, for a trigonometric ``F``); ``None`` when
    they cannot be listed exactly."""
    if F.has(Floor, Ceiling, Frac, Sign, Heaviside, Piecewise, Abs, Re, Im, Arg, Conjugate):
        return None
    if F.has(Sin, Cos, Tan, Cot, Sec, Csc):
        return _trigonometric_points(F, t, left, right)
    facts: list[Boolean] = []
    if left != -oo:
        facts.append(t > left)
    if right != oo:
        facts.append(t < right)
    budget = None if settings.timeout is None else settings.timeout / 8
    try:
        zeros = attempt(lambda: solve(F, t, facts, domain=Reals), budget, native=True)
    except (ValueError, TypeError, NotImplementedError, ArithmeticError):
        return None
    if zeros is None:
        return None
    points = real_candidates(zeros, t)
    if points is None:
        return None
    try:
        poles = attempt(lambda: singularities(F, t, facts), budget, native=True)
    except (ValueError, TypeError, NotImplementedError, ArithmeticError):
        return None
    if poles is None:
        return None
    return _ordered_inside(points + poles, left, right)


def _sign_at(F: Expr, t: Symbol, sample: Expr) -> Optional[int]:
    value = reliable_complex(F, 30, {t: sample})
    if value is None or abs(value.imag) > 1e-20 * max(1.0, abs(value.real)) or value.real == 0:
        return None
    return 1 if value.real > 0 else -1


def _cut(pieces: list[tuple[Expr, Expr]], points: Sequence[Expr]) -> Optional[list[tuple[Expr, Expr]]]:
    """The pieces cut at the points (each strictly inside one of them)."""
    result: list[tuple[Expr, Expr]] = []
    for left, right in pieces:
        inside = _ordered_inside(points, left, right)
        if inside is None:
            return None
        ends = [left, *inside, right]
        result.extend(zip(ends[:-1], ends[1:]))
    if len(result) > _MOST_PIECES:
        return None
    return result


def _inverse_hyperbolic_logarithms(f: Expr, x: Symbol) -> Expr:
    """``f`` with ``atanh(B)`` and ``acoth(B)`` of a real function ``B`` in
    logarithms, ``(log(1 + B) - log(1 - B))/2`` and ``(log(1 + 1/B) -
    log(1 - 1/B))/2`` (their definitions, which hold on their cuts too:
    ``acoth(1/2)`` is ``atanh(1/2) - I*pi/2``): the logarithms then get
    their real forms on the pieces."""
    r = _fresh('r', real=True)
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(f):
        if isinstance(node, (Atanh, Acoth)) and node.has(x):
            B = _argument(node)
            if not _real_valued(_xr(B, {x: r}), r):
                continue
            if isinstance(node, Atanh):
                rule[node] = (log(1 + B) - log(1 - B)) / 2
            else:
                rule[node] = (log(1 + 1 / B) - log(1 - 1 / B)) / 2
    return _xr(f, rule) if rule else f


def _with_placeholders(f: Expr, compositions: Sequence[_Composition]) -> Expr:
    """``f`` with each composition, real and continuous on a piece, as a
    real symbol (the signs of the functions around it do not depend on its
    form)."""
    if not compositions:
        return f
    rule: dict[Basic, Basic] = {c.node: _fresh('c', real=True) for c in compositions}
    return _xr(f, rule)


class RealPiece:
    """A piece ``(left, right)`` of the range with the integrand in the
    real ``variable`` on it."""

    __slots__ = ('left', 'right', 'variable', 'integrand')

    def __init__(self, left: Expr, right: Expr, variable: Symbol, integrand: Expr) -> None:
        self.left: Final[Expr] = left
        self.right: Final[Expr] = right
        self.variable: Final[Symbol] = variable
        self.integrand: Final[Expr] = integrand

    def __repr__(self) -> str:
        return 'RealPiece(%s, %s, %s, %s)' % (self.left, self.right, self.variable, self.integrand)


class RealForm:
    """The pieces of a range with the integrand on each, holding under
    ``condition`` (``element(a, Reals)`` for the symbols the polar forms
    took real)."""

    __slots__ = ('pieces', 'condition')

    def __init__(self, pieces: Sequence[RealPiece], condition: Boolean = true) -> None:
        self.pieces: Final[tuple[RealPiece, ...]] = tuple(pieces)
        self.condition: Final[Boolean] = condition

    def __repr__(self) -> str:
        return 'RealForm(%s, %s)' % (list(self.pieces), self.condition)


def _agrees(f: Expr, x: Symbol, g: Expr, t: Symbol, left: Expr, right: Expr,
            values: dict[Basic, Basic]) -> bool:
    """Whether the rewritten integrand ``g`` has the values of ``f`` at two
    points of the piece (``True`` when the numerical checks are off or no
    value is reliable)."""
    if not settings.numerical_checks:
        return True
    for point in _samples(left, right, _CHECKS):
        rule_f: dict[Basic, Basic] = {x: point, **values}
        rule_g: dict[Basic, Basic] = {t: point, **values}
        expected = reliable_complex(_xr(f, rule_f), 30) if not _xr(f, rule_f).free_symbols else None
        got = reliable_complex(_xr(g, rule_g), 30) if not _xr(g, rule_g).free_symbols else None
        if expected is None or got is None:
            continue
        if abs(expected - got) > 1e-10 * max(1.0, abs(expected)):
            return False
    return True


def _parameter_samples(symbols: Sequence[Symbol]) -> dict[Basic, Basic]:
    """Values of the parameters for the checks of the rewritten integrands:
    irrational-looking rationals, real."""
    values: dict[Basic, Basic] = {}
    for i, s in enumerate(symbols):
        value = Rational(37 + 11 * i, 13)
        values[s] = as_expr(-value) if s.is_extended_negative is True else value
    return values


def real_form(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
              assumptions: Assumptions = None) -> Optional[RealForm]:
    """The integrand of ``Integral(f, (x, a, b))`` over a real range with
    numerical ends, piece by piece, without ``re``, ``im``, ``conjugate``,
    ``Abs`` and ``sign`` of complex functions, with the principal powers
    and logarithms of negative and complex bases in their polar forms and
    the inverse trigonometric functions of trigonometric ones as linear
    functions (see the module docstring); ``None`` when a step has no exact
    form. Each piece has a dummy variable of its own.

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.functions.elementary.complexes import abs_
    >>> from sympy_extras.integrals.realparts import real_form
    >>> z = Symbol('z')
    >>> form = real_form(abs_(1 + (-z)**Rational(-1, 3)), z, 0, 1)
    >>> [piece.integrand.subs(piece.variable, 8) for piece in form.pieces]
    [sqrt(7)/2]
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if not _real_ends(a_, b_) or not (a_.is_number or a_ in (oo, -oo)) or not (b_.is_number or b_ in (oo, -oo)):
        return None
    lower, upper = _end_value(a_), _end_value(b_)
    if lower is None or upper is None or not lower < upper:
        return None
    original = f_
    f_ = _inverse_hyperbolic_logarithms(f_, x)
    compositions = _compositions(f_, x)
    if compositions is None:
        return None
    points: list[Expr] = []
    for composition in compositions:
        found = composition.breakpoints(a_, b_)
        if found is None:
            return None
        points.extend(found)
    pieces = _cut([(a_, b_)], points)
    if pieces is None:
        return None
    placeholder = _with_placeholders(f_, compositions)
    # the zeros of the sign functions, found again on the pieces with the
    # signs of the variable they have (1 - x**(1/3) is real on (0, 1) only)
    for _ in range(2):
        cut_again: list[Expr] = []
        refined: list[tuple[Expr, Expr]] = []
        for left, right in pieces:
            t = _variable(x, left, right)
            g = _xr(placeholder, {x: t})
            required, optional = _sign_functions(g, t)
            inside: list[Expr] = []
            for F in required + optional:
                found = _zeros_and_poles(F, t, left, right, assumptions)
                if found is None:
                    if F in required:
                        return None
                    continue
                inside.extend(found)
            more = _cut([(left, right)], inside)
            if more is None:
                return None
            refined.extend(more)
            cut_again.extend(inside)
        pieces = refined
        if not cut_again:
            break
    parameters = sorted(f_.free_symbols - {x}, key=lambda s: s.name)
    unknown = [p for p in parameters if p.is_extended_real is not True
               and ask(element(p, Reals), assumptions) is not True]
    for real_symbols in ([], unknown) if unknown else ([],):
        form = _pieces_form(f_, original, x, pieces, compositions, real_symbols, parameters)
        if form is not None:
            return form
    return None


def _pieces_form(f: Expr, original: Expr, x: Symbol, pieces: Sequence[tuple[Expr, Expr]],
                 compositions: Sequence[_Composition], real_symbols: Sequence[Symbol],
                 parameters: Sequence[Symbol]) -> Optional[RealForm]:
    """The rewritten integrand ``f`` on each piece, the symbols of
    ``real_symbols`` taken real, checked against the ``original``
    integrand."""
    taken: dict[Basic, Basic] = {s: _fresh(s.name, real=True) for s in real_symbols}
    back: dict[Basic, Basic] = {v: s for s, v in taken.items()}
    g0 = _xr(f, taken) if taken else f
    replaced: list[Symbol] = []
    for symbol in parameters:
        new = taken.get(symbol, symbol)
        if isinstance(new, Symbol):
            replaced.append(new)
    values = _parameter_samples(replaced)
    result: list[RealPiece] = []
    for left, right in pieces:
        t = _variable(x, left, right)
        sample = _samples(left, right, [Rational(1, 2)])[0]
        g = g0
        if compositions:
            rule: dict[Basic, Basic] = {}
            for composition in compositions:
                linear = composition.linear_form(x, sample)
                if linear is None:
                    return None
                rule[_xr(composition.node, taken) if taken else composition.node] = linear
            g = _xr(g, rule)
        g = _xr(g, {x: t})
        required, optional = _sign_functions(g, t)
        signs: dict[Expr, int] = {}
        for F in required + optional:
            if F.free_symbols - {t}:
                if F in required:
                    return None
                continue
            found = _sign_at(F, t, sample)
            if found is None:
                if F in required:
                    return None
                continue
            signs[F] = found
        form = _PieceForm(t, sample, signs)
        try:
            h = form.rewrite(g)
        except _Refused:
            return None
        for node in preorder_traversal(h):
            if isinstance(node, (Re, Im, Conjugate, Arg)) and node.has(t):
                return None
        if not _agrees(_xr(original, taken) if taken else original, x, h, t, left, right, values):
            return None
        result.append(RealPiece(left, right, t, _xr(h, back) if back else h))
    condition: Boolean = true
    for s in real_symbols:
        if any(s in piece.integrand.free_symbols for piece in result):
            condition = and_(condition, element(s, Reals))
    return RealForm(result, condition)


# ---------------------------------------------------------------------------
# periodic integrands over half-lines

def _common_period(compositions: Sequence[_Composition]) -> Optional[Expr]:
    """The least common multiple of the periods in ``x`` of the
    compositions, rational multiples of ``pi``."""
    multiple: Optional[Fraction] = None
    for c in compositions:
        ratio = as_expr(c.period() / pi / abs_(c.slope))
        if not isinstance(ratio, Rational):
            return None
        fraction = Fraction(ratio.p, ratio.q)
        if multiple is None:
            multiple = fraction
        else:
            numerator = multiple.numerator * fraction.denominator
            other = fraction.numerator * multiple.denominator
            denominator = multiple.denominator * fraction.denominator
            multiple = Fraction(math.lcm(numerator, other), denominator)
    if multiple is None:
        return None
    return Rational(multiple.numerator, multiple.denominator) * pi


def _periodic_ratio(f: Expr, x: Symbol, compositions: Sequence[_Composition], T: Expr) -> Optional[Expr]:
    """``q`` with ``f(x + T) = q*f(x)``, the compositions being periodic of
    period ``T``; ``None`` when the quotient is not a constant."""
    rule: dict[Basic, Basic] = {c.node: _fresh('c', real=True) for c in compositions}
    h = _xr(f, rule)
    if h == 0:
        return None
    shifted = _xr(h, {x: x + T})
    try:
        ratio = powsimp(as_expr(shifted / h), deep=True)
        ratio = cancel(expand(ratio)) if ratio.has(x) else ratio
    except (ValueError, TypeError, ArithmeticError):
        return None
    if ratio.has(x) or ratio.free_symbols & set(rule.values()):
        return None
    return ratio


# ---------------------------------------------------------------------------
# the integral

def _default_callback(assumptions: Assumptions) -> IntegrateCallback:
    def integrate(g: Expr, t: Symbol, lower: Expr, upper: Expr) -> Optional[ConditionalValue]:
        from .definite import conditional_integral
        return conditional_integral(g, t, lower, upper, assumptions)
    return integrate


def _finite_value(found: Optional[ConditionalValue]) -> Optional[ConditionalValue]:
    if found is None or found.value.has(oo, -oo, zoo, nan):
        return None
    return found


def _integrate_form(form: RealForm, integrate: IntegrateCallback) -> Optional[ConditionalValue]:
    total = ConditionalValue(S.Zero, form.condition)
    for piece in form.pieces:
        found = _finite_value(integrate(piece.integrand, piece.variable, piece.left, piece.right))
        if found is None:
            return None
        total = total.add(found)
    return total


def _real_range_integral(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                         integrate: IntegrateCallback, depth: int = 0) -> Optional[ConditionalValue]:
    lower, upper = _end_value(a), _end_value(b)
    if lower is None or upper is None:
        return None
    if lower > upper:
        found = _real_range_integral(f, x, b, a, assumptions, integrate, depth)
        return None if found is None else found.scaled(S.NegativeOne)
    if lower == upper:
        return ConditionalValue(S.Zero)
    compositions = _compositions(f, x)
    if compositions is None:
        return None
    if compositions and (a == -oo or b == oo):
        if depth > 1:
            return None
        if a == -oo and b == oo:
            left = _real_range_integral(f, x, -oo, S.Zero, assumptions, integrate, depth + 1)
            right = None if left is None else _real_range_integral(f, x, S.Zero, oo, assumptions, integrate,
                                                                   depth + 1)
            return None if left is None or right is None else left.add(right)
        if a == -oo:
            # x = -y over (-b, oo)
            return _real_range_integral(_xr(f, {x: -x}), x, as_expr(-b), oo, assumptions, integrate, depth + 1)
        T = _common_period(compositions)
        if T is None:
            return None
        q = _periodic_ratio(f, x, compositions, T)
        q_value = None if q is None else reliable_complex(q, 20)
        if q is None or q_value is None or abs(q_value) >= 1 - 1e-12:
            return None
        period = _real_range_integral(f, x, a, as_expr(a + T), assumptions, integrate, depth + 1)
        if period is None:
            return None
        return period.scaled(1 / (1 - q))
    form = real_form(f, x, a, b, assumptions)
    if form is None:
        return None
    found = _integrate_form(form, integrate)
    if found is None or not settings.numerical_checks:
        return found
    # the value against a quadrature split at the ends of the pieces (a
    # disagreement refuses it; an inconclusive check within a quarter of
    # the time limit does not)
    from .definite import verify_numerically
    inside = [piece.right for piece in form.pieces[:-1]]
    value = found.value
    budget = None if settings.timeout is None else settings.timeout / 4
    verdict = attempt(lambda: verify_numerically(value, f, x, a, b, assumptions, inside=inside), budget,
                      native=True)
    return None if verdict is False else found


def real_parts_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike, assumptions: Assumptions = None,
                        integrate: Optional[IntegrateCallback] = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for an integrand with ``re``, ``im``,
    ``conjugate``, ``Abs``, ``sign`` or ``arg`` of complex functions,
    principal powers and logarithms of negative or complex bases, powers
    of negative constants to functions of ``x``, or inverse trigonometric
    functions of trigonometric ones, over a real range or the straight
    segment between complex ends (see the module docstring for the
    method): the value with the condition under which it holds, ``None``
    when the method does not apply or a piece has no value.

    Parameters
    ==========

    f : Expr
        The integrand.
    x : Symbol
        The variable.
    a, b : Expr
        The ends: real numbers, ``-oo``, ``oo``, or complex numbers (the
        straight segment from ``a`` to ``b``).
    assumptions : Boolean or list of Booleans, optional
        Assumptions on the parameters, as statements.
    integrate : callable, optional
        ``integrate(g, t, lower, upper)`` integrates the rewritten
        integrand of a piece: a :class:`~.conditions.ConditionalValue` or
        ``None``; by default :func:`.definite.conditional_integral` under
        the assumptions (the definite integrator passes its own).

    Returns
    =======

    A :class:`~.conditions.ConditionalValue`: its condition is
    ``element(a, Reals)`` for the symbols which the polar forms take real
    (``(cos(x)**a)**(1/a)``), ``true`` otherwise, together with the
    conditions of the pieces. A piece which diverges gives ``None`` (the
    verdicts on divergence are the definite integrator's).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Rational, pi, oo, I
    >>> from sympy_extras.functions import exp, sin, cos, atan, log
    >>> from sympy_extras.functions.elementary.complexes import re, abs_
    >>> from sympy_extras.integrals.realparts import real_parts_integral
    >>> z = Symbol('z')
    >>> real_parts_integral(re(z)*exp(-z), z, 0, oo)
    ConditionalValue(1)
    >>> real_parts_integral(exp(-z)*atan(sin(z)/(cos(z) + 1)), z, 0, oo)
    ConditionalValue((-pi*exp(-pi) - exp(-2*pi)/2 + 1/2)/(1 - exp(-2*pi)))
    >>> real_parts_integral((-1)**z*exp(-z)*sin(z), z, 0, oo)
    ConditionalValue((-pi**2 + 2 + 2*I*pi)/(4 + pi**4))
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if not f_.has(x) or a_.has(x) or b_.has(x):
        return None
    callback = integrate if integrate is not None else _default_callback(assumptions)
    segment = segment_integrand(f_, x, a_, b_)
    if segment is not None:
        g, t = segment
        if needs_real_parts(g, t, S.Zero, S.One, negative_bases=True):
            found = _real_range_integral(g, t, S.Zero, S.One, assumptions, callback)
        elif _non_analytic(f_, x, real=False):
            # (re, im, ... of the point of the segment evaluated on it: an
            # integrand over (0, 1) which the methods take as it is)
            found = _finite_value(callback(g, t, S.Zero, S.One))
        else:
            return None
    else:
        if not needs_real_parts(f_, x, a_, b_, negative_bases=True):
            return None
        found = _real_range_integral(f_, x, a_, b_, assumptions, callback)
    if found is None:
        return None
    if found.value.is_number and found.value.has(I):
        # (the real and imaginary parts gathered: the phases of the pieces
        # written out in radicals cancel)
        expanded = expand(found.value)
        if _operations(expanded) < _operations(found.value):
            found = ConditionalValue(expanded, found.condition)
    return found
