r"""The sheets of the values given by the theorems on Meijer G-functions
when the integrand has parameters which are not positive.

The theorems of :mod:`.meijerint` give the integral of a product of
G-functions as a G-function `C\, G(\eta)` of a *polar* argument: the
parameters which are not known to be positive enter it through
``polar_lift(p)``, and `\eta` carries the sheet of the Riemann surface of
the logarithm on which the G-function is to be read (``exp_polar(2*I*pi)*
polar_lift(b)**2/4`` for `\int_0^\infty e^{b x^2 - x^4} dx`). That
G-function is right on every sheet (our numerical evaluation of a
G-function of a polar argument follows the sheet). Its expansion by
``hyperexpand`` and ``unpolarify``, however, is a formula of principal
branches (``sqrt(b)``, ``besseli(1/4, b**2/8)``): it is the integral near
the positive values of the parameters, and its analytic continuation, but
only as far as the principal branches of its functions do not jump
(sympy/sympy#32178 MD1, MD2: the formula of ``b > 0`` for every ``b``,
``expint(1, a*c)`` on the principal sheet where ``arg(a) + arg(c)`` is
beyond ``pi``).

:func:`sheet_condition` decides whether a value needs a restriction:

1. the *sector* of the value: each function with a branch point in the
   value has a *cut argument* ``u`` (the argument of ``log``, ``Ei``,
   ``expint``, ``besselk``, ..., the base of a fractional power, ``1 - z``
   for ``polylog`` and the Gauss function); when every ``u`` which contains
   parameters is a monomial `c \prod_j p_j^{k_j}` (``c`` a number,
   possibly polar, or positive), the value is analytic where every angle
   `\arg c + \sum_j k_j \arg p_j` lies in `(-\pi, \pi)`, a region which is
   connected and contains the positive values of the parameters: there it
   is the integral, by the identity theorem;
2. the value is compared with the G-function at sample values of the
   parameters (several signs and complex values of each, on both sides of
   the cuts) where the condition of the theorem holds and which are
   outside the sector (all of them when there is no sector); when they
   agree, the value stands as it is;
3. when they differ, the condition gets the sector, or, when there is no
   sector or the value differs inside it too, the principal sheets of the
   G-functions whose series have logarithms (parameters which differ by
   integers), or else the condition that the parameters are positive, each
   checked at the samples inside; failing all, the value is refused. The
   numerical value of such a G-function off its principal sheet is not
   trusted (the continuation of the logarithms of its series is not
   followed: the transform of ``bessely(0, (1/2 + I)*t)``, LT3 of
   sympy/sympy#32173): a sample there decides nothing.

A real parameter has only the signs: the condition is then that it is
positive, and the cases of :func:`.meijer_substitutions.sign_cases` give
the value for the other sign. The comparisons are numerical checks
(:data:`sympy_extras.settings.settings`): they only restrict a value, and
nothing changes when they are off.

The module works on the objects of :mod:`sympy_extras.core` and imports
no SymPy.

Examples
========

>>> from sympy_extras.core import Integer, Symbol, pi, I
>>> from sympy_extras.functions import exp, expint, exp_polar, meijerg, polar_lift
>>> from sympy_extras.functions.elementary.complexes import re
>>> from sympy_extras.integrals.meijer_sheets import sheet_condition, sector
>>> a, c = Symbol('a'), Symbol('c')
>>> sector(exp(a*c)*expint(1, a*c), [a, c])
Abs(arg(a) + arg(c)) < pi
>>> exact = meijerg((0,), (), (0, 0), (), a*polar_lift(c))
>>> sheet_condition(exp(a*c)*expint(1, a*c), exact, re(a) > 0)
Abs(arg(a) + arg(c)) < pi
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Final, Optional, Sequence

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, NonRealComparison
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, to_boolean, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import I, Integer, Rational, pi
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import gt, lt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import (Abs, Arg, Conjugate, Im, PolarLift, Re, Sign, abs_,
                                                          arg as arg_)
from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, Log
from sympy_extras.functions.elementary.hyperbolic import (Acosh, Acoth, Acsch, Asech, Asinh, Atanh, Cosh, Coth, Csch,
                                                          Sech, Sinh, Tanh)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import (Acos, Acot, Acsc, Asec, Asin, Atan, Cos, Cot, Csc, Sec,
                                                             Sin, Tan)
from sympy_extras.functions.special.bessel import (AiryAi, AiryAiPrime, AiryBi, AiryBiPrime, BesselI, BesselJ, BesselK,
                                                   BesselY, Hankel1, Hankel2)
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticK
from sympy_extras.functions.special.error_functions import (ChiNode, CiNode, EiNode, Erf, Erfc, Erfi, Expint,
                                                            FresnelC, FresnelS, LiNode, ShiNode, SiNode)
from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, UpperGamma
from sympy_extras.functions.special.hyper import Hyper, MeijerG
from sympy_extras.functions.special.zeta_functions import PolyLog
from sympy_extras.settings import settings

__all__ = ['sheet_condition', 'sector', 'cut_arguments']

#: the functions which are entire or meromorphic in their arguments: no cut
_NO_CUT: Final[tuple[type[Basic], ...]] = (
    Exp, Sin, Cos, Tan, Cot, Sec, Csc, Sinh, Cosh, Tanh, Coth, Sech, Csch, Erf, Erfc, Erfi, SiNode, ShiNode,
    FresnelS, FresnelC, AiryAi, AiryBi, AiryAiPrime, AiryBiPrime, Gamma)

#: the functions of one argument ``v`` with a branch point at ``v = 0``
_CUT_AT_ZERO: Final[tuple[type[Basic], ...]] = (Log, EiNode, CiNode, ChiNode, LiNode)

#: the inverse functions: their cut arguments, a function of ``v``
_INVERSE_CUTS: Final[dict[type[Basic], Callable[[Expr], Expr]]] = {
    Asin: lambda v: 1 - v**2, Acos: lambda v: 1 - v**2, Atanh: lambda v: 1 - v**2,
    Atan: lambda v: 1 + v**2, Asinh: lambda v: 1 + v**2, Acosh: lambda v: v - 1,
    Acoth: lambda v: 1 - 1/v**2, Asec: lambda v: 1 - 1/v**2, Acsc: lambda v: 1 - 1/v**2,
    Acot: lambda v: 1 + 1/v**2, Acsch: lambda v: 1 + 1/v**2, Asech: lambda v: 1/v - 1,
}

#: the functions which are not analytic in their arguments
_NOT_ANALYTIC: Final[tuple[type[Basic], ...]] = (Abs, Arg, Re, Im, Conjugate, Sign, Heaviside)

#: the sample values of a parameter: positive, real, complex (both sides of
#: the negative axis, the imaginary axis, moduli below and above 1)
_POSITIVE: Final[tuple[Expr, ...]] = (Rational(3, 5), Rational(5, 2), Rational(7, 3))
_REAL: Final[tuple[Expr, ...]] = (Rational(3, 5), Rational(-7, 4), Rational(5, 2), Rational(-2, 3))
_COMPLEX: Final[tuple[Expr, ...]] = (
    Rational(3, 5), Rational(-7, 4), Rational(5, 2), 2 * I / 3, -5 * I / 4, (1 + 2 * I) / 2, (-3 + I) / 2,
    (-1 - 2 * I) / 3, Rational(5, 2) - 3 * I, 3 + 2 * I, -4 - 3 * I / 2)

#: the most points at which the value is compared with the G-function, outside
#: the sector and inside a restriction
_OUTSIDE_POINTS: Final = 4
_INSIDE_POINTS: Final = 3

#: the most sample points tried for the condition
_MAX_SAMPLES: Final = 128


def _branch_argument(e: Basic, names: set[Symbol]) -> Optional[list[Expr]]:
    """The cut arguments of the node ``e`` itself (not of its arguments):
    ``[]`` for a function without branch point, ``None`` for a function
    which is not covered or not analytic in the parameters ``names``."""
    if isinstance(e, Pow):
        if not (e.base.free_symbols & names):
            # c**g = exp(g*log(c)): entire in g
            return []
        if e.exp.free_symbols & names:
            return None
        return [] if isinstance(e.exp, Integer) else [e.base]
    if isinstance(e, _NO_CUT):
        return []
    if isinstance(e, _NOT_ANALYTIC):
        return None
    if isinstance(e, Hyper):
        p, q = len(e.ap), len(e.bq)
        if p <= q:
            return []
        return [1 - e.argument] if p == q + 1 else None
    if isinstance(e, MeijerG):
        return [e.argument]
    if not isinstance(e, DefinedFunction):
        return None
    args = [as_expr(a) for a in e.args]
    if isinstance(e, _CUT_AT_ZERO) and len(args) == 1:
        return [args[0]]
    inverse = _INVERSE_CUTS.get(type(e))
    if inverse is not None and len(args) == 1:
        return [inverse(args[0])]
    if isinstance(e, (BesselJ, BesselI)):
        return [] if args[0].is_integer is True else [args[1]]
    if isinstance(e, (BesselY, BesselK, Hankel1, Hankel2, Expint)):
        return [args[1]]
    if isinstance(e, (LowerGamma, UpperGamma)):
        return [] if args[0].is_integer is True and args[0].is_positive is True else [args[1]]
    if isinstance(e, PolyLog):
        return [1 - args[1]]
    if isinstance(e, (EllipticK, EllipticE)) and len(args) == 1:
        return [1 - args[0]]
    if isinstance(e, PolarLift):
        return [args[0]]
    return None


def cut_arguments(value: Expr, parameters: Sequence[Symbol]) -> Optional[list[Expr]]:
    """The cut arguments of the functions of ``value`` which have
    ``parameters`` in their arguments: each function is analytic where its
    argument is finite and the cut argument is off the closed negative real
    axis; ``None`` when ``value`` has a function of the parameters which is
    not covered, is not analytic (``Abs``, ``arg``, ``re``) or is a
    ``Piecewise``.

    >>> from sympy_extras.core import Symbol, Rational, sqrt
    >>> from sympy_extras.functions import besseli, exp
    >>> from sympy_extras.integrals.meijer_sheets import cut_arguments
    >>> b = Symbol('b')
    >>> cut_arguments(sqrt(b)*exp(b**2/8)*besseli(Rational(1, 4), b**2/8), [b])
    [b, b**2/8]
    """
    found: list[Expr] = []
    names = set(parameters)

    def walk(e: Expr) -> bool:
        if not (e.free_symbols & names) or isinstance(e, Symbol):
            return True
        if isinstance(e, (Add, Mul)):
            return all(walk(as_expr(a)) for a in e.args)
        if isinstance(e, (Piecewise, ExpPolar)):
            return False
        cuts = _branch_argument(e, names)
        if cuts is None:
            return False
        for a in e.args:
            if isinstance(a, Expr) and not walk(a):
                return False
        for u in cuts:
            if u.free_symbols & names and u not in found:
                found.append(u)
        return True
    return found if walk(value) else None


#: the argument of a monomial along the continuation from the positive
#: values of the parameters: a constant and the coefficients of their ``arg``
Angle = tuple[Expr, dict[Symbol, Rational]]


def _angle(u: Expr, parameters: Sequence[Symbol]) -> Optional[Angle]:
    """The argument of the monomial ``u`` in the parameters along the
    continuation from their positive values, `\\arg c + \\sum_j k_j \\arg
    p_j` (the polar factors with their angles), as `(\\arg c, \\{p_j:
    k_j\\})`; ``None`` when ``u`` is not such a monomial."""
    names = set(parameters)
    constant: Expr = Integer(0)
    coefficients: dict[Symbol, Rational] = {}
    for factor in Mul.make_args(u):
        base, exponent = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, Integer(1))
        if not isinstance(exponent, Rational):
            if factor.free_symbols & names:
                return None
            base, exponent = factor, Integer(1)
        if isinstance(base, PolarLift):
            base = as_expr(base.args[0])
        if isinstance(base, Symbol) and base in names:
            total = coefficients.get(base, Integer(0)) + exponent
            if not isinstance(total, Rational):
                return None
            coefficients[base] = total
        elif isinstance(base, ExpPolar):
            theta = as_expr(base.args[0]) / I
            if theta.free_symbols or theta.is_extended_real is not True:
                return None
            constant = constant + exponent * theta
        elif base.free_symbols & names:
            return None
        elif base.is_extended_positive is True:
            continue
        elif base.is_number:
            constant = constant + exponent * arg_(base)
        else:
            return None
    return constant, {p: k for p, k in coefficients.items() if k != 0}


def sector(value: Expr, parameters: Sequence[Symbol]) -> Optional[Boolean]:
    """The region of the parameters, connected and containing their
    positive values, where ``value`` is analytic: every cut argument (see
    :func:`cut_arguments`) is a monomial whose angle (:func:`_angle`)
    lies in `(-\\pi, \\pi)`; ``None`` when a cut argument is not a
    monomial in the parameters.

    >>> from sympy_extras.core import Symbol, Rational, sqrt
    >>> from sympy_extras.functions import besseli
    >>> from sympy_extras.integrals.meijer_sheets import sector
    >>> b = Symbol('b')
    >>> sector(sqrt(b)*besseli(Rational(1, 4), b**2/8), [b])
    Abs(arg(b)) < pi/2
    """
    cuts = cut_arguments(value, parameters)
    if cuts is None:
        return None
    angles: list[Angle] = []
    for u in cuts:
        found = _angle(u, parameters)
        if found is None:
            return None
        angles.append(found)
    return _sector_of(angles, parameters)


def _sector_of(angles: Sequence[Angle], parameters: Sequence[Symbol]) -> Optional[Boolean]:
    """The region of the parameters where every angle lies in `(-\\pi,
    \\pi)`, ``None`` when the positive parameters are not inside."""
    # the interval of arg(p) for the angles of one parameter, the
    # inequalities of the others
    low: dict[Symbol, Expr] = {}
    high: dict[Symbol, Expr] = {}
    others: list[Boolean] = []
    for phi, coefficients in angles:
        if lt(abs_(phi), pi) is not true:
            # the positive parameters on a cut, or not known off it
            return None
        if len(coefficients) == 1:
            [(p, k)] = coefficients.items()
            lo, hi = (-pi - phi) / k, (pi - phi) / k
            if k.is_negative:
                lo, hi = hi, lo
            if p not in low or (lo - low[p]).is_positive:
                low[p] = lo
            if p not in high or (high[p] - hi).is_positive:
                high[p] = hi
        elif coefficients:
            angle = add(phi, *[k * arg_(p) for p, k in coefficients.items()])
            others.append(lt(abs_(angle), pi))
    conditions: list[Boolean] = []
    for p in parameters:
        if p not in low:
            continue
        lo, hi = low[p], high[p]
        if (lo + hi).is_zero is True:
            conditions.append(lt(abs_(arg_(p)), hi))
            continue
        if (lo + pi).is_positive is True:
            conditions.append(gt(arg_(p), lo))
        if (pi - hi).is_nonnegative is True:
            conditions.append(lt(arg_(p), hi))
    return and_(*conditions, *others)


def _slater_logarithms(g: MeijerG) -> bool:
    """Whether two of the parameters of ``g`` which give the series at
    ``0`` (the ``b_1, ..., b_m``) or at infinity (the ``a_1, ..., a_n``)
    differ by an integer: its series have logarithms, whose continuation to
    another sheet than the principal one our numerical evaluation does not
    follow (the integral of ``bessely(0, (1/2 + I)*t)*exp(-s*t)``, a
    G-function of ``polar_lift(s)**2/polar_lift(1/2 + I)**2``, was the
    opposite of the principal value at ``s = 2 - 3*I``, beyond ``-pi``)."""
    for group in (g.bm, g.an):
        for i, first in enumerate(group):
            for second in group[:i]:
                if (first - second).is_integer is not False:
                    return True
    return False


def _g_angles(exact: Expr, parameters: Sequence[Symbol]) -> Optional[list[Angle]]:
    """The angles of the arguments of the G-functions of ``exact`` whose
    series have logarithms (:func:`_slater_logarithms`); ``None`` when one
    is not a monomial in the parameters."""
    angles: list[Angle] = []
    for g in exact.atoms(MeijerG):
        if not isinstance(g, MeijerG) or not _slater_logarithms(g):
            continue
        found = _angle(g.argument, parameters)
        if found is None:
            return None
        if found[1]:
            angles.append(found)
    return angles


def _principal(angles: Sequence[Angle], point: dict[Symbol, Expr]) -> bool:
    """Whether every angle is in `(-\\pi, \\pi]` at ``point``."""
    for phi, coefficients in angles:
        total = reliable_complex(add(phi, *[k * arg_(point[p]) for p, k in coefficients.items()]), 15)
        if total is None or not -math.pi + 1e-9 < total.real <= math.pi + 1e-9:
            return False
    return True


def _samples(parameters: Sequence[Symbol], others: Sequence[Symbol]) -> list[dict[Symbol, Expr]]:
    """Sample values of the parameters (all combinations for one or two,
    a part of them for more) and of the positive symbols ``others``."""
    lists: list[tuple[Expr, ...]] = []
    for p in parameters:
        if p.is_integer is True:
            values: tuple[Expr, ...] = (Integer(1), Integer(-2), Integer(3))
        elif p.is_extended_real is True:
            values = _REAL
        else:
            values = _COMPLEX if len(parameters) == 1 else _COMPLEX[:7] if len(parameters) == 2 else _COMPLEX[:4]
        if p.is_extended_nonnegative is True:
            values = tuple(v for v in values if v.is_extended_nonnegative is True) or _POSITIVE
        elif p.is_extended_nonpositive is True:
            values = tuple(-v for v in _POSITIVE)
        lists.append(values)
    fixed: dict[Symbol, Expr] = {}
    for k, s in enumerate(others):
        fixed[s] = Integer(k + 2) if s.is_integer is True else Rational(2 * k + 9, 7)
    points: list[dict[Symbol, Expr]] = []
    for combination in itertools.islice(itertools.product(*lists), _MAX_SAMPLES):
        point = dict(fixed)
        point.update(zip(parameters, combination))
        points.append(point)
    return points


def _holds(condition: Boolean, point: dict[Symbol, Expr]) -> Optional[bool]:
    """Whether ``condition`` holds at ``point``, ``None`` when it is not
    decided there."""
    if condition is true:
        return True
    rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
    try:
        decided = to_boolean(condition.subs(rule))
    except (NonRealComparison, TypeError, ValueError, ArithmeticError, RecursionError):
        return None
    if isinstance(decided, BooleanTrue):
        return True
    return False if isinstance(decided, BooleanFalse) else None


#: the outcomes of a comparison of the value with the G-functions at a point
_AGREE: Final = 0
_DIFFER: Final = 1
_UNKNOWN: Final = 2
_UNTRUSTED: Final = 3


def _compare(value: Expr, exact: Expr, point: dict[Symbol, Expr], angles: Sequence[Angle]) -> int:
    """Whether ``value`` and ``exact`` agree at ``point``: ``_UNTRUSTED``
    when a G-function of ``exact`` whose series have logarithms is off its
    principal sheet there (``angles``, see :func:`_g_angles`), ``_UNKNOWN``
    when ``exact`` has no reliable value. A value which has none where
    ``exact`` has one differs (``principal_branch(a**2*exp_polar(-I*pi)/4,
    4*pi)`` in the value of ``exp(I*a*x)*Si(x)`` over ``(0, oo)`` has no
    number off the sheet of ``a**2``)."""
    if angles and not _principal(angles, point):
        return _UNTRUSTED
    two = reliable_complex(exact, 15, point)
    if two is None:
        return _UNKNOWN
    one = reliable_complex(value, 15, point)
    if one is None or abs(one - two) > 1e-8 * max(1.0, abs(two)):
        return _DIFFER
    return _AGREE


def _verdict(value: Expr, exact: Expr, points: Sequence[dict[Symbol, Expr]], most: int,
             angles: Sequence[Angle]) -> Optional[bool]:
    """``True`` when ``value`` and ``exact`` agree at the first ``most``
    of the ``points`` where both are evaluated (one at least, among the
    first ``2*most + 2`` tried), ``False`` when they differ at one,
    ``None`` when none was evaluated or a point could not be trusted."""
    agreed = 0
    tried = 0
    untrusted = False
    for point in points:
        outcome = _compare(value, exact, point, angles)
        if outcome == _UNTRUSTED:
            untrusted = True
            continue
        tried += 1
        if outcome == _DIFFER:
            return False
        if outcome == _AGREE:
            agreed += 1
        if agreed >= most or tried >= 2 * most + 2:
            break
    return True if agreed and not untrusted else None


def _positive(parameters: Sequence[Symbol]) -> Boolean:
    return and_(*[gt(p, 0) for p in parameters])


def _for_real(region: Optional[Boolean], real: Sequence[Symbol]) -> Optional[Boolean]:
    """``region`` with its real parameters positive: a real parameter has
    no continuation through the complex plane."""
    if region is None or not real:
        return region
    stand_ins = {p: Dummy(p.name, positive=True) for p in real}
    forward: dict[Basic, Basic] = {p: t for p, t in stand_ins.items()}
    back: dict[Basic, Basic] = {t: p for p, t in stand_ins.items()}
    return and_(to_boolean(to_boolean(region.subs(forward)).xreplace(back)), _positive(real))


def _restriction(value: Expr, exact: Expr, condition: Boolean, parameters: Sequence[Symbol],
                 others: Sequence[Symbol]) -> Optional[Boolean]:
    """:func:`sheet_condition` without its time limit."""
    real = [p for p in parameters if p.is_extended_real is True]
    region = _for_real(sector(value, parameters), real)
    angles = _g_angles(exact, parameters) or []
    principal = _for_real(_sector_of(angles, parameters), real) if angles else None
    samples = _samples(parameters, others)
    points = [point for point in samples if _holds(condition, point) is True]
    if not points:
        if all(_holds(condition, point) is False for point in samples):
            return true
        # a condition which the samples do not decide: the value is known
        # right in its region only
        return region
    outside = points if region is None else [point for point in points if _holds(region, point) is not True]
    if not outside:
        return true
    verdict = _verdict(value, exact, outside, _OUTSIDE_POINTS, angles)
    if verdict is True:
        return true
    # the value differs from the G-functions outside the region where it is
    # known to be right, or could not be compared there: the region (the
    # continuation from the positive parameters), the principal sheets of
    # the G-functions, or the positive parameters themselves, when the
    # value is right there
    candidates = [c for c in (region, principal) if c is not None]
    candidates.append(_positive(parameters))
    for candidate in candidates:
        inside = [point for point in points if _holds(candidate, point) is True]
        if not inside:
            continue
        found = _verdict(value, exact, inside, _INSIDE_POINTS, angles)
        if found is True or found is None and verdict is None and candidate is not principal:
            return candidate
    return None


def sheet_condition(value: Expr, exact: Expr, condition: Boolean) -> Optional[Boolean]:
    """The condition to add to ``condition`` for ``value``, the expansion
    of the G-functions ``exact`` (with polar arguments), to be their value:
    ``true`` when none is needed (``value`` agrees with ``exact`` at the
    samples outside its sector, or the numerical checks are off, or the
    comparison did not finish within a tenth of the time limit), the
    sector of ``value`` or the positivity of the parameters, whichever
    ``value`` agrees with ``exact`` on, or ``None`` when it agrees on
    neither (see the module docstring).

    >>> from sympy_extras.core import Symbol, Rational, sqrt, I, pi
    >>> from sympy_extras.functions import besseli, exp, exp_polar, meijerg, polar_lift
    >>> from sympy_extras.core.logic import true
    >>> from sympy_extras.integrals.meijer_sheets import sheet_condition
    >>> b = Symbol('b', real=True)
    >>> exact = meijerg((Rational(3, 4),), (), (0, Rational(1, 2)), (),
    ...                 exp_polar(2*I*pi)*polar_lift(b)**2/4)/(4*sqrt(pi))
    >>> value = (sqrt(pi)*sqrt(b)*exp(b**2/8)*besseli(Rational(-1, 4), b**2/8)*sqrt(2)*pi/2
    ...          + sqrt(pi)*sqrt(b)*exp(b**2/8)*besseli(Rational(1, 4), b**2/8)*sqrt(2)*pi/2)/(4*sqrt(pi))
    >>> sheet_condition(value, exact, true)
    b > 0
    """
    if not settings.numerical_checks:
        return true
    symbols = sorted((s for s in value.free_symbols | exact.free_symbols if isinstance(s, Symbol)),
                     key=lambda s: s.name)
    parameters = [s for s in symbols if s.is_extended_positive is not True]
    others = [s for s in symbols if s.is_extended_positive is True]
    if not parameters:
        return true
    budget = None if settings.timeout is None else settings.timeout / 10
    found = attempt(lambda: (_restriction(value, exact, condition, parameters, others),), budget, native=True)
    if found is None:
        return true
    return found[0]
