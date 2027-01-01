"""Integration by rewriting the integrand as Meijer G-functions.

Ported from SymPy's ``sympy.integrals.meijerint``. A function is written
as a sum of terms `C x^s G(a x^b)` by a table of representations of the
elementary and special functions as G-functions [P]_ (section 8.4) (beyond
SymPy's: the inverse trigonometric and hyperbolic functions, the Airy
functions, ``polylog(n, -t)``, the incomplete gamma functions, the
spherical Bessel and Hankel functions, the orthogonal polynomials with
their weights, each on the range where it is the principal value); a
function of a monomial which the table does not hold by its own rule
``rewrite('meijerg')``, a hypergeometric function ``pFq`` by its
G-function form, both checked numerically; or, for a function of the
table of :mod:`.mellin`, by the inversion of its Mellin transform as a
Mellin–Barnes integral (:func:`rewrite_single`); the integrals are then
theorems on G-functions:

* the indefinite integral of `t^{\\rho - 1} G(t)` is `t^\\rho` times a
  G-function with one more pair of parameters [R]_ (section 5)
  (:func:`meijerint_indefinite`);
* the integral over `(0, \\infty)` of one G-function is a quotient of
  gamma functions, its Mellin transform at `s = 1` [L]_ (section 5.6.1),
  under the conditions of [P]_ (section 2.24.2);
* the integral over `(0, \\infty)` of the product of two G-functions is a
  G-function of the ratio of their arguments [L]_ (section 5.6.2), under
  the cases of conditions of [P]_ (section 2.24.1; case 5 is left out, it
  gave values to divergent integrals), four of [L]_ and those of a
  function which vanishes on one side of a point, whose integrals need
  the series of the other one only (:func:`_truncation_cases`)
  (:func:`meijerint_definite`).

The conditions are sufficient, not necessary; they are written in
readable forms (:func:`_readable`), under what the symbols state:
``Abs(arg(a)) < pi/2`` as ``re(a) > 0``, ``b**2/a**2 < 1`` as ``a > b``
for positive ``a`` and ``b``.

Other ranges are brought to `(0, \\infty)` by translations, reflections
and Heaviside factors. The conditions come with the values: a value
holds where its condition holds.

The module works on the objects of the core (:mod:`sympy_extras.core`,
the functions of :mod:`sympy_extras.functions`) with the native
``hyperexpand``, ``gammasimp``, ``powdenest``, ``cancel`` and Mellin
transforms, and imports no SymPy. SymPy's recursive Mellin transform of
a product (the Mellin transform computed by the two-function theorem,
then inverted) is not ported: the representations which are not in the
table come from the Mellin transforms of the kernels of :mod:`.mellin`,
inverted by :func:`.slater.mellin_barnes`, and are checked numerically
when they have no parameters.

The inverse Laplace transform of `f(x)` (:func:`meijerint_inversion`) is
the integral of `C G(a x^b)` along a vertical line, `C t^{-1}` times a
Fox H-function which is a G-function for a rational `b` [L]_
(sections 5.7–5.10, with the conditions of the theorems there, or those
of the convergence of the forward transform of the result); the
exponential factors `e^{-cx}`, `c >= 0`, are shifts of the result. The
rules of :mod:`.meijer_transforms` (powers, sums, completed squares,
partial fractions, quotients of gamma functions, the derivative rule) take
over when the rewriting fails.

Examples
========

>>> from sympy_extras.core import symbols, oo, Integer
>>> from sympy_extras.functions import exp, sin, besselj
>>> from sympy_extras.integrals.meijerint import meijerint_definite, meijerint_indefinite
>>> x = symbols('x')
>>> meijerint_indefinite(sin(x), x)
(-cos(x), True)
>>> meijerint_definite(exp(-x**2), x, -oo, oo)
(sqrt(pi), True)
>>> meijerint_definite(exp(-x)*sin(x), x, Integer(0), oo)
(1/2, True)
>>> meijerint_indefinite(besselj(Integer(1), x), x)
(-besselj(0, x), True)

References
==========

.. [L] Y. L. Luke, *The special functions and their approximations*,
   volume 1, Academic Press, 1969.
.. [R] K. B. Roach, *Meijer G function representations*, in ISSAC '97,
   pp. 205-211, ACM, 1997.
.. [P] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, *Integrals and
   series*, vol. 3: More special functions, Gordon and Breach, 1990.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/integrals/meijerint.py, sympy/integrals/integrals.py
# (Integral._eval_integral, the meijerg=True path), sympy/integrals/transforms.py
# (_mellin_transform, _rewrite_sin, _rewrite_gamma, _inverse_mellin_transform) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing on the core; the table entries are typed records
# with callables for the computed terms and the hints; results and
# conditions are pairs instead of Piecewise with an unevaluated Integral;
# the recursive Mellin transform replaced by the kernels of .mellin;
# meijerint_inversion returns (value, condition), no InverseLaplaceTransform
# piece; the shift of a factor b**(c*x) is not applied twice, a shift the
# wrong way is refused, a term is also valid when its forward transform
# converges; _rewrite_sin puts the gammas right of the strip for a
# negative coefficient of s; a gamma over both sides of a strip is shifted.
# ---------------------------------------------------------------------
from __future__ import annotations

import cmath
import itertools
import math
from fractions import Fraction
from math import gcd, lcm
from typing import Callable, Final, Optional, Sequence

from sympy_extras.core.parameters import evaluating
from sympy_extras._numeric import reliable_value
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Atom, Basic, MatchDict, preorder_traversal
from sympy_extras.core.cache import cacheit
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import expand, expand_mul, expand_power_base, expand_trig
from sympy_extras.core.logic import (And, Boolean, BooleanFalse, BooleanFunction, BooleanLike, Or, and_, false,
                                     not_, or_, to_boolean, true)
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.evalf import to_complex
from sympy_extras.core.numbers import (Float, I, Infinity, Integer, NegativeInfinity, Rational, nan,
                                       number_from_fraction, oo, pi, zoo)
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.sorting import SortKey, default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol, Wild
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.complexes import (Abs, Arg, PeriodicArgument, PolarLift, PrincipalBranch, Re,
                                                          _unpolarify, abs_, arg as arg_, im, polar_lift, polarify,
                                                          principal_branch, re, sign, unbranched_argument, unpolarify)
from sympy_extras.functions.elementary.exponential import Exp, ExpPolar, Log, exp, exp_polar, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Coth, Csch, Sech, Sinh, Tanh, acosh, asinh, cosh, sinh
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise, piecewise_fold
from sympy_extras.functions.elementary.trigonometric import (Cos, Cot, Csc, Sec, Sin, Tan, acos, acot, asin, atan, cos,
                                                             sin, sinc)
from sympy_extras.functions.special.bessel import (airyai, airyaiprime, airybi, airybiprime, besseli, besselj, besselk,
                                                   bessely, hankel1, hankel2, jn, yn)
from sympy_extras.functions.special.delta_functions import DiracDelta, Heaviside, dirac_delta, heaviside
from sympy_extras.functions.special.elliptic_integrals import elliptic_e, elliptic_k
from sympy_extras.functions.special.error_functions import (Chi, Ci, Ei, Shi, Si, erf, erfc, erfi, expint,
                                                            fresnelc, fresnels)
from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, UpperGamma, gamma, lowergamma, uppergamma
from sympy_extras.functions.special.hyper import Hyper, MeijerG, meijerg
from sympy_extras.functions.special.polynomials import assoc_laguerre, hermite, jacobi, laguerre, legendre
from sympy_extras.functions.special.singularity_functions import SingularityFunctionNode
from sympy_extras.functions.special.zeta_functions import polylog
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel, factor
from sympy_extras.simplify.fu import sincos_to_sum
from sympy_extras.simplify.gammasimp import gammasimp
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.powsimp import powdenest, powsimp
from sympy_extras.simplify.radsimp import collect

from .conditions import lower_parameters_defined

__all__ = ['meijerint_indefinite', 'meijerint_definite', 'meijerint_inversion', 'meijer_antiderivative',
           'rewrite_single', 'lookup_table', 'TableEntry', 'GTerm', 'Rewriting', 'ConditionalExpr',
           'named_g_functions', 'upper_gamma_sums']

#: a term ``C * x**s * G`` of a rewriting: ``(C, s, G)``
GTerm = tuple[Expr, Expr, MeijerG]
#: the terms of a rewriting and the condition under which they hold
Rewriting = tuple[list[GTerm], Boolean]
#: a value and the condition under which it holds
ConditionalExpr = tuple[Expr, Boolean]
#: the terms ``(factor, G)`` of a table entry, computed from the bindings of its wilds
TermsBuilder = Callable[[MatchDict], list[tuple[Expr, MeijerG]]]
#: whether a table entry applies to the bindings of its wilds
Hint = Callable[[MatchDict], bool]

# the variable of the formulas of the table (keep it at the top, as SymPy does)
z: Final = Dummy('z')

ZERO = Integer(0)
ONE = Integer(1)
HALF = Rational(1, 2)


class _CoeffExpValueError(ValueError):
    """Raised by :func:`_get_coeff_exp` when the expression is not ``c*x**b``."""


def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, got %s" % (b,))
    return b


def _g(an: Sequence[ExprLike], aother: Sequence[ExprLike], bm: Sequence[ExprLike], bother: Sequence[ExprLike],
       argument: ExprLike) -> MeijerG:
    """``meijerg`` as a :class:`MeijerG` (``ValueError`` on parameters which
    SymPy's constructor refuses), the parameters unpolarified as SymPy's
    constructor does (``_prep_tuple``)."""
    def prep(params: Sequence[ExprLike]) -> list[Expr]:
        return [unpolarify(to_expr(p)) for p in params]
    g = meijerg(prep(an), prep(aother), prep(bm), prep(bother), argument)
    if not isinstance(g, MeijerG):
        raise TypeError("meijerg did not return a G-function")
    return g


def _as_g(e: Basic) -> MeijerG:
    if not isinstance(e, MeijerG):
        raise TypeError("a G-function is expected, got %s" % (e,))
    return e


def _subs_g(g: MeijerG, rule: MatchDict) -> MeijerG:
    """``g`` with the bindings substituted (``ValueError`` when the new
    parameters are refused)."""
    lists = [[_expr(p.subs(rule)) for p in params] for params in (g.an, g.aother, g.bm, g.bother)]
    return _g(lists[0], lists[1], lists[2], lists[3], _expr(g.argument.subs(rule)))


def _replace_symbol(g: MeijerG, old: Symbol, new: Expr) -> MeijerG:
    return _subs_g(g, {old: new})


def _has_infinity(e: Basic) -> bool:
    return e.has(S.Infinity, S.ComplexInfinity, S.NegativeInfinity)


def _coeff_mul(e: Expr, x: Symbol) -> tuple[Expr, tuple[Expr, ...]]:
    """SymPy's ``e.as_coeff_mul(x)``: the factors free of ``x`` multiplied,
    and those with ``x``."""
    if isinstance(e, Mul):
        free: list[Expr] = []
        dependent: list[Expr] = []
        for factor_ in e.args:
            f_ = _expr(factor_)
            (dependent if f_.has(x) else free).append(f_)
        return mul(*free), tuple(dependent)
    if not e.has(x):
        return e, ()
    return ONE, (e,)


def _coeff_add(e: Expr, x: Symbol) -> tuple[Expr, tuple[Expr, ...]]:
    """SymPy's ``e.as_coeff_add(x)``: the terms free of ``x`` added, and
    those with ``x``."""
    free: Expr = ZERO
    dependent: list[Expr] = []
    for term in Add.make_args(e):
        if term.has(x):
            dependent.append(term)
        else:
            free = free + term
    return free, tuple(dependent)


def _node_count(e: Basic) -> int:
    return 1 + sum(_node_count(a) for a in e.args)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_has
def _has(res: Expr, *f: type[Basic]) -> bool:
    """Whether ``res`` has one of ``f``; for a ``Piecewise`` whether every
    piece has one."""
    res = piecewise_fold(res)
    if isinstance(res, Piecewise):
        return all(pair.has(*f) for pair in res.args)
    return res.has(*f)


# ---------------------------------------------------------------------------
# the table of representations

class TableEntry:
    """A formula of the table: ``formula`` (a pattern in the dummy ``z``
    with wilds) is ``sum(factor * G)`` over ``terms(bindings)`` when
    ``cond`` holds and ``hint(bindings)``."""

    __slots__ = ('formula', 'terms', 'cond', 'hint')

    def __init__(self, formula: Expr, terms: TermsBuilder, cond: Boolean, hint: Hint) -> None:
        self.formula: Final[Expr] = formula
        self.terms: Final[TermsBuilder] = terms
        self.cond: Final[Boolean] = cond
        self.hint: Final[Hint] = hint

    def __repr__(self) -> str:
        return "TableEntry(%s)" % (self.formula,)


TableKey = tuple[type[Basic], ...]
Table = dict[TableKey, list[TableEntry]]


def _type_key(t: type[Basic]) -> tuple[tuple[int, int, str], str]:
    return (t.class_key(), t.__name__)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_mytype
def _mytype(f: Basic, x: Symbol) -> TableKey:
    """A hashable description of the types of the functions of ``f`` with
    ``x``."""
    if x not in f.free_symbols:
        return ()
    if f.is_Function:
        return (type(f),)
    return tuple(sorted((t for a in f.args for t in _mytype(a, x)), key=_type_key))


def _always(subs: MatchDict) -> bool:
    return True


def _fixed(terms: list[tuple[Expr, MeijerG]]) -> TermsBuilder:
    def build(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        return terms
    return build


def _positive_integer(k: Basic) -> bool:
    return isinstance(k, Integer) and k.p > 0


def _wild(name: str) -> Wild:
    return Wild(name, exclude=[z])


def _log_shift(p: Expr, a: Expr) -> Optional[tuple[Expr, Expr]]:
    """The constant ``c`` and the coefficient ``w`` with ``log(p*y + a) = c +
    log(1 + w*y)`` for every ``y > 0``, the second logarithm continued along
    ``y`` (the G-function ``G^{1,2}_{2,2}(w*y | 1, 1; 1, 0)``, on the sheet
    of the polar number ``w``), for the polar bindings ``p`` and ``a`` of
    the table; ``None`` when ``p*y + a`` crosses the negative real axis,
    where ``log`` jumps.

    The argument of ``p*y + a`` turns monotonically from ``arg(a)`` (at
    ``y = 0``) by ``arg(p/a)``, and stays in ``(-pi, pi]`` when ``arg(a) +
    arg(p/a)`` is in ``[-pi, pi]`` (the constant ``log(a)``) or, for a
    negative ``a`` and ``arg(p/a) > 0``, when it starts from ``-pi`` (the
    constant ``log(-a) - I*pi``: ``log(-2 - I*y)``). When ``p/a`` is
    negative, ``p*y + a`` goes through 0 and ``log(1 + w*y)`` past ``y =
    -a/p`` is ``log|1 + w*y| - I*pi`` on the sheet ``exp_polar(-I*pi)``,
    ``+ I*pi`` on ``exp_polar(I*pi)``: the sheet which gives the principal
    argument of ``p*y + a``, ``-pi`` for ``arg(a) > 0``. SymPy took
    ``log(a)`` and ``t/a`` with ``p`` and ``a`` lifted separately, the
    argument ``-3*pi/2`` for ``log(-2 - I*y)``, and its value was ``log(-2
    - I*y) + 2*I*pi`` for ``y < 2`` (sympy/sympy#32178 MI3). When the
    argument of ``p`` or ``a`` is not known (a symbol not known positive or
    negative), the constant ``log(a)`` and the principal lifts of ``p`` and
    ``a`` are taken where they are right: ``p`` or ``a`` positive, or both
    real."""
    P, A = unpolarify(p), unpolarify(a)
    if A.is_zero or P.is_zero:
        return None
    alpha, phi = _known_argument(A), _known_argument(P)
    if alpha is None or phi is None:
        if P.is_extended_positive or A.is_extended_positive or (P.is_extended_real and A.is_extended_real):
            return log(A), polar_lift(P) / polar_lift(A)
        return None
    ratio = P / A
    if ratio.is_extended_negative:
        return log(A), abs_(ratio) * exp_polar(-I * pi if alpha > 0 else I * pi)
    theta = phi - alpha
    theta += -2 * math.pi if theta > math.pi else 2 * math.pi if theta <= -math.pi else 0.0
    # (polar_lift, not polarify: the lift of -I*b/2 by its factors has the argument 3*pi/2)
    sheet = polar_lift(ratio)
    if P.is_extended_negative or abs(alpha + theta) < math.pi:
        return log(A), sheet
    if A.is_extended_negative and theta > 0:
        return log(-A) - I * pi, sheet
    return None


def _known_argument(e: Expr) -> Optional[float]:
    """The principal argument of ``e`` when it is known: of a number, of an
    expression known positive or negative, or of a number times one
    (``I*a`` for a positive ``a``)."""
    if e.is_extended_positive:
        return 0.0
    if e.is_extended_negative:
        return math.pi
    number, rest = e.as_independent(*sorted(e.free_symbols, key=default_sort_key), as_Add=False)
    if rest.is_extended_negative:
        number = -number
    elif rest.is_extended_positive is not True:
        return None
    value = reliable_value(number, 15)
    return None if value is None else cmath.phase(to_complex(value))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_create_lookup_table
def _create_lookup_table(table: Table) -> None:
    """Add the formulae of the function -> G-function table."""
    p, q, a, b = _wild('p'), _wild('q'), _wild('a'), _wild('b')
    n = Wild('n', properties=[_positive_integer])
    t = p * z**q

    def add(formula: Expr, an: Sequence[ExprLike], ap: Sequence[ExprLike], bm: Sequence[ExprLike],
            bq: Sequence[ExprLike], arg: ExprLike = t, fac: ExprLike = ONE, cond: BooleanLike = true,
            hint: Hint = _always) -> None:
        table.setdefault(_mytype(formula, z), []).append(
            TableEntry(formula, _fixed([(to_expr(fac), _g(an, ap, bm, bq, arg))]), to_boolean(cond), hint))

    def addi(formula: Expr, terms: TermsBuilder, cond: BooleanLike = true, hint: Hint = _always) -> None:
        table.setdefault(_mytype(formula, z), []).append(TableEntry(formula, terms, to_boolean(cond), hint))

    def constant(c: Expr) -> list[tuple[Expr, MeijerG]]:
        return [(c, _g([1], [], [], [0], z)), (c, _g([], [1], [0], [], z))]
    table[()] = [TableEntry(a, _fixed(constant(a)), true, _always)]

    def not_nonpositive_integer(subs: MatchDict) -> bool:
        # SymPy's hint Not(IsNonPositiveInteger(a)): False only for an
        # integer a <= 0
        value = unpolarify(_expr(a.subs(subs)))
        return not (isinstance(value, Integer) and value.p <= 0)

    # [P], Section 8.4.2
    add(heaviside(t - b) * (t - b)**(a - 1), [a], [], [], [0], t / b, gamma(a) * b**(a - 1), gt(b, 0))
    add(heaviside(b - t) * (b - t)**(a - 1), [], [a], [0], [], t / b, gamma(a) * b**(a - 1), gt(b, 0))
    # not SymPy's: the matcher of the core binds Heaviside(1 - 2*z) to the first pattern with b = -1, p = -2 (not
    # to the second with b = 1, p = 2), whose condition b > 0 fails: the same step written with b < 0, p < 0, where
    # t - b > 0 is t/b < 1 (Heaviside(1 - 2*x)*besselj(0, x) and Heaviside(1 - c*x) for a number c had no form)
    add(heaviside(t - b) * (t - b)**(a - 1), [], [a], [0], [], t / b, gamma(a) * abs_(b)**(a - 1),
        and_(lt(b, 0), lt(p, 0)))
    # not SymPy's: its entries Heaviside(z - (b/p)**(1/q))*(t - b)**(a - 1) and Heaviside((b/p)**(1/q) - z)*(b -
    # t)**(a - 1) are left out, which the matcher of the core never binds (the wilds of the step are fixed by the
    # other factor only; known bugs batch 39, from sympy/sympy#32178 MI7, where SymPy matches them for a negative q
    # and is wrong there): Heaviside(x - 2)*(3*x**2 - 12)**(a - 1) comes from the Mellin transform
    add((b + t)**(-a), [1 - a], [], [0], [], t / b, b**(-a) / gamma(a), hint=not_nonpositive_integer)
    add(abs_(b - t)**(-a), [1 - a], [(1 - a) / 2], [0], [(1 - a) / 2], t / b,
        2 * sin(pi * a / 2) * gamma(1 - a) * abs_(b)**(-a), and_(lt(re(a), 1), gt(p * b, 0)))
    add((t**a - b**a) / (t - b), [0, a], [], [0, a], [], t / b, b**(a - 1) * sin(a * pi) / pi)

    # 12
    def A1(r: Expr, sgn: int, nu: Expr) -> Expr:
        return pi**Rational(-1, 2) * (-sgn * nu / 2)**(1 - 2 * r)

    def tmpadd12(r: Expr, sgn: int) -> None:
        add((sqrt(a**2 + t) + sgn * a)**b / (a**2 + t)**r,
            [(1 + b) / 2, 1 - 2 * r + b / 2], [],
            [(b - sgn * b) / 2], [(b + sgn * b) / 2], t / a**2,
            # sqrt(a**2) is a: not in SymPy, where sqrt(x + 4) - 2 was
            # taken for the case a = -2 (sympy/sympy#30685)
            a**(b - 2 * r) * A1(r, sgn, b), cond=gt(a, 0))
    tmpadd12(ZERO, 1)
    tmpadd12(ZERO, -1)
    tmpadd12(HALF, 1)
    tmpadd12(HALF, -1)

    # 13
    def tmpadd13(r: Expr, sgn: int) -> None:
        add((sqrt(a + p * z**q) + sgn * sqrt(p) * z**(q / 2))**b / (a + p * z**q)**r,
            [1 - r + sgn * b / 2], [1 - r - sgn * b / 2], [0, HALF], [],
            p * z**q / a, a**(b / 2 - r) * A1(r, sgn, b))
    tmpadd13(ZERO, 1)
    tmpadd13(ZERO, -1)
    tmpadd13(HALF, 1)
    tmpadd13(HALF, -1)

    # Section 8.4.3: SymPy's exp(polar_lift(-1)*t) with the factor
    # polar_lift(-1) moved into the argument of the G-function (the
    # matcher of the core does not divide the binding of p by it)
    add(exp(t), [], [], [0], [], arg=exp_polar(-I * pi) * t)

    # 8.4.4 (hyperbolic functions)
    add(sinh(t), [], [1], [HALF], [1, 0], t**2 / 4, pi**Rational(3, 2))
    add(cosh(t), [], [HALF], [0], [HALF, HALF], t**2 / 4, pi**Rational(3, 2))

    # Section 8.4.5
    add(sin(t), [], [], [HALF], [0], t**2 / 4, sqrt(pi))
    add(cos(t), [], [], [0], [HALF], t**2 / 4, sqrt(pi))

    # Section 8.4.6 (sinc function)
    add(sinc(t), [], [], [0], [Rational(-1, 2)], t**2 / 4, sqrt(pi) / 2)

    # Section 8.5.5
    def order(subs: MatchDict) -> int:
        N = subs[n]
        if not isinstance(N, Integer):
            raise TypeError("the order of the logarithm must be an integer")
        return N.p

    def make_log1(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        N = order(subs)
        return [(Integer(-1)**N * factorial(N), _g([], [1] * (N + 1), [0] * (N + 1), [], t))]

    def make_log2(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        N = order(subs)
        return [(factorial(N), _g([1] * (N + 1), [], [], [0] * (N + 1), t))]

    def make_log3(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        return make_log1(subs) + make_log2(subs)
    addi(log(t)**n * heaviside(1 - t), make_log1)
    addi(log(t)**n * heaviside(t - 1), make_log2)
    addi(log(t)**n, make_log3)
    # log(t + a) = c + log(1 + w*z**q) on z > 0, with the constant and the
    # sheet of w chosen by _log_shift (sympy/sympy#32178 MI3); refused when
    # t + a crosses the cut of log
    def log_shift(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        found = _log_shift(_expr(p.subs(subs)), _expr(a.subs(subs)))
        if found is None:
            return []
        return constant(found[0]) + [(ONE, _g([1, 1], [], [1], [0], found[1] * z**q))]

    def log_shift_exists(subs: MatchDict) -> bool:
        return _log_shift(_expr(p.subs(subs)), _expr(a.subs(subs))) is not None
    addi(log(t + a), log_shift, hint=log_shift_exists)
    # (p*a > 0, not in SymPy: the G-function is not log(Abs(t + 3)) for a = -3)
    addi(log(abs_(t - a)), _fixed(constant(log(abs_(a))) + [(pi, _g([1, 1], [HALF], [1], [0, HALF], t / a))]),
         gt(p * a, 0))

    # Section 8.4.11
    # Ei(-y) = -E1(y) for y > 0; elsewhere the analytic continuation, with
    # the constant -I*pi. SymPy has the second formula alone, which for a
    # negative t gives the value above the cut, Ei(t) + I*pi
    def negative(subs: MatchDict) -> bool:
        return unpolarify(_expr(p.subs(subs))).is_extended_negative is True

    def not_negative(subs: MatchDict) -> bool:
        return not negative(subs)
    add(Ei(t), [], [1], [0, 0], [], t * exp_polar(-I * pi), -ONE, hint=negative)
    addi(Ei(t), _fixed(constant(-I * pi) + [(Integer(-1), _g([], [1], [0, 0], [], t * polar_lift(-1)))]),
         lt(abs_(arg_(p)), pi), not_negative)

    # Section 8.4.12
    add(Si(t), [1], [], [HALF], [0, 0], t**2 / 4, sqrt(pi) / 2)
    add(Ci(t), [], [1], [0, 0], [HALF], t**2 / 4, -sqrt(pi) / 2)

    # Section 8.4.13
    add(Shi(t), [HALF], [], [0], [Rational(-1, 2), Rational(-1, 2)], polar_lift(-1) * t**2 / 4,
        t * sqrt(pi) / 4)
    add(Chi(t), [], [HALF, 1], [0, 0], [HALF, HALF], t**2 / 4, -pi**Rational(3, 2) / 2)

    # generalized exponential integral
    add(expint(a, t), [], [a], [a - 1, 0], [], t)

    # Section 8.4.14
    add(erf(t), [1], [], [HALF], [0], t**2, 1 / sqrt(pi))
    add(erfc(t), [], [1], [0, HALF], [], t**2, 1 / sqrt(pi))
    add(erfi(t), [HALF], [], [0], [Rational(-1, 2)], -t**2, t / sqrt(pi))

    # Fresnel Integrals
    add(fresnels(t), [1], [], [Rational(3, 4)], [0, Rational(1, 4)], pi**2 * t**4 / 16, HALF)
    add(fresnelc(t), [1], [], [Rational(1, 4)], [0, Rational(3, 4)], pi**2 * t**4 / 16, HALF)

    # Section 8.4.19
    add(besselj(a, t), [], [], [a / 2], [-a / 2], t**2 / 4)
    # Section 8.4.20
    add(bessely(a, t), [], [-(a + 1) / 2], [a / 2, -a / 2], [-(a + 1) / 2], t**2 / 4)
    # Section 8.4.22
    add(besseli(a, t), [], [(1 + a) / 2], [a / 2], [-a / 2, (1 + a) / 2], t**2 / 4, pi)
    # Section 8.4.23
    add(besselk(a, t), [], [], [a / 2, -a / 2], [], t**2 / 4, HALF)

    # Complete elliptic integrals K(z) and E(z); for a negative t (not in
    # SymPy) the argument -t of the G-function is written positive, as for
    # Ei above: -polar_lift(p)*z**q was a G-function of an argument of
    # polar angle 2*pi, which no theorem took (elliptic_k(-x)*exp(-x))
    add(elliptic_k(t), [HALF, HALF], [], [0], [0], t * exp_polar(-I * pi), HALF, hint=negative)
    add(elliptic_e(t), [HALF, 3 * HALF], [], [0], [0], t * exp_polar(-I * pi), Rational(-1, 2) / 2, hint=negative)
    add(elliptic_k(t), [HALF, HALF], [], [0], [0], -t, HALF, hint=not_negative)
    add(elliptic_e(t), [HALF, 3 * HALF], [], [0], [0], -t, Rational(-1, 2) / 2, hint=not_negative)

    _add_more_entries(table)


def _add_entry(table: Table, formula: Expr, an: Sequence[ExprLike], ap: Sequence[ExprLike],
               bm: Sequence[ExprLike], bq: Sequence[ExprLike], arg: ExprLike, fac: ExprLike = ONE,
               cond: BooleanLike = true, hint: Hint = _always, key: Optional[Expr] = None) -> None:
    """A formula ``fac * G(arg)`` of the table, filed under the types of
    the functions of ``key`` (of ``formula`` by default: a wild standing
    for a function of ``z`` hides its type)."""
    _add_terms(table, formula, _fixed([(to_expr(fac), _g(an, ap, bm, bq, arg))]), cond, hint, key)


def _add_terms(table: Table, formula: Expr, terms: TermsBuilder, cond: BooleanLike = true, hint: Hint = _always,
               key: Optional[Expr] = None) -> None:
    table.setdefault(_mytype(formula if key is None else key, z), []).append(
        TableEntry(formula, terms, to_boolean(cond), hint))


def _unpolarified(subs: MatchDict, w: Wild) -> Expr:
    return unpolarify(_expr(w.subs(subs)))


def _nonnegative_integer(k: Basic) -> bool:
    """A degree of an orthogonal polynomial: an integer ``>= 0``, a symbol
    so declared included."""
    return isinstance(k, Expr) and k.is_integer is True and k.is_nonnegative is True


def _add_more_entries(table: Table) -> None:
    """The formulas of the table beyond SymPy's (each checked against
    mpmath at real and complex points in the tests): the inverse
    trigonometric and hyperbolic functions, the Airy functions, the
    polylogarithms ``Li_n(-t)``, the incomplete gamma functions, the
    spherical Bessel and Hankel functions, the classical orthogonal
    polynomials times their weights and the complementary complete
    elliptic integrals on ``(0, 1)``. ``t = p*z**q``; a formula holding on
    ``Re t > 0`` only carries the condition ``|arg p| < pi/2`` (the
    variable of the integrals is positive), one holding for a negative
    ``t`` only the hint that ``p`` is negative; the formulas with a step
    ``heaviside(c - z)`` hold when the step is at ``t = 1``
    (``p*c**q = 1``, ``q > 0``)."""
    p, q, a, b, c = _wild('p'), _wild('q'), _wild('a'), _wild('b'), _wild('c')
    n = Wild('n', properties=[_positive_integer])
    m = Wild('m', properties=[_nonnegative_integer])
    # an exponential's exponent, a function of z
    e = Wild('e')
    t = p * z**q
    right_half_plane = lt(abs_(arg_(p)), pi / 2)

    def step_at_one(subs: MatchDict) -> bool:
        # heaviside(c - z) is heaviside(1 - t): t = p*z**q is 1 at z = c, and grows
        P, Q, C = _unpolarified(subs, p), _unpolarified(subs, q), _unpolarified(subs, c)
        return Q.is_positive is True and C.is_positive is True and (P * C**Q - 1).is_zero is True

    def negative(subs: MatchDict) -> bool:
        return _unpolarified(subs, p).is_extended_negative is True

    def exp_of_minus(power: int) -> Hint:
        # exp(e) with e = -t**power (a wild e: the matcher of the core does
        # not match exp(-t)*assoc_laguerre(n, a, t) directly)
        def hint(subs: MatchDict) -> bool:
            E = _unpolarified(subs, e)
            T = unpolarify(_expr(t.subs(subs)))
            return expand(E + T**power) == 0
        return hint

    # [P], 8.4.6 (the Mellin transform -pi/(2 s cos(pi s/2)) of arctan,
    # -1 < Re s < 0, [Erdelyi] 6.5 (21)): arctan and arccot on Re t > 0,
    # where t**2 is on the principal sheet (atan(-t) = -atan(t) is
    # evaluated before)
    _add_entry(table, atan(t), [HALF, 1], [], [HALF], [0], t**2, HALF, right_half_plane)
    _add_entry(table, acot(t), [HALF], [1], [HALF, 0], [], t**2, HALF, right_half_plane)
    # [P], 8.4.7: asinh t = t 2F1(1/2, 1/2; 3/2; -t**2), on Re t > 0
    _add_entry(table, asinh(t), [1, 1], [], [HALF], [0], t**2, 1 / (2 * sqrt(pi)), right_half_plane)
    # arccosh on (1, oo) (the Mellin transform -sqrt(pi) Gamma(-s/2)/(2 s Gamma((1 - s)/2)), Re s < 0)
    _add_entry(table, acosh(t) * heaviside(z - c), [1, 1], [], [], [0, HALF], t**2, sqrt(pi) / 2,
               hint=step_at_one)
    # arcsin and arccos on (0, 1): acos(t) = (sqrt(pi)/2) G^{2,0}_{2,2}(t**2 | 1, 1; 0, 1/2) there (the
    # Mellin transform sqrt(pi) Gamma((s + 1)/2)/(2 s Gamma(s/2 + 1)), Re s > 0), asin = pi/2 - acos
    _add_entry(table, acos(t) * heaviside(c - z), [], [1, 1], [0, HALF], [], t**2, sqrt(pi) / 2, hint=step_at_one)
    _add_terms(table, asin(t) * heaviside(c - z),
               _fixed([(pi / 2, _g([], [1], [0], [], t)), (-sqrt(pi) / 2, _g([], [1, 1], [0, HALF], [], t**2))]),
               hint=step_at_one)

    # Airy functions (DLMF 9.6.1, 9.6.3, 9.6.6, 9.6.9: Ai(t) = sqrt(t/3) K_{1/3}(2 t**(3/2)/3)/pi, and
    # [P] 8.4.23.1, 8.4.22.1 for K and I); entire, so the polar forms hold for every t
    third = Rational(1, 3)
    w = t**3 / 9
    _add_entry(table, airyai(t), [], [], [0, third], [], w, Integer(3)**Rational(-1, 6) / (2 * pi))
    _add_entry(table, airyaiprime(t), [], [], [0, 2 * third], [], w, -Integer(3)**Rational(1, 6) / (2 * pi))
    # Bi(t) = sqrt(t/3) (I_{-1/3} + I_{1/3})(2 t**(3/2)/3), Bi'(t) = t (I_{-2/3} + I_{2/3})(...)/sqrt(3)
    bi = Integer(3)**Rational(-1, 6) * pi
    _add_terms(table, airybi(t), _fixed([(bi, _g([], [HALF], [0], [third, HALF], w)),
                                         (bi, _g([], [5 * third / 2], [third], [0, 5 * third / 2], w))]))
    bi_prime = Integer(3)**Rational(1, 6) * pi
    _add_terms(table, airybiprime(t), _fixed([(bi_prime, _g([], [HALF], [0], [2 * third, HALF], w)),
                                              (bi_prime, _g([], [7 * third / 2], [2 * third], [0, 7 * third / 2], w))]))

    # polylogarithms of a negative argument (the Mellin transform
    # -Gamma(1 + s) Gamma(-s)**(n + 1)/Gamma(1 - s)**n of Li_n(-x), -1 < Re s < 0, [P] 8.4.17):
    # Li_n(t) = -G^{1,n+1}_{n+1,n+1}(-t | 1, ..., 1; 1, 0, ..., 0) for t < 0 (on the cut t > 1 the
    # G-function is not the principal value: no formula for a positive t)
    def make_polylog(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        N = subs[n]
        if not isinstance(N, Integer):
            raise TypeError("the order of the polylogarithm must be an integer")
        return [(-ONE, _g([1] * (N.p + 1), [], [1], [0] * N.p, t * exp_polar(-I * pi)))]
    _add_terms(table, polylog(n, t), make_polylog, hint=negative)

    # incomplete gamma functions ([P] 8.4.16.1, 8.4.16.2; DLMF 8.6.2 for the Mellin transforms),
    # polar in t: Gamma(a, t) = G^{2,0}_{1,2}(t | 1; a, 0), gamma(a, t) = G^{1,1}_{1,2}(t | 1; a, 0)
    def not_pole(subs: MatchDict) -> bool:
        value = _unpolarified(subs, a)
        return not (isinstance(value, Integer) and value.p <= 0)
    _add_entry(table, uppergamma(a, t), [], [1], [a, 0], [], t)
    _add_entry(table, lowergamma(a, t), [1], [], [a], [0], t, hint=not_pole)

    # spherical Bessel functions sqrt(pi/(2 t)) J_{a+1/2}(t) and sqrt(pi/(2 t)) Y_{a+1/2}(t) (DLMF 10.47.3,
    # 10.47.4, [P] 8.4.19.1, 8.4.20.1); Hankel functions J +- I Y (DLMF 10.4.3)
    nu = a + HALF
    root = sqrt(pi / 2) * p**(-HALF) * z**(-q / 2)
    _add_entry(table, jn(a, t), [], [], [nu / 2], [-nu / 2], t**2 / 4, root)
    _add_entry(table, yn(a, t), [], [-(nu + 1) / 2], [nu / 2, -nu / 2], [-(nu + 1) / 2], t**2 / 4, root)
    for sign_, hankel in ((1, hankel1), (-1, hankel2)):
        _add_terms(table, hankel(a, t), _fixed([
            (ONE, _g([], [], [a / 2], [-a / 2], t**2 / 4)),
            (sign_ * I, _g([], [-(a + 1) / 2], [a / 2, -a / 2], [-(a + 1) / 2], t**2 / 4))]))

    # orthogonal polynomials of symbolic degree times their weights ([P] 8.4.33-8.4.36; the Mellin
    # transforms by Rodrigues' formula, and the Pfaff-Saalschuetz sum DLMF 16.4.3 for Jacobi's); the
    # degree unpolarified in the factors
    def degree(subs: MatchDict) -> Expr:
        return _unpolarified(subs, m)

    # exp(-t) L_m^a(t) = G^{1,1}_{1,2}(t | -m - a; 0, -a)/m!
    def laguerre_terms(alpha: Expr) -> TermsBuilder:
        def build(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
            return [(1 / factorial(degree(subs)), _g([-m - alpha], [], [0], [-alpha], t))]
        return build
    _add_terms(table, exp(e) * assoc_laguerre(m, a, t), laguerre_terms(a), hint=exp_of_minus(1),
               key=exp(-t) * assoc_laguerre(m, a, t))
    _add_terms(table, exp(e) * laguerre(m, t), laguerre_terms(ZERO), hint=exp_of_minus(1),
               key=exp(-t) * laguerre(m, t))
    # exp(-t**2) H_m(t) = 2**m G^{2,0}_{1,2}(t**2 | (1 - m)/2; 0, 1/2)
    _add_entry(table, exp(e) * hermite(m, t), [], [(1 - m) / 2], [0, HALF], [], t**2, 2**m,
               hint=exp_of_minus(2), key=exp(-t) * hermite(m, t))

    # on (0, 1), with s = t/2 (the matcher of the core binds p in t - 1, not in 2*t - 1):
    # (1 - s)**a P_m^{(a, b)}(2 s - 1) = (-1)**m Gamma(m + a + 1)/m! G^{1,1}_{2,2}(s | -m - b, m + a + 1; 0, -b),
    # which is zero for s > 1 (the residues on the right vanish for an integer m)
    def step_at_two(subs: MatchDict) -> bool:
        P, Q, C = _unpolarified(subs, p), _unpolarified(subs, q), _unpolarified(subs, c)
        return Q.is_positive is True and C.is_positive is True and (P * C**Q - 2).is_zero is True

    def jacobi_terms(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        N, A = degree(subs), _unpolarified(subs, a)
        return [((-1)**N * gamma(N + A + 1) / factorial(N), _g([-m - b], [m + a + 1], [0], [-b], t / 2))]
    _add_terms(table, (1 - t / 2)**a * jacobi(m, a, b, t - 1) * heaviside(c - z), jacobi_terms, hint=step_at_two)

    def legendre_terms(subs: MatchDict) -> list[tuple[Expr, MeijerG]]:
        return [((-1)**degree(subs), _g([-m], [m + 1], [0], [0], t / 2))]
    _add_terms(table, legendre(m, t - 1) * heaviside(c - z), legendre_terms, hint=step_at_two)

    # complementary complete elliptic integrals on (0, 1) (the Mellin transforms
    # Gamma(s)**2/Gamma(s + 1/2)**2 and Gamma(s) Gamma(s + 1)/(Gamma(s + 1/2) Gamma(s + 3/2)) of
    # 2F1(1/2, -+1/2; 1; 1 - t), by Gauss's sum; DLMF 19.5.1, 19.5.2, 15.4.20)
    _add_entry(table, elliptic_k(1 - t) * heaviside(c - z), [], [HALF, HALF], [0, 0], [], t, pi / 2,
               hint=step_at_one)
    _add_entry(table, elliptic_e(1 - t) * heaviside(c - z), [], [HALF, 3 * HALF], [0, 1], [], t, pi / 2,
               hint=step_at_one)


_lookup_table: Optional[Table] = None


def lookup_table() -> Table:
    """The table of representations, by the types of the functions of the
    formulas (built on first use).

    The table is built apart and published whole: a time limit which
    fires during the build leaves no table behind, and the next call
    builds it again (the bug: the table was filled in place, a limit hit
    during the first build left 3 of its 52 kinds of entries, and the
    Meijer G method failed for the rest of the process, on
    ``besseli(0, x)`` among others).

    >>> from sympy_extras.functions import Sin
    >>> from sympy_extras.integrals.meijerint import lookup_table
    >>> lookup_table()[(Sin,)]
    [TableEntry(sin(_z**q_*p_))]
    """
    global _lookup_table
    table = _lookup_table
    if table is None:
        table = {}
        _create_lookup_table(table)
        # (one assignment: a limit fires before or after it)
        _lookup_table = table
    return table


# ---------------------------------------------------------------------------
# helpers

# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_get_coeff_exp
def _get_coeff_exp(expr: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(c, b)`` for ``expr = c*x**b``; :class:`_CoeffExpValueError` when
    it is not of that form.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.meijerint import _get_coeff_exp
    >>> x, a, b = symbols('x a b')
    >>> _get_coeff_exp(a*x**b, x), _get_coeff_exp(x, x), _get_coeff_exp(2*x, x), _get_coeff_exp(x**3, x)
    ((a, b), (1, 1), (2, 1), (1, 3))
    """
    c, m = _coeff_mul(expand_power_base(powsimp(expr)), x)
    if not m:
        return c, ZERO
    if len(m) > 1:
        raise _CoeffExpValueError('expr not of form a*x**b: %s' % (expr,))
    factor_ = m[0]
    if isinstance(factor_, Pow):
        if factor_.base != x:
            raise _CoeffExpValueError('expr not of form a*x**b')
        return c, factor_.exp
    if factor_ == x:
        return c, ONE
    raise _CoeffExpValueError('expr not of form a*x**b: %s' % (expr,))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_exponents
def _exponents(expr: Expr, x: Symbol) -> set[Expr]:
    """The exponents of ``x`` (other than zero) in ``expr``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.integrals.meijerint import _exponents
    >>> x, y = symbols('x y')
    >>> sorted(_exponents(x**3*sin(x + x**y) + 1/x, x), key=str)
    [-1, 1, 3, y]
    """
    res: set[Expr] = set()

    def walk(e: Basic) -> None:
        if e == x:
            res.add(ONE)
            return
        if isinstance(e, Pow) and e.base == x:
            res.add(e.exp)
            return
        for argument in e.args:
            walk(argument)
    walk(expr)
    return res


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_functions
def _functions(expr: Expr, x: Symbol) -> set[type[Basic]]:
    """The types of the functions of ``expr`` with ``x``."""
    return {type(e) for e in preorder_traversal(expr) if e.is_Function and x in e.free_symbols}


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_find_splitting_points
def _find_splitting_points(expr: Expr, x: Symbol) -> set[Expr]:
    """The numbers ``a`` such that the linear substitution ``x -> x + a``
    would (hopefully) simplify ``expr``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.integrals.meijerint import _find_splitting_points as fsp
    >>> x = symbols('x')
    >>> fsp(x, x), fsp((x - 1)**3, x), sorted(fsp(sin(x + 3)*x, x), key=str)
    ({0}, {1}, [-3, 0])
    """
    p, q = Wild('p', exclude=[x]), Wild('q', exclude=[x])
    res: set[Expr] = set()

    def innermost(e: Basic) -> None:
        if not isinstance(e, Expr):
            return
        m = e.match(p * x + q)
        if m and m.get(p, ZERO) != 0:
            res.add(-_expr(m.get(q, ZERO)) / _expr(m[p]))
            return
        if isinstance(e, Atom):
            return
        for argument in e.args:
            innermost(argument)
    innermost(expr)
    return res


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_split_mul
def _split_mul(f: Expr, x: Symbol) -> tuple[Expr, Expr, Expr]:
    """``f`` as ``fac * po * g`` with ``fac`` constant, ``po = x**s`` and
    ``g`` the rest.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.integrals.meijerint import _split_mul
    >>> s, x = symbols('s x')
    >>> _split_mul((3*x)**s*sin(x**2)*x, x)
    (3**s, x*x**s, sin(x**2))
    """
    fac: Expr = ONE
    po: Expr = ONE
    g: Expr = ONE
    f = expand_power_base(f)
    for a in Mul.make_args(f):
        if a == x:
            po = po * x
        elif x not in a.free_symbols:
            fac = fac * a
        else:
            if isinstance(a, Pow) and x not in a.exp.free_symbols:
                c, t = _coeff_mul(a.base, x)
                if t != (x,):
                    c, t = _coeff_mul(expand_mul(a.base), x)
                if t == (x,):
                    po = po * x**a.exp
                    fac = fac * unpolarify(polarify(c**a.exp, subs=False)[0])
                    continue
            g = g * a
    return fac, po, g


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_mul_args
def _mul_args(f: Expr) -> list[Expr]:
    """The factors of ``f``, an integer power repeated."""
    gs: list[Expr] = []
    for g in Mul.make_args(f):
        if isinstance(g, Pow) and isinstance(g.exp, Integer):
            n = g.exp.p
            base = g.base
            if n < 0:
                n = -n
                base = 1 / base
            gs += [base] * n
        else:
            gs.append(g)
    return gs


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_mul_as_two_parts
def _mul_as_two_parts(f: Expr) -> Optional[list[tuple[Expr, Expr]]]:
    """All the ways to write ``f`` as a product of two factors; ``None``
    when it has fewer than two."""
    gs = _mul_args(f)
    if len(gs) < 2:
        return None
    if len(gs) == 2:
        return [(gs[0], gs[1])]
    # the partitions of the multiset into two blocks, the first block
    # holding the first factor (SymPy's multiset_partitions(gs, 2))
    found: list[tuple[Expr, Expr]] = []
    seen: set[tuple[Expr, Expr]] = set()
    rest = list(range(1, len(gs)))
    for size in range(0, len(rest)):
        for chosen in itertools.combinations(rest, size):
            first = [gs[0]] + [gs[i] for i in chosen]
            second = [gs[i] for i in rest if i not in chosen]
            pair = (mul(*first), mul(*second))
            if pair not in seen:
                seen.add(pair)
                found.append(pair)
    return found


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_inflate_g
def _inflate_g(g: MeijerG, n: int) -> tuple[Expr, MeijerG]:
    """``(C, h)`` with ``h`` a G-function of argument ``z**n`` and
    ``g = C*h`` ([L], page 150, equation (5))."""
    def inflate(params: Sequence[Expr]) -> list[Expr]:
        return [(a + i) / n for a, i in itertools.product(params, range(n))]
    v = Integer(len(g.ap) - len(g.bq))
    C: Expr = Integer(n)**(1 + g.nu + v / 2)
    C = C / (2 * pi)**((n - 1) * g.delta)
    return C, _g(inflate(g.an), inflate(g.aother), inflate(g.bm), inflate(g.bother),
                 g.argument**n * Integer(n)**(n * v))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_flip_g
def _flip_g(g: MeijerG) -> MeijerG:
    """The G-function of the inverse argument ([L], section 5.2)."""
    def tr(params: Sequence[Expr]) -> list[Expr]:
        return [1 - a for a in params]
    return _g(tr(g.bm), tr(g.bother), tr(g.an), tr(g.aother), 1 / g.argument)


_dummies: dict[tuple[str, str], Dummy] = {}


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_dummy
def _dummy(name: str, token: str, expr: Expr, positive: bool = False) -> Dummy:
    """The dummy of ``name`` and ``token`` (the same one each time, for the
    caches), a new one when it is in ``expr``."""
    d = _dummy_(name, token, positive)
    if d in expr.free_symbols:
        return Dummy(name, positive=True) if positive else Dummy(name)
    return d


def _dummy_(name: str, token: str, positive: bool = False) -> Dummy:
    key = (name, token + (':positive' if positive else ''))
    if key not in _dummies:
        _dummies[key] = Dummy(name, positive=True) if positive else Dummy(name)
    return _dummies[key]


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_is_analytic
def _is_analytic(f: Expr, x: Symbol) -> bool:
    """Whether ``f``, written by G-functions on the positive reals, agrees
    with them almost everywhere."""
    from sympy_extras.functions.elementary.complexes import Abs
    return not any(x in e.free_symbols for e in f.atoms(Heaviside, Abs))


# ---------------------------------------------------------------------------
# the simplification of the conditions

_RELATIONS: Final[dict[type[Relational], Callable[[ExprLike, ExprLike], Boolean]]] = {
    Eq: eq, Ne: ne, Lt: lt, Le: le, Gt: gt, Ge: ge}


def _relation(cls: type[Relational], lhs: Expr, rhs: Expr) -> Boolean:
    return _RELATIONS[cls](lhs, rhs)


# PORTED FROM SYMPY: sympy/core/relational.py:_canonical_coeff
def _canonical_coeff(node: Basic) -> Basic:
    """``-2*x + 1 < 0`` as ``x > 1/2``."""
    if not isinstance(node, Relational):
        return node
    rel = node.canonical
    b, rest = rel.lhs.as_coeff_Add()
    m, lhs = rest.as_coeff_Mul(rational=True)
    if m == 0 or not isinstance(m, Rational):
        return rel
    rhs = (rel.rhs - b) / m
    if m.is_negative:
        return _relation(type(rel.reversed), lhs, rhs)
    return _relation(type(rel), lhs, rhs)


def _positive_monomial(e: Expr) -> Optional[dict[Symbol, Fraction]]:
    """The exponents of ``e`` when it is a product of rational powers of
    positive symbols (at least one), ``None`` otherwise."""
    exponents: dict[Symbol, Fraction] = {}
    for factor_ in Mul.make_args(e):
        base, exponent = (factor_.base, factor_.exp) if isinstance(factor_, Pow) else (factor_, ONE)
        if not isinstance(base, Symbol) or base.is_positive is not True or not isinstance(exponent, Rational):
            return None
        exponents[base] = exponents.get(base, Fraction(0)) + Fraction(exponent.p, exponent.q)
    return exponents or None


def _readable_relation(node: Basic) -> Basic:
    """A relation of the conditions in a readable form: the rational
    content of a sum divided out (``re(a)/2 + re(b)/2 > 0`` as
    ``re(a) + re(b) > 0``), a difference as a comparison (``re(a) -
    re(b) > 0`` as ``re(a) > re(b)``), and a monomial in positive symbols
    compared with a positive number by its lowest root, the negative
    powers multiplied out (``b**2/a**2 < 1`` as ``b < a``, which holds
    for ``a, b > 0`` only)."""
    if not isinstance(node, (Lt, Le, Gt, Ge, Eq, Ne)) or not isinstance(node.rhs, Rational):
        return node
    cls = type(node)
    lhs: Expr = node.lhs
    rhs: Expr = node.rhs
    if isinstance(lhs, Add):
        content, primitive = lhs.primitive()
        if isinstance(content, Rational) and content.is_positive and content != 1:
            lhs, rhs = primitive, rhs / content
        if rhs == 0 and isinstance(lhs, Add) and len(lhs.args) == 2:
            first, second = (_expr(t).as_coeff_Mul() for t in lhs.args)
            if first[0] == -second[0] and first[0] != 0:
                bigger, smaller = (first[1], second[1]) if first[0].is_positive else (second[1], first[1])
                return _relation(cls, bigger, smaller)
        return _relation(cls, lhs, rhs)
    exponents = _positive_monomial(lhs)
    if exponents is None or not rhs.is_positive or (len(exponents) == 1 and 1 in exponents.values()):
        return node
    step = Fraction(0)
    for e in exponents.values():
        step = _gcd_fraction(step, e)
    root = number_from_fraction(step)
    above: Expr = ONE
    below: Expr = ONE
    for symbol_, e in exponents.items():
        if e > 0:
            above = above * symbol_**number_from_fraction(e / step)
        elif e < 0:
            below = below * symbol_**number_from_fraction(-e / step)
    bound = rhs**(1 / root)
    return _canonical_coeff(_relation(cls, above, bound * below))


def _gcd_fraction(a: Fraction, b: Fraction) -> Fraction:
    """The greatest common divisor of two rationals (of their absolute
    values)."""
    a, b = abs(a), abs(b)
    return Fraction(gcd(a.numerator * b.denominator, b.numerator * a.denominator), a.denominator * b.denominator)


#: a bound of a relation ``lhs > c`` (or ``<``): its value and whether it is strict
_Bound = tuple[Expr, bool]


def _stronger_lower(u: _Bound, v: _Bound) -> bool:
    """Whether the lower bound ``u`` implies ``v``."""
    if u[0] == v[0]:
        return u[1] or not v[1]
    return gt(u[0], v[0]) is true


def _stronger_upper(u: _Bound, v: _Bound) -> bool:
    if u[0] == v[0]:
        return u[1] or not v[1]
    return lt(u[0], v[0]) is true


def _bound_of(node: Basic) -> Optional[tuple[Expr, bool, _Bound]]:
    """``(lhs, is_lower, bound)`` of ``lhs > c``, ``lhs >= c``, ``lhs < c``
    or ``lhs <= c`` with a real number ``c``."""
    if isinstance(node, (Gt, Ge, Lt, Le)) and isinstance(node.rhs, (Rational, Float)) \
            and not isinstance(node.lhs, (Rational, Float)):
        return node.lhs, isinstance(node, (Gt, Ge)), (node.rhs, isinstance(node, (Gt, Lt)))
    return None


def _merged_bounds(cond: Boolean) -> Boolean:
    """The bounds on the same expression merged: in a conjunction the
    strongest lower and upper bounds are kept (``re(s) > -2`` and
    ``re(s) > -1`` as ``re(s) > -1``; an empty interval is ``false``), in a
    disjunction the weakest of each direction."""
    if not isinstance(cond, (And, Or)):
        return cond
    args = [_merged_bounds(to_boolean(a)) for a in cond.args]
    conjunction = isinstance(cond, And)
    kept: dict[tuple[Expr, bool], _Bound] = {}
    others: list[Boolean] = []
    for a in args:
        found = _bound_of(a)
        if found is None:
            others.append(a)
            continue
        lhs, lower, bound = found
        key = (lhs, lower)
        if key not in kept:
            kept[key] = bound
            continue
        stronger = _stronger_lower(bound, kept[key]) if lower else _stronger_upper(bound, kept[key])
        weaker = _stronger_lower(kept[key], bound) if lower else _stronger_upper(kept[key], bound)
        if conjunction and stronger or not conjunction and weaker:
            kept[key] = bound
        elif not (stronger or weaker):
            others.append(a)
    bounds: list[Boolean] = []
    for (lhs, lower), (value, strict) in kept.items():
        if conjunction and lower and (lhs, False) in kept:
            top, top_strict = kept[(lhs, False)]
            if ge(value, top) is true and (value != top or strict or top_strict):
                return false
        cls: type[Relational] = (Gt if strict else Ge) if lower else (Lt if strict else Le)
        bounds.append(_relation(cls, lhs, value))
    return and_(*others, *bounds) if conjunction else or_(*others, *bounds)


_P: Final = Wild('p')
_Q: Final = Wild('q')
_R: Final = Wild('r')
_rules: list[tuple[Boolean, Boolean]] = []


def _condsimp_rules() -> list[tuple[Boolean, Boolean]]:
    """The rewriting rules of :func:`_condsimp` (built on first use)."""
    if _rules:
        return _rules
    p, q = _P, _Q
    _rules.extend([
        (Or(Lt(p, q), Eq(p, q)), le(p, q)),  # 0
        (And(Le(abs_(arg_(p)), pi), Le(abs_(arg_(p) - 2 * pi), pi)), eq(arg_(p) - pi, 0)),  # 1
        (And(Le(abs_(2 * arg_(p) + pi), pi), Le(abs_(2 * arg_(p) - pi), pi)), eq(arg_(p), 0)),  # 2
        (And(Lt(abs_(2 * arg_(p) + pi), pi), Le(abs_(2 * arg_(p) - pi), pi)), false),  # 3
        (And(Le(abs_(arg_(p) - pi / 2), pi / 2), Le(abs_(arg_(p) + pi / 2), pi / 2)), eq(arg_(p), 0)),  # 4
        (And(Le(abs_(arg_(p) - pi / 2), pi / 2), Lt(abs_(arg_(p) + pi / 2), pi / 2)), false),  # 5
        # (SymPy's rule 6 gives true, its rules 12, 13 and 14 the half
        # plane re(p) > c as abs(p) > c and p**2 > 1, which hold at p = -3:
        # divergent integrals got a value)
        (And(Lt(abs_(arg_(p)), pi), Ne(abs_(arg_(p)), pi)), lt(abs_(arg_(p)), pi)),  # 6
        (Or(Lt(abs_(arg_(p**2 / 2 + 1)), pi), Ne(1 / (p**2 / 2 + 1), 0)), true),  # 7
        (And(Le(abs_(unbranched_argument(p)), pi),
             Le(abs_(unbranched_argument(exp_polar(-2 * pi * I) * p)), pi)),
         eq(unbranched_argument(exp_polar(-I * pi) * p), 0)),  # 8
        (And(Le(abs_(unbranched_argument(p)), pi / 2),
             Le(abs_(unbranched_argument(exp_polar(-pi * I) * p)), pi / 2)),
         eq(unbranched_argument(exp_polar(-I * pi / 2) * p), 0)),  # 9
        (And(Ne(p**2, 1), Gt(p**2, 1)), gt(p**2, 1)),  # 11
        (And(Ne(1 / p, 1), Gt(cos(abs_(arg_(p))) * abs_(p), 1)), gt(re(p), 1)),  # 12
        (And(Ne(p, 2), Gt(cos(abs_(arg_(p))) * abs_(p), 2)), gt(re(p), 2)),  # 13
        (And(Lt(abs_(arg_(p)), pi / 2), Gt(cos(abs_(arg_(p))) * sqrt(abs_(p**2)), 1)), gt(re(p), 1)),  # 14
    ])
    # rule 10 of SymPy, Or(p <= q, And(p < q, r)) -> p <= q, has a boolean
    # wild, which the matcher of the core does not take: left out
    return _rules


def _rel_touchup(node: Basic) -> Basic:
    """``Eq(arg(p)**q, 0)`` (or of the unbranched argument) as ``p > 0``."""
    if not isinstance(node, Eq) or node.rhs != 0:
        return node
    lhs = node.lhs
    m = lhs.match(arg_(_P)**_Q)
    if not m:
        m = lhs.match(unbranched_argument(polar_lift(_P)**_Q))
    if not m:
        if isinstance(lhs, PeriodicArgument) and _expr(lhs.args[0]).is_polar is not True and lhs.args[1] == oo:
            return gt(_expr(lhs.args[0]), 0)
        return node
    return gt(_expr(m[_P]), 0)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_condsimp
def _condsimp(cond: Boolean, first: bool = True) -> Boolean:
    """Naive simplifications of ``cond`` (ad hoc rules, added as the need
    arose, as in SymPy).

    >>> from sympy_extras.core import symbols, Or, Eq
    >>> from sympy_extras.integrals.meijerint import _condsimp
    >>> x, y = symbols('x y')
    >>> _condsimp(Or(x < y, Eq(x, y)))
    x <= y
    """
    top = first
    if first:
        cond = to_boolean(cond.replace(lambda node: isinstance(node, Relational), _canonical_coeff))
        first = False
    if not isinstance(cond, BooleanFunction):
        return _readable(cond) if top else cond
    cond = to_boolean(cond._evaluated(tuple(_condsimp(to_boolean(a), first) for a in cond.args)))
    change = True
    while change:
        change = False
        for fro, to in _condsimp_rules():
            if type(fro) is not type(cond):
                continue
            for n, arg1 in enumerate(cond.args):
                if _R in fro.args[0].free_symbols:
                    m = arg1.match(fro.args[1])
                    num = 1
                else:
                    num = 0
                    m = arg1.match(fro.args[0])
                if not m:
                    continue
                otherargs = [to_boolean(x.subs(m)) for x in fro.args[:num] + fro.args[num + 1:]]
                otherlist = [n]
                for arg2 in otherargs:
                    for k, arg3 in enumerate(cond.args):
                        if k in otherlist:
                            continue
                        if arg2 == arg3:
                            otherlist += [k]
                            break
                if len(otherlist) != len(otherargs) + 1:
                    continue
                newargs = [to_boolean(arg_k) for (k, arg_k) in enumerate(cond.args) if k not in otherlist]
                newargs.append(to_boolean(to.subs(m)))
                cond = to_boolean(cond._evaluated(tuple(newargs)))
                change = True
                break
            if not isinstance(cond, BooleanFunction):
                break
        if not isinstance(cond, BooleanFunction):
            break
    if top:
        return _readable(cond)
    return to_boolean(cond.replace(lambda node: isinstance(node, Relational), _rel_touchup))


def _readable(cond: Boolean) -> Boolean:
    """The last passes of :func:`_condsimp`: ``Eq(arg(p), 0)`` as ``p > 0``
    (:func:`_rel_touchup`), the sectors of the principal argument as half
    planes (:func:`_argument_relation`), the relations in readable forms
    (:func:`_readable_relation`), the common conjuncts of a disjunction
    taken out (:func:`_factored`) and the bounds merged
    (:func:`_merged_bounds`)."""
    cond = to_boolean(cond.replace(lambda node: isinstance(node, Relational), _rel_touchup))
    cond = to_boolean(cond.replace(lambda node: isinstance(node, Relational), _argument_relation))
    cond = to_boolean(cond.replace(lambda node: isinstance(node, Relational), _canonical_coeff))
    cond = to_boolean(cond.replace(lambda node: isinstance(node, Relational), _readable_relation))
    return _merged_bounds(_factored(cond))


def _argument_relation(node: Basic) -> Basic:
    """A sector of the principal argument of a number ``p`` which is not
    polar as a half plane: ``Abs(arg(p)) < pi/2`` as ``re(p) > 0``,
    ``Abs(arg(p)) <= pi/2`` as ``re(p) >= 0`` and ``p != 0``,
    ``Eq(Abs(arg(p)), 0)`` as ``p > 0`` and ``Eq(Abs(arg(p)), pi/2)`` as
    ``Eq(re(p), 0)`` and ``p != 0`` (``arg(0)`` is not defined: the
    conditions exclude ``p = 0``)."""
    if not isinstance(node, (Lt, Le, Eq)) or not isinstance(node.lhs, Abs):
        return node
    inner = node.lhs.args[0]
    if not isinstance(inner, Arg):
        return node
    p_ = _expr(inner.args[0])
    if p_.is_polar is True or p_.has(ExpPolar, PolarLift):
        return node
    if node.rhs == pi / 2:
        if isinstance(node, Lt):
            return gt(re(p_), 0)
        if isinstance(node, Le):
            return and_(ge(re(p_), 0), ne(p_, 0))
        return and_(eq(re(p_), 0), ne(p_, 0))
    if node.rhs == 0 and isinstance(node, Eq):
        return gt(p_, 0)
    return node


def _factored(cond: Boolean) -> Boolean:
    """``cond`` with the absorbed terms left out (``A | (A & B)`` as
    ``A``, ``A & (A | B)`` as ``A``) and the conjuncts common to all the
    terms of a disjunction taken out (``(A & B) | (A & C)`` as
    ``A & (B | C)``)."""
    if not isinstance(cond, (And, Or)):
        return cond
    args = [_factored(to_boolean(a)) for a in cond.args]
    dual: type[BooleanFunction] = Or if isinstance(cond, And) else And
    kept = [a for a in args
            if not (isinstance(a, dual) and any(b is not a and b in a.args for b in args))]
    if isinstance(cond, And):
        return and_(*kept)
    if len(kept) > 1 and all(isinstance(a, And) for a in kept):
        common = [c for c in kept[0].args if all(c in a.args for a in kept[1:])]
        if common:
            rest = [and_(*[to_boolean(c) for c in a.args if c not in common]) for a in kept]
            return and_(*[to_boolean(c) for c in common], _factored(or_(*rest)))
    return or_(*kept)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_eval_cond
def _eval_cond(cond: Boolean) -> Boolean:
    """The conditions evaluated again."""
    return _condsimp(to_boolean(cond.doit()))


def _unpolarify_boolean(cond: Boolean) -> Boolean:
    """:func:`unpolarify` on a condition."""
    current: Basic = cond
    while True:
        result = _unpolarify(current, False)
        if result == current:
            break
        current = result
    return to_boolean(current.subs([(exp_polar(ZERO), ONE), (polar_lift(ZERO), ZERO)]))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_my_unpolarify
def _my_unpolarify(f: Expr) -> Expr:
    """``f`` without polar numbers, the conditions of its ``Piecewise``
    simplified; the polar arguments of branched functions which are on
    the principal sheet are plain numbers (:func:`_principal_arguments`)."""
    e = unpolarify(f).doit()
    if e.has(ExpPolar):
        e = _principal_arguments(e)
    if e.has(LowerGamma):
        e = upper_gamma_sums(e)
    replaced = e.replace(lambda node: isinstance(node, Relational), _canonical_coeff)
    return _expr(replaced)


def upper_gamma_sums(e: Expr) -> Expr:
    """``e`` with the orders of the incomplete gamma functions which are
    polar numbers made plain (both functions are single valued in the
    order: ``lowergamma(exp_polar(I*pi)*v, a)`` is ``lowergamma(-v, a)``),
    and the sums ``c*gamma(s) - c*lowergamma(s, z)`` written
    ``c*uppergamma(s, z)`` (DLMF 8.2.3), which is defined at the poles of
    ``gamma(s)`` too.

    Not in SymPy (integration round 32, MG1): the integral of
    ``exp(-a*exp(u))*exp(-u*v)`` over ``(0, oo)`` (census
    ``maxima/laplace:43``) came out as ``a**v*gamma(-v) -
    a**v*lowergamma(v*exp_polar(I*pi), a)``, with a polar number which no
    later step accepted, undefined at the integers ``v`` where the
    integral is ``a**v*uppergamma(-v, a)``.

    >>> from sympy_extras.core import I, pi, symbols
    >>> from sympy_extras.functions import exp_polar, gamma, lowergamma
    >>> from sympy_extras.integrals.meijerint import upper_gamma_sums
    >>> a, v = symbols('a v', positive=True)
    >>> upper_gamma_sums(a**v*gamma(-v) - a**v*lowergamma(exp_polar(I*pi)*v, a))
    a**v*uppergamma(-v, a)
    """
    def polar_order(node: Basic) -> bool:
        return isinstance(node, (LowerGamma, UpperGamma)) and node.args[0].has(ExpPolar)

    def plain_order(node: Basic) -> Basic:
        assert isinstance(node, (LowerGamma, UpperGamma))
        order = _expr(unpolarify(_expr(node.args[0])))
        argument = _expr(node.args[1])
        return lowergamma(order, argument) if isinstance(node, LowerGamma) else uppergamma(order, argument)
    e = _expr(e.replace(polar_order, plain_order))
    terms = list(Add.make_args(e))
    for i, term in enumerate(terms):
        lowers = [node for node in Mul.make_args(term) if isinstance(node, LowerGamma)]
        if len(lowers) != 1:
            continue
        node = lowers[0]
        order, argument = _expr(node.args[0]), _expr(node.args[1])
        coefficient = term / node
        for j, other in enumerate(terms):
            if j == i or not any(isinstance(factor, Gamma) and factor.args[0] == order
                                 for factor in Mul.make_args(other)):
                continue
            constant = other / gamma(order)
            if constant.has(LowerGamma) or gammasimp(coefficient + constant) != 0:
                continue
            terms[j] = constant * uppergamma(order, argument)
            terms[i] = ZERO
            break
    return add(*terms)


def _polar_angle(e: Expr) -> Optional[Expr]:
    """The argument of ``e``, a product of a positive factor and powers of
    ``exp_polar(I*t)`` with numerical ``t``, on the Riemann surface of the
    logarithm: the sum of the ``t`` times their exponents; ``None`` for
    another expression."""
    angle: Expr = ZERO
    for term in Mul.make_args(e):
        # (not as_base_exp, which writes exp_polar(I*t) as exp_polar(1)**(I*t))
        base, exponent = (term.base, term.exp) if isinstance(term, Pow) else (term, ONE)
        if isinstance(base, ExpPolar):
            t = _expr(base.args[0]) / I
            if not (t.is_extended_real is True and t.is_number and exponent.is_number
                    and exponent.is_extended_real is True):
                return None
            angle = angle + t * exponent
        elif term.is_extended_positive is not True:
            return None
    return angle


def _principal_arguments(e: Expr) -> Expr:
    """``e`` with each argument of a function which is a polar number of
    argument in ``(-pi, pi)`` written as the plain number: the same point
    of the principal sheet (the bug: ``cos(x**2)*besselj(0, x)`` over
    ``(0, oo)`` had ``besseli(1/2, exp_polar(I*pi/2)/8)`` in its value,
    which ``unpolarify`` keeps in a branched function). A polar number on
    another sheet (``exp_polar(3*I*pi/2)``) or on the cut
    (``exp_polar(I*pi)``, a side of it) stays."""
    from sympy_extras.core.function import DefinedFunction

    def principal(argument: Expr) -> Expr:
        if not argument.has(ExpPolar):
            return argument
        angle = _polar_angle(argument)
        if angle is None:
            return argument
        inside = (-pi < angle) & (angle < pi)
        return _expr(unpolarify(argument)) if inside is true else argument

    def query(node: Basic) -> bool:
        return isinstance(node, DefinedFunction) and not isinstance(node, ExpPolar) and node.has(ExpPolar)

    def value(node: Basic) -> Basic:
        assert isinstance(node, DefinedFunction)
        arguments = [principal(_expr(a)) if isinstance(a, Expr) else a for a in node.args]
        if all(new is old for new, old in zip(arguments, node.args)):
            return node
        return _expr(node.func(*arguments))
    return _expr(e.replace(query, value))


def _my_unpolarify_cond(cond: Boolean) -> Boolean:
    return _eval_cond(_unpolarify_boolean(cond))


def _is_false(cond: Boolean) -> bool:
    return isinstance(cond, BooleanFalse)


# ---------------------------------------------------------------------------
# the theorems

# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_my_principal_branch
def _my_principal_branch(expr: Expr, period: Expr, full_pb: bool = False) -> Expr:
    """``expr`` brought nearer to its principal branch by removing
    superfluous factors (to the principal branch with ``full_pb``).

    For a G-function of period ``2*pi`` (single valued, ``exp(-z)``) a
    coefficient whose sheet is not known is written as the plain number
    ``unpolarify(expr)``, the point of the principal sheet: the function
    is the same on every sheet (not in SymPy, which keeps
    ``exp_polar(I*pi)*polar_lift(3 - p)``: the integral of
    ``exp(-p*t)*sinh(t)**3`` over ``(0, oo)`` had the condition
    ``Abs(arg(3 - p) + pi) < pi/2``, false for every real ``p``, where
    ``re(p) > 3`` is the condition of the integral of ``exp(-(p - 3)*t)``)."""
    res = principal_branch(expr, period)
    if res.has(PrincipalBranch) and period == 2 * pi:
        return unpolarify(expr)
    if not full_pb:
        res = _expr(res.replace(PrincipalBranch, _first_argument))
    return res


def _first_argument(*args: Basic) -> Basic:
    return args[0]


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_rewrite_saxena_1
def _rewrite_saxena_1(fac: Expr, po: Expr, g: MeijerG, x: Symbol) -> tuple[Expr, MeijerG]:
    """The integral of ``fac*po*g`` over ``(0, oo)`` as that of ``C*G``,
    ``G`` with argument ``a*x`` (``po = x**s``)."""
    _, s = _get_coeff_exp(po, x)
    a, b = _get_coeff_exp(g.argument, x)
    a = _my_principal_branch(a, g.get_period())
    # the substitution t = x**b
    C = fac / (abs_(b) * a**((s + 1) / b - 1))

    def tr(params: Sequence[Expr]) -> list[Expr]:
        return [c + (1 + s) / b - 1 for c in params]
    return C, _g(tr(g.an), tr(g.aother), tr(g.bm), tr(g.bother), a * x)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_check_antecedents_1
def _check_antecedents_1(g: MeijerG, x: Symbol, helper: bool = False) -> Boolean:
    """The condition under which the Mellin transform of ``g`` exists at
    ``s = 1``, the integral of ``g`` over ``(0, oo)`` ([L], section 5.6.1);
    with ``helper`` whether the integral over ``(1, oo)`` exists."""
    delta = g.delta
    eta, _ = _get_coeff_exp(g.argument, x)
    m, n, p, q = len(g.bm), len(g.an), len(g.ap), len(g.bq)
    if p > q:
        # the integral of G(eta*x) is that of x**(-2)*G'(x/eta), G' the
        # flipped function, and x**(-2) lowers its parameters by 2 (SymPy
        # leaves the factor out: exp(-1/x)/sqrt(x) had the integral
        # -2*sqrt(pi) over (0, oo), where it diverges)
        def tr(params: Sequence[Expr]) -> list[Expr]:
            return [-1 - c for c in params]
        return _check_antecedents_1(_g(tr(g.bm), tr(g.bother), tr(g.an), tr(g.aother), x / eta), x)

    tmp: list[Boolean] = [lt(-re(b), 1) for b in g.bm] + [lt(1, 1 - re(a)) for a in g.an]
    cond_3 = and_(*tmp)
    tmp += [lt(-re(b), 1) for b in g.bother]
    tmp += [lt(1, 1 - re(a)) for a in g.aother]
    cond_4 = gt(-re(g.nu) + Rational(q + 1 - p, 2), q - p)

    conds: list[Boolean] = []
    # case 1
    tmp1: list[Boolean] = [to_boolean(1 <= n), to_boolean(p < q), to_boolean(1 <= m)]
    tmp2: list[Boolean] = [to_boolean(1 <= p), to_boolean(1 <= m), to_boolean(q == p + 1),
                           to_boolean(not (n == 0 and m == p + 1))]
    tmp3: list[Boolean] = [to_boolean(1 <= p), to_boolean(q == p)]
    # ceiling(delta/2)
    for k in range(-((-delta.p) // (2 * delta.q)) + 1):
        tmp3 += [ne(abs_(unbranched_argument(eta)), (delta - 2 * k) * pi)]
    common = [gt(delta, 0), lt(abs_(unbranched_argument(eta)), delta * pi)]
    extra: list[Boolean] = [] if helper else [ne(eta, 0), cond_3]
    for t in [tmp1, tmp2, tmp3]:
        conds.append(and_(*(t + common + extra)))
    # case 2
    extra = [] if helper else [cond_3]
    conds.append(and_(n == 0, p + 1 <= m, m <= q, lt(abs_(unbranched_argument(eta)), delta * pi), *extra))
    # case 3
    extra = [] if helper else [cond_3, cond_4]
    conds.append(and_(p < q, 1 <= m, gt(delta, 0), eq(abs_(unbranched_argument(eta)), delta * pi), *extra))
    conds.append(and_(p <= q - 2, eq(delta, 0), eq(abs_(unbranched_argument(eta)), 0), *extra))
    # the extra case from the Wolfram functions site (Prudnikov, section 2.24.2)
    case_extra: list[Boolean] = [to_boolean(p == q), eq(delta, 0), eq(unbranched_argument(eta), 0), ne(eta, 0)]
    if not helper:
        case_extra += [cond_3]
    total: Expr = ZERO
    for a, b in zip(g.ap, g.bq):
        total = total + (b - a)
    case_extra += [lt(re(total), 0)]
    conds.append(and_(*case_extra))
    case_extra_2: list[Boolean] = [and_(gt(delta, 0), lt(abs_(unbranched_argument(eta)), delta * pi))]
    if not helper:
        case_extra_2 += [cond_3]
    conds.append(and_(*case_extra_2))
    return or_(*conds)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_int0oo_1
def _int0oo_1(g: MeijerG, x: Symbol) -> Expr:
    """The integral of ``g`` over ``(0, oo)``, the conditions assumed
    ([L], section 5.6.1, with s = 1).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.meijerint import _g, _int0oo_1
    >>> a, b, c, d, x, y = symbols('a b c d x y')
    >>> _int0oo_1(_g([a], [b], [c], [d], x*y), x)
    gamma(-a)*gamma(c + 1)/(y*gamma(-d)*gamma(b + 1))
    """
    eta, _ = _get_coeff_exp(g.argument, x)
    res: Expr = 1 / eta
    for b in g.bm:
        res = res * gamma(b + 1)
    for a in g.an:
        res = res * gamma(1 - a - 1)
    for b in g.bother:
        res = res / gamma(1 - b - 1)
    for a in g.aother:
        res = res / gamma(a + 1)
    return gammasimp(unpolarify(res))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_rewrite_saxena
def _rewrite_saxena(fac: Expr, po: Expr, g1: MeijerG, g2: MeijerG, x: Symbol,
                    full_pb: bool = False) -> Optional[tuple[Expr, MeijerG, MeijerG]]:
    """The integral of ``fac*po*g1*g2`` over ``(0, oo)`` as that of
    ``C*f1*f2`` with G-functions of arguments ``c*x``; ``None`` when the
    exponents are not rational."""
    def pb(g: MeijerG) -> MeijerG:
        a, b = _get_coeff_exp(g.argument, x)
        return _g(g.an, g.aother, g.bm, g.bother, _my_principal_branch(a, g.get_period(), full_pb) * x**b)

    _, s = _get_coeff_exp(po, x)
    _, b1 = _get_coeff_exp(g1.argument, x)
    _, b2 = _get_coeff_exp(g2.argument, x)
    if lt(b1, 0) is true:
        b1 = -b1
        g1 = _flip_g(g1)
    if lt(b2, 0) is true:
        b2 = -b2
        g2 = _flip_g(g2)
    if not isinstance(b1, Rational) or not isinstance(b2, Rational) or b1 == 0 or b2 == 0:
        return None
    m1, n1 = b1.p, b1.q
    m2, n2 = b2.p, b2.q
    tau = lcm(m1 * n2, m2 * n1)
    r1 = tau // (m1 * n2)
    r2 = tau // (m2 * n1)
    C1, g1 = _inflate_g(g1, r1)
    C2, g2 = _inflate_g(g2, r2)
    g1 = pb(g1)
    g2 = pb(g2)
    fac = fac * C1 * C2
    a1, b = _get_coeff_exp(g1.argument, x)
    a2, _ = _get_coeff_exp(g2.argument, x)
    # arbitrarily the x**s part goes to g1
    exponent = (s + 1) / b - 1
    fac = fac / (abs_(b) * a1**exponent)

    def tr(params: Sequence[Expr]) -> list[Expr]:
        return [c + exponent for c in params]
    f1 = _g(tr(g1.an), tr(g1.aother), tr(g1.bm), tr(g1.bother), a1 * x)
    f2 = _g(g2.an, g2.aother, g2.bm, g2.bother, a2 * x)
    return powdenest(fac, polar=True), f1, f2


def _positive(e: Expr) -> bool:
    return e.is_positive is True


def _negative(e: Expr) -> bool:
    return e.is_negative is True


def _left_supported(g: MeijerG) -> bool:
    """Whether ``g`` is a `G^{p,0}_{p,p}`, which vanishes for `|z| > 1`
    (no poles to the left of the contour: [L], section 5.2; ``H(1 - z)``,
    ``(1 - z)**a*H(1 - z)``)."""
    return not g.an and not g.bother and len(g.bm) == len(g.aother) >= 1


def _right_supported(g: MeijerG) -> bool:
    """Whether ``g`` is a `G^{0,p}_{p,p}`, which vanishes for `|z| < 1`
    (``H(z - 1)``, ``(z - 1)**a*H(z - 1)``)."""
    return not g.bm and not g.aother and len(g.an) == len(g.bother) >= 1


def _inverted(g1: MeijerG, g2: MeijerG, x: Symbol) -> tuple[MeijerG, MeijerG]:
    """The pair of G-functions of the same integral after the substitution
    `x \\to 1/x`: `\\int_0^\\infty G_1(\\sigma x) G_2(\\omega x) dx =
    \\sigma^{-2} \\int_0^\\infty G_1'(x/\\sigma) G_2'(x/\\omega) dx`, the
    G-functions flipped ([L], section 5.2) and the factor `x^{-2}` of the
    Jacobian taken into the first one (its parameters lowered by 2)."""
    def lowered(params: Sequence[Expr]) -> list[Expr]:
        return [c - 2 for c in params]
    f1 = _replace_symbol(_flip_g(g1), x, 1 / x)
    f1 = _g(lowered(f1.an), lowered(f1.aother), lowered(f1.bm), lowered(f1.bother), f1.argument)
    return f1, _replace_symbol(_flip_g(g2), x, 1 / x)


def _truncated_conditions(gl: MeijerG, go: MeijerG, x: Symbol, valid: Boolean) -> Boolean:
    """A sufficient condition for the theorem of :func:`_int0oo` when
    ``gl`` is a `G^{u,0}_{u,u}(\\sigma x)`, which vanishes for
    `x > 1/\\sigma` (``valid``: the parameters of both functions do not
    differ by positive integers, condition (1) of [P]).

    The integral is over `(0, 1/\\sigma)` only, so nothing at infinity
    matters, and [P] (section 2.24.1) has no case for it when the other
    function ``go`` (of argument `\\omega x`) is outside the sector of its
    Mellin–Barnes integral: ``exp(x)``, ``besseli(0, x)``, ``sqrt(2 - x)``
    or ``elliptic_k(x)`` times ``heaviside(1 - x)`` were refused. The
    theorem holds for them: for `p < q` the residue series of ``go`` (the
    poles of its `b_j`, `j \\le m`) converges for every `x`, uniformly on
    `[0, 1/\\sigma]`, and its integral term by term against the Mellin
    transform of ``gl`` (the Mellin transform of a function which vanishes
    for `x > 1/\\sigma`) is the residue series of the G-function of the
    result ([L], section 5.6, Slater's theorem); for `p = q` the series
    converges for `|\\omega x| < 1`, so for `|\\omega| < \\sigma`, and up to
    `|\\omega| = \\sigma` by Abel's theorem when the product is integrable
    at `x = 1/\\sigma`: ``gl`` behaves there as `(1 - \\sigma x)^{-\\rho}`
    and ``go``, on the ray `|\\arg \\omega| = c^* \\pi` of its singular point,
    as a function regular there plus `(1 - \\omega x)^{-\\mu}` times one
    (the exponents of its differential equation at the singular point
    are `0, 1, \\ldots, p - 2` and `-\\mu`).

    The conditions: `\\sigma > 0`, `\\Re \\rho < 1` (``gl`` integrable at
    its end), `\\Re(1 + d_h + b_j) > 0` (condition (2) of [P]: the product
    integrable at 0), and `p < q, m \\ge 1`, or `p = q` and
    `|\\omega| < \\sigma` or (`|\\omega| = \\sigma`, `|\\arg \\omega| = c^*
    \\pi`, `\\Re(\\mu + \\rho) < 1`). For `p > q` (``go`` only has an
    asymptotic expansion at 0) the cases 2 and 10 of [P] are complete.
    Sufficient, not necessary: an integral over a range where ``go`` has
    its singular point inside is left to the cases of [P].
    """
    sigma, _ = _get_coeff_exp(gl.argument, x)
    omega, _ = _get_coeff_exp(go.argument, x)
    m, n, p, q = len(go.bm), len(go.an), len(go.ap), len(go.bq)
    rho = gl.nu + 1
    mu = go.nu + Rational(p - q, 2) + 1
    if not _positive(sigma) or p > q or (p < q and m == 0):
        return false
    conds: list[Boolean] = [valid, lt(re(rho), 1)]
    conds += [gt(re(1 + d + b), 0) for d in gl.bm for b in go.bm]
    if p == q:
        cstar = m + n - p
        conds.append(or_(lt(abs_(omega), sigma),
                         and_(eq(abs_(omega), sigma), eq(abs_(unbranched_argument(omega)), cstar * pi),
                              lt(re(mu + rho), 1))))
    return and_(*conds)


def _truncation_cases(g1: MeijerG, g2: MeijerG, x: Symbol, valid: Boolean) -> Boolean:
    """The conditions of :func:`_truncated_conditions` for whichever of
    ``g1`` and ``g2`` vanishes on one side of a point: for `x > 1/\\sigma`
    directly, for `x < 1/\\sigma` after the substitution `x \\to 1/x`
    (:func:`_inverted`), which turns a `G^{0,u}_{u,u}` into a
    `G^{u,0}_{u,u}`."""
    conds: list[Boolean] = []
    if _left_supported(g1):
        conds.append(_truncated_conditions(g1, g2, x, valid))
    if _left_supported(g2):
        conds.append(_truncated_conditions(g2, g1, x, valid))
    if _right_supported(g1) or _right_supported(g2):
        f1, f2 = _inverted(g1, g2, x)
        if _left_supported(f1):
            conds.append(_truncated_conditions(f1, f2, x, valid))
        if _left_supported(f2):
            conds.append(_truncated_conditions(f2, f1, x, valid))
    return or_(*conds)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_check_antecedents
def _check_antecedents(g1: MeijerG, g2: MeijerG, x: Symbol) -> Boolean:
    """The condition under which the theorem for the integral of the
    product of two G-functions applies: the cases of [P], section 2.24.1
    (reproduced on the Wolfram functions site, MeijerG/21/02/03; with
    k = l = r = alpha = 1), and four of [L]."""
    sigma, _ = _get_coeff_exp(g1.argument, x)
    omega, _ = _get_coeff_exp(g2.argument, x)
    s, t, u, v = (Integer(len(g1.bm)), Integer(len(g1.an)), Integer(len(g1.ap)), Integer(len(g1.bq)))
    m, n, p, q = (Integer(len(g2.bm)), Integer(len(g2.an)), Integer(len(g2.ap)), Integer(len(g2.bq)))
    bstar = s + t - (u + v) / 2
    cstar = m + n - (p + q) / 2
    rho = g1.nu + (u - v) / 2 + 1
    mu = g2.nu + (p - q) / 2 + 1
    phi = q - p - (v - u)
    eta = 1 - (v - u) - mu - rho
    psi = (pi * (q - m - n) + abs_(unbranched_argument(omega))) / (q - p)
    theta = (pi * (v - s - t) + abs_(unbranched_argument(sigma))) / (v - u)

    def _c1() -> bool:
        for g in [g1, g2]:
            for i, j in itertools.product(g.an, g.bm):
                diff = i - j
                if diff.is_integer and diff.is_positive:
                    return False
        return True
    c1 = _c1()
    c2 = and_(*[gt(re(1 + i + j), 0) for i in g1.bm for j in g2.bm])
    c3 = and_(*[lt(re(1 + i + j), 1 + 1) for i in g1.an for j in g2.an])
    c4 = and_(*[gt((p - q) * re(1 + i - 1) - re(mu), Rational(-3, 2)) for i in g1.an])
    c5 = and_(*[gt((p - q) * re(1 + i) - re(mu), Rational(-3, 2)) for i in g1.bm])
    c6 = and_(*[gt((u - v) * re(1 + i - 1) - re(rho), Rational(-3, 2)) for i in g2.an])
    c7 = and_(*[gt((u - v) * re(1 + i) - re(rho), Rational(-3, 2)) for i in g2.bm])
    c8 = gt(abs_(phi) + 2 * re((rho - 1) * (q - p) + (v - u) * (q - p) + (mu - 1) * (v - u)), 0)
    c9 = gt(abs_(phi) - 2 * re((rho - 1) * (q - p) + (v - u) * (q - p) + (mu - 1) * (v - u)), 0)
    c10 = lt(abs_(unbranched_argument(sigma)), bstar * pi)
    c11 = eq(abs_(unbranched_argument(sigma)), bstar * pi)
    c12 = lt(abs_(unbranched_argument(omega)), cstar * pi)
    c13 = eq(abs_(unbranched_argument(omega)), cstar * pi)

    # the condition c14 as other people have read [P] (it differs from the
    # implementation of REDUCE, see SymPy's comment)
    z0 = exp(-(bstar + cstar) * pi * I)
    zos = unpolarify(z0 * omega / sigma)
    zso = unpolarify(z0 * sigma / omega)
    c14: Boolean
    if zos == 1 / zso:
        c14 = and_(eq(phi, 0), le(bstar + cstar, 1),
                   or_(ne(zos, 1), lt(re(mu + rho + v - u), 1), lt(re(mu + rho + q - p), 1)))
    else:
        def _cond(w: Expr) -> Boolean:
            # abs(arg(1 - w)) < pi, avoiding arg(0)
            if w == 1:
                return false
            return lt(abs_(arg_(1 - w)), pi)
        c14 = and_(eq(phi, 0), le(bstar - 1 + cstar, 0),
                   or_(and_(ne(zos, 1), _cond(zos)), and_(lt(re(mu + rho + v - u), 1), eq(zos, 1))))
        c14_alt = and_(eq(phi, 0), le(cstar - 1 + bstar, 0),
                       or_(and_(ne(zso, 1), _cond(zso)), and_(lt(re(mu + rho + q - p), 1), eq(zso, 1))))
        # all the symmetric cases are enumerated below, so the dual
        # condition is the one with (g1, g2) exchanged
        c14 = or_(c14, c14_alt)

    c15: Boolean
    try:
        lambda_c = (q - p) * abs_(omega)**(1 / (q - p)) * cos(psi) + (v - u) * abs_(sigma)**(1 / (v - u)) * cos(theta)
        if not _is_false(_eval_cond(gt(lambda_c, 0))):
            c15 = gt(lambda_c, 0)
        else:
            def lambda_s0(k1: Expr, k2: Expr) -> Expr:
                return k1 * (q - p) * abs_(omega)**(1 / (q - p)) * sin(psi) \
                    + k2 * (v - u) * abs_(sigma)**(1 / (v - u)) * sin(theta)
            us, uo = unbranched_argument(sigma), unbranched_argument(omega)
            lambda_s = piecewise(
                (lambda_s0(ONE, ONE) * lambda_s0(-ONE, -ONE), and_(eq(us, 0), eq(uo, 0))),
                (lambda_s0(sign(uo), ONE) * lambda_s0(sign(uo), -ONE), and_(eq(us, 0), ne(uo, 0))),
                (lambda_s0(ONE, sign(us)) * lambda_s0(-ONE, sign(us)), and_(ne(us, 0), eq(uo, 0))),
                (lambda_s0(sign(uo), sign(us)), true))
            c15 = or_(gt(lambda_c, 0),
                      and_(eq(lambda_c, 0), ne(lambda_s, 0), gt(re(eta), -1)),
                      and_(eq(lambda_c, 0), eq(lambda_s, 0), gt(re(eta), 0)))
    except TypeError:
        c15 = false

    conds: list[Boolean] = []
    conds.append(and_(m * n * s * t != 0, _positive(bstar), _positive(cstar), c1, c2, c3, c10, c12))  # 1
    conds.append(and_(eq(u, v), eq(bstar, 0), _positive(cstar), _positive(sigma), lt(re(rho), 1),
                      c1, c2, c3, c12))  # 2
    conds.append(and_(eq(p, q), eq(cstar, 0), _positive(bstar), _positive(omega), lt(re(mu), 1),
                      c1, c2, c3, c10))  # 3
    conds.append(and_(eq(p, q), eq(u, v), eq(bstar, 0), eq(cstar, 0), _positive(sigma), _positive(omega),
                      lt(re(mu), 1), lt(re(rho), 1), ne(sigma, omega), c1, c2, c3))  # 4
    # case 5 of [P] (Re(mu + rho) < 1 for sigma != omega) is left out: it
    # gave (1 - 2*x)**(-3/2)*(1 - x)**2 over (0, 1/2), which diverges, the
    # value -1/(12*sqrt(pi)); its integrals are those of
    # _truncation_cases (the singular point of the one at the end of the
    # range of the other, for sigma == omega)
    conds.append(_truncation_cases(g1, g2, x, to_boolean(c1)))
    conds.append(and_(gt(p, q), _positive(s), _positive(bstar), ge(cstar, 0), c1, c2, c3, c5, c10, c13))  # 6
    conds.append(and_(lt(p, q), _positive(t), _positive(bstar), ge(cstar, 0), c1, c2, c3, c4, c10, c13))  # 7
    conds.append(and_(gt(u, v), _positive(m), _positive(cstar), ge(bstar, 0), c1, c2, c3, c7, c11, c12))  # 8
    conds.append(and_(lt(u, v), _positive(n), _positive(cstar), ge(bstar, 0), c1, c2, c3, c6, c11, c12))  # 9
    conds.append(and_(gt(p, q), eq(u, v), eq(bstar, 0), ge(cstar, 0), _positive(sigma), lt(re(rho), 1),
                      c1, c2, c3, c5, c13))  # 10
    conds.append(and_(lt(p, q), eq(u, v), eq(bstar, 0), ge(cstar, 0), _positive(sigma), lt(re(rho), 1),
                      c1, c2, c3, c4, c13))  # 11
    conds.append(and_(eq(p, q), gt(u, v), ge(bstar, 0), eq(cstar, 0), _positive(omega), lt(re(mu), 1),
                      c1, c2, c3, c7, c11))  # 12
    conds.append(and_(eq(p, q), lt(u, v), ge(bstar, 0), eq(cstar, 0), _positive(omega), lt(re(mu), 1),
                      c1, c2, c3, c6, c11))  # 13
    conds.append(and_(lt(p, q), gt(u, v), ge(bstar, 0), ge(cstar, 0), c1, c2, c3, c4, c7, c11, c13))  # 14
    conds.append(and_(gt(p, q), lt(u, v), ge(bstar, 0), ge(cstar, 0), c1, c2, c3, c5, c6, c11, c13))  # 15
    # condition (14) of cases 16 and 17 is for phi = 0, where the phases of
    # the oscillations at the end (infinity for 17) are of the same order
    # and may cancel; for phi != 0 the integral converges when the
    # oscillating terms do (condition 9 for 17, |phi| in it: the amplitude
    # x**(alpha - 1 + (rho - 1/2)/(v - u) + (mu - 1/2)/(q - p)) against the
    # faster phase), the algebraic terms of the one against the oscillating
    # terms of the other (conditions 4 and 6) and the algebraic ones
    # together (condition 3); as SymPy read it (14) required phi = 0, and
    # cos(x**2)*besselj(0, x) over (0, oo) was refused. (REDUCE's tst14
    # takes Re(mu + rho + v - u) < 1 for phi != 0, which depends on the
    # factor the power of x is put in.)
    c14_16_17 = or_(c14, ne(phi, 0))
    conds.append(and_(gt(p, q), gt(u, v), ge(bstar, 0), ge(cstar, 0),
                      c1, c2, c3, c5, c7, c8, c11, c13, c14_16_17))  # 16
    conds.append(and_(lt(p, q), lt(u, v), ge(bstar, 0), ge(cstar, 0),
                      c1, c2, c3, c4, c6, c9, c11, c13, c14_16_17))  # 17
    conds.append(and_(eq(t, 0), _positive(s), _positive(bstar), _positive(phi), c1, c2, c10))  # 18
    conds.append(and_(eq(s, 0), _positive(t), _positive(bstar), _negative(phi), c1, c3, c10))  # 19
    conds.append(and_(eq(n, 0), _positive(m), _positive(cstar), _negative(phi), c1, c2, c12))  # 20
    conds.append(and_(eq(m, 0), _positive(n), _positive(cstar), _positive(phi), c1, c3, c12))  # 21
    conds.append(and_(eq(s * t, 0), _positive(bstar), _positive(cstar), c1, c2, c3, c10, c12))  # 22
    conds.append(and_(eq(m * n, 0), _positive(bstar), _positive(cstar), c1, c2, c3, c10, c12))  # 23

    # the cases of [Luke1969], not covered by Prudnikov's: the integral
    # exists from 0 to a > 0, G1 decays exponentially at infinity and the
    # Mellin transform of G2 exists (E1; E2 to E4 by symmetry). The other
    # function may oscillate at the end where the first one does not
    # decay (on the edge of its sector, p > q for G2 at 0 in E1): its
    # oscillations against the powers of the first one there are
    # conditions 5, 4, 7 and 6 of [P] (SymPy leaves them out, and gave
    # x*exp(-3/(2*x))*besselj(1/3, x), which grows as x**(1/2)*cos(x), a
    # value over (0, oo))
    mt1_exists = _check_antecedents_1(g1, x, helper=True)
    mt2_exists = _check_antecedents_1(g2, x, helper=True)
    conds.append(and_(mt2_exists, eq(t, 0), lt(u, s), _positive(bstar), c10, c1, c2, c3,
                      or_(le(p, q), c12, c5)))  # E1
    conds.append(and_(mt2_exists, eq(s, 0), lt(v, t), _positive(bstar), c10, c1, c2, c3,
                      or_(ge(p, q), c12, c4)))  # E2
    conds.append(and_(mt1_exists, eq(n, 0), lt(p, m), _positive(cstar), c12, c1, c2, c3,
                      or_(le(u, v), c10, c7)))  # E3
    conds.append(and_(mt1_exists, eq(m, 0), lt(q, n), _positive(cstar), c12, c1, c2, c3,
                      or_(ge(u, v), c10, c6)))  # E4

    # a short cut when one of these holds: the rest are corner cases
    r = or_(*conds)
    if not _is_false(_eval_cond(r)):
        return r

    conds.append(and_(gt(m + n, p), eq(t, 0), eq(phi, 0), _positive(s), _positive(bstar), _negative(cstar),
                      lt(abs_(unbranched_argument(omega)), (m + n - p + 1) * pi),
                      c1, c2, c10, c14, c15))  # 24
    conds.append(and_(gt(m + n, q), eq(s, 0), eq(phi, 0), _positive(t), _positive(bstar), _negative(cstar),
                      lt(abs_(unbranched_argument(omega)), (m + n - q + 1) * pi),
                      c1, c3, c10, c14, c15))  # 25
    # the upper bound (c* + 1)*pi of cases 26 and 27 (that of the symmetric
    # cases 32 and 33) was missing, as in SymPy
    conds.append(and_(eq(p, q - 1), eq(t, 0), eq(phi, 0), _positive(s), _positive(bstar),
                      ge(cstar, 0), lt(cstar * pi, abs_(unbranched_argument(omega))),
                      lt(abs_(unbranched_argument(omega)), (cstar + 1) * pi),
                      c1, c2, c10, c14, c15))  # 26
    conds.append(and_(eq(p, q + 1), eq(s, 0), eq(phi, 0), _positive(t), _positive(bstar),
                      ge(cstar, 0), lt(cstar * pi, abs_(unbranched_argument(omega))),
                      lt(abs_(unbranched_argument(omega)), (cstar + 1) * pi),
                      c1, c3, c10, c14, c15))  # 27
    conds.append(and_(lt(p, q - 1), eq(t, 0), eq(phi, 0), _positive(s), _positive(bstar),
                      ge(cstar, 0), lt(cstar * pi, abs_(unbranched_argument(omega))),
                      lt(abs_(unbranched_argument(omega)), (m + n - p + 1) * pi),
                      c1, c2, c10, c14, c15))  # 28
    conds.append(and_(gt(p, q + 1), eq(s, 0), eq(phi, 0), _positive(t), _positive(bstar), ge(cstar, 0),
                      lt(cstar * pi, abs_(unbranched_argument(omega))),
                      lt(abs_(unbranched_argument(omega)), (m + n - q + 1) * pi),
                      c1, c3, c10, c14, c15))  # 29
    # [P] has s + t > u (as in the symmetric case 24): with the bound on
    # arg(sigma) this differs from SymPy's s + t > 0 for s + t = u only,
    # whose values agree with quadrature (G^{1,0}_{1,2}, G^{2,0}_{2,3},
    # G^{1,1}_{2,3} times exp(-x)*x**d at random parameters)
    conds.append(and_(eq(n, 0), eq(phi, 0), gt(s + t, 0), _positive(m), _positive(cstar), _negative(bstar),
                      lt(abs_(unbranched_argument(sigma)), (s + t - u + 1) * pi),
                      c1, c2, c12, c14, c15))  # 30
    conds.append(and_(eq(m, 0), eq(phi, 0), gt(s + t, v), _positive(n), _positive(cstar), _negative(bstar),
                      lt(abs_(unbranched_argument(sigma)), (s + t - v + 1) * pi),
                      c1, c3, c12, c14, c15))  # 31
    conds.append(and_(eq(n, 0), eq(phi, 0), eq(u, v - 1), _positive(m), _positive(cstar),
                      ge(bstar, 0), lt(bstar * pi, abs_(unbranched_argument(sigma))),
                      lt(abs_(unbranched_argument(sigma)), (bstar + 1) * pi),
                      c1, c2, c12, c14, c15))  # 32
    conds.append(and_(eq(m, 0), eq(phi, 0), eq(u, v + 1), _positive(n), _positive(cstar),
                      ge(bstar, 0), lt(bstar * pi, abs_(unbranched_argument(sigma))),
                      lt(abs_(unbranched_argument(sigma)), (bstar + 1) * pi),
                      c1, c3, c12, c14, c15))  # 33
    conds.append(and_(eq(n, 0), eq(phi, 0), lt(u, v - 1), _positive(m), _positive(cstar), ge(bstar, 0),
                      lt(bstar * pi, abs_(unbranched_argument(sigma))),
                      lt(abs_(unbranched_argument(sigma)), (s + t - u + 1) * pi),
                      c1, c2, c12, c14, c15))  # 34
    conds.append(and_(eq(m, 0), eq(phi, 0), gt(u, v + 1), _positive(n), _positive(cstar), ge(bstar, 0),
                      lt(bstar * pi, abs_(unbranched_argument(sigma))),
                      lt(abs_(unbranched_argument(sigma)), (s + t - v + 1) * pi),
                      c1, c3, c12, c14, c15))  # 35
    return or_(*conds)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_int0oo
def _int0oo(g1: MeijerG, g2: MeijerG, x: Symbol, polar: bool = False) -> Expr:
    """The integral of ``g1*g2`` over ``(0, oo)`` as a G-function, the
    conditions assumed ([L], section 5.6.2, equation (1)). With ``polar``
    (not in SymPy) the argument is the quotient of the polar coefficients,
    on its sheet: the coefficients of the single valued G-functions are
    plain numbers (:func:`_my_principal_branch`), and ``a*c``, the quotient
    for ``exp(-a*x)/(x + c)``, is on the principal sheet where ``arg(a) +
    arg(c)`` is beyond ``pi`` (sympy/sympy#32178 MD2).

    >>> from sympy_extras.core import symbols, S
    >>> from sympy_extras.integrals.meijerint import _g, _int0oo
    >>> s, t, m = symbols('s t m')
    >>> g1 = _g([], [], [-S.Half, 0], [], s**2*t/4)
    >>> g2 = _g([], [], [m/2], [-m/2], t/4)
    >>> _int0oo(g1, g2, t)
    4*meijerg(((0, 1/2), ()), ((m/2,), (-m/2,)), s**(-2))/s**2
    """
    eta, _ = _get_coeff_exp(g1.argument, x)
    omega, _ = _get_coeff_exp(g2.argument, x)

    def neg(params: Sequence[Expr]) -> list[Expr]:
        return [-c for c in params]
    a1 = neg(g1.bm) + list(g2.an)
    a2 = list(g2.aother) + neg(g1.bother)
    b1 = neg(g1.an) + list(g2.bm)
    b2 = list(g2.bother) + neg(g1.aother)
    if polar:
        return _g(a1, a2, b1, b2, polar_lift(omega) / polar_lift(eta)) / eta
    return _g(a1, a2, b1, b2, omega / eta) / eta


# ---------------------------------------------------------------------------
# the rewriting as G-functions

def _polar_binding(value: Basic) -> Basic:
    """A binding with its numbers lifted to polar ones and its exponents
    unpolarified (SymPy's ``unpolarify(polarify(to, lift=True),
    exponents_only=True)``)."""
    if not isinstance(value, Expr):
        return value
    return unpolarify(polarify(value, lift=True)[0], exponents_only=True)


def _rewrite_table(f: Expr, x: Symbol) -> Optional[Rewriting]:
    """``f`` as a sum of G-functions by the table."""
    fz = f.subs(x, z)
    entries = lookup_table().get(_mytype(fz, z))
    if entries is None:
        return _rewrite_by_rule(f, x)
    for entry in entries:
        matched = fz.match(entry.formula)
        if not matched:
            continue
        subs: MatchDict = {k: _polar_binding(v) for k, v in matched.items()}
        try:
            if not entry.hint(subs):
                continue
        except TypeError:
            continue
        try:
            cond = _unpolarify_boolean(to_boolean(entry.cond.subs(subs)))
        except TypeError:
            # a condition b > 0 of a number which is not real
            continue
        if _is_false(_eval_cond(cond)):
            continue
        res = _entry_terms(entry, subs, x)
        if res:
            return res, cond
    return _rewrite_by_rule(f, x)


def _entry_terms(entry: TableEntry, subs: MatchDict, x: Symbol) -> Optional[list[GTerm]]:
    """The terms of a matched formula in ``x``; ``None`` when one of them
    fails: the other terms alone are not the function (SymPy drops the
    term and returns the others)."""
    res: list[GTerm] = []
    for fac, g in entry.terms(subs):
        try:
            coeff, power = _get_coeff_exp(unpolarify(_expr(fac.subs(subs)).subs(z, x), exponents_only=True), x)
            h = _replace_symbol(_subs_g(g, subs), z, x)
        except ValueError:
            return None
        if _has_infinity(coeff) or _has_infinity(power) or _has_infinity(h):
            return None
        h = _g(h.an, h.aother, h.bm, h.bother, unpolarify(h.argument, exponents_only=True))
        res.append((coeff, power, h))
    return res


def _monomial_argument(f: Expr, x: Symbol) -> bool:
    """Whether exactly one argument of ``f`` has ``x``, and it is
    ``c*x**r`` with a nonzero rational ``r``."""
    dependent = [_expr(arg) for arg in f.args if arg.has(x)]
    if len(dependent) != 1:
        return False
    try:
        _, power = _get_coeff_exp(dependent[0], x)
    except ValueError:
        return False
    return isinstance(power, Rational) and power != 0


def _hyper_as_g(f: Hyper, x: Symbol) -> Optional[Expr]:
    """``pFq(a; b; w)``, ``w = c*x**r``, as
    ``prod gamma(b)/prod gamma(a) G^{1,p}_{p,q+1}(-w | 1 - a; 0, 1 - b)``
    ([L] 5.6 (6), [P] 8.4.51.1): for ``p <= q`` (an entire function of
    ``w``), and for ``p = q + 1`` when ``-c`` is positive (the argument off
    the cut ``w > 1``). ``None`` at the parameters where the formula fails
    (an ``a_j`` or ``b_j`` a nonpositive integer: a polynomial, or an
    undefined function); symbolic parameters are taken generic, as the
    formulas of the table do."""
    p_, q_ = len(f.ap), len(f.bq)
    if p_ > q_ + 1 or any(isinstance(c, Integer) and c.p <= 0 for c in f.ap + f.bq):
        return None
    w = f.argument
    scale, _ = _get_coeff_exp(w, x)
    negative_scale = (-scale).is_extended_positive is True
    if p_ == q_ + 1 and not negative_scale:
        return None
    constant = mul(*[gamma(c) for c in f.bq]) / mul(*[gamma(c) for c in f.ap])
    return constant * _g([1 - c for c in f.ap], [], [0], [1 - c for c in f.bq],
                         -w if negative_scale else exp_polar(I * pi) * w)


def _sample_values(f: Expr, x: Symbol) -> dict[Symbol, Expr]:
    """Values of the parameters of ``f`` (its symbols but ``x``) for a
    numerical check: distinct rationals, integers for the integer ones."""
    values: dict[Symbol, Expr] = {}
    for k, s in enumerate(sorted(f.free_symbols - {x}, key=default_sort_key)):
        if not isinstance(s, Symbol):
            continue
        values[s] = Integer(k + 2) if s.is_integer else Rational(10 + 7 * k, 13)
    return values


def _agrees(f: Expr, terms: list[GTerm], x: Symbol) -> bool:
    """Whether ``f`` and the sum of the terms agree numerically at a few
    points ``x > 0`` (with sample values of the parameters); not when a
    value cannot be computed reliably."""
    values = _sample_values(f, x)
    represented = add(*[C * x**s * g for C, s, g in terms])
    for point in (Rational(7, 10), Rational(17, 10), Rational(3, 1)):
        values[x] = point
        a = reliable_value(_my_unpolarify(_expr(f.xreplace(values))), 15)
        b = reliable_value(_my_unpolarify(_expr(represented.xreplace(values))), 15)
        if a is None or b is None:
            return False
        try:
            va, vb = to_complex(a), to_complex(b)
        except TypeError:
            return False
        if abs(va - vb) > 1e-9 * max(1.0, abs(va)):
            return False
    return True


def _g_form_case(result: Expr, f: Expr) -> Optional[ConditionalExpr]:
    """The G-function form of ``f`` in the result of its rewrite rule and
    the condition under which it holds: the result itself, or for a
    ``Piecewise((v1, c1), ..., (generic, True))`` (the isolated values of
    the parameters where the generic form fails first) its last case
    written with G-functions and not with ``f``, under its condition and
    the negations of the conditions before it; ``None`` when there is no
    such form."""
    def usable(e: Expr) -> bool:
        return e != f and e.has(MeijerG) and not e.has(type(f))
    if not isinstance(result, Piecewise):
        return (result, true) if usable(result) else None
    pairs = [(_expr(pair.args[0]), to_boolean(pair.args[1])) for pair in result.args]
    for k in range(len(pairs) - 1, -1, -1):
        value, condition = pairs[k]
        if usable(value):
            return value, and_(condition, *[not_(c) for _, c in pairs[:k]])
    return None


def _rewrite_by_rule(f: Expr, x: Symbol) -> Optional[Rewriting]:
    """``f``, a function of a monomial ``c*x**r`` (its other arguments
    free of ``x``) which the table does not hold, as G-functions by its
    own formula: its rewrite rule to ``meijerg`` for a positive ``x`` (of
    a ``Piecewise`` the last case written with G-functions,
    :func:`_g_form_case`), or for a generalized
    hypergeometric function the formula of :func:`_hyper_as_g`. The terms
    must be ``C*x**s*G(a*x**b)`` or constants (written as the two
    G-functions of the table), and the representation is checked
    numerically at three points, the parameters at sample values: a rule
    holding only on part of the parameters' range is refused rather than
    trusted."""
    from sympy_extras.core.function import DefinedFunction
    from sympy_extras.core.rewriting import has_rule, rewrite
    if not _monomial_argument(f, x):
        return None
    cond: Boolean = true
    rewritten: Optional[Expr] = None
    if isinstance(f, Hyper):
        try:
            rewritten = _hyper_as_g(f, x)
        except ValueError:
            return None
    elif isinstance(f, DefinedFunction) and has_rule(type(f), 'meijerg'):
        # the variable is positive, as everywhere in the table (a rule
        # continues its form off the positive axis by polar_lift)
        positive = Dummy('x', positive=True)
        result = rewrite(f.xreplace({x: positive}), (), 'meijerg')
        if isinstance(result, Expr):
            back: dict[Basic, Basic] = {positive: x}
            found = _g_form_case(result.xreplace(back), f)
            if found is not None:
                rewritten, cond = found
    if rewritten is None or not rewritten.has(MeijerG):
        return None
    terms: list[GTerm] = []
    for term in Add.make_args(expand_mul(rewritten)):
        if not term.has(x):
            terms += [(term, ZERO, _g([1], [], [], [0], x)), (term, ZERO, _g([], [1], [0], [], x))]
            continue
        c, dependent = _coeff_mul(term, x)
        gs = [d for d in dependent if isinstance(d, MeijerG)]
        if len(gs) != 1:
            return None
        try:
            coeff, power = _get_coeff_exp(mul(*[d for d in dependent if not isinstance(d, MeijerG)]), x)
            _get_coeff_exp(gs[0].argument, x)
        except ValueError:
            return None
        if _has_infinity(c * coeff) or _has_infinity(power):
            return None
        terms.append((c * coeff, power, gs[0]))
    if not _agrees(f, terms, x):
        return None
    return terms, cond


def _rewrite_mellin(f: Expr, x: Symbol) -> Optional[Rewriting]:
    """``f`` as one G-function by its Mellin transform in the table of
    :mod:`.mellin` (one kernel), inverted as a Mellin–Barnes integral:
    ``f(x) = 1/(2 pi i) Integral(F(s) x**(-s), s)`` along a line of the
    strip. The representation is checked at a sample point when ``f`` has
    no parameters."""
    from .mellin import GammaQuotient, decompose_integrand, poles_separated
    from .slater import mellin_barnes
    product = decompose_integrand(f, x)
    if product is None or product.one_minus_power or product.log_power or len(product.matches) != 1:
        return None
    try:
        quotient = product.quotient()
    except ValueError:
        return None
    if quotient is None or not quotient.is_gamma_quotient():
        return None
    if lt(quotient.lower, quotient.upper) is not true or poles_separated(quotient) is not True:
        return None
    inverse = GammaQuotient(quotient.constant, quotient.bases + ((x, -ONE),), quotient.numerator,
                            quotient.denominator, quotient.lower, quotient.upper, quotient.condition,
                            quotient.extra)
    barnes = mellin_barnes(inverse)
    if barnes is None:
        return None
    try:
        g = _g(barnes.an, barnes.ap, barnes.bm, barnes.bq, barnes.z)
        coeff, power = _get_coeff_exp(_expr(barnes.prefactor), x)
        _get_coeff_exp(g.argument, x)
    except ValueError:
        return None
    if _has_infinity(coeff) or _has_infinity(g):
        return None
    if f.free_symbols == {x}:
        point = Rational(7, 10)
        value = reliable_value(_expr(f.subs(x, point)), 15)
        represented = reliable_value(_expr((coeff * x**power * g).subs(x, point)), 15)
        if value is None or represented is None or abs(complex(value) - complex(represented)) \
                > 1e-8 * max(1.0, abs(complex(value))):
            return None
    return [(coeff, power, g)], quotient.condition


# ---------------------------------------------------------------------------
# the recursive Mellin transform: the transform of a product of two
# G-functions by the theorem, written as gamma functions and inverted

class _GammaRewriteError(ValueError):
    """Raised by :func:`_rewrite_gamma` when a factor has no gamma form
    (SymPy's IntegralTransformError and MellinTransformStripError)."""


def _disjuncts(b: Boolean) -> tuple[Boolean, ...]:
    return b.args if isinstance(b, Or) else (b,)


def _conjuncts(b: Boolean) -> tuple[Boolean, ...]:
    return b.args if isinstance(b, And) else (b,)


#: a strip ``a < re(s) < b`` and the auxiliary conditions
Strip = tuple[Expr, Expr, Boolean]


def _real_part(*args: Basic) -> Basic:
    return _expr(args[0]).as_real_imag()[0]


# PORTED FROM SYMPY: sympy/integrals/transforms.py:_mellin_transform (process_conds)
def _strip(cond: Boolean, s: Symbol) -> Strip:
    """``cond`` (a conjunction) as a strip ``a < re(s) < b`` and the
    auxiliary conditions."""
    from sympy_extras.functions.elementary.miscellaneous import max_, min_
    from sympy_extras.solvers.inequalities import solve_inequality
    a: Expr = S.NegativeInfinity
    b: Expr = S.Infinity
    aux: Boolean = true
    t = Dummy('t', real=True)
    for c in _conjuncts(cond):
        a_: Expr = S.Infinity
        b_: Expr = S.NegativeInfinity
        aux_: list[Boolean] = []
        for d in _disjuncts(c):
            d_ = to_boolean(d.replace(Re, _real_part).subs(re(s), t))
            if not isinstance(d, Relational) or isinstance(d, (Eq, Ne)) or d_.has(s) or not d_.has(t):
                aux_.append(d)
                continue
            try:
                soln = solve_inequality(d_, t)
            except (NotImplementedError, ValueError, TypeError):
                aux_.append(d)
                continue
            if not isinstance(soln, Relational) or isinstance(soln, (Eq, Ne)):
                aux_.append(d)
                continue
            # SymPy's soln.lts == t: t on the smaller side
            smaller, greater = (soln.lhs, soln.rhs) if isinstance(soln, (Lt, Le)) else (soln.rhs, soln.lhs)
            if smaller == t:
                b_ = max_(greater, b_)
            elif greater == t:
                a_ = min_(smaller, a_)
            else:
                aux_.append(d)
        if not isinstance(a_, Infinity) and a_ != b:
            a = max_(a_, a)
        elif not isinstance(b_, NegativeInfinity) and b_ != a:
            b = min_(b_, b)
        else:
            aux = and_(aux, or_(*aux_))
    return a, b, aux


# PORTED FROM SYMPY: sympy/integrals/transforms.py:_mellin_transform
def _mellin_of_product(f: Expr, x: Symbol, s: Symbol) -> Optional[tuple[Expr, Strip]]:
    """The Mellin transform of ``f`` by the theorem for two G-functions
    (SymPy's integrator of the recursive method), with its strip."""
    from sympy_extras.core.function import count_ops
    r = _meijerint_definite_4(x**(s - 1) * f, x, only_double=True)
    if r is None:
        return None
    res, cond = r
    if _is_false(cond):
        return None
    F = _my_unpolarify(hyperexpand(res, rewrite='nonrepsmall'))
    # (the value of a G-function at 1 under the condition of its continuity there, re(nu) < -1, which
    # hyperexpand keeps when it is not decided, sympy/sympy#32178 HG5: a condition on the strip)
    extra: Boolean = true
    for p in [p for p in preorder_traversal(F) if isinstance(p, Piecewise)]:
        if len(p.args) == 2 and not p.args[0].expr.has(MeijerG) and p.args[1].cond is true \
                and p.args[1].expr.has(MeijerG):
            extra = and_(extra, p.args[0].cond)
            rule: dict[Expr, ExprLike] = {p: p.args[0].expr}
            F = F.xreplace(rule)
    strips = [_strip(and_(c, extra), s) for c in _disjuncts(cond)]
    strips = [st for st in strips if not _is_false(st[2])]
    if not strips:
        return None

    def key(st: Strip) -> tuple[SortKey, int]:
        ops = count_ops(st[2])
        return (default_sort_key(st[0] - st[1]), ops.p if isinstance(ops, Integer) else 0)
    strips.sort(key=key)
    return F, strips[0]


# PORTED FROM SYMPY: sympy/integrals/transforms.py:_rewrite_sin
def _rewrite_sin(m: Expr, n: Expr, s: Symbol, a: Optional[Expr],
                 b: Optional[Expr] = None) -> tuple[Expr, Expr, Expr]:
    """``sin(m*s + n)`` as ``fac/(gamma1*gamma2)``, the gammas on the right
    side of the strip ``(a, b)``: ``(gamma1, gamma2, fac)``.

    For ``m < 0`` the poles of ``gamma1`` go right: the first one is put at
    or right of ``b`` (SymPy puts it at or right of ``a``, on the strip for
    ``cos(pi*s/2)`` over ``(-1, 1)``: 'Gammas partially over the
    strip')."""
    from sympy_extras.functions.elementary.integers import ceiling
    m_ = expand_mul(m / pi)
    n_ = expand_mul(n / pi)
    if m_.is_negative is True and b is not None and b.is_finite is True:
        r = ceiling(-m_ * b - n_.as_real_imag()[0])
    else:
        r = ceiling(-m_ * (a if a is not None else ZERO) - n_.as_real_imag()[0])
    return gamma(m_ * s + n_ + r), gamma(1 - n_ - r - m_ * s), Integer(-1)**r * pi


def _linear_arg(arg: Expr, s: Symbol) -> tuple[Expr, Expr]:
    p = arg.as_poly(s)
    if p is None or p.degree() != 1:
        raise _GammaRewriteError("not linear in s: %s" % (arg,))
    coefficients = p.all_coeffs()
    return coefficients[0], coefficients[1]


#: ``Gamma(a*s + c)`` as ``(a, c)``
GammaFactorPair = tuple[Expr, Expr]
#: the parameters, the argument, the exponent and the factor of an inverse Mellin transform
GammaRewriting = tuple[list[Expr], list[Expr], list[Expr], list[Expr], Expr, Expr, Expr]


# PORTED FROM SYMPY: sympy/integrals/transforms.py:_rewrite_gamma
def _rewrite_gamma(f: Expr, s: Symbol, a: Optional[Expr], b: Optional[Expr]) -> GammaRewriting:
    """``f(s)`` as a product of gamma functions: ``(an, ap, bm, bq, arg,
    exponent, fac)`` with ``G(an, ap, bm, bq, arg/x**exponent)*fac`` the
    inverse Mellin transform of ``f`` over the strip ``(a, b)``;
    :class:`_GammaRewriteError` when a factor has no such form."""
    from functools import reduce
    from math import gcd
    from sympy_extras.functions.elementary.trigonometric import Cot
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.polys.polyroots import roots
    from sympy_extras.simplify.radsimp import fraction
    a_, b_ = a, b

    def left(c: Expr, is_numer: bool) -> Optional[bool]:
        # whether the pole at c lies to the left of the strip
        c = expand(re(c))
        if a_ is None and isinstance(b_, Infinity):
            return True
        if a_ is None:
            return b_ is not None and lt(c, b_) is true
        if b_ is None:
            return le(c, a_) is true
        if ge(c, b_) is true:
            return False
        if le(c, a_) is true:
            return True
        if is_numer:
            return None
        if a_.free_symbols or b_.free_symbols or c.free_symbols:
            return None
        raise _GammaRewriteError('Pole inside critical strip?')

    # 1) the constant c such that the inversion is in s' = c*s
    multipliers: list[Expr] = []
    for g in f.atoms(Gamma):
        if not g.has(s):
            continue
        argument = _expr(g.args[0])
        if isinstance(argument, Add):
            argument = argument.as_independent(s, as_Add=True)[1]
        multipliers.append(_coeff_mul(argument, s)[0])
    for g in f.atoms(Sin, Cos, Tan, Cot):
        if not g.has(s):
            continue
        argument = _expr(g.args[0])
        if isinstance(argument, Add):
            argument = argument.as_independent(s, as_Add=True)[1]
        multipliers.append(_coeff_mul(argument, s)[0] / pi)
    multipliers = [abs_(m) if m.is_extended_real else m for m in multipliers]
    common: Expr = ONE
    for m in multipliers:
        if not isinstance(m, Rational):
            common = m
            break
    multipliers = [m / common for m in multipliers]
    rationals = [m for m in multipliers if isinstance(m, Rational)]
    if len(rationals) != len(multipliers) or not common.is_extended_real:
        raise _GammaRewriteError("Nonrational multiplier")
    s_multiplier: Expr = common / Integer(reduce(lcm, [m.q for m in rationals], 1))
    if s_multiplier == common and rationals:
        s_multiplier = common * Integer(reduce(gcd, [m.p for m in rationals]))
    f = f.subs(s, s / s_multiplier)
    fac: Expr = ONE / s_multiplier
    exponent: Expr = ONE / s_multiplier
    if a_ is not None:
        a_ = a_ * s_multiplier
    if b_ is not None:
        b_ = b_ * s_multiplier

    # 2) the factors as gamma functions of s and exponentials of s
    numer, denom = fraction(f)
    pending: list[tuple[Expr, bool]] = [(e, True) for e in Mul.make_args(numer)] + \
        [(e, False) for e in Mul.make_args(denom)]
    facs: list[Expr] = []
    dfacs: list[Expr] = []
    numer_gammas: list[GammaFactorPair] = []
    denom_gammas: list[GammaFactorPair] = []
    exponentials: list[Expr] = []
    while pending:
        fact, is_numer = pending.pop()
        ugammas, lgammas = (numer_gammas, denom_gammas) if is_numer else (denom_gammas, numer_gammas)
        ufacs = facs if is_numer else dfacs
        poly = fact.as_poly(s) if fact.has(s) else None
        if not fact.has(s):
            ufacs.append(fact)
        elif isinstance(fact, (Pow, Exp)):
            if isinstance(fact, Pow):
                base, exp_ = fact.base, fact.exp
            else:
                base, exp_ = exp_polar(ONE), _expr(fact.args[0])
            if isinstance(exp_, Integer):
                cond = is_numer if exp_.p > 0 else not is_numer
                pending += [(base, cond)] * abs(exp_.p)
                continue
            if base.has(s):
                raise _GammaRewriteError("Unrecognised form %s" % (fact,))
            ca, cb = _linear_arg(exp_, s)
            if not is_numer:
                base = 1 / base
            exponentials.append(base**ca)
            facs.append(base**cb)
        elif poly is not None:
            if poly.degree() != 1:
                found = roots(poly.as_expr(), s)
                if not isinstance(found, dict) or sum(found.values()) != poly.degree():
                    raise _GammaRewriteError("the roots of %s" % (fact,))
                ufacs.append(poly.LC())
                for root_, multiplicity in found.items():
                    if isinstance(root_, Expr):
                        pending += [(s - root_, is_numer)] * multiplicity
                continue
            ca, cc = _linear_arg(fact, s)
            ufacs.append(ca)
            c = -cc / ca
            if left(c, is_numer):
                ugammas.append((ONE, -c + 1))
                lgammas.append((ONE, -c))
            else:
                ufacs.append(Integer(-1))
                ugammas.append((Integer(-1), c + 1))
                lgammas.append((Integer(-1), c))
        elif isinstance(fact, Gamma):
            ca, cb = _linear_arg(_expr(fact.args[0]), s)
            if is_numer:
                if (gt(ca, 0) is true and left(-cb / ca, is_numer) is False) or \
                        (lt(ca, 0) is true and left(-cb / ca, is_numer) is True):
                    raise _GammaRewriteError('Gammas partially over the strip.')
            ugammas.append((ca, cb))
        elif isinstance(fact, Sin):
            argument = _expr(fact.args[0])
            if is_numer:
                gamma1, gamma2, fac_ = gamma(argument / pi), gamma(1 - argument / pi), _expr(pi)
            else:
                m_, n_ = _linear_arg(argument, s)
                gamma1, gamma2, fac_ = _rewrite_sin(m_, n_, s, a_, b_)
            pending += [(gamma1, not is_numer), (gamma2, not is_numer)]
            ufacs.append(fac_)
        elif isinstance(fact, Tan):
            argument = _expr(fact.args[0])
            pending += [(Sin(argument), is_numer), (Sin(pi / 2 - argument), not is_numer)]
        elif isinstance(fact, Cos):
            argument = _expr(fact.args[0])
            pending += [(Sin(pi / 2 - argument), is_numer)]
        elif isinstance(fact, Cot):
            argument = _expr(fact.args[0])
            pending += [(Sin(pi / 2 - argument), is_numer), (Sin(argument), not is_numer)]
        else:
            raise _GammaRewriteError("Unrecognised form %s" % (fact,))
    fac = fac * mul(*facs) / mul(*dfacs)

    # 3) the gamma functions of argument c + s or c - s
    an: list[Expr] = []
    ap: list[Expr] = []
    bm: list[Expr] = []
    bq: list[Expr] = []
    for gammas, plus, minus, is_numer in [(numer_gammas, an, bm, True), (denom_gammas, bq, ap, False)]:
        while gammas:
            ca, c = gammas.pop()
            if ca != -1 and ca != 1:
                # Gauss's multiplication theorem
                if not isinstance(ca, Integer):
                    raise _GammaRewriteError("a is not an integer")
                size = abs(ca.p)
                newa = ca / size
                for k in range(size):
                    gammas.append((newa, c / size + Rational(k, size)))
                if is_numer:
                    fac = fac * (2 * pi)**Rational(1 - size, 2) * Integer(size)**(c - HALF)
                    exponentials.append(Integer(size)**ca)
                else:
                    fac = fac / ((2 * pi)**Rational(1 - size, 2) * Integer(size)**(c - HALF))
                    exponentials.append(Integer(size)**(-ca))
                continue
            if ca == 1:
                plus.append(1 - c)
            else:
                minus.append(c)
    for params in (an, ap, bm, bq):
        params.sort(key=default_sort_key)
    return an, ap, bm, bq, mul(*exponentials), exponent, fac


def _contour_line(strip: tuple[Expr, Expr]) -> Optional[Expr]:
    """A real part, irrational, strictly inside the strip when its ends are
    finite real numbers; ``None`` otherwise."""
    a, b = strip
    if not (a.is_number and b.is_number and a.is_finite and b.is_finite and lt(a, b) is true):
        return None
    return a + (b - a) * sqrt(2) / 2


def _shift_gammas(F: Expr, s: Symbol, c: Expr) -> Expr:
    """``F`` with each ``gamma(alpha*s + beta)`` (``alpha`` rational) whose
    poles lie on both sides of the line ``re(s) = c`` written, by its
    recurrence, as a gamma whose poles lie on one side times a rational
    function of ``s``."""
    from sympy_extras.functions.elementary.integers import floor
    from sympy_extras.functions.special.gamma_functions import Gamma
    rule: dict[Basic, Basic] = {}
    for g in F.atoms(Gamma):
        u = _expr(g.args[0])
        alpha = u.diff(s)
        beta = expand(u - alpha * s)
        if not isinstance(alpha, Rational) or alpha == 0 or s in beta.free_symbols or not beta.is_number:
            continue
        # the pole nearest to the side the poles do not extend to
        p0 = -beta / alpha
        distance = (p0 - c) * alpha
        if not gt(distance, 0) is true:
            continue
        shift = floor(distance)
        if not isinstance(shift, Integer):
            continue
        n = int(shift) + 1
        denominator: Expr = ONE
        for j in range(n):
            denominator = denominator * (u + j)
        rule[g] = gamma(u + n) / denominator
    return _expr(F.xreplace(rule)) if rule else F


def _inverse_mellin_on_line(F: Add, s: Symbol, x: Symbol, strip: tuple[Expr, Expr]) -> Optional[Expr]:
    """The inverse Mellin transform of the sum ``F`` term by term, all the
    terms inverted on one line of the strip; ``None`` when the strip has no
    numeric ends or a term cannot be inverted there.

    A pole of a term inside the strip (cancelled in the sum) must lie on the
    same side of the contour for all the terms. SymPy inverts each term
    over the whole strip, which may put the pole left of the contour for one
    term and right of it for another: a wrong result (for
    ``1/((x + 1)*(x + 2))`` an extra ``1/x``).
    """
    line = _contour_line(strip)
    if line is None:
        return None
    terms: list[Expr] = []
    for term in F.args:
        term_ = _expr(term)
        found = _inverse_mellin_meijerg(term_, s, x, (line, line))
        if found is None:
            shifted = _shift_gammas(term_, s, line)
            if shifted != term_:
                found = _inverse_mellin_meijerg(factor(shifted), s, x, (line, line))
        if found is None:
            return None
        terms.append(found)
    return add(*terms)


# PORTED FROM SYMPY: sympy/integrals/transforms.py:_inverse_mellin_transform (as_meijerg=True)
def _inverse_mellin_meijerg(F: Expr, s: Symbol, x: Symbol, strip: tuple[Expr, Expr]) -> Optional[Expr]:
    """The inverse Mellin transform of ``F`` over the strip as a sum of
    G-functions (times constants) of ``x``; ``None`` when a term has no
    gamma form or the G-function is not valid."""
    from sympy_extras.functions.special.gamma_functions import Gamma
    F = _expr(F.rewrite(Gamma))
    for form in (factor, expand_mul, expand):
        try:
            g = form(F)
        except BasePolynomialError:
            continue
        if isinstance(g, Add):
            on_line = _inverse_mellin_on_line(g, s, x, strip)
            if on_line is not None:
                return on_line
            terms: list[Expr] = []
            for term in g.args:
                found = _inverse_mellin_meijerg(_expr(term), s, x, strip)
                if found is None:
                    return None
                terms.append(found)
            return add(*terms)
        try:
            an, ap, bm, bq, C, e, fac = _rewrite_gamma(g, s, strip[0], strip[1])
            G = _g(an, ap, bm, bq, C / x**e)
        except (ValueError, TypeError, BasePolynomialError):
            continue
        return G * fac
    # a gamma function whose poles lie on both sides of the strip (gamma(s)
    # over (-1, 0)): by its recurrence, on a line of the strip
    line = _contour_line(strip)
    if line is None:
        return None
    shifted = _shift_gammas(F, s, line)
    if shifted == F:
        return None
    try:
        an, ap, bm, bq, C, e, fac = _rewrite_gamma(factor(shifted), s, line, line)
        return _g(an, ap, bm, bq, C / x**e) * fac
    except (ValueError, TypeError, BasePolynomialError):
        return None


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_rewrite_single (the recursive Mellin transform)
def _rewrite_recursive(f: Expr, x: Symbol) -> Optional[Rewriting]:
    """``f`` as G-functions by its Mellin transform, computed by the
    theorem for two G-functions, then inverted as G-functions."""
    s = _dummy('s', 'rewrite-single', f)
    g: Optional[Expr] = None
    found = _mellin_of_product(f, x, s)
    if found is not None:
        F, (a, b, _) = found
        g = _inverse_mellin_meijerg(F, s, x, (a, b))
    if g is None:
        # by analytic continuation in a scale c of the argument, set to 1
        # at the end (also when the dummy is already in the expression
        # there is no point in putting in another one)
        scale = _dummy_('a', 'rewrite-single')
        if scale not in f.free_symbols and _is_analytic(f, x):
            found = _mellin_of_product(f.subs(x, scale * x), x, s)
            if found is not None:
                F, (a, b, _) = found
                inverse = _inverse_mellin_meijerg(F, s, x, (a, b))
                g = None if inverse is None else inverse.subs(scale, ONE)
    if g is None or g.has(S.Infinity, S.NaN, S.ComplexInfinity):
        return None
    res: list[GTerm] = []
    for term in Add.make_args(g):
        c, m = _coeff_mul(term, x)
        if len(m) != 1 or not isinstance(m[0], MeijerG):
            return None
        h = m[0]
        try:
            coeff, power = _get_coeff_exp(h.argument, x)
        except ValueError:
            return None
        lifted = unpolarify(polarify(coeff, lift=True)[0], exponents_only=True)
        res.append((c, ZERO, _g(h.an, h.aother, h.bm, h.bother, lifted * x**power)))
    return res, true


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_rewrite_single
@cacheit
def rewrite_single(f: Expr, x: Symbol, recursive: bool = True) -> Optional[Rewriting]:
    """``f`` as a sum of single G-functions ``C*x**s*G(a*x**b)``, ``b``
    rational and ``C`` free of ``x``: the terms ``(C, s, G)`` and the
    condition under which they hold; ``None`` on failure. ``recursive``
    allows the Mellin transforms of :mod:`.mellin` when the table has no
    representation.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin, exp
    >>> from sympy_extras.integrals.meijerint import rewrite_single
    >>> x = symbols('x')
    >>> rewrite_single(sin(x), x)
    ([(sqrt(pi), 0, meijerg(((), ()), ((1/2,), (0,)), x**2/4))], True)
    >>> rewrite_single(exp(-x), x)
    ([(1, 0, meijerg(((), ()), ((0,), ()), x))], True)
    """
    if isinstance(f, (MeijerG, Hyper)) and any(c.has(x) for c in f.ap + f.bq):
        # parameters in x: not a G-function of a monomial in x (SymPy took
        # them as constants, sympy/sympy#32178 MI2: the integral of
        # meijerg([], [], [x], [], x) = x**x*exp(-x) over (1, 2) was a value
        # with its internal Dummy; hyper([x], [1], x) raised TypeError)
        return None
    if isinstance(f, MeijerG):
        coeff, m = _coeff_mul(factor(f.argument, x), x)
        if len(m) != 1:
            return None
        power = m[0]
        if isinstance(power, Pow):
            if power.base != x or not isinstance(power.exp, Rational):
                return None
        elif power != x:
            return None
        return [(ONE, ZERO, _g(f.an, f.aother, f.bm, f.bother, coeff * power))], true
    found = _rewrite_table(f, x)
    if found is not None:
        return found
    if isinstance(f, Mul) and all(isinstance(e, Exp) for e in f.args if e.has(x)):
        # a product of exponentials is one exponential (SymPy reaches
        # exp(2*a*x)*exp(2*b*x)*exp(2*c*x) through its recursive Mellin
        # transform, by an analytic continuation in the scale)
        exponent: Expr = ZERO
        for e in f.args:
            if isinstance(e, Exp):
                exponent = exponent + _expr(e.args[0])
        combined = mul(*[e for e in f.args if not isinstance(e, Exp)]) * exp(factor_terms(exponent))
        if combined != f:
            found = _rewrite_table(combined, x)
            if found is not None:
                return found
    if not recursive:
        return None
    found = _rewrite_recursive(f, x)
    if found is not None:
        return found
    return _rewrite_mellin(f, x)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_rewrite1
def _rewrite1(f: Expr, x: Symbol, recursive: bool = True) -> Optional[tuple[Expr, Expr, list[GTerm], Boolean]]:
    """``f`` as ``fac*po*g``, ``g`` a sum of single G-functions."""
    fac, po, g = _split_mul(f, x)
    found = rewrite_single(g, x, recursive)
    if found:
        return fac, po, found[0], found[1]
    return None


def _pair_key(pair: tuple[Expr, Expr], x: Symbol) -> tuple[int, int, int, int, SortKey, SortKey]:
    a, b = pair
    return (max(len(_exponents(a, x)), len(_exponents(b, x))),
            max(len(_functions(a, x)), len(_functions(b, x))),
            max(len(_find_splitting_points(a, x)), len(_find_splitting_points(b, x))),
            _node_count(a) + _node_count(b), default_sort_key(a), default_sort_key(b))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_rewrite2
def _rewrite2(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, list[GTerm], list[GTerm], Boolean]]:
    """``f`` as ``fac*po*g1*g2``, ``g1`` and ``g2`` sums of single
    G-functions."""
    fac, po, g = _split_mul(f, x)
    factors = _mul_args(g)
    # a factor which the table has only beside a step (acos(x)*Heaviside(1 - x)) counts as rewritable
    steps = [e for e in factors if isinstance(e, Heaviside)]
    if any(rewrite_single(e, x, False) is None and all(rewrite_single(e * h, x, False) is None for h in steps)
           for e in factors):
        return None
    parts = _mul_as_two_parts(g)
    if not parts:
        return None
    parts = sorted(parts, key=lambda pair: _pair_key(pair, x))
    for recursive, (fac1, fac2) in itertools.product((False, True), parts):
        g1 = rewrite_single(fac1, x, recursive)
        g2 = rewrite_single(fac2, x, recursive)
        if g1 and g2:
            cond = and_(g1[1], g2[1])
            if not _is_false(cond):
                return fac, po, g1[0], g2[0], cond
    return None


# ---------------------------------------------------------------------------
# indefinite integration

def _rewrite_hyperbolics_as_exp(f: Expr) -> Expr:
    """The hyperbolic functions of ``f`` as exponentials."""
    rule: dict[Basic, Basic] = {h: h.rewrite(Exp) for h in f.atoms(Sinh, Cosh, Tanh, Coth, Sech, Csch)}
    return _expr(f.xreplace(rule))


def _elementary_half_orders(f: Expr) -> Expr:
    """``f`` with the Bessel functions ``J``, ``Y``, ``I`` and ``K`` of an
    order which is half an odd integer written with sines, cosines and
    exponentials: the recurrences in the order (``expand_func``) bring
    them to the orders ``1/2`` and ``-1/2``, which are DLMF 10.16.1 and
    10.39.2 (``besselj(1/2, z) = sqrt(2)*sin(z)/(sqrt(pi)*sqrt(z))``,
    ``besselk(1/2, z) = sqrt(pi)*exp(-z)/(sqrt(2)*sqrt(z))``, principal
    branches)."""
    from sympy_extras.core.function import expand_func
    from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselK, BesselY

    def half_order(node: Basic) -> bool:
        if not isinstance(node, (BesselJ, BesselY, BesselI, BesselK)):
            return False
        order = node.order
        return isinstance(order, Rational) and order.q == 2

    def base(node: Basic) -> Basic:
        assert isinstance(node, (BesselJ, BesselY, BesselI, BesselK))
        order, z = node.order, node.argument
        if order not in (HALF, -HALF):
            return node
        root = sqrt(Integer(2)) / (sqrt(pi) * sqrt(z))
        if isinstance(node, BesselJ):
            return root * (sin(z) if order == HALF else cos(z))
        if isinstance(node, BesselY):
            return root * (-cos(z) if order == HALF else sin(z))
        if isinstance(node, BesselI):
            return root * (sinh(z) if order == HALF else cosh(z))
        return sqrt(pi) * exp(-z) / (sqrt(Integer(2)) * sqrt(z))

    def elementary(node: Basic) -> Basic:
        return expand_func(_expr(node)).replace(half_order, base)
    return _expr(f.replace(half_order, elementary))


def _ordered_first(results: list[ConditionalExpr]) -> ConditionalExpr:
    return min(results, key=lambda r: (_node_count(r[0]) + _node_count(r[1]), default_sort_key(r[0]),
                                       default_sort_key(r[1])))


#: how many times in a row :func:`meijerint_indefinite` integrates by parts
#: (``erf(x)**2`` needs two, ``x*erf(x)**2`` three)
_PARTS_DEPTH: Final = 3


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:meijerint_indefinite
@evaluating
def meijerint_indefinite(f: ExprLike, x: Symbol) -> Optional[ConditionalExpr]:
    """An antiderivative of ``f`` by rewriting it as G-functions, with the
    condition under which it holds; ``None`` when ``f`` cannot be
    rewritten.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin, exp, erf, besselj
    >>> from sympy_extras.integrals.meijerint import meijerint_indefinite
    >>> x = symbols('x')
    >>> meijerint_indefinite(sin(x), x)
    (-cos(x), True)
    >>> meijerint_indefinite(x*besselj(0, x), x)
    (x*besselj(1, x), True)
    >>> meijerint_indefinite(erf(x**3), x)
    (-x**4*lowergamma(2/3, x**6)/(sqrt(pi)*(x**6)**(2/3)) + x*erf(x**3), True)
    >>> meijerint_indefinite(x*exp(-x**2)*erf(x), x)
    (sqrt(2)*erf(sqrt(2)*x)/4 - exp(-x**2)*erf(x)/2, True)

    The expansions of the G-functions are written for a positive ``x``.
    For an ``x`` not known positive the antiderivative found is checked at
    negative points where the integrand is real and, for an ``x`` not known
    real, at complex points; the rewritings of
    :func:`~.meijer_branches.candidates` keep its values on the positive
    axis and change its branches off it, and the first which checks is
    returned, ``None`` when none does: ``lowergamma(2/3, x**6)`` for
    ``erf(x**3)`` becomes ``x**4*(x**6)**(-2/3)*lowergamma(2/3, x**6)``,
    entire as the integrand is, ``x*Ei(x*exp_polar(I*pi)) - I*pi*x +
    exp(-x)`` for ``Ei(-x)`` becomes ``x*Ei(-x) + exp(-x)``, with the
    branch of the integrand (SymPy's ``Piecewise((I*acosh(1/x),
    1/Abs(x**2) > 1), (-asin(1/x), True))`` for ``1/(x*sqrt(x**2 - 1))``
    is wrong for ``x < -1``, sympy/sympy#18060, sympy/sympy#30319, and
    stays refused). A sum, or a polynomial times G-functions, is
    integrated term by term, and a product with a factor whose derivative
    is a G-function (``erf``, ``Si``, ``Ei``, ``log``, ``atan``, ...) by
    parts (:mod:`.meijer_products`); a power ``x**a`` with a symbolic
    ``a`` gets SymPy's case ``a = -1``, ``Piecewise((x**(a + 1)/(a + 1),
    Ne(a, -1)), (log(x), True))``, and the other isolated values of the
    parameters at which an antiderivative is undefined (``a = -1`` of the
    ``lowergamma(a + 1, x)`` of ``x**a*exp(-x)``) are left to
    :func:`~.indefinite.indefinite_integral` (``docs/conventions.md``).

    A piece of a ``Piecewise`` antiderivative is returned alone only when
    it is right in every region of the positive axis too (the piece ``0``
    of ``Piecewise((0, Abs(x**3) < 1), ...)`` for ``x**2*Heaviside(x**3 -
    1)`` is not, sympy/sympy#32178 MI1), and the constant dropped from a
    ``Piecewise`` is the same in all its branches, which join where they
    meet (SymPy dropped each branch's own, MI5). A G-function or a
    hypergeometric function with ``x`` in its parameters is not
    integrated (``None``; SymPy took the parameters as constants, MI2).

    >>> from sympy_extras.functions import heaviside, meijerg
    >>> meijerint_indefinite(x**2*heaviside(x**3 - 1), x) is None
    True
    >>> meijerint_indefinite(meijerg([], [], [x], [], x), x) is None
    True
    """
    e = to_expr(f)
    if _variable_parameters(e, x):
        return None
    return _indefinite(e, x, _PARTS_DEPTH)


def _variable_parameters(e: Expr, x: Symbol) -> bool:
    """Whether a G-function or a hypergeometric function of ``e`` has ``x``
    in its parameters: no theorem of this module applies to it (SymPy took
    them as constants, sympy/sympy#32178 MI2: the integral of ``meijerg([],
    [], [x], [], x)``, that is ``x**x*exp(-x)``, over ``(1, 2)`` was a
    value with an internal Dummy)."""
    return any(isinstance(node, (MeijerG, Hyper)) and any(c.has(x) for c in node.ap + node.bq)
               for node in preorder_traversal(e))


def _indefinite(e: Expr, x: Symbol, depth: int) -> Optional[ConditionalExpr]:
    """:func:`meijerint_indefinite`, integrating by parts at most ``depth``
    times in a row; the factor free of ``x`` taken out first."""
    constant, g = e.as_independent(x, as_Add=False)
    if constant != 1 and g.has(x):
        found_g = _indefinite(g, x, depth)
        return None if found_g is None else (constant * found_g[0], found_g[1])
    power = _power_antiderivative(e, x)
    if power is not None:
        return power, true
    delegated, found = _substituted(e, x, depth)
    if delegated:
        return None if found is None else _checked(found, e, x)
    found = _meijerint_indefinite(e, x)
    if found is not None:
        checked = _checked(found, e, x)
        if checked is not None:
            return checked
    return _sums_and_products(e, x, depth)


def _power_antiderivative(e: Expr, x: Symbol) -> Optional[Expr]:
    """The antiderivative of ``c*x**a``, with SymPy's case ``a = -1`` for a
    symbolic ``a``; ``None`` for another integrand."""
    from .meijer_products import power_antiderivative
    c, rest = e.as_independent(x, as_Add=False)
    if isinstance(rest, Pow) and rest.base == x and not rest.exp.has(x) and not rest.exp.is_number:
        a = rest.exp
        return piecewise((c * x**(a + 1) / (a + 1), ne(a, -1)), (c * log(x), true))
    if rest == 1 or rest == x or (isinstance(rest, Pow) and rest.base == x and rest.exp.is_number):
        return power_antiderivative(e, x)
    return None


def _substituted(e: Expr, x: Symbol, depth: int) -> tuple[bool, Optional[ConditionalExpr]]:
    """``(True, found)`` when the antiderivative of ``e`` is computed through
    a substitution: the negative parameters written as minus positive ones,
    a negative ``x`` as minus a positive one, a positive ``x`` with
    splitting points as a real one; ``(False, None)`` otherwise."""
    flipped, back = _positive_parameters(e, x)
    if back:
        return True, _with_parameters(_indefinite(flipped, x, depth), back)
    if x.is_extended_real and (x.is_extended_positive or x.is_extended_negative):
        # the shifts below do not keep the sign of x, which hyperexpand
        # uses (the bug: the antiderivative of sqrt(n + 1)*(n + 2), n < 0,
        # had the derivative -sqrt(n + 1)*(n + 2) on (-1, 0))
        if x.is_extended_negative:
            # a negative x is -y for a positive y, the variable which the
            # expansions are written for (the bug: the antiderivative of
            # sin(x)/x, x < 0, was -Si(x), sympy/sympy#4706)
            y = Dummy(x.name, positive=True)
            found = _indefinite(_expr(e.subs(x, -y)), y, depth)
            return True, (None if found is None else (_expr(-found[0].subs(y, -x)),
                                                      to_boolean(found[1].subs(y, -x))))
        if _find_splitting_points(e, x) - {ZERO}:
            plain = Dummy(x.name, real=True)
            found = _indefinite(_expr(e.subs(x, plain)), plain, depth)
            return True, (None if found is None else (_expr(found[0].subs(plain, x)),
                                                      to_boolean(found[1].subs(plain, x))))
    return False, None


def _logarithms_of_powers(F: Expr, x: Symbol) -> Expr:
    """``F`` with ``log(P**n)`` written ``n*log(P)``: the expansions write
    ``log(x)`` as ``log(x**2)/2``, which is only right for ``re(x) > 0``:
    ``x*Ci(x) - sin(x)`` comes as ``x*Ci(x) - sin(x) + x*(log(x**2)/2 -
    log(x))``, whose derivative is ``Ci(x) - I*pi`` in the second
    quadrant."""
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Log):
        argument = node.args[0]
        if isinstance(argument, Pow) and argument.base.has(x) and isinstance(argument.exp, Integer):
            rule[node] = argument.exp*log(_expr(argument.base))
    return _expr(F.subs(rule)) if rule else F


def _checked(found: ConditionalExpr, e: Expr, x: Symbol) -> Optional[ConditionalExpr]:
    """The first of the antiderivatives rewritten from ``found`` which is not
    wrong where it claims to hold (:func:`_wrong_somewhere`, and
    :func:`_wrong_for_complex_x` for an ``x`` not known real); ``None`` when
    none is right."""
    from .meijer_branches import candidates, tidy
    F, condition = found
    if x.is_extended_positive:
        tried = [tidy(F, x)]
    else:
        # (log(1/x) written -log(x): the form continued from above the real line, right for x < 0)
        F = _continued_from_above(F, x)
        tried = candidates(F, e, x)
    powers = tidy(_logarithms_of_powers(F, x), x)
    if powers not in tried:
        tidied = tidy(F, x)
        tried.insert(tried.index(tidied) + 1 if tidied in tried else len(tried), powers)
    # a piece of a Piecewise alone holds on its region only: it is checked
    # in every region of the positive axis too (sympy/sympy#32178 MI1:
    # the piece 0 of the antiderivative of x**2*Heaviside(x**3 - 1) was
    # returned, MI5: the piece for x > 1 of that of (1 - x)**(3/2)/sqrt(x))
    regions = _region_points(F, e, x) if isinstance(F, Piecewise) else []
    for candidate in tried:
        piece = isinstance(F, Piecewise) and not isinstance(candidate, Piecewise)
        if _wrong_somewhere((candidate, condition), e, x, regions if piece else []):
            continue
        if not x.is_extended_real and _wrong_for_complex_x(candidate, e, x):
            continue
        return candidate, condition
    return None


#: the grid on which :func:`_region_points` looks for the regions of a
#: ``Piecewise``: ``37/29*2**k``, from about ``1/800`` to ``1300``
_REGION_GRID: Final[tuple[Expr, ...]] = tuple(Rational(37, 29) * Rational(2)**k for k in range(-10, 11))


def _region_points(F: Piecewise, f: Expr, x: Symbol) -> list[Expr]:
    """The points of :data:`_POSITIVE_POINTS` and, for each branch of
    ``F`` taken somewhere on :data:`_REGION_GRID` (the parameters at the
    positive values of :func:`_parameter_values`), the first point of the
    grid where it is."""
    parameters = sorted((s for s in (F.free_symbols | f.free_symbols) if s != x), key=lambda s: s.name)
    rule = _parameter_values(parameters, False)
    at: dict[Basic, Basic] = {} if rule is None else {s: v for s, v in rule.items()}
    points: list[Expr] = list(_POSITIVE_POINTS)
    taken: set[int] = set()
    for point in _REGION_GRID:
        at[x] = point
        for k, pair in enumerate(F.args):
            holds = pair.cond.xreplace(at)
            if holds is false:
                continue
            if holds is true and k not in taken:
                taken.add(k)
                points.append(point)
            break
    return points


def _sums_and_products(e: Expr, x: Symbol, depth: int) -> Optional[ConditionalExpr]:
    """The antiderivative of a sum (or of a polynomial times G-functions)
    term by term, else of a product by parts (:mod:`.meijer_products`)."""
    from .meijer_products import expanded_terms, integrate_by_parts
    terms = expanded_terms(e, x)
    if terms is not None:
        total: Expr = ZERO
        condition: Boolean = true
        for term in terms:
            coefficient, g = term.as_independent(x, as_Add=False)
            if not g.has(x):
                total = total + term * x
                continue
            found = _indefinite(g, x, depth)
            if found is None:
                break
            total = total + coefficient * found[0]
            condition = and_(condition, found[1])
        else:
            return total, condition
    if depth > 0:
        return integrate_by_parts(e, x, lambda g: _indefinite(g, x, depth - 1))
    return None


def _continued_from_above(F: Expr, x: Symbol) -> Expr:
    """``F`` with ``log(1/x)`` written ``-log(x)``: the two are the same
    function off the negative real axis, and the second is continuous from
    above there, as the principal powers are (the expansions for ``|x| >
    1`` have ``log(1/x)``: the antiderivative ``-4*x**(5/4)*log(1/x)/5 -
    16*x**(5/4)/25`` of ``x**(1/4)*log(x)`` was wrong at ``x = -3``)."""
    from sympy_extras.functions.elementary.exponential import Log
    reciprocal = Pow(x, Integer(-1))
    found = F.replace(lambda node: isinstance(node, Log) and node.args[0] == reciprocal, lambda node: -log(x))
    return found if isinstance(found, Expr) else F


#: the points off the real line, and on its negative part where the integrand is not real, at which the
#: antiderivative of an integrand in an x not known real is checked
_OFF_LINE_POINTS: Final[tuple[Expr, ...]] = (Rational(-333, 64), Rational(-1, 3), 1 + Rational(7, 5) * I,
                                            Rational(-2) + Rational(3, 2) * I, -Rational(1, 3) * I,
                                            Rational(3, 7) - 2 * I)


def _wrong_for_complex_x(F: Expr, f: Expr, x: Symbol) -> bool:
    """Whether ``F' - f`` is clearly not zero at a point of
    :data:`_OFF_LINE_POINTS` where ``f`` is a finite number (the parameters
    at small positive rational values): SymPy's ``lowergamma(2/3, x**6)``
    form for ``erf(x**3)`` and its ``acosh(x - I)`` for ``1/sqrt((x - I)**2 -
    1)`` hold on a part of the real line only."""
    parameters = sorted((s for s in (F.free_symbols | f.free_symbols) if s != x), key=lambda s: s.name)
    rule: dict[Symbol, Expr] = {s: Rational(2 * k + 3, 7) for k, s in enumerate(parameters)}
    difference = F.diff(x) - f
    for point in _OFF_LINE_POINTS:
        at = dict(rule)
        at[x] = _off_the_circles(F, x, point, rule)
        value = reliable_value(f, 20, at)
        if value is None or value.has(nan, oo, -oo, zoo):
            continue
        residual = reliable_value(difference, 20, at)
        if residual is None or residual.has(nan, oo, -oo, zoo):
            continue
        if abs(to_complex(residual)) > max(1.0, abs(to_complex(value))) * 1e-12:
            return True
    return False


#: the negative points at which :func:`meijerint_indefinite` checks an
#: antiderivative
_NEGATIVE_POINTS: Final[tuple[Rational, ...]] = (Rational(-333, 64), Rational(-3, 2), Rational(-1, 3))

#: the positive points at which it is checked for negative parameters
_POSITIVE_POINTS: Final[tuple[Rational, ...]] = (Rational(1, 3), Rational(3, 2), Rational(333, 64))

#: the complex points at which it is checked for an ``x`` not known real
_COMPLEX_POINTS: Final[tuple[Expr, ...]] = (I, 1 + I, Rational(-3, 2) + 2*I/3, Rational(1, 2) - 3*I/2)


#: the factor which moves a check point off the circle of convergence of a G-function
_NUDGE: Final[Rational] = Rational(9, 8)


def _off_the_circles(F: Expr, x: Symbol, point: Expr, rule: dict[Symbol, Expr]) -> Expr:
    """``point``, or ``9/8`` of it when an unexpanded G-function of ``F``
    with as many ``a`` as ``b`` parameters has an argument of modulus 1
    there (at most four times). Such a point is on the circle where the
    two expansions of the G-function meet, at which its series converges
    slowly or not at all: the check of the antiderivative of ``x*log(x)``
    at ``x = I`` evaluated two G-functions there at 1024 bits, 6 to 25
    seconds. The value on the circle is the limit of those on either side,
    so the point moved along its ray (same quadrant, same sign when real)
    checks the same formula."""
    circles = [g.argument for g in F.atoms(MeijerG) if isinstance(g, MeijerG) and len(g.ap) == len(g.bq)]
    if not circles:
        return point
    for _ in range(4):
        at: dict[Basic, Basic] = {s: v for s, v in rule.items()}
        at[x] = point
        if not any(abs_(_expr(z.xreplace(at))) == 1 for z in circles):
            return point
        point = _NUDGE*point
    return point


def _parameter_values(parameters: Sequence[Symbol], negative: bool) -> Optional[dict[Symbol, Expr]]:
    """Small rational values of ``parameters``: positive ones, or with
    ``negative`` the opposite ones for the parameters which may be
    negative (``None`` when none may be)."""
    rule: dict[Symbol, Expr] = {}
    flipped = False
    for k, s in enumerate(parameters):
        value: Expr = Rational(2 * k + 3, 7)
        if negative and s.is_extended_real is not False and s.is_extended_nonnegative is not True \
                and s.is_integer is not True:
            value, flipped = -value, True
        rule[s] = value
    return rule if flipped or not negative else None


def _wrong_somewhere(found: ConditionalExpr, f: Expr, x: Symbol, positive: Sequence[Expr] = ()) -> bool:
    """Whether the antiderivative ``found`` of ``f`` is wrong where it
    claims to hold: its derivative is clearly not ``f`` at a point of
    :data:`_NEGATIVE_POINTS` (``x`` not known positive) where ``f`` is
    real, at a point of :data:`_COMPLEX_POINTS` (``x`` not known real), or,
    the parameters which may be negative at negative values, at a point
    of :data:`_POSITIVE_POINTS` (the expansions of the G-functions are
    written for a positive ``x`` and positive parameters:
    ``x/sqrt(1 + x**2/a**2)`` for ``(a/sqrt(x**2 + a**2))**3`` is wrong
    for ``a < 0``, ``erf(x**3)`` gets ``lowergamma(2/3, x**6)``, which is
    wrong for a complex ``x``, sympy/sympy#30430); or, the parameters
    positive, at a point of ``positive`` (a piece of a ``Piecewise``
    antiderivative, :func:`_region_points`), where ``f`` need not be
    real."""
    F, condition = found
    parameters = sorted((s for s in (F.free_symbols | f.free_symbols) if s != x), key=lambda s: s.name)
    difference = F.diff(x) - f
    checks: list[tuple[dict[Symbol, Expr], Expr, bool]] = []
    for negative in (False, True):
        rule = _parameter_values(parameters, negative)
        if rule is None:
            continue
        if negative:
            checks.extend((rule, point, True) for point in _POSITIVE_POINTS if x.is_extended_negative is not True)
        else:
            # the positive points asked for, at which the integrand need not be real
            checks.extend((rule, point, False) for point in positive if x.is_extended_negative is not True)
        if not x.is_extended_positive:
            checks.extend((rule, point, True) for point in _NEGATIVE_POINTS)
        if x.is_extended_real is not True:
            checks.extend((rule, point, False) for point in _COMPLEX_POINTS)
    for rule, point, real in checks:
        at = dict(rule)
        at[x] = _off_the_circles(F, x, point, rule)
        replacements: dict[Basic, Basic] = {s: v for s, v in at.items()}
        holds = condition.xreplace(replacements)
        if holds is not true:
            continue
        value = reliable_value(f, 20, at)
        if value is None or value.has(nan, oo, -oo, zoo) or (real and value.has(I)):
            continue
        residual = reliable_value(difference, 20, at)
        if residual is None or residual.has(nan, oo, -oo, zoo):
            continue
        if abs(to_complex(residual)) > max(1.0, abs(to_complex(value))) * 1e-12:
            return True
    return False


def _meijerint_indefinite(e: Expr, x: Symbol) -> Optional[ConditionalExpr]:
    """:func:`meijerint_indefinite` of one term, without the substitutions
    of :func:`_substituted` and the checks."""
    results: list[ConditionalExpr] = []
    for a in sorted(_find_splitting_points(e, x) | {ZERO}, key=default_sort_key):
        found = _meijerint_indefinite_1(e.subs(x, x + a), x)
        if found is None:
            continue
        res = (found[0].subs(x, x - a), found[1])
        # SymPy's Piecewise((res, cond), (Integral(f, x), True)) has the
        # functions in every piece when cond is True, or when the
        # integrand has them too
        if _has(res[0], Hyper, MeijerG) and (res[1] is true or e.has(Hyper, MeijerG)):
            results.append(res)
        else:
            return res
    if e.has(Sinh, Cosh, Tanh, Coth, Sech, Csch):
        rv = meijerint_indefinite(_rewrite_hyperbolics_as_exp(e), x)
        if rv is not None:
            value = factor_terms(rv[0])
            exponentials = sorted(value.atoms(Exp), key=default_sort_key)
            return collect(value, [_expr(a) for a in exponentials]), rv[1]
    if results:
        return _ordered_first(results)
    return None


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_meijerint_indefinite_1
def _meijerint_indefinite_1(f: Expr, x: Symbol) -> Optional[ConditionalExpr]:
    """:func:`meijerint_indefinite` without the substitutions."""
    gs = _rewrite1(f, x)
    if gs is None:
        return None
    fac, po, gl, cond = gs
    res: Expr = ZERO
    for C, s, g in gl:
        a, b = _get_coeff_exp(g.argument, x)
        _, c = _get_coeff_exp(po, x)
        c = c + s
        # the substitution t = a*x**b, the integrand fac*t**rho*g, and
        # t**rho*G(params, t) = G(params + rho, t) ([L], page 150, (4));
        # the integral of G(params, t) is G(1, params + 1, 0, t) or the one
        # with 1 and 0 exchanged, whichever is well defined ([R], section 5)
        fac_ = fac * C * x**(1 + c) / b
        rho = (c + 1) / b
        t = _dummy('t', 'meijerint-indefinite', ONE)
        shifted = [p + rho for p in g.bm]
        if any(p.is_integer and le(p, 0) is true for p in shifted):
            r = -_g(list(g.an), list(g.aother) + [1 - rho], list(g.bm) + [-rho], list(g.bother), t)
        else:
            r = _g(list(g.an) + [1 - rho], list(g.aother), list(g.bm), list(g.bother) + [-rho], t)
        # the antiderivative is most often expected to be defined near 0
        at_zero = f.subs(x, ZERO)
        place: Optional[Expr] = ZERO if b.is_extended_nonnegative and not at_zero.has(S.NaN, S.ComplexInfinity) \
            else None
        expanded = hyperexpand(r.subs(t, a * x**b), place=place)
        res = res + powdenest(fac_ * expanded, polar=True)

    def clean(e: Expr) -> Expr:
        # the superfluous powers of x multiplied out
        return expand_mul(cancel(e), deep=False)

    res = piecewise_fold(res, evaluate=None)
    if isinstance(res, Piecewise):
        # the constant of the first branch chopped off all of them: SymPy
        # chopped each branch's own, and the antiderivative jumped where
        # the branches meet (sympy/sympy#32178 MI5: Piecewise((0, Abs(x) <
        # 1), (x*log(1/x)**2 + 2*x*log(1/x) + 2*x, 1/Abs(x) < 1), ...) for
        # log(x)**2*Heaviside(x - 1), whose second branch had lost its -2)
        branches = [(clean(pair.expr), pair.cond) for pair in res.args]
        chopped = _coeff_add(branches[0][0], x)[0]
        res = Piecewise(*[(_my_unpolarify(e - chopped), c) for e, c in branches])
    else:
        # the constants chopped off
        res = _my_unpolarify(add(*_coeff_add(clean(res), x)[1]))
    return res, _my_unpolarify_cond(cond)


def _breakpoint(cond: Boolean, x: Symbol) -> Optional[tuple[Expr, bool, bool]]:
    """A condition ``x < c``, ``x <= c``, ``x > c`` or ``x >= c`` with a real
    number ``c``: ``(c, below, closed)``, ``below`` when it holds for ``x``
    under ``c``; ``None`` for another condition."""
    if not isinstance(cond, (Lt, Le, Gt, Ge)):
        return None
    lhs, rhs = cond.lhs, cond.rhs
    below_ops = (Lt, Le)
    if lhs == x and not rhs.has(x):
        c, below = rhs, isinstance(cond, below_ops)
    elif rhs == x and not lhs.has(x):
        c, below = lhs, not isinstance(cond, below_ops)
    else:
        return None
    if not (c.is_number and c.is_extended_real):
        return None
    return c, below, isinstance(cond, (Le, Ge))


# PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_integral (the continuous antiderivative)
def _piecewise_antiderivative(f: Piecewise, x: Symbol) -> Optional[Expr]:
    """A continuous antiderivative of a ``Piecewise`` whose conditions are
    ``x`` against real numbers (each piece the first whose condition
    holds, as SymPy's ``Piecewise._eval_integral`` computes it): the
    antiderivatives of the pieces by the verified methods, each shifted
    to join the one before at the breakpoint; ``None`` for other
    conditions or a piece without an antiderivative."""
    from .indefinite import verified_antiderivative
    pieces: list[tuple[Expr, Optional[tuple[Expr, bool, bool]]]] = []
    for pair in f.args:
        if pair.cond is true:
            pieces.append((pair.expr, None))
            break
        point = _breakpoint(pair.cond, x)
        if point is None:
            return None
        pieces.append((pair.expr, point))
    # the line cut at the breakpoints, each interval taking the first piece
    # whose condition holds at a point inside it
    cuts = sorted({p[1][0] for p in pieces if p[1] is not None}, key=lambda c: float(c))
    if not cuts:
        return None
    samples = [cuts[0] - 1] + [(u + v) / 2 for u, v in zip(cuts[:-1], cuts[1:])] + [cuts[-1] + 1]

    def piece_at(point: Expr) -> Optional[Expr]:
        for expr, cond in pieces:
            if cond is None:
                return expr
            c, below, _ = cond
            if (lt(point, c) if below else gt(point, c)) is true:
                return expr
        return None
    total: Optional[Expr] = None
    branches: list[tuple[Expr, Boolean]] = []
    for i, sample in enumerate(samples):
        g = piece_at(sample)
        if g is None:
            return None
        if g.has(x):
            found = verified_antiderivative(g, x)
            if found is None:
                return None
            G = found[0]
        else:
            G = g * x
        if total is not None:
            c = cuts[i - 1]
            G = G + (total.subs(x, c) - G.subs(x, c))
            if G.has(S.NaN, S.ComplexInfinity):
                return None
        total = G
        branches.append((G, le(x, cuts[i]) if i < len(cuts) else true))
    return piecewise(*branches)


def meijer_antiderivative(f: ExprLike, x: Symbol) -> Optional[Expr]:
    """SymPy's ``integrate(f, x, meijerg=True, risch=False)``: each term of
    the sum, its constant factor out, by :func:`meijerint_indefinite` when
    the condition of the antiderivative is ``True``, else by the native
    ``manualintegrate``; a lone term whose products of ``sin`` and ``cos``
    are sums is integrated as that sum. ``None`` when a term has no
    antiderivative.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin, cos, besselj
    >>> from sympy_extras.integrals.meijerint import meijer_antiderivative
    >>> x = symbols('x')
    >>> meijer_antiderivative(3*sin(x) + x*besselj(0, x), x)
    x*besselj(1, x) - 3*cos(x)
    """
    from .manualintegrate import manualintegrate
    from .integral import Integral, is_unevaluated
    e = to_expr(f)
    if isinstance(e, Piecewise):
        return _piecewise_antiderivative(e, x)
    if not e.has(x):
        return e * x
    terms = Add.make_args(e)
    parts: list[Expr] = []
    for term in terms:
        coeff, g = term.as_independent(x, as_Add=False)
        h: Optional[Expr] = None
        found = meijerint_indefinite(g, x)
        if found is not None:
            if found[1] is not true:
                # SymPy's Piecewise with the unevaluated integral
                return None
            h = found[0]
        else:
            manual = manualintegrate(g, x)
            if not is_unevaluated(manual) and not manual.has(Integral):
                h = manual
        if h is None and len(terms) == 1:
            expanded = expand(sincos_to_sum(e), mul=True, deep=False)
            if isinstance(expanded, Add):
                return meijer_antiderivative(expanded, x)
        if h is None:
            return None
        parts.append(coeff * h)
    return add(*parts)


# ---------------------------------------------------------------------------
# definite integration

def _minus(value: Optional[ConditionalExpr]) -> Optional[ConditionalExpr]:
    return None if value is None else (-value[0], value[1])


def _positive_parameters(f: Expr, x: Symbol) -> tuple[Expr, dict[Symbol, Symbol]]:
    """``f`` with its negative symbols ``s`` other than ``x`` written
    ``-t``, ``t`` positive, and the symbols ``{t: s}``. The polar lift of a
    negative symbol has the argument ``pi`` beside that of its coefficient,
    and their sum may be a turn off the principal argument: the integral of
    ``exp(-2*I*pi*k*x)/(x**2 + 1)`` for ``k < 0`` had the value for ``k >
    0``, with the condition ``True``."""
    negative = sorted((s for s in f.free_symbols if s != x and s.is_extended_negative), key=lambda s: s.name)
    back: dict[Symbol, Symbol] = {Dummy(s.name, positive=True): s for s in negative}
    forward: dict[Basic, Basic] = {s: -t for t, s in back.items()}
    return (_expr(f.subs(forward)) if back else f), back


def _with_parameters(found: Optional[ConditionalExpr], back: dict[Symbol, Symbol]) -> Optional[ConditionalExpr]:
    if found is None:
        return None
    rule: dict[Basic, Basic] = {t: -s for t, s in back.items()}
    return _expr(found[0].subs(rule)), to_boolean(found[1].subs(rule))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:meijerint_definite
@evaluating
def meijerint_definite(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                       cases: bool = True) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``[a, b]`` by rewriting it as a product
    of two G-functions or as one: the value and its convergence
    condition, ``None`` when no theorem applies.

    The integral is brought to ``(0, oo)`` (by translations, reflections
    and Heaviside factors), the integrand written in several forms
    (:func:`_guess_expansion`), and each form rewritten as G-functions.
    Not in SymPy (:mod:`.meijer_substitutions`): a finite range is split
    at the points where the arguments vanish into ranges ``(0, d)``, where
    one G-function has a closed integral (``elliptic_k(x**2)*x`` over
    ``(0, 1)``, the singular point of ``K`` at the end); a half line
    ``(c, oo)`` is also inverted, ``x = 1/u``; arguments which are not
    monomials are made monomials by the substitutions ``u = (x - x0)**2 +
    d``, ``u = 1/(x - x1)`` and ``u = exp(-k*x)``; and the Bessel functions
    of an order which is half an odd integer are written with sines,
    cosines and exponentials when the theorems fail on them
    (:func:`_elementary_half_orders`: the G-function of ``besselj(-1/2,
    t)**2`` has parameters which differ by an integer).

    With ``cases`` (not in SymPy) the isolated values of the parameters
    where the condition fails or the value keeps a G-function of argument
    1 are integrated at the point and come first, ``Eq(a, b)``, and a real
    parameter for whose one sign only the condition holds gets the value
    at 0 and on the other side (:func:`.meijer_substitutions.isolated_value_cases`,
    :func:`.meijer_substitutions.sign_cases`; see ``docs/conventions.md``);
    each case is kept when its integral is found within a tenth of the time
    limit. ``cases=False`` gives the generic value with its condition.

    The value has no polar numbers on the principal sheet, off the cut,
    inside branched functions (:func:`_principal_arguments`); those on
    other sheets stay (``docs/conventions.md``).

    Not in SymPy (sympy/sympy#32178 MD1, MD2): the expansion of the
    G-functions by ``hyperexpand`` is written with principal functions,
    right for positive parameters; it is compared with the G-functions at
    samples of complex parameters and, where they differ, its condition is
    restricted to the sector of its cuts, the principal sheets of the
    G-functions or the positive parameters (:func:`.meijer_sheets.sheet_condition`,
    ``docs/conventions.md``): ``exp(a*c)*expint(1, a*c)``, the integral of
    ``exp(-a*x)/(x + c)``, holds for ``|arg(a) + arg(c)| < pi``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo, Integer
    >>> from sympy_extras.functions import exp, sinc, sqrt, sin, cosh
    >>> from sympy_extras.integrals.meijerint import meijerint_definite
    >>> x = symbols('x')
    >>> meijerint_definite(exp(-x**2), x, -oo, oo)
    (sqrt(pi), True)
    >>> meijerint_definite(sinc(x)**2, x, -oo, oo)
    (pi, True)
    >>> meijerint_definite((x + 1)**3*exp(-x), x, Integer(0), oo)
    (16, True)
    >>> meijerint_definite(exp(-x**2), x, Integer(-1), Integer(2))
    (sqrt(pi)*erf(1)/2 + sqrt(pi)*erf(2)/2, True)
    >>> meijerint_definite(sin(sqrt(x**2 + 1))/sqrt(x**2 + 1), x, Integer(0), oo)
    (pi*besselj(0, 1)/2, True)
    >>> meijerint_definite(1/cosh(x), x, Integer(0), oo)
    (pi/2, True)
    >>> r = symbols('r', real=True)
    >>> meijerint_definite(sin(r*x)/x, x, Integer(0), oo)
    (Piecewise((0, Eq(r, 0)), (pi/2, r > 0), (-pi/2, r < 0)), True)
    """
    e, lower, upper = to_expr(f), to_expr(a), to_expr(b)
    if _variable_parameters(e, x):
        return None
    found = _meijerint_definite(e, x, lower, upper, True)
    if not cases or found is None or found[1] is true and not found[0].has(MeijerG):
        return found
    from .meijer_substitutions import isolated_value_cases, sign_cases

    def integrate(rule: dict[Basic, Basic]) -> Optional[ConditionalExpr]:
        return _meijerint_definite(_expr(e.subs(rule)), x, _expr(lower.subs(rule)), _expr(upper.subs(rule)), True)
    parameters = sorted((s for s in e.free_symbols | lower.free_symbols | upper.free_symbols
                         if isinstance(s, Symbol) and s != x), key=default_sort_key)
    return sign_cases(isolated_value_cases(found, parameters, integrate), parameters, integrate)


def _meijerint_definite(e: Expr, x: Symbol, lower: Expr, upper: Expr, substitute: bool) -> Optional[ConditionalExpr]:
    """:func:`meijerint_definite`, with ``substitute`` the changes of
    variable of :func:`.meijer_substitutions.substitutions` (made once)."""
    from .meijer_substitutions import finite_integral, half_line_integral, substitutions
    if e.has(DiracDelta) or e.has(SingularityFunctionNode):
        return None
    flipped, back = _positive_parameters(e, x)
    if back:
        forward: dict[Basic, Basic] = {s: -t for t, s in back.items()}
        found = _meijerint_definite(flipped, x, _expr(lower.subs(forward)), _expr(upper.subs(forward)), substitute)
        return _with_parameters(found, back)
    e_, x_, a_, b_ = e, x, lower, upper
    # a dummy in case a bound has x
    d = Dummy('x')
    e = e.subs(x, d)
    x = d
    if lower == upper:
        return ZERO, true
    results: list[ConditionalExpr] = []

    def keep(res: Optional[ConditionalExpr]) -> Optional[ConditionalExpr]:
        """``res`` when it has no G-function left (the answer), else
        ``None``, ``res`` kept for the end."""
        if res is None or _is_false(res[1]):
            return None
        if _has(res[0], MeijerG):
            results.append(res)
            return None
        return res
    if isinstance(lower, NegativeInfinity) and not isinstance(upper, Infinity):
        return _meijerint_definite(e.subs(x, -x), x, -upper, -lower, substitute)
    elif isinstance(lower, NegativeInfinity):
        # over (-oo, oo): split at a sensible point
        innermost = _find_splitting_points(e, x)
        for c in sorted(innermost, key=default_sort_key, reverse=True) + [ZERO]:
            if not c.is_extended_real:
                continue
            res1 = _meijerint_definite_2(e.subs(x, x + c), x)
            if res1 is None:
                continue
            # (not in SymPy: the same integral when f is even about c)
            reflected = e.subs(x, c - x)
            res2 = res1 if reflected == e.subs(x, c + x) else _meijerint_definite_2(reflected, x)
            if res2 is None:
                continue
            cond = _condsimp(and_(res1[1], res2[1]))
            if _is_false(cond):
                continue
            return res1[0] + res2[0], cond
    elif isinstance(lower, Infinity):
        return _minus(_meijerint_definite(e, x, upper, oo, substitute))
    elif lower == 0 and isinstance(upper, Infinity):
        res = keep(_meijerint_definite_2(e, x))
        if res is not None:
            return res
        # (not in SymPy) translations: (0, oo) is (c, oo) of f(x + c)
        res = _heaviside_splits(e, x, lower, True, results)
        if res is not None:
            return res
        res = keep(half_line_integral(e, x, lower, _find_splitting_points(e, x)))
        if res is not None:
            return res
    elif isinstance(upper, Infinity):
        res = _heaviside_splits(e, x, lower, False, results)
        if res is not None:
            return res
        res = keep(_meijerint_definite_2(e.subs(x, x + lower), x))
        if res is not None:
            return res
        if lower.is_extended_real:
            # (not in SymPy) the inversion x = c + 1/u, and the sum over
            # (c, oo) and (lower, c)
            res = keep(half_line_integral(e, x, lower, _find_splitting_points(e, x)))
            if res is not None:
                return res
    else:
        points = _find_splitting_points(e, x)
        # SymPy's route: the translation by lower, a rotation onto the
        # positive axis, a Heaviside factor (first when lower is a point
        # where an argument vanishes: the arguments stay monomials)
        shifted = e.subs(x, x + lower)
        phi = exp(I * arg_(upper - lower))
        routes = [lambda: _meijerint_definite_2(shifted.subs(x, phi * x) * heaviside(abs_(upper - lower) - x) * phi, x)]
        if lower.is_extended_real and upper.is_extended_real and (upper - lower).is_extended_nonzero:
            # (not in SymPy) pieces (0, d) at the points where the
            # arguments vanish, with the integral of one G-function there
            if (upper - lower).is_extended_negative:
                routes.append(lambda: _minus(finite_integral(e, x, upper, lower, points)))
            else:
                routes.append(lambda: finite_integral(e, x, lower, upper, points))
            if lower not in points and lower != 0:
                routes.reverse()
        for route in routes:
            res = keep(route())
            if res is not None:
                return res
    if e_.has(Sinh, Cosh, Tanh, Coth, Sech, Csch):
        rv = _meijerint_definite(_rewrite_hyperbolics_as_exp(e_), x_, a_, b_, False)
        if rv is not None:
            value = factor_terms(rv[0])
            exponentials = sorted(value.atoms(Exp), key=default_sort_key)
            return collect(value, [_expr(a) for a in exponentials]), rv[1]
    elementary = _elementary_half_orders(e_)
    if elementary != e_:
        # (not in SymPy) the Bessel functions of half an odd integer order
        # as sines, cosines and exponentials: the G-function of
        # besselj(-1/2, t)**2 has parameters a1 - b1 = 1, outside the
        # theorems, and t*exp(-s*t)*besselj(-1/2, t)**2 over (0, oo) had
        # no value (census maxima/specint:255)
        rv = _meijerint_definite(elementary, x_, a_, b_, substitute)
        if rv is not None:
            return rv
    if substitute:
        # (not in SymPy) changes of variable which make the arguments monomials
        for _, pieces in substitutions(e_, x_, a_, b_):
            total: Expr = ZERO
            conditions: list[Boolean] = []
            for piece in pieces:
                found = _meijerint_definite(piece.integrand, piece.variable, piece.lower, piece.upper, False)
                if found is None or _is_false(found[1]):
                    break
                total = total + found[0]
                conditions.append(found[1])
            else:
                res = keep((total, _condsimp(and_(*conditions))))
                if res is not None:
                    return res
    if results:
        return _ordered_first(results)
    return None


def _heaviside_splits(e: Expr, x: Symbol, lower: Expr, skip_lower: bool,
                      results: list[ConditionalExpr]) -> Optional[ConditionalExpr]:
    """The integral of ``e`` over ``(lower, oo)`` as that of ``e(x + c)*
    Heaviside(x + c - lower)`` over ``(0, oo)`` for the splitting points ``c
    <= lower`` (but ``lower`` with ``skip_lower``): the first value without
    a G-function; those with one are added to ``results``."""
    for split in sorted(_find_splitting_points(e, x), key=default_sort_key):
        if ge(lower - split, 0) is not true or (skip_lower and split == lower):
            continue
        res = _meijerint_definite_2(e.subs(x, x + split) * heaviside(x + split - lower), x)
        if res is None or _is_false(res[1]):
            continue
        if not _has(res[0], MeijerG):
            return res
        results.append(res)
    return None


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_guess_expansion
def _guess_expansion(f: Expr, x: Symbol) -> list[Expr]:
    """Sensible rewritings of the integrand: as it is, ``expand_mul``,
    ``expand``, the trigonometric expansion and the power reduction of
    ``sin`` and ``cos``."""
    res = [f]
    saw = {f}

    def push(e: Expr) -> None:
        if e not in saw:
            res.append(e)
            saw.add(e)
    push(expand_mul(f))
    push(expand(f))
    if f.has(Sin, Cos, Tan, Cot, Sec, Csc, Sinh, Cosh, Tanh, Coth, Sech, Csch):
        push(expand_mul(expand_trig(f)))
    if f.has(Sin, Cos):
        push(sincos_to_sum(f))
    return res


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_meijerint_definite_2
def _meijerint_definite_2(f: Expr, x: Symbol) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(0, oo)``, the forms of
    :func:`_guess_expansion` in turn."""
    dummy = _dummy('x', 'meijerint-definite2', f, positive=True)
    f = f.subs(x, dummy)
    x = dummy
    if f == 0:
        return ZERO, true
    for g in _guess_expansion(f, x):
        res = _meijerint_definite_3(g, x)
        if res is not None:
            # (not in SymPy: its value for a Bessel function of a negative integer order is 0)
            return res[0], and_(res[1], *lower_parameters_defined(res[0]))
    # (not in SymPy) a factor which is a series of exponentials (1/cosh(x),
    # 1/(exp(x) + 1), log(1 - exp(-x)), ...) integrated term by term
    from .meijer_series import meijerint_series  # meijer_series imports this module
    found = meijerint_series(f, x)
    if found is not None:
        return found[0], and_(found[1], *lower_parameters_defined(found[0]))
    # (not in SymPy) exponents of x which are not commensurable (x and
    # x**sqrt(2)), Wright and Mittag-Leffler functions: Fox H-functions
    from .foxh import foxh_integrate  # foxh imports this module
    found = foxh_integrate(f, x)
    if found is not None:
        return found[0], and_(found[1], *lower_parameters_defined(found[0]))
    return None


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_meijerint_definite_3
def _meijerint_definite_3(f: Expr, x: Symbol) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(0, oo)``, by linearity when the whole
    fails."""
    res = _meijerint_definite_4(f, x)
    if res is not None and not _is_false(res[1]):
        return res
    if isinstance(f, Add):
        found = [_meijerint_definite_4(_expr(g), x) for g in f.args]
        values: list[Expr] = []
        conds: list[Boolean] = []
        for r in found:
            if r is None:
                return None
            values.append(r[0])
            conds.append(r[1])
        c = and_(*conds)
        if not _is_false(c):
            return add(*values), c
    return None


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_meijerint_definite_4
def _meijerint_definite_4(f: Expr, x: Symbol, only_double: bool = False) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(0, oo)`` by the theorems: ``f`` as one
    G-function (not with ``only_double``) or as a product of two."""
    if not only_double:
        gs = _rewrite1(f, x, recursive=False)
        if gs is not None:
            fac, po, g, cond = gs
            res: Expr = ZERO
            for C, s, h in g:
                if C == 0:
                    continue
                C, h = _rewrite_saxena_1(fac * C, po * x**s, h, x)
                res = res + C * _int0oo_1(h, x)
                cond = and_(cond, _check_antecedents_1(h, x))
                if _is_false(cond):
                    break
            cond = _my_unpolarify_cond(cond)
            if not _is_false(cond):
                found = _on_its_sheet(_my_unpolarify(hyperexpand(res)), res, cond)
                if found is not None:
                    return found
    gs2 = _rewrite2(f, x)
    if gs2 is not None:
        for full_pb in [False, True]:
            fac, po, g1, g2, cond = gs2
            res = ZERO
            exact: Expr = ZERO
            done = False
            for C1, s1, f1 in g1:
                for C2, s2, f2 in g2:
                    r = _rewrite_saxena(fac * C1 * C2, po * x**(s1 + s2), f1, f2, x, full_pb)
                    if r is None:
                        # non-rational exponents
                        return None
                    C, f1_, f2_ = r
                    cond = and_(cond, _check_antecedents(f1_, f2_, x))
                    if _is_false(cond):
                        done = True
                        break
                    res = res + C * _int0oo(f1_, f2_, x)
                    exact = exact + C * _int0oo(f1_, f2_, x, True)
                if done:
                    break
            cond = _my_unpolarify_cond(cond)
            if not _is_false(cond):
                if only_double:
                    return res, cond
                found = _on_its_sheet(_my_unpolarify(hyperexpand(named_g_functions(res))), exact, cond)
                if found is not None:
                    return found
    return None


def _on_its_sheet(value: Expr, res: Expr, cond: Boolean) -> Optional[ConditionalExpr]:
    """``value``, the expansion of the G-functions ``res``, under
    ``cond`` and the condition on the parameters which keeps ``value`` on
    the sheet of ``res`` (:func:`.meijer_sheets.sheet_condition`; not in
    SymPy, where the expansion of ``meijerg(..., exp_polar(2*I*pi)*
    polar_lift(b)**2/4)`` gave the integral of ``exp(b*x**2 - x**4)`` for
    ``b > 0`` under no condition, sympy/sympy#32178 MD1); ``None`` when no
    such condition is found."""
    from .meijer_sheets import sheet_condition
    extra = sheet_condition(value, res, cond)
    if extra is None:
        return None
    if extra is not true:
        cond = _condsimp(and_(cond, extra))
        if _is_false(cond):
            return None
    return value, cond


def named_g_functions(e: Expr) -> Expr:
    """``e`` with each `G^{2,0}_{0,2}(z | b_1, b_2)` whose order
    `b_1 - b_2` is symbolic written as the Bessel function
    `2 z^{(b_1 + b_2)/2} K_{b_1 - b_2}(2 \\sqrt{z})` ([L]_ 6.4 (19), DLMF
    10.32.13 by Mellin inversion), which holds for every `b_1`, `b_2` and
    `|\\arg z| < \\pi`, where the Mellin–Barnes integral converges.

    Not in SymPy (round 32, MG1): ``hyperexpand`` writes the G-function
    as the sum of Slater's theorem, ``gamma(-n)*besseli(n, ...) + ...``,
    whose terms have poles at the integers ``n`` which cancel; for an
    integer symbol ``n`` the sum is not defined and the integral of
    ``t**(n - 1)*exp(-a/t)*exp(-s*t)`` over ``(0, oo)`` was left
    unevaluated (census ``maxima/specint:174``), where its value is
    ``2*(a/s)**(n/2)*besselk(n, 2*sqrt(a*s))`` for every ``n``. A
    G-function whose argument is not on the principal sheet stays.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import meijerg
    >>> from sympy_extras.integrals.meijerint import named_g_functions
    >>> z = Symbol('z', positive=True)
    >>> n = Symbol('n', integer=True, positive=True)
    >>> named_g_functions(meijerg([], [], [0, -n], [], z))
    2*besselk(n, 2*sqrt(z))/z**(n/2)
    >>> named_g_functions(meijerg([], [], [0, -3], [], z))
    meijerg(((), ()), ((-3, 0), ()), z)
    """
    def query(node: Basic) -> bool:
        if not isinstance(node, MeijerG) or node.an or node.aother or node.bother or len(node.bm) != 2:
            return False
        b1, b2 = node.bm
        if not (b1 - b2).free_symbols:
            return False
        angle = _polar_angle(node.argument)
        return angle is not None and (-pi < angle) & (angle < pi) is true

    def value(node: Basic) -> Basic:
        assert isinstance(node, MeijerG)
        b1, b2 = node.bm
        z = _expr(unpolarify(node.argument))
        # K is even in its order (DLMF 10.27.3): the order without a minus sign
        order = _expr(b1 - b2)
        if order.could_extract_minus_sign():
            order = -order
        return 2 * z**((b1 + b2) / 2) * besselk(order, 2 * sqrt(z))
    return _expr(e.replace(query, value))


# ---------------------------------------------------------------------------
# the inverse Laplace transform

# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_inflate_fox_h
def _inflate_fox_h(g: MeijerG, a: Expr) -> Optional[tuple[Expr, Expr]]:
    """``(C, H)`` with ``C*H`` the function defined as ``g`` with the
    integrand of its Mellin–Barnes integral divided by ``Gamma(a*s)``: for
    a rational ``a`` a G-function (by Gauss' multiplication theorem), for
    another real number ``a`` the Fox H-function with the pair ``(1, a)``
    added to the ``b`` parameters of the denominator (SymPy returns
    ``None``: the inverse Laplace transform of ``exp(-x**(1/sqrt(2)))``
    was not found); ``None`` for ``a`` zero or not a real number."""
    if a == 0:
        return None
    if not isinstance(a, Rational):
        if not a.is_number or a.is_extended_real is not True:
            return None
        if a.is_negative is True:
            return _inflate_fox_h(_flip_g(g), -a)
        if a.is_positive is not True:
            return None
        from sympy_extras.functions.special.foxh import FoxH, foxh

        def unit(params: Sequence[Expr]) -> list[tuple[Expr, Expr]]:
            return [(p, ONE) for p in params]
        h = foxh(unit(g.an), unit(g.aother), unit(g.bm), unit(g.bother) + [(ONE, a)], g.argument)
        # a Wright or Mittag-Leffler function when it is one (the inverse
        # transform of exp(-x**a) is the density of a stable law)
        wright = h.as_wright() if isinstance(h, FoxH) else None
        return ONE, (h if wright is None else wright)
    if a.p < 0:
        return _inflate_fox_h(_flip_g(g), -a)
    p, q = a.p, a.q
    # the substitution s -> q*s, then Gauss' theorem on the factor Gamma(p*s)
    D, g = _inflate_g(g, q)
    argument = g.argument
    D = D / ((2 * pi)**(Rational(1 - p, 2)) * Integer(p)**(-HALF))
    argument = argument / Integer(p)**p
    bs: list[Expr] = [Rational(n + 1, p) for n in range(p)]
    return D, _g(g.an, g.aother, g.bm, list(g.bother) + bs, argument)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_rewrite_inversion
def _rewrite_inversion(fac: Expr, po: Expr, g: MeijerG, x: Symbol) -> tuple[Expr, MeijerG]:
    """``fac*po*g`` as ``C*G``: the power ``po = x**s`` absorbed into
    ``g``."""
    _, s = _get_coeff_exp(po, x)
    a, b = _get_coeff_exp(g.argument, x)

    def tr(params: Sequence[Expr]) -> list[Expr]:
        return [c + s / b for c in params]
    return (powdenest(fac / a**(s / b), polar=True),
            _g(tr(g.an), tr(g.aother), tr(g.bm), tr(g.bother), g.argument))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_check_antecedents_inversion (statement_half)
def _statement_half(a: Expr, b: Expr, c: Expr, z_: Expr, x: Symbol, plus: bool) -> Boolean:
    """Half of :func:`_statement`, on the ray of ``exp(+-i*pi*re(c)/2)``."""
    coeff, exponent = _get_coeff_exp(z_, x)
    a = a * exponent
    b = b * coeff**c
    c = c * exponent
    w = b * exp((I if plus else -I) * re(c) * pi / 2)
    conds: list[Boolean] = [
        and_(or_(eq(b, 0), le(re(c), 0)), le(re(a), -1)),
        and_(ne(b, 0), eq(im(c), 0), gt(re(c), 0), lt(re(w), 0)),
        and_(ne(b, 0), eq(im(c), 0), gt(re(c), 0), le(re(w), 0), le(re(a), -1))]
    return or_(*conds)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_check_antecedents_inversion (statement)
def _statement(a: Expr, b: Expr, c: Expr, z_: Expr, x: Symbol) -> Boolean:
    """The convergence of the inversion integral of ``z**a * exp(b*z**c)``
    on the two rays."""
    return and_(_statement_half(a, b, c, z_, x, True), _statement_half(a, b, c, z_, x, False))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_check_antecedents_inversion
def _check_antecedents_inversion(g: MeijerG, x: Symbol) -> Boolean:
    """The condition under which the inverse Laplace transform of ``g``
    exists and :func:`_int_inversion` computes it ([L], sections 5.7–5.10).

    A comparison which cannot be decided (on which SymPy raises) makes the
    computation not valid here: ``false``.
    """
    zarg = g.argument
    _, e = _get_coeff_exp(zarg, x)
    if lt(e, 0) is true:
        # the argument should grow as |x| -> oo
        return _check_antecedents_inversion(_flip_g(g), x)

    # the notations of [L], sections 5.7-10
    mi, ni, pi_, qi = len(g.bm), len(g.an), len(g.ap), len(g.bq)
    m, n, p, q = Integer(mi), Integer(ni), Integer(pi_), Integer(qi)
    tau = m + n - p
    nu = q - m - n
    rho = (tau - nu) / 2
    sigma = q - p
    epsilon: Expr = HALF if qi - pi_ == 1 else (ONE if qi - pi_ > 1 else nan)
    bq_sum: Expr = add(*g.bq) if g.bq else ZERO
    ap_sum: Expr = add(*g.ap) if g.ap else ZERO
    delta = g.delta

    # whether the computation is valid
    if not (ge(delta, e / 2) is true or (pi_ >= 1 and pi_ >= qi)):
        return false

    # condition A: a valid G-function
    for a, b in itertools.product(g.an, g.bm):
        if (a - b).is_integer is True and gt(a, b) is true:
            return false

    def E(zz: Expr) -> Boolean:
        return and_(*[_statement(a - 1, ZERO, ZERO, zz, x) for a in g.an])

    # (not in SymPy) the theorems are for a positive coefficient b of the
    # argument b*x**e. For another one the Mellin-Barnes integral of the
    # G-function converges on the Bromwich line, where |arg(x)| < pi/2,
    # when |arg(b)| + e*pi/2 <= delta*pi (sympy/sympy#32178 MD5: the
    # inverse transform of exp(a**2*x**2)*erfc(a*x) was given for every a,
    # it holds for |arg(a)| <= pi/4); for p >= q, whose G-functions are
    # pieces of a function (log(b*x) = G(b*x) - G(b*x), each vanishing on
    # one side of |b*x| = 1), the coefficient positive (log(b*x)/x was
    # inverted for every b, its cut crosses the right half-plane for
    # re(b) < 0)
    coefficient, _ = _get_coeff_exp(zarg, x)
    sector: Boolean = true
    if coefficient.free_symbols:
        if pi_ >= qi:
            sector = eq(unbranched_argument(coefficient), 0)
        else:
            sector = le(abs_(unbranched_argument(coefficient)), (delta - e / 2) * pi)

    # p >= q: the asymptotic Slater expansion ([L], 5.2 (11)), which holds
    # even when parameters differ by integers
    if pi_ >= qi:
        return and_(sector, E(zarg))

    theta = (Rational(1 - (qi - pi_), 2) + bq_sum - ap_sum) / sigma

    def H(zz: Expr) -> Boolean:
        return _statement(theta, -sigma, 1 / sigma, zz, x)

    def Hp(zz: Expr) -> Boolean:
        return _statement_half(theta, -sigma, 1 / sigma, zz, x, True)

    def Hm(zz: Expr) -> Boolean:
        return _statement_half(theta, -sigma, 1 / sigma, zz, x, False)

    # [L], section 5.10 (p < q from here)
    conds: list[Boolean] = []
    # theorem 1
    conds.append(and_(1 <= ni, 1 <= mi, ge(rho * pi - delta, pi / 2), gt(delta, 0),
                      E(zarg * exp(I * pi * (nu + 1)))))
    # theorem 2, statements (2) and (3)
    conds.append(and_(pi_ + 1 <= mi, mi + 1 <= qi, gt(delta, 0), lt(delta, pi / 2), ni == 0,
                      ge((m - p + 1) * pi - delta, pi / 2),
                      Hp(zarg * exp(I * pi * (q - m))), Hm(zarg * exp(-I * pi * (q - m)))))
    # theorem 2, statement (5)
    conds.append(and_(mi == qi, ni == 0, gt(delta, 0), ge((sigma + epsilon) * pi - delta, pi / 2), H(zarg)))
    # theorem 3, statements (6) and (7)
    conds.append(and_(or_(and_(pi_ <= qi - 2, le(1, tau), le(tau, sigma / 2)),
                          and_(pi_ + 1 <= mi + ni, le(m + n, (p + q) / 2))),
                      gt(delta, 0), lt(delta, pi / 2), ge((tau + 1) * pi - delta, pi / 2),
                      Hp(zarg * exp(I * pi * nu)), Hm(zarg * exp(-I * pi * nu))))
    # theorem 4, statements (10) and (11)
    conds.append(and_(1 <= mi, gt(rho, 0), gt(delta, 0), lt(delta + rho * pi, pi / 2),
                      ge((tau + epsilon) * pi - delta, pi / 2),
                      Hp(zarg * exp(I * pi * nu)), Hm(zarg * exp(-I * pi * nu))))
    # the trivial case
    conds.append(to_boolean(mi == 0))
    # not done (in SymPy either): theorem 5 (general) and 6 (q = p + 1)
    return and_(sector, or_(*conds))


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:_int_inversion
def _int_inversion(g: MeijerG, x: Symbol, t: Expr) -> Optional[tuple[Expr, Expr]]:
    """The inverse Laplace transform of ``g`` (a G-function of ``x``) at
    ``t``, the conditions assumed, as ``(C, H)``: the transform is
    ``C/t*H``, ``H`` a G-function of ``t``; ``None`` when the exponent of
    ``x`` is not rational."""
    b, a = _get_coeff_exp(g.argument, x)
    return _inflate_fox_h(_g(g.an, g.aother, g.bm, g.bother, b / t**a), -a)


def _eventually(cond: Boolean, sigma: Symbol) -> Boolean:
    """``cond``, a condition on the positive ``sigma``, as it is for all
    large ``sigma``: the condition at ``sigma = oo`` when that is free of
    ``sigma`` and of infinities, ``false`` otherwise."""
    if sigma not in cond.free_symbols:
        return cond
    try:
        at_infinity = _my_unpolarify_cond(to_boolean(cond.subs(sigma, oo)))
    except (TypeError, ValueError):
        return false
    if sigma in at_infinity.free_symbols or at_infinity.has(S.Infinity, S.NegativeInfinity, S.ComplexInfinity, nan):
        return false
    return at_infinity


def _differ_at_samples(first: Expr, second: Expr, x: Symbol) -> bool:
    """Whether ``first`` and ``second`` differ at a sample point ``x > 1``,
    the parameters at sample values (:func:`_parameter_samples`); ``False``
    when the values are not found."""
    from sympy_extras._numeric import reliable_complex
    rule = _parameter_samples([p for p in (first.free_symbols | second.free_symbols) - {x} if isinstance(p, Symbol)])
    if rule is None:
        return False
    for point in (Rational(13, 10), Rational(37, 10)):
        values: dict[Symbol, Expr] = dict(rule)
        values[x] = point
        one = reliable_complex(first, 15, values)
        two = reliable_complex(second, 15, values)
        if one is None or two is None:
            continue
        return abs(one - two) > 1e-8 * max(1.0, abs(one))
    return False


def _forward_condition(D: Expr, H: MeijerG, t: Symbol, h: MeijerG, x: Symbol) -> Boolean:
    """A condition under which ``D*H(t)/t`` (``H`` a G-function of ``t``),
    which :func:`_int_inversion` gives for ``h`` (a G-function of ``x``),
    is the inverse Laplace transform of ``h``: that of the convergence of
    the forward transform ``Integral(exp(-sigma*t)*D*H(t)/t, (t, 0, oo))``
    for all large positive ``sigma``, by the theorem for two G-functions
    ([P], section 2.24.1, with ``exp(-sigma*t)`` the G-function
    ``G^{1,0}_{0,1}(sigma*t | 0)``). The theorem then gives back, by the
    Mellin–Barnes integrals, ``h(sigma)`` (checked at sample points); by
    Lerch's theorem (the uniqueness of the Laplace transform) its inverse
    transform is ``D*H(t)/t``. ``false`` when the forward transform
    differs from ``h`` at a sample point.

    It holds where the conditions of [L], sections 5.7–5.10, which bound
    the inversion integral itself, do not: ``1/sqrt(x + a)``,
    ``exp(-a/x)/sqrt(x)``, ``(x + a)**(-b)`` for ``0 < b < 1``."""
    sigma = Dummy('sigma', positive=True)
    rewritten = _rewrite_saxena(D, 1 / t, _g([], [], [ZERO], [], sigma * t), H, t)
    if rewritten is None:
        return false
    fac, f1, f2 = rewritten
    try:
        cond = _my_unpolarify_cond(_check_antecedents(f1, f2, t))
    except (TypeError, ValueError):
        return false
    cond = _eventually(cond, sigma)
    if _is_false(cond):
        return false
    forward = _my_unpolarify(fac * _int0oo(f1, f2, t))
    if _differ_at_samples(forward, _my_unpolarify(_expr(h.subs(x, sigma))), sigma):
        return false
    return cond


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:meijerint_inversion (the shifts)
def _split_shift(f: Expr, x: Symbol) -> tuple[Expr, Expr]:
    """``(g, shift)`` with ``f = g*exp(shift*x)``, ``exp(shift*x)`` the
    product of the exponential factors of ``f`` linear in ``x``: those are
    shifts of the transform."""
    args: list[Expr]
    if isinstance(f, Mul):
        args = [_expr(a) for a in f.args]
    elif isinstance(f, Exp):
        args = [f]
    else:
        return f, ZERO
    newargs: list[Expr] = []
    exponentials: list[Expr] = []
    while args:
        arg = args.pop()
        if isinstance(arg, Exp):
            arg2 = expand(arg)
            if isinstance(arg2, Mul):
                args += [_expr(a) for a in arg2.args]
                continue
            try:
                a, b = _get_coeff_exp(_expr(arg.args[0]), x)
            except _CoeffExpValueError:
                b = ZERO
            if b == 1:
                exponentials.append(a)
            else:
                newargs.append(arg)
        elif isinstance(arg, Pow):
            arg2 = expand(arg)
            if isinstance(arg2, Mul):
                args += [_expr(a) for a in arg2.args]
                continue
            if x not in arg.base.free_symbols:
                try:
                    a, b = _get_coeff_exp(arg.exp, x)
                except _CoeffExpValueError:
                    b = ZERO
                if b == 1:
                    # SymPy records the shift and keeps the factor as well
                    # (a double shift, or no rewriting); the factor is the
                    # shift
                    exponentials.append(a * log(arg.base))
                    continue
            newargs.append(arg)
        else:
            newargs.append(arg)
    return (mul(*newargs) if newargs else ONE), (add(*exponentials) if exponentials else ZERO)


# PORTED FROM SYMPY: sympy/integrals/meijerint.py:meijerint_inversion
def _inversion_in_the_square_root(f: Expr, x: Symbol, t: Symbol) -> Optional[ConditionalExpr]:
    """The inverse Laplace transform for ``t > 0`` of a proper rational
    function of ``u = sqrt(x)`` with simple poles, by partial fractions:
    ``1/(u - r)`` is the transform of ``1/sqrt(pi*t) +
    r*exp(r**2*t)*erfc(-r*sqrt(t))`` for every complex ``r``
    (sympy/sympy#31275 V130). The condition says that the poles are
    distinct. ``None`` for another function."""
    from sympy_extras.polys.polytools import Poly
    u = Dummy('u', positive=True)
    # (positive, so that sqrt(u**2) is u)
    g = _expr(f.subs(x, u**2))
    if x in g.free_symbols or not g.is_rational_function(u):
        return None
    # (a coefficient sqrt(a) of a polynomial: the powers of a symbol whose
    # square is the parameter)
    roots_of: dict[Basic, ExprLike] = {}
    back: dict[Basic, ExprLike] = {}
    for node in g.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.base, Symbol) and node.base.is_positive is True \
                and node.exp in (HALF, -HALF) and node.base not in roots_of:
            stand_in = Dummy(node.base.name, positive=True)
            roots_of[node.base] = stand_in**2
            back[stand_in] = node.base**HALF
    g = _expr(g.subs(roots_of))
    numer, denom = cancel(g).as_numer_denom()
    v = Dummy('v')
    numer, denom = _expr(numer.subs(u, v)), _expr(factor(_expr(denom)).subs(u, v))
    try:
        top = Poly(numer, v)
        whole = Poly(denom, v)
        roots: list[Expr] = []
        for piece in Mul.make_args(denom):
            if not piece.has(v):
                continue
            coefficients = Poly(piece, v).all_coeffs() if not isinstance(piece, Pow) else []
            if len(coefficients) == 2:
                roots.append(cancel(-coefficients[1]/coefficients[0]))
            elif len(coefficients) == 3:
                p, q, r = coefficients
                root = _expr((q**2 - 4*p*r)**HALF)
                roots.extend([_expr((-q + root)/(2*p)), _expr((-q - root)/(2*p))])
            else:
                return None
    except (BasePolynomialError, NotImplementedError, ValueError):
        return None
    if not roots or top.degree() >= whole.degree() or len(roots) != whole.degree():
        return None
    conditions: list[Boolean] = []
    for i, first in enumerate(roots):
        for second in roots[:i]:
            difference = cancel(first - second)
            if difference.is_zero is True:
                return None
            distinct = ne(difference, ZERO)
            if difference.is_zero is None and distinct not in conditions and ne(cancel(-difference), ZERO) not in conditions:
                conditions.append(distinct)
    slope = denom.diff(v)
    value: Expr = ZERO
    total: Expr = ZERO
    for root in roots:
        c = cancel(_expr(numer.subs(v, root))/_expr(slope.subs(v, root)))
        total = total + c
        kernel = ONE + erf(root*t**HALF) if root.is_extended_positive is True else erfc(-root*t**HALF)
        value = value + c*root*exp(expand(root**2)*t)*kernel
    total = cancel(total)
    if total != ZERO:
        value = value + total/(pi*t)**HALF
    return _expr(value.subs(back)), to_boolean(and_(*conditions).subs(back))


#: the inverse Laplace transform of an expression of the variable at the
#: (polar) time of the caller: ``(value, condition)`` or ``None``
Inverter = Callable[[Expr], Optional[ConditionalExpr]]

#: the depth of the rules which call the inversion again (sums, shifts,
#: the derivative rule), so that it terminates
_MAX_INVERSION_DEPTH: Final = 4


def _parameter_samples(symbols: Sequence[Symbol]) -> Optional[dict[Symbol, Expr]]:
    """Small rational values of ``symbols`` which respect their sign and
    integrality; ``None`` when one has another assumption (parity, ...)."""
    rule: dict[Symbol, Expr] = {}
    for k, s in enumerate(sorted(symbols, key=default_sort_key)):
        if s.is_zero is True:
            rule[s] = ZERO
            continue
        value: Expr = Integer(k + 1) if s.is_integer is True else Rational(2 * k + 3, 7)
        if s.is_extended_negative is True or s.is_extended_nonpositive is True:
            value = -value
        if s.is_even is not None or s.is_prime is not None or (s.is_rational is True and s.is_integer is not True) \
                or s.is_extended_real is False:
            return None
        rule[s] = value
    return rule


def _rewriting_disagrees(e: Expr, x: Symbol, fac: Expr, po: Expr, g: list[GTerm]) -> bool:
    """Whether the rewriting ``fac*po*sum(C*x**s*G)`` of ``e`` differs from
    it at a sample point, the parameters at sample values; ``False`` when
    the values are not found. (The matching of the table bound
    ``sqrt(p_)`` to ``-1`` with ``p_ = 1``, which rewrote ``(sqrt(x**2 +
    a**2) - x)**nu/sqrt(x**2 + a**2)`` as the function with ``+ x``.)"""
    rewritten: Expr = ZERO
    for C, s, h in g:
        rewritten = rewritten + C * x**s * h
    return _differ_at_samples(e, _my_unpolarify(fac * po * rewritten), x)


def _inversion_by_g(e: Expr, x: Symbol, t: Symbol) -> Optional[ConditionalExpr]:
    """The inverse Laplace transform of ``e`` (no exponential factor
    linear in ``x``) at the polar ``t`` by its rewriting as G-functions
    and [L], sections 5.7–5.10; each term valid under the conditions there
    or under :func:`_forward_condition`. A rewriting which differs from
    ``e`` at a sample point is refused."""
    gs = _rewrite1(e, x)
    if gs is None:
        return None
    fac, po, g, cond = gs
    if _rewriting_disagrees(e, x, fac, po, g):
        return None
    value: Expr = ZERO
    for C, s, h in g:
        C, h = _rewrite_inversion(fac * C, po * x**s, h, x)
        parts = _int_inversion(h, x, t)
        if parts is None:
            return None
        D, H = parts
        value = value + C * D / t * H
        term_cond = _check_antecedents_inversion(h, x)
        if term_cond is not true and isinstance(H, MeijerG):
            # (an H-function, Wright or Mittag-Leffler function from
            # _inflate_fox_h has only the antecedents)
            term_cond = or_(term_cond, _forward_condition(D, H, t, h, x))
        cond = and_(cond, term_cond)
        if _is_false(cond):
            return None
    cond = _my_unpolarify_cond(cond)
    if _is_false(cond):
        return None
    from .meijer_transforms import rotate_bessel
    return _my_unpolarify(rotate_bessel(_my_unpolarify(hyperexpand(value)))), cond


def _unshifted_inversion(e: Expr, x: Symbol, t: Symbol, depth: int) -> Optional[ConditionalExpr]:
    """The inverse Laplace transform of ``e``, with no exponential factor
    linear in ``x``, at the polar ``t``: the rules of
    :mod:`.meijer_transforms` which come first (powers, sums of terms with
    different shifts), the G-functions, then the other rules."""
    from .meijer_transforms import laplace_inversion_rules

    def invert(h: Expr) -> Optional[ConditionalExpr]:
        return _inversion(h, x, t, depth + 1)
    found = laplace_inversion_rules(e, x, t, invert, before=True)
    if found is not None:
        return found
    found = _inversion_by_g(e, x, t)
    if found is not None:
        return found
    return laplace_inversion_rules(e, x, t, invert, before=False)


def _inversion(e: Expr, x: Symbol, t: Symbol, depth: int = 0) -> Optional[ConditionalExpr]:
    """The inverse Laplace transform of ``e`` at the polar ``t``, the
    result with its ``Heaviside`` factor: the exponential factors split
    off as shifts, then :func:`_unshifted_inversion`."""
    if depth > _MAX_INVERSION_DEPTH:
        return None
    # the exponentials are shifts, filtered out and applied to the result
    e, shift = _split_shift(e, x)
    # exp(-a*x) is the transform of a shift by a: a Laplace transform for
    # a real a >= 0 only (exp(2*x)/x, whose shift went the other way, was
    # given the inverse Heaviside(t + 2), whose transform is 1/x)
    shift_cond = and_(eq(im(shift), 0), ge(-re(shift), 0))
    if _is_false(shift_cond):
        return None
    if x not in e.free_symbols:
        return e * dirac_delta(t + shift), shift_cond
    found = _unshifted_inversion(e, x, t, depth)
    if found is None:
        return None
    value, cond = found
    if not value.has(Heaviside):
        value = value * heaviside(t)
    value = _expr(value.subs(t, t + shift))
    cond = and_(to_boolean(cond.subs(t, t + shift)), shift_cond)
    if _is_false(cond):
        return None
    return value, cond


def meijerint_inversion(f: ExprLike, x: Symbol, t: Symbol) -> Optional[ConditionalExpr]:
    """The inverse Laplace transform
    `\\frac{1}{2\\pi i}\\int_{c - i\\infty}^{c + i\\infty} f(x) e^{tx}\\, dx`
    (``c`` real, right of the singularities of ``f``) by rewriting ``f``
    as G-functions, with the condition under which it holds; ``None`` when
    ``f`` cannot be rewritten or the condition is false. ``t`` is taken
    real and positive (the result carries ``Heaviside(t)``).

    The exponential factors `e^{-a x}` are shifts `t \\to t - a` of the
    result, for a real `a \\ge 0` (the condition says so; `e^{a x}` with
    `a > 0` is no Laplace transform); a constant times them gives a
    ``DiracDelta``. A G-function is inverted by [L], sections 5.7–5.10,
    under the conditions there, or under those of the convergence of the
    forward transform of the result (by Lerch's theorem the inverse is
    then right): ``1/sqrt(x + a)`` and ``exp(-a/x)/sqrt(x)``, which the
    conditions of [L] refuse, are inverted. When the rewriting fails, the
    rules of :func:`.meijer_transforms.laplace_inversion_rules` (powers,
    sums term by term, completed squares, partial fractions, quotients of
    gamma functions, the derivative rule for logarithms) and the rational
    functions of ``sqrt(x)`` are tried.

    SymPy returns a ``Piecewise`` whose last piece is an unevaluated
    ``InverseLaplaceTransform``; here the pair of the value and its
    condition, as :func:`meijerint_definite`.

    Not in SymPy (sympy/sympy#32178 MD5): the theorems of [L] 5.10 are for
    a positive coefficient ``b`` of the argument ``b*x**e`` of the
    G-function; another one is accepted where the Mellin-Barnes integral
    converges on the Bromwich line, ``|arg(b)| + e*pi/2 <= delta*pi``, and
    a G-function with ``p >= q`` (a piece of a logarithm) needs ``b > 0``
    (``docs/conventions.md``): ``exp(a**2*x**2)*erfc(a*x)`` is inverted for
    ``|arg(a)| <= pi/4``, ``log(b*x)/x`` for ``b > 0``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.meijerint import meijerint_inversion
    >>> x, t = symbols('x t')
    >>> a = symbols('a', positive=True)
    >>> meijerint_inversion(1/x, x, t)
    (Heaviside(t), True)
    >>> meijerint_inversion(1/(x**2 + 1), x, t)
    (sin(t)*Heaviside(t), True)
    >>> meijerint_inversion(exp(-a*x)/x, x, t)
    (Heaviside(-a + t), True)
    >>> meijerint_inversion(exp(-2*x), x, t)
    (DiracDelta(t - 2), True)
    >>> meijerint_inversion(exp(2*x)/x, x, t) is None
    True
    """
    e = to_expr(f)
    # a polar t: no sqrt(t**2) = abs(t)
    tp = Dummy('t', polar=True)
    e = e.subs(t, tp)
    if not _is_analytic(e, x):
        return None
    found = _inversion(e, x, tp)
    if found is None:
        return None
    value, cond = found
    return _powers_distributed(_expr(value.subs(tp, t)), t), to_boolean(cond.subs(tp, t))


def _linear_base(b: Expr, t: Symbol) -> bool:
    """Whether ``b`` is ``t`` or a polynomial of degree one in ``t``."""
    return b == t or (isinstance(b, Add) and b.has(t) and b.is_polynomial(t) is True
                      and expand(b.diff(t)).has(t) is False)


def _power_in(term: Expr, base: Expr) -> int:
    """The integer exponent of ``base`` as a factor of ``term`` (``0``
    when it is none)."""
    total = 0
    for g in Mul.make_args(term):
        if g == base:
            total += 1
        elif isinstance(g, Pow) and g.base == base and isinstance(g.exp, Integer):
            total += g.exp.p
    return total


def _powers_distributed(e: Expr, t: Symbol) -> Expr:
    """``e`` with each integer power ``(t - c)**n`` in a product with a sum
    multiplied into that sum when this cancels powers of ``t - c``: for a
    positive ``n`` when a term of the sum has a negative power of it, for a
    negative ``n`` when every term of the sum, its products distributed,
    has ``(t - c)**(-n)`` as a factor. ``t**2*(cos(t)/t + sin(t)/t**2)`` is
    ``t*cos(t) + sin(t)``, ``(t**2*sin(t) + t)/t`` is ``t*sin(t) + 1``,
    defined at ``t = 0`` (known bugs, batch 39: the inverse Laplace
    transform of ``1/(s**2 + s + 1)**2`` was ``2*t*(-3*cos(sqrt(3)*t/2) +
    2*sqrt(3)*sin(sqrt(3)*t/2)/t)*exp(-t/2)*Heaviside(t)/9``, nan at ``t =
    0``, where the transform is ``0``). A quotient which is ``0/0`` at
    ``t = c`` otherwise (``sin(t)/t``) stays."""
    def spread(node: Mul) -> Optional[Expr]:
        factors = [_expr(g) for g in node.args]
        for k, power in enumerate(factors):
            base, n = (power.base, power.exp) if isinstance(power, Pow) else (power, S.One)
            if not (isinstance(n, Integer) and n.p != 0 and _linear_base(base, t)):
                continue
            for j, summand in enumerate(factors):
                if j == k or not isinstance(summand, Add):
                    continue
                terms = [_expr(term) for term in summand.args]
                if n.p > 0 and not any(_power_in(term, base) < 0 for term in terms):
                    continue
                if n.p < 0:
                    terms = [_expr(term) for term in Add.make_args(expand_mul(summand))]
                    if not all(_power_in(term, base) >= -n.p for term in terms):
                        continue
                rest = [g for i, g in enumerate(factors) if i not in (j, k)]
                return mul(add(*[mul(power, term) for term in terms]), *rest)
        return None

    for _ in range(_MAX_SPREAD):
        if not e.has(t):
            return e
        rule: dict[Basic, Basic] = {}
        for node in preorder_traversal(e):
            if isinstance(node, Mul) and node not in rule:
                found = spread(node)
                if found is not None:
                    rule[node] = found
        if not rule:
            return e
        e = _expr(e._xreplace_evaluated(rule))
    return e


#: the most rounds of :func:`_powers_distributed`
_MAX_SPREAD: Final = 8
